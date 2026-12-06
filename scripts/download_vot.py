#!/usr/bin/env python3
"""Download VOT challenge datasets and store every sequence as one H.264 video.

Usage: python3 download_vot.py <data_root> [workers]

Layout:  <root>/<dataset>/sequences/<name>/color.mp4      frame i of the video = VOT frame %08d (i+1)
         <root>/<dataset>/sequences/<name>/groundtruth*.txt (untouched VOT annotations)
         <root>/<dataset>/sequences/<name>/sequence        metadata; written last = "done" marker
         <root>/<dataset>/sequences/list.txt

Frame archives are fetched to RAM disk, piped straight into ffmpeg and deleted, so JPEGs never
touch the network volume. Idempotent: finished sequences are skipped, half-done ones redone.
Env: VOT_CRF (default 18), VOT_PRESET (default fast).
"""
import json, os, shutil, subprocess, sys, threading, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin
from urllib.request import urlopen

# name -> description url. VOTS2025 reuses the VOTS2023 sequences; VOT-LT2021 is LTB50 (vot2019/longterm).
DATASETS = {
    "vots2026":  "https://data.votchallenge.net/vots2026/main/description.json",
    "vots2025":  "https://data.votchallenge.net/vots2023/dataset/description.json",
    "votlt2021": "https://data.votchallenge.net/vot2019/longterm/description.json",
    "votlt2022": "https://data.votchallenge.net/vot2022/lt/description.json",
}
ROOT = os.path.abspath(sys.argv[1])
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
CRF = os.environ.get("VOT_CRF", "18")
PRESET = os.environ.get("VOT_PRESET", "fast")
TMP = "/dev/shm/vot_tmp"
BUDGET = 6 * 1024 ** 3          # max bytes of archives held in /dev/shm at once
VIDEO = "color.mp4"

lock = threading.Lock()
space = threading.Condition()
in_use = [0]


def log(*a):
    with lock:
        print(*a, flush=True)


def reserve(n):
    n = min(n, BUDGET)
    with space:
        while in_use[0] + n > BUDGET:
            space.wait()
        in_use[0] += n
    return n


def release(n):
    with space:
        in_use[0] -= n
        space.notify_all()


def curl(url, out):
    for attempt in range(5):
        if os.path.exists(out):
            os.remove(out)
        r = subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "5", "-o", out, url])
        if r.returncode == 0 and zipfile.is_zipfile(out):
            return
        log("  retry %d for %s (curl rc=%d)" % (attempt + 1, os.path.basename(out), r.returncode))
    raise IOError("download failed: " + url)


def ffmpeg_cmd(fps, source, out):
    # pad to even size (bottom/right) so yuv420p works without shifting annotation coordinates
    return ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-framerate", str(fps)] + source + [
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", PRESET, "-crf", CRF,
        "-pix_fmt", "yuv420p", "-g", "60", "-movflags", "+faststart", out]


def count_frames(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
                       stdout=subprocess.PIPE, universal_newlines=True)
    try:
        return int(r.stdout.strip().strip(","))
    except ValueError:
        return -1


def encode_zip(zpath, fps, out):
    with zipfile.ZipFile(zpath) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg")))
        p = subprocess.Popen(ffmpeg_cmd(fps, ["-f", "image2pipe", "-c:v", "mjpeg", "-i", "-"], out),
                             stdin=subprocess.PIPE)
        try:
            for n in names:
                p.stdin.write(z.read(n))       # z.read verifies the CRC
            p.stdin.close()
        except BrokenPipeError:
            pass
        if p.wait() != 0:
            raise IOError("ffmpeg failed for " + out)
    return len(names)


def encode_dir(d, fps, out):
    names = sorted(n for n in os.listdir(d) if n.lower().endswith(".jpg"))
    if names != ["%08d.jpg" % i for i in range(1, len(names) + 1)]:
        raise IOError("unexpected frame names in " + d)
    r = subprocess.run(ffmpeg_cmd(fps, ["-start_number", "1", "-i", os.path.join(d, "%08d.jpg")], out))
    if r.returncode != 0:
        raise IOError("ffmpeg failed for " + out)
    return len(names)


def read_props(seqdir):
    try:
        return dict(l.rstrip("\n").split("=", 1) for l in open(os.path.join(seqdir, "sequence")) if "=" in l)
    except IOError:
        return {}


def is_done(seqdir, uid):
    p = read_props(seqdir)
    return p.get("uid") == uid and p.get("video") == VIDEO and os.path.isfile(os.path.join(seqdir, VIDEO))


def do_sequence(name, base, seq, shared):
    seqdir = os.path.join(ROOT, name, "sequences", seq["name"])
    uid = seq["annotations"]["uid"]
    if is_done(seqdir, uid):
        return "skip"
    # identical sequence (same annotations + frames) already stored for another dataset -> symlink
    key = (seq["name"], uid)
    if key in shared and shared[key] != name:
        other = os.path.join(ROOT, shared[key], "sequences", seq["name"])
        if is_done(other, uid):
            if os.path.islink(seqdir):
                os.remove(seqdir)
            elif os.path.isdir(seqdir):
                shutil.rmtree(seqdir)
            os.symlink(os.path.relpath(other, os.path.dirname(seqdir)), seqdir)
            return "link"
    ch = seq["channels"]["color"]
    out, part = os.path.join(seqdir, VIDEO), os.path.join(seqdir, "color.part.mp4")
    jpgdir = os.path.join(seqdir, "color")
    old = read_props(seqdir)
    if old.get("uid") == uid and os.path.isdir(jpgdir):
        # fully extracted by the earlier JPEG run: encode from disk, no download needed
        n, how = encode_dir(jpgdir, seq["fps"], part), "converted"
    else:
        if os.path.isdir(seqdir):
            shutil.rmtree(seqdir)
        os.makedirs(seqdir)
        tag = os.path.join(TMP, "%s_%s" % (name, seq["name"]))
        curl(urljoin(base, seq["annotations"]["url"]), tag + "_anno.zip")
        with zipfile.ZipFile(tag + "_anno.zip") as z:
            z.extractall(seqdir)
        os.remove(tag + "_anno.zip")
        held = reserve(ch["compressed"])
        try:
            curl(urljoin(base, ch["url"]), tag + "_color.zip")
            n, how = encode_zip(tag + "_color.zip", seq["fps"], part), "ok"
        finally:
            if os.path.exists(tag + "_color.zip"):
                os.remove(tag + "_color.zip")
            release(held)
    got = count_frames(part)
    if got != n or n == 0:
        raise IOError("%s: video has %d frames, expected %d" % (seq["name"], got, n))
    if n != seq.get("length", n):
        log("  WARNING %s/%s: %d frames, manifest says %s" % (name, seq["name"], n, seq.get("length")))
    os.rename(part, out)
    if os.path.isdir(jpgdir):
        shutil.rmtree(jpgdir)
    with open(os.path.join(seqdir, "sequence"), "w") as f:
        for k, v in [("name", seq["name"]), ("fps", seq["fps"]), ("format", "default"), ("uid", uid),
                     ("video", VIDEO), ("frames", n), ("width", seq.get("width")), ("height", seq.get("height")),
                     ("crf", CRF)]:
            f.write("%s=%s\n" % (k, v))
    return how


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    shared, failed = {}, []
    for name, url in DATASETS.items():
        meta = json.load(urlopen(url, timeout=60))
        seqs = meta["sequences"]
        d = os.path.join(ROOT, name)
        os.makedirs(os.path.join(d, "sequences"), exist_ok=True)
        json.dump(meta, open(os.path.join(d, "description.json"), "w"))
        log("== %s (%s): %d sequences" % (name, meta["name"], len(seqs)))
        counts = {}
        with ThreadPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(do_sequence, name, url, s, shared): s for s in seqs}
            for i, fu in enumerate(as_completed(futs), 1):
                s = futs[fu]
                try:
                    r = fu.result()
                except Exception as e:
                    r = "FAILED"
                    failed.append("%s/%s: %s" % (name, s["name"], e))
                    log("  ERROR %s/%s: %s" % (name, s["name"], e))
                counts[r] = counts.get(r, 0) + 1
                log("[%s %d/%d] %s %s" % (name, i, len(seqs), s["name"], r))
        for s in seqs:
            shared.setdefault((s["name"], s["annotations"]["uid"]), name)
        with open(os.path.join(d, "sequences", "list.txt"), "w") as f:
            f.write("\n".join(s["name"] for s in seqs) + "\n")
        log("== %s done: %s" % (name, counts))
    shutil.rmtree(TMP, ignore_errors=True)
    if failed:
        log("FAILURES (%d):\n" % len(failed) + "\n".join(failed))
        sys.exit(1)
    log("ALL DONE")


main()
