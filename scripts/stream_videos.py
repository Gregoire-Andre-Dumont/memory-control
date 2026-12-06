"""Stream MOSEv2 train.tar.gz.* and store the selected videos as one H.264 file each: <out>/<video>/color.mp4.
JPEGs are buffered on local disk, piped into ffmpeg in frame order and deleted. Usage: stream_videos.py <selection.json> <meta_train.json> <out dir>"""
import requests, tarfile, sys, os, time, json, shutil, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
SEL, META, OUT = sys.argv[1:4]; TMP = "/root/mose_tmp"; FPS = "5"
want = {t["video"] for t in json.load(open(SEL))["trajectories"]}; meta = json.load(open(META))["videos"]
PARTS = ["aa", "ab", "ac"]; BASE = "https://huggingface.co/datasets/FudanCVL/MOSEv2/resolve/main/train.tar.gz."
class Stream:
    def __init__(s): s.i = 0; s.it = None; s.buf = b""; s.read_bytes = 0; s.pos = 0
    def read(s, n):
        while len(s.buf) < n:
            if s.it is None:
                if s.i >= len(PARTS): break
                try:
                    r = requests.get(BASE + PARTS[s.i], stream=True, timeout=120, headers={"Range": "bytes=%d-" % s.pos}); r.raise_for_status(); s.it = r.iter_content(4 << 20)
                except Exception as e: print("retry open", e, flush=True); time.sleep(15); continue
            try: c = next(s.it); s.buf += c; s.pos += len(c); s.read_bytes += len(c)
            except StopIteration: s.i += 1; s.it = None; s.pos = 0
            except Exception as e: print("retry stream", e, flush=True); time.sleep(10); s.it = None
        out, s.buf = s.buf[:n], s.buf[n:]; return out
lock = threading.Lock(); pending = [0]; done = []; failed = []
def encode(v):
    d = os.path.join(TMP, v); names = sorted(os.listdir(d)); od = os.path.join(OUT, v); os.makedirs(od, exist_ok=True); part = os.path.join(od, "color.part.mp4")
    try:
        if names != sorted(meta[v]["frames"]): raise IOError("frames %d, meta %d" % (len(names), len(meta[v]["frames"])))
        p = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-framerate", FPS, "-f", "image2pipe", "-c:v", "mjpeg", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                              "-c:v", "libx264", "-preset", "faster", "-crf", "20", "-pix_fmt", "yuv420p", "-g", "60", "-movflags", "+faststart", part], stdin=subprocess.PIPE)
        for n in names: p.stdin.write(open(os.path.join(d, n), "rb").read())
        p.stdin.close()
        if p.wait() != 0: raise IOError("ffmpeg failed")
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", part], stdout=subprocess.PIPE, universal_newlines=True)
        if int(r.stdout.strip().strip(",")) != len(names): raise IOError("frame count mismatch")
        os.rename(part, os.path.join(od, "color.mp4"))
        with open(os.path.join(od, "sequence"), "w") as f: f.write("name=%s\nvideo=color.mp4\nframes=%d\nwidth=%d\nheight=%d\nfps=%s\ncrf=20\n" % (v, len(names), meta[v]["width"], meta[v]["height"], FPS))
        with lock: done.append(v)
    except Exception as e:
        with lock: failed.append("%s: %s" % (v, e))
        print("ERROR", v, e, flush=True)
    finally:
        sz = sum(os.path.getsize(os.path.join(d, n)) for n in names); shutil.rmtree(d, ignore_errors=True)
        with lock: pending[0] -= sz
shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP); os.makedirs(OUT, exist_ok=True)
want = {v for v in want if not os.path.isfile(os.path.join(OUT, v, "sequence"))}; print("videos to fetch:", len(want), flush=True)
st = Stream(); ex = ThreadPoolExecutor(3); cur = None; last = 0; seen = set()
def finish(v):
    if v and v in want and v not in seen: seen.add(v); ex.submit(encode, v)
with tarfile.open(fileobj=st, mode="r|gz") as tf:
    for m in tf:
        if "/Annotations/" in m.name or m.name.endswith("/Annotations"): break
        if not m.isfile() or "/JPEGImages/" not in m.name: continue
        v, n = m.name.split("/JPEGImages/")[1].split("/")
        if v != cur: finish(cur); cur = v
        if v in want and v not in seen:
            while pending[0] > 3 * 1024 ** 3: time.sleep(1)
            d = os.path.join(TMP, v); os.makedirs(d, exist_ok=True); b = tf.extractfile(m).read(); open(os.path.join(d, n), "wb").write(b)
            with lock: pending[0] += len(b)
        if st.read_bytes - last > (2 << 30): last = st.read_bytes; print("%.1f GB read, %d/%d videos done" % (st.read_bytes / 1e9, len(done), len(want)), flush=True)
finish(cur); ex.shutdown(wait=True)
print("DONE %d/%d videos, %d failed" % (len(done), len(want), len(failed)), flush=True)
for f in failed: print("FAILED", f, flush=True)
