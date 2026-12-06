"""Stream MOSEv2 train.tar.gz.* from Hugging Face and keep only the annotation masks (no frames stored)."""
import requests, tarfile, sys, os, time
OUT = sys.argv[1]; PARTS = ["aa", "ab", "ac"]
BASE = "https://huggingface.co/datasets/FudanCVL/MOSEv2/resolve/main/train.tar.gz."
class Stream:
    def __init__(s): s.i = 0; s.it = None; s.buf = b""; s.read_bytes = 0; s.pos_in_part = 0
    def _open(s):
        for k in range(20):
            try:
                r = requests.get(BASE + PARTS[s.i], stream=True, timeout=120, headers={"Range": "bytes=%d-" % s.pos_in_part})
                r.raise_for_status(); return r.iter_content(4 << 20)
            except Exception as e:
                print("retry open", e, flush=True); time.sleep(15)
        raise IOError("open failed")
    def read(s, n):
        while len(s.buf) < n:
            if s.it is None:
                if s.i >= len(PARTS): break
                s.it = s._open()
            try:
                c = next(s.it); s.buf += c; s.pos_in_part += len(c); s.read_bytes += len(c)
            except StopIteration:
                s.i += 1; s.it = None; s.pos_in_part = 0
            except Exception as e:
                print("retry stream", e, flush=True); time.sleep(10); s.it = None
        out, s.buf = s.buf[:n], s.buf[n:]
        return out
st = Stream(); n_ann = n_jpg = 0; t0 = time.time(); last = 0
with tarfile.open(fileobj=st, mode="r|gz") as tf:
    for m in tf:
        if m.isfile() and "/Annotations/" in m.name and m.name.endswith(".png"):
            p = os.path.join(OUT, *m.name.split("/")[-3:]) if False else os.path.join(OUT, m.name.split("/Annotations/")[1])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(tf.extractfile(m).read()); n_ann += 1
        elif m.isfile(): n_jpg += 1
        if st.read_bytes - last > (1 << 30):
            last = st.read_bytes
            print("%.1f GB read, %d masks, %d other files, at %s, %.0f MB/s" % (st.read_bytes / 1e9, n_ann, n_jpg, m.name, st.read_bytes / 1e6 / (time.time() - t0)), flush=True)
        if n_ann + n_jpg <= 3: print("member:", m.name, flush=True)
print("DONE masks", n_ann, "other", n_jpg, "GB", st.read_bytes / 1e9, flush=True)
