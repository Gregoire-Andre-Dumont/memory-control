"""Apply the PersonPath-style selection to a mask dataset (Annotations/<video>/<frame>.png, pixel value = object id).
Absence = object has no pixels on an annotated frame (cause ignored). Usage: select_masks.py <Annotations dir> <tracks.pkl>"""
import os, sys, pickle, collections, statistics as st
import numpy as np
from PIL import Image
from multiprocessing import Pool
ROOT, PKL = sys.argv[1], sys.argv[2]
MIN_AREA, INSET, MAX_OV, OCC_LO, OCC_HI, FIRST_MIN, N_AFTER, RES = 900, 8, 0.6, 2, 50, 8, 30, 1024

def one(v):
    d = os.path.join(ROOT, v); files = sorted(f for f in os.listdir(d) if f.endswith(".png")); rec = {}; n = len(files); W = H = 0
    for k, f in enumerate(files):
        a = np.array(Image.open(os.path.join(d, f)))
        if a.ndim == 3: a = a[..., 0]
        H, W = a.shape
        for i in np.unique(a):
            if i == 0 or i == 255: continue
            m = a == i; ys = np.where(m.any(1))[0]; xs = np.where(m.any(0))[0]
            rec.setdefault(int(i), {})[k] = (int(xs[0]), int(ys[0]), int(xs[-1] + 1 - xs[0]), int(ys[-1] + 1 - ys[0]), int(m.sum()))
    return v, n, W, H, rec

def cov(t, o):
    l = max(t[0], o[0]); r = min(t[0] + t[2], o[0] + o[2]); u = max(t[1], o[1]); b = min(t[1] + t[3], o[1] + o[3])
    a = t[2] * t[3]; return max(0, r - l) * max(0, b - u) / a if a > 0 else 0

if __name__ == "__main__":
    if os.path.exists(PKL): res = pickle.load(open(PKL, "rb"))
    else:
        with Pool(len(os.sched_getaffinity(0))) as p: res = p.map(one, sorted(os.listdir(ROOT)), chunksize=8)
        pickle.dump(res, open(PKL, "wb"))
    c = collections.Counter(); absd = []; after = []; vids = set(); L = []
    for v, n, W, H, rec in res:
        sc = RES / max(W, H) if W else 1
        for i, fr in rec.items():
            c["trajectories"] += 1; ks = sorted(fr); first, last = ks[0], ks[-1]; L.append(n)
            gaps = [(p, q) for p, q in zip(ks, ks[1:]) if q - p > 1]
            if gaps: c["absent_then_reappears"] += 1
            anchor = None
            for k in ks:
                x, y, w, h, area = fr[k]
                if w * h * sc * sc < MIN_AREA: continue
                if x < INSET / sc or y < INSET / sc or x + w > W - INSET / sc or y + h > H - INSET / sc: continue
                if max([cov(fr[k], o[k]) for j, o in rec.items() if j != i and k in o] or [0]) > MAX_OV: continue
                anchor = k; break
            if anchor is None: continue
            c["has_anchor"] += 1
            # flags over annotated frames from the anchor up to the object's LAST visible frame (absence must end in a return)
            fl = [0 if k in fr else 1 for k in range(anchor, last + 1)]; na = sum(fl)
            if na == 0: continue
            c["absent_after_anchor"] += 1
            if not (OCC_LO < na < OCC_HI): continue
            c["absent_count_in_range"] += 1
            fi = fl.index(1)
            if fi <= FIRST_MIN: continue
            c["clean_run_in"] += 1
            vis_after = sum(1 for q in fl[fi:] if q == 0)
            if vis_after <= N_AFTER: continue
            c["selected"] += 1; absd.append(na); after.append(vis_after); vids.add(v)
    print("videos", len(res), "| video length (annotated frames): median %d mean %.0f" % (st.median([r[1] for r in res]), st.mean([r[1] for r in res])))
    for k in ["trajectories", "absent_then_reappears", "has_anchor", "absent_after_anchor", "absent_count_in_range", "clean_run_in", "selected"]: print("  %-24s %d" % (k, c[k]))
    if absd: print("  selected: from %d videos | absent frames median %d (min %d max %d) | visible frames after first absence median %d" % (len(vids), st.median(absd), min(absd), max(absd), st.median(after)))
