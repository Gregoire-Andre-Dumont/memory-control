"""Write the list of selected MOSEv2 trajectories (same rules as select_masks.py) to selection.json."""
import pickle, json, sys
res = pickle.load(open(sys.argv[1], "rb")); meta = json.load(open(sys.argv[2]))["videos"]
MIN_AREA, INSET, MAX_OV, OCC_LO, OCC_HI, FIRST_MIN, N_AFTER, RES = 900, 8, 0.6, 2, 100, 8, 30, 1024
def cov(t, o):
    l = max(t[0], o[0]); r = min(t[0] + t[2], o[0] + o[2]); u = max(t[1], o[1]); b = min(t[1] + t[3], o[1] + o[3])
    a = t[2] * t[3]; return max(0, r - l) * max(0, b - u) / a if a > 0 else 0
out = []
for v, n, W, H, rec in res:
    sc = RES / max(W, H) if W else 1
    for i, fr in rec.items():
        ks = sorted(fr); last = ks[-1]; anchor = None
        for k in ks:
            x, y, w, h, area = fr[k]
            if w * h * sc * sc < MIN_AREA: continue
            if x < INSET / sc or y < INSET / sc or x + w > W - INSET / sc or y + h > H - INSET / sc: continue
            if max([cov(fr[k], o[k]) for j, o in rec.items() if j != i and k in o] or [0]) > MAX_OV: continue
            anchor = k; break
        if anchor is None: continue
        fl = [0 if k in fr else 1 for k in range(anchor, last + 1)]; na = sum(fl)
        if not (OCC_LO < na < OCC_HI): continue
        fi = fl.index(1)
        pass  # run-in condition (first_occ_min) removed on request
        va = sum(1 for q in fl[fi:] if q == 0)
        if va <= N_AFTER: continue
        out.append({"video": v, "object_id": i, "anchor_frame": anchor, "last_visible_frame": last, "n_frames_video": n, "width": W, "height": H,
                    "absent_frames": [anchor + j for j, q in enumerate(fl) if q], "n_absent": na, "first_absent_frame": anchor + fi, "visible_after_first_absence": va,
                    "anchor_box_xywh": list(fr[anchor][:4])})
json.dump({"rules": dict(min_visible_area=MIN_AREA, border_inset=INSET, max_distractor_overlap=MAX_OV, occlusion_ranges=[OCC_LO, OCC_HI], first_occ_min=FIRST_MIN, n_after_occlusion=N_AFTER, resize=RES),
           "note": "frame indices are 0-based positions in the sorted frame list of the video (= frame index in color.mp4)", "trajectories": out}, open(sys.argv[3], "w"))
print(len(out), "trajectories,", len({o["video"] for o in out}), "videos")
