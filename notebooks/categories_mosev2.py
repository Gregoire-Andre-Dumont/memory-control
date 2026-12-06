"""A category name for each MOSEv2 target: prompt-free YOLOE on the anchor frame, the detection that best
overlaps the ground-truth mask. Predicted labels, not ground truth."""
import sys, json, numpy as np, cv2
sys.path.insert(0, "/workspace/memory-control/notebooks")
from baselines_mosev2 import MOSE, MoseData
from claim_3_mosev2 import target_mask
from ultralytics import YOLOE
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
model = YOLOE("yoloe-11l-seg-pf.pt")
data = MoseData()
trajectories = json.load(open(MOSE / "selection.json"))["trajectories"]
trajectories = [t for t in trajectories if (MOSE / "sequences" / t["video"] / "sequence").is_file()][:limit or None]
out = {}
for i, t in enumerate(trajectories):
    key = "_".join(str(t[name]) for name in ("video", "object_id", "anchor_frame"))
    data.initialize(t, 1)
    frame, mask = data.frames[0], target_mask(data, 0)
    r = model.predict(np.ascontiguousarray(frame[..., ::-1]), conf=0.05, retina_masks=True, verbose=False)[0]
    best = None
    if r.masks is not None:
        masks = r.masks.data.cpu().numpy() > 0.5
        if masks.shape[1:] != mask.shape:
            masks = np.stack([cv2.resize(m.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool) for m in masks])
        ious = [(m & mask).sum() / max((m | mask).sum(), 1) for m in masks]
        j = int(np.argmax(ious))
        best = {"category": r.names[int(r.boxes.cls[j])], "iou": float(ious[j]), "confidence": float(r.boxes.conf[j])}
    out[key] = best
    if i % 50 == 0 or i == len(trajectories) - 1:
        json.dump(out, open(MOSE / "categories_yoloe.json", "w")); print(i, key, best, flush=True)
