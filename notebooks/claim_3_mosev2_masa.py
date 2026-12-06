"""claim_3 on MOSEv2 with the association models (MASA, MASA on Grounding DINO, OVTrack).

claim_3_mosev2.py already chose, for every clip, the frames that are scored and the candidates on each: the
target (its ground-truth box) and the closest SAM 3 detections, whose boxes it saved (`detections`, closest
first). This script re-scores exactly those candidates with a per-box embedding instead of patch matching:
the anchor is the target's ground-truth box on the anchor frame, a candidate's score the cosine similarity of
its embedding to the anchor's. Nothing is detected again, so the frames and candidates are the encoders'.

The models and `embed` are claim_3_ovis_masa.py's. Output: claim_3's layout, `results_uni[variant]`.

    PYTHONPATH=/workspace/masa /root/masa_env/bin/python notebooks/claim_3_mosev2_masa.py --variant masa_r50
"""

import argparse
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claim_3_ovis_masa import MASA, VARIANTS, embed, load_ovtrack

REPO = Path(__file__).resolve().parent.parent
MOSE = REPO / "data" / "mosev2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="masa_r50")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="")
    arguments = parser.parse_args()
    variant = arguments.variant
    config, checkpoint, limits = VARIANTS[variant]
    os.chdir(MASA)
    sys.path.insert(0, str(MASA))
    from decord import VideoReader, cpu

    reference = pickle.load(open(MOSE / "claim_3" / "results.pkl", "rb"))
    tracks = {video: (width, height, record) for video, _, width, height, record in pickle.load(open(MOSE / "train_tracks.pkl", "rb"))}
    # the frames the encoders scored, and how many candidates each had: {key: {t: n}}
    scored = defaultdict(lambda: defaultdict(int))
    for _, _, _, key, t in reference["results_uni"]["pe_spatial"]:
        scored[key][t] += 1
    keys = sorted(scored)
    if arguments.limit:
        keys = keys[:arguments.limit]

    out = Path(arguments.out or MOSE / "claim_3" / f"results_{variant}.pkl")
    state = pickle.loads(out.read_bytes()) if out.exists() else {"results_uni": {variant: []}, "done": []}
    rows, done = state["results_uni"][variant], set(state["done"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if variant == "ovtrack":
        model = load_ovtrack(checkpoint, device)
    else:
        from masa.apis import init_masa
        model = init_masa(str(MASA / config), str(MASA / checkpoint), device=device)

    for key in tqdm(keys, desc=variant, mininterval=20):
        if key in done:
            continue
        meta = reference["meta"][key]
        video, object_id, anchor = meta["video"], meta["object_id"], meta["anchor_frame"]
        width, height, record = tracks[video]
        boxes = record[object_id]
        offsets = sorted(scored[key])
        reader = VideoReader(str(MOSE / "sequences" / video / "color.mp4"), ctx=cpu(0), num_threads=8)
        frames = reader.get_batch([anchor] + [anchor + t for t in offsets])
        frames = frames.cpu().numpy() if hasattr(frames, "cpu") else frames.asnumpy()
        # the ground-truth boxes are in the annotation's resolution, the detections in the decoded frame's
        sx, sy = frames.shape[2] / width, frames.shape[1] / height
        truth = lambda k: [boxes[k][0] * sx, boxes[k][1] * sy, boxes[k][2] * sx, boxes[k][3] * sy]
        anchor_vector = embed(model, frames[0], [truth(anchor)], device, limits)[0]
        for position, t in enumerate(offsets, 1):
            found = reference["detections"][key][t][:scored[key][t] - 1]
            candidates = [truth(anchor + t)] + [[x1, y1, x2 - x1, y2 - y1] for (x1, y1, x2, y2), _, _ in found]
            assert len(candidates) == scored[key][t], (key, t)
            vectors = embed(model, frames[position], candidates, device, limits)
            for index, vector in enumerate(vectors):
                rows.append((0.0, 1 if index == 0 else 0, float(anchor_vector @ vector), key, t))
        done.add(key)
        state["done"] = sorted(done)
        temporary = out.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(state))
        temporary.replace(out)
    print(f"{variant}: {len(rows)} candidates over {len(done)} clips", flush=True)


if __name__ == "__main__":
    main()
