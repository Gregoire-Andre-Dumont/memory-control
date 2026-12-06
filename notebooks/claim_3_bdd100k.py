"""claim_3 on BDD100K cars: is an encoder's foreground similarity to the anchor a usable re-ID signal?

thesis-project/notebooks/claim_3.py with PersonPath swapped for BDD100K's tracking validation set. Everything
that scores is claim_3's own code (`entity_tokens`: SAM 2 box-prompted masks, crops floored at the anchor's
size, foreground patch tokens, chamfer against the anchor), so the numbers are comparable to PersonPath's.

  * TRAJECTORIES are cars that leave the annotation and come back: between the anchor and the car's last box,
    3 to 99 frames carry no box for it. The ANCHOR is filtered as PersonPath's is (`_anchor_video_frame`):
    the car's earliest box before its first absence that is not flagged occluded, truncated or crowd (BDD100K
    has no visibility ratio), covers at least `MIN_AREA` px^2 at 1024, keeps `BORDER_INSET` px clear of every
    frame edge, and has no other annotated box covering more than `MAX_OVERLAP` of it. PersonPath's run-in
    and frames-after-occlusion floors (8 and 30 frames at 30 fps) are scaled to 5 fps: `RUN_IN`, `AFTER`.
    `--n-traj` of the eligible cars are drawn at random (seed 0) and written to `selection_cars.json`.
  * DISTRACTORS are ground truth: the other annotated cars on the frame being scored, the `N_DISTRACTORS`
    CLOSEST to the target (box centres), each at least `MIN_AREA` px^2 at 1024.
  * A frame is scored when the target's box on it is at least `MIN_AREA` and at least one distractor exists. BDD100K flags 70%
    of its boxes "occluded", so that flag cannot gate scoring; it is stored per scored frame instead.

BDD100K is annotated at 5 fps: frame offsets and absence lengths are in those frames.

    python notebooks/claim_3_bdd100k.py [--n-traj 400] [--limit 5] [--frame-cap 30]
"""

import argparse
import io
import json
import os
import pickle
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
THESIS = Path(os.environ.get("THESIS_PROJECT", "/workspace/thesis-project"))
sys.path.insert(0, str(THESIS))
sys.path.insert(0, str(THESIS / "notebooks"))

BDD = REPO / "data" / "bdd100k"
LABELS = BDD / "box_track_labels_trainval.zip"
IMAGE_ARCHIVES = {"val": ["images20-track-val-1.zip"], "train": [f"images20-track-train-{part}.zip" for part in range(1, 8)]}
LOCAL = Path("/root/bdd100k")                           # local copies when present (the volume is slow)

CATEGORY = "car"
N_DISTRACTORS = 4          # the target and its four closest distractors
CROP_SIZE = 512            # claim_3's `crop_size`
SAM3_INPUT = 448           # claim_3's `sam3_input`
MIN_AREA = 1250.0          # box area, px^2 at the 1024 working resolution, of the anchor AND of every scored
                           # target and distractor (PersonPath's min_visible_area is 900, on the anchor only)
BORDER_INSET = 8.0         # px at 1024 the anchor box keeps clear of every frame edge (PersonPath's border_inset)
MAX_OVERLAP = 0.6          # most of the anchor box another annotated box may cover (PersonPath's max_distractor_overlap)
RUN_IN = 2                 # boxes from the anchor to the first absence, at least (PersonPath: 8 frames at 30 fps)
AFTER = 6                  # boxes after the first absence, at least (PersonPath: 30 frames at 30 fps)
ABSENT_RANGE = (3, 99)     # frames without a box between the anchor and the last box


def load_video(archive, member):
    """One video's labels: (width-independent) per-frame names and per-frame {id: (xywh, occluded, truncated, crowd)}
    for the category."""

    frames = sorted(json.loads(archive.read(member)), key=lambda frame: frame["frameIndex"])
    names, boxes = {}, {}
    for frame in frames:
        index = frame["frameIndex"]
        names[index] = frame["name"]
        boxes[index] = {}
        for label in frame.get("labels") or []:
            if label["category"] != CATEGORY:
                continue
            box, flags = label["box2d"], label["attributes"]
            boxes[index][label["id"]] = ((box["x1"], box["y1"], box["x2"] - box["x1"], box["y2"] - box["y1"]),
                                         bool(flags.get("occluded")), bool(flags.get("truncated")), bool(flags.get("crowd")))
    return names, boxes


def covered_fraction(target, other):
    """Fraction of `target`'s area covered by `other` (both xywh), as PersonPath's `_covered_fraction`."""

    width = max(0.0, min(target[0] + target[2], other[0] + other[2]) - max(target[0], other[0]))
    height = max(0.0, min(target[1] + target[3], other[1] + other[3]) - max(target[1], other[1]))
    return width * height / (target[2] * target[3])


def open_images():
    """{split: [ZipFile]} for the image archives that are on disk, and {video: (split, archive)}."""

    where = {}
    for split, names in IMAGE_ARCHIVES.items():
        for name in names:
            path = LOCAL / name if (LOCAL / name).exists() else BDD / name
            if not path.exists():
                continue
            archive = zipfile.ZipFile(path)
            for member in archive.namelist():
                parts = member.split("/")
                if member.endswith(".jpg") and parts[-2] not in where:
                    where[parts[-2]] = (split, archive)
    return where


def build_selection(n_traj, videos, width=1280, height=720):
    """Every eligible car trajectory in the videos whose images are on disk, then `n_traj` at random (seed 0)."""

    scale = 1024.0 / max(width, height)
    inset = BORDER_INSET / scale
    eligible = []
    with zipfile.ZipFile(LABELS) as archive:
        for member in sorted(name for name in archive.namelist() if name.endswith(".json") and Path(name).stem in videos):
            video = Path(member).stem
            everything, present = {}, defaultdict(list)
            for frame in sorted(json.loads(archive.read(member)), key=lambda frame: frame["frameIndex"]):
                index = frame["frameIndex"]
                everything[index] = {}
                for label in frame.get("labels") or []:
                    box = label["box2d"]
                    everything[index][label["id"]] = (box["x1"], box["y1"], box["x2"] - box["x1"], box["y2"] - box["y1"])
                    if label["category"] == CATEGORY:
                        present[label["id"]].append((index, label["attributes"]))
            for identity, entries in present.items():
                indices = [index for index, _ in entries]
                gaps = [position for position in range(len(indices) - 1) if indices[position + 1] - indices[position] > 1]
                if not gaps:
                    continue
                anchor = None
                for index, flags in entries[:gaps[0] + 1]:
                    x, y, w, h = everything[index][identity]
                    if flags.get("occluded") or flags.get("truncated") or flags.get("crowd") or w * h * scale * scale < MIN_AREA:
                        continue
                    if x < inset or y < inset or x + w > width - inset or y + h > height - inset:
                        continue
                    if max([covered_fraction((x, y, w, h), other) for name, other in everything[index].items() if name != identity] or [0.0]) > MAX_OVERLAP:
                        continue
                    anchor = index
                    break
                if anchor is None:
                    continue
                first_absence = indices[gaps[0]]
                later = [index for index in indices if index > anchor]
                absent = sorted(set(range(anchor + 1, later[-1])) - set(later))
                if not ABSENT_RANGE[0] <= len(absent) <= ABSENT_RANGE[1]:
                    continue
                if first_absence - anchor < RUN_IN or sum(1 for index in indices if index > first_absence) < AFTER:
                    continue
                x, y, w, h = everything[anchor][identity]
                eligible.append({"video": video, "split": videos[video], "object_id": identity, "anchor_frame": anchor,
                                 "last_visible_frame": later[-1], "n_absent": len(absent), "absent_frames": absent,
                                 "box_area_1024": w * h * scale * scale, "run_in": first_absence - anchor})
    chosen = np.random.RandomState(0).permutation(len(eligible))[:n_traj]
    return {"n_eligible": len(eligible), "trajectories": [eligible[index] for index in sorted(chosen.tolist())]}


def read_frame(images, video, name):
    split, archive = images[video]
    data = np.frombuffer(archive.read(f"bdd100k/images/track/{split}/{video}/{name}"), np.uint8)
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def normalised(box, width, height):
    x, y, w, h = box
    return np.array([x / width, y / height, w / width, h / height], dtype=np.float64)


def centre(box):
    return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0


def spread(positions, cap):
    """`cap` positions spaced evenly across `positions`; all of them when cap <= 0."""

    if cap <= 0 or len(positions) <= cap:
        return positions
    picks = np.linspace(0, len(positions) - 1, cap).round().astype(int)
    return [positions[index] for index in sorted(set(picks.tolist()))]


def save_overlay(path, frame, target, distractors):
    """The frame with the target's box in green and the chosen distractors' in red, for inspection."""

    image = np.ascontiguousarray(frame[..., ::-1])
    for x, y, w, h in distractors:
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 3)
    x, y, w, h = target
    cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.resize(image, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])


def evaluate_trajectory(C3, anchor_size_pixels, sam_encoder, backbones, images, names, boxes, trajectory, frame_cap, overlay_path):
    """Samples for one car: {backbone: [(distance, label, bi, uni, frame offset)]}, plus what each scored frame held."""

    video, identity, anchor = trajectory["video"], trajectory["object_id"], trajectory["anchor_frame"]
    anchor_frame = read_frame(images, video, names[anchor])
    height, width = anchor_frame.shape[:2]
    scale = 1024.0 / max(width, height)

    anchor_box = boxes[anchor][identity][0]
    area_floor = anchor_size_pixels(normalised(anchor_box, width, height), anchor_frame.shape)
    query = C3.entity_tokens(sam_encoder, backbones, anchor_frame, [normalised(anchor_box, width, height)], area_floor, CROP_SIZE)[0]
    anchor_centre = np.multiply(centre(anchor_box), scale)

    large = lambda box: box[2] * box[3] * scale * scale >= MIN_AREA
    visible = [index for index in range(anchor + 1, trajectory["last_visible_frame"] + 1)
               if identity in boxes.get(index, {}) and large(boxes[index][identity][0])]
    scored = spread(visible, frame_cap)
    samples, frame_info = defaultdict(list), {}
    for index in scored:
        target, occluded, truncated, _ = boxes[index][identity]
        others = [box for other, (box, _, _, crowd) in boxes[index].items()
                  if other != identity and not crowd and large(box)]
        others.sort(key=lambda box: float(np.hypot(*np.subtract(centre(box), centre(target)))))
        offset = index - anchor
        frame_info[offset] = (len(others), occluded, truncated, target[2] * target[3] * scale * scale)
        if not others:
            continue
        distractors = others[:N_DISTRACTORS]
        frame = read_frame(images, video, names[index])
        if overlay_path is not None and index == scored[len(scored) // 2]:
            save_overlay(overlay_path, frame, target, distractors)

        candidate_boxes = [target] + distractors
        distances = [float(np.hypot(*(np.multiply(centre(box), scale) - anchor_centre))) for box in candidate_boxes]
        candidates = C3.entity_tokens(sam_encoder, backbones, frame, [normalised(box, width, height) for box in candidate_boxes], area_floor, CROP_SIZE)
        for name in backbones:
            pairs = [C3.chamfer_scores(query[name], candidate[name]) for candidate in candidates]
            if any(np.isnan(bi) for _, bi in pairs):
                continue
            samples[name].extend((distances[position], 1 if position == 0 else 0, pairs[position][1], pairs[position][0], offset)
                                 for position in range(len(pairs)))
    return samples, frame_info


def save(path, state):
    temporary = path.with_suffix(".pkl.tmp")
    temporary.write_bytes(pickle.dumps(state))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-traj", type=int, default=400)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--frame-cap", type=int, default=30, help="scored frames per car, spread evenly; 0 = all")
    parser.add_argument("--overlays", type=int, default=20, help="cars to save one inspection frame for")
    parser.add_argument("--out-dir", default=str(BDD / "claim_3_cars"))
    parser.add_argument("--selection", default=str(BDD / "selection_cars.json"))
    arguments = parser.parse_args()
    sys.argv = sys.argv[:1]

    images = open_images()
    selection_path = Path(arguments.selection)
    if not selection_path.exists():
        selection_path.write_text(json.dumps(build_selection(arguments.n_traj, {video: split for video, (split, _) in images.items()})))
    selection = json.loads(selection_path.read_text())
    trajectories = selection["trajectories"][:arguments.limit or None]

    os.chdir(THESIS)                     # claim_3 and the tracker config name weights relative to it
    import hydra
    import claim_3 as C3
    from omegaconf import OmegaConf
    from src.offline_training.dataset_encoders import anchor_size_pixels

    out_dir = Path(arguments.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.pkl"
    state = pickle.loads(results_path.read_bytes()) if results_path.exists() else {
        "results_bi": {}, "results_uni": {}, "per_traj": {}, "done": [], "meta": {}, "frames": {}}
    results_bi, results_uni = defaultdict(list, state["results_bi"]), defaultdict(list, state["results_uni"])
    done = set(state["done"])
    print(f"claim_3 on BDD100K {CATEGORY}s: {len(trajectories)} of {selection['n_eligible']} eligible, {len(done)} already scored", flush=True)

    hydra.initialize_config_dir(config_dir=str(THESIS / "conf"), version_base=None)
    sam_encoder = hydra.utils.instantiate(OmegaConf.load("conf/trackers/baselines/sam_baseline.yaml").tracker).model
    backbones = C3.load_backbones(OmegaConf.create({"sam3_vision_config": "conf/sam3_vision_config.json", "sam3_input": SAM3_INPUT}))

    labels = zipfile.ZipFile(LABELS)
    members = {Path(name).stem: name for name in labels.namelist() if name.endswith(".json")}
    loaded = (None, None, None)

    for position, trajectory in enumerate(tqdm(trajectories, desc="re-id", mininterval=30)):
        key = f"{trajectory['video']}_{trajectory['object_id']}_{trajectory['anchor_frame']}"
        if key in done:
            continue
        if loaded[0] != trajectory["video"]:
            loaded = (trajectory["video"], *load_video(labels, members[trajectory["video"]]))
        overlay_path = out_dir / "overlays" / f"{key}.jpg" if position < arguments.overlays else None
        samples, frame_info = evaluate_trajectory(C3, anchor_size_pixels, sam_encoder, backbones, images, loaded[1], loaded[2],
                                                  trajectory, arguments.frame_cap, overlay_path)

        for name, rows in samples.items():
            results_bi[name].extend((distance, label, bi, key, t) for distance, label, bi, _, t in rows)
            results_uni[name].extend((distance, label, uni, key, t) for distance, label, _, uni, t in rows)
        state["per_traj"][key] = {name: C3.auc([(distance, label, uni) for distance, label, _, uni, _ in rows]) for name, rows in samples.items()}
        state["meta"][key] = dict(trajectory)
        state["frames"][key] = frame_info
        done.add(key)
        state.update(results_bi=dict(results_bi), results_uni=dict(results_uni), done=sorted(done))
        save(results_path, state)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for name in results_uni:
        print(f"  {name:11s} uni={C3.auc(results_uni[name]):.3f}   bi={C3.auc(results_bi[name]):.3f}   (n={len(results_uni[name])})", flush=True)


if __name__ == "__main__":
    main()
