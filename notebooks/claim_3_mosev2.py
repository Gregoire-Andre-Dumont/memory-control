"""claim_3 on MOSEv2: is an encoder's foreground similarity to the anchor a usable re-ID signal?

Same question and same scoring as thesis-project/notebooks/claim_3.py -- crop each candidate around its mask,
take its foreground patch tokens, chamfer-match them against the anchor's, and ask whether the target scores
above the distractors -- with the two things PersonPath supplied replaced:

  * MASKS are MOSEv2's ground truth for the target, so SAM is not box-prompted for them.
  * DISTRACTORS are not annotated in MOSEv2 (every video is flagged non-exhaustive, two thirds hold a single
    annotated object), so they are DETECTED: SAM 3's detector is prompted with the target's own box on the
    frame being scored (a visual exemplar, no text) and returns the instances of that concept. Detections
    that overlap the target are dropped, as are ones much smaller than it. They are detections, not ground
    truth, and SAM 3's encoder is also one of the four backbones scored -- say so where the number is quoted.

Every frame on which the target is visible is scanned (`--frame-cap 0`, the default; a positive cap scans
that many, spread evenly). A frame is scored when SAM 3 finds at least one distractor on it. The candidate set is the
target and its `N_DISTRACTORS` CLOSEST distractors on that frame (mask-box centres), not a random draw: the
nearest look-alikes are the ones a tracker confuses. The checkpoint has claim_3's layout (`results_bi`,
`results_uni`, `per_traj`, `done`) plus per-clip metadata and every kept detection.

    python notebooks/claim_3_mosev2.py [--limit 5] [--frame-cap 0] [--overlays 20]
"""

import argparse
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_mosev2 import MASKS, MOSE, THESIS, MoseData, extract_masks

N_DISTRACTORS = 4          # the target and its four closest distractors
CROP_SIZE = 512            # claim_3's `crop_size`
PAD_RATIO = 0.2            # claim_3's `entity_tokens` padding
SAM3_INPUT = 448           # claim_3's `sam3_input`
CHUNK = 24                 # crops per encoder forward pass
CONFIDENCE = float(os.environ.get("SAM3_CONFIDENCE", "0.5"))   # Sam3Processor's default score threshold
TARGET_OVERLAP = 0.2       # a detection sharing this much of itself or of the target IS the target
MIN_AREA_RATIO = 0.25      # a distractor is at least this fraction of the target's mask area
DUPLICATE_OVERLAP = 0.5    # two detections sharing this much are one object

def target_mask(data, row):
    """The target's ground-truth mask on one clip frame, at the frame's own resolution."""

    name = data.frame_names[data.video][int(data.frame_indices[row])].replace(".jpg", ".png")
    mask = np.array(Image.open(MASKS / data.video / name))
    mask = (mask[..., 0] if mask.ndim == 3 else mask) == data.object_id
    height, width = data.frames[row].shape[:2]
    if mask.shape != (height, width):
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


def mask_box(mask):
    """(x1, y1, x2, y2) of a boolean mask."""

    rows, columns = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    return [int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1]


@torch.inference_mode()
def detect_distractors(processor, frame, mask):
    """The other instances of the target's concept on this frame: [(mask, score)], CLOSEST to the target first.

    SAM 3 is prompted with the target's own box, so the target itself is among the detections; anything that
    overlaps the ground-truth mask is dropped rather than trusting the detector to keep them apart. The
    filtering runs on the GPU and only the masks that survive are brought back."""

    height, width = mask.shape
    x1, y1, x2, y2 = mask_box(mask)
    box = [(x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height, (x2 - x1) / width, (y2 - y1) / height]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        state = processor.set_image(Image.fromarray(frame))
        state = processor.add_geometric_prompt(box=box, label=True, state=state)
    masks, scores = state["masks"][:, 0], state["scores"].float()
    if len(masks) == 0:
        return []

    target = torch.from_numpy(mask).to(masks.device)
    target_area = float(target.sum())
    areas = masks.flatten(1).sum(1).float()
    shared = (masks & target).flatten(1).sum(1).float()
    usable = (areas >= MIN_AREA_RATIO * target_area) & (shared <= TARGET_OVERLAP * torch.minimum(areas, torch.tensor(target_area, device=areas.device)))

    kept = []
    for index in torch.argsort(-scores).tolist():
        if not bool(usable[index]):
            continue
        candidate = masks[index]
        if any(float((candidate & other).sum()) > DUPLICATE_OVERLAP * min(float(areas[index]), other_area) for other, other_area, _ in kept):
            continue
        kept.append((candidate, float(areas[index]), float(scores[index])))

    target_centre = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    found = [(candidate.cpu().numpy(), score) for candidate, _, score in kept]
    found.sort(key=lambda entry: float(np.hypot(*np.subtract(mask_centre(entry[0]), target_centre))))
    return found


@torch.inference_mode()
def detect_distractors_yoloe(detector, predictor_class, confidence, frame, mask):
    """`detect_distractors` with YOLOE in SAM 3's place: prompted with the target's box as a visual prompt, the
    same overlap, size and duplicate filters, the same nearest-first order. About ten times faster per frame."""

    prompts = dict(bboxes=np.array([mask_box(mask)], dtype=np.float64), cls=np.array([0]))
    image = np.ascontiguousarray(frame[..., ::-1])
    if isinstance(detector.predictor, predictor_class):
        # `YOLOE.predict` deep-copies the model on every call (about a second a frame); once the predictor
        # exists only the prompt changes, so it is handed the new prompt and called directly.
        detector.predictor.set_prompts(prompts)
        result = detector.predictor(source=image, stream=False)[0]
    else:
        result = detector.predict(image, visual_prompts=prompts, predictor=predictor_class, retina_masks=True,
                                  conf=confidence, verbose=False)[0]
    if result.masks is None:
        return []

    masks = result.masks.data.cpu().numpy() > 0.5
    confidences = result.boxes.conf.cpu().numpy()
    if masks.shape[1:] != mask.shape:
        masks = np.stack([cv2.resize(m.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool) for m in masks])

    target_area, kept = int(mask.sum()), []
    for index in np.argsort(-confidences):
        candidate = masks[index]
        area = int(candidate.sum())
        if confidences[index] < confidence or area < MIN_AREA_RATIO * target_area:
            continue
        if int((candidate & mask).sum()) > TARGET_OVERLAP * min(area, target_area):
            continue
        if any(int((candidate & other).sum()) > DUPLICATE_OVERLAP * min(area, int(other.sum())) for other, _ in kept):
            continue
        kept.append((candidate, float(confidences[index])))

    target_centre = mask_centre(mask)
    kept.sort(key=lambda entry: float(np.hypot(*np.subtract(mask_centre(entry[0]), target_centre))))
    return kept


def mask_centre(mask):
    """Mask box centre in the frame's own pixels."""

    x1, y1, x2, y2 = mask_box(mask)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def centre_at_1024(mask):
    """Mask box centre in pixels at the 1024 working resolution, claim_3's distance unit."""

    scale = 1024.0 / max(mask.shape)
    x1, y1, x2, y2 = mask_box(mask)
    return (x1 + x2) / 2.0 * scale, (y1 + y2) / 2.0 * scale


def spread(positions, cap):
    """`cap` positions spaced evenly across `positions`; all of them when cap <= 0."""

    if cap <= 0 or len(positions) <= cap:
        return positions
    picks = np.linspace(0, len(positions) - 1, cap).round().astype(int)
    return [positions[index] for index in sorted(set(picks.tolist()))]


def save_overlay(path, frame, mask, distractors):
    """The frame with the target outlined in green and the detected distractors in red, for inspection."""

    image = np.ascontiguousarray(frame[..., ::-1])
    for candidate, _ in distractors:
        contours, _ = cv2.findContours(candidate.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, (0, 0, 255), 3)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (0, 255, 0), 3)
    scale = 960.0 / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])


@torch.inference_mode()
def foreground_tokens(encode, crops, crop_masks):
    """Each crop's foreground patch tokens under one backbone, as claim_3's `entity_tokens` takes them."""

    tokens_per_crop = []
    for start in range(0, len(crops), CHUNK):
        patch_tokens = encode(crops[start:start + CHUNK])
        grid = round(patch_tokens.shape[1] ** 0.5)
        masks = torch.from_numpy(crop_masks[start:start + CHUNK]).unsqueeze(1).to(patch_tokens.device).float()
        foreground = (F.interpolate(masks, size=(grid, grid), mode="nearest") > 0.5).flatten(1)
        tokens_per_crop.extend(tokens[keep].clone() for tokens, keep in zip(patch_tokens, foreground))
        del patch_tokens
    return tokens_per_crop


def evaluate_trajectory(C3, crop_around_masks, anchor_size_pixels, detect, backbones, data,
                        trajectory, arguments, already, overlay_path):
    """Samples for one clip: {backbone: [(distance, label, bi, uni, frame offset)]}, plus what was detected.
    Frames in `already` were scanned by an earlier (capped) run and are not scanned again."""

    data.initialize(trajectory, arguments.max_frames)
    frames, boxes, occlusions = data.frames, data.bboxes_norm, data.occlusions
    if len(frames) < 2 or float(boxes[0][2]) <= 0:
        return {}, {}

    area_floor = anchor_size_pixels(boxes[0], frames[0].shape)
    anchor_mask = target_mask(data, 0)
    anchor_centre = centre_at_1024(anchor_mask)

    crop_frames, crop_sources, groups, detections = [frames[0]], [anchor_mask], [], {}
    visible = [t for t in range(1, len(frames)) if occlusions[t] < 0.5 and float(boxes[t][2]) > 0]
    scored = [t for t in spread(visible, arguments.frame_cap) if t not in already]
    for t in scored:
        mask = target_mask(data, t)
        if not mask.any():
            continue
        found = detect(frames[t], mask)
        detections[t] = [(mask_box(candidate), confidence, int(candidate.sum())) for candidate, confidence in found]
        if overlay_path is not None and scored and t == scored[len(scored) // 2]:
            save_overlay(overlay_path, frames[t], mask, found)
        if not found:
            continue
        found = found[:N_DISTRACTORS]                    # already ordered nearest first

        candidates = [mask] + [candidate for candidate, _ in found]
        distances = [float(np.hypot(*(np.subtract(centre_at_1024(candidate), anchor_centre)))) for candidate in candidates]
        groups.append((t, len(crop_frames), len(candidates), distances))
        crop_frames.extend([frames[t]] * len(candidates))
        crop_sources.extend(candidates)

    if not groups:
        return {}, detections

    # `crop_around_masks` binarises at > 0 after resizing, so a boolean mask goes in as -0.5 / +0.5.
    crops, crop_masks = [], []
    for frame, mask in zip(crop_frames, crop_sources):
        crop, crop_mask = crop_around_masks(frame[None], (mask.astype(np.float32) - 0.5)[None], CROP_SIZE, PAD_RATIO, area_floor)
        crops.append(crop[0])
        crop_masks.append(crop_mask[0])
    crops, crop_masks = np.stack(crops), np.stack(crop_masks)

    samples = {}
    for name, encode in backbones.items():
        tokens = foreground_tokens(encode, crops, crop_masks)
        rows = []
        for t, start, count, distances in groups:
            pairs = [C3.chamfer_scores(tokens[0], tokens[start + offset]) for offset in range(count)]
            if any(np.isnan(bi) for _, bi in pairs):
                continue
            rows.extend((distances[offset], 1 if offset == 0 else 0, pairs[offset][1], pairs[offset][0], t) for offset in range(count))
        samples[name] = rows
        del tokens
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return samples, detections


def save(path, state):
    temporary = path.with_suffix(".pkl.tmp")
    temporary.write_bytes(pickle.dumps(state))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--frame-cap", type=int, default=0, help="scored frames per clip, spread evenly; 0 = all")
    parser.add_argument("--overlays", type=int, default=20, help="clips to save one inspection frame for")
    parser.add_argument("--detector", choices=["sam3", "yoloe"], default="sam3")
    parser.add_argument("--confidence", type=float, default=0.0, help="detector score floor; 0 = 0.5 for SAM 3, 0.25 for YOLOE")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--selection", default=str(MOSE / "selection.json"))
    arguments = parser.parse_args()
    sys.argv = sys.argv[:1]

    os.chdir(THESIS)                     # claim_3 names its SAM 3 config and weights relative to it
    import claim_3 as C3
    from omegaconf import OmegaConf
    from src.offline_training.dataset_encoders import anchor_size_pixels, crop_around_masks
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    trajectories = json.load(open(arguments.selection))["trajectories"]
    trajectories = [t for t in trajectories if (MOSE / "sequences" / t["video"] / "sequence").is_file()]
    if arguments.limit:
        trajectories = trajectories[:arguments.limit]
    extract_masks({t["video"] for t in trajectories})

    out_dir = Path(arguments.out_dir or MOSE / ("claim_3" if arguments.detector == "sam3" else "claim_3_yoloe"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.pkl"
    state = pickle.loads(results_path.read_bytes()) if results_path.exists() else {
        "results_bi": {}, "results_uni": {}, "per_traj": {}, "done": [], "meta": {}, "detections": {}}
    results_bi, results_uni = defaultdict(list, state["results_bi"]), defaultdict(list, state["results_uni"])
    done = set(state["done"])
    # `done` clips were scanned on at least a capped subset of their frames; `complete` ones on every frame
    # where the target is visible. A run with --frame-cap 0 tops the capped clips up with their missing frames.
    complete = set(state.get("complete", []))
    finished = complete if arguments.frame_cap <= 0 else done
    print(f"claim_3 on MOSEv2: {len(trajectories)} clips, {len(done)} scored, {len(complete)} on every frame", flush=True)

    backbones = C3.load_backbones(OmegaConf.create({"sam3_vision_config": "conf/sam3_vision_config.json", "sam3_input": SAM3_INPUT}))
    if arguments.detector == "sam3":
        processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=arguments.confidence or CONFIDENCE)
        detect = lambda frame, mask: detect_distractors(processor, frame, mask)
    else:
        from ultralytics import YOLOE
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
        detector = YOLOE(os.environ.get("YOLOE_WEIGHTS", str(THESIS / "yoloe-11l-seg.pt")))
        detect = lambda frame, mask: detect_distractors_yoloe(detector, YOLOEVPSegPredictor, arguments.confidence or 0.25, frame, mask)
    data = MoseData()

    for position, trajectory in enumerate(tqdm(trajectories, desc="re-id", mininterval=30)):
        key = f"{trajectory['video']}_{trajectory['object_id']}_{trajectory['anchor_frame']}"
        if key in finished:
            continue
        earlier = state["detections"].get(key, {})
        overlay_path = out_dir / "overlays" / f"{key}.jpg" if position < arguments.overlays and key not in done else None
        samples, detections = evaluate_trajectory(C3, crop_around_masks, anchor_size_pixels, detect, backbones, data,
                                                  trajectory, arguments, set(earlier), overlay_path)
        detections = {**earlier, **detections}

        for name, rows in samples.items():
            results_bi[name].extend((distance, label, bi, key, t) for distance, label, bi, _, t in rows)
            results_uni[name].extend((distance, label, uni, key, t) for distance, label, _, uni, t in rows)
        if key not in done:
            state["per_traj"][key] = {name: C3.auc([(distance, label, bi) for distance, label, bi, _, _ in rows]) for name, rows in samples.items()}

        _, width, height, record = data.tracks[trajectory["video"]]
        anchor = record[trajectory["object_id"]][trajectory["anchor_frame"]]
        state["meta"][key] = {
            "video": trajectory["video"], "object_id": trajectory["object_id"], "anchor_frame": trajectory["anchor_frame"],
            "n_absent": trajectory["n_absent"], "absent_frames": trajectory["absent_frames"],
            "mask_area_1024": anchor[4] * (1024.0 / max(width, height)) ** 2,
            "frames_with_detections": sum(1 for found in detections.values() if found), "frames_scanned": len(detections)}
        state["detections"][key] = detections
        done.add(key)
        if arguments.frame_cap <= 0:
            complete.add(key)
        state.update(results_bi=dict(results_bi), results_uni=dict(results_uni), done=sorted(done), complete=sorted(complete))
        save(results_path, state)

    for name in results_bi:
        print(f"  {name:11s} bi={C3.auc(results_bi[name]):.3f}   uni={C3.auc(results_uni[name]):.3f}   (n={len(results_bi[name])})", flush=True)


if __name__ == "__main__":
    main()
