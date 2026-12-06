"""claim_3 on MOSEv2 at a fixed stride, with the detections and the anchor-similarity maps kept.

claim_3_mosev2.py scored 30 frames a clip, spread evenly. This run scores every `--stride`-th frame after the
anchor on which the target is visible (as claim_3_ovis.py does), so the number of scored frames follows the
clip's length and the offset from the anchor means the same thing in every clip.

Two things are stored that the first run threw away:

  * SAM 3's DETECTIONS, masks included: `<detections>/<clip>.pkl`, {frame offset: [(RLE mask, score)]},
    closest to the target first, after claim_3_mosev2's overlap, size and duplicate filters. SAM 3 is the
    only detector in the loop and runs once per frame; a clip whose file exists is not detected again, so
    another encoder, a calibrator or a re-run costs no detection.
  * The ANCHOR-SIMILARITY MAPS (claim_3_ovis.tokens_and_maps): `<out>/maps/<backbone>/<clip>.npz` with
    maps (n, grid, grid, 2) float16, label (1 = target), group (scored-frame id), offset (frames since the
    anchor), uni (the chamfer score, NaN without foreground).

`results.pkl` keeps claim_3_mosev2's layout (`results_bi`, `results_uni`, `meta`, `detections` as boxes), so
claim_3_mosev2_masa.py and the analyses read it unchanged.

    python notebooks/claim_3_mosev2_stride.py --limit 750 --stride 2
"""

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines_mosev2 import MOSE, THESIS, MoseData, extract_masks
from claim_3_mosev2 import (CONFIDENCE, CROP_SIZE, N_DISTRACTORS, PAD_RATIO, SAM3_INPUT, centre_at_1024,
                            detect_distractors, mask_box, save, save_overlay, target_mask)
from claim_3_ovis import tokens_and_maps


def detections_of(path, detect, data, frames, offsets, overlay_path):
    """{offset: (target mask, [(distractor mask, score)])} for the clip's scored frames, from `path` when it
    exists and from the detector (then written to `path`) when it does not."""

    from pycocotools import mask as mask_utils

    stored = pickle.loads(path.read_bytes()) if path.exists() else None
    found_at, packed = {}, {}
    for t in offsets:
        mask = target_mask(data, t)
        if not mask.any():
            continue
        if stored is not None:
            found = [(mask_utils.decode(rle).astype(bool), score) for rle, score in stored.get(t, [])]
        else:
            found = detect(frames[t], mask)
            packed[t] = [(mask_utils.encode(np.asfortranarray(candidate.astype(np.uint8))), score) for candidate, score in found]
            if overlay_path is not None and t == offsets[len(offsets) // 2]:
                save_overlay(overlay_path, frames[t], mask, found)
        found_at[t] = (mask, found)
    if stored is None:
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(packed))
        temporary.replace(path)
    return found_at


def evaluate_clip(C3, crop_around_masks, anchor_size_pixels, detect, backbones, data, trajectory, arguments, cache, overlay_path):
    """One clip: ({backbone: rows}, {offset: [(box, score, area)]}, {backbone: map arrays})."""

    data.initialize(trajectory, arguments.max_frames)
    frames, boxes, occlusions = data.frames, data.bboxes_norm, data.occlusions
    if len(frames) < 2 or float(boxes[0][2]) <= 0:
        return {}, {}, {}

    area_floor = anchor_size_pixels(boxes[0], frames[0].shape)
    anchor_mask = target_mask(data, 0)
    anchor_centre = centre_at_1024(anchor_mask)
    offsets = [t for t in range(arguments.stride, len(frames), arguments.stride) if occlusions[t] < 0.5 and float(boxes[t][2]) > 0]
    found_at = detections_of(cache, detect, data, frames, offsets, overlay_path) if offsets else {}

    crop_frames, crop_sources, groups, detections = [frames[0]], [anchor_mask], [], {}
    for t, (mask, found) in found_at.items():
        detections[t] = [(mask_box(candidate), confidence, int(candidate.sum())) for candidate, confidence in found]
        if not found:
            continue
        candidates = [mask] + [candidate for candidate, _ in found[:N_DISTRACTORS]]     # ordered nearest first
        distances = [float(np.hypot(*(np.subtract(centre_at_1024(candidate), anchor_centre)))) for candidate in candidates]
        groups.append((t, len(crop_frames), len(candidates), distances))
        crop_frames.extend([frames[t]] * len(candidates))
        crop_sources.extend(candidates)
    if not groups:
        return {}, detections, {}

    # `crop_around_masks` binarises at > 0 after resizing, so a boolean mask goes in as -0.5 / +0.5.
    crops, crop_masks = [], []
    for frame, mask in zip(crop_frames, crop_sources):
        crop, crop_mask = crop_around_masks(frame[None], (mask.astype(np.float32) - 0.5)[None], CROP_SIZE, PAD_RATIO, area_floor)
        crops.append(crop[0])
        crop_masks.append(crop_mask[0])
    crops, crop_masks = np.stack(crops), np.stack(crop_masks)

    label = np.concatenate([[1] + [0] * (count - 1) for _, _, count, _ in groups]).astype(np.uint8)
    group = np.concatenate([[index] * count for index, (_, _, count, _) in enumerate(groups)]).astype(np.int32)
    offset = np.concatenate([[t] * count for t, _, count, _ in groups]).astype(np.int16)

    samples, maps = {}, {}
    for name, encode in backbones.items():
        tokens, similarity, mean = tokens_and_maps(encode, crops, crop_masks)
        maps[name] = dict(maps=similarity, label=label, group=group, offset=offset, uni=mean.astype(np.float32))
        rows = []
        for t, start, count, distances in groups:
            pairs = [C3.chamfer_scores(tokens[0], tokens[start + position]) for position in range(count)]
            if any(np.isnan(bi) for _, bi in pairs):
                continue
            rows.extend((distances[position], 1 if position == 0 else 0, pairs[position][1], pairs[position][0], t) for position in range(count))
        samples[name] = rows
        del tokens
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return samples, detections, maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=750, help="clips, in the selection's order")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--overlays", type=int, default=20)
    parser.add_argument("--out-dir", default=str(MOSE / "claim_3"))
    parser.add_argument("--detections", default="", help="default: <mosev2>/detections_sam3_stride<stride>")
    parser.add_argument("--selection", default=str(MOSE / "selection.json"))
    arguments = parser.parse_args()
    sys.argv = sys.argv[:1]

    os.chdir(THESIS)                     # claim_3 names its SAM 3 config and weights relative to it
    import claim_3 as C3
    from omegaconf import OmegaConf
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    from src.offline_training.dataset_encoders import anchor_size_pixels, crop_around_masks

    trajectories = json.load(open(arguments.selection))["trajectories"]
    trajectories = [t for t in trajectories if (MOSE / "sequences" / t["video"] / "sequence").is_file()]
    if arguments.limit:
        trajectories = trajectories[:arguments.limit]
    extract_masks({t["video"] for t in trajectories})

    out_dir = Path(arguments.out_dir)
    cache_dir = Path(arguments.detections or MOSE / f"detections_sam3_stride{arguments.stride}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.pkl"
    state = pickle.loads(results_path.read_bytes()) if results_path.exists() else {
        "results_bi": {}, "results_uni": {}, "done": [], "meta": {}, "detections": {},
        "stride": arguments.stride, "max_frames": arguments.max_frames}
    results_bi, results_uni = defaultdict(list, state["results_bi"]), defaultdict(list, state["results_uni"])
    done = set(state["done"])
    print(f"claim_3 on MOSEv2, stride {arguments.stride}: {len(trajectories)} clips, {len(done)} done", flush=True)

    backbones = C3.load_backbones(OmegaConf.create({"sam3_vision_config": "conf/sam3_vision_config.json", "sam3_input": SAM3_INPUT}))
    processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=CONFIDENCE)
    detect = lambda frame, mask: detect_distractors(processor, frame, mask)
    data = MoseData()
    for name in backbones:
        (out_dir / "maps" / name).mkdir(parents=True, exist_ok=True)

    for position, trajectory in enumerate(tqdm(trajectories, desc="re-id", mininterval=30)):
        key = f"{trajectory['video']}_{trajectory['object_id']}_{trajectory['anchor_frame']}"
        if key in done:
            continue
        overlay_path = out_dir / "overlays" / f"{key}.jpg" if position < arguments.overlays else None
        samples, detections, maps = evaluate_clip(C3, crop_around_masks, anchor_size_pixels, detect, backbones, data,
                                                  trajectory, arguments, cache_dir / f"{key}.pkl", overlay_path)
        for name, rows in samples.items():
            results_bi[name].extend((distance, label, bi, key, t) for distance, label, bi, _, t in rows)
            results_uni[name].extend((distance, label, uni, key, t) for distance, label, _, uni, t in rows)
        for name, arrays in maps.items():
            temporary = out_dir / "maps" / name / f"{key}.tmp.npz"
            np.savez(temporary, **arrays)
            temporary.replace(out_dir / "maps" / name / f"{key}.npz")

        _, width, height, record = data.tracks[trajectory["video"]]
        anchor = record[trajectory["object_id"]][trajectory["anchor_frame"]]
        state["meta"][key] = {
            "video": trajectory["video"], "object_id": trajectory["object_id"], "anchor_frame": trajectory["anchor_frame"],
            "n_absent": trajectory["n_absent"], "absent_frames": trajectory["absent_frames"],
            "n_frames_video": trajectory["n_frames_video"],
            "mask_area_1024": anchor[4] * (1024.0 / max(width, height)) ** 2,
            "frames_with_detections": sum(1 for found in detections.values() if found), "frames_scanned": len(detections)}
        state["detections"][key] = detections
        done.add(key)
        state.update(results_bi=dict(results_bi), results_uni=dict(results_uni), done=sorted(done))
        save(results_path, state)

    for name in results_bi:
        print(f"  {name:11s} bi={C3.auc(results_bi[name]):.3f}   uni={C3.auc(results_uni[name]):.3f}   (n={len(results_bi[name])})", flush=True)


if __name__ == "__main__":
    main()
