"""claim_3 on OVIS: is an encoder's foreground similarity to the anchor a usable re-ID signal?

Same question and scoring as thesis-project/notebooks/claim_3.py (crop each candidate around its mask, take
its foreground patch tokens, chamfer-match them against the anchor's), on a dataset where nothing has to be
predicted: OVIS annotates every instance with a MASK, an identity, one of 25 CATEGORIES and a per-frame
OCCLUSION level (no / slight / severe), and an instance that is fully hidden has no mask on that frame.

  * TRAJECTORIES are every annotated instance -- not only the ones that disappear and come back -- that has a
    clean anchor: its first frame flagged `no_occlusion` with a mask of at least `MIN_AREA` px^2 at 1024 and
    a box `BORDER_INSET` px clear of every frame edge (PersonPath's anchor filter).
  * With `--occluded-anchors`, each instance is ALSO scored from an occluded anchor, its first frame flagged slight or severe occlusion
    that passes the same size and border rules, as a separate trajectory (`anchor_occlusion` in its meta), so
    the effect of an occluded anchor can be read on the same objects.
  * Every later frame on which the target's mask is at least `MIN_AREA` is scanned; `--stride 2 --max-frames 300`
    scans every second frame of the 300 that follow the anchor.
  * DISTRACTORS are ground truth: the other instances of the target's CATEGORY on that frame with a mask of
    at least `MIN_AREA`, the `N_DISTRACTORS` closest to the target (box centres). A frame without one is not
    scored.

The checkpoint has claim_3's layout (`results_bi`, `results_uni`) plus, per trajectory, its category and
absences, and per scored frame the target's occlusion level, its area and how many distractors were available.
OVIS is annotated at a reduced frame rate; frame offsets are in annotated frames.

    python notebooks/claim_3_ovis.py [--limit-videos 5] [--count]
"""

import argparse
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch.nn.functional as F

from claim_3_mosev2 import CHUNK, CROP_SIZE, PAD_RATIO, SAM3_INPUT, THESIS, save

REPO = Path(__file__).resolve().parent.parent
OVIS = REPO / "data" / "ovis"
SEQUENCES = Path(os.environ.get("OVIS_SEQUENCES", OVIS / "sequences"))   # a local copy is far faster than the volume

N_DISTRACTORS = 4          # the target and its four closest distractors
MIN_AREA = 1250.0          # mask area, px^2 at the 1024 working resolution, of the anchor and of every scored
                           # target and distractor
BORDER_INSET = 8.0         # px at 1024 the anchor box keeps clear of every frame edge


CLEAN = ("no_occlusion",)
OCCLUDED = ("slight_occlusion", "severe_occlusion")


def trajectories_of(video, instances, levels=CLEAN):
    """Every instance of one video with an anchor -- its first frame whose occlusion label is in `levels` and
    that passes the size and border rules: [(instance, anchor frame)], and why the others fell out."""

    width, height = video["width"], video["height"]
    scale = 1024.0 / max(width, height)
    inset = BORDER_INSET / scale
    kept, dropped = [], Counter()
    for instance in instances:
        if instance.get("iscrowd"):
            dropped["crowd"] += 1
            continue
        anchor = None
        for index, segmentation in enumerate(instance["segmentations"]):
            if segmentation is None or instance["occlusion"][index] not in levels:
                continue
            x, y, w, h = instance["bboxes"][index]
            if instance["areas"][index] * scale * scale < MIN_AREA:
                continue
            if x < inset or y < inset or x + w > width - inset or y + h > height - inset:
                continue
            anchor = index
            break
        if anchor is None:
            dropped["no clean anchor"] += 1
        else:
            kept.append((instance, anchor))
    return kept, dropped


OCCLUSION = {"no_occlusion": 0, "slight_occlusion": 1, "severe_occlusion": 2}


@torch.inference_mode()
def tokens_and_maps(encode, crops, crop_masks):
    """Each crop's foreground patch tokens under one backbone (what the chamfer scores are computed from), and,
    for every crop after the first, its ANCHOR-SIMILARITY MAP against the first crop's foreground:
    (grid, grid, 2) float16, channel 0 each foreground patch's best cosine similarity to an anchor foreground
    patch, channel 1 the same for the background patches -- the calibrator CNN's input. Also the mean of
    channel 0 over the foreground (the unidirectional chamfer score), NaN without foreground."""

    tokens_per_crop, maps, means, anchor = [], [], [], None
    for start in range(0, len(crops), CHUNK):
        patch_tokens = encode(crops[start:start + CHUNK])
        grid = round(patch_tokens.shape[1] ** 0.5)
        masks = torch.from_numpy(crop_masks[start:start + CHUNK]).unsqueeze(1).to(patch_tokens.device).float()
        foreground = (F.interpolate(masks, size=(grid, grid), mode="nearest") > 0.5).flatten(1)
        tokens_per_crop.extend(tokens[keep].clone() for tokens, keep in zip(patch_tokens, foreground))
        if anchor is None:
            anchor = F.normalize(tokens_per_crop[0].float(), dim=-1)
        if len(anchor):
            best = (F.normalize(patch_tokens.float(), dim=-1) @ anchor.T).amax(dim=-1)
        else:
            best = torch.zeros(patch_tokens.shape[:2], device=patch_tokens.device)
        support = foreground.sum(1)
        mean = (best * foreground).sum(1) / support.clamp(min=1)
        mean[(support == 0) | (len(anchor) == 0)] = float("nan")
        both = torch.stack([best * foreground, best * ~foreground], dim=-1)
        maps.append(both.reshape(len(both), grid, grid, 2).to(torch.float16).cpu().numpy())
        means.append(mean.float().cpu().numpy())
        del patch_tokens
    return tokens_per_crop, np.concatenate(maps)[1:], np.concatenate(means)[1:]


def centre(box):
    return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0


def evaluate_trajectory(C3, crop_around_masks, anchor_size_pixels, decode, backbones, frames, video, instance, anchor, peers, stride=1, max_frames=0):
    """Samples for one instance: {backbone: [(distance, label, bi, uni, frame offset)]}, plus each scanned frame."""

    width, height = video["width"], video["height"]
    scale = 1024.0 / max(width, height)
    large = lambda other, index: other["segmentations"][index] is not None and other["areas"][index] * scale * scale >= MIN_AREA

    anchor_box = instance["bboxes"][anchor]
    area_floor = anchor_size_pixels(np.array([anchor_box[0] / width, anchor_box[1] / height, anchor_box[2] / width, anchor_box[3] / height]), frames[anchor].shape)
    anchor_centre = np.multiply(centre(anchor_box), scale)

    crop_frames, crop_sources, groups, frame_info = [frames[anchor]], [decode(instance["segmentations"][anchor])], [], {}
    end = len(frames) if not max_frames else min(len(frames), anchor + max_frames + 1)
    for index in range(anchor + stride, end, stride):
        if not large(instance, index):
            continue
        target_box = instance["bboxes"][index]
        others = [other for other in peers if large(other, index)]
        others.sort(key=lambda other: float(np.hypot(*np.subtract(centre(other["bboxes"][index]), centre(target_box)))))
        offset = index - anchor
        frame_info[offset] = (len(others), instance["occlusion"][index], instance["areas"][index] * scale * scale)
        if not others:
            continue
        candidates = [instance] + others[:N_DISTRACTORS]
        distances = [float(np.hypot(*(np.multiply(centre(candidate["bboxes"][index]), scale) - anchor_centre))) for candidate in candidates]
        groups.append((offset, len(crop_frames), len(candidates), distances))
        crop_frames.extend([frames[index]] * len(candidates))
        crop_sources.extend(decode(candidate["segmentations"][index]) for candidate in candidates)

    if not groups:
        return {}, frame_info, None

    # `crop_around_masks` binarises at > 0 after resizing, so a boolean mask goes in as -0.5 / +0.5.
    crops, crop_masks = [], []
    for frame, mask in zip(crop_frames, crop_sources):
        crop, crop_mask = crop_around_masks(frame[None], (mask.astype(np.float32) - 0.5)[None], CROP_SIZE, PAD_RATIO, area_floor)
        crops.append(crop[0])
        crop_masks.append(crop_mask[0])
    crops, crop_masks = np.stack(crops), np.stack(crop_masks)

    samples, maps = {}, {}
    for name, encode in backbones.items():
        tokens, similarity, mean = tokens_and_maps(encode, crops, crop_masks)
        maps[name] = (similarity, mean)
        rows = []
        for offset, start, count, distances in groups:
            pairs = [C3.chamfer_scores(tokens[0], tokens[start + position]) for position in range(count)]
            if any(np.isnan(bi) for _, bi in pairs):
                continue
            rows.extend((distances[position], 1 if position == 0 else 0, pairs[position][1], pairs[position][0], offset) for position in range(count))
        samples[name] = rows
        del tokens
    candidates = np.array([(1 if position == 0 else 0, offset, OCCLUSION[frame_info[offset][1]], number)
                           for number, (offset, _, count, _) in enumerate(groups) for position in range(count)], np.int32)
    return samples, frame_info, (maps, candidates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-videos", type=int, default=0)
    parser.add_argument("--count", action="store_true", help="only report how many trajectories qualify")
    parser.add_argument("--stride", type=int, default=1, help="scan every n-th frame after the anchor")
    parser.add_argument("--max-frames", type=int, default=0, help="scan at most this many frames after the anchor (0 = all)")
    parser.add_argument("--occluded-anchors", action="store_true", help="also score each instance from an occluded anchor")
    parser.add_argument("--out-dir", default=str(OVIS / "claim_3"))
    arguments = parser.parse_args()
    sys.argv = sys.argv[:1]

    annotations = json.load(open(OVIS / "annotations_train.json"))
    categories = {category["id"]: category["name"] for category in annotations["categories"]}
    by_video = defaultdict(list)
    for instance in annotations["annotations"]:
        by_video[instance["video_id"]].append(instance)

    if arguments.count:
        kept, dropped, per_category = 0, Counter(), Counter()
        for video in annotations["videos"]:
            chosen, missing = trajectories_of(video, by_video[video["id"]])
            kept += len(chosen)
            dropped += missing
            per_category.update(categories[instance["category_id"]] for instance, _ in chosen)
        print(f"{kept} trajectories with a clean anchor; dropped: {dict(dropped)}")
        print(per_category.most_common())
        return

    os.chdir(THESIS)                     # claim_3 names its SAM 3 config and weights relative to it
    import claim_3 as C3
    from decord import VideoReader, cpu
    from omegaconf import OmegaConf
    from pycocotools import mask as mask_utils
    from src.offline_training.dataset_encoders import anchor_size_pixels, crop_around_masks

    decode = lambda segmentation: mask_utils.decode(segmentation).astype(bool)
    videos = [video for video in annotations["videos"]
              if (SEQUENCES / video["file_names"][0].split("/")[0] / "sequence").is_file()]
    if arguments.limit_videos:
        videos = videos[:arguments.limit_videos]

    out_dir = Path(arguments.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.pkl"
    state = pickle.loads(results_path.read_bytes()) if results_path.exists() else {
        "results_bi": {}, "results_uni": {}, "done": [], "meta": {}, "frames": {}}
    results_bi, results_uni = defaultdict(list, state["results_bi"]), defaultdict(list, state["results_uni"])
    done, done_occluded = set(state["done"]), set(state.get("done_occluded", []))   # per anchor kind
    print(f"claim_3 on OVIS: {len(videos)} videos on disk, {len(done)} already scored", flush=True)

    maps_root = out_dir / "maps"
    names = [video["file_names"][0].split("/")[0] for video in sorted(annotations["videos"], key=lambda video: video["id"])]
    for backbone in ("pe_spatial", "pe_sam3", "hiera_mae", "hiera_sam"):
        (maps_root / backbone).mkdir(parents=True, exist_ok=True)
        (maps_root / backbone / "videos.json").write_text(json.dumps(names))

    backbones = C3.load_backbones(OmegaConf.create({"sam3_vision_config": "conf/sam3_vision_config.json", "sam3_input": SAM3_INPUT}))

    for video in tqdm(sorted(videos, key=lambda video: video["length"]), desc="re-id", mininterval=30):
        name = video["file_names"][0].split("/")[0]
        kinds = [levels for levels, finished in ((CLEAN, done), (OCCLUDED, done_occluded)) if name not in finished and (levels is CLEAN or arguments.occluded_anchors)]
        have_maps = all((maps_root / backbone / (name + ".npz")).exists() for backbone in backbones)
        if not kinds and have_maps:
            continue
        rescore = bool(kinds)               # a video scored before the maps were kept is run again for its maps only
        kinds = kinds or [CLEAN]
        kept = defaultdict(lambda: defaultdict(list))
        chosen = [pair for levels in kinds for pair in trajectories_of(video, by_video[video["id"]], levels)[0]]
        if chosen:
            reader = VideoReader(str(SEQUENCES / name / "color.mp4"), ctx=cpu(0), num_threads=16)
            frames = reader.get_batch(range(video["length"]))
            frames = (frames.cpu().numpy() if hasattr(frames, "cpu") else frames.asnumpy())[:, :video["height"], :video["width"]]
        for instance, anchor in chosen:
            key = f"{name}_{instance['id']}_{anchor}"
            peers = [other for other in by_video[video["id"]]
                     if other["id"] != instance["id"] and other["category_id"] == instance["category_id"] and not other.get("iscrowd")]
            samples, frame_info, similarity = evaluate_trajectory(C3, crop_around_masks, anchor_size_pixels, decode, backbones, frames,
                                                                  video, instance, anchor, peers, arguments.stride, arguments.max_frames)
            if similarity is not None:
                maps, candidates = similarity
                for backbone, (grids, mean) in maps.items():
                    store = kept[backbone]
                    base = int(store["group"][-1].max()) + 1 if store["group"] else 0
                    store["maps"].append(grids); store["uni"].append(mean); store["label"].append(candidates[:, 0])
                    store["offset"].append(candidates[:, 1]); store["occlusion"].append(candidates[:, 2])
                    store["group"].append(candidates[:, 3] + base)
                    store["object"].append(np.full(len(candidates), len(store["keys"]), np.int32))
                    store["keys"].append(key); store["categories"].append(categories[instance["category_id"]])
            if not rescore:
                continue
            for backbone, rows in samples.items():
                results_bi[backbone].extend((distance, label, bi, key, t) for distance, label, bi, _, t in rows)
                results_uni[backbone].extend((distance, label, uni, key, t) for distance, label, _, uni, t in rows)
            present = [segmentation is not None for segmentation in instance["segmentations"]]
            last = len(present) - 1 - present[::-1].index(True)
            state["meta"][key] = {"video": name, "instance": instance["id"], "category": categories[instance["category_id"]],
                                  "anchor_frame": anchor, "anchor_occlusion": instance["occlusion"][anchor], "peers": len(peers),
                                  "absent_frames": [index for index in range(anchor + 1, last) if not present[index]],
                                  "anchor_area_1024": instance["areas"][anchor] * (1024.0 / max(video["width"], video["height"])) ** 2}
            state["frames"][key] = frame_info
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if rescore:
            done.add(name)
            if arguments.occluded_anchors:
                done_occluded.add(name)
            state.update(results_bi=dict(results_bi), results_uni=dict(results_uni), done=sorted(done), done_occluded=sorted(done_occluded))
            save(results_path, state)
        for backbone in backbones:                       # reid_maps_ovis.py's layout, one directory per encoder
            store = kept[backbone]
            stack = lambda field, kind: np.concatenate(store[field]).astype(kind) if store[field] else np.zeros((0,), kind)
            temporary = maps_root / backbone / (name + ".tmp.npz")
            np.savez(temporary, maps=np.concatenate(store["maps"]) if store["maps"] else np.zeros((0, 32, 32, 2), np.float16),
                     label=stack("label", np.uint8), group=stack("group", np.int32), object=stack("object", np.int32),
                     offset=stack("offset", np.int16), occlusion=stack("occlusion", np.uint8), uni=stack("uni", np.float32),
                     keys=np.array(store["keys"]), categories=np.array(store["categories"]))
            temporary.replace(maps_root / backbone / (name + ".npz"))

    for backbone in results_uni:
        print(f"  {backbone:11s} uni={C3.auc(results_uni[backbone]):.3f}   bi={C3.auc(results_bi[backbone]):.3f}   (n={len(results_uni[backbone])})", flush=True)


if __name__ == "__main__":
    main()
