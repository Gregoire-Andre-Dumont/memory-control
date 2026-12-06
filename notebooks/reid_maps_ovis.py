"""Anchor-similarity maps on OVIS, for training the calibrator CNN as a re-ID scorer.

claim_3_ovis.py scores a candidate by ONE number: the mean, over its foreground patches, of each patch's
best cosine similarity to the anchor's foreground (unidirectional chamfer). This script keeps the map that
number is the mean of -- thesis-project's `similarity_feature_map`, the calibrator's input on PersonPath:
(32, 32, 2), channel 0 each FOREGROUND patch's best similarity to the anchor foreground, channel 1 the same
for the BACKGROUND patches of the candidate's crop -- so a CNN can be trained on it (reid_cnn_ovis.py).

Only the Perception Encoder (pe_spatial) is run. Trajectories, frames and candidates are claim_3_ovis.py's:
every instance with a clean anchor, every `--stride`-th of the `--max-frames` frames after it on which the
target's mask is at least MIN_AREA, the target plus its N_DISTRACTORS closest same-category instances.

The forward pass is fed in parallel: `--workers` processes decode the videos and cut the crops, the GPU only
encodes, `--chunk` crops at a time.

One file per video, `<out>/<video>.npz`:
    maps (n, 32, 32, 2) float16    label (n,) 1 = target    group (n,) scored-frame id within the file
    object (n,) index into `keys`  offset (n,) frames since the anchor    occlusion (n,) of the TARGET on that
    frame, 0 none / 1 slight / 2 severe    uni (n,) the chamfer score, NaN when the crop has no foreground patch
    keys, categories (per object)

    python notebooks/reid_maps_ovis.py --videos 100 --stride 2 --max-frames 300
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claim_3_mosev2 import CROP_SIZE, PAD_RATIO, THESIS
from claim_3_ovis import MIN_AREA, N_DISTRACTORS, OVIS, SEQUENCES, centre, trajectories_of

OCCLUSION = {"no_occlusion": 0, "slight_occlusion": 1, "severe_occlusion": 2}


class Crops(IterableDataset):
    """One item per trajectory: its anchor crop followed by every candidate crop, cut on a worker process."""

    def __init__(self, videos, by_video, stride, max_frames):
        self.videos, self.by_video, self.stride, self.max_frames = videos, by_video, stride, max_frames

    def __iter__(self):
        from decord import VideoReader, cpu
        from pycocotools import mask as mask_utils
        from src.offline_training.dataset_encoders import anchor_size_pixels, crop_around_masks

        worker = get_worker_info()
        mine = self.videos if worker is None else self.videos[worker.id::worker.num_workers]
        decode = lambda segmentation: mask_utils.decode(segmentation).astype(bool)

        for video in mine:
            name = video["file_names"][0].split("/")[0]
            instances = self.by_video[video["id"]]
            chosen, _ = trajectories_of(video, instances)
            width, height = video["width"], video["height"]
            scale = 1024.0 / max(width, height)
            large = lambda other, index: other["segmentations"][index] is not None and other["areas"][index] * scale * scale >= MIN_AREA
            frames = None

            for position, (instance, anchor) in enumerate(chosen):
                peers = [other for other in instances if other["id"] != instance["id"]
                         and other["category_id"] == instance["category_id"] and not other.get("iscrowd")]
                end = video["length"] if not self.max_frames else min(video["length"], anchor + self.max_frames + 1)
                rows, sources = [], [(anchor, instance["segmentations"][anchor])]
                for index in range(anchor + self.stride, end, self.stride):
                    if not large(instance, index):
                        continue
                    others = [other for other in peers if large(other, index)]
                    if not others:
                        continue
                    target = centre(instance["bboxes"][index])
                    others.sort(key=lambda other: float(np.hypot(*np.subtract(centre(other["bboxes"][index]), target))))
                    for label, candidate in enumerate([instance] + others[:N_DISTRACTORS]):
                        rows.append((1 if label == 0 else 0, index - anchor, OCCLUSION[instance["occlusion"][index]]))
                        sources.append((index, candidate["segmentations"][index]))
                if rows:
                    if frames is None:
                        reader = VideoReader(str(SEQUENCES / name / "color.mp4"), ctx=cpu(0), num_threads=2)
                        frames = reader.get_batch(range(video["length"]))
                        frames = (frames.cpu().numpy() if hasattr(frames, "cpu") else frames.asnumpy())[:, :height, :width]
                    box = instance["bboxes"][anchor]
                    floor = anchor_size_pixels(np.array([box[0] / width, box[1] / height, box[2] / width, box[3] / height]), frames[anchor].shape)
                    crops = np.zeros((len(sources), CROP_SIZE, CROP_SIZE, 3), np.uint8)
                    masks = np.zeros((len(sources), CROP_SIZE, CROP_SIZE), np.float32)
                    for slot, (index, segmentation) in enumerate(sources):
                        # `crop_around_masks` binarises at > 0 after resizing, so a boolean mask goes in as -0.5 / +0.5.
                        crop, mask = crop_around_masks(frames[index][None], (decode(segmentation).astype(np.float32) - 0.5)[None],
                                                       CROP_SIZE, PAD_RATIO, floor)
                        crops[slot], masks[slot] = crop[0], mask[0]
                    yield {"video": name, "key": f"{name}_{instance['id']}_{anchor}", "category": instance["category_id"],
                           "crops": torch.from_numpy(crops), "masks": torch.from_numpy(masks),
                           "rows": torch.tensor(rows, dtype=torch.int32), "last": position == len(chosen) - 1}
                elif position == len(chosen) - 1:
                    yield {"video": name, "key": None, "last": True}
            if not chosen:
                yield {"video": name, "key": None, "last": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=int, default=100, help="how many videos, drawn at random with --seed (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk", type=int, default=64, help="crops per encoder forward pass")
    parser.add_argument("--out-dir", default=str(OVIS / "reid_maps"))
    arguments = parser.parse_args()

    os.chdir(THESIS)
    from src.offline_training.dataset_encoders import (anchor_foreground, encode_tokens, load_dataset_encoders,
                                                       similarity_feature_map)

    annotations = json.load(open(OVIS / "annotations_train.json"))
    categories = {category["id"]: category["name"] for category in annotations["categories"]}
    by_video = defaultdict(list)
    for instance in annotations["annotations"]:
        by_video[instance["video_id"]].append(instance)

    videos = sorted(annotations["videos"], key=lambda video: video["id"])
    random.Random(arguments.seed).shuffle(videos)
    if arguments.videos:
        videos = videos[:arguments.videos]
    out_dir = Path(arguments.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "videos.json").write_text(json.dumps([video["file_names"][0].split("/")[0] for video in videos]))
    todo = [video for video in videos if not (out_dir / (video["file_names"][0].split("/")[0] + ".npz")).exists()]
    todo.sort(key=lambda video: -video["length"])            # long videos first, so the workers stay evenly loaded
    print(f"reid maps on OVIS: {len(videos)} videos, {len(videos) - len(todo)} already done", flush=True)
    if not todo:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encode = load_dataset_encoders(["perception"], device, torch.bfloat16 if device == "cuda" else torch.float32)["perception"]

    loader = DataLoader(Crops(todo, by_video, arguments.stride, arguments.max_frames), batch_size=None,
                        num_workers=arguments.workers, prefetch_factor=1 if arguments.workers else None)
    pending = defaultdict(lambda: defaultdict(list))
    progress = tqdm(total=len(todo), desc="maps", mininterval=20)
    crops_done = 0
    for item in loader:
        store = pending[item["video"]]
        if item["key"] is not None:
            crops, masks, rows = item["crops"].numpy(), item["masks"].numpy(), item["rows"].numpy()
            anchor_tokens = encode_tokens(encode, crops[:1], 1)
            reference = anchor_foreground(anchor_tokens, masks[:1])
            maps = []
            for start in range(1, len(crops), 4 * arguments.chunk):
                piece = slice(start, start + 4 * arguments.chunk)
                tokens = encode_tokens(encode, crops[piece], arguments.chunk)
                maps.append(similarity_feature_map(tokens, masks[piece], reference)[:, 0])
                del tokens
            maps = np.concatenate(maps)
            foreground = torch.nn.functional.interpolate(torch.from_numpy(masks[1:])[:, None], size=maps.shape[1:3], mode="nearest")[:, 0].numpy() > 0.5
            support = foreground.reshape(len(maps), -1).sum(1)
            uni = np.where(support > 0, (maps[..., 0].astype(np.float32) * foreground).reshape(len(maps), -1).sum(1) / np.maximum(support, 1), np.nan)
            if reference.ne(-5.0).any(dim=-1).sum() == 0:
                uni[:] = np.nan
            groups = np.cumsum(rows[:, 0]) - 1 + (int(store["group"][-1].max()) + 1 if store["group"] else 0)
            store["maps"].append(maps); store["label"].append(rows[:, 0]); store["offset"].append(rows[:, 1])
            store["occlusion"].append(rows[:, 2]); store["uni"].append(uni.astype(np.float32)); store["group"].append(groups)
            store["object"].append(np.full(len(rows), len(store["keys"]), np.int32))
            store["keys"].append(item["key"]); store["categories"].append(categories[item["category"]])
            crops_done += len(crops)
        if item["last"]:
            name = item["video"]
            stack = lambda field, kind: np.concatenate(store[field]).astype(kind) if store[field] else np.zeros((0,), kind)
            temporary = out_dir / (name + ".tmp.npz")
            np.savez(temporary, maps=np.concatenate(store["maps"]).astype(np.float16) if store["maps"] else np.zeros((0, 32, 32, 2), np.float16),
                     label=stack("label", np.uint8), group=stack("group", np.int32), object=stack("object", np.int32),
                     offset=stack("offset", np.int16), occlusion=stack("occlusion", np.uint8), uni=stack("uni", np.float32),
                     keys=np.array(store["keys"]), categories=np.array(store["categories"]))
            temporary.replace(out_dir / (name + ".npz"))
            del pending[name]
            progress.update(1)
            progress.set_postfix(crops=crops_done)
    progress.close()


if __name__ == "__main__":
    main()
