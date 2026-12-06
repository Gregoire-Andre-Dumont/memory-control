"""baselines.py on MOSEv2: the same arms, the same per-clip record, a different dataset.

Each clip is one selected MOSEv2 trajectory (memory-control/data/mosev2/selection.json): it starts AT the
anchor frame, is prompted with the anchor's box (the tight box of the ground-truth mask), and runs to the
object's last visible frame, capped at `--max-frames`. A frame is "occluded" when the object's mask is empty.

Usage (one arm per process):
    python notebooks/baselines_mosev2.py sam2 [--stock] [--max-frames 300] [--first 0] [--last 0]

Records are `baselines.clip_record`'s, joined on (video, person=object id), plus `mask_iou`: the IoU between
the predicted mask and the ground-truth MASK on the scored span (NaN where the object is absent).
`samara` stays the box IoU, exactly as on PersonPath."""

import argparse
import os
import json
import pickle
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
THESIS = Path(os.environ.get("THESIS_PROJECT", "/workspace/thesis-project"))
sys.path.insert(0, str(THESIS))
sys.path.insert(0, str(THESIS / "notebooks"))

MOSE = REPO / "data" / "mosev2"

# The SAM 2 oracles are not in baselines.ARMS (claim_1 / claim_2_multi run them), so they are built here
# from the same configs. `multi_oracle` is claim_2_multi's `multi` without corruption: one MemoryOracle per
# commit threshold, and per clip the threshold that held the most coverage.
ORACLE_ARMS = {
    "memory_oracle": "conf/trackers/baselines/memory_oracle.yaml",
    "mask_oracle": "conf/trackers/baselines/mask_oracle.yaml",
    "multi_oracle": "conf/trackers/baselines/memory_oracle.yaml",
}
MULTI_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5]
MASKS = Path("/root/mosev2_masks")            # local copy of the selected videos' masks (the volume is slow)


class MoseData:
    """The attributes of `DetectionData` the trackers read, filled from MOSEv2."""

    def __init__(self):
        self.tracks = {video: (n, width, height, record) for video, n, width, height, record in
                       pickle.load(open(MOSE / "train_tracks.pkl", "rb"))}
        self.frame_names = {video: sorted(entry["frames"]) for video, entry in
                            json.load(open(MOSE / "meta_train.json"))["videos"].items()}

    def initialize(self, trajectory, max_frames):
        from decord import VideoReader, cpu

        video, object_id = trajectory["video"], trajectory["object_id"]
        _, width, height, record = self.tracks[video]
        boxes = record[object_id]
        last = min(trajectory["last_visible_frame"], trajectory["anchor_frame"] + max_frames - 1)

        self.video, self.object_id = video, object_id
        self.video_path = str(MOSE / "sequences" / video / "color.mp4")
        self.frame_indices = np.arange(trajectory["anchor_frame"], last + 1, dtype=np.int64)
        self.occlusions = np.array([0.0 if k in boxes else 1.0 for k in self.frame_indices], dtype=np.float32)
        self.bboxes_norm = np.zeros((len(self.frame_indices), 4), dtype=np.float64)
        for row, k in enumerate(self.frame_indices):
            if k in boxes:
                x, y, w, h, _ = boxes[k]
                self.bboxes_norm[row] = [x / width, y / height, w / width, h / height]
        self.annotated = np.ones(len(self.frame_indices), dtype=bool)
        frames = VideoReader(self.video_path, ctx=cpu(0), num_threads=16).get_batch(self.frame_indices)
        self.frames = frames.cpu().numpy() if hasattr(frames, "cpu") else frames.asnumpy()

    def true_masks(self, size):
        """Ground-truth masks of the target on the clip's frames, resized to `size` x `size`."""

        masks = np.zeros((len(self.frame_indices), size, size), dtype=bool)
        for row, k in enumerate(self.frame_indices):
            if self.occlusions[row] > 0.5:
                continue
            name = self.frame_names[self.video][k].replace(".jpg", ".png")
            mask = np.array(Image.open(MASKS / self.video / name))
            mask = (mask[..., 0] if mask.ndim == 3 else mask) == self.object_id
            resized = F.interpolate(torch.from_numpy(mask)[None, None].float(), size=(size, size), mode="bilinear", align_corners=False)
            masks[row] = (resized[0, 0] > 0.5).numpy()
        return masks


def extract_masks(videos):
    """Copy the selected videos' masks out of the archive once."""

    missing = {video for video in videos if not (MASKS / video).is_dir()}
    if not missing:
        return
    MASKS.mkdir(parents=True, exist_ok=True)
    with tarfile.open(MOSE / "train_annotations.tar") as archive:
        for member in archive:
            parts = member.name.split("/")
            if member.isfile() and len(parts) == 3 and parts[1] in missing:
                target = MASKS / parts[1] / parts[2]
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())


def mask_iou(predicted, truth, occlusions, first_occlusion):
    span = slice(first_occlusion, len(occlusions))
    predicted, truth, visible = predicted[span] > 0, truth[span], occlusions[span] < 0.5
    ious = np.full(len(predicted), np.nan, dtype=np.float32)
    for row in np.where(visible)[0]:
        union = np.logical_or(predicted[row], truth[row]).sum()
        ious[row] = np.logical_and(predicted[row], truth[row]).sum() / union if union else 0.0
    return ious


def roll(B, tracker, data, clip, arm, captured):
    """One rollout: baselines.clip_record plus the mask IoU of the same predicted masks."""

    record = B.clip_record(tracker, data, clip, arm)
    predicted = captured["masks"].numpy()
    record["mask_iou"] = mask_iou(predicted, data.true_masks(predicted.shape[-1]), data.occlusions, record["first_occlusion"])
    return record


def roll_multi(B, tracker, data, clip, captured):
    """MemoryOracle at every commit threshold over one shared frame cache; the record is the threshold
    with the highest coverage@0.5 (ties: the lowest threshold), and every threshold's IoUs are kept."""

    tracker.frame_cache = {}
    try:
        rolled = {}
        for threshold in MULTI_THRESHOLDS:
            tracker.iou_threshold = threshold
            rolled[threshold] = roll(B, tracker, data, clip, "multi_oracle", captured)
    finally:
        tracker.frame_cache = None

    coverages = {threshold: B.coverage(record) for threshold, record in rolled.items()}
    winner = max(MULTI_THRESHOLDS, key=lambda threshold: (np.nan_to_num(coverages[threshold], nan=-1.0), -threshold))
    record = dict(rolled[winner])
    record["multi_threshold"] = winner
    record["per_threshold"] = {threshold: {"samara": r["samara"], "mask_iou": r["mask_iou"], "commit_all": r["commit_all"],
                                           "mask_area": r["mask_area"], "coverage": coverages[threshold]}
                               for threshold, r in rolled.items()}
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=0)
    parser.add_argument("--out-dir", default=str(MOSE / "baselines"))
    parser.add_argument("--selection", default=str(MOSE / "selection.json"))
    arguments = parser.parse_args()
    sys.argv = sys.argv[:1]

    os.chdir(THESIS)                    # tracker configs name checkpoints and configs relative to it
    import baselines as B

    trajectories = json.load(open(arguments.selection))["trajectories"]
    trajectories = [t for t in trajectories if (MOSE / "sequences" / t["video"] / "sequence").is_file()]
    trajectories = trajectories[arguments.first:arguments.last or len(trajectories)]
    extract_masks({t["video"] for t in trajectories})

    arm = arguments.arm
    results_path = Path(arguments.out_dir) / arm / "results.pkl"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    processed, clips_scored = B.load_results(results_path)
    remaining = [t for t in trajectories if (t["video"], t["object_id"]) not in processed]
    print(f"{arm}: {len(trajectories)} clips, {len(processed)} already scored, {len(remaining)} to go", flush=True)
    if not remaining:
        return

    # baselines.py runs under @hydra.main(config_path="../conf"); the SAMURAI / SAMITE / SAM2Long builders
    # compose their model config from that initialised hydra, so the same config directory is set up here.
    import hydra
    from omegaconf import OmegaConf
    hydra.initialize_config_dir(config_dir=str(THESIS / "conf"), version_base=None)

    if arm in ORACLE_ARMS:
        tracker = hydra.utils.instantiate(OmegaConf.load(ORACLE_ARMS[arm]).tracker)
    else:
        tracker, failure = B.build_tracker(arm, arguments.stock)
        if tracker is None:
            raise SystemExit(failure)

    # keep the masks `clip_record` predicts, so the mask IoU is scored on the same rollout
    captured = {}
    predict = tracker.predict_masks
    def predict_and_keep(detection_data):
        captured["masks"] = predict(detection_data)
        return captured["masks"]
    tracker.predict_masks = predict_and_keep

    data = MoseData()
    progress_bar = tqdm(remaining, desc=arm, mininterval=30)
    for trajectory in progress_bar:
        clip = (trajectory["video"], trajectory["object_id"], trajectory["anchor_frame"])
        data.initialize(trajectory, arguments.max_frames)
        if arm == "multi_oracle":
            record = roll_multi(B, tracker, data, clip, captured)
        else:
            record = roll(B, tracker, data, clip, arm, captured)
        record["dataset"] = "mosev2"
        processed.add(clip[:2])
        clips_scored.append(record)
        B.save_results(results_path, processed, clips_scored)
        progress_bar.set_postfix(coverage=float(np.nanmean([B.coverage(r) for r in clips_scored])))

    held = float(np.nanmean([B.coverage(record) for record in clips_scored]))
    print(f"{arm}: {len(clips_scored)} clips -> {results_path}   coverage@0.5 {held:.4f}", flush=True)


if __name__ == "__main__":
    main()
