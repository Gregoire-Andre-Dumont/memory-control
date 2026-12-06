"""claim_5: SAMARA deployed, scored with VOT-LT, and split by how long the target is occluded.

Two confidences are trained per fold on the same features and recorded on the SAME trajectories, so
they can be compared without confounding the score with the masks it was computed on:
  * the GATE, a classifier on 'is this mask worth committing' (`BCEIouLoss`), whose probability also
    drives the memory write;
  * a MAP-ONLY gate (`cnn_gate_map_samara`): identical loss and label, but SAM's IoU token and object
    score withheld, so the pair isolates what those two scalars are worth.
Only the scalars gate drives memory; the map-only one is reported and never acted on.

The corruption-prior sweep was dropped: F varied by 0.021 across p in [0, 0.2] with no monotone trend,
so the prior is not a hyperparameter worth tuning, and picking its argmax on the evaluation set would
be selection on test. p0.00 -- no corruption, the simplest arm -- is the one reported."""

import gc
import hashlib
import logging
import os
import pickle
import sys
import warnings
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from claim_1 import test_trajectories
from claim_1 import load_window
from claim_1 import first_occlusion_frame
from claim_1 import visible_frames
from claim_1 import frame_record
from claim_1 import commit_flags

logging.getLogger("httpx").setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ["HYDRA_FULL_ERROR"] = "1"


# PURE corruption priors, one level each. Mixing p0.00 with a corrupted level was tried and changed
# nothing: every mixed arm landed at or just below p0.00 in both the short and long occlusion splits, with
# every interval straddling zero. Mixing also doubles the training set, so a mixed arm sees twice the
# gradient steps at the same epoch budget -- the prior and the optimisation are confounded, which a pure
# sweep avoids.
ARMS = {
    "p0.00": [0.00],
    "p0.05": [0.05],
    "p0.10": [0.10],
    "p0.15": [0.15],
}

# The ONE gate that scores every arm, so the arms can be ranked on a single scale. Each arm's own gate is
# trained on a different corruption prior, so their probabilities are differently calibrated and an argmax
# across them compares numbers that do not mean the same thing. The block's p0.10 gate was trained without
# this block's clips, so it has not seen what it is ranking either.
REFERENCE_ARM = "p0.10"

# A SECOND ARM AXIS. `tXX` varies the GATE'S LABEL rather than the corruption prior: `t0.30` trains on
# `IoU > 0.30` as the positive class, with the corruption prior held fixed at `arm_corruption`. Only the
# training objective changes -- the rollout, the commit threshold and the selection rule are the ones the
# corruption arms use -- so the two families are directly comparable. `checkpoint_name` already carries the
# label threshold, so a `t` gate can never be resolved from a `p` gate's checkpoint.
def arm_specification(arm_name, corruption):
    """What to train for one arm: its corruption prior, and a label threshold to override, or None."""

    if arm_name in ARMS:
        return {"probabilities": ARMS[arm_name], "threshold": None}
    if arm_name.startswith("t"):
        return {"probabilities": [float(level) for level in corruption],
                "threshold": float(arm_name[1:])}
    raise SystemExit(f"unknown arm {arm_name!r}: expected one of {sorted(ARMS)}, or tXX for a label threshold")

# How many frames of SAM's encoded image features `roll_arms` may hold, so the four arms share one
# encoder pass instead of each running their own.
#
# WHY IT IS CAPPED. The cache holds the FULL multi-scale encoding per frame, and this container's cgroup
# allows 28.9 GiB -- not the 251 GiB the host reports, which is what `free` shows and what misled me.
# An uncapped cache on a 300-frame clip walks past that limit and the driver dies by SIGKILL with no
# traceback: 14 short clips succeeded and the first long one killed it. Past the cap, writes are dropped
# and those frames are simply re-encoded per arm -- slower for long clips, but bounded.
CACHE_MAX_FRAMES = int(os.environ.get("SAMARA_CACHE_MAX_FRAMES", "120"))


class BoundedCache(dict):
    """A frame cache that silently stops accepting entries past `max_entries`.

    Deliberately a dict subclass: the controller does `if cache is not None and idx in cache` to reuse
    and `cache[idx] = ...` to fill, so refusing a write makes that frame a cache miss and it is
    recomputed. No controller change, and no branch that could diverge from the uncapped path."""

    def __init__(self, max_entries):
        super().__init__()
        self.max_entries = int(max_entries)

    def __setitem__(self, key, value):
        if len(self) < self.max_entries:
            super().__setitem__(key, value)

def load_results(results_path):
    """Resume an arm's records, or start empty. Returns (processed (video, person) set, clip records)."""

    if not results_path.exists():
        return set(), []

    arm_state = pickle.load(open(results_path, "rb"))
    processed = set(arm_state["processed"])
    clips_scored = list(arm_state["clips"])
    return processed, clips_scored


def save_results(results_path, processed, clips_scored):
    """Atomically write an arm's records, so a killed run resumes from the last completed clip."""

    arm_state = {"processed": list(processed), "clips": clips_scored}
    temporary_path = results_path.with_suffix(".pkl.tmp")
    temporary_path.write_bytes(pickle.dumps(arm_state))
    temporary_path.replace(results_path)


def scorable(detection_data, clip_triple, max_frames):
    """Load this clip's window and say whether it can be scored, without a separate enumeration pass."""

    if load_window(detection_data, clip_triple, max_frames) is None:
        return False

    occlusions = detection_data.occlusions
    ground_truth_boxes = detection_data.bboxes_norm
    first_occlusion = first_occlusion_frame(occlusions)
    return bool(visible_frames(occlusions, ground_truth_boxes, first_occlusion))


def dataset_tag(dataset_path):
    """A name fragment for a POOLED training set, or empty for a single root.

    A pooled gate and a single-root gate can otherwise resolve to the same checkpoint: the arm, the
    split and the label threshold are all identical, and only the training data differs. `retrain: True`
    hides that by retraining regardless, but the file written would still be the other run's name."""

    if dataset_path is None or isinstance(dataset_path, str):
        return ""
    roots = list(dataset_path)
    return "" if len(roots) < 2 else "_pool" + str(len(roots))


def checkpoint_name(arm_name, block_stems, all_stems, label_threshold=None, dataset_path=None):
    """A model name that identifies the arm, the split AND the label threshold.

    The threshold belongs in the NAME. `retrain: False` reuses whatever checkpoint the name resolves to,
    and the label threshold is a property of the training objective rather than of the architecture, so a
    name that omits it hands a gate trained at IoU>=0.1 to a run that asked for 0.25 -- silently, and
    reported as the 0.25 arm. The trainer configs call this out as a trap ("the hash ignores the IoU
    threshold"); including it here is what actually closes it. None reproduces the old un-suffixed name,
    so checkpoints written before this existed are still addressable."""

    held_out = " ".join(sorted(block_stems))
    split_digest = hashlib.sha1(held_out.encode()).hexdigest()[:10]
    threshold_tag = ("" if label_threshold is None
                     else f"_t{int(round(float(label_threshold) * 100)):03d}")
    return (f"cnn_gate_scalars_{arm_name }_{len(block_stems)}of{len(all_stems)}"
            f"_{split_digest }{threshold_tag}{dataset_tag(dataset_path)}")


def train_arm(trainer_config, specification, all_stems, block_stems, fold_index, arm_name):
    """One arm's gate for one block, trained on every dataset trajectory the block does NOT deploy on."""

    config = OmegaConf.create(OmegaConf.to_container(trainer_config, resolve=True))
    config.dataset.probabilities = list(specification["probabilities"])
    # Set BEFORE the name is built: `checkpoint_name` reads the threshold back out of the config, which is
    # what keeps one arm from resuming another arm's checkpoint.
    if specification.get("threshold") is not None:
        config.criterion.threshold = float(specification["threshold"])
    config.model_name = checkpoint_name(arm_name, block_stems, all_stems,
                                        OmegaConf.select(config, "criterion.threshold"),
                                        OmegaConf.select(config, "dataset.dataset_path"))
    trainer = hydra.utils.instantiate(config)

    is_deployed = np.array([trajectory_stem in block_stems for trajectory_stem in all_stems])
    train_indices = np.flatnonzero(~is_deployed)
    validation_indices = np.flatnonzero(is_deployed)
    if len(validation_indices) == 0:
        raise SystemExit("no deployed trajectory is in the calibrator dataset: nothing is held out")

    loss_name = type(trainer.criterion).__name__

    trainer.custom_train(
        x=all_stems,
        y=all_stems,
        train_indices=list(train_indices),
        validation_indices=list(validation_indices),
        fold=fold_index)
    return trainer.model


def clip_record(tracker, detection_data, clip_triple, fold_index, arm_name):
    """One arm's record for one clip, in claim_1's field names so the pkls join on (video, person)."""

    video_name, person_id, anchor_frame = clip_triple
    occlusions = detection_data.occlusions
    ground_truth_boxes = detection_data.bboxes_norm

    first_occlusion = first_occlusion_frame(occlusions)
    scored_span = slice(first_occlusion, len(occlusions))
    predicted_masks = tracker.predict_masks(detection_data).numpy()

    return {
        "video": video_name,
        "person": person_id,
        "anchor": anchor_frame,
        "block": fold_index,
        "arm": arm_name,
        "n_frames": int(len(occlusions)),
        "first_occlusion": int(first_occlusion),
        "occ_count": int((occlusions >= 0.5).sum()),
        "occlusions": np.asarray(occlusions, dtype=np.float32),
        "occluded": np.asarray(occlusions[scored_span] >= 0.5, dtype=bool),
        "has_box": np.asarray(ground_truth_boxes[scored_span][:, 2] > 0, dtype=bool),
        "samara": frame_record(predicted_masks, occlusions, ground_truth_boxes, first_occlusion),
        "samara_commit": commit_flags(tracker, predicted_masks.shape[0])[scored_span],
        "commit_all": np.asarray(tracker.committed.numpy(), dtype=bool),
        # Three confidences on ONE set of trajectories: the gate's calibrated p(commit), the regressor's
        # predicted IoU, and SAM's own token and object score. VOT-LT sweeps whichever is under test.
        "commit_probability": tracker.commit_probabilities[scored_span].numpy().astype(np.float32),
        "map_only_score": tracker.calibrator_scores[scored_span].numpy().astype(np.float32),
        "iou_token": tracker.token_scores[scored_span].numpy().astype(np.float32),
        "object_score": tracker.object_scores[scored_span].numpy().astype(np.float32),
        "mask_area": tracker.mask_area[scored_span].numpy().astype(np.int32),
        # The SELECTION signal. One gate -- the block's p0.10 -- scores every arm, so these values are
        # comparable across arms in a way each arm's own `commit_probability` is not. Stored over the FULL
        # sequence, with no onset and no truncation, because the reported rule is the mean over the whole
        # clip; a span-truncated copy could not reproduce it.
        "reference_probability_full": tracker.reference_probabilities.numpy().astype(np.float32)}


def roll_arms(tracker, detection_data, clip_triple, gate_per_arm, map_gate_per_arm, fold_index, state_per_arm, arms_to_roll, reference_arm=REFERENCE_ARM):
    """Roll one clip through the arms that still need it, sharing SAM's image features across them."""

    frame_cache = BoundedCache(CACHE_MAX_FRAMES)
    tracker.frame_cache = frame_cache

    # Must be set BEFORE any arm rolls: `reference_probability()` returns NaN when `reference_gate` is
    # None, so leaving it unset produces a column of NaN rather than an error, and the selection rule
    # then silently has nothing to rank on.
    tracker.model.reference_gate = gate_per_arm.get(reference_arm)

    for arm_name in arms_to_roll:
        tracker.model.gate_controller = gate_per_arm[arm_name]
        # None when no map trainer is configured; the controller reports NaN for an absent model rather
        # than a value that looks usable, so `map_only_score` goes NaN and nothing else changes.
        tracker.model.controller = map_gate_per_arm.get(arm_name)
        tracker.model.eval()
        state_per_arm[arm_name]["clips"].append(clip_record(tracker, detection_data, clip_triple, fold_index, arm_name))

    # Dropped and collected explicitly: the cache holds the largest tensors in the process, and leaving
    # it to the next clip's allocation to trigger a collection is what runs into the cgroup ceiling.
    tracker.frame_cache = None
    frame_cache.clear()
    gc.collect()


@hydra.main(config_path="../conf", config_name="experiments/claim_5", version_base=None)
def run(config: DictConfig):
    """Roll every arm over every block, sharing each clip's image features across the arms."""

    detection_data = hydra.utils.instantiate(config.detection_data)
    person_path = hydra.utils.instantiate(config.person_path)
    tracker = hydra.utils.instantiate(config.tracker.tracker)
    # `arm_corruption` is the prior the LABEL-THRESHOLD arms hold fixed; the `p` arms carry their own
    # and ignore it.
    corruption = list(config.get("arm_corruption", [0.0]))
    arms = {name: arm_specification(name, corruption) for name in config.get("arms", list(ARMS))}
    reference_arm = str(config.get("reference_arm", REFERENCE_ARM))
    if reference_arm not in arms:
        raise SystemExit(f"reference_arm {reference_arm!r} is not among the arms {list(arms)}: "
                         "the selection rule would rank every arm on NaN")
    max_frames = int(config.max_frames)
    out_dir = Path(config.out_dir)

    state_per_arm = {}
    for arm_name in arms:
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        processed, clips_scored = load_results(arm_dir / "results.pkl")
        state_per_arm[arm_name] = {"processed": processed, "clips": clips_scored}

    drawn_trajectories = test_trajectories(person_path, int(config.n_traj))
    scored_clips = [(video_name, int(person_id), int(anchor_frame)) for video_name, person_id, anchor_frame, *_ in drawn_trajectories]
    video_names = {video_name for video_name, _, _ in scored_clips}
    cross_validation_blocks = np.array_split(np.arange(len(scored_clips)), int(config.folds))

    template = hydra.utils.instantiate(config.gate_trainers.main_trainer)
    all_stems = np.array(template.dataset.trajectories())

    default_threshold = OmegaConf.select(config, "gate_trainers.main_trainer.criterion.threshold")
    print("  arms: " + ", ".join(
        f"{arm_name}(p={specification['probabilities']}, label IoU>"
        f"{default_threshold if specification['threshold'] is None else specification['threshold']})"
        for arm_name, specification in arms.items()) + f"   reference: {reference_arm}")
    for arm_name in arms:
        print(f"  {arm_name }: resuming with {len(state_per_arm[arm_name]['processed'])} clips already scored")

    # `block_order` only changes WHICH BLOCK IS ROLLED FIRST, never a block's membership or its
    # index: `fold_index` stays the block's own number, so a results.pkl written in one order is
    # indistinguishable from one written in another. It exists so a run can be stopped early with
    # the blocks that matter already finished.
    # A SUBSET is allowed, not just a reordering: rolling one block is how a run is smoke-tested,
    # and a partial results.pkl is still valid -- every clip it holds was scored by the block that
    # owns it. What is not allowed is a repeat or an out-of-range index, which would silently
    # score a block twice or crash deep in the loop.
    block_order = [int(index) for index in config.get("block_order", range(len(cross_validation_blocks)))]
    if len(set(block_order)) != len(block_order) or not all(
            0 <= index < len(cross_validation_blocks) for index in block_order):
        raise SystemExit(f"block_order must hold distinct indices in 0..{len(cross_validation_blocks) - 1}, "
                         f"got {block_order}")
    if len(block_order) < len(cross_validation_blocks):
        print(f"  rolling only blocks {block_order} of "
              f"{list(range(len(cross_validation_blocks)))} -- the rest stay unscored")

    for fold_index in block_order:
        block_indices = cross_validation_blocks[fold_index]
        block_clips = [scored_clips[clip_index] for clip_index in block_indices]

        remaining = [clip_triple for clip_triple in block_clips if any((clip_triple[0], clip_triple[1]) not in state_per_arm[arm_name]["processed"] for arm_name in arms)]

        if not remaining:
            continue

        block_stems = {f"{video_name }_{person_id }" for video_name, person_id, _ in block_clips}
        # The map-only confidence is OPTIONAL: it is reported and never acted on, and the selection rule
        # reads the reference GATE, so a config that omits `offline_trainers` halves the gates per block
        # (one per arm instead of two) and loses only the `map_only_score` column.
        gate_per_arm, map_gate_per_arm = {}, {}
        map_trainer = OmegaConf.select(config, "offline_trainers.main_trainer")
        for arm_name, specification in arms.items():
            gate_per_arm[arm_name] = train_arm(config.gate_trainers.main_trainer, specification, all_stems, block_stems, fold_index, arm_name)
            if map_trainer is not None:
                map_gate_per_arm[arm_name] = train_arm(map_trainer, specification, all_stems, block_stems, fold_index, f"map_{arm_name}")

        for clip_triple in tqdm(remaining, desc=f"block {fold_index +1 }"):
            video_name, person_id, _ = clip_triple
            arms_to_roll = [arm_name for arm_name in arms if (video_name, person_id) not in state_per_arm[arm_name]["processed"]]
            for arm_name in arms:
                state_per_arm[arm_name]["processed"].add((video_name, person_id))

            if not scorable(detection_data, clip_triple, max_frames):
                continue

            roll_arms(tracker, detection_data, clip_triple, gate_per_arm, map_gate_per_arm, fold_index, state_per_arm, arms_to_roll, reference_arm)
            for arm_name in arms_to_roll:
                save_results(
                    out_dir / arm_name / "results.pkl",
                    state_per_arm[arm_name]["processed"],
                    state_per_arm[arm_name]["clips"])

    for arm_name in arms:
        print(f"{arm_name }: {len(state_per_arm[arm_name]['clips'])} clips -> {out_dir /arm_name /'results.pkl'}")


if __name__ == "__main__":
    run()
