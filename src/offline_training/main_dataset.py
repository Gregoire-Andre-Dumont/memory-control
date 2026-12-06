"""The calibrator's training set: one sample per PROPOSAL, labelled with that proposal's true mask IoU.

SAM emits three competing masks a frame and the tracker keeps one. All three are samples -- the two it
rejected are the only examples of a bad mask the dataset holds. The target is the IoU itself, not a
pass/fail flag, because ranking three masks needs an ordering and a thresholded label carries none.
"""
import os
import pickle
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Dataset


def collate_fn(batch):
    """Stack `(feature, label)` pairs; pass a pre-gathered batch from `__getitems__` straight through."""

    if isinstance(batch, tuple) and len(batch) == 2 and torch.is_tensor(batch[0]):
        return batch
    features, labels = zip(*batch)
    return torch.stack(features), torch.stack(labels)


@dataclass
class MainDataset(Dataset):
    """Per-proposal calibrator dataset, indexed by TRAJECTORY.

    `dataset_path` holds one subfolder per memory-corruption probability (`p0.00`, `p0.05`, ...), each with
    the same trajectories rolled out at that rate; `probabilities` picks which to draw from. An index
    addresses a trajectory, not a file, and pulls it from every selected folder at once -- so a clip's
    near-identical copies cannot be split across a train/validation boundary.

    `initialize(indices)` stacks those trajectories into CPU tensors. They stay on the host so the loader's
    workers can prefetch batches -- a worker cannot touch a CUDA tensor, so GPU-resident storage forces
    `num_workers: 0`. The training loop moves each batch to the device itself."""

    # One root, or SEVERAL. Several roots pool datasets built on different backbones at the SAME
    # corruption prior: `[data/mask_oracle, data/mask_oracle_zoo]` with `probabilities: [0.10]` trains on
    # the SAM 2 and the SAM 3 rollouts of p0.10 together. `trajectories()` intersects the roots, so a clip
    # missing from one of them is drawn from neither, and `initialize` loads every (root, probability)
    # folder for an index -- which also DOUBLES the samples per epoch, so the prior and the optimisation
    # budget are no longer separable from a single-root run at the same epoch count.
    dataset_path: str | list[str] | None = None
    probabilities: list[float] = field(default_factory=lambda: [0.0])

    # Keep frames where the target is OCCLUDED, labelled 0. At deployment the calibrator scores every frame,
    # occluded ones included, so excluding them trains it on a distribution it will not meet.
    include_occluded: bool = False

    # Which per-proposal IoU to regress. The two arrays in the pickle are NOT the same contest: they
    # correlate 0.91 but rank the three proposals differently on a third of frames.
    #   proposal_true_iou -- box IoU against the GT box. What the oracles select on (`use_mask_iou: False`)
    #                        and what coverage is measured in, so it is the SELECTOR's objective.
    #   iou_scores        -- mask IoU against a box-prompted pseudo-GT mask. What the gate was calibrated
    #                        on, kept as the default so a change here cannot silently move the gate.
    label: str = "iou_scores"

    # Per-proposal scalars carried ALONGSIDE the similarity map, for a controller that should see what SAM
    # itself thinks as well as what the anchor looks like:
    #   proposal_iou_scores -- SAM's IoU token for that proposal, its own mask-quality estimate
    #   object_score        -- SAM's object-presence logit for the frame, shared by all three proposals
    # They ride as constant extra channels on the map rather than a second tensor, so the loader, the
    # collate function and the trainer are untouched; `CNNFixed` splits them off before the convolutions
    # and feeds them straight to its head. Empty by default, so the gate is unaffected.
    scalars: tuple[str, ...] = ()
    # Keep ONLY the proposal SAM would pick (argmax of its IoU token), one sample per frame instead of
    # three. Deployment scores that proposal alone, so training on all three fits the gate to a population
    # the tracker never queries: the non-selected proposals are measurably worse (mean true IoU 0.33 vs
    # 0.39 on 150 trajectories), which biases the calibrated boundary towards refusing.
    selected_only: bool = False

    # Carry a SECOND label column: 1 on a visible frame, 0 on an occluded one. The presence head asks
    # whether the target is in the scene, which is the annotation's own question -- not whether this
    # particular proposal overlapped it, which a zero IoU conflates with a mask that merely drifted.
    presence_label: bool = False


    # Stop a trajectory once the ORACLE has lost the target: the first run of this many consecutive VISIBLE
    # frames where every proposal scores zero IoU. After that point the mask oracle never recovers, so the
    # remaining frames are an arbitrarily long tail of negatives whose length is set by how much video was
    # left -- not by anything the gate could learn. They swamp the positive class and drag the calibrated
    # boundary towards refusing. Occluded frames are NOT counted towards the run: their zeros are correct
    # and temporary. 0 disables the truncation.
    truncate_after_lost: int = 0

    # Where to start looking for that run. True scans from the first occlusion, so only a target lost
    # THROUGH an occlusion counts. False scans from the anchor, which also catches trajectories the oracle
    # never locked onto -- a different failure, but its zeros are just as uninformative to the gate.
    truncate_from_occlusion: bool = True

    # Train ONLY on frames from the first occlusion onward, dropping the anchor -- the same subset
    # `scorable` defines for evaluation. Off by default, which trains on the whole trajectory.
    #
    # The argument for turning it on: the memory bank is only consulted for RE-IDENTIFICATION after
    # an occlusion, and that is the regime every claim in this work is scored over. Pre-occlusion
    # frames are an easy, heavily over-represented majority -- the target is visible, unoccluded and
    # usually well tracked -- so they pull the calibrated boundary towards whatever separates good
    # from bad in a regime the gate's decision barely matters in.
    #
    # The argument against, worth keeping in view: at deployment the gate scores EVERY frame,
    # pre-occlusion ones included, so this trains it on a narrower distribution than it will meet.
    train_from_occlusion: bool = False

    _features: torch.Tensor | None = None     # (samples, 1, grid, grid, channels) float32
    _labels: torch.Tensor | None = None       # (samples,) float32 true IoU, or (samples, 2) with visibility

    # ---------------------------------------------------------------------------------------
    # what the dataset is made of
    # ---------------------------------------------------------------------------------------

    def roots(self):
        """The dataset roots, whether one path was given or several."""

        if self.dataset_path is None:
            return []
        if isinstance(self.dataset_path, (str, os.PathLike)):
            return [Path(self.dataset_path)]
        return [Path(path) for path in self.dataset_path]

    def folders(self):
        """The corruption folders this dataset draws from: every root at every probability."""

        return [root / f"p{float(probability):.2f}"
                for root in self.roots() for probability in self.probabilities]

    def trajectories(self):
        """Trajectory stems present in EVERY selected folder, sorted -- what indices address.

        Intersecting rather than unioning matters while the dataset is still being written: a trajectory
        finished at one corruption level but not another would otherwise be drawn inconsistently."""

        listings = [{Path(name).stem for name in os.listdir(folder)} for folder in self.folders()]
        return sorted(set.intersection(*listings)) if listings else []

    def labelled(self, experiment):
        """Frames carrying a real label.

        A VISIBLE frame with an annotated box is labelled with its true IoU. An OCCLUDED frame is labelled 0
        -- correct, since the target is absent -- and is kept only when `include_occluded` is set.

        An UNANNOTATED frame is excluded either way: no box and not marked occluded means the target may
        well be there and simply was not labelled, so its zero would teach that a good mask deserves
        nothing. Those annotation gaps are a fifth of this dataset's apparent occlusions."""

        occlusions = np.asarray(experiment.occlusions, float)
        has_box = np.asarray(experiment.true_bboxes)[:, 2] > 0
        visible = (occlusions < 0.5) & has_box
        keep = visible | (occlusions > 0.5) if self.include_occluded else visible

        keep[self.lost_from(experiment, visible, occlusions):] = False
        if self.train_from_occlusion:
            keep[:self.first_occlusion(occlusions)] = False
            keep[0] = False
        return keep

    @staticmethod
    def first_occlusion(occlusions):
        """Index of the first occluded frame, or the trajectory's length if it is never occluded.

        A never-occluded trajectory therefore contributes NOTHING under `train_from_occlusion` --
        which is correct: it has no re-identification to learn from."""

        occluded = np.asarray(occlusions, float) > 0.5
        return int(np.argmax(occluded)) if occluded.any() else len(occluded)

    def lost_from(self, experiment, visible, occlusions):
        """Index of the frame where the oracle loses the target for good, or the trajectory's length.

        The loss is detected AFTER THE FIRST OCCLUSION, as `truncate_after_lost` consecutive VISIBLE frames
        with every proposal at zero IoU, and the cut is made at the START of that run -- the target is
        already gone by then, so the run itself is not training data either.

        Only after the first occlusion, because that is the only place a lost target means what we think it
        does. A pre-occlusion run of zeros is a different failure -- an anchor the oracle never locked onto
        -- and truncating there would silently drop trajectories that were never about losing anything."""

        if not self.truncate_after_lost:
            return len(visible)

        scores = np.asarray(getattr(experiment, self.label), dtype=np.float32)
        occluded = np.asarray(occlusions, float) > 0.5
        if scores.ndim != 2:
            return len(visible)

        if self.truncate_from_occlusion and not occluded.any():
            return len(visible)
        start = int(np.argmax(occluded)) if self.truncate_from_occlusion else 0

        missed = visible & (scores.max(axis=1) <= 0.0)

        run = 0
        for frame in range(start, len(visible)):
            if missed[frame]:
                run += 1
                if run >= self.truncate_after_lost:
                    return frame - run + 1
            elif visible[frame]:
                run = 0                 # a visible hit clears it; an OCCLUDED frame merely pauses the count
        return len(visible)

    def scorable(self, experiment):
        """The evaluation subset: labelled frames from the first occlusion on, minus the anchor.

        Narrower than what the model trains on. The anchor is the reference every similarity map is measured
        against, so its crop scores a perfect match; and post-occlusion is the regime the claim is about."""

        keep = self.labelled(experiment).copy()
        keep[:self.first_occlusion(experiment.occlusions)] = False
        keep[0] = False
        return keep

    # ---------------------------------------------------------------------------------------
    # torch Dataset
    # ---------------------------------------------------------------------------------------

    def initialize(self, indices):
        """Load the trajectories at `indices` from every selected folder and stack their proposals."""

        stems = self.trajectories()
        features, labels = [], []
        for index in indices:
            for folder in self.folders():
                experiment = pickle.load(open(folder / f"{stems[index]}.pkl", "rb"))
                iou_scores = np.asarray(getattr(experiment, self.label), dtype=np.float32)
                if iou_scores.ndim != 2:              # single-proposal pickle from an older schema
                    continue
                keep = self.labelled(experiment)
                if not keep.any():
                    continue

                # (frames, proposals, grid, grid, channels) -> one sample per proposal, in label order.
                similarity_maps = np.asarray(experiment.features, dtype=np.float32)[keep]
                per_proposal = similarity_maps.reshape(-1, 1, *similarity_maps.shape[2:])
                per_proposal = self.with_scalars(per_proposal, experiment, keep, similarity_maps.shape[1])
                frame_labels = iou_scores[keep].reshape(-1)
                if self.presence_label:
                    frame_labels = np.stack([frame_labels, self.visibility(experiment, keep, similarity_maps.shape[1])], axis=-1)

                if self.selected_only:
                    chosen = self.selected_mask(experiment, keep, similarity_maps.shape[1])
                    per_proposal, frame_labels = per_proposal[chosen], frame_labels[chosen]

                features.append(per_proposal)
                labels.append(frame_labels)

        self._features = torch.from_numpy(np.concatenate(features, axis=0))
        self._labels = torch.from_numpy(np.concatenate(labels, axis=0))

    @staticmethod
    def visibility(experiment, keep, n_proposals):
        """Flat (frames x proposals) visibility: 1 where the target is annotated visible, 0 where occluded."""

        visible = (np.asarray(experiment.occlusions, dtype=np.float32)[keep] < 0.5).astype(np.float32)
        return np.repeat(visible[:, None], n_proposals, axis=1).reshape(-1)

    @staticmethod
    def selected_mask(experiment, keep, n_proposals):
        """Flat (frames x proposals) mask marking the proposal SAM's IoU token would choose.

        Taken from `proposal_iou_scores`, the same array the controller takes its argmax over at
        deployment, so this reproduces the tracker's choice exactly rather than approximating it with the
        true IoU -- which would leak the label."""

        tokens = np.asarray(experiment.proposal_iou_scores, dtype=np.float32)[keep]
        if tokens.ndim != 2 or tokens.shape[1] != n_proposals:
            raise ValueError(f"proposal_iou_scores {tokens.shape} does not match {n_proposals} proposals")

        chosen = np.zeros(tokens.shape, dtype=bool)
        chosen[np.arange(len(tokens)), np.argmax(tokens, axis=1)] = True
        return chosen.reshape(-1)

    def with_scalars(self, per_proposal, experiment, keep, n_proposals):
        """Append each requested scalar as a constant channel on every proposal's map.

        A per-frame scalar (`object_score`) is repeated across the frame's proposals; a per-proposal one
        (`proposal_iou_scores`) is taken as it stands. Constant planes are wasteful in the convolutions,
        which is why `CNNFixed` slices them off before them -- the point is only that one tensor still
        carries everything, so nothing downstream has to learn about a second input."""

        if not self.scalars:
            return per_proposal

        columns = []
        for name in self.scalars:
            values = np.asarray(getattr(experiment, name), dtype=np.float32)
            if values.ndim == 1:                          # per-frame: every proposal sees the same value
                values = np.repeat(values[:, None], n_proposals, axis=1)
            columns.append(values[keep].reshape(-1))

        stacked = np.stack(columns, axis=-1)              # (samples, n_scalars)
        planes = np.broadcast_to(stacked[:, None, None, None, :],
                                 per_proposal.shape[:4] + (len(self.scalars),))
        return np.concatenate([per_proposal, planes.astype(np.float32)], axis=-1)

    def __len__(self):
        """Number of proposal samples: three per labelled frame, per corruption level."""

        return len(self._features)

    def __getitem__(self, index):
        """One sample: a proposal's similarity map and its IoU label."""

        return self._features[index], self._labels[index]

    def __getitems__(self, indices):
        """Batched fetch for the DataLoader: one indexing op, pre-collated for `collate_fn`."""

        selection = torch.as_tensor(indices)
        return self._features[selection], self._labels[selection]
