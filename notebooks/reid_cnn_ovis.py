"""Does a CNN on the anchor-similarity map re-identify better than the map's mean? (OVIS, Perception Encoder)

The untrained re-ID score of claim_3 is the MEAN of a candidate's foreground similarity map (unidirectional
chamfer). On PersonPath the calibrator CNN reads the whole (32, 32, 2) map instead. This script trains that
same CNN (`CNNFixed`, the PersonPath gate's architecture) on OVIS to answer "is this candidate the anchor's
object?" -- binary cross-entropy, target 1 / distractor 0 -- and compares, on held-out VIDEOS, its
within-frame Rank-1 and mAP against the untrained mean on exactly the same frames.

SPLIT. The videos are shuffled with `--seed` and cut into `--folds` parts (2 by default, 5 for the full set); the
CNN is trained on all parts but one and tested on that one, in turn, so every video is tested once by a model that
never saw it. A fifth of each training half's videos is held out to choose the epoch (early stopping); the
test half is never used for that.

    python notebooks/reid_cnn_ovis.py [--maps data/ovis/reid_maps] [--epochs 40]
"""

import argparse
import json
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
THESIS = Path(os.environ.get("THESIS_PROJECT", "/workspace/thesis-project"))
sys.path.insert(0, str(THESIS))

VEHICLES = {"Vehical", "Motorcycle", "Bicycle", "Airplane", "Boat"}
BINS = ((2, 6), (8, 24), (26, 98), (100, 300))
LEVELS = ("not occluded", "slightly occluded", "severely occluded")


def kind(category):
    return "person" if category == "Person" else "vehicle" if category in VEHICLES else "animal"


def load(directory):
    """Every candidate of every video as flat arrays; frames with a candidate that has no foreground patch
    are dropped, as claim_3 drops them."""

    fields = defaultdict(list)
    names = json.loads((directory / "videos.json").read_text())
    frame_base = object_base = 0
    keys, categories, loaded = [], [], []
    for video_index, name in enumerate(names):
        path = directory / (name + ".npz")
        if not path.exists():
            continue
        loaded.append(name)
        data = np.load(path, allow_pickle=False)
        if len(data["label"]):
            bad = np.unique(data["group"][np.isnan(data["uni"])])
            keep = ~np.isin(data["group"], bad)
            for field in ("maps", "label", "offset", "occlusion", "uni"):
                fields[field].append(data[field][keep])
            fields["group"].append(data["group"][keep] + frame_base)
            fields["object"].append(data["object"][keep] + object_base)
            fields["video"].append(np.full(int(keep.sum()), video_index, np.int32))
            frame_base += int(data["group"].max()) + 1
        object_base += len(data["keys"])
        keys.extend(data["keys"].tolist())
        categories.extend(data["categories"].tolist())
    arrays = {field: np.concatenate(values) for field, values in fields.items()}
    arrays["kind"] = np.array([kind(categories[index]) for index in arrays["object"]])
    arrays["category"] = np.array([categories[index] for index in arrays["object"]])
    return arrays, names, loaded


def train(maps, labels, groups, validation, arguments, device, seed):
    """One CNN; the epoch with the best within-frame Rank-1 on the validation videos is kept."""

    from src.offline_training.classifiers.cnn_fixed import CNNFixed

    torch.manual_seed(seed)
    model = CNNFixed(n_channels=arguments.channels, cnn_dim=arguments.cnn_dim, mlp_hidden=arguments.hidden,
                     dropout=arguments.dropout, channel="both", n_outputs=1).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=arguments.lr, weight_decay=arguments.weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss()
    fit = np.flatnonzero(~validation)
    features = torch.from_numpy(maps[fit].astype(np.float32)).to(device)
    targets = torch.from_numpy(labels[fit].astype(np.float32)).to(device)
    best, best_state, stale = -1.0, None, 0

    # `listwise` trains on whole frames: a softmax over one frame's candidates, the target as the class. That is
    # the decision Rank-1 measures, where the binary loss scores every candidate on its own.
    _, frame_of = np.unique(groups[fit], return_inverse=True)
    slots = np.full((frame_of.max() + 1, 1 + 4), -1, np.int64)
    filled = np.zeros(len(slots), np.int64)
    for row, frame in enumerate(frame_of):
        slots[frame, filled[frame]] = row
        filled[frame] += 1
    slots = torch.from_numpy(slots).to(device)

    for epoch in range(arguments.epochs):
        model.train()
        if arguments.loss != "binary":
            order = torch.randperm(len(slots), device=device)
            step = max(2, arguments.batch_size // 4)
        else:
            order = torch.randperm(len(fit), device=device)
            step = arguments.batch_size
        for start in range(0, len(order), step):
            batch = order[start:start + step]
            if len(batch) < 2:                                          # batch norm needs more than one sample
                continue
            if arguments.loss != "binary":
                members = slots[batch]
                present = members >= 0
                batch = members[present]
            inputs = features[batch]
            flip = torch.rand(len(batch), device=device) < 0.5          # a mirrored crop is the same object
            inputs = torch.where(flip[:, None, None, None], inputs.flip(2), inputs)
            logits = model(inputs[:, None]).reshape(-1)
            if arguments.loss != "binary":
                table = torch.full(members.shape, float("-inf"), device=device)
                table[present] = logits.float()
                wanted = torch.zeros(members.shape, device=device)
                wanted[present] = targets[batch]
                if arguments.loss == "listwise":
                    loss = torch.nn.functional.cross_entropy(table, wanted.argmax(1))
                else:
                    # pairwise (RankNet): every target / distractor pair of a frame, the target's score to exceed
                    # the distractor's -- log(1 + exp(distractor - target)), averaged over the pairs.
                    target_score = table.gather(1, wanted.argmax(1, keepdim=True))
                    pairs = present & (wanted < 0.5)
                    loss = torch.nn.functional.softplus(table - target_score)[pairs].mean()
            else:
                loss = criterion(logits, targets[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        scores = predict(model, maps[validation], device)
        value = rank_one(scores, labels[validation], groups[validation])
        if value > best:
            best, stale = value, 0
            fitted = rank_one(predict(model, maps[fit], device), labels[fit], groups[fit])
            best_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
            if stale >= arguments.patience:
                break
    model.load_state_dict(best_state)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return model, (best, fitted, parameters), epoch + 1


@torch.no_grad()
def predict(model, maps, device, batch_size=2048):
    model.eval()
    chunks = []
    for start in range(0, len(maps), batch_size):
        inputs = torch.from_numpy(maps[start:start + batch_size].astype(np.float32)).to(device)
        chunks.append(model(inputs[:, None]).reshape(-1).float().cpu())
    return torch.cat(chunks).numpy() if chunks else np.zeros(0, np.float32)


def winners(scores, labels, groups):
    """Per scored frame: 1 when the target has the top score, plus the frame's first row index."""

    order = np.lexsort((-scores, groups))
    first = np.r_[True, groups[order][1:] != groups[order][:-1]]
    return labels[order][first].astype(np.float64), order[first]


def rank_one(scores, labels, groups):
    hits, _ = winners(scores, labels, groups)
    return float(hits.mean()) if len(hits) else float("nan")


def mean_average_precision(scores, labels, objects):
    """The anchor as query against all of an object's candidates; AP averaged over objects."""

    values = []
    for index in np.unique(objects):
        rows = objects == index
        ranked = labels[rows][np.argsort(-scores[rows], kind="stable")]
        if ranked.sum():
            hits = np.cumsum(ranked)
            values.append(float((hits / np.arange(1, len(ranked) + 1))[ranked == 1].mean()))
    return float(np.mean(values)) if values else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", default=str(REPO / "data" / "ovis" / "reid_maps"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--channels", type=int, default=64)        # the PersonPath gate's sizes by default
    parser.add_argument("--cnn-dim", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--loss", choices=("binary", "listwise", "pairwise"), default="binary")
    parser.add_argument("--tag", default="", help="suffix of the saved scores file")
    parser.add_argument("--shape-only", action="store_true",
                        help="control: the CNN sees only WHERE the foreground and background patches are, every similarity set to 1")
    arguments = parser.parse_args()

    directory = Path(arguments.maps)
    data, names, loaded = load(directory)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    maps, labels, groups, videos = data["maps"], data["label"].astype(np.int64), data["group"], data["video"]
    if arguments.shape_only:
        # A map is the similarity inside the mask (channel 0) and outside it (channel 1), zero elsewhere. With
        # the values replaced by 1 only the mask's shape is left: what such a CNN scores above chance is what
        # the masks alone give away (on MOSEv2, a ground-truth target mask against detected distractor masks).
        maps = (maps != 0).astype(np.float16)
    print(f"{len(loaded)} videos, {len(np.unique(data['object']))} objects, {len(np.unique(groups))} scored frames, {len(labels)} candidates", flush=True)

    order = [index for index, name in enumerate(names) if name in set(loaded)]
    random.Random(arguments.seed).shuffle(order)
    halves = [set(order[index::arguments.folds]) for index in range(arguments.folds)]

    cnn = np.full(len(labels), np.nan, np.float32)
    for fold, test_videos in enumerate(halves):
        training = sorted(set(order) - test_videos)
        random.Random(arguments.seed + 1 + fold).shuffle(training)
        held = set(training[: max(1, len(training) // 5)])
        train_rows = np.isin(videos, training)
        validation = np.isin(videos[train_rows], sorted(held))
        model, best, epochs = train(maps[train_rows], labels[train_rows], groups[train_rows], validation, arguments, device, arguments.seed + fold)
        test_rows = np.isin(videos, sorted(test_videos))
        cnn[test_rows] = predict(model, maps[test_rows], device)
        print(f"fold {fold}: trained on {len(training) - len(held)} videos ({int((~validation).sum())} candidates), "
              f"validated on {len(held)}, tested on {len(test_videos)}; {epochs} epochs, {best[2]} parameters, Rank-1 on training {best[1]:.3f}, validation {best[0]:.3f}", flush=True)

    mean = data["uni"]
    cnn_hit, first = winners(cnn, labels, groups)
    mean_hit, first_mean = winners(mean, labels, groups)
    assert (groups[first] == groups[first_mean]).all()
    frame = {field: data[field][first] for field in ("offset", "occlusion", "kind", "category", "object", "video")}
    chance = 1.0 / np.bincount(np.unique(groups, return_inverse=True)[1])

    def row(title, select):
        if not select.sum():
            return
        candidates = np.isin(groups, groups[first][select])
        print(f"{title:28s} {len(np.unique(frame['object'][select])):5d} {int(select.sum()):6d}  {chance[select].mean():.2f}"
              f"   {mean_hit[select].mean():.3f}  {cnn_hit[select].mean():.3f}  {cnn_hit[select].mean() - mean_hit[select].mean():+.3f}"
              f"   {mean_average_precision(mean[candidates], labels[candidates], data['object'][candidates]):.3f}"
              f"  {mean_average_precision(cnn[candidates], labels[candidates], data['object'][candidates]):.3f}")

    everything = np.ones(len(first), bool)
    # A maps folder may name its own three levels (MOSEv2: absence phases, written by reid_maps_mosev2.py);
    # they are then not occlusion, so the offset bins take every frame.
    custom = directory / "levels.json"
    levels = json.loads(custom.read_text()) if custom.exists() else LEVELS
    visible = everything if custom.exists() else frame["occlusion"] < 2
    print(f"\n{'':28s} {'objs':>5s} {'frames':>6s} chance  R1 mean  R1 CNN   gain  mAP mean  mAP CNN")
    row("all", everything)
    for index, half in enumerate(halves):
        row(f"test fold {index}", np.isin(frame["video"], sorted(half)))
    for name in ("person", "vehicle", "animal"):
        row(name, frame["kind"] == name)
    for level, name in enumerate(levels):
        row(name, frame["occlusion"] == level)
    for low, high in BINS:
        row(f"{'offset' if custom.exists() else 'not severe, offset'} {low}-{high}", visible & (frame["offset"] >= low) & (frame["offset"] <= high))
    for name in sorted(set(frame["category"]), key=lambda name: -(frame["category"] == name).sum()):
        row("  " + name, frame["category"] == name)

    per_object = defaultdict(lambda: [[], []])
    for index, a, b in zip(frame["object"], mean_hit, cnn_hit):
        per_object[index][0].append(a)
        per_object[index][1].append(b)
    pairs = np.array([[np.mean(a), np.mean(b)] for a, b in per_object.values() if len(a) >= 5])
    print(f"\nobjects with >= 5 scored frames: {len(pairs)}; Rank-1 >= 0.7: mean {int((pairs[:, 0] >= 0.7).sum())}, CNN {int((pairs[:, 1] >= 0.7).sum())}; "
          f"CNN better on {int((pairs[:, 1] > pairs[:, 0]).sum())}, worse on {int((pairs[:, 1] < pairs[:, 0]).sum())}")

    out = directory / f"cnn_scores{arguments.tag}.pkl"
    out.write_bytes(pickle.dumps({"cnn": cnn, "mean": mean, "label": labels, "group": groups, "object": data["object"],
                                  "video": videos, "offset": data["offset"], "occlusion": data["occlusion"],
                                  "category": data["category"], "videos": names, "halves": [sorted(half) for half in halves]}))
    print(f"scores saved to {out}")


if __name__ == "__main__":
    main()
