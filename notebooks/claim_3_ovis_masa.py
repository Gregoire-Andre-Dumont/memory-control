"""claim_3 on OVIS with MASA: how does a model TRAINED for any-object association compare?

MASA ("Matching Anything by Segmenting Anything", CVPR 2024; cloned to /workspace/masa, outside this
repository) learns instance embeddings for association across frames. Its stand-alone variant (`masa_r50`, a
ResNet-50 with the MASA adapter) takes boxes from any detector: one backbone pass per frame, then a 256-d
track embedding per box through RoIAlign and the track head -- `model.track_head.predict(features, [boxes])`,
the call its own tracker makes. `--variant masa_gdino` is the adapter on Grounding DINO's Swin-B backbone,
used the same way: its backbone and adapter only, the detection head is never run. `--variant ovtrack` is
OVTrack (CVPR 2023, cloned to /workspace/ovtrack), the open-vocabulary tracker whose appearance branch is
the same kind of per-box embedding head; see `OVTrackEmbedder`.

Trajectories, frames and candidates are claim_3_ovis.py's, re-derived here with the same rules (clean anchor,
MIN_AREA, same-category distractors, the N closest) because this script runs in MASA's own environment and
cannot import the thesis code. The boxes are the GROUND-TRUTH boxes. A candidate's score is the cosine
similarity of its embedding to the anchor's.

The output has claim_3's layout (`results_uni`, with MASA's cosine under "masa_r50"), so it is analysed with
the four encoders' results on the frames they share.

    PYTHONPATH=/workspace/masa /root/masa_env/bin/python notebooks/claim_3_ovis_masa.py --stride 2 --max-frames 300
"""

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
OVIS = REPO / "data" / "ovis"
MASA = Path(os.environ.get("MASA_ROOT", "/workspace/masa"))
OVTRACK = Path(os.environ.get("OVTRACK_ROOT", "/workspace/ovtrack"))

N_DISTRACTORS = 4          # as claim_3_ovis.py
MIN_AREA = 1250.0
BORDER_INSET = 8.0
MEAN = np.array([123.675, 116.28, 103.53], np.float32)      # the config's normalisation, on RGB
STD = np.array([58.395, 57.12, 57.375], np.float32)
# name -> (config, checkpoint, inference scale as (long side, short side) with the aspect ratio kept)
VARIANTS = {
    # the stand-alone adapter on its own ResNet-50
    "masa_r50": ("configs/masa-one/masa_r50_plug_and_play.py", "saved_models/masa_models/masa_r50.pth", (1024, 1024)),
    # the adapter on Grounding DINO's Swin-B backbone; the detector itself is not run, the boxes are given
    "masa_gdino": ("configs/masa-gdino/masa_gdino_swinb_inference.py", "saved_models/masa_models/gdino_masa.pth", (1333, 800)),
    # OVTrack (CVPR 2023), built by `load_ovtrack` from its checkpoint; the scale is its test pipeline's
    "ovtrack": (None, str(OVTRACK / "saved_models/ovtrack_detpro_prompt.pth"), (1333, 800)),
}


class OVTrackEmbedder(torch.nn.Module):
    """OVTrack's appearance branch: ResNet-50, FPN, RoIAlign and the QDTrack embedding head.

    OVTrack's own code needs mmdet 2.23; these four parts are the same modules in mmdet 3, with the same
    parameter names, so they are built here and filled from its checkpoint (strictly: every tensor must load).
    Its detection and CLIP-distillation heads are not needed when the boxes are given.
    """

    unified_backbone = False

    def __init__(self):
        super().__init__()
        from mmdet.registry import MODELS
        from mmdet.utils import register_all_modules
        import masa  # noqa: F401  (registers the MarginL2Loss this environment uses)
        register_all_modules()
        sync = dict(type="SyncBN", requires_grad=True)
        self.backbone = MODELS.build(dict(type="ResNet", depth=50, num_stages=4, out_indices=(0, 1, 2, 3),
                                          frozen_stages=-1, norm_cfg=sync, norm_eval=True, style="caffe"))
        self.neck = MODELS.build(dict(type="FPN", in_channels=[256, 512, 1024, 2048], out_channels=256, num_outs=5, norm_cfg=sync))
        self.extractor = MODELS.build(dict(type="SingleRoIExtractor", out_channels=256, featmap_strides=[4, 8, 16, 32],
                                           roi_layer=dict(type="RoIAlign", output_size=7, sampling_ratio=0)))
        self.head = MODELS.build(dict(type="QuasiDenseEmbedHead", num_convs=4, num_fcs=1, embed_channels=256,
                                      norm_cfg=dict(type="GN", num_groups=32),
                                      # the losses are unused here; named as in MASA's config so the head builds
                                      loss_track=dict(type="MultiPosCrossEntropyLoss", loss_weight=0.25),
                                      loss_track_aux=dict(type="MarginL2Loss", neg_pos_ub=3, pos_margin=0, neg_margin=0.1,
                                                          hard_mining=True, loss_weight=1.0)))

    # the two names `embed` reaches a MASA model through
    @property
    def masa_adapter(self):
        return self.neck

    @property
    def track_head(self):
        return self

    def predict(self, features, boxes):
        from mmdet.structures.bbox import bbox2roi
        return self.head(self.extractor(features[:self.extractor.num_inputs], bbox2roi(boxes)))


def load_ovtrack(checkpoint, device):
    model = OVTrackEmbedder()
    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("state_dict", state)
    parts = {"backbone.": model.backbone, "neck.": model.neck, "roi_head.track_head.": model.head}
    for prefix, module in parts.items():
        own = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        wanted = {key for key in module.state_dict() if not key.startswith(("loss_", "relu"))}
        assert wanted <= set(own), f"{prefix}: missing {sorted(wanted - set(own))[:5]}"
        module.load_state_dict({key: own[key] for key in wanted}, strict=False)
    return model.to(device).eval()


def trajectories_of(video, instances):
    """claim_3_ovis.trajectories_of: [(instance, anchor frame)] for every instance with a clean anchor."""

    width, height = video["width"], video["height"]
    scale = 1024.0 / max(width, height)
    inset = BORDER_INSET / scale
    kept = []
    for instance in instances:
        if instance.get("iscrowd"):
            continue
        for index, segmentation in enumerate(instance["segmentations"]):
            if segmentation is None or instance["occlusion"][index] != "no_occlusion":
                continue
            x, y, w, h = instance["bboxes"][index]
            if instance["areas"][index] * scale * scale < MIN_AREA:
                continue
            if x < inset or y < inset or x + w > width - inset or y + h > height - inset:
                continue
            kept.append((instance, index))
            break
    return kept


def centre(box):
    return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0


def plan(video, instances, stride, max_frames):
    """Per trajectory, its scored frames: [(key, anchor, [(frame index, [candidate instances, target first])])]."""

    scale = 1024.0 / max(video["width"], video["height"])
    large = lambda other, index: other["segmentations"][index] is not None and other["areas"][index] * scale * scale >= MIN_AREA
    name = video["file_names"][0].split("/")[0]
    plans = []
    for instance, anchor in trajectories_of(video, instances):
        peers = [other for other in instances if other["id"] != instance["id"]
                 and other["category_id"] == instance["category_id"] and not other.get("iscrowd")]
        end = video["length"] if not max_frames else min(video["length"], anchor + max_frames + 1)
        frames = []
        for index in range(anchor + stride, end, stride):
            if not large(instance, index):
                continue
            others = [other for other in peers if large(other, index)]
            if not others:
                continue
            target = centre(instance["bboxes"][index])
            others.sort(key=lambda other: float(np.hypot(*np.subtract(centre(other["bboxes"][index]), target))))
            frames.append((index, [instance] + others[:N_DISTRACTORS]))
        if frames:
            plans.append((f"{name}_{instance['id']}_{anchor}", instance, anchor, frames))
    return plans


@torch.inference_mode()
def embed(model, frame, boxes, device, limits):
    """MASA track embeddings, (n, 256) L2-normalised, of `boxes` (x, y, w, h in pixels) on one RGB frame."""

    height, width = frame.shape[:2]
    scale = min(limits[0] / max(height, width), limits[1] / min(height, width))
    resized = cv2.resize(frame, (int(width * scale + 0.5), int(height * scale + 0.5)), interpolation=cv2.INTER_LINEAR)
    image = (resized.astype(np.float32) - MEAN) / STD
    padded = np.zeros(((image.shape[0] + 31) // 32 * 32, (image.shape[1] + 31) // 32 * 32, 3), np.float32)
    padded[:image.shape[0], :image.shape[1]] = image
    tensor = torch.from_numpy(padded).permute(2, 0, 1)[None].to(device)
    backbone = model.detector.backbone if model.unified_backbone else model.backbone
    features = model.masa_adapter(backbone(tensor))
    corners = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in boxes], dtype=torch.float32, device=device)
    corners = corners * torch.tensor([resized.shape[1] / width, resized.shape[0] / height] * 2, device=device)
    return F.normalize(model.track_head.predict(features, [corners]).float(), dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--limit-videos", type=int, default=0)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="masa_r50")
    parser.add_argument("--out", default="")
    arguments = parser.parse_args()
    variant = arguments.variant
    config, checkpoint, limits = VARIANTS[variant]
    os.chdir(MASA)                       # the configs name their base files and weights relative to the clone

    sys.path.insert(0, str(MASA))
    from decord import VideoReader, cpu

    annotations = json.load(open(OVIS / "annotations_train.json"))
    by_video = defaultdict(list)
    for instance in annotations["annotations"]:
        by_video[instance["video_id"]].append(instance)
    videos = sorted(annotations["videos"], key=lambda video: video["length"])
    if arguments.limit_videos:
        videos = videos[:arguments.limit_videos]

    out = Path(arguments.out or OVIS / "claim_3" / ("results_masa.pkl" if variant == "masa_r50" else f"results_{variant}.pkl"))
    state = pickle.loads(out.read_bytes()) if out.exists() else {"results_uni": {variant: []}, "done": []}
    rows, done = state["results_uni"][variant], set(state["done"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if variant == "ovtrack":
        model = load_ovtrack(checkpoint, device)
    else:
        from masa.apis import init_masa
        model = init_masa(str(MASA / config), str(MASA / checkpoint), device=device)

    for video in tqdm(videos, desc="masa", mininterval=20):
        name = video["file_names"][0].split("/")[0]
        if name in done:
            continue
        plans = plan(video, by_video[video["id"]], arguments.stride, arguments.max_frames)
        if plans:
            # one backbone pass per frame: every box wanted on that frame is embedded together
            wanted = defaultdict(dict)
            for key, instance, anchor, frames in plans:
                wanted[anchor][instance["id"]] = instance["bboxes"][anchor]
                for index, candidates in frames:
                    for candidate in candidates:
                        wanted[index][candidate["id"]] = candidate["bboxes"][index]
            reader = VideoReader(str(OVIS / "sequences" / name / "color.mp4"), ctx=cpu(0), num_threads=8)
            embeddings = {}
            for index in sorted(wanted):
                frame = reader[index]
                frame = (frame.asnumpy() if hasattr(frame, "asnumpy") else frame.cpu().numpy())[:video["height"], :video["width"]]
                identifiers = list(wanted[index])
                vectors = embed(model, frame, [wanted[index][identifier] for identifier in identifiers], device, limits)
                for identifier, vector in zip(identifiers, vectors):
                    embeddings[index, identifier] = vector
            for key, instance, anchor, frames in plans:
                reference = embeddings[anchor, instance["id"]]
                for index, candidates in frames:
                    for position, candidate in enumerate(candidates):
                        score = float(reference @ embeddings[index, candidate["id"]])
                        rows.append((0.0, 1 if position == 0 else 0, score, key, index - anchor))
        done.add(name)
        state["done"] = sorted(done)
        temporary = out.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(state))
        temporary.replace(out)
    print(f"{variant}: {len(rows)} candidates over {len(done)} videos", flush=True)


if __name__ == "__main__":
    main()
