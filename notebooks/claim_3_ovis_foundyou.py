"""claim_3 on OVIS with FoundYou: a model trained to find ONE given object instance in new images.

FoundYou (ECCV 2026, cloned to /workspace/foundyou, outside this repository) is a frozen SAM 2-small with an
adapter and a retrieval decoder: a reference image with a prompt on the object goes into SAM 2's memory, and
`score_candidates` gives, for any other image, a logit that the SAME physical object appears in it. That is
its personalised-retrieval mode, the one its ILIAS and PerMIR numbers are measured in.

It is asked claim_3's question on exactly claim_3_ovis.py's trajectories, frames and candidates (re-derived
by claim_3_ovis_masa.plan, which was checked frame for frame against the encoders' run):

  reference   the ANCHOR CROP -- thesis-project's `crop_around_masks`, the crop the encoders see -- with its
              ground-truth mask as the prompt
  candidates  the same crops the encoders see, one per candidate (target + its closest same-category
              distractors). FoundYou takes no prompt on a candidate, so the candidate's mask is NOT given;
              the crop is centred on the candidate and padded, as for the encoders.
  score       the object-presence logit. Higher = more likely the anchor object.

Output: claim_3's layout, `results_uni["foundyou"]`, so it is analysed with the other models.

    PYTHONPATH=/workspace/foundyou /root/fy_env/bin/python notebooks/claim_3_ovis_foundyou.py --stride 2 --max-frames 300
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
from claim_3_ovis_masa import OVIS, plan

FOUNDYOU = Path(os.environ.get("FOUNDYOU_ROOT", "/workspace/foundyou"))
THESIS = Path(os.environ.get("THESIS_PROJECT", "/workspace/thesis-project"))
CROP_SIZE = 512            # claim_3's `crop_size`
PAD_RATIO = 0.2            # claim_3's `entity_tokens` padding
IMAGE_SIZE = 518           # FoundYou's `--img_size`: its datasets resize every image to this square
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BATCH = 32


def prepare(crops, device):
    """uint8 crops (n, H, W, 3) -> FoundYou's input: (n, 3, IMAGE_SIZE, IMAGE_SIZE), ImageNet-normalised."""

    images = torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float() / 255.0
    images = torch.nn.functional.interpolate(images, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
    return (images - MEAN.to(device)) / STD.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--limit-videos", type=int, default=0)
    parser.add_argument("--checkpoint", default="gabTriv/FoundYou")
    parser.add_argument("--out", default=str(OVIS / "claim_3" / "results_foundyou.pkl"))
    arguments = parser.parse_args()

    sys.path.insert(0, str(THESIS))
    from src.offline_training.dataset_encoders import anchor_size_pixels, crop_around_masks
    os.chdir(FOUNDYOU)                   # FoundYou names its SAM 2 weights and configs relative to the clone
    sys.path.insert(0, str(FOUNDYOU))
    from decord import VideoReader, cpu
    from pycocotools import mask as mask_utils
    from models.foundyou import build_foundyou
    from util.commons import load_checkpoint
    from util.promptable_utils import build_prompt_dict

    annotations = json.load(open(OVIS / "annotations_train.json"))
    by_video = defaultdict(list)
    for instance in annotations["annotations"]:
        by_video[instance["video_id"]].append(instance)
    videos = sorted(annotations["videos"], key=lambda video: video["length"])
    if arguments.limit_videos:
        videos = videos[:arguments.limit_videos]

    out = Path(arguments.out)
    state = pickle.loads(out.read_bytes()) if out.exists() else {"results_uni": {"foundyou": []}, "done": []}
    rows, done = state["results_uni"]["foundyou"], set(state["done"])

    device = torch.device("cuda")
    Path("pretrain").mkdir(exist_ok=True)
    model = build_foundyou(str(FOUNDYOU / "configs" / "retrieval.yaml")).to(device).eval()
    load_checkpoint(arguments.checkpoint, model)
    autocast = torch.amp.autocast("cuda", dtype=torch.float16)

    def crop(frame, segmentation, floor):
        # `crop_around_masks` binarises at > 0 after resizing, so a boolean mask goes in as -0.5 / +0.5.
        mask = mask_utils.decode(segmentation).astype(np.float32) - 0.5
        image, crop_mask = crop_around_masks(frame[None], mask[None], CROP_SIZE, PAD_RATIO, floor)
        return image[0], crop_mask[0]

    for video in tqdm(videos, desc="foundyou", mininterval=20):
        name = video["file_names"][0].split("/")[0]
        if name in done:
            continue
        plans = plan(video, by_video[video["id"]], arguments.stride, arguments.max_frames)
        if plans:
            width, height = video["width"], video["height"]
            reader = VideoReader(str(OVIS / "sequences" / name / "color.mp4"), ctx=cpu(0), num_threads=8)
            wanted = sorted({anchor for _, _, anchor, _ in plans} | {index for _, _, _, frames in plans for index, _ in frames})
            batch = reader.get_batch(wanted)
            batch = (batch.asnumpy() if hasattr(batch, "asnumpy") else batch.cpu().numpy())[:, :height, :width]
            frame_at = dict(zip(wanted, batch))
            for key, instance, anchor, frames in plans:
                box = instance["bboxes"][anchor]
                floor = anchor_size_pixels(np.array([box[0] / width, box[1] / height, box[2] / width, box[3] / height]), frame_at[anchor].shape)
                anchor_crop, anchor_mask = crop(frame_at[anchor], instance["segmentations"][anchor], floor)
                crops = np.stack([crop(frame_at[index], candidate["segmentations"][index], floor)[0]
                                  for index, candidates in frames for candidate in candidates])
                with torch.no_grad(), autocast:
                    reference = prepare(anchor_crop[None], device)[0]
                    prompt = torch.from_numpy(anchor_mask > 0.5)[None, None].float()
                    prompt = torch.nn.functional.interpolate(prompt, size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest")   # [1, 1, H, W] float, 0 / 1
                    context = model.encode_references([reference], [build_prompt_dict(prompt, "mask", device)])
                    scores = torch.cat([model.score_candidates(prepare(crops[start:start + BATCH], device), context).float()
                                        for start in range(0, len(crops), BATCH)]).cpu().numpy()
                position = 0
                for index, candidates in frames:
                    for place in range(len(candidates)):
                        rows.append((0.0, 1 if place == 0 else 0, float(scores[position]), key, index - anchor))
                        position += 1
        done.add(name)
        state["done"] = sorted(done)
        temporary = out.with_suffix(".tmp")
        temporary.write_bytes(pickle.dumps(state))
        temporary.replace(out)
    print(f"foundyou: {len(rows)} candidates over {len(done)} videos", flush=True)


if __name__ == "__main__":
    main()
