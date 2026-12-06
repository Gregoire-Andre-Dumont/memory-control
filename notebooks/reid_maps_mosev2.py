"""MOSEv2's anchor-similarity maps, regrouped for reid_cnn_ovis.py.

claim_3_mosev2_stride.py keeps one file per CLIP and encoder (`claim_3/maps/<encoder>/<clip>.npz`). The CNN
script reads one file per VIDEO, so that its folds split by video and two clips of one video never sit on
both sides. This writes `<out>/<video>.npz` in that layout, with two MOSEv2 substitutions:

  occlusion   MOSEv2 has no occlusion labels; the field holds the ABSENCE PHASE of the scored frame instead:
              0 before the clip's first absent frame (or no absence at all), 1 between absences, 2 after the
              last one. `levels.json` names them, and tells the CNN script the three levels are phases.
  categories  not annotated; every object is "object".

    python notebooks/reid_maps_mosev2.py --encoder pe_spatial
"""

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

MOSE = Path(__file__).resolve().parent.parent / "data" / "mosev2"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="pe_spatial")
    parser.add_argument("--out", default="")
    arguments = parser.parse_args()
    source = MOSE / "claim_3" / "maps" / arguments.encoder
    out = Path(arguments.out or MOSE / "reid_maps" / arguments.encoder)
    out.mkdir(parents=True, exist_ok=True)
    meta = pickle.load(open(MOSE / "claim_3" / "results.pkl", "rb"))["meta"]

    clips = defaultdict(list)
    for path in sorted(source.glob("*.npz")):
        clips[meta[path.stem]["video"]].append(path.stem)
    for video, keys in clips.items():
        fields, base = defaultdict(list), 0
        for index, key in enumerate(keys):
            data = np.load(source / f"{key}.npz")
            absent = meta[key]["absent_frames"]
            offset = data["offset"].astype(np.int64)
            phase = np.zeros(len(offset), np.uint8) if not absent else \
                np.where(offset < min(absent), 0, np.where(offset > max(absent), 2, 1)).astype(np.uint8)
            fields["maps"].append(data["maps"]); fields["label"].append(data["label"]); fields["uni"].append(data["uni"])
            fields["offset"].append(data["offset"]); fields["occlusion"].append(phase)
            fields["group"].append(data["group"] + base); fields["object"].append(np.full(len(offset), index, np.int32))
            base += int(data["group"].max()) + 1
        np.savez(out / f"{video}.npz", keys=np.array(keys), categories=np.array(["object"] * len(keys)),
                 **{name: np.concatenate(values) for name, values in fields.items()})
    (out / "videos.json").write_text(json.dumps(sorted(clips)))
    (out / "levels.json").write_text(json.dumps(["before first absence", "between absences", "after last absence"]))
    print(f"{arguments.encoder}: {sum(len(keys) for keys in clips.values())} clips of {len(clips)} videos -> {out}")


if __name__ == "__main__":
    main()
