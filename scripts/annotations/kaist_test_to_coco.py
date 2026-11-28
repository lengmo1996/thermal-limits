#!/usr/bin/env python3
"""Convert the KAIST improved test annotations (2252 frames, set06-set11) to COCO json.

Expected input layout (as in the "well-aligned and improved" KAIST package
distributed with the task-conditioned domain adaptation code):

    <input>/test_thermal/setXX_VYYY_lwir_IZZZZZ.png     test images
    <input>/annotations/setXX/VYYY/IZZZZZ.txt           bbGt v3 boxes

Each annotation line is "<label> x y w h occlusion ..." with labels
person / person? / people / cyclist. Rules applied:
  * every box gets category_id 1;
  * labels other than "person" get ignore = iscrowd = 1;
  * occlusion is copied from the sixth field;
  * annotation ids start at 0 and image ids follow the sorted file names.

Images are listed from test_thermal (sorted). If that folder is missing,
pass --from-annotations to list frames from the annotation files instead and
use the fixed KAIST size of 640x512 with the thermal file-name pattern.

Usage:
    python kaist_test_to_coco.py INPUT_DIR OUTPUT_JSON [--from-annotations]
"""

import argparse
import json
import os
import struct
from glob import glob
from pathlib import Path

CLASS_MAP = {"person": 1, "person?": 2, "people": 3, "cyclist": 4}
IMG_FORMATS = ("bmp", "dng", "jpeg", "jpg", "mpo", "png", "tif", "tiff", "webp", "pfm")
KAIST_W, KAIST_H = 640, 512


def image_size(path):
    """Return (width, height); reads the PNG header, falls back to Pillow."""
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w, h = struct.unpack(">II", head[16:24])
        return w, h
    from PIL import Image  # only needed for non-PNG images

    with Image.open(path) as im:
        return im.size


def list_frames(input_dir, from_annotations):
    """Yield (file_name, width, height, annotation_path) in id order."""
    ann_root = Path(input_dir) / "annotations"
    if from_annotations:
        txts = sorted(glob(str(ann_root / "set*" / "V*" / "I*.txt")))
        names = []
        for t in txts:
            p = Path(t)
            names.append("%s_%s_lwir_%s.png" % (p.parts[-3], p.parts[-2], p.stem))
        for name in sorted(names):
            s, v, _, i = Path(name).stem.split("_")
            yield name, KAIST_W, KAIST_H, ann_root / s / v / (i + ".txt")
        return
    imgs = glob(str(Path(input_dir) / "test_thermal" / "**" / "*.*"), recursive=True)
    imgs = sorted(x.replace("/", os.sep) for x in imgs if x.split(".")[-1].lower() in IMG_FORMATS)
    for img in imgs:
        w, h = image_size(img)
        parts = Path(img).stem.split("_")
        parts.pop(-2)  # drop the modality token ("lwir")
        yield Path(img).name, w, h, ann_root / Path("/".join(parts) + ".txt")


def convert(input_dir, from_annotations=False):
    out = {
        "annotations": [],
        "categories": [{"id": k, "name": n} for n, k in CLASS_MAP.items()],
        "images": [],
        "info": {
            "dataset": "KAIST Multispectral Pedestrian Benchmark",
            "url": "https://soonminhwang.github.io/rgbt-ped-detection/",
            "related_project_url": "http://multispectral.kaist.ac.kr",
            "publish": "CVPR 2015",
        },
        "info_improved": {
            "sanitized_annotation": {
                "publish": "BMVC 2018",
                "url": "https://li-chengyang.github.io/home/MSDS-RCNN/",
                "target": "files in train-all-02.txt (set00-set05)",
            },
            "improved_annotation": {
                "url": "https://github.com/denny1108/multispectral-pedestrian-py-faster-rcnn",
                "publish": "BMVC 2016",
                "target": "files in test-all-20.txt (set06-set11)",
            },
        },
        "licenses": {"id": 0, "name": "", "url": ""},
    }
    ann_id = 0
    for idx, (name, w, h, ann_path) in enumerate(list_frames(input_dir, from_annotations)):
        out["images"].append({
            "id": idx, "height": h, "width": w, "file_name": name,
            "coco_url": "", "flickr_url": "", "date_captured": 0, "license": 0,
        })
        if not ann_path.exists():
            continue
        with open(ann_path) as f:
            for line in f.readlines():
                if line[0] == "%":
                    continue
                a = line.strip("\n").split(" ")
                label = CLASS_MAP[a[0]]
                x1, y1, bw, bh = (int(v) for v in a[1:5])
                ignore = 0 if label == 1 else 1
                out["annotations"].append({
                    "id": ann_id, "bbox": [x1, y1, bw, bh], "area": bw * bh,
                    "image_id": idx, "category_id": 1, "occlusion": int(a[5]),
                    "ignore": ignore, "iscrowd": ignore,
                })
                ann_id += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input_dir", help="folder containing annotations/ and test_thermal/")
    ap.add_argument("output_json", help="path of the COCO json to write")
    ap.add_argument("--from-annotations", action="store_true",
                    help="list frames from annotations/ instead of test_thermal/")
    args = ap.parse_args()
    out = convert(args.input_dir, args.from_annotations)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(out, f)
    print("images: %d  annotations: %d" % (len(out["images"]), len(out["annotations"])))


if __name__ == "__main__":
    main()
