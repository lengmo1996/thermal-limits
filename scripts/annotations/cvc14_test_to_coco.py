#!/usr/bin/env python3
"""Convert the CVC-14 FIR test split (NewTest) to a COCO-style annotation file.

Usage:
    python cvc14_test_to_coco.py CVC14_ROOT OUTPUT_JSON

CVC14_ROOT is the extracted CVC-14 download, containing
    Day/FIR/NewTest/FramesPos/*.tif    Day/FIR/NewTest/Annotations/*.txt
    Night/FIR/NewTest/FramesPos/*.tif  Night/FIR/NewTest/Annotations/*.txt

Each annotation line is a space separated list of integers:
    cx cy w h mandatory occlusion ... track_id ...
where (cx, cy) is the box centre, (w, h) its size in pixels and mandatory is 1
for mandatory pedestrians and 0 for optional ones.

Output conventions (kept identical to the original conversion):
  * images: every FramesPos image, Day before Night, sorted by file name
    within each condition; image ids are 0-based in that order. Images whose
    annotation file is empty or missing are kept with no annotations.
  * annotations: one per annotation line, ids 0-based and consecutive over the
    whole file; bbox = [cx - w/2, cy - h/2, w, h] as floats; area = w * h.
  * category_id is always 1 (person).
  * optional pedestrians (mandatory != 1) get ignore = iscrowd = 1; mandatory
    ones get ignore = iscrowd = 0.
  * occlusion is the sixth column of the annotation line, as an integer.
  * diurnal is 0 for the Day condition and 1 for the Night condition.
  * width/height are read from the TIFF header of each image.
"""

import argparse
import json
import struct
from pathlib import Path

CONDITIONS = (("Day", 0), ("Night", 1))  # (directory name, diurnal value)
IMG_SUFFIXES = {".tif", ".tiff"}
INFO = {
    "dataset": "CVC-14",
    "url": "http://adas.cvc.uab.es/elektra/datasets/pedestrian-detection/",
}


def tiff_size(path):
    """Return (width, height) of the first image of a baseline TIFF file."""
    with open(path, "rb") as f:
        header = f.read(8)
        if header[:2] == b"II":
            bo = "<"
        elif header[:2] == b"MM":
            bo = ">"
        else:
            raise ValueError(f"not a TIFF file: {path}")
        magic, ifd_offset = struct.unpack(bo + "HI", header[2:8])
        if magic != 42:
            raise ValueError(f"unsupported TIFF variant: {path}")
        f.seek(ifd_offset)
        (n_entries,) = struct.unpack(bo + "H", f.read(2))
        fields = {}
        for _ in range(n_entries):
            tag, typ, count, value = struct.unpack(bo + "HHI4s", f.read(12))
            if tag in (256, 257, 274):  # ImageWidth, ImageLength, Orientation
                fmt = {3: "H", 4: "I"}[typ]
                fields[tag] = struct.unpack(bo + fmt, value[: struct.calcsize(fmt)])[0]
    width, height = fields[256], fields[257]
    if fields.get(274, 1) >= 5:  # orientations 5-8 transpose the stored image
        width, height = height, width
    return width, height


def convert(root):
    root = Path(root)
    images, annotations = [], []
    for condition, diurnal in CONDITIONS:
        split_dir = root / condition / "FIR" / "NewTest"
        frames = sorted(
            (p for p in (split_dir / "FramesPos").iterdir()
             if p.suffix.lower() in IMG_SUFFIXES),
            key=lambda p: p.name,
        )
        for img_path in frames:
            image_id = len(images)
            width, height = tiff_size(img_path)
            images.append({
                "id": image_id,
                "height": height,
                "width": width,
                "file_name": img_path.name,
                "coco_url": "",
                "flickr_url": "",
                "date_captured": 0,
                "license": 0,
            })
            ann_path = split_dir / "Annotations" / (img_path.stem + ".txt")
            if not ann_path.exists():
                continue
            for line in ann_path.read_text().splitlines():
                fields = line.split()
                if not fields:
                    continue
                cx, cy, w, h = (float(v) for v in fields[:4])
                ignore = 0 if int(fields[4]) == 1 else 1
                annotations.append({
                    "id": len(annotations),
                    "bbox": [cx - w / 2.0, cy - h / 2.0, w, h],
                    "area": w * h,
                    "image_id": image_id,
                    "category_id": 1,
                    "diurnal": diurnal,
                    "occlusion": int(fields[5]),
                    "ignore": ignore,
                    "iscrowd": ignore,
                })
    return {
        "annotations": annotations,
        "categories": [{"id": 1, "name": "person"}],
        "images": images,
        "info": INFO,
        "licenses": {"id": 0, "name": "", "url": ""},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cvc14_root", help="extracted CVC-14 root (contains Day/ and Night/)")
    parser.add_argument("output", help="output COCO json path")
    args = parser.parse_args()
    coco = convert(args.cvc14_root)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(coco, f)
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} annotations -> {out}")


if __name__ == "__main__":
    main()
