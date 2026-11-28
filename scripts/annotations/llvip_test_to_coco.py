#!/usr/bin/env python3
"""Convert the LLVIP test split (original 2021 VOC annotations) to COCO JSON.

Reproduces the COCO-format test annotation file used by the release
(instances_val2017.json, SHA-256 afaaa4b8...68ac) from the files distributed
by the LLVIP authors:

    <LLVIP>/Annotations/*.xml      Pascal VOC boxes, one file per image pair
    <LLVIP>/infrared/train/*.jpg   12025 training images
    <LLVIP>/infrared/test/*.jpg    3463 test images

Conventions of the reference file, kept so that ids match exactly:
  * Images are the infrared test images in sorted file-name order. Image ids
    continue after the training images: id = (number of training images) + i.
  * Annotations follow image order, then object order inside each XML file.
    Annotation ids start at (number of training boxes) + 2 and increase by one.
    The training split is therefore scanned only to count images and boxes.
  * The single LLVIP class 'person' maps to category id 0. The category list
    has four entries (person, person?, people, cyclist); only id 0 is used.
  * bbox = [xmin, ymin, xmax - xmin, ymax - ymin] as integers read from the
    XML, area = bbox width * bbox height, iscrowd = 0. No clipping, no +1.
  * width/height come from the JPEG header of each infrared image.
  * Output uses json.dump with default separators and the key order below.

Usage:
    python3 llvip_test_to_coco.py /path/to/LLVIP /path/to/instances_val2017.json
Requires only the Python standard library.
"""

import argparse
import hashlib
import json
import os
import struct
import xml.etree.ElementTree as ET

IMG_FORMATS = ('bmp', 'dng', 'jpeg', 'jpg', 'mpo', 'png', 'tif', 'tiff', 'webp', 'pfm')
CLASS_MAP = {'person': 0}
CATEGORIES = [
    {'id': 0, 'name': 'person'},
    {'id': 1, 'name': 'person?'},
    {'id': 2, 'name': 'people'},
    {'id': 3, 'name': 'cyclist'},
]
# Counts of the original 2021 annotation release (see the LLVIP README).
EXPECTED_COUNTS = {'train images': 12025, 'train boxes': 33648,
                   'test images': 3463, 'test boxes': 7931}
REFERENCE_SHA256 = 'afaaa4b881b5f2e8ed89543f016caf0ebcdb5c655200ddf5823f6e45f46a68ac'
INFO = {'contributor': '', 'year': '', 'version': '', 'url': '',
        'description': '', 'date_created': ''}
LICENSES = {'id': 0, 'name': '', 'url': ''}


def list_images(folder):
    names = [n for n in os.listdir(folder)
             if os.path.isfile(os.path.join(folder, n))
             and n.rsplit('.', 1)[-1].lower() in IMG_FORMATS]
    return sorted(names)


def jpeg_size(path):
    """Return (width, height) from the SOF marker of a baseline/progressive JPEG."""
    with open(path, 'rb') as f:
        if f.read(2) != b'\xff\xd8':
            raise ValueError('not a JPEG file: %s' % path)
        while True:
            byte = f.read(1)
            while byte and byte != b'\xff':
                byte = f.read(1)
            while byte == b'\xff':
                byte = f.read(1)
            if not byte:
                raise ValueError('no SOF marker found: %s' % path)
            marker = byte[0]
            if marker in (0x01, 0xd8) or 0xd0 <= marker <= 0xd7:
                continue
            (length,) = struct.unpack('>H', f.read(2))
            if 0xc0 <= marker <= 0xcf and marker not in (0xc4, 0xc8, 0xcc):
                _, height, width = struct.unpack('>BHH', f.read(5))
                return width, height
            f.seek(length - 2, os.SEEK_CUR)


def read_boxes(xml_path):
    """Return [(category_id, [x, y, w, h])] in file order; [] if no XML file."""
    if not os.path.exists(xml_path):
        return []
    root = ET.parse(xml_path).getroot()
    if root.tag != 'annotation':
        raise ValueError('unexpected VOC root element %r in %s' % (root.tag, xml_path))
    boxes = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in CLASS_MAP:
            raise ValueError('unexpected class %r in %s' % (name, xml_path))
        bnd = obj.find('bndbox')
        x1, y1, x2, y2 = (int(bnd.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        boxes.append((CLASS_MAP[name], [x1, y1, x2 - x1, y2 - y1]))
    return boxes


def xml_for(ann_dir, image_name):
    return os.path.join(ann_dir, os.path.splitext(image_name)[0] + '.xml')


def convert(llvip_root, out_path):
    ann_dir = os.path.join(llvip_root, 'Annotations')
    train_dir = os.path.join(llvip_root, 'infrared', 'train')
    test_dir = os.path.join(llvip_root, 'infrared', 'test')

    train_images = list_images(train_dir)
    n_train_boxes = sum(len(read_boxes(xml_for(ann_dir, n))) for n in train_images)
    image_offset = len(train_images)
    ann_id = n_train_boxes + 2

    images, annotations = [], []
    for i, name in enumerate(list_images(test_dir)):
        image_id = image_offset + i
        width, height = jpeg_size(os.path.join(test_dir, name))
        images.append({'id': image_id, 'height': height, 'width': width,
                       'file_name': name, 'coco_url': '', 'flickr_url': '',
                       'date_captured': 0, 'license': 0})
        for category_id, bbox in read_boxes(xml_for(ann_dir, name)):
            annotations.append({'id': ann_id, 'iscrowd': 0, 'image_id': image_id,
                                'category_id': category_id, 'bbox': bbox,
                                'area': bbox[2] * bbox[3]})
            ann_id += 1

    coco = {'annotations': annotations, 'categories': CATEGORIES, 'images': images,
            'info': INFO, 'licenses': LICENSES}
    with open(out_path, 'w') as f:
        json.dump(coco, f)

    with open(out_path, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    counts = {'train images': len(train_images), 'train boxes': n_train_boxes,
              'test images': len(images), 'test boxes': len(annotations)}
    for key, value in counts.items():
        print('%s: %d' % (key, value))
        if value != EXPECTED_COUNTS[key]:
            print('  WARNING: expected %d for the 2021 annotations; ids will not match'
                  % EXPECTED_COUNTS[key])
    print('sha256 %s  %s' % (digest, out_path))
    print('matches reference file' if digest == REFERENCE_SHA256
          else 'WARNING: output differs from the reference file')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('llvip_root', help='LLVIP folder containing Annotations/ and infrared/')
    parser.add_argument('out_path', help='output COCO JSON file')
    args = parser.parse_args()
    convert(args.llvip_root, args.out_path)


if __name__ == '__main__':
    main()
