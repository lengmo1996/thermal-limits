#!/usr/bin/env python3
"""Convert SCUT-FIR test-set vbb annotations to a single-class COCO-style JSON.

Writes the test annotation file in the "test_1x, class1" layout: the test
videos set11-set20, every 25th frame (frame indices 24, 49, 74, ...), and
every annotated object written with category "person" (id 1). Objects that
the SCUT-FIR evaluation protocol ignores are marked with iscrowd=true.

This is a minimal, self-contained rewrite of the vbb-to-COCO converter in
the pydatatool toolbox by Zhewei Xu (Copyright (c) 2018, MIT License),
module `caltech` (load_vbb, vbbs2cocos/vbb2coco, get_image_ids, save_coco,
default filter), with the SCUT-FIR set/video lists. It keeps that converter's
output conventions, including its id numbering, key order and `info` block
(which still names the Caltech Pedestrian dataset), so the result matches
files made with it byte for byte.

Usage:
    python scut_test_to_json.py VBB_DIR OUT_JSON

VBB_DIR is the provider's `annotations_vbb` folder (setXX/VYYY.vbb). The
training videos (set00-set10) must be present as well: annotation ids and
object ids continue the numbering of the training split, as in the original
converter, which converted the training split first.

Requires numpy and scipy (scipy.io.loadmat).
"""
import hashlib
import json
import os
import sys

from scipy.io import loadmat

# Number of videos per set (V000 .. V{n-1}), as in the SCUT-FIR release.
TRAIN_VIDEOS = {0: 3, 1: 4, 2: 2, 3: 3, 4: 12, 5: 11, 6: 7, 7: 2, 8: 3, 9: 2, 10: 1}
TEST_VIDEOS = {11: 4, 12: 4, 13: 2, 14: 3, 15: 12, 16: 10, 17: 8, 18: 2, 19: 3, 20: 2}

FRAME_STEP = 25                  # keep frames with (index + 1) % 25 == 0
IMAGE_HEIGHT, IMAGE_WIDTH = 576, 720

# Default ground-truth filter of the original converter. An object is marked
# iscrowd=true if its label is one of these, or if its box height is outside
# [MIN_HEIGHT, inf). No other filter (x/y range, truncation, visibility,
# occlusion) is applied.
IGNORE_LABELS = ('squat_person', 'people', 'person?', 'people?')
MIN_HEIGHT = 20

INFO = {
    'description': 'This is a json version label of the Caltech Pedestrian '
                   'dataset, converted from vbb version.',
    'version': '1.1',
    'vbb_version': '1.4',
    'create_time': '2018-04-03',
}


def load_vbb(path):
    """Read a vbb (MATLAB) file: frame count, max object count, labels and
    the per-frame object lists."""
    A = loadmat(path)['A'][0][0]
    n_frame = int(A['nFrame'][0][0])
    max_obj = int(A['maxObj'][0][0])
    labels = [str(v[0]) for v in A['objLbl'][0]]
    frames = []
    for objs in A['objLists'][0]:
        frame = []
        if objs.size > 0:
            for oid, pos, occl, posv in zip(objs['id'][0], objs['pos'][0],
                                            objs['occl'][0], objs['posv'][0]):
                frame.append({
                    'id': int(oid[0][0]) - 1,      # MATLAB ids are 1-based
                    'pos': pos[0].tolist(),        # [x, y, w, h]
                    'occl': int(occl[0][0]),
                    'posv': posv[0].tolist(),
                })
        frames.append(frame)
    return n_frame, max_obj, labels, frames


def image_id(s, v, i):
    return s * 10**8 + v * 10**5 + i


def videos(spec):
    for s, n in spec.items():
        for v in range(n):
            yield s, v


def vbb_path(vbb_dir, s, v):
    return os.path.join(vbb_dir, 'set{:02d}'.format(s), 'V{:03d}.vbb'.format(v))


def main(vbb_dir, out_path):
    # Id offsets: one annotation id per object per frame (all frames), and
    # one block of maxObj object ids per video, over the training split.
    ann_id, obj_base = 0, 0
    for s, v in videos(TRAIN_VIDEOS):
        n_frame, max_obj, _, frames = load_vbb(vbb_path(vbb_dir, s, v))
        ann_id += sum(len(frames[i]) for i in range(n_frame))
        obj_base += max_obj
    print('train offsets: annotation id {}, object id {}'.format(ann_id, obj_base))

    images, annotations = [], []
    for s, v in videos(TEST_VIDEOS):
        n_frame, max_obj, labels, frames = load_vbb(vbb_path(vbb_dir, s, v))
        for i in range(FRAME_STEP - 1, n_frame, FRAME_STEP):
            images.append({
                'id': image_id(s, v, i),
                'file_name': 'set{:02d}_V{:03d}_I{:05d}.jpg'.format(s, v, i),
                'height': IMAGE_HEIGHT,
                'width': IMAGE_WIDTH,
            })
        for i in range(n_frame):
            keep = (i + 1) % FRAME_STEP == 0
            for obj in frames[i]:
                if keep:
                    pos = obj['pos']
                    label = labels[obj['id']]
                    annotations.append({
                        'id': ann_id,
                        'obj_id': obj_base + obj['id'],
                        'image_id': image_id(s, v, i),
                        'category_name': 'person',
                        'category_id': 1,
                        'bbox': pos,
                        'bbox_v': obj['posv'],
                        'ignore': False,
                        'iscrowd': label in IGNORE_LABELS or pos[3] < MIN_HEIGHT,
                        'occl': obj['occl'],
                        'segmentation': [],
                        'area': pos[2] * pos[3],
                    })
                ann_id += 1
        obj_base += max_obj

    data = {
        'info': INFO,
        'images': images,
        'annotations': annotations,
        'categories': [{'id': 1, 'name': 'person'}],
    }
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(data, f)
    with open(out_path, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    print('{} images, {} annotations -> {}'.format(len(images), len(annotations), out_path))
    print('sha256 {}'.format(digest))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python scut_test_to_json.py VBB_DIR OUT_JSON')
    main(sys.argv[1], sys.argv[2])
