# What Limits Thermal Infrared Object Detection?

Per-object attribute files, an attribute-stratified evaluation tool, configuration files and cached predictions for
the paper

> G. Zhu, C. Tian, C. Yang, H. Pan, Q. Wang and Z. He, "What Limits Thermal Infrared Object Detection? A
> Controlled Study across Five Benchmarks."

The repository contains no benchmark images and no benchmark bounding boxes. Obtain KAIST, FLIR ADAS, LLVIP, CVC-14
and SCUT-FIR from their providers. The trained weights are on Hugging Face ([lengmo/thermal-limits-checkpoints](https://huggingface.co/lengmo/thermal-limits-checkpoints),
public from the publication of the paper).

## Contents

| Path | Contents |
|---|---|
| `release/tir_diagnostic_v1/` | Per-object attribute files of the five test sets ([format](release/tir_diagnostic_v1/README.md)) |
| `projects/tools/tir_diagnostic.py` | Evaluation tool: official metrics and attribute-stratified miss rate and recall |
| `projects/configs/` | Training configurations of all detectors and detector modifications in the paper |
| `projects/models/`, `projects/datasets/`, `projects/evaluation/`, `projects/hooks/` | Modules imported by the configurations, including the KAIST, CVC-14 and SCUT-FIR evaluators |
| `scripts/annotations/` | Converters that produce the KAIST, LLVIP, CVC-14 and SCUT-FIR test annotation files from the providers' downloads |
| `predictions/ours/` | FP32 prediction caches (`.npz`) of our trained detectors, with their provenance (`provenance_*.json`: GPU and check against the logged metrics) |
| `predictions/published/` | Predictions of the published detectors that we re-evaluate, with their manifests (source repository, commit, weights and their checksum): the LLVIP models, and on KAIST the thermal ProbEn model, FreqKD, ICAFusion and TFDet, which we ran from their released checkpoints. Result files released by the authors of the other KAIST methods are not redistributed |
| `audit/kaist_visibility/` | Visibility audit sample (identifiers and contrast, no boxes) and its labels |
| `subsets/scut_fir_train_subset.txt` | File names of the 10,796 SCUT-FIR training images used |
| `checkpoints_info/SHA256SUMS.txt` | SHA-256 of the ImageNet-pretrained backbones not fetched by MMDetection |
| `SHA256SUMS.txt` | SHA-256 of every data file in `predictions/`, `audit/`, `release/` and `subsets/` |

Each prediction cache holds `boxes` (x1, y1, x2, y2 in the original image frame), `scores`, `labels` and
`image_ids` from full-precision inference of the checkpoint of the final epoch. Some caches were written on an
RTX 3090 with the PyTorch TF32 defaults and others on an RTX 2080 Ti; `predictions/ours/provenance_*.json` record
the GPU and the check against the logged metrics for these caches.

## Setup

The code was developed with Python 3.10, PyTorch 2.2.1, MMCV 2.1.0, MMEngine 0.10.3 and MMDetection 3.3.0
(our MMDetection checkout also contained four later upstream commits, for example open-mmlab/mmdetection#11442,
which do not affect the results). Install MMDetection 3.3.0, then run every command from the root of this
repository with the repository on the Python path:

```bash
git clone --depth 1 https://github.com/lengmo1996/thermal-limits.git && cd thermal-limits
export PYTHONPATH=$PWD:$PYTHONPATH
```

The repository is about 340 MB, almost all of it the prediction caches in `predictions/`; `--depth 1` skips the
history. `sha256sum -c SHA256SUMS.txt` checks every data file.

### Benchmarks

The evaluation tool reads the benchmarks from `data/` (or from `$TIR_DATA_ROOT`), and the configurations read them
from `data/`. Each attribute file is keyed by the annotation `id` of one annotation file, whose SHA-256 is stored in
the attribute file (`meta.annotation_sha256`). The evaluation tool warns when your copy differs and stops when a box
does not match the stored height and size.

| Benchmark | Folder under `data/` | Test annotation file | Source |
|---|---|---|---|
| KAIST | `kaist_dataset_coco/` | `annotations/instances_val2017.json` (2252 images) | Improved test annotations of Liu et al. (2016), as distributed in the "well-aligned and improved" KAIST package linked from [mrkieumy/task-conditioned](https://github.com/mrkieumy/task-conditioned) (folders `annotations/` and `test_thermal/`), converted with `scripts/annotations/kaist_test_to_coco.py` |
| FLIR ADAS v1.3 | `FLIR_COCO/` | `annotations/instances_val2017.json` | `val/thermal_annotations.json` of the provider, renamed (byte-identical) |
| LLVIP | `LLVIP_coco/` | `annotations/instances_val2017.json` | Original VOC annotations of 2021 ("Annotations (previous version)", 33648 training and 7931 test boxes), converted with `scripts/annotations/llvip_test_to_coco.py`, which also reads the training split for the id numbering |
| CVC-14 | `CVC-14_coco/` | `annotations/instances_val2017.json` | FIR test split (`Day/FIR/NewTest`, `Night/FIR/NewTest`) of the provider's download, converted with `scripts/annotations/cvc14_test_to_coco.py` |
| SCUT-FIR | `SCUT_FIR_coco/` | `annotations/scut_test_1x_class1.json` | vbb annotations of the provider (`annotations_vbb/`, training sets included for the id numbering), test sets 11 to 20, every 25th frame, one person class, converted with `scripts/annotations/scut_test_to_json.py` (a rewrite of the vbb converter of the pydatatool toolbox, MIT license) |

The scripts in `scripts/annotations/` reproduce the converted files byte for byte from the providers' downloads,
so `meta.annotation_sha256` of each attribute file can be checked after conversion:

```bash
python scripts/annotations/kaist_test_to_coco.py /path/to/kaist_improved data/kaist_dataset_coco/annotations/instances_val2017.json
python scripts/annotations/llvip_test_to_coco.py /path/to/LLVIP data/LLVIP_coco/annotations/instances_val2017.json
python scripts/annotations/cvc14_test_to_coco.py /path/to/CVC-14 data/CVC-14_coco/annotations/instances_val2017.json
python scripts/annotations/scut_test_to_json.py /path/to/SCUT-FIR/annotations_vbb data/SCUT_FIR_coco/annotations/scut_test_1x_class1.json
```

Conventions of the converted files that matter for evaluation: KAIST marks `people`, `person?` and `cyclist` boxes
as ignore regions (all boxes have category 1). CVC-14 keeps every test box (all are mandatory pedestrians), its
occlusion field is 0 throughout, and `diurnal` comes from the Day or Night folder. SCUT-FIR labels every object as
person and marks `people`, `person?`, `people?`, `squat_person` and boxes lower than 20 px with `iscrowd`. Annotation
ids start at 0 in the KAIST and CVC-14 files. In the LLVIP file, `person` has category id 0, test image ids start at
12025 and annotation ids at 33650, and there are no ignore regions; the corrected LLVIP annotations of 2023 give
other boxes and ids.

The KAIST training set uses the sanitized annotations of Li et al. (2018). The SCUT-FIR configurations train on the
frames listed in `subsets/scut_fir_train_subset.txt`. ImageNet-pretrained ResNet-50 weights are fetched by
MMDetection. CSPNeXt-s and Swin-T weights are expected in `data/pretrained/` with the hashes in
`checkpoints_info/SHA256SUMS.txt`.

## Evaluating a detector

```bash
python projects/tools/tir_diagnostic.py eval kaist results.txt   # KAIST benchmark txt (1-based image index)
python projects/tools/tir_diagnostic.py eval flir dets.json      # COCO result list
python projects/tools/tir_diagnostic.py eval llvip dets.npz      # cache format of this repository
```

For KAIST the tool reports the official Reasonable, scale and occlusion miss rates (KAISTEval). For every benchmark it
reports, for each attribute subset, the log-average miss rate over nine FPPI points in [0.01, 1] and the recall at
FPPI 0.1. Ground truth outside a subset is treated as an ignore region. Polarity and low-contrast subsets contain
objects at least 32 px tall. We recommend reporting the mean and the range over at least three seeds, and
sequence-bootstrap intervals on KAIST.

The same command scores the released caches, for example `eval kaist predictions/ours/kaist_s0.npz` for
VFNet-R50 with thermal input, seed 0. In Python, `load_objects` joins the attribute records with your annotation
file:

```python
from projects.tools import tir_diagnostic as TD
objects = TD.load_objects('kaist')   # id, image_id, category, bbox and ignore from the annotations, plus the attributes
```

## Training

The configurations train for 36 epochs on four GPUs with two images per GPU and gradient accumulation over two
iterations (a total batch of 16), and the checkpoint of the final epoch is evaluated. Seeds 0, 1 and 2 are set on the command line:

```bash
bash /path/to/mmdetection/tools/dist_train.sh projects/configs/thermal_benchmark/flir_p2.py 4 \
    --cfg-options randomness.seed=0 randomness.diff_rank_seed=True
```

| Folder | Experiments |
|---|---|
| `projects/configs/thermal_benchmark/` | VFNet-R50 on FLIR and KAIST, P2 on FLIR, KAIST and LLVIP, the candidate modules, and the visible and fused KAIST inputs |
| `projects/configs/strengthening/` | RTMDet-s, and VFNet with a Swin-T backbone with and without P2 |
| `projects/configs/strengthening_datasets/` | VFNet-R50 with and without P2 on CVC-14 and SCUT-FIR |
| `projects/configs/detector_generality/` | Faster R-CNN with and without P2, and DINO |
| `projects/configs/localization_infodrop/baseline.py`, `projects/configs/replication/` | VFNet-R50 on LLVIP and the quality-ranking loss |
| `projects/configs/base_model/vfnet_*llvip*.py` | VFNet-R50, InfoDrop and the thermal focus attention on LLVIP |

The weights of the final epoch of all 130 trained models are on Hugging Face,
[lengmo/thermal-limits-checkpoints](https://huggingface.co/lengmo/thermal-limits-checkpoints) (public from the publication of the paper), each with the
training configuration it was trained with (`config.py`, seed included). Its `checkpoints.csv` names the
configuration in `projects/configs/` and the cached predictions in `predictions/ours/` of each checkpoint:

```bash
hf download lengmo/thermal-limits-checkpoints --include "kaist/vfnet_r50/seed_0/*" --local-dir checkpoints
python projects/tools/tir_diagnostic.py eval kaist predictions/ours/kaist_s0.npz   # the cached predictions of this checkpoint
```

## License

Source code is released under the Apache License 2.0 (`LICENSE`), as is MMDetection, on which it builds. Attribute
files, audit files and cached predictions are released under the terms in `DATA_LICENSE.md`.
Benchmark images and annotations remain under the terms of their providers.
