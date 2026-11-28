# Per-object attribute files (v1)

One JSON file per test set, with one record per annotated object of the classes evaluated in the paper.

| File | Benchmark and split | Records |
|---|---|---|
| `kaist_test_attributes.json` | KAIST, improved test annotations, 2252 images | 4254 (864 ignore regions) |
| `flir_val_attributes.json` | FLIR ADAS v1.3 thermal, validation set (person, bicycle, car) | 11682 |
| `llvip_test_attributes.json` | LLVIP, test set, original annotations of 2021 | 7931 |
| `cvc14_test_attributes.json` | CVC-14 FIR, test set | 4328 |
| `scut_test_attributes.json` | SCUT-FIR, test set | 9500 |

`meta` gives the annotation file name and its SHA-256 (`annotation_sha256`), the polarity bins, the first quartile
of person contrast (`low_contrast_q1`), the quartile edges of contrast (`contrast_quartile_edges`) and the list of
fields.

## Fields of `objects[*]`

| Field | Meaning |
|---|---|
| `id` | Annotation `id` in the annotation file named in `meta` |
| `height`, `size` | Box height in pixels and the square root of the box area |
| `z` | Local contrast (mean inside the box − mean of the ring) / (standard deviation of the ring + 1) on the 8-bit image. The ring is the region between the box and the box expanded by 50% on each side. `null` for ignore regions and for boxes whose ring has fewer than four pixels |
| `polarity` | `cold` (z ≤ −0.1), `zero` (−0.1 < z ≤ 0.1), `warm_low` (0.1 < z ≤ 0.5) or `warm_high` (z > 0.5) |
| `contrast_quartile` | 1 to 4, quartile of `z` among all evaluated (non-ignore) boxes of the test set, bins closed on the right |
| `low_contrast` | `z` at most the first quartile of `z` among persons of the test set (`meta.low_contrast_q1`) |
| `occlusion` | Occlusion level of the provider (KAIST 0, 1 or 2, SCUT-FIR 0 or 1). The CVC-14 annotation file sets it to 0 for every object |
| `night` | Time of day (KAIST: sets 09 to 11, CVC-14: night recordings) |
| `sequence` | Test sequence (KAIST `setXX_VYYY`, SCUT-FIR) |
| `audit` | KAIST only, visibility label of the audited test boxes (`clear`, `faint`, `offset`, `invisible`, `unsure`), otherwise `null` |

Image id, category, box and ignore flag are not stored. `projects/tools/tir_diagnostic.py` adds them from your
annotation file:

```python
from projects.tools import tir_diagnostic as TD
objects = TD.load_objects('kaist')
```

Polarity and low-contrast subsets in the paper use objects at least 32 px tall. The contrast quartiles in the
paper's figures were computed on the three seeds pooled, which places 1 of the 3390 evaluated KAIST boxes in a
different quartile than `contrast_quartile`.
