# Data license

The attribute files in `release/tir_diagnostic_v1/`, the audit files in `audit/kaist_visibility/` and the
cached predictions in `predictions/` are released under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International license](https://creativecommons.org/licenses/by-nc-sa/4.0/).

These files contain annotation and image identifiers, values that we computed (box height and size, local
contrast, polarity bin, contrast quartile, visibility labels) and detector outputs. For the benchmarks that provide
them, the attribute files also repeat the occlusion level, the time of day and the test sequence of each object.
They contain no benchmark images and no bounding boxes, categories or ignore flags of the benchmarks.
`load_objects` in `projects/tools/tir_diagnostic.py` joins them with your own copy of the annotation files.

Values derived from KAIST are shared under the license of KAIST itself (CC BY-NC-SA 4.0). Values derived from
LLVIP are also subject to the LLVIP terms of use: they may not be used for commercial purposes, and work that uses
them must cite the LLVIP paper (Jia et al., ICCV Workshops 2021). They refer to the original LLVIP test annotations
of 2021, not to the corrected annotations of 2023. Values derived from FLIR ADAS v1.3 are provided for
non-commercial research and education only.

The predictions in `predictions/published/` come from checkpoints and result files released by the authors of those
detectors (see the manifests in that folder) and are provided only to reproduce our re-evaluation.

The benchmarks are not part of this repository and are not covered by this license. Obtain KAIST, FLIR ADAS,
LLVIP, CVC-14 and SCUT-FIR from their providers and follow each provider's terms.
