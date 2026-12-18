# An independent replication of quantum selective routing (QSTAR): no advantage over a matched classical fallback on Fashion-MNIST

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25371667.svg)](https://doi.org/10.5281/zenodo.25371667)

Code, pre-specified design, Kaggle notebooks and all per-seed results. Author: Jobin Varghese (Villa College). Manuscript submitted.

QSTAR version 2 (Rehman, Innan and Shafique, [arXiv:2607.21411v2](https://arxiv.org/abs/2607.21411v2)) reports that a small circuit from the KetGPT library (#160), used as a fallback for the images a classical classifier is unsure about, is 3.7 to 6.3 percentage points (pp) more accurate on those images than a parameter-matched MLP on Fashion-MNIST. This repository repeats that study with the authors' settings, ten seeds instead of five, the full 10,000-image test set instead of the first 1,000 images, the circuit also chosen on validation data, and nine paired tests with equivalence margins fixed before any result.

## Main results
| Question | Result |
|---|---|
| P1–P3: is #160 better than the matched MLP on the routed images (τ = 0.70, 0.80, 0.90)? | **Not shown.** +1.09, +1.37, +1.38 pp; 95% CIs include zero; Holm p = 0.68. Each gain QSTAR reports (6.31, 5.38, 3.73) lies above our upper limit (3.00, 3.34, 3.18). |
| P4–P6: full routed system | +0.26, +0.49, +0.71 pp, not significant. Equivalent within ±1 pp at τ = 0.70 (Holm TOST p = 0.010). QSTAR's gains (1.76, 2.32, 2.80) lie above our upper limits. |
| P7–P9: circuit chosen on validation data | +1.99, +2.12, +1.92 pp, not significant (Holm p ≥ 0.44). |
| Routing as a whole | The linear classifier alone (84.45%) was as accurate as every routed system. |
| Circuit #160 (post hoc) | It has no two-qubit gate, so its state is a product state; each ⟨Z⟩ is a closed-form sine function of one input (`code/check_160_closed_form.py`, max error 2 × 10⁻¹⁵). |
| Secondary arm (random searched circuits) | Same answer; searched circuits are less accurate and more variable than classical heads. |

## Contents
| Path | What it is |
|---|---|
| `DESIGN.md` | Design fixed on 15 December 2026 before any run (revision 2: primary arm; revision 1: secondary "original-notebook" arm). It was **not** filed in a public registry, so it is a pre-specified plan, not a registered one. |
| `DEVIATIONS.md` | The one change to the design (D1: four eligible KetGPT circuits, not eight), decided before any model was trained |
| `code/xqstar_rerun.py` | Whole experiment: data, frozen ResNet18 features, heads, batched state-vector simulator checked against PennyLane, KetGPT loading and checks, 100-shot evaluation, routing, both arms, all tests, `SUMMARY.md` |
| `code/make_notebook.py` | Builds the Kaggle notebook from the script |
| `code/ketgpt_count.py` | Count-only job: how many KetGPT circuits pass QSTAR's limits |
| `code/analysis.py` | Every number quoted in the paper, from `results/run/` → `results/numbers.json` |
| `code/make_figures.py` | Figures 1–9 of the paper → `figures/` |
| `code/check_160_closed_form.py` | Exact check of the closed form for circuit #160 |
| `kaggle/xqstar_rerun/` | Notebook and settings of the run that produced the results (Kaggle CPU, internet on, 4.1 h) |
| `kaggle/xqstar_rerun_v1_before_pool_fix/` | First version, which stopped at the circuit-pool step before any training, and the diff to the run version |
| `kaggle/ketgpt_count/` | Notebook of the count-only job |
| `results/run/` | All outputs of the run: `SUMMARY.md`, `primary_tests.csv`, `qs_models.csv`, `qs_routing.csv`, per-seed predictions (`preds*.npz`), `ketgpt_circuits.json`, secondary-arm tables, calibration, shots, Grad-CAM, SHAP, ants-and-bees, log. The 62 MB feature cache (`features.pt`) is left out; the script recomputes it. |
| `results/ketgpt_count/` | Output of the count-only job |
| `results/numbers.json` | Output of `code/analysis.py` |

Notes: "Paper 9" and "XQ-STAR" in file headers are the author's project names. The design mentions files that are not part of this release (an earlier draft of the design and the author's literature notes).

## Check the results (no training, no download)
```
pip install numpy pandas scipy matplotlib
python code/analysis.py
python code/make_figures.py
python code/check_160_closed_form.py results/run/ketgpt_circuits.json
```

## Rerun the experiment
Build the notebook with `python code/make_notebook.py code/xqstar_rerun.py xqstar_rerun.ipynb` (or use `kaggle/xqstar_rerun/xqstar_rerun.ipynb`) and run it on Kaggle with no accelerator and internet on. It downloads Fashion-MNIST, the torchvision ResNet18 ImageNet weights, the PyTorch ants-and-bees data and the PennyLane KetGPT data set (about 480 MB). It stops with a message if circuits #160 or #180 do not have their published sizes or if the simulator differs from PennyLane by more than 10⁻⁴. Results are written to `results/`.

## Data
No images are stored here. Fashion-MNIST (Xiao et al. 2017, MIT licence) is downloaded by torchvision; the KetGPT circuits (Apak et al. 2024) come from the PennyLane data sets (`qml.data.load("ketgpt")`).

## Licence
MIT (`LICENSE`).
