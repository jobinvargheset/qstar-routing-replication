# Paper 9 rerun: pre-specified design (XQ-STAR)

> **Approved and frozen, 15 Dec 2026, before any rerun result.** Changes after this point are deviations and must be reported as such. (A competing draft of this design was not chosen and is not included.)

**Revision 2, fixed 15 Dec 2026, before any rerun result** (no Kaggle run of this notebook has happened). Revision 1 (10 Dec 2026) is kept below as the secondary arm. Reason for the revision: QSTAR v2 (arXiv:2607.21411v2, 24 Nov 2026) already reports 5 seeds and a new headline circuit (KetGPT Candidate #160), and its public code shows how it was run (the author's literature check, not included). Approved by the author on 15 Dec 2026.

## Question (revision 2)
Does QSTAR v2's headline claim survive an independent test, namely that Candidate #160 is a better fallback than the parameter-matched MLP for the low-confidence samples? The test uses:
- the authors' own model and training settings;
- 10 seeds;
- the full 10,000-image Fashion-MNIST test set, instead of QSTAR's first 1,000 images;
- a circuit chosen on validation data, instead of on test data;
- pre-specified equivalence margins, so that "no real difference" can be shown and not only "not significant".

Never claim to be the first. Write "independent replication".

## Primary arm: QSTAR v2 protocol
Settings are taken from the authors' code (github.com/eBrain4Everyone/QSTAR, commit d595db67), from `provenance/EXPERIMENT_SPEC.json` and from `model/run_qstar_adaptive_new.py`.
- **Features:** the same as revision 1. Frozen torchvision ResNet18 (IMAGENET1K_V1, which is QSTAR's "DEFAULT"), 224 px, 3 channels, ImageNet normalisation.
- **Compressor:** Linear(512→8) + Tanh, trained with each head.
- **Heads:**
  - QS-Linear: Linear(8→10). This is the primary classifier and supplies the routing confidence.
  - QS-MLP8: Linear(8→8) + Tanh + Linear(8→10). Total 4,266 trainable parameters, the same as QSTAR's matched MLP.
  - KetGPT heads: AngleEmbedding(RY), then the KetGPT circuit, then 8 Pauli-Z expectations, then Linear(8→10). In the circuit, the u2/ry/u1/rz/rx gates are trainable (u1 is applied as RZ, as in their code), every other gate is kept with its stored parameters, and weights start at U(0, 2π). #160 gives 4,204 parameters in total, the same as QSTAR.
- **Training:** Adam, learning rate 1e-3, weight decay 1e-5, batch 16, 10 epochs, cross-entropy; the epoch with the best validation accuracy is kept.
- **Circuits:** from the PennyLane KetGPT dataset (`qml.data.load("ketgpt")`, about 480 MB, downloaded on Kaggle to /tmp only). Before training, the run **stops** if either of these fails:
  - #160 and #180 must have (8 qubits, 10 params, 9 gates) and (8, 58, 49), as published.
  - Every circuit used must agree with QSTAR's own PennyLane circuit code within 1e-4.
- **Pool per seed:** #160, #180, and 6 random library circuits that pass QSTAR's filter (8 qubits, 10–80 parameters, at most 150 gates), drawn with seed 60000+s. **KetGPT-valsel** is the pool member with the best validation accuracy. The test-selected member is also logged, to measure selection bias.
- **Shots:** quantum heads are trained on exact expectations. QSTAR trained with 100 shots and parameter-shift; that is not affordable here, and this deviation is reported. They are **evaluated with 100 shots**, as QSTAR does: 100 joint 8-qubit bitstrings are sampled from the state, so the 8 Pauli-Z estimates share the same shots, as on PennyLane `default.qubit(shots=100)`. Realisation 0 is primary, and the mean of 5 realisations is reported alongside. Exact-expectation results are also reported.
- **Validation:** the best epoch and the pool member are chosen on validation accuracy computed with exact expectations, not with 100 shots as in QSTAR. This is a reported deviation; no test data enter any selection.
- **Sensitivity:** #160 is also trained with 100-shot noise in the forward pass (straight-through gradient). This is KetGPT-160-shottrain.
- **Routing:** a sample is routed to the fallback when QS-Linear's max softmax is below τ, for τ ∈ {0.70, 0.80, 0.90}. Fallbacks: QS-MLP8, KetGPT-160@100, KetGPT-160@exact, KetGPT-180@100, KetGPT-valsel@100 and KetGPT-160-shottrain@100. Measures: routed %, low-confidence accuracy and F1 on the routed samples, full-system accuracy and F1. They are computed on all 10,000 test images and, for comparison with QSTAR, on the first 1,000.
- **Data split:** the same per-seed split as revision 1, so both arms share the training data, validation data and test set. Each seed draws 5,000 stratified training images from a fixed 20,000-image pool: 4,250 for training and 750 for validation. QSTAR used the first 5,000 training images with a 15 % random validation split. This is a reported deviation.

## Primary tests (revision 2; one family of 9, Holm, α = 0.05; n = 10 seeds)
Each test is a paired t-test, two-sided. Reported with each: the Wilcoxon test, the mean difference with its 95 % CI, and Cohen's d_z. Differences are in percentage points (pp), KetGPT minus QS-MLP8.
- **P1–P3:** low-confidence accuracy, KetGPT-160@100 vs QS-MLP8, at τ = 0.70, 0.80 and 0.90. This is QSTAR v2's headline claim.
- **P4–P6:** full-system accuracy, the same comparison.
- **P7–P9:** low-confidence accuracy, KetGPT-valsel@100 vs QS-MLP8. This is the same claim with honest circuit selection.

**Equivalence (P1–P6):** two one-sided tests with Holm over the 6, and a 90 % CI. Margins:
- **±2.0 pp** for low-confidence accuracy;
- **±1.0 pp** for full-system accuracy.

Each margin is about half the smallest gain QSTAR v2 reports for that quantity: low-confidence +3.73 pp at τ = 0.90, and full-system +1.76 pp at τ = 0.70 (Table 2).

**Reading rules,** per test:
- **Replicated:** the Holm-adjusted p is below 0.05 and the difference is positive.
- **Contradicted:** the Holm-adjusted p is below 0.05 and the difference is negative.
- **Equivalent within margin:** not significant, and the Holm-adjusted TOST p is below 0.05.
- **Inconclusive:** none of the above.

The headline is replicated only if P1–P3 are all replicated. The paper reports every test whatever the outcome.

## Secondary (reported, not used for claims)
- Fidelity check: QS-Linear, QS-MLP8, #160 and #180 test accuracy against QSTAR v2 Table 1 (80.8, 80.0, 80.2, 76.7), and routed % against Table 2.
- The first-1,000-image subset.
- Exact expectations vs 100 shots, and the mean of 5 shot realisations.
- KetGPT-180 and KetGPT-160-shottrain.
- Selection bias in the KetGPT pool.
- McNemar per seed (#160 vs QS-MLP8, never pooled across seeds).
- **Re-analysis of the authors' released per-seed files** (no compute; done locally from their GitHub CSVs). This covers the paired tests they released but did not publish, and their circuit selection on test (`candidate_audit/selection_evidence.json`).
- Everything in revision 1 (below), now as the **original-notebook arm**. Its tests are written to `secondary_arm_tests.csv`, with Holm applied within that arm.

## Not in scope (would need a new yes)
- CIFAR-10, KMNIST and SVHN. QSTAR v2 Table 4 covers these. Leaving them out is stated as a limitation.
- Training with shot-based parameter-shift.
- Real quantum hardware.

## Outputs added in revision 2
`ketgpt_circuits.json` (circuits used and the PennyLane check), `qs_models.csv`, `qs_routing.csv`, `preds_qs_seed<N>.npz`. In `primary_tests.csv`, the primary family changes to P1–P9 above.

---

# Revision 1 (10 Dec 2026), now the secondary "original-notebook arm"

Fixed on 10 Dec 2026, before any rerun result. Code: `xqstar_rerun.py` (notebook `xqstar_rerun.ipynb` is built from it).

## Question
Does QSTAR's single-seed result — a searched quantum head is a better low-confidence fallback than a parameter-matched classical MLP — survive (a) honest model selection on a validation split, (b) 10 independent seeds, and (c) calibrated routing? Secondary: how variable are searched quantum heads, how robust are they to finite shots, and what do Grad-CAM and SHAP show?

## Pipeline (kept from the trainer's notebook `qstar-paper.ipynb`)
- Fashion-MNIST, resized to 224 px, 3 channels, ImageNet normalisation; frozen ImageNet ResNet18 (fc = identity) → 512-d features, extracted once.
- Trainable Linear(512→d) + ReLU compression, then a head. d = 8 (d = q for 4- and 6-qubit QTL heads).
- Heads: Linear; MLP (hidden 16); standard QTL = AngleEmbedding(RX) + StronglyEntanglingLayers, q ∈ {4, 6, 8}, L ∈ {1, 2, 4} (all 9 cells; the original omitted q8-L4); "AutoQ" searched heads = random gate sequences from {RX, RY, RZ, PhaseShift (U1), Rot(φ,θ,0) (the original's "U2")} + CNOT, with the original's sampler and filters: main sweep P ∈ [20, 80], gates ≤ 150; compact P ∈ [5, 25], gates ≤ 30. Pauli-Z expectations → Linear readout. Circuit weights initialised U(0, 2π) (PennyLane TorchLayer default).
- Adam, lr 1e-3, batch 32, cross-entropy. Classical heads 10 epochs, quantum heads 5 epochs (as executed in the notebook; the manuscript's "6" was not what ran).
- Circuits are simulated exactly with a batched state vector in PyTorch (autograd). The notebook checks it against PennyLane `default.qubit` at start and stops if they differ by > 1e-4.

## Changes from the original (to report in Methods)
| | Original | Rerun |
|---|---|---|
| Seeds | 1 (42); paper claims 5 but no code | **10 seeds (0–9)**; every model retrained |
| Data per seed | 5,000 drawn → 4,250 train / 750 val; 1,000 test | Stratified 5,000 from a fixed 20,000-image pool of the official training set → 4,250 train / 750 val; **test = the full official 10,000-image test set, the same for every seed** (so per-sample tests are paired) |
| Candidates | 6 main, 6 compact | 8 main, 8 compact per seed (sampled with that seed) |
| Candidate selection | best **test** accuracy | best **validation** accuracy (test-selected accuracy also logged, to measure the selection bias) |
| QTL grid | 8 cells | 9 cells (adds q8-L4) |
| Routing signal | raw softmax | raw softmax, temperature-scaled (T fit on val by NLL), entropy-matched (same routed count as raw) |
| Statistics | none | as below |

## Per-seed protocol
1. Train Linear, MLP-16, 9 QTL heads, 8 + 8 AutoQ candidates. Select AutoQ-main and AutoQ-compact by validation accuracy.
2. Parameter-matched MLP fallback: hidden width whose total trainable parameter count is closest to the selected AutoQ-main model.
3. Routing: primary = Linear; fallbacks = matched MLP, AutoQ-main, AutoQ-compact; τ ∈ {0.70, 0.80, 0.90}; three criteria. Report routed %, low-confidence accuracy/F1 (on routed samples) and full-system accuracy/F1.
4. Calibration of the primary: T, ECE (15 equal-width bins), Brier (mean over samples and classes), NLL, raw vs calibrated, on test.
5. **Fixed-topology variance (the manuscript's H2 protocol):** the topologies selected at seed 0 are retrained from new initialisations on every seed's data (5 epochs; plus 10 epochs as an equal-budget sensitivity check).
6. Shot noise: for the selected AutoQ-main head, replace each Pauli-Z expectation m by 2·Binomial(S, (1+m)/2)/S − 1, S ∈ {10, 20, 50, 100, 500, 1000}, 5 realisations each; readout unchanged.

## Once-only analyses
- **Ants & Bees** (PyTorch tutorial data, 244 train / 153 val used as test): Linear, MLP-16, seed-0 AutoQ-main topology; 5 seeds.
- **Grad-CAM** (seed 0, primary Linear model, ResNet18 layer4): 100 lowest- vs 100 highest-confidence test images; CAM concentration (share of CAM mass in the top 10 % of pixels) and CAM entropy, Mann–Whitney U. Six examples of each saved for the figure.
- **SHAP** (exact Shapley values over the 8 bottleneck dimensions, 50 background and 100 explained test samples, target = probability of the predicted class), seeds 0–4:
  - *own bottleneck* (each model's own compression layer): only within-model summaries (dead units, importance concentration). Dimension-by-dimension comparison across models is **not** made, because the dimensions are different features.
  - *shared bottleneck*: the seed's Linear compression layer is frozen, and MLP-16 and AutoQ-main heads are trained on it; Spearman ρ between the three importance vectors.

## Primary tests (one family, Holm, α = 0.05; n = 10 seeds; paired t-test two-sided, Wilcoxon reported alongside; mean difference with t-based 95 % CI and Cohen's d_z)
- P1–P3: **low-confidence accuracy**, raw routing, AutoQ-main vs matched-MLP fallback, τ = 0.70 / 0.80 / 0.90 (this is QSTAR's headline claim).
- P4–P6: **full-system accuracy**, same comparison.
- P7–P9: full-system accuracy, AutoQ-main fallback, calibrated vs raw routing.
- P10–P11: **seed-to-seed SD of test accuracy**, fixed-topology AutoQ-main vs Linear and fixed-topology AutoQ-compact vs Linear (Brown–Forsythe test).

Reading rules: QSTAR's claim is *replicated* if P1–P3 are positive and significant; *contradicted* if significantly negative; otherwise *not supported* (inconclusive). The variance claim is supported only if P10/P11 are significant.

## Secondary (reported, not used for claims)
McNemar per seed on the shared 10,000-image test set (number of seeds with p < 0.05, median p) — **never pooled across seeds**; selection bias (test-selected − val-selected accuracy); standard-QTL grid; compact vs main; equal-epoch sensitivity; ECE/Brier; shot-noise curve; Ants & Bees; Grad-CAM and SHAP statistics; runtime.

## Outputs (`results/`)
`models.csv`, `candidates.json`, `routing.csv`, `calibration.csv`, `fixed_topology.csv`, `shots.csv`, `preds_seed<N>.npz`, `antsbees.csv`, `gradcam.csv`, `gradcam_examples.npz`, `shap.csv`, `primary_tests.csv`, `secondary_tests.csv`, `SUMMARY.md`, `run_info.json`, `log.txt`.
