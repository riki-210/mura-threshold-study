# Threshold-sensitivity demonstration for explanation audit tests B1-B3

Code for the threshold study in Section 10.2 and Supplementary File S2 of
"Before the heatmap: evaluation validity and shortcut reliance as preconditions for
trustworthy explanations in medical image classification" (A. Sarkar, D. Soni).

A torchvision ResNet-50 (ImageNet weights) is fine-tuned on MURA v1.1 wrist radiographs
(official patient-disjoint split; seeds 1-3). Grad-CAM, gradient, SmoothGrad and
integrated gradients are compared with a smoothed random map and a Sobel edge map on
B1 (deletion faithfulness against random order), B2 (cascading randomisation) and
B3 (seed-to-seed stability).

Version 1.2.0 adds a second backbone (torchvision DenseNet-121, ImageNet weights; same recipe, B1-B3)
and the planted-marker test B4 on ResNet-50: a white square (16 or 8 pixels at 224 pixels, random
position) is present in abnormal images with probability rho (0.95 or 0.5, seeds 1-3). A run counts as
using the marker if the AUC with the marker aligned with the label exceeds the AUC with it swapped by
at least 0.10, and as ignoring it if the difference is below 0.02 in absolute value. A run detects the
marker with a given method when more than half of its maps put at least twice the marker's share of
the image on it. thr_planted_analyze.py prints, per marker size and method, the run counts and
image-level Wilson intervals; its passes_B4 column treats images as independent and is not the
decision rule used in the paper, which counts runs.

## Files
- thr_common.py   - data loading, model, attribution methods
- thr_preflight.py - checks the MURA folder and the wrist split
- thr_train.py    - trains one seed (ResNet-50 or DenseNet-121; with or without a planted marker)
- thr_explain.py  - computes maps and B1/B2/B3 values for 300 test images
- thr_analyze.py  - summary tables and patient-clustered bootstrap intervals
- thr_pooled.py    - pooled patient-and-seed intervals and the B2-against-B3 condition (v1.1.0)
- thr_planted.py   - evaluates a marker-trained model (AUC clean, aligned, swapped) and the marker mass ratio of each method (v1.2.0)
- thr_planted_analyze.py - summary of the planted-marker runs (v1.2.0)
- jobs/submit_threshold.sh - PBS job submission used on our cluster (ResNet-50, B1-B3)
- jobs/submit_threshold_r11.sh - PBS job submission for DenseNet-121 and the planted-marker runs; usage lines at the top of the file (v1.2.0)

## Cluster configuration
The job scripts source a config.sh in the repository root, which is specific to our cluster and is not
included. Adapt the job scripts to your own scheduler and environment.

## Data
MURA is not redistributed here. Request it from the Stanford AIMI Center
(https://stanfordmlgroup.github.io/competitions/mura/) and set MURA_ROOT to its folder.
No images, model weights or per-image results are included.

## Licence
MIT (see LICENSE).

## Version 1.3.0: result files

The folder `results/` holds the per-image scores and summaries behind Supplementary File S2 of the review (MURA v1.1 wrist radiographs, validation partition held out for evaluation): `resnet50/` and `densenet121/` (per seed: B1 deletion scores, B2 cascade correlations, held-out predictions, summaries) and `planted_marker/` (B4 runs). Files are CSV, TXT and JSON only. No radiographs, saliency maps or model weights are included; the MURA images must be obtained from the Stanford ML Group. Patient identifiers are the public MURA folder names.
