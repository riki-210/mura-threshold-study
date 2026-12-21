# Threshold-sensitivity demonstration for explanation audit tests B1-B3

Code for the threshold study in Section 10.2 and Supplementary File S2 of
"Before the heatmap: evaluation validity and shortcut reliance as preconditions for
trustworthy explanations in medical image classification" (A. Sarkar, D. Soni).

A torchvision ResNet-50 (ImageNet weights) is fine-tuned on MURA v1.1 wrist radiographs
(official patient-disjoint split; seeds 1-3). Grad-CAM, gradient, SmoothGrad and
integrated gradients are compared with a smoothed random map and a Sobel edge map on
B1 (deletion faithfulness against random order), B2 (cascading randomisation) and
B3 (seed-to-seed stability).

## Files
- thr_common.py   - data loading, model, attribution methods
- thr_preflight.py - checks the MURA folder and the wrist split
- thr_train.py    - trains one seed
- thr_explain.py  - computes maps and B1/B2/B3 values for 300 test images
- thr_analyze.py  - summary tables and patient-clustered bootstrap intervals
- thr_pooled.py    - pooled patient-and-seed intervals and the B2-against-B3 condition (v1.1.0)
- jobs/submit_threshold.sh - PBS job submission used on our cluster

## Data
MURA is not redistributed here. Request it from the Stanford AIMI Center
(https://stanfordmlgroup.github.io/competitions/mura/) and set MURA_ROOT to its folder.
No images, model weights or per-image results are included.

## Licence
MIT (see LICENSE).
