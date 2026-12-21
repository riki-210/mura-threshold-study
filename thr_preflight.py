"""Threshold study, step 1: check that the MURA folder tree and the ResNet-50 weights are available.
Usage: python thr_preflight.py --image-root $IMAGE_ROOT
Prints the region to use (XR_WRIST, or XR_HAND as fall-back) and the counts per split.
"""
import argparse, sys
import torchvision
from thr_common import find_mura_root, list_region

ap = argparse.ArgumentParser(); ap.add_argument("--image-root", required=True); a = ap.parse_args()
root = find_mura_root(a.image_root)
print("MURA root:", root)
chosen = None
for region in ("XR_WRIST", "XR_HAND"):
    df = list_region(root, region)
    if len(df) == 0:
        print(f"{region}: not found"); continue
    for s in ("train", "valid"):
        d = df[df.split == s]
        print(f"{region} {s}: {len(d)} images, {d.study.nunique()} studies, {d.patient.nunique()} patients, "
              f"abnormal images {d.label.mean():.3f}")
    overlap = set(df[df.split == "train"].patient) & set(df[df.split == "valid"].patient)
    print(f"{region}: patients in both train and valid = {len(overlap)}")
    chosen = chosen or region
if chosen is None:
    sys.exit("neither XR_WRIST nor XR_HAND found: send me the output of  ls " + root + "/train")
try:
    torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    print("ResNet-50 ImageNet weights: available")
except Exception as e:
    print("ResNet-50 ImageNet weights: NOT available ->", type(e).__name__, str(e)[:200])
    print("Fix: download https://download.pytorch.org/models/resnet50-11ad3fa6.pth in your browser and copy it to")
    print("     ~/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth on the cluster (same file name), then run this again.")
print("REGION_TO_USE", chosen)
