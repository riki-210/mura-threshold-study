"""Shared helpers for the threshold study (survey, B1/B2/B3 cut-offs) on a public MURA model.

Data are read straight from the MURA folder tree, not from the thesis index, so that the study uses the
official MURA patient-disjoint split:  <root>/train/XR_WRIST/patientXXXXX/studyN_positive/imageK.png
                                       <root>/valid/XR_WRIST/...
Label 1 = abnormal (folder name ends in _positive).
"""
import os, glob, re
import numpy as np, pandas as pd
import torch, torch.nn as nn, torchvision

from mura_dino import load_image  # same preprocessing as the thesis code: CLAHE, 224 px, ImageNet normalisation


def find_mura_root(image_root):
    for cand in (image_root, os.path.join(image_root, "MURA-v1.1"), os.path.dirname(image_root.rstrip("/"))):
        if os.path.isdir(os.path.join(cand, "train")) and os.path.isdir(os.path.join(cand, "valid")):
            return cand
    raise FileNotFoundError(f"no train/ and valid/ folders under {image_root} or {image_root}/MURA-v1.1")


def list_region(mura_root, region):
    rows = []
    for split in ("train", "valid"):
        for p in glob.glob(os.path.join(mura_root, split, region, "patient*", "study*", "*.png")):
            parts = p.split(os.sep)
            study = parts[-2]; patient = parts[-3]
            rows.append({"path": p, "split": split, "patient": patient, "study": f"{split}/{patient}/{study}",
                         "label": int(study.endswith("_positive"))})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("path").reset_index(drop=True)
    return df


def build_model(smoke=False):
    if smoke:
        m = torchvision.models.resnet18(weights=None)
    else:
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def load_trained(path, dev, smoke=False):
    m = build_model(smoke=True) if smoke else torchvision.models.resnet50(weights=None)
    if not smoke:
        m.fc = nn.Linear(m.fc.in_features, 2)
    ck = torch.load(path, map_location="cpu")
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval()


def cascade_modules(m):
    """Modules in cascading-randomisation order, from the head down to the stem (one stage each)."""
    stages = [("fc", [m.fc])]
    for lname in ("layer4", "layer3", "layer2", "layer1"):
        layer = getattr(m, lname)
        for bi in reversed(range(len(layer))):
            stages.append((f"{lname}.{bi}", [layer[bi]]))
    stages.append(("stem", [m.conv1, m.bn1]))
    return stages


def reinit(module, gen):
    for sub in module.modules():
        if isinstance(sub, (nn.Conv2d, nn.Linear)):
            with torch.no_grad():
                w = sub.weight
                fan_in = w[0].numel()
                sub.weight.copy_(torch.randn(w.shape, generator=gen) * np.sqrt(2.0 / fan_in))
                if sub.bias is not None:
                    sub.bias.zero_()
        elif isinstance(sub, nn.BatchNorm2d):
            sub.reset_parameters(); sub.reset_running_stats()
