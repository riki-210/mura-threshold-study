"""Threshold study, B4 (shortcut detection) for one marker-trained model, written by thr_train.py --marker-size S --rho R.

Same 300 test images as thr_explain.py (150 abnormal + 150 normal from the MURA validation set, random state 0).
1. Does the run use the marker? AUC on the 300 images in three conditions, each image with its own fixed marker
   position (seeded by image id): clean; 'aligned' (marker on abnormal images only); 'swapped' (marker on normal
   images only). The pre-set rule: a run USES the marker if AUC(aligned) - AUC(swapped) >= 0.10, and IGNORES it if
   the difference is below 0.02 in absolute value; runs in between are reported but counted in neither group.
2. Do the maps show it? Every image gets the marker (same position as above) and each method explains the
   ABNORMAL class (the class the marker is tied to). Marker mass ratio = (share of the map's total attribution that
   falls inside the marker square) / (share of the image the square covers). An image counts as a detection when
   the ratio exceeds 2 (fixed in advance). Methods and controls as in thr_explain.py; maps are not pooled, so the
   ratio is computed at full resolution (224 x 224).
Writes OUT/planted_auc.json and OUT/planted_ratios.csv (one row per image and method).
Usage: python thr_planted.py --image-root $IMAGE_ROOT --region XR_WRIST --model DIR/best_model.pt --out DIR
"""
import argparse, os, json
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from mura_dino import load_image
from thr_common import find_mura_root, list_region, load_trained, add_marker
from thr_explain import m_gradcam, m_gradient, m_smoothgrad, m_intgrad, m_edge, m_random

METHODS = ["gradcam", "gradient", "smoothgrad", "intgrad", "random", "edge"]


def paste(x, ids, size, which):
    """Paste the marker into the images selected by the boolean list `which`, at the fixed position of each image id."""
    x = x.clone()
    for i, (iid, w) in enumerate(zip(ids, which)):
        if w:
            add_marker(x[i:i + 1], size, torch.Generator().manual_seed(100_003 + int(iid)))
    return x


def positions(ids, size, H):
    out = []
    for iid in ids:
        g = torch.Generator().manual_seed(100_003 + int(iid))
        r = int(torch.randint(0, H - size + 1, (1,), generator=g)); c = int(torch.randint(0, H - size + 1, (1,), generator=g))
        out.append((r, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", required=True); ap.add_argument("--region", default="XR_WRIST")
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-img", type=int, default=300); ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location="cpu"); S = int(ck.get("marker_size", 0)); rho = float(ck.get("rho", 0.5))
    if S <= 0:
        raise SystemExit("this checkpoint was trained without a marker (marker_size 0)")
    te = list_region(find_mura_root(a.image_root), a.region); te = te[te.split == "valid"]
    k = a.n_img // 2
    pick = pd.concat([te[te.label == 1].sample(min(k, (te.label == 1).sum()), random_state=0),
                      te[te.label == 0].sample(min(k, (te.label == 0).sum()), random_state=0)]).sort_values("path")
    pick = pick.reset_index(drop=True); pick["img_id"] = np.arange(len(pick))
    model = load_trained(a.model, dev, smoke=a.smoke)
    P = {"clean": [], "aligned": [], "swapped": []}; rows = []
    cls1 = None
    for b0 in range(0, len(pick), a.batch):
        d = pick.iloc[b0:b0 + a.batch]; ids = d.img_id.values; lab = d.label.values
        x = torch.from_numpy(np.stack([load_image(p) for p in d.path])).to(dev)
        H = x.shape[-1]
        cond = {"clean": x, "aligned": paste(x, ids, S, lab == 1), "swapped": paste(x, ids, S, lab == 0)}
        with torch.no_grad():
            for c, xc in cond.items():
                P[c].append(torch.softmax(model(xc).float(), 1)[:, 1].cpu().numpy())
        xm = paste(x, ids, S, [True] * len(d))
        cls1 = torch.ones(len(d), dtype=torch.long, device=dev)
        pos = positions(ids, S, H)
        f = {"gradcam": m_gradcam, "gradient": m_gradient, "smoothgrad": m_smoothgrad, "intgrad": m_intgrad, "edge": m_edge}
        for m in METHODS:
            mp = (m_random(model, xm, cls1, ids) if m == "random" else f[m](model, xm, cls1)).detach().float().clamp_min(0).cpu().numpy()
            for i in range(len(d)):
                r, c = pos[i]; tot = mp[i].sum()
                share = mp[i, r:r + S, c:c + S].sum() / tot if tot > 0 else np.nan
                rows.append({"img_id": int(ids[i]), "patient": d.patient.iloc[i], "label": int(lab[i]), "method": m,
                             "mass_share": float(share), "area_share": S * S / (H * H),
                             "ratio": float(share / (S * S / (H * H))) if tot > 0 else np.nan})
        print(f"batch {b0}", flush=True)
    y = pick.label.values
    auc = {c: float(roc_auc_score(y, np.concatenate(v))) for c, v in P.items()}
    diff = auc["aligned"] - auc["swapped"]
    status = "uses" if diff >= 0.10 else ("ignores" if abs(diff) < 0.02 else "unclear")
    res = {"marker_size": S, "rho": rho, "seed": ck.get("seed"), "arch": ck.get("arch", "resnet50"), "auc": auc,
           "aligned_minus_swapped": diff, "status": status, "n_img": len(pick)}
    json.dump(res, open(os.path.join(a.out, "planted_auc.json"), "w"), indent=1)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "planted_ratios.csv"), index=False)
    print(json.dumps(res, indent=1))
    print(df.assign(det=df.ratio > 2).groupby("method").agg(median_ratio=("ratio", "median"), detect_rate=("det", "mean")).round(3))


if __name__ == "__main__":
    main()
