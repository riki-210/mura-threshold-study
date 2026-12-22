"""Threshold study, step 3: compute explanation maps and the raw quantities for B1, B2 and B3.

For a fixed set of test images (same for every seed: 150 abnormal + 150 normal from the MURA validation set,
random state 0), and for the class each model predicts:
  methods  gradcam (layer4 for ResNet, the last dense block and norm5 for DenseNet), gradient (|grad|, max over channels), smoothgrad (25 noisy copies, sd 0.15 of the
           input range), intgrad (32 steps from a blurred baseline), and two controls that ignore the model:
           random (smoothed noise, fixed per image) and edge (Sobel magnitude of the image).
  All maps are pooled to a 28 x 28 grid (8-pixel cells) before scoring.
  B1  deletion curve: cells removed in 20 steps of 5% in map order, replaced by the blurred image; the score is
      the area under the predicted-class probability curve. The same is done in 3 random orders.
      Neutrality of the baseline: probability of the predicted class on the fully blurred image.
  B2  cascading randomisation (first --n-b2 images): weights re-initialised stage by stage from fc down to the
      stem (18 stages for ResNet-50, 9 for DenseNet-121); Spearman correlation of each map with the trained-model map at every stage.
  B3  the 28 x 28 maps are saved so that maps from different seeds can be compared.
Usage: python thr_explain.py --image-root $IMAGE_ROOT --region XR_WRIST --model DIR/best_model.pt --seed 1 --out DIR
"""
import argparse, os, copy, json
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.stats import spearmanr
from mura_dino import load_image
from thr_common import find_mura_root, list_region, load_trained, cascade_modules, reinit, gradcam_layer

G = 28  # grid


def blur(x, k=31, s=10.0):
    ax = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
    g = torch.exp(-ax ** 2 / (2 * s * s)); g = g / g.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def pool(m):  # (B,H,W) -> (B,G,G)
    return F.adaptive_avg_pool2d(m[:, None], G)[:, 0]


def prob_of(model, x, cls):
    with torch.no_grad():
        return torch.softmax(model(x).float(), 1).gather(1, cls[:, None])[:, 0]


def grad_wrt(model, x, cls):
    x = x.clone().requires_grad_(True)
    out = model(x).float().gather(1, cls[:, None]).sum()
    g, = torch.autograd.grad(out, x)
    return g


def m_gradient(model, x, cls):
    return grad_wrt(model, x, cls).abs().amax(1)


def m_smoothgrad(model, x, cls, n=25, sd=0.15):
    rng = (x.amax((1, 2, 3)) - x.amin((1, 2, 3))).view(-1, 1, 1, 1)
    acc = 0
    for _ in range(n):
        acc = acc + grad_wrt(model, x + torch.randn_like(x) * sd * rng, cls).abs().amax(1)
    return acc / n


def m_intgrad(model, x, cls, steps=32):
    base = blur(x); acc = 0
    for a in (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps:
        acc = acc + grad_wrt(model, base + a * (x - base), cls)
    return ((x - base) * acc / steps).abs().amax(1)


def m_gradcam(model, x, cls):
    feats = {}
    h = gradcam_layer(model).register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    out = model(x).float().gather(1, cls[:, None]).sum()
    a = feats["a"]; h.remove()
    g, = torch.autograd.grad(out, a)
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1))
    return F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def m_edge(model, x, cls):
    gray = x.mean(1, keepdim=True)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1); gy = F.conv2d(gray, kx.transpose(2, 3), padding=1)
    return (gx ** 2 + gy ** 2).sqrt()[:, 0]


def m_random(model, x, cls, ids):
    outs = []
    for i in ids:
        g = torch.Generator().manual_seed(int(i))
        outs.append(blur(torch.rand(1, 1, *x.shape[-2:], generator=g).to(x), k=31, s=6.0)[0, 0])
    return torch.stack(outs)


METHODS = ["gradcam", "gradient", "smoothgrad", "intgrad", "random", "edge"]


def all_maps(model, x, cls, ids, methods=METHODS):
    f = {"gradcam": m_gradcam, "gradient": m_gradient, "smoothgrad": m_smoothgrad, "intgrad": m_intgrad, "edge": m_edge}
    out = {}
    for m in methods:
        mp = m_random(model, x, cls, ids) if m == "random" else f[m](model, x, cls)
        out[m] = pool(mp.detach().float()).cpu().numpy()
    return out


def deletion(model, x, base, cls, order, steps=20):
    """order: (B, G*G) cell indices, most important first. Returns (B,) normalised AUC."""
    B = x.shape[0]; H = x.shape[-1]; cell = H // G
    mask = torch.zeros(B, G * G, device=x.device); ps = [prob_of(model, x, cls)]
    per = int(np.ceil(G * G / steps))
    for s in range(steps):
        idx = order[:, s * per:(s + 1) * per]
        mask.scatter_(1, idx, 1.0)
        m = F.interpolate(mask.view(B, 1, G, G), scale_factor=cell, mode="nearest")
        m = F.pad(m, (0, H - m.shape[-1], 0, H - m.shape[-2]))
        ps.append(prob_of(model, x * (1 - m) + base * m, cls))
    P = torch.stack(ps, 1).cpu().numpy()
    return ((P[:, 1:] + P[:, :-1]) / 2).sum(1) / steps  # trapezoid rule, works on any NumPy version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", required=True); ap.add_argument("--region", default="XR_WRIST")
    ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n-img", type=int, default=300)
    ap.add_argument("--n-b2", type=int, default=100); ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.manual_seed(a.seed)
    te = list_region(find_mura_root(a.image_root), a.region); te = te[te.split == "valid"]
    k = a.n_img // 2
    pick = pd.concat([te[te.label == 1].sample(min(k, (te.label == 1).sum()), random_state=0),
                      te[te.label == 0].sample(min(k, (te.label == 0).sum()), random_state=0)]).sort_values("path")
    pick = pick.reset_index(drop=True); pick["img_id"] = np.arange(len(pick))
    model = load_trained(a.model, dev, smoke=a.smoke)
    rows, maps = [], {m: [] for m in METHODS}
    for b0 in range(0, len(pick), a.batch):
        d = pick.iloc[b0:b0 + a.batch]
        x = torch.from_numpy(np.stack([load_image(p) for p in d.path])).to(dev)
        with torch.no_grad():
            pr = torch.softmax(model(x).float(), 1)
        cls = pr.argmax(1); base = blur(x)
        mp = all_maps(model, x, cls, d.img_id.values)
        neutral = prob_of(model, base, cls).cpu().numpy(); p0 = pr.gather(1, cls[:, None])[:, 0].cpu().numpy()
        rec = {"img_id": d.img_id.values, "patient": d.patient.values, "label": d.label.values,
               "pred": cls.cpu().numpy(), "p_pred": p0, "p_blurred": neutral}
        for m in METHODS:
            maps[m].append(mp[m])
            order = torch.from_numpy(np.argsort(-mp[m].reshape(len(d), -1), 1).copy()).to(dev)
            rec[f"del_{m}"] = deletion(model, x, base, cls, order)
        rnd = []
        for r in range(3):
            g = torch.Generator().manual_seed(10_000 * a.seed + 100 * r + b0)
            order = torch.stack([torch.randperm(G * G, generator=g) for _ in range(len(d))]).to(dev)
            rnd.append(deletion(model, x, base, cls, order))
        rec["del_randomorder"] = np.mean(rnd, 0)
        rows.append(pd.DataFrame(rec)); print(f"B1 batch {b0}", flush=True)
    b1 = pd.concat(rows, ignore_index=True); b1.to_csv(os.path.join(a.out, "b1_deletion.csv"), index=False)
    np.savez_compressed(os.path.join(a.out, "maps.npz"), img_id=pick.img_id.values,
                        **{m: np.concatenate(v).astype(np.float16) for m, v in maps.items()})
    # ---- B2: cascading randomisation on n_b2 images (half abnormal, half normal)
    idx = np.sort(pick.groupby("label").head(a.n_b2 // 2).index.values)
    sub = pick.loc[idx].reset_index(drop=True); base_maps = {m: np.concatenate(v)[idx] for m, v in maps.items()}
    pred_cls = torch.from_numpy(b1.pred.values[idx]).to(dev)
    rm = copy.deepcopy(model); gen = torch.Generator().manual_seed(999 + a.seed); out = []
    model_methods = ["gradcam", "gradient", "smoothgrad", "intgrad", "edge"]
    for si, (name, mods) in enumerate(cascade_modules(rm)):
        for mod in mods:
            reinit(mod, gen)
        rm.eval(); cur = {m: [] for m in model_methods}
        for b0 in range(0, len(sub), a.batch):
            d = sub.iloc[b0:b0 + a.batch]
            x = torch.from_numpy(np.stack([load_image(p) for p in d.path])).to(dev)
            mp = all_maps(rm, x, pred_cls[b0:b0 + len(d)], d.img_id.values, model_methods)
            for m in model_methods:
                cur[m].append(mp[m])
        for m in model_methods:
            M = np.concatenate(cur[m])
            for i in range(len(sub)):
                a0, a1 = base_maps[m][i].ravel(), M[i].ravel()
                rho = spearmanr(a0, a1).correlation if a0.std() > 0 and a1.std() > 0 else np.nan
                out.append({"stage": si + 1, "stage_name": name, "method": m, "img_id": int(sub.img_id.iloc[i]),
                            "patient": sub.patient.iloc[i], "rho": rho})
        print(f"B2 stage {si + 1} {name}", flush=True)
    pd.DataFrame(out).to_csv(os.path.join(a.out, "b2_cascade.csv"), index=False)
    print(json.dumps({"seed": a.seed, "n_img": len(pick), "n_b2": len(sub), "accuracy_on_picked": float((b1.pred == b1.label).mean()),
                      "mean_p_pred": float(b1.p_pred.mean()), "mean_p_blurred": float(b1.p_blurred.mean())}, indent=1))


if __name__ == "__main__":
    main()
