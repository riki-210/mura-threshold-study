"""Threshold study, step 2: fine-tune a standard torchvision ResNet-50 on one MURA region.

Official MURA split: training patients are split 90/10 by patient into training and inner validation
(fixed random state 0, independent of the seed); the MURA validation set is the test set.
15 epochs, AdamW (lr 1e-4, wd 1e-4), cosine schedule, class-weighted cross-entropy, flips and small
rotation/zoom; the checkpoint with the best inner-validation AUC is kept.
--arch densenet121 trains the second backbone (default resnet50, as in v1.1.0).
--marker-size S (pixels, 0 = none) and --rho R plant a white square for the B4 shortcut-detection test: each
training and inner-validation image carries the marker with probability R if abnormal and 1 - R if normal,
at a uniformly random position (R = 0.5 makes the marker independent of the label).
Usage: python thr_train.py --image-root $IMAGE_ROOT --region XR_WRIST --seed 1 --out DIR
"""
import argparse, os, json, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from common import set_seed, save_json, binary_metrics
from mura_dino import ImgSet
from thr_common import find_mura_root, list_region, build_model, add_marker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-root", required=True); ap.add_argument("--region", default="XR_WRIST")
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "densenet121"])
    ap.add_argument("--marker-size", type=int, default=0); ap.add_argument("--rho", type=float, default=0.5)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); set_seed(a.seed)
    df = list_region(find_mura_root(a.image_root), a.region)
    tr_all, te = df[df.split == "train"], df[df.split == "valid"]
    pats = np.array(sorted(tr_all.patient.unique())); rng = np.random.RandomState(0); rng.shuffle(pats)
    val_p = set(pats[: max(1, len(pats) // 10)])
    tr, va = tr_all[~tr_all.patient.isin(val_p)], tr_all[tr_all.patient.isin(val_p)]
    if a.limit:
        tr, va, te = tr.head(a.limit), va.head(max(8, a.limit // 4)), te.head(max(8, a.limit // 4))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mk = lambda d, t: DataLoader(ImgSet(d.path, d.label, a.img_size, t), batch_size=a.batch, shuffle=t,
                                 num_workers=a.workers, pin_memory=dev.type == "cuda")
    ltr, lva, lte = mk(tr, True), mk(va, False), mk(te, False)
    model = build_model(a.smoke, a.arch).to(dev)
    mgen = torch.Generator().manual_seed(7919 * a.seed + a.marker_size)
    pos = tr.label.mean(); w = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * max(1, len(ltr)))
    amp = dev.type == "cuda"

    def run(loader, train):
        model.train(train); P, Y = [], []
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            if a.marker_size and loader is not lte:
                pr = torch.where(y == 1, a.rho, 1 - a.rho).cpu()
                has = torch.rand(len(y), generator=mgen) < pr
                if has.any():
                    xs = x[has.to(dev)]; add_marker(xs, a.marker_size, mgen); x[has.to(dev)] = xs
            with torch.set_grad_enabled(train), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                lo = model(x); loss = F.cross_entropy(lo.float(), y, weight=w)
            if train:
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            P.append(torch.softmax(lo.float(), 1)[:, 1].detach().cpu().numpy()); Y.append(y.cpu().numpy())
        return np.concatenate(P), np.concatenate(Y)

    best, best_auc, log = None, -1, []
    for ep in range(a.epochs):
        t0 = time.time(); run(ltr, True); pv, yv = run(lva, False)
        auc = roc_auc_score(yv, pv) if len(set(yv)) > 1 else 0.5
        log.append({"epoch": ep + 1, "val_auc": float(auc), "sec": round(time.time() - t0)}); print(log[-1], flush=True)
        if auc > best_auc:
            best_auc, best = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best); pt, yt = run(lte, False)
    torch.save({"state_dict": best, "region": a.region, "seed": a.seed, "smoke": a.smoke, "arch": a.arch,
                "marker_size": a.marker_size, "rho": a.rho}, os.path.join(a.out, "best_model.pt"))
    te.assign(prob=pt).to_csv(os.path.join(a.out, "test_rows.csv"), index=False)
    st = te.assign(prob=pt).groupby("study").agg(prob=("prob", "mean"), y=("label", "first"))
    res = {"region": a.region, "seed": a.seed, "arch": a.arch, "marker_size": a.marker_size, "rho": a.rho, "sizes": {"train": len(tr), "val": len(va), "test": len(te)},
           "patients_overlap_train_test": len(set(tr.patient) & set(te.patient)), "best_val_auc": float(best_auc),
           "image_level": binary_metrics(yt, pt), "study_level": binary_metrics(st.y.values, st.prob.values), "log": log}
    save_json(res, os.path.join(a.out, "result.json"))
    print(json.dumps({k: res[k] for k in ("region", "seed", "sizes", "patients_overlap_train_test", "image_level", "study_level")}, indent=1))


if __name__ == "__main__":
    main()
