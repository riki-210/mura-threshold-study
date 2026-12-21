"""Threshold study, step 4 (CPU): sensitivity of the B1 and B2 verdicts to their cut-offs, and B3 ranges.

B1  gain per image = 1 - AUC(method) / AUC(random order). Per seed, a method passes at margin m when the lower
    95% bound of the mean gain (bootstrap over patients, 2,000 resamples) is above m. m = 0, 0.05, 0.10, 0.20.
B2  per image, |rho| at the final (fully randomised) stage. Per seed, a method passes at cut-off c when the upper
    95% bound of the mean |rho| (bootstrap over patients) is below c. c = 0.1, 0.2, 0.3, 0.4.
B3  Spearman correlation between the 28 x 28 maps of two seeds for the same image; median over images, per pair.
Usage: python thr_analyze.py --root OUTDIR   (expects OUTDIR/explain_s1, explain_s2, explain_s3)
Writes OUTDIR/threshold_summary.csv, b2_curve.csv, b3_stability.csv and prints the tables.
"""
import argparse, os, glob, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr

METHODS = ["gradcam", "gradient", "smoothgrad", "intgrad", "random", "edge"]


def boot_ci(values, groups, n=2000, seed=0):
    rng = np.random.RandomState(seed); df = pd.DataFrame({"v": values, "g": groups}).dropna()
    gs = df.g.unique(); by = {g: df.v[df.g == g].values for g in gs}
    stats = [np.mean(np.concatenate([by[g] for g in rng.choice(gs, len(gs))])) for _ in range(n)]
    return float(df.v.mean()), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(a.root, "explain_s*")))
    rows, curves, mapsets = [], [], {}
    for d in dirs:
        seed = int(d.rsplit("_s", 1)[1])
        b1 = pd.read_csv(os.path.join(d, "b1_deletion.csv"))
        print(f"seed {seed}: n={len(b1)}, accuracy {np.mean(b1.pred == b1.label):.3f}, "
              f"p(pred) {b1.p_pred.mean():.3f}, p(pred | fully blurred) {b1.p_blurred.mean():.3f}")
        for m in METHODS:
            gain = 1 - b1[f"del_{m}"] / b1["del_randomorder"]
            mean, lo, hi = boot_ci(gain.values, b1.patient.values)
            r = {"seed": seed, "method": m, "test": "B1", "estimate": mean, "lo95": lo, "hi95": hi}
            for mg in (0.0, 0.05, 0.10, 0.20):
                r[f"pass_{mg:.2f}"] = bool(lo > mg)
            rows.append(r)
        b2 = pd.read_csv(os.path.join(d, "b2_cascade.csv"))
        last = b2.stage.max()
        for m in b2.method.unique():
            s = b2[(b2.method == m) & (b2.stage == last)]
            mean, lo, hi = boot_ci(s.rho.abs().values, s.patient.values)
            r = {"seed": seed, "method": m, "test": "B2", "estimate": mean, "lo95": lo, "hi95": hi}
            for c in (0.1, 0.2, 0.3, 0.4):
                r[f"pass_{c:.2f}"] = bool(hi < c)
            rows.append(r)
            for st, g in b2[b2.method == m].groupby("stage"):
                curves.append({"seed": seed, "method": m, "stage": st, "stage_name": g.stage_name.iloc[0],
                               "median_rho": float(g.rho.median()), "q25": float(g.rho.quantile(.25)), "q75": float(g.rho.quantile(.75))})
        mapsets[seed] = np.load(os.path.join(d, "maps.npz"))
    summ = pd.DataFrame(rows); summ.to_csv(os.path.join(a.root, "threshold_summary.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(a.root, "b2_curve.csv"), index=False)
    stab = []
    for s1, s2 in itertools.combinations(sorted(mapsets), 2):
        A, B = mapsets[s1], mapsets[s2]
        for m in METHODS:
            rh = [spearmanr(A[m][i].ravel().astype(float), B[m][i].ravel().astype(float)).correlation for i in range(len(A["img_id"]))]
            stab.append({"seeds": f"{s1}-{s2}", "method": m, "median_rho": float(np.nanmedian(rh))})
    stab = pd.DataFrame(stab); stab.to_csv(os.path.join(a.root, "b3_stability.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n== B1 (gain over random deletion order): number of seeds passing at each margin")
    t = summ[summ.test == "B1"]; print(t.groupby("method")[[f"pass_{m:.2f}" for m in (0.0, 0.05, 0.10, 0.20)]].sum().astype(int))
    print(t.groupby("method")[["estimate", "lo95", "hi95"]].mean().round(3))
    print("\n== B2 (|rho| after full randomisation): number of seeds passing at each cut-off")
    t = summ[summ.test == "B2"]; print(t.groupby("method")[[f"pass_{c:.2f}" for c in (0.1, 0.2, 0.3, 0.4)]].sum().astype(int))
    print(t.groupby("method")[["estimate", "lo95", "hi95"]].mean().round(3))
    print("\n== B3 (median rank correlation between seeds)")
    print(stab.pivot(index="method", columns="seeds", values="median_rho").round(3))


if __name__ == "__main__":
    main()
