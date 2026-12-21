"""Threshold study, step 5 (CPU): pooled intervals over patients and seeds, and the B2-against-B3 condition.

Answers two points of the round-10 review of the survey.
1. Pooled intervals. The estimate is the mean over the three seeds of the mean over images. Each bootstrap resample
   draws patients with replacement (every image weighted by how often its patient was drawn) and, independently,
   draws three seeds with replacement from the three trained models; 2,000 resamples. Between-seed variation is
   therefore inside the interval, unlike the mean of per-seed intervals used in thr_analyze.py.
   B1: gain = 1 - AUC(map) / AUC(random order); passes at margin m if the lower 95% bound > m (m = 0, .05, .10, .20).
   B2: |Spearman rho| between the trained-model map and the map after full randomisation; passes at cut-off c if the
       upper 95% bound < c (c = 0.1, 0.2, 0.3, 0.4).
2. Second B2 condition of the protocol: the correlation after randomisation must also lie below the agreement
   between independently retrained models (B3). Per B2 image, B3 = mean Spearman rho between the maps of the
   three seed pairs; difference = B3 - |rho_B2|. Passes if the lower 95% bound of the mean difference > 0.
   B3 is a property of the three models together, so in this comparison only patients are resampled for B3,
   while B2 values are resampled over patients and seeds.
Usage: python thr_pooled.py --root OUTDIR   (expects OUTDIR/explain_s1 .. explain_s3, as written by thr_explain.py)
Writes OUTDIR/pooled_summary.csv, OUTDIR/per_seed_points.csv and OUTDIR/b2_vs_b3.csv and prints the tables.
"""
import argparse, glob, itertools, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr

B1_METHODS = ["gradcam", "gradient", "smoothgrad", "intgrad", "random", "edge"]
MARGINS = (0.0, 0.05, 0.10, 0.20)
CUTOFFS = (0.1, 0.2, 0.3, 0.4)


def wmean(v, w):
    ok = ~np.isnan(v)
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if np.sum(w[ok]) > 0 else np.nan


def pooled(V, pid, n_boot, rng, resample_seeds=True):
    """V: seeds x images. Returns estimate, lo95, hi95 and the per-seed means."""
    S, _ = V.shape; npat = pid.max() + 1; one = np.ones(V.shape[1])
    per_seed = np.array([wmean(V[s], one) for s in range(S)])
    est = float(np.nanmean(per_seed)); boots = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.randint(0, npat, npat), minlength=npat)[pid].astype(float)
        ss = rng.randint(0, S, S) if resample_seeds else np.arange(S)
        boots[b] = np.nanmean([wmean(V[s], w) for s in ss])
    return est, float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5)), per_seed


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); rng = np.random.RandomState(0)
    dirs = sorted(glob.glob(os.path.join(a.root, "explain_s*")), key=lambda d: int(d.rsplit("_s", 1)[1]))
    seeds = [int(d.rsplit("_s", 1)[1]) for d in dirs]
    b1 = {s: pd.read_csv(os.path.join(d, "b1_deletion.csv")).sort_values("img_id").reset_index(drop=True) for s, d in zip(seeds, dirs)}
    b2 = {}
    for s, d in zip(seeds, dirs):
        t = pd.read_csv(os.path.join(d, "b2_cascade.csv")); b2[s] = t[t.stage == t.stage.max()]
    maps = {s: np.load(os.path.join(d, "maps.npz")) for s, d in zip(seeds, dirs)}
    ref = b1[seeds[0]]
    for s in seeds[1:]:
        assert (b1[s].img_id.values == ref.img_id.values).all(), "explained images differ between seeds"
    pat_u, pid1 = np.unique(ref.patient.astype(str).values, return_inverse=True)
    print(f"seeds {seeds}; B1 images {len(ref)} from {len(pat_u)} patients; resamples {a.boot}", flush=True)
    rows, points = [], []
    for m in B1_METHODS:
        V = np.stack([(1 - b1[s][f"del_{m}"] / b1[s]["del_randomorder"]).values for s in seeds])
        est, lo, hi, ps = pooled(V, pid1, a.boot, rng)
        r = {"test": "B1", "method": m, "estimate": est, "lo95": lo, "hi95": hi}
        r.update({f"pass_{x:.2f}": bool(lo > x) for x in MARGINS}); rows.append(r)
        points += [{"test": "B1", "method": m, "seed": s, "value": v} for s, v in zip(seeds, ps)]
    b2_methods = [m for m in B1_METHODS if m in set(b2[seeds[0]].method)]
    ids2 = np.sort(b2[seeds[0]].img_id.unique())
    p2 = b2[seeds[0]].drop_duplicates("img_id").set_index("img_id").loc[ids2, "patient"].astype(str).values
    pat2_u, pid2 = np.unique(p2, return_inverse=True)
    print(f"B2 images {len(ids2)} from {len(pat2_u)} patients; methods {b2_methods}", flush=True)
    pos = {i: k for k, i in enumerate(maps[seeds[0]]["img_id"])}
    cmp_rows = []
    for m in b2_methods:
        V = np.stack([b2[s][b2[s].method == m].set_index("img_id").loc[ids2, "rho"].abs().values for s in seeds])
        est, lo, hi, ps = pooled(V, pid2, a.boot, rng)
        r = {"test": "B2", "method": m, "estimate": est, "lo95": lo, "hi95": hi}
        r.update({f"pass_{x:.2f}": bool(hi < x) for x in CUTOFFS}); rows.append(r)
        points += [{"test": "B2", "method": m, "seed": s, "value": v} for s, v in zip(seeds, ps)]
        # B3 on the same images: mean over seed pairs of the rank correlation between maps
        b3 = []
        for i in ids2:
            k = pos[i]; rh = []
            for s1, s2 in itertools.combinations(seeds, 2):
                x, y = maps[s1][m][k].ravel().astype(float), maps[s2][m][k].ravel().astype(float)
                rh.append(spearmanr(x, y).correlation if x.std() > 0 and y.std() > 0 else np.nan)
            b3.append(np.nanmean(rh) if not np.all(np.isnan(rh)) else np.nan)
        b3 = np.array(b3)
        npat = pid2.max() + 1; one = np.ones(len(ids2)); diffs = []
        point_diff = wmean(b3, one) - np.nanmean([wmean(V[s], one) for s in range(len(seeds))])
        for _ in range(a.boot):
            w = np.bincount(rng.randint(0, npat, npat), minlength=npat)[pid2].astype(float)
            ss = rng.randint(0, len(seeds), len(seeds))
            diffs.append(wmean(b3, w) - np.nanmean([wmean(V[s], w) for s in ss]))
        cmp_rows.append({"method": m, "b3_mean_rho": wmean(b3, one), "b3_median_rho": float(np.nanmedian(b3)),
                         "b2_mean_abs_rho": est, "b3_minus_b2": point_diff,
                         "lo95": float(np.nanpercentile(diffs, 2.5)), "hi95": float(np.nanpercentile(diffs, 97.5)),
                         "below_b3": bool(np.nanpercentile(diffs, 2.5) > 0)})
    S = pd.DataFrame(rows); P = pd.DataFrame(points); C = pd.DataFrame(cmp_rows)
    S.to_csv(os.path.join(a.root, "pooled_summary.csv"), index=False)
    P.to_csv(os.path.join(a.root, "per_seed_points.csv"), index=False)
    C.to_csv(os.path.join(a.root, "b2_vs_b3.csv"), index=False)
    pd.set_option("display.width", 220)
    for t, cut in (("B1", MARGINS), ("B2", CUTOFFS)):
        print(f"\n== {t}: pooled over patients and seeds")
        print(S[S.test == t].drop(columns="test").dropna(axis=1, how="all").round(3).to_string(index=False))
    print("\n== per-seed means (points for Figure 3)")
    print(P.pivot_table(index=["test", "method"], columns="seed", values="value").round(3).to_string())
    print("\n== B2 against B3 (agreement between retrained models) on the B2 images")
    print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
