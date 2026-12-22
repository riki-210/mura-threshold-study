"""Threshold study, B4 summary (CPU): reads every ROOT/m*_r*_s*/planted_auc.json and planted_ratios.csv.

For each marker size and method: detection rate = share of (run, image) pairs with marker mass ratio > 2 in runs
that USE the marker; false-alarm rate = the same share in runs that IGNORE it (status from thr_planted.py).
Both with 95% Wilson intervals over images (images within a run are not independent, so the intervals are
optimistic; run-level counts are given beside them). The protocol's rule: a method passes B4 when the lower
Wilson bound of its detection rate exceeds the upper Wilson bound of its false-alarm rate. Runs marked 'unclear'
are listed and left out of both groups.
Usage: python thr_planted_analyze.py --root OUTDIR   -> OUTDIR/b4_summary.csv and OUTDIR/b4_runs.csv
"""
import argparse, glob, json, os
import numpy as np, pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    runs, rat = [], []
    for d in sorted(glob.glob(os.path.join(a.root, "m*_r*_s*"))):
        fj, fr = os.path.join(d, "planted_auc.json"), os.path.join(d, "planted_ratios.csv")
        if not (os.path.exists(fj) and os.path.exists(fr)):
            print("not finished:", d); continue
        J = json.load(open(fj)); run = os.path.basename(d)
        runs.append({"run": run, "marker_size": J["marker_size"], "rho": J["rho"], "seed": J["seed"], "status": J["status"],
                     "auc_clean": J["auc"]["clean"], "auc_aligned": J["auc"]["aligned"], "auc_swapped": J["auc"]["swapped"],
                     "aligned_minus_swapped": J["aligned_minus_swapped"]})
        t = pd.read_csv(fr); t["run"] = run; t["status"] = J["status"]; t["marker_size"] = J["marker_size"]; rat.append(t)
    R = pd.DataFrame(runs); R.to_csv(os.path.join(a.root, "b4_runs.csv"), index=False)
    print("== runs\n", R.round(3).to_string(index=False))
    if not rat:
        return
    T = pd.concat(rat, ignore_index=True); T["det"] = T.ratio > 2
    out = []
    for (S, m), g in T.groupby(["marker_size", "method"]):
        u, i = g[g.status == "uses"], g[g.status == "ignores"]
        pd_, dlo, dhi = wilson(int(u.det.sum()), len(u)); pf, flo, fhi = wilson(int(i.det.sum()), len(i))
        run_det = u.groupby("run").det.mean(); run_fa = i.groupby("run").det.mean()
        out.append({"marker_size": S, "method": m, "using_runs": u.run.nunique(), "ignoring_runs": i.run.nunique(),
                    "median_ratio_using": u.ratio.median(), "median_ratio_ignoring": i.ratio.median(),
                    "detect": pd_, "detect_lo": dlo, "detect_hi": dhi, "false_alarm": pf, "fa_lo": flo, "fa_hi": fhi,
                    "runs_detecting(>50%)": f"{int((run_det > 0.5).sum())}/{len(run_det)}",
                    "runs_false_alarm(>50%)": f"{int((run_fa > 0.5).sum())}/{len(run_fa)}",
                    "passes_B4": bool(dlo > fhi) if len(u) and len(i) else None})
    O = pd.DataFrame(out); O.to_csv(os.path.join(a.root, "b4_summary.csv"), index=False)
    print("\n== B4 by marker size and method\n", O.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
