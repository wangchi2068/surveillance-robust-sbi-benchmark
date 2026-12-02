"""
Run the official `baselinenowcast` implementation (R package, CRAN 0.2.2) on
the same reporting triangles as B1/B5 and score it identically.

This closes the "self-written implementation versus official package" gap:
B1's docstring names the baselinenowcast / Mack chain-ladder lineage, so the
official package is the reference implementation for that claim.

    python code/eval_official_baseline.py --source rki
    python code/eval_official_baseline.py --source suite --regimes P0_Base,P5_Freeze5 --n 100

Writes results/review_round3/official_baseline_<source>.json plus per-triangle
draws under results/review_round3/official/<source>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, os.path.join(STUDY_DIR, "benchmark"))
sys.path.insert(0, os.path.join(STUDY_DIR, "sbi"))

from metrics import compute_wis_11, empirical_coverage  # noqa: E402

OUT_DIR = os.path.join(STUDY_DIR, "results", "review_round3")
ENGINES = {
    "baselinenowcast": os.path.join(STUDY_DIR, "real_data", "run_baselinenowcast.R"),
    "epinowcast": os.path.join(STUDY_DIR, "real_data", "run_epinowcast.R"),
}
R_SCRIPT = ENGINES["baselinenowcast"]
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")


def export_triangle(tri: np.ndarray, path: str) -> None:
    np.savetxt(path, np.asarray(tri, dtype=np.float64), delimiter=",", fmt="%.6f")


def run_one(tri: np.ndarray, work: str, tag: str, rargs: list[str], script: str = R_SCRIPT,
            timeout: int = 5400, diag_dir: str | None = None) -> tuple:
    """Return (draws, n_ref) samples for the nowcast reference dates.

    R connections mangle non-ASCII paths on this platform, so the exchange
    files live in an ASCII scratch directory and R is called with basenames
    and `cwd=` set to that directory.
    """
    csv_in = f"tri_{tag}.csv"
    csv_out = f"out_{tag}.csv"
    export_triangle(tri, os.path.join(work, csv_in))
    proc = subprocess.run(
        [RSCRIPT, script, csv_in, csv_out, *rargs],
        capture_output=True, text=True, timeout=timeout, cwd=work,
    )
    out_path = os.path.join(work, csv_out)
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError(f"{os.path.basename(script)} failed on {tag}: {proc.stderr[-800:]}")
    rows = list(csv.DictReader(open(out_path)))
    refs = sorted({int(r["ref_index"]) for r in rows})
    n_draw = max(int(r["draw"]) for r in rows)
    arr = np.full((n_draw, len(refs)), np.nan, dtype=np.float64)
    pos = {r: i for i, r in enumerate(refs)}
    for r in rows:
        arr[int(r["draw"]) - 1, pos[int(r["ref_index"])]] = float(r["value"])
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"non-finite samples on {tag}")
    diag = {}
    diag_path = os.path.join(work, csv_out[:-4] + "_diagnostics.json")
    if os.path.exists(diag_path):
        diag = json.load(open(diag_path, encoding="utf-8"))
        diag["tag"] = tag
        if diag_dir:
            os.makedirs(diag_dir, exist_ok=True)
            shutil.copy2(diag_path, os.path.join(diag_dir, f"{tag}_diagnostics.json"))
    return arr, refs, diag


def summarise_diag(diags: list[dict]) -> dict:
    """Aggregate per-triangle MCMC diagnostics; empty when the engine writes none."""
    diags = [d for d in diags if d]
    if not diags:
        return {}
    def vals(k):
        return [d[k] for d in diags if isinstance(d.get(k), (int, float)) and d[k] is not None]
    rh, ess = vals("max_rhat"), vals("min_ess_bulk")
    eb = vals("min_ebfmi")
    return {
        "n": len(diags),
        "n_converged": sum(bool(d.get("converged")) for d in diags),
        "n_not_converged": sum(not bool(d.get("converged")) for d in diags),
        "not_converged_tags": [d["tag"] for d in diags if not bool(d.get("converged"))],
        "max_rhat": max(rh) if rh else None,
        "min_ess_bulk": min(ess) if ess else None,
        "min_ebfmi": min(eb) if eb else None,
        "rule": ("max_rhat <= 1.05 and min_ess_bulk >= 100 and num_divergent == 0; "
                 "Rhat/ESS over parameters excluding pp_* and lp__"),
        "num_divergent": sum(int(d.get("num_divergent") or 0) for d in diags),
        "num_max_treedepth": sum(int(d.get("num_max_treedepth") or 0) for d in diags),
    }


def score_nowcast(samples: np.ndarray, y_true: np.ndarray) -> dict:
    """samples (N, S, 14), y_true (N, 14)."""
    sw = np.swapaxes(samples, 1, 2)
    log_sw = np.log1p(np.maximum(sw, 0.0))
    log_tr = np.log1p(np.maximum(y_true, 0.0))
    return {
        "nc_logwis": float(np.mean(compute_wis_11(log_sw, log_tr))),
        "nc_cov90": float(np.mean(empirical_coverage(sw, y_true, 0.90))),
        "nc_logwis_per_case": np.mean(compute_wis_11(log_sw, log_tr), axis=1).tolist(),
        "nc_cov_per_case": np.mean(empirical_coverage(sw, y_true, 0.90), axis=1).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["rki", "suite"], default="rki")
    ap.add_argument("--regimes", default="P0_Base,P5_Freeze5,P7_Step6Freeze5")
    ap.add_argument("--n", type=int, default=100, help="outbreaks per regime (suite only)")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--engine", choices=list(ENGINES), default="baselinenowcast")
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--sampling", type=int, default=500)
    ap.add_argument("--panels", default="national,states",
                    help="RKI panels to run (comma list)")
    ap.add_argument("--keep", action="store_true", help="keep intermediate CSVs")
    ap.add_argument("--rescore", action="store_true",
                    help="re-score saved samples without re-running R")
    args = ap.parse_args()

    # R file connections mangle non-ASCII paths here, so all exchange files
    # live in an ASCII scratch directory.
    work = tempfile.mkdtemp(prefix=f"official_{args.source}_")
    script = os.path.join(work, "engine.R")
    shutil.copy(ENGINES[args.engine], script)
    if args.engine == "baselinenowcast":
        rargs = [str(args.draws)]
    else:
        rargs = [str(args.chains), str(args.warmup), str(args.sampling)]
    keep_dir = os.path.join(OUT_DIR, "official", args.source, args.engine)
    os.makedirs(keep_dir, exist_ok=True)
    t_start = time.perf_counter()

    if args.rescore:
        d = np.load(os.path.join(STUDY_DIR, "real_data", "rki_panels.npz"), allow_pickle=True)
        result = {}
        for panel, (y21, yall) in (("national", (d["nat_y_fin_21d"], d["nat_y_fin_all"])),
                                   ("states", (d["st_y_fin_21d"], d["st_y_fin_all"]))):
            cand = os.path.join(keep_dir, f"{panel}_samples.npz")
            if not os.path.exists(cand):
                cand = os.path.join(OUT_DIR, "official", args.source, f"{panel}_samples.npz")
            if not os.path.exists(cand):
                continue
            samples = np.load(cand)["samples"]
            result[panel] = {
                "n_triangles": int(samples.shape[0]),
                "draws": int(samples.shape[1]),
                "vs_final_21d": score_nowcast(samples, np.asarray(y21)[:, -14:]),
                "vs_final_all": score_nowcast(samples, np.asarray(yall)[:, -14:]),
            }
        result["seconds"] = 0.0
        result["r_package"] = f"{args.engine} (rescored from saved samples)"
        suffix = "" if args.engine == "baselinenowcast" else f"_{args.engine}"
        out_rescore = os.path.join(OUT_DIR, f"official_baseline_{args.source}{suffix}.json")
        with open(out_rescore, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
        return

    if args.source == "rki":
        d = np.load(os.path.join(STUDY_DIR, "real_data", "rki_panels.npz"), allow_pickle=True)
        all_panels = {
            "national": (d["nat_T_obs"], d["nat_y_fin_21d"], d["nat_y_fin_all"]),
            "states": (d["st_T_obs"], d["st_y_fin_21d"], d["st_y_fin_all"]),
        }
        panels = {k: all_panels[k] for k in args.panels.split(",") if k in all_panels}
        result = {}
        for panel, (T_obs, y21, yall) in panels.items():
            n = T_obs.shape[0]
            series, ok_idx, failed, diags = [], [], [], []
            for i in range(n):
                try:
                    samples, refs, diag = run_one(T_obs[i], work, f"{panel}_{i}", rargs,
                                                  script, diag_dir=keep_dir)
                except RuntimeError:
                    failed.append(i)
                    continue
                take = [j for j, r in enumerate(refs) if r >= 71]  # 1-based rows 71..84
                series.append(samples[:, take])
                ok_idx.append(i)
                if diag:
                    diags.append(diag)
                if (i + 1) % 20 == 0:
                    print(f"  {panel} {i+1}/{n} ({time.perf_counter()-t_start:.0f}s)", flush=True)
            samples = np.stack(series, axis=0)
            ok_idx = np.asarray(ok_idx, dtype=np.int64)
            y_true21 = np.asarray(y21)[ok_idx][:, -14:]
            y_true_all = np.asarray(yall)[ok_idx][:, -14:]
            key = "national" if panel == "national" else "states"
            result[key] = {
                "n_triangles": int(len(ok_idx)),
                "n_failed": int(len(failed)),
                "ok_index": [int(x) for x in ok_idx],
                "draws": int(samples.shape[1]),
                "diagnostics": summarise_diag(diags),
                "vs_final_21d": {k: v for k, v in score_nowcast(samples, y_true21).items()},
                "vs_final_all": {k: v for k, v in score_nowcast(samples, y_true_all).items()},
            }
            np.savez_compressed(os.path.join(keep_dir, f"{panel}_samples.npz"), samples=samples,
                                idx=ok_idx, failed=np.asarray(failed))
    else:
        d = np.load(os.path.join(STUDY_DIR, "benchmark", "frozen_suite_v2.npz"), allow_pickle=True)
        T_obs = d["T_obs"].astype(np.float64)
        y_final = d["y_final"].astype(np.float64)[:, -14:]
        regimes = d["regime_names"].astype(str)
        result = {}
        for reg in args.regimes.split(","):
            idx = np.where(regimes == reg)[0][: args.n]
            series, ok_idx, failed, diags = [], [], [], []
            for k, i in enumerate(idx):
                try:
                    samples, refs, diag = run_one(T_obs[i], work, f"{reg}_{i}", rargs,
                                                  script, diag_dir=keep_dir)
                except RuntimeError:
                    failed.append(int(i))
                    continue
                take = [j for j, r in enumerate(refs) if r >= 71]
                series.append(samples[:, take])
                ok_idx.append(int(i))
                if diag:
                    diags.append(diag)
                if (k + 1) % 20 == 0:
                    print(f"  {reg} {k+1}/{len(idx)} ({time.perf_counter()-t_start:.0f}s)", flush=True)
            ok_idx = np.asarray(ok_idx, dtype=np.int64)
            samples = np.stack(series, axis=0)
            sc = score_nowcast(samples, y_final[ok_idx])
            result[reg] = {
                "n_outbreaks": int(len(ok_idx)),
                "n_failed": int(len(failed)),
                "draws": int(samples.shape[1]),
                "diagnostics": summarise_diag(diags),
                "nc_logwis": sc["nc_logwis"],
                "nc_cov90": sc["nc_cov90"],
                "nc_logwis_per_case": sc["nc_logwis_per_case"],
                "nc_cov_per_case": sc["nc_cov_per_case"],
            }
            np.savez_compressed(os.path.join(keep_dir, f"{reg}_samples.npz"),
                                samples=samples, idx=ok_idx, failed=np.asarray(failed))

    result["seconds"] = time.perf_counter() - t_start
    result["config"] = {
        "engine": args.engine,
        "chains": args.chains if args.engine == "epinowcast" else None,
        "warmup": args.warmup if args.engine == "epinowcast" else None,
        "sampling": args.sampling if args.engine == "epinowcast" else None,
        "draws_requested": args.draws if args.engine == "baselinenowcast" else None,
    }
    result["r_package"] = subprocess.run(
        [RSCRIPT, "-e", f'cat(as.character(packageVersion("{args.engine}")))'],
        capture_output=True, text=True,
    ).stdout.strip()
    suffix = "" if args.engine == "baselinenowcast" else f"_{args.engine}"
    out_json = os.path.join(OUT_DIR, f"official_baseline_{args.source}{suffix}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "seconds"}, indent=2)[:2000])
    print("Saved", out_json, f"({result['seconds']:.0f}s)")

    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
