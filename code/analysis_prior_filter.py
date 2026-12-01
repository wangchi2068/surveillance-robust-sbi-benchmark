#!/usr/bin/env python3
"""Effect of the shared stationarity/validity filter on the prior over R_t (review point 4.10-1).

Draws prior parameter vectors with the authors' simulator (imported from a throw-away copy of the
repository), applies the authors' validity filter, and compares accepted versus rejected draws.

    python -B analysis_prior_filter.py <repo_copy> <out_json> [n_draws]
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.dont_write_bytecode = True
repo, out_json = sys.argv[1], sys.argv[2]
n_draws = int(sys.argv[3]) if len(sys.argv) > 3 else 120_000
sys.path.insert(0, repo + "/benchmark")
import simulator as sim  # noqa: E402

rng = np.random.default_rng(20261201)
th_all, valid_all, mean_logR, R0v, Rend, peak, total = [], [], [], [], [], [], []
done = 0
while done < n_draws:
    b = min(4096, n_draws - done)
    th = sim.sample_prior(b, rng)
    I_lat, Rt, valid = sim.simulate_latent_batch(th, rng)
    th_all.append(th)
    valid_all.append(valid)
    mean_logR.append(np.log(Rt).mean(axis=1))
    R0v.append(Rt[:, 0])
    Rend.append(Rt[:, -7:].mean(axis=1))
    peak.append(I_lat.max(axis=1))
    total.append(I_lat.sum(axis=1))
    done += b

th = np.concatenate(th_all)
valid = np.concatenate(valid_all)
mlr = np.concatenate(mean_logR)
r0 = np.concatenate(R0v)
rend = np.concatenate(Rend)
peak = np.concatenate(peak)
total = np.concatenate(total)
log_i0 = th[:, 6]


def summ(mask):
    return {
        "n": int(mask.sum()),
        "mean_log_Rt": float(mlr[mask].mean()),
        "frac_Rt0_below_1": float((r0[mask] < 1).mean()),
        "frac_Rrecent_above_1": float((rend[mask] > 1).mean()),
        "median_log_I0": float(np.median(log_i0[mask])),
    }


tercile_edges = np.quantile(mlr, [1 / 3, 2 / 3])
tercile = np.digitize(mlr, tercile_edges)
i0_edges = np.quantile(log_i0, [1 / 3, 2 / 3])
i0_terc = np.digitize(log_i0, i0_edges)
out = {
    "n_draws": int(n_draws),
    "acceptance_rate": float(valid.mean()),
    "accepted": summ(valid),
    "rejected": summ(~valid),
    "all_proposed": summ(np.ones_like(valid)),
    "acceptance_by_mean_logRt_tercile": [float(valid[tercile == k].mean()) for k in range(3)],
    "acceptance_by_logI0_tercile": [float(valid[i0_terc == k].mean()) for k in range(3)],
    "reject_reason_total_below_200": float(((~valid) & (total < sim.MIN_TOTAL_I)).mean()),
    "reject_reason_peak_above_cap_or_overflow": float(((~valid) & (total >= sim.MIN_TOTAL_I)).mean()),
    "seed": 20261201,
    "note": "Rejected draws are sorted by mean log R_t and by log I_0; acceptance is conditional on the same prior.",
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
