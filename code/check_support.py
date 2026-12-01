#!/usr/bin/env python3
"""Training-support check: how close do the training nuisance trajectories come
to the held-out and in-family regime profiles?

Draws delay and ascertainment trajectories from the same generator that the
structured models were trained on (`simulator._sample_smooth_delays`,
`simulator._sample_smooth_ascertainment`), then measures the mean absolute
deviation from each regime profile.

    python -B check_support.py <repo> <out_txt> [n_draws]

The output text is parsed by `make_support_tables.py` to build Table S20.
"""
from __future__ import annotations

import sys

import numpy as np

sys.dont_write_bytecode = True

repo = sys.argv[1]
out_txt = sys.argv[2]
n_draws = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000

sys.path.insert(0, repo + "/benchmark")
import simulator as sim  # noqa: E402

SEED = 20261231
T = sim.T_HORIZON
t = np.arange(T, dtype=np.float64)


def r5_profile(day: int) -> np.ndarray:
    return np.where(t < day, 3.0, 8.5)


def r1_profile() -> np.ndarray:
    return 2.5 + 5.0 / (1.0 + np.exp(-(t - 42.0) / 8.0))


def r2_profile() -> np.ndarray:
    return 0.42 - 0.27 / (1.0 + np.exp(-(t - 42.0) / 8.0))


def main() -> None:
    rng = np.random.default_rng(SEED)
    shock_days = (48, 56, 64, 72)
    best = {d: np.inf for d in shock_days}
    within = {d: [0, 0] for d in shock_days}
    r1_within = [0, 0]
    r2_within = [0, 0]
    rise3 = 0
    rise5 = 0

    done = 0
    while done < n_draws:
        b = min(10_000, n_draws - done)
        mean_d, _ = sim._sample_smooth_delays(b, rng)
        rho = sim._sample_smooth_ascertainment(b, rng)

        for d in shock_days:
            mad = np.mean(np.abs(mean_d - r5_profile(d)[None, :]), axis=1)
            best[d] = min(best[d], float(mad.min()))
            within[d][0] += int(np.sum(mad <= 0.5))
            within[d][1] += int(np.sum(mad <= 1.0))

        mad1 = np.mean(np.abs(mean_d - r1_profile()[None, :]), axis=1)
        r1_within[0] += int(np.sum(mad1 <= 0.5))
        r1_within[1] += int(np.sum(mad1 <= 1.0))

        logr = np.abs(np.log(np.clip(rho, 1e-6, None) / r2_profile()[None, :]))
        mlr = logr.mean(axis=1)
        r2_within[0] += int(np.sum(mlr < 0.1))
        r2_within[1] += int(np.sum(mlr < 0.2))

        rise = mean_d[:, 5:] - mean_d[:, :-5]
        rise3 += int(np.sum(rise.max(axis=1) >= 3.0))
        rise5 += int(np.sum(rise.max(axis=1) >= 5.0))
        done += b

    n = float(n_draws)
    lines = []
    for d in shock_days:
        lines.append(
            f"shock day {d}: frac of training delay-mean trajectories within mean-abs-dev "
            f"0.5d = {within[d][0] / n:.4f}; within 1.0d = {within[d][1] / n:.4f}; min={best[d]:.3f}"
        )
    lines.append(
        f"R1 drift: within 0.5d = {r1_within[0] / n:.4f}; within 1.0d = {r1_within[1] / n:.4f}"
    )
    lines.append(
        f"R2 ascertainment: frac of training rho trajectories with mean |log ratio| "
        f"< 0.1 = {r2_within[0] / n:.4f}; <0.2 = {r2_within[1] / n:.4f}"
    )
    lines.append(
        f"training trajectories with a >=3d rise in mean delay within 5 days: {rise3 / n:.4f}; "
        f">=5d: {rise5 / n:.4f}"
    )
    text = "\n".join(lines) + "\n"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
