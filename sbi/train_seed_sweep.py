"""
Training-seed sweep for the models whose contrasts the manuscript reports.

Five arms, five seeds each:
    B5            StructuredSurveillanceJointNPE, 50 epochs, width 176
    B5_noCL       same, with every chain-ladder-derived input removed
    B_Shared_eq   JointTriangleNPE on the same nuisance data, 50 epochs, width 176
    A4            A4StructuredSurveillanceNPE on the nuisance data
    A_Simple      A2NaiveNPE trained on the nuisance data

Data generation is held fixed within each track, so a seed changes only weight
initialisation and batch order, not the training set.

    python sbi/train_seed_sweep.py --seeds 1 2 3 4 5
    python sbi/train_seed_sweep.py --arms B5 B5_noCL --seeds 1 2

Checkpoints and per-run metadata go to sbi/checkpoints_sweep/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, STUDY_DIR)
sys.path.insert(0, os.path.join(STUDY_DIR, "benchmark"))
sys.path.insert(0, THIS_DIR)

import torch  # noqa: E402

torch.set_num_threads(int(os.environ.get("T2_THREADS", "2")))

from track_b_train_eval import (  # noqa: E402
    N_TRAIN, N_VAL, SEED_GEN, generate_split, _train_joint_model,
)
from track_b_models import JointTriangleNPE, StructuredSurveillanceJointNPE  # noqa: E402
from track_a_train_eval import get_theta_bounds, generate_shared_datasets  # noqa: E402
from ablation_encoder_nuisance import train_track_a_model  # noqa: E402

OUT_DIR = os.path.join(THIS_DIR, "checkpoints_sweep")
ARMS = ("B5", "B5_noCL", "B_Shared_eq", "A4", "A_Simple")


def run_b5(seed: int, ablate_cl: bool, tr, va, epochs: int) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(seed)
    model = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176,
                                          ablate_cl=ablate_cl)
    info = _train_joint_model(model, tr, va, epochs=epochs, batch_size=384, lr=8e-4,
                              name="B5" + ("_noCL" if ablate_cl else ""))
    return model, info


def run_b_shared_eq(seed: int, tr, va, epochs: int) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(seed)
    model = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=176)
    info = _train_joint_model(model, tr, va, epochs=epochs, batch_size=384, lr=8e-4,
                              name="B_Shared_eq")
    return model, info


def run_a4(seed: int, data) -> tuple[torch.nn.Module, dict]:
    from track_a_train_eval import A4StructuredSurveillanceNPE, LOG_RT_MIN, LOG_RT_MAX
    theta_low, theta_high = get_theta_bounds()
    from track_a_train_eval import train_a4_structured
    model, info = train_a4_structured(data, theta_low, theta_high, epochs=50,
                                      batch_size=384, lr=2e-3, seed=seed)
    return model, info


def run_a_simple(seed: int, data, epochs: int = 35) -> tuple[torch.nn.Module, dict]:
    from track_a_models import A2NaiveNPE
    theta_low, theta_high = get_theta_bounds()
    # Seed before construction: the initial weights must depend on `seed`, not on
    # the RNG state left behind by the previously trained arm.
    torch.manual_seed(seed)
    model = A2NaiveNPE(theta_low, theta_high, summary_dim=48)
    info = train_track_a_model(
        model, data["y_gen_train"].numpy(), data["theta_train"].numpy(),
        data["y_gen_val"].numpy(), data["theta_val"].numpy(),
        name="A_Simple", epochs=epochs, batch_size=384, lr=2e-3, seed=seed,
    )
    return model, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (smoke test)")
    ap.add_argument("--n-train", type=int, default=None, help="override training size (smoke test)")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    epochs = args.epochs
    n_train = args.n_train or N_TRAIN
    theta_data = None
    b_tr = b_va = None
    if {"B5", "B5_noCL", "B_Shared_eq"} & set(args.arms):
        print(f"Generating Track B training data once (n={n_train})...", flush=True)
        b_tr = generate_split(n_train, "generalized", SEED_GEN)
        b_va = generate_split(min(N_VAL, max(200, n_train // 5)), "generalized", SEED_GEN + 1)
    if {"A4", "A_Simple"} & set(args.arms):
        print("Generating Track A shared datasets once...", flush=True)
        theta_data = generate_shared_datasets(n_train, min(3000, max(200, n_train // 5)),
                                              1500 if n_train >= 5000 else 200)

    for arm in args.arms:
        for seed in args.seeds:
            ck = os.path.join(OUT_DIR, f"{arm}_s{seed}.pt")
            meta_path = os.path.join(OUT_DIR, f"{arm}_s{seed}.json")
            if os.path.exists(ck) and not args.force:
                print(f"[skip] {arm} seed {seed}", flush=True)
                continue
            t0 = time.perf_counter()
            if arm == "B5":
                model, info = run_b5(seed, False, b_tr, b_va, epochs or 50)
            elif arm == "B5_noCL":
                model, info = run_b5(seed, True, b_tr, b_va, epochs or 50)
            elif arm == "B_Shared_eq":
                model, info = run_b_shared_eq(seed, b_tr, b_va, epochs or 50)
            elif arm == "A4":
                model, info = run_a4(seed, theta_data)
            elif arm == "A_Simple":
                model, info = run_a_simple(seed, theta_data, epochs or 35)
            else:
                raise SystemExit(f"unknown arm {arm}")
            torch.save(model.state_dict(), ck)
            meta = {"arm": arm, "seed": seed, "seconds": time.perf_counter() - t0,
                    "train_info": info}
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            print(f"[done] {arm} seed {seed} in {meta['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
