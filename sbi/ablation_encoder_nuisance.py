"""
2x2 Encoder Architecture x Training Distribution (Nuisance Amortization) Ablation.

Cleanly isolates engineered features / CL channels from domain nuisance amortization
by training 4 off-diagonal uncalibrated models (35 epochs each, N_train=25,000, N_val=2,500):
  1. A_SimpleEnc_GenNuis:    A2NaiveNPE (ScaleDecoupledCountEncoder, 48d) trained on generalized nuisance.
  2. A_DualBranchEnc_R0:     A4StructuredSurveillanceNPE (DualBranchSurveillanceEncoder, 64d, uncalibrated raw flow) trained ONLY on R0.
  3. B_SharedTriEnc_GenNuis: JointTriangleNPE (SharedTriangleCountEncoder, 96d, NO shape_cl/z_cl) trained on generalized nuisance.
  4. B_StructTriEnc_R0:      StructuredSurveillanceJointNPE (StructuredSurveillanceEncoder, 112d WITH shape_cl/z_cl, uncalibrated raw flow) trained ONLY on R0.

Strict anti-leakage:
  - Uses ONLY sample_valid_latent(..., w_gi=W_GI), R0_WellSpecified, and simulate_generalized_nuisance.
  - Strictly NO R5_ShockBacklog, NO R6_TransmissionMisspec, and NO RKI data in training/validation.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCHMARK_DIR = os.path.join(STUDY_DIR, "benchmark")
CKPT_DIR = os.path.join(THIS_DIR, "checkpoints_ablation")
RESULTS_PATH = os.path.join(STUDY_DIR, "results", "ablation_2x2_encoder_nuisance.json")

for p in (THIS_DIR, BENCHMARK_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics import evaluate_predictions
from simulator import (
    LOG_I0_HIGH,
    LOG_I0_LOW,
    LOG_PHI_HIGH,
    LOG_PHI_LOW,
    LOG_RT_MAX,
    LOG_RT_MIN,
    REGIMES,
    W_GI,
    extract_triangle_features,
    sample_valid_latent,
    simulate_generalized_nuisance,
    simulate_triangle,
    theta_to_Rt,
)
from track_a_models import A2NaiveNPE, A4StructuredSurveillanceNPE
from track_b_models import (
    D_ZCOMP,
    Z_COMP_MAX,
    JointTriangleNPE,
    StructuredSurveillanceJointNPE,
    clamp_theta_np,
    compute_z_comp,
)

N_TRAIN: int = 25_000
N_VAL: int = 2_500
EPOCHS: int = 35
BATCH_SIZE: int = 384
N_POST_SAMPLES: int = 300
DATA_SEED: int = 20261231
TORCH_SEED: int = 20261237


def exact_reconstruct_y_final14(
    y_obs_recent14: np.ndarray, z_comp: np.ndarray
) -> np.ndarray:
    """Exact reconstruction of Y_final14 from y_obs[:, -14:] and z_comp draws."""
    yo = np.maximum(np.asarray(y_obs_recent14, dtype=np.float64), 0.0)
    zc = np.clip(np.asarray(z_comp, dtype=np.float64), 0.0, Z_COMP_MAX)
    if yo.ndim == 2 and zc.ndim == 3:
        yo = yo[:, None, :]
    return np.where(zc <= 0.0, yo, np.maximum(np.expm1(np.log1p(yo) + zc), yo))


def get_theta_bounds() -> Tuple[np.ndarray, np.ndarray]:
    low = np.array([LOG_RT_MIN] * 6 + [LOG_I0_LOW, LOG_PHI_LOW], dtype=np.float32)
    high = np.array([LOG_RT_MAX] * 6 + [LOG_I0_HIGH, LOG_PHI_HIGH], dtype=np.float32)
    return low, high


def generate_shared_ablation_data(
    n_train: int = N_TRAIN,
    n_val: int = N_VAL,
    seed: int = DATA_SEED,
) -> Dict[str, Any]:
    """
    Generate shared latent outbreaks and paired R0_WellSpecified + generalized nuisance
    observations. Strictly NO R5, NO R6, NO RKI.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    th_tr, i_tr, rt_tr, acc_tr = sample_valid_latent(n_train, rng, w_gi=W_GI)
    th_va, i_va, rt_va, acc_va = sample_valid_latent(n_val, rng, w_gi=W_GI)

    T_r0_tr, y_r0_tr, yf_r0_tr = simulate_triangle(i_tr, "R0_WellSpecified", rng)
    T_r0_va, y_r0_va, yf_r0_va = simulate_triangle(i_va, "R0_WellSpecified", rng)

    T_gen_tr, y_gen_tr, yf_gen_tr = simulate_generalized_nuisance(i_tr, rng)
    T_gen_va, y_gen_va, yf_gen_va = simulate_generalized_nuisance(i_va, rng)

    tri_r0_tr = extract_triangle_features(y_r0_tr, T_r0_tr)
    tri_r0_va = extract_triangle_features(y_r0_va, T_r0_va)
    tri_gen_tr = extract_triangle_features(y_gen_tr, T_gen_tr)
    tri_gen_va = extract_triangle_features(y_gen_va, T_gen_va)

    z_r0_tr = compute_z_comp(y_r0_tr, yf_r0_tr)
    z_r0_va = compute_z_comp(y_r0_va, yf_r0_va)
    z_gen_tr = compute_z_comp(y_gen_tr, yf_gen_tr)
    z_gen_va = compute_z_comp(y_gen_va, yf_gen_va)

    dt = time.perf_counter() - t0
    print(
        f"[Data] Generated train={n_train}, val={n_val} in {dt:.2f}s "
        f"(acc: {acc_tr:.3f}/{acc_va:.3f})",
        flush=True,
    )

    return {
        "meta": {
            "n_train": int(n_train),
            "n_val": int(n_val),
            "seed": int(seed),
            "acc_rate_train": float(acc_tr),
            "acc_rate_val": float(acc_va),
            "gen_time_sec": float(dt),
        },
        "theta_tr": th_tr.astype(np.float32),
        "theta_va": th_va.astype(np.float32),
        "rt_tr": rt_tr.astype(np.float32),
        "rt_va": rt_va.astype(np.float32),
        "r0": {
            "y_tr": y_r0_tr.astype(np.float32),
            "y_va": y_r0_va.astype(np.float32),
            "tri_tr": tri_r0_tr.astype(np.float32),
            "tri_va": tri_r0_va.astype(np.float32),
            "z_tr": z_r0_tr.astype(np.float32),
            "z_va": z_r0_va.astype(np.float32),
        },
        "gen": {
            "y_tr": y_gen_tr.astype(np.float32),
            "y_va": y_gen_va.astype(np.float32),
            "tri_tr": tri_gen_tr.astype(np.float32),
            "tri_va": tri_gen_va.astype(np.float32),
            "z_tr": z_gen_tr.astype(np.float32),
            "z_va": z_gen_va.astype(np.float32),
        },
    }


def _eval_track_a_loss(loss_fn, y: torch.Tensor, th: torch.Tensor, batch_size: int = 512) -> float:
    total = 0.0
    n = y.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            val = float(loss_fn(y[start:end], th[start:end]).item())
            total += val * (end - start)
    return total / float(n)


def train_track_a_model(
    model: A2NaiveNPE | A4StructuredSurveillanceNPE,
    y_tr_np: np.ndarray,
    th_tr_np: np.ndarray,
    y_va_np: np.ndarray,
    th_va_np: np.ndarray,
    name: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = 2e-3,
    seed: int = 101,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    y_tr = torch.from_numpy(y_tr_np)
    th_tr = torch.from_numpy(th_tr_np)
    y_va = torch.from_numpy(y_va_np)
    th_va = torch.from_numpy(th_va_np)

    model.theta_tx.fit(th_tr)
    model.encoder.fit_covariates(y_tr)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    n_tr = y_tr.shape[0]
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = model.loss(y_tr[idx], th_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item()) * idx.numel()
        sched.step()

        model.eval()
        val_loss = _eval_track_a_loss(model.loss, y_va, th_va)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[{name}] Ep {ep:02d}/{epochs} | train_nll={ep_loss/n_tr:.4f} | "
                f"val_nll={val_loss:.4f} | best={best_val:.4f}@{best_epoch} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()
    return {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "seed": int(seed),
        "best_val_nll": float(best_val),
        "best_epoch": int(best_epoch),
        "train_time_sec": float(time.perf_counter() - t0),
        "calibrated": False,
    }


def train_track_b_model(
    model: JointTriangleNPE | StructuredSurveillanceJointNPE,
    y_tr_np: np.ndarray,
    tri_tr_np: np.ndarray,
    th_tr_np: np.ndarray,
    z_tr_np: np.ndarray,
    y_va_np: np.ndarray,
    tri_va_np: np.ndarray,
    th_va_np: np.ndarray,
    z_va_np: np.ndarray,
    name: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = 8e-4,
    seed: int = 202,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    model.fit_stats(y_tr_np, tri_tr_np, th_tr_np, z_tr_np)

    y_tr = torch.from_numpy(y_tr_np)
    f_tr = torch.from_numpy(tri_tr_np)
    th_tr = torch.from_numpy(th_tr_np)
    z_tr = torch.from_numpy(z_tr_np)

    y_va = torch.from_numpy(y_va_np)
    f_va = torch.from_numpy(tri_va_np)
    th_va = torch.from_numpy(th_va_np)
    z_va = torch.from_numpy(z_va_np)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_tr = y_tr.shape[0]
    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss, _, _ = model.loss(y_tr[idx], f_tr[idx], th_tr[idx], z_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss_sum += float(loss.detach())
            n_batches += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss_sum = 0.0
            va_th_sum = 0.0
            va_z_sum = 0.0
            va_cnt = 0
            for i in range(0, y_va.shape[0], 512):
                b = min(512, y_va.shape[0] - i)
                vl, vth, vz = model.loss(
                    y_va[i : i + b], f_va[i : i + b], th_va[i : i + b], z_va[i : i + b]
                )
                va_loss_sum += float(vl) * b
                va_th_sum += float(vth) * b
                va_z_sum += float(vz) * b
                va_cnt += b
            va_loss = va_loss_sum / va_cnt

        if va_loss < best_val:
            best_val = va_loss
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[{name}] Ep {ep:02d}/{epochs} | tr_nll={tr_loss_sum/n_batches:.3f} | "
                f"va_nll={va_loss:.3f} (th={va_th_sum/va_cnt:.3f}, z={va_z_sum/va_cnt:.3f}) | "
                f"best={best_val:.3f}@{best_epoch} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()
    return {
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "seed": int(seed),
        "best_val_nll": float(best_val),
        "best_epoch": int(best_epoch),
        "train_time_sec": float(time.perf_counter() - t0),
        "calibrated": False,
    }


def evaluate_track_a_uncalibrated(
    name: str,
    model: A2NaiveNPE | A4StructuredSurveillanceNPE,
    y_obs_np: np.ndarray,
    rt_true_np: np.ndarray,
    regime_names: np.ndarray,
    num_samples: int = N_POST_SAMPLES,
    raw_flow: bool = False,
) -> Dict[str, Any]:
    model.eval()
    y_tensor = torch.from_numpy(y_obs_np.astype(np.float32))
    N = y_tensor.shape[0]
    rt_list = []
    runtimes_ms = np.zeros(N, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, N, 100):
            end = min(start + 100, N)
            t0 = time.perf_counter()
            if raw_flow:
                th_b, _ = model.sample_posterior_raw(y_tensor[start:end], num_samples=num_samples)
            else:
                th_b = model.sample_posterior(y_tensor[start:end], num_samples=num_samples)
            rt_b = theta_to_Rt(th_b.cpu().numpy()).astype(np.float32)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            runtimes_ms[start:end] = dt_ms / float(end - start)
            rt_list.append(rt_b)

    rt_samples = np.concatenate(rt_list, axis=0)
    res = evaluate_predictions(
        rt_true=rt_true_np,
        regime_names=regime_names,
        rt_samples=rt_samples,
        runtimes_ms=runtimes_ms,
        method_name=name,
    )
    res["eval_batch_size"] = 100
    res["num_samples"] = int(num_samples)
    return res


def evaluate_track_b_uncalibrated(
    name: str,
    model: JointTriangleNPE | StructuredSurveillanceJointNPE,
    y_obs_np: np.ndarray,
    T_obs_np: np.ndarray,
    rt_true_np: np.ndarray,
    yf14_true_np: np.ndarray,
    regime_names: np.ndarray,
    num_samples: int = N_POST_SAMPLES,
    raw_flow: bool = False,
) -> Dict[str, Any]:
    model.eval()
    tri_all = extract_triangle_features(y_obs_np, T_obs_np).astype(np.float32)
    N = y_obs_np.shape[0]
    rt_list, yf14_list = [], []
    runtimes_ms = np.zeros(N, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, N, 100):
            end = min(start + 100, N)
            t0 = time.perf_counter()
            if raw_flow:
                th_raw, z_raw, _ = model.sample_raw(
                    y_obs_np[start:end], tri_all[start:end], num_samples=num_samples
                )
                th_b = clamp_theta_np(th_raw)
                z_b = np.clip(z_raw, 0.0, Z_COMP_MAX)
            else:
                th_b, z_b, _, _ = model.sample_joint(
                    y_obs_np[start:end], tri_all[start:end], num_samples=num_samples
                )
            rt_b = theta_to_Rt(th_b)
            yf14_b = exact_reconstruct_y_final14(y_obs_np[start:end, -D_ZCOMP:], z_b)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            runtimes_ms[start:end] = dt_ms / float(end - start)
            rt_list.append(rt_b)
            yf14_list.append(yf14_b)

    rt_samples = np.concatenate(rt_list, axis=0)
    yf14_samples = np.concatenate(yf14_list, axis=0)
    res = evaluate_predictions(
        rt_true=rt_true_np,
        regime_names=regime_names,
        rt_samples=rt_samples,
        yfinal14_samples=yf14_samples,
        yfinal14_true=yf14_true_np,
        runtimes_ms=runtimes_ms,
        method_name=name,
    )
    res["eval_batch_size"] = 100
    res["num_samples"] = int(num_samples)
    return res


def print_ablation_summary(results: Dict[str, Any]) -> None:
    print("\n" + "=" * 116)
    print("2x2 ENCODER ARCHITECTURE x TRAINING DISTRIBUTION ABLATION (UNCALIBRATED, S=300)")
    print("=" * 116)
    header = (
        f"{'Model':<25} {'Split':<17} {'Rt84_WIS':>9} {'Rt14_WIS':>9} "
        f"{'Rt14_Cov90':>10} {'Brier':>8} {'NC_lWIS':>9} {'NC_Cov90':>9}"
    )
    print(header)
    print("-" * 116)
    model_order = [
        "A_SimpleEnc_GenNuis",
        "A_DualBranchEnc_R0",
        "B_SharedTriEnc_GenNuis",
        "B_StructTriEnc_R0",
    ]
    for mname in model_order:
        res = results[mname]
        splits = [
            ("R0_WellSpecified", res["by_regime"]["R0_WellSpecified"]),
            ("LayerA_InFamily", res["by_layer"]["LayerA_InFamily"]),
            ("LayerB_HeldOut", res["by_layer"]["LayerB_HeldOut"]),
            ("OVERALL", res["OVERALL"]),
        ]
        for sname, blk in splits:
            nc_lwis = f"{blk['nowcast_log_wis']:>9.4f}" if "nowcast_log_wis" in blk else f"{'N/A':>9}"
            nc_c90 = f"{blk['nowcast_cov90']:>9.3f}" if "nowcast_cov90" in blk else f"{'N/A':>9}"
            print(
                f"{mname:<25} {sname:<17} "
                f"{blk['rt_full84_wis']:>9.4f} {blk['rt_recent14_wis']:>9.4f} "
                f"{blk['rt_recent14_cov90']:>10.3f} {blk['p_rt_gt1_brier']:>8.4f} "
                f"{nc_lwis} {nc_c90}"
            )
        print("-" * 116)


def main() -> None:
    parser = argparse.ArgumentParser(description="2x2 Encoder x Training Distribution Ablation")
    parser.add_argument("--skip-train", action="store_true", help="Load checkpoints from checkpoints_ablation and evaluate only.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--n-train", type=int, default=N_TRAIN)
    parser.add_argument("--n-val", type=int, default=N_VAL)
    args = parser.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)

    torch.manual_seed(TORCH_SEED)
    np.random.seed(TORCH_SEED)

    theta_low, theta_high = get_theta_bounds()

    ckpt_paths = {
        "A_SimpleEnc_GenNuis": os.path.join(CKPT_DIR, "A_SimpleEnc_GenNuis.pt"),
        "A_DualBranchEnc_R0": os.path.join(CKPT_DIR, "A_DualBranchEnc_R0.pt"),
        "B_SharedTriEnc_GenNuis": os.path.join(CKPT_DIR, "B_SharedTriEnc_GenNuis.pt"),
        "B_StructTriEnc_R0": os.path.join(CKPT_DIR, "B_StructTriEnc_R0.pt"),
    }

    m1 = A2NaiveNPE(theta_low, theta_high, summary_dim=48)
    m2 = A4StructuredSurveillanceNPE(
        theta_low, theta_high, log_rt_min=LOG_RT_MIN, log_rt_max=LOG_RT_MAX, summary_dim=64
    )
    m3 = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=160)
    m4 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)

    if not args.skip_train:
        data = generate_shared_ablation_data(n_train=args.n_train, n_val=args.n_val, seed=DATA_SEED)
        data_meta = data["meta"]

        # 1. A_SimpleEnc_GenNuis: A2NaiveNPE (48d) on generalized nuisance
        m1_meta = train_track_a_model(
            m1,
            data["gen"]["y_tr"],
            data["theta_tr"],
            data["gen"]["y_va"],
            data["theta_va"],
            name="A_SimpleEnc_GenNuis",
            epochs=args.epochs,
            batch_size=BATCH_SIZE,
            lr=2e-3,
            seed=101,
        )
        torch.save({"state_dict": m1.state_dict(), "train_meta": m1_meta}, ckpt_paths["A_SimpleEnc_GenNuis"])

        # 2. A_DualBranchEnc_R0: A4StructuredSurveillanceNPE (64d, uncalibrated raw flow) on R0 ONLY
        m2_meta = train_track_a_model(
            m2,
            data["r0"]["y_tr"],
            data["theta_tr"],
            data["r0"]["y_va"],
            data["theta_va"],
            name="A_DualBranchEnc_R0",
            epochs=args.epochs,
            batch_size=BATCH_SIZE,
            lr=2e-3,
            seed=202,
        )
        torch.save({"state_dict": m2.state_dict(), "train_meta": m2_meta}, ckpt_paths["A_DualBranchEnc_R0"])

        # 3. B_SharedTriEnc_GenNuis: JointTriangleNPE (96d, NO shape_cl/z_cl) on generalized nuisance
        m3_meta = train_track_b_model(
            m3,
            data["gen"]["y_tr"],
            data["gen"]["tri_tr"],
            data["theta_tr"],
            data["gen"]["z_tr"],
            data["gen"]["y_va"],
            data["gen"]["tri_va"],
            data["theta_va"],
            data["gen"]["z_va"],
            name="B_SharedTriEnc_GenNuis",
            epochs=args.epochs,
            batch_size=BATCH_SIZE,
            lr=8e-4,
            seed=303,
        )
        torch.save({"state_dict": m3.state_dict(), "train_meta": m3_meta}, ckpt_paths["B_SharedTriEnc_GenNuis"])

        # 4. B_StructTriEnc_R0: StructuredSurveillanceJointNPE (112d WITH shape_cl/z_cl, uncalibrated raw flow) on R0 ONLY
        m4_meta = train_track_b_model(
            m4,
            data["r0"]["y_tr"],
            data["r0"]["tri_tr"],
            data["theta_tr"],
            data["r0"]["z_tr"],
            data["r0"]["y_va"],
            data["r0"]["tri_va"],
            data["theta_va"],
            data["r0"]["z_va"],
            name="B_StructTriEnc_R0",
            epochs=args.epochs,
            batch_size=BATCH_SIZE,
            lr=8e-4,
            seed=404,
        )
        torch.save({"state_dict": m4.state_dict(), "train_meta": m4_meta}, ckpt_paths["B_StructTriEnc_R0"])
    else:
        data_meta = {"loaded_from_checkpoints": True}
        c1 = torch.load(ckpt_paths["A_SimpleEnc_GenNuis"], map_location="cpu", weights_only=False)
        m1.load_state_dict(c1["state_dict"])
        m1_meta = c1["train_meta"]

        c2 = torch.load(ckpt_paths["A_DualBranchEnc_R0"], map_location="cpu", weights_only=False)
        m2.load_state_dict(c2["state_dict"])
        m2_meta = c2["train_meta"]

        c3 = torch.load(ckpt_paths["B_SharedTriEnc_GenNuis"], map_location="cpu", weights_only=False)
        m3.load_state_dict(c3["state_dict"])
        m3_meta = c3["train_meta"]

        c4 = torch.load(ckpt_paths["B_StructTriEnc_R0"], map_location="cpu", weights_only=False)
        m4.load_state_dict(c4["state_dict"])
        m4_meta = c4["train_meta"]

    # Evaluate on frozen_suite_700.npz (S = 300 draws per outbreak)
    suite_path = os.path.join(BENCHMARK_DIR, "frozen_suite_700.npz")
    suite = np.load(suite_path, allow_pickle=True)
    y_obs = suite["y_obs"].astype(np.float32)
    T_obs = suite["T_obs"].astype(np.float32)
    Rt_true = suite["Rt_true"].astype(np.float64)
    yf14_true = suite["y_final"][:, -14:].astype(np.float64)
    regime_names = suite["regime_names"].astype(str)

    print("\nEvaluating all 4 off-diagonal uncalibrated models on frozen_suite_700.npz (S=300)...", flush=True)
    torch.manual_seed(20261251)
    np.random.seed(20261251)
    res_m1 = evaluate_track_a_uncalibrated(
        "A_SimpleEnc_GenNuis", m1, y_obs, Rt_true, regime_names, num_samples=N_POST_SAMPLES, raw_flow=False
    )
    res_m1["training_meta"] = m1_meta
    res_m1["ablation_spec"] = {
        "track": "Track A (Count-Only)",
        "encoder": "ScaleDecoupledCountEncoder (48d)",
        "train_dist": "simulate_generalized_nuisance",
        "calibrated": False,
    }

    torch.manual_seed(20261252)
    np.random.seed(20261252)
    res_m2 = evaluate_track_a_uncalibrated(
        "A_DualBranchEnc_R0", m2, y_obs, Rt_true, regime_names, num_samples=N_POST_SAMPLES, raw_flow=True
    )
    res_m2["training_meta"] = m2_meta
    res_m2["ablation_spec"] = {
        "track": "Track A (Count-Only)",
        "encoder": "DualBranchSurveillanceEncoder (64d)",
        "train_dist": "R0_WellSpecified",
        "calibrated": False,
    }

    torch.manual_seed(20261253)
    np.random.seed(20261253)
    res_m3 = evaluate_track_b_uncalibrated(
        "B_SharedTriEnc_GenNuis", m3, y_obs, T_obs, Rt_true, yf14_true, regime_names, num_samples=N_POST_SAMPLES, raw_flow=False
    )
    res_m3["training_meta"] = m3_meta
    res_m3["ablation_spec"] = {
        "track": "Track B (Triangle-Aware)",
        "encoder": "SharedTriangleCountEncoder (96d, no shape_cl/z_cl)",
        "train_dist": "simulate_generalized_nuisance",
        "calibrated": False,
    }

    torch.manual_seed(20261254)
    np.random.seed(20261254)
    res_m4 = evaluate_track_b_uncalibrated(
        "B_StructTriEnc_R0", m4, y_obs, T_obs, Rt_true, yf14_true, regime_names, num_samples=N_POST_SAMPLES, raw_flow=True
    )
    res_m4["training_meta"] = m4_meta
    res_m4["ablation_spec"] = {
        "track": "Track B (Triangle-Aware)",
        "encoder": "StructuredSurveillanceEncoder (112d, with shape_cl/z_cl)",
        "train_dist": "R0_WellSpecified",
        "calibrated": False,
    }

    payload = {
        "experiment": "2x2_Encoder_Architecture_x_Training_Distribution_Ablation",
        "data_meta": data_meta,
        "A_SimpleEnc_GenNuis": res_m1,
        "A_DualBranchEnc_R0": res_m2,
        "B_SharedTriEnc_GenNuis": res_m3,
        "B_StructTriEnc_R0": res_m4,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print_ablation_summary(payload)
    print(f"Saved checkpoints to {CKPT_DIR} and scoreboard to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
