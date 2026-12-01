"""
Training, Calibration, and Evaluation Pipeline for Track B Triangle-Aware Joint SBI:
  - B3_Naive_NPE_Tri
  - B4_Generic_Robust_NPE_Tri
  - B5_Structured_Surveillance_NPE_Tri

Strict anti-leakage:
  - Training/validation/calibration use ONLY synthetic draws from R0_WellSpecified
    (B3/B4) or simulate_generalized_nuisance (B5).
  - NEVER includes R5_ShockBacklog or R6_TransmissionMisspec in any training or
    calibration set, and NEVER accesses any RKI files.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

sys.dont_write_bytecode = True

from typing import Any, Dict, Tuple

import numpy as np
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
BENCHMARK_DIR = os.path.join(STUDY_DIR, "benchmark")
CKPT_DIR = os.path.join(THIS_DIR, "checkpoints_b")
RESULTS_PATH = os.path.join(STUDY_DIR, "results", "track_b_sbi.json")

for p in (THIS_DIR, BENCHMARK_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics import evaluate_predictions
from simulator import (
    REGIMES,
    W_GI,
    extract_triangle_features,
    sample_valid_latent,
    simulate_generalized_nuisance,
    simulate_triangle,
    theta_to_Rt,
)
from track_b_models import (
    JointTriangleNPE,
    StructuredSurveillanceJointNPE,
    WardRNPEJoint,
    compute_z_comp,
)

N_TRAIN: int = 35_000
N_VAL: int = 3_000
N_CAL: int = 1_500
N_POST_SAMPLES: int = 300

SEED_R0: int = 20260701
SEED_GEN: int = 20260711
SEED_TORCH: int = 20260721


def generate_split(
    n: int, mode: str, seed: int
) -> Dict[str, np.ndarray]:
    """Generate (y_obs, tri_feats, theta, z_comp, Rt, y_final14) for R0 or generalized nuisance."""
    rng = np.random.default_rng(seed)
    th, i_lat, rt, acc = sample_valid_latent(n, rng, w_gi=W_GI)
    if mode == "R0":
        T_obs, y_obs, y_final = simulate_triangle(i_lat, "R0_WellSpecified", rng)
    elif mode == "generalized":
        T_obs, y_obs, y_final = simulate_generalized_nuisance(i_lat, rng)
    else:
        raise ValueError(f"Unsupported training/cal mode: {mode}")

    tri_feats = extract_triangle_features(y_obs, T_obs)
    z_comp = compute_z_comp(y_obs, y_final)
    return {
        "y_obs": y_obs.astype(np.float32),
        "tri_feats": tri_feats.astype(np.float32),
        "theta": th.astype(np.float32),
        "z_comp": z_comp.astype(np.float32),
        "Rt": rt.astype(np.float32),
        "y_final14": y_final[:, -14:].astype(np.float32),
        "acc_rate": np.float32(acc),
    }


def _train_joint_model(
    model: JointTriangleNPE | StructuredSurveillanceJointNPE,
    tr: Dict[str, np.ndarray],
    va: Dict[str, np.ndarray],
    epochs: int,
    batch_size: int,
    lr: float,
    name: str,
) -> Dict[str, float]:
    model.fit_stats(tr["y_obs"], tr["tri_feats"], tr["theta"], tr["z_comp"])

    y_tr = torch.as_tensor(tr["y_obs"], dtype=torch.float32)
    f_tr = torch.as_tensor(tr["tri_feats"], dtype=torch.float32)
    th_tr = torch.as_tensor(tr["theta"], dtype=torch.float32)
    z_tr = torch.as_tensor(tr["z_comp"], dtype=torch.float32)

    y_va = torch.as_tensor(va["y_obs"], dtype=torch.float32)
    f_va = torch.as_tensor(va["tri_feats"], dtype=torch.float32)
    th_va = torch.as_tensor(va["theta"], dtype=torch.float32)
    z_va = torch.as_tensor(va["z_comp"], dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_tr = y_tr.shape[0]
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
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
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = ep

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[{name}] ep {ep:02d}/{epochs:02d} | tr_nll={tr_loss_sum/n_batches:.3f} "
                f"| va_nll={va_loss:.3f} (th={va_th_sum/va_cnt:.3f}, z={va_z_sum/va_cnt:.3f}) "
                f"| best={best_val:.3f}@{best_epoch} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    return {
        "best_val_nll": float(best_val),
        "best_epoch": int(best_epoch),
        "train_time_sec": float(time.perf_counter() - t0),
    }


def _train_b4_rnpe(
    b3: JointTriangleNPE,
    tr: Dict[str, np.ndarray],
    va: Dict[str, np.ndarray],
    epochs: int = 40,
    batch_size: int = 384,
    lr: float = 8e-4,
) -> Tuple[WardRNPEJoint, Dict[str, float]]:
    frozen_enc = copy.deepcopy(b3.encoder)
    b4 = WardRNPEJoint(frozen_encoder=frozen_enc)
    b4.ood.load_state_dict(copy.deepcopy(b3.ood.state_dict()))

    s_std_tr = b4.fit_embedding_and_target_stats(
        tr["y_obs"], tr["tri_feats"], tr["theta"], tr["z_comp"]
    )
    with torch.no_grad():
        b4.encoder.eval()
        y_va_t = torch.as_tensor(va["y_obs"], dtype=torch.float32)
        f_va_t = torch.as_tensor(va["tri_feats"], dtype=torch.float32)
        s_va_raw = []
        for i in range(0, y_va_t.shape[0], 512):
            s_va_raw.append(b4.encoder(y_va_t[i : i + 512], f_va_t[i : i + 512]))
        s_std_va = (torch.cat(s_va_raw, dim=0) - b4.s_mean) / b4.s_std

    th_tr = torch.as_tensor(tr["theta"], dtype=torch.float32)
    z_tr = torch.as_tensor(tr["z_comp"], dtype=torch.float32)
    th_va = torch.as_tensor(va["theta"], dtype=torch.float32)
    z_va = torch.as_tensor(va["z_comp"], dtype=torch.float32)

    trainable = [p for p in b4.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_tr = s_std_tr.shape[0]
    best_val = float("inf")
    best_state = copy.deepcopy(b4.state_dict())
    best_epoch = 0

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        b4.train()
        perm = torch.randperm(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss, _, _ = b4.loss_from_std_emb(
                s_std_tr[idx], th_tr[idx], z_tr[idx], perturb=True
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            tr_loss_sum += float(loss.detach())
            n_batches += 1
        sched.step()

        b4.eval()
        with torch.no_grad():
            va_loss_sum = 0.0
            va_cnt = 0
            for i in range(0, s_std_va.shape[0], 512):
                b = min(512, s_std_va.shape[0] - i)
                vl, _, _ = b4.loss_from_std_emb(
                    s_std_va[i : i + b], th_va[i : i + b], z_va[i : i + b], perturb=False
                )
                va_loss_sum += float(vl) * b
                va_cnt += b
            va_loss = va_loss_sum / va_cnt

        if va_loss < best_val:
            best_val = va_loss
            best_state = copy.deepcopy(b4.state_dict())
            best_epoch = ep

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[B4_Generic_Robust_NPE_Tri] ep {ep:02d}/{epochs:02d} "
                f"| tr_nll={tr_loss_sum/n_batches:.3f} | va_nll(clean)={va_loss:.3f} "
                f"| best={best_val:.3f}@{best_epoch} | elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    b4.load_state_dict(best_state)
    return b4, {
        "best_val_nll": float(best_val),
        "best_epoch": int(best_epoch),
        "train_time_sec": float(time.perf_counter() - t0),
    }


def evaluate_model_on_suite(
    model: JointTriangleNPE | WardRNPEJoint | StructuredSurveillanceJointNPE,
    name: str,
    y_obs: np.ndarray,
    T_obs: np.ndarray,
    Rt_true: np.ndarray,
    yfinal14_true: np.ndarray,
    regime_names: np.ndarray,
    num_samples: int = N_POST_SAMPLES,
) -> Dict[str, Any]:
    N = y_obs.shape[0]

    # 1. Warmup + Batched throughput (batch=100) + collect full predictions
    tri_all = extract_triangle_features(y_obs, T_obs)
    _ = model.sample_joint(y_obs[:2], tri_all[:2], num_samples=num_samples)

    rt_list, yf14_list, ood_list = [], [], []
    t_b0 = time.perf_counter()
    for i in range(0, N, 100):
        sl = slice(i, min(i + 100, N))
        th_b, _, yf14_b, ood_b = model.sample_joint(
            y_obs[sl], tri_all[sl], num_samples=num_samples
        )
        rt_b = theta_to_Rt(th_b)
        rt_list.append(rt_b)
        yf14_list.append(yf14_b)
        ood_list.append(ood_b)
    t_b1 = time.perf_counter()
    batch100_total_ms = (t_b1 - t_b0) * 1000.0
    batch100_ms_per_outbreak = batch100_total_ms / N
    batch100_throughput = N / (t_b1 - t_b0)

    rt_samples = np.concatenate(rt_list, axis=0)
    yfinal14_samples = np.concatenate(yf14_list, axis=0)
    ood_scores = np.concatenate(ood_list, axis=0)

    # 2. Single-outbreak latency (batch=1) under 6 threads AND isolated 1 thread
    for w in range(3):
        f_w = extract_triangle_features(y_obs[w], T_obs[w])[None, :]
        th_w, _, _, _ = model.sample_joint(y_obs[w : w + 1], f_w, num_samples=num_samples)
        _ = theta_to_Rt(th_w)

    runtimes_ms = np.empty(N, dtype=np.float64)
    for i in range(N):
        t0 = time.perf_counter()
        f_i = extract_triangle_features(y_obs[i], T_obs[i])[None, :]
        th_i, _, _, _ = model.sample_joint(y_obs[i : i + 1], f_i, num_samples=num_samples)
        _ = theta_to_Rt(th_i)
        runtimes_ms[i] = (time.perf_counter() - t0) * 1000.0

    # Apples-to-apples isolated 1-thread latency benchmark (matching 1-thread HMC workers)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    idx_1t = np.linspace(0, N - 1, 70, dtype=int)
    for w in idx_1t[:3]:
        f_w = extract_triangle_features(y_obs[w], T_obs[w])[None, :]
        _ = theta_to_Rt(model.sample_joint(y_obs[w : w + 1], f_w, num_samples=num_samples)[0])
    lat_1t = []
    for i in idx_1t:
        t0 = time.perf_counter()
        f_i = extract_triangle_features(y_obs[i], T_obs[i])[None, :]
        th_i, _, _, _ = model.sample_joint(y_obs[i : i + 1], f_i, num_samples=num_samples)
        _ = theta_to_Rt(th_i)
        lat_1t.append((time.perf_counter() - t0) * 1000.0)
    torch.set_num_threads(prev_threads)

    ood_thr = float(model.ood.q95.item())
    res = evaluate_predictions(
        rt_true=Rt_true,
        regime_names=regime_names,
        rt_samples=rt_samples,
        yfinal14_samples=yfinal14_samples,
        yfinal14_true=yfinal14_true,
        runtimes_ms=runtimes_ms,
        ood_scores=ood_scores,
        ood_q95_thr=ood_thr,
        method_name=name,
    )
    res["timing"] = {
        "latency_batch1_mean_ms": float(np.mean(runtimes_ms)),
        "latency_batch1_median_ms": float(np.median(runtimes_ms)),
        "latency_batch1_1thread_mean_ms": float(np.mean(lat_1t)),
        "latency_batch1_1thread_median_ms": float(np.median(lat_1t)),
        "batch100_total_ms_700": float(batch100_total_ms),
        "batch100_ms_per_outbreak": float(batch100_ms_per_outbreak),
        "batch100_throughput_outbreaks_per_sec": float(batch100_throughput),
    }
    res["ood_q95_threshold"] = ood_thr

    # OOD continuous severity validation: Spearman correlation between Mahalanobis distance and errors
    from scipy.stats import spearmanr
    from metrics import compute_wis_11
    rt14_wis_ob = np.mean(compute_wis_11(np.swapaxes(rt_samples[:, :, -14:], 1, 2), Rt_true[:, -14:]), axis=1)
    nc_lwis_ob = np.mean(
        compute_wis_11(
            np.log1p(np.maximum(np.swapaxes(yfinal14_samples, 1, 2), 0.0)),
            np.log1p(np.maximum(yfinal14_true, 0.0)),
        ),
        axis=1,
    )
    rho_rt, p_rt = spearmanr(ood_scores, rt14_wis_ob)
    rho_nc, p_nc = spearmanr(ood_scores, nc_lwis_ob)
    flagged = ood_scores > ood_thr
    res["ood_error_correlation"] = {
        "spearman_ood_vs_rt14_wis": float(rho_rt),
        "pvalue_rt14": float(p_rt),
        "spearman_ood_vs_nc_lwis": float(rho_nc),
        "pvalue_nc": float(p_nc),
        "n_flagged": int(np.sum(flagged)),
        "flagged_mean_rt14_wis": float(np.mean(rt14_wis_ob[flagged])) if np.any(flagged) else None,
        "unflagged_mean_rt14_wis": float(np.mean(rt14_wis_ob[~flagged])) if np.any(~flagged) else None,
        "flagged_mean_nc_lwis": float(np.mean(nc_lwis_ob[flagged])) if np.any(flagged) else None,
        "unflagged_mean_nc_lwis": float(np.mean(nc_lwis_ob[~flagged])) if np.any(~flagged) else None,
    }
    return res


def print_scoreboard(results: Dict[str, Any]) -> None:
    sections = list(REGIMES) + ["LayerA_InFamily", "LayerB_HeldOut", "OVERALL"]
    print("\n" + "=" * 124)
    print(
        f"{'Method':<32} {'Split':<22} {'Rt84_MAE':>8} {'Rt84_WIS':>8} {'Rt84_C90':>8} "
        f"{'Rt14_MAE':>8} {'Rt14_WIS':>8} {'Rt14_C90':>8} {'Brier':>7} "
        f"{'NC_rMAE':>8} {'NC_lWIS':>8} {'NC_C90':>7} {'OOD_q95':>7}"
    )
    print("-" * 124)
    for mname, mres in results.items():
        for sec in sections:
            if sec in mres["by_regime"]:
                d = mres["by_regime"][sec]
            elif sec in mres["by_layer"]:
                d = mres["by_layer"][sec]
            else:
                d = mres["OVERALL"]
            print(
                f"{mname:<32} {sec:<22} "
                f"{d['rt_full84_mae']:>8.4f} {d['rt_full84_wis']:>8.4f} {d['rt_full84_cov90']:>8.3f} "
                f"{d['rt_recent14_mae']:>8.4f} {d['rt_recent14_wis']:>8.4f} {d['rt_recent14_cov90']:>8.3f} "
                f"{d['p_rt_gt1_brier']:>7.4f} "
                f"{d['nowcast_rel_mae']:>8.4f} {d['nowcast_log_wis']:>8.4f} {d['nowcast_cov90']:>7.3f} "
                f"{d.get('ood_flag_rate_at_q95', float('nan')):>7.3f}"
            )
        t = mres["timing"]
        print(
            f"  -> Runtime ({mname}): batch=1 mean={t['latency_batch1_mean_ms']:.2f} ms "
            f"(median={t['latency_batch1_median_ms']:.2f} ms), "
            f"batch=100 throughput={t['batch100_throughput_outbreaks_per_sec']:.1f} outbreaks/s "
            f"({t['batch100_ms_per_outbreak']:.2f} ms/outbreak)"
        )
        print("-" * 124)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true", help="Load existing checkpoints and run calibration + eval.")
    parser.add_argument("--eval-out", default=None,
                        help="Write results here instead of the tracked results/track_b_sbi.json.")
    args = parser.parse_args()

    # Evaluation-only runs must not rewrite tracked checkpoints or results.
    save_ckpt = not args.skip_train
    out_results = args.eval_out or (
        os.path.join(STUDY_DIR, "results", "reeval_track_b_sbi.json")
        if args.skip_train else RESULTS_PATH
    )

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(out_results), exist_ok=True)

    torch.manual_seed(SEED_TORCH)
    np.random.seed(SEED_TORCH)

    print("Generating synthetic training, validation, and calibration datasets...", flush=True)
    t_gen0 = time.perf_counter()
    r0_cal = generate_split(N_CAL, "R0", SEED_R0 + 2)
    gen_va = generate_split(N_VAL, "generalized", SEED_GEN + 1)
    gen_cal = generate_split(N_CAL, "generalized", SEED_GEN + 2)

    if not args.skip_train:
        r0_tr = generate_split(N_TRAIN, "R0", SEED_R0)
        r0_va = generate_split(N_VAL, "R0", SEED_R0 + 1)
        gen_tr = generate_split(N_TRAIN, "generalized", SEED_GEN)
        print(
            f"Data generation complete in {time.perf_counter()-t_gen0:.1f}s "
            f"(acc R0={float(r0_tr['acc_rate']):.3f}, Gen={float(gen_tr['acc_rate']):.3f})",
            flush=True,
        )

        # 1. Train B3_Naive_NPE_Tri on R0_WellSpecified
        b3 = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=160)
        b3_train_info = _train_joint_model(
            b3, r0_tr, r0_va, epochs=45, batch_size=384, lr=8e-4, name="B3_Naive_NPE_Tri"
        )
        b3_ood_q95, b3_ood_med = b3.fit_ood(r0_cal["y_obs"], r0_cal["tri_feats"])
        print(f"[B3] R0_cal Mahalanobis OOD q95={b3_ood_q95:.3f}, median={b3_ood_med:.3f}", flush=True)
        if save_ckpt:
            torch.save(b3.state_dict(), os.path.join(CKPT_DIR, "B3_Naive_NPE_Tri.pt"))

        # 2. Train B4_Generic_Robust_NPE_Tri (Ward et al. 2022 RNPE on identical B3 embeddings)
        b4, b4_train_info = _train_b4_rnpe(
            b3, r0_tr, r0_va, epochs=40, batch_size=384, lr=8e-4
        )
        torch.save(b4.state_dict(), os.path.join(CKPT_DIR, "B4_Generic_Robust_NPE_Tri.pt"))

        # 3. Train B5_Structured_Surveillance_NPE_Tri on smooth generalized nuisances ONLY
        b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
        b5_train_info = _train_joint_model(
            b5, gen_tr, gen_va, epochs=50, batch_size=384, lr=8e-4, name="B5_Structured_Surveillance_NPE_Tri"
        )
    else:
        print(f"Calibration/validation datasets generated in {time.perf_counter()-t_gen0:.1f}s; loading checkpoints...", flush=True)
        prev_meta = {}
        if os.path.exists(RESULTS_PATH):
            with open(RESULTS_PATH, "r", encoding="utf-8") as f:
                prev_meta = json.load(f)

        b3 = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=160)
        b3.load_state_dict(torch.load(os.path.join(CKPT_DIR, "B3_Naive_NPE_Tri.pt"), weights_only=True))
        b3_ood_q95, b3_ood_med = b3.fit_ood(r0_cal["y_obs"], r0_cal["tri_feats"])
        print(f"[B3] R0_cal Mahalanobis OOD q95={b3_ood_q95:.3f}, median={b3_ood_med:.3f}", flush=True)
        if save_ckpt:
            torch.save(b3.state_dict(), os.path.join(CKPT_DIR, "B3_Naive_NPE_Tri.pt"))
        b3_train_info = prev_meta.get("B3_Naive_NPE_Tri", {}).get("training_meta", {"loaded_from_ckpt": True})

        b4 = WardRNPEJoint(frozen_encoder=copy.deepcopy(b3.encoder))
        b4.load_state_dict(torch.load(os.path.join(CKPT_DIR, "B4_Generic_Robust_NPE_Tri.pt"), weights_only=True))
        b4.ood.load_state_dict(copy.deepcopy(b3.ood.state_dict()))
        if save_ckpt:
            torch.save(b4.state_dict(), os.path.join(CKPT_DIR, "B4_Generic_Robust_NPE_Tri.pt"))
        b4_train_info = prev_meta.get("B4_Generic_Robust_NPE_Tri", {}).get("training_meta", {"loaded_from_ckpt": True})

        b5 = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
        b5.load_state_dict(
            torch.load(os.path.join(CKPT_DIR, "B5_Structured_Surveillance_NPE_Tri.pt"), weights_only=True),
            strict=True,
        )
        b5_train_info = prev_meta.get("B5_Structured_Surveillance_NPE_Tri", {}).get("training_meta", {"loaded_from_ckpt": True})

    cal_info = b5.fit_calibration_and_ood(
        gen_cal["y_obs"],
        gen_cal["tri_feats"],
        gen_cal["theta"],
        gen_cal["z_comp"],
        num_samples=N_POST_SAMPLES,
        target_level=0.90,
    )
    print(
        f"[B5] Split-conformal alpha_theta={[round(x, 3) for x in cal_info['alpha_theta']]} (gamma_rt={cal_info['gamma_rt']:.3f})\n"
        f"[B5] Split-conformal alpha_z={[round(x, 3) for x in cal_info['alpha_z']]}\n"
        f"[B5] Split-conformal delta_z={[round(x, 4) for x in cal_info['delta_z']]}\n"
        f"[B5] Gen_cal Mahalanobis OOD q95={cal_info['ood_q95']:.3f}, median={cal_info['ood_cal_median']:.3f}",
        flush=True,
    )

    # Sanity check B5 calibration on generalized validation set (no test leakage)
    th_gv, _, yf14_gv, _ = b5.sample_joint(
        gen_va["y_obs"][:500], gen_va["tri_feats"][:500], num_samples=N_POST_SAMPLES
    )
    sc_gv = evaluate_predictions(
        rt_true=gen_va["Rt"][:500],
        regime_names=["R1_DelayDrift"] * 500,
        rt_samples=theta_to_Rt(th_gv),
        yfinal14_samples=yf14_gv,
        yfinal14_true=gen_va["y_final14"][:500],
        method_name="B5_GenValCheck",
    )["OVERALL"]
    print(
        f"[B5 GenVal Check] Rt84_C90={sc_gv['rt_full84_cov90']:.3f}, "
        f"Rt14_C90={sc_gv['rt_recent14_cov90']:.3f}, NC_C90={sc_gv['nowcast_cov90']:.3f}, "
        f"Rt84_MAE={sc_gv['rt_full84_mae']:.4f}, NC_rMAE={sc_gv['nowcast_rel_mae']:.4f}",
        flush=True,
    )
    cal_info["genval_rt84_cov90"] = float(sc_gv["rt_full84_cov90"])
    cal_info["genval_rt14_cov90"] = float(sc_gv["rt_recent14_cov90"])
    cal_info["genval_nc_cov90"] = float(sc_gv["nowcast_cov90"])
    cal_info["genval_rt84_mae"] = float(sc_gv["rt_full84_mae"])
    cal_info["genval_nc_rmae"] = float(sc_gv["nowcast_rel_mae"])
    if save_ckpt:
        torch.save(b5.state_dict(), os.path.join(CKPT_DIR, "B5_Structured_Surveillance_NPE_Tri.pt"))

    # 4. Evaluate all 3 models on frozen_suite_700.npz
    suite_path = os.path.join(BENCHMARK_DIR, "frozen_suite_700.npz")
    suite = np.load(suite_path, allow_pickle=True)
    y_obs = suite["y_obs"].astype(np.float32)
    T_obs = suite["T_obs"].astype(np.float32)
    Rt_true = suite["Rt_true"].astype(np.float64)
    y_final = suite["y_final"].astype(np.float64)
    yfinal14_true = y_final[:, -14:]
    regime_names = suite["regime_names"].astype(str)

    print("\nEvaluating B3, B4, B5 on frozen_suite_700.npz (S=300 draws/outbreak)...", flush=True)
    torch.manual_seed(20261283)
    res_b3 = evaluate_model_on_suite(
        b3, "B3_Naive_NPE_Tri", y_obs, T_obs, Rt_true, yfinal14_true, regime_names
    )
    res_b3["training_meta"] = b3_train_info

    torch.manual_seed(20261284)
    res_b4 = evaluate_model_on_suite(
        b4, "B4_Generic_Robust_NPE_Tri", y_obs, T_obs, Rt_true, yfinal14_true, regime_names
    )
    res_b4["training_meta"] = b4_train_info

    torch.manual_seed(20261291)
    res_b5 = evaluate_model_on_suite(
        b5, "B5_Structured_Surveillance_NPE_Tri", y_obs, T_obs, Rt_true, yfinal14_true, regime_names
    )
    res_b5["training_meta"] = b5_train_info
    res_b5["calibration_meta"] = cal_info

    all_results = {
        "B3_Naive_NPE_Tri": res_b3,
        "B4_Generic_Robust_NPE_Tri": res_b4,
        "B5_Structured_Surveillance_NPE_Tri": res_b5,
    }
    with open(out_results, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print_scoreboard(all_results)
    print(f"Saved Track B results to: {out_results}", flush=True)


if __name__ == "__main__":
    main()
