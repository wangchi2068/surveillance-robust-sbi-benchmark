"""
Training and Evaluation Script for Track A (Count-Only, y_obs ONLY) SBI Engines:
  - A2_Naive_NPE
  - A3_Generic_Robust_NPE
  - A4_Structured_Surveillance_NPE

Strictly enforces:
  - sys.dont_write_bytecode = True before importing benchmark modules
  - torch.set_num_threads(6)
  - Count-Only inputs (y_obs ONLY, never T_obs)
  - Anti-leakage: NO R5_ShockBacklog, NO R6_TransmissionMisspec, NO RKI files
"""
from __future__ import annotations

import argparse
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
CHECKPOINT_DIR = os.path.join(THIS_DIR, "checkpoints_a")
RESULTS_DIR = os.path.join(STUDY_DIR, "results")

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
    T_HORIZON,
    W_GI,
    sample_valid_latent,
    simulate_generalized_nuisance,
    simulate_triangle,
    theta_to_Rt,
)
from track_a_models import (
    A2NaiveNPE,
    A3GenericRobustNPE,
    A4StructuredSurveillanceNPE,
)


def get_theta_bounds() -> Tuple[np.ndarray, np.ndarray]:
    low = np.array(
        [LOG_RT_MIN] * 6 + [LOG_I0_LOW, LOG_PHI_LOW], dtype=np.float32
    )
    high = np.array(
        [LOG_RT_MAX] * 6 + [LOG_I0_HIGH, LOG_PHI_HIGH], dtype=np.float32
    )
    return low, high


def generate_shared_datasets(
    n_train: int,
    n_val: int,
    n_cal: int,
    seed: int = 20261211,
) -> Dict[str, Any]:
    """
    Generate shared latent outbreaks and Count-Only observations.
    Strictly uses R0_WellSpecified and simulate_generalized_nuisance ONLY
    (zero R5/R6 leakage).
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    th_tr, i_tr, rt_tr, acc_tr = sample_valid_latent(n_train, rng, w_gi=W_GI)
    th_va, i_va, rt_va, acc_va = sample_valid_latent(n_val, rng, w_gi=W_GI)
    th_ca, i_ca, rt_ca, acc_ca = sample_valid_latent(n_cal, rng, w_gi=W_GI)

    _, y_r0_tr, _ = simulate_triangle(i_tr, "R0_WellSpecified", rng)
    _, y_r0_va, _ = simulate_triangle(i_va, "R0_WellSpecified", rng)

    _, y_gen_tr, _ = simulate_generalized_nuisance(i_tr, rng)
    _, y_gen_va, _ = simulate_generalized_nuisance(i_va, rng)
    _, y_gen_ca, _ = simulate_generalized_nuisance(i_ca, rng)

    dt = time.perf_counter() - t0
    print(
        f"[Data] Generated train={n_train}, val={n_val}, cal={n_cal} in {dt:.2f}s "
        f"(acc: {acc_tr:.3f}/{acc_va:.3f}/{acc_ca:.3f})",
        flush=True,
    )

    return {
        "theta_train": torch.from_numpy(th_tr.astype(np.float32)),
        "theta_val": torch.from_numpy(th_va.astype(np.float32)),
        "rt_cal": rt_ca.astype(np.float32),
        "y_r0_train": torch.from_numpy(y_r0_tr.astype(np.float32)),
        "y_r0_val": torch.from_numpy(y_r0_va.astype(np.float32)),
        "y_gen_train": torch.from_numpy(y_gen_tr.astype(np.float32)),
        "y_gen_val": torch.from_numpy(y_gen_va.astype(np.float32)),
        "y_gen_cal": torch.from_numpy(y_gen_ca.astype(np.float32)),
    }


def _eval_loss_batched(loss_fn, y: torch.Tensor, th: torch.Tensor, batch_size: int = 512) -> float:
    total = 0.0
    n = y.shape[0]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            val = float(loss_fn(y[start:end], th[start:end]).item())
            total += val * (end - start)
    return total / float(n)


def train_a2_naive(
    data: Dict[str, Any],
    theta_low: np.ndarray,
    theta_high: np.ndarray,
    epochs: int = 45,
    batch_size: int = 384,
    lr: float = 2e-3,
    seed: int = 101,
) -> Tuple[A2NaiveNPE, Dict[str, float]]:
    torch.manual_seed(seed)
    model = A2NaiveNPE(theta_low, theta_high, summary_dim=48)
    y_tr, th_tr = data["y_r0_train"], data["theta_train"]
    y_va, th_va = data["y_r0_val"], data["theta_val"]

    model.theta_tx.fit(th_tr)
    model.encoder.fit_covariates(y_tr)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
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
        val_loss = _eval_loss_batched(model.loss, y_va, th_va)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[A2_Naive_NPE] Ep {ep:02d}/{epochs} | train_nll={ep_loss/n_tr:.4f} | "
                f"val_nll={val_loss:.4f} | best={best_val:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_val_nll": best_val, "train_time_s": time.perf_counter() - t0}


def train_a3_rnpe(
    data: Dict[str, Any],
    theta_low: np.ndarray,
    theta_high: np.ndarray,
    pretrain_epochs: int = 25,
    robust_epochs: int = 40,
    batch_size: int = 384,
    lr: float = 2e-3,
    seed: int = 202,
) -> Tuple[A3GenericRobustNPE, Dict[str, float]]:
    torch.manual_seed(seed)
    model = A3GenericRobustNPE(theta_low, theta_high, summary_dim=32)
    y_tr, th_tr = data["y_r0_train"], data["theta_train"]
    y_va, th_va = data["y_r0_val"], data["theta_val"]

    model.theta_tx.fit(th_tr)
    model.encoder.fit_covariates(y_tr)

    n_tr = y_tr.shape[0]
    t0 = time.perf_counter()

    # Stage 1: R0 pretraining of summary encoder + pretrain flow
    pre_params = list(model.encoder.parameters()) + list(model.pretrain_flow.parameters())
    opt1 = torch.optim.AdamW(pre_params, lr=lr, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=pretrain_epochs, eta_min=1e-5)
    best_s1 = float("inf")
    best_s1_state = None

    for ep in range(1, pretrain_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt1.zero_grad(set_to_none=True)
            loss = model.pretrain_loss(y_tr[idx], th_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pre_params, 5.0)
            opt1.step()
            ep_loss += float(loss.item()) * idx.numel()
        sched1.step()

        model.eval()
        val_loss = _eval_loss_batched(model.pretrain_loss, y_va, th_va)
        if val_loss < best_s1:
            best_s1 = val_loss
            best_s1_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == pretrain_epochs:
            print(
                f"[A3_RNPE Stage1] Ep {ep:02d}/{pretrain_epochs} | train={ep_loss/n_tr:.4f} | "
                f"val={val_loss:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if best_s1_state is not None:
        model.load_state_dict(best_s1_state)

    # Freeze encoder & fit R0 summary distribution N(0, Sigma_s)
    model.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.fit_summary_prior(y_tr)

    # Precompute frozen standardized summaries for fast Stage 2 flow training
    with torch.no_grad():
        s_tr_all = torch.cat(
            [model.encode_standardized(y_tr[i : i + 512]) for i in range(0, n_tr, 512)], dim=0
        )
        z_tr_all = model.theta_tx(th_tr)
        s_va_all = torch.cat(
            [model.encode_standardized(y_va[i : i + 512]) for i in range(0, y_va.shape[0], 512)], dim=0
        )
        z_va_all = model.theta_tx(th_va)

    # Stage 2: Train robust_flow with heavy-tailed Student-t / spike-and-slab summary noise
    opt2 = torch.optim.AdamW(model.robust_flow.parameters(), lr=lr, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=robust_epochs, eta_min=1e-5)
    best_s2 = float("inf")
    best_s2_state = None

    for ep in range(1, robust_epochs + 1):
        model.train()
        model.encoder.eval()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt2.zero_grad(set_to_none=True)
            loss = model.robust_loss_from_summary(s_tr_all[idx], z_tr_all[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.robust_flow.parameters(), 5.0)
            opt2.step()
            ep_loss += float(loss.item()) * idx.numel()
        sched2.step()

        model.eval()
        with torch.no_grad():
            val_clean = float((-model.robust_flow.log_prob(z_va_all, s_va_all).mean()).item())
        if val_clean < best_s2:
            best_s2 = val_clean
            best_s2_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == robust_epochs:
            print(
                f"[A3_RNPE Stage2] Ep {ep:02d}/{robust_epochs} | noisy_train={ep_loss/n_tr:.4f} | "
                f"clean_val={val_clean:.4f} | best={best_s2:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if best_s2_state is not None:
        model.load_state_dict(best_s2_state)
    model.eval()
    return model, {
        "best_stage1_val_nll": best_s1,
        "best_stage2_clean_val_nll": best_s2,
        "train_time_s": time.perf_counter() - t0,
    }


def train_a4_structured(
    data: Dict[str, Any],
    theta_low: np.ndarray,
    theta_high: np.ndarray,
    epochs: int = 50,
    batch_size: int = 384,
    lr: float = 2e-3,
    seed: int = 303,
) -> Tuple[A4StructuredSurveillanceNPE, Dict[str, float]]:
    torch.manual_seed(seed)
    model = A4StructuredSurveillanceNPE(
        theta_low, theta_high, log_rt_min=LOG_RT_MIN, log_rt_max=LOG_RT_MAX, summary_dim=64
    )
    y_tr, th_tr = data["y_gen_train"], data["theta_train"]
    y_va, th_va = data["y_gen_val"], data["theta_val"]
    y_ca, rt_ca = data["y_gen_cal"], data["rt_cal"]

    model.theta_tx.fit(th_tr)
    model.encoder.fit_covariates(y_tr)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_val = float("inf")
    best_state = None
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
        val_loss = _eval_loss_batched(model.loss, y_va, th_va)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[A4_Structured_NPE] Ep {ep:02d}/{epochs} | train_nll={ep_loss/n_tr:.4f} | "
                f"val_nll={val_loss:.4f} | best={best_val:.4f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    model.fit_ood_mahalanobis(y_tr)
    cal_info = model.fit_calibration(
        y_cal=y_ca,
        rt_cal_true=rt_ca,
        theta_to_rt_fn=theta_to_Rt,
        num_samples=300,
        target_coverage=0.90,
    )
    print(
        f"[A4_Structured_NPE Cal] cal_q95={cal_info['cal_q95']:.3f} | "
        f"raw_cov90(full/rec)={cal_info['raw_cal_cov90_full84']:.3f}/{cal_info['raw_cal_cov90_recent14']:.3f} | "
        f"kappa(0..69/70..83)={cal_info['kappa_mean_0_69']:.3f}/{cal_info['kappa_mean_70_83']:.3f}",
        flush=True,
    )

    stats = {"best_val_nll": best_val, "train_time_s": time.perf_counter() - t0}
    stats.update(cal_info)
    return model, stats


def evaluate_model_on_frozen_suite(
    name: str,
    model: torch.nn.Module,
    y_obs_np: np.ndarray,
    rt_true_np: np.ndarray,
    regime_names: np.ndarray,
    num_samples: int = 300,
    is_a4: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model on all 700 outbreaks using Count-Only y_obs.
    Measures both batch=1 latency (50 outbreaks) and batch=100 throughput.
    """
    model.eval()
    y_tensor = torch.from_numpy(y_obs_np.astype(np.float32))
    N = y_tensor.shape[0]

    def _infer_batch(yb: torch.Tensor) -> Tuple[np.ndarray, np.ndarray | None]:
        if is_a4:
            _, rt_b, ood_b = model.sample_posterior_with_ood(yb, theta_to_Rt, num_samples=num_samples)
            return rt_b, ood_b
        th_b = model.sample_posterior(yb, num_samples=num_samples).cpu().numpy()
        return theta_to_Rt(th_b).astype(np.float32), None

    # 1. Warmup + single-outbreak latency (batch=1, 50 evenly spaced outbreaks across regimes)
    with torch.no_grad():
        for w_idx in range(5):
            _infer_batch(y_tensor[w_idx : w_idx + 1])

        idx_50 = np.linspace(0, N - 1, 50, dtype=int)
        lat_ms = []
        for idx in idx_50:
            t0 = time.perf_counter()
            _infer_batch(y_tensor[idx : idx + 1])
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Batched inference (batch=100) on all 700 outbreaks
    rt_samples_list = []
    ood_list = []
    runtimes_ms = np.zeros(N, dtype=np.float64)
    total_batch_sec = 0.0

    with torch.no_grad():
        for start in range(0, N, 100):
            end = min(start + 100, N)
            t0 = time.perf_counter()
            rt_b, ood_b = _infer_batch(y_tensor[start:end])
            dt_sec = time.perf_counter() - t0
            total_batch_sec += dt_sec
            runtimes_ms[start:end] = (dt_sec * 1000.0) / float(end - start)
            rt_samples_list.append(rt_b)
            if ood_b is not None:
                ood_list.append(ood_b)

    rt_samples = np.concatenate(rt_samples_list, axis=0)
    ood_scores = np.concatenate(ood_list, axis=0) if is_a4 else None
    ood_q95_thr = float(model.cal_q95.item()) if is_a4 else None

    res = evaluate_predictions(
        rt_true=rt_true_np,
        regime_names=regime_names,
        rt_samples=rt_samples,
        runtimes_ms=runtimes_ms,
        ood_scores=ood_scores,
        ood_q95_thr=ood_q95_thr,
        method_name=name,
    )
    res["timing"] = {
        "batch1_latency_ms_mean": float(np.mean(lat_ms)),
        "batch1_latency_ms_median": float(np.median(lat_ms)),
        "batch1_latency_ms_p95": float(np.quantile(lat_ms, 0.95)),
        "batch100_ms_per_outbreak": float((total_batch_sec * 1000.0) / float(N)),
        "batch100_throughput_outbreaks_per_sec": float(float(N) / max(total_batch_sec, 1e-9)),
    }
    if is_a4:
        res["calibration"] = {
            "cal_q95": ood_q95_thr,
            "kappa_min": float(model.conformal_kappa.min().item()),
            "kappa_max": float(model.conformal_kappa.max().item()),
            "kappa_mean_0_69": float(model.conformal_kappa[:70].mean().item()),
            "kappa_mean_70_83": float(model.conformal_kappa[70:].mean().item()),
        }
    return res


def _print_sanity_report(results: Dict[str, Any]) -> None:
    print("\n================ TRACK A SBI SANITY REPORT ================")
    for name, res in results.items():
        t = res["timing"]
        print(
            f"\n--- {name} | batch1={t['batch1_latency_ms_mean']:.2f}ms/outbreak | "
            f"batch100={t['batch100_throughput_outbreaks_per_sec']:.1f} outbreaks/s ---"
        )
        for label, block in [
            ("R0_WellSpecified", res["by_regime"]["R0_WellSpecified"]),
            ("LayerA_InFamily", res["by_layer"]["LayerA_InFamily"]),
            ("LayerB_HeldOut", res["by_layer"]["LayerB_HeldOut"]),
            ("OVERALL", res["OVERALL"]),
        ]:
            extra = ""
            if "ood_flag_rate_at_q95" in block:
                extra = f" | OOD@q95={block['ood_flag_rate_at_q95']:.3f}"
            print(
                f"  {label:17s} | full_MAE={block['rt_full84_mae']:.4f} "
                f"full_WIS={block['rt_full84_wis']:.4f} full_Cov90={block['rt_full84_cov90']:.3f} | "
                f"rec14_MAE={block['rt_recent14_mae']:.4f} rec14_WIS={block['rt_recent14_wis']:.4f} "
                f"rec14_Cov90={block['rt_recent14_cov90']:.3f} | "
                f"Brier={block['p_rt_gt1_brier']:.4f} ECE={block['p_rt_gt1_ece']:.4f}{extra}"
            )
        if "R5_ShockBacklog" in res["by_regime"] and "ood_flag_rate_at_q95" in res["by_regime"]["R5_ShockBacklog"]:
            r5 = res["by_regime"]["R5_ShockBacklog"]
            r6 = res["by_regime"]["R6_TransmissionMisspec"]
            print(
                f"  OOD breakdown     | R5_ShockBacklog={r5['ood_flag_rate_at_q95']:.3f} (med={r5['ood_score_median']:.2f}) | "
                f"R6_TransMisspec={r6['ood_flag_rate_at_q95']:.3f} (med={r6['ood_score_median']:.2f})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Track A Count-Only SBI engines.")
    parser.add_argument("--n-train", type=int, default=35000)
    parser.add_argument("--n-val", type=int, default=3000)
    parser.add_argument("--n-cal", type=int, default=1500)
    parser.add_argument("--a2-epochs", type=int, default=45)
    parser.add_argument("--a3-pretrain-epochs", type=int, default=25)
    parser.add_argument("--a3-robust-epochs", type=int, default=40)
    parser.add_argument("--a4-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--num-samples", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="Load existing checkpoints in checkpoints_a if present")
    parser.add_argument("--skip-save", action="store_true", help="Smoke test mode without overwriting outputs")
    args = parser.parse_args()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    theta_low, theta_high = get_theta_bounds()
    data = generate_shared_datasets(args.n_train, args.n_val, args.n_cal)

    a2_ckpt = os.path.join(CHECKPOINT_DIR, "A2_Naive_NPE.pt")
    if args.resume and os.path.exists(a2_ckpt):
        ckpt = torch.load(a2_ckpt, map_location="cpu", weights_only=False)
        a2_model = A2NaiveNPE(theta_low, theta_high, summary_dim=48)
        a2_model.load_state_dict(ckpt["state_dict"])
        a2_stats = ckpt.get("train_stats", {})
        print(f"[A2_Naive_NPE] Loaded existing checkpoint {a2_ckpt}", flush=True)
    else:
        a2_model, a2_stats = train_a2_naive(
            data, theta_low, theta_high, epochs=args.a2_epochs, batch_size=args.batch_size, lr=args.lr
        )
        if not args.skip_save:
            torch.save(
                {"state_dict": a2_model.state_dict(), "theta_low": theta_low, "theta_high": theta_high, "train_stats": a2_stats},
                a2_ckpt,
            )

    a3_ckpt = os.path.join(CHECKPOINT_DIR, "A3_Generic_Robust_NPE.pt")
    if args.resume and os.path.exists(a3_ckpt):
        ckpt = torch.load(a3_ckpt, map_location="cpu", weights_only=False)
        a3_model = A3GenericRobustNPE(theta_low, theta_high, summary_dim=32)
        a3_model.load_state_dict(ckpt["state_dict"])
        a3_stats = ckpt.get("train_stats", {})
        print(f"[A3_Generic_Robust_NPE] Loaded existing checkpoint {a3_ckpt}", flush=True)
    else:
        a3_model, a3_stats = train_a3_rnpe(
            data,
            theta_low,
            theta_high,
            pretrain_epochs=args.a3_pretrain_epochs,
            robust_epochs=args.a3_robust_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        if not args.skip_save:
            torch.save(
                {"state_dict": a3_model.state_dict(), "theta_low": theta_low, "theta_high": theta_high, "train_stats": a3_stats},
                a3_ckpt,
            )

    a4_ckpt = os.path.join(CHECKPOINT_DIR, "A4_Structured_Surveillance_NPE.pt")
    if args.resume and os.path.exists(a4_ckpt):
        ckpt = torch.load(a4_ckpt, map_location="cpu", weights_only=False)
        a4_model = A4StructuredSurveillanceNPE(
            theta_low, theta_high, log_rt_min=LOG_RT_MIN, log_rt_max=LOG_RT_MAX, summary_dim=64
        )
        a4_model.load_state_dict(ckpt["state_dict"])
        a4_stats = ckpt.get("train_stats", {})
        print(f"[A4_Structured_Surveillance_NPE] Loaded existing checkpoint {a4_ckpt}", flush=True)
    else:
        a4_model, a4_stats = train_a4_structured(
            data, theta_low, theta_high, epochs=args.a4_epochs, batch_size=args.batch_size, lr=args.lr
        )
        if not args.skip_save:
            torch.save(
                {"state_dict": a4_model.state_dict(), "theta_low": theta_low, "theta_high": theta_high, "train_stats": a4_stats},
                a4_ckpt,
            )

    # Load frozen 700-outbreak benchmark suite (Count-Only: y_obs ONLY, never T_obs!)
    bench_npz = os.path.join(BENCHMARK_DIR, "frozen_suite_700.npz")
    suite = np.load(bench_npz, allow_pickle=True)
    y_obs_bench = suite["y_obs"].astype(np.float32)
    rt_true_bench = suite["Rt_true"].astype(np.float32)
    regime_names = suite["regime_names"].astype(str)

    results = {
        "A2_Naive_NPE": evaluate_model_on_frozen_suite(
            "A2_Naive_NPE", a2_model, y_obs_bench, rt_true_bench, regime_names, num_samples=args.num_samples, is_a4=False
        ),
        "A3_Generic_Robust_NPE": evaluate_model_on_frozen_suite(
            "A3_Generic_Robust_NPE", a3_model, y_obs_bench, rt_true_bench, regime_names, num_samples=args.num_samples, is_a4=False
        ),
        "A4_Structured_Surveillance_NPE": evaluate_model_on_frozen_suite(
            "A4_Structured_Surveillance_NPE", a4_model, y_obs_bench, rt_true_bench, regime_names, num_samples=args.num_samples, is_a4=True
        ),
    }
    results["A2_Naive_NPE"]["train_stats"] = a2_stats
    results["A3_Generic_Robust_NPE"]["train_stats"] = a3_stats
    results["A4_Structured_Surveillance_NPE"]["train_stats"] = a4_stats

    _print_sanity_report(results)

    if not args.skip_save:
        out_json = os.path.join(RESULTS_DIR, "track_a_sbi.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved checkpoints to {CHECKPOINT_DIR} and results to {out_json}")


if __name__ == "__main__":
    main()
