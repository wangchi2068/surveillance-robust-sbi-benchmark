"""
Faithful Post-Hoc Ward et al. (2022, NeurIPS) RNPE 12-Point Hyperparameter Sweep
for Track A (A2_Naive_NPE.pt) and Track B (B3_Naive_NPE_Tri.pt).

Key properties:
  - Loads UNMODIFIED clean-R0 trained checkpoints (A2_Naive_NPE.pt, B3_Naive_NPE_Tri.pt).
  - Zero training-time summary noising, zero retraining, zero heuristic base-scale inflation.
  - Estimates full clean-R0 summary covariance Sigma_s on a fixed R0 reference bank (N=15,000)
    using the frozen clean encoders, and performs exact ZCA-whitened spike-and-slab
    summary posterior denoising p(s_clean | s_obs).
  - Sweeps pi_slab in [0.10, 0.25, 0.50] x tau_slab in [0.5, 1.0, 2.0, 4.0]
    on benchmark/frozen_suite_700.npz using benchmark/metrics.py evaluate_predictions.
  - Saves complete results + v1 A3/B4 references to results/rnpe_sweep.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

import numpy as np
import torch

torch.set_num_threads(6)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY_DIR = os.path.dirname(THIS_DIR)
BENCHMARK_DIR = os.path.join(STUDY_DIR, "benchmark")
CKPT_A_PATH = os.path.join(THIS_DIR, "checkpoints_a", "A2_Naive_NPE.pt")
CKPT_B_PATH = os.path.join(THIS_DIR, "checkpoints_b", "B3_Naive_NPE_Tri.pt")
RESULTS_DIR = os.path.join(STUDY_DIR, "results")
TRACK_A_V1_PATH = os.path.join(RESULTS_DIR, "track_a_sbi.json")
TRACK_B_V1_PATH = os.path.join(RESULTS_DIR, "track_b_sbi.json")
OUT_PATH = os.path.join(RESULTS_DIR, "rnpe_sweep.json")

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
    simulate_triangle,
    theta_to_Rt,
)
from track_a_models import A2NaiveNPE
from track_b_models import (
    D_THETA,
    D_ZCOMP,
    Z_COMP_MAX,
    JointTriangleNPE,
    clamp_theta_np,
    reconstruct_y_final14,
)

PI_SLAB_GRID: Tuple[float, ...] = (0.10, 0.25, 0.50)
TAU_SLAB_GRID: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
TAU_SPIKE: float = 0.05
COV_RIDGE: float = 1e-4
N_REF_BANK: int = 15_000
NUM_SAMPLES: int = 300
REF_SEED: int = 20269999
EVAL_BATCH_SIZE: int = 100


class FullCovWhitenedRNPE:
    """
    Full-covariance ZCA-whitened Ward et al. (2022) post-hoc spike-and-slab denoiser.

    Given clean R0 summaries s ~ N(mu_s, Sigma_s), defines ZCA whitening:
        w = (s - mu_s) @ Sigma_s^{-1/2},  so w_clean ~ N(0, I_D).
    Models misspecification in whitened coordinates via independent spike-and-slab:
        w_obs_j - w_clean_j ~ (1 - pi_slab) N(0, tau_spike^2) + pi_slab N(0, tau_slab^2).
    Draws exact posterior samples w_clean ~ p(w_clean | w_obs) and unwhitens to s_clean.
    """

    def __init__(self, s_ref: torch.Tensor, ridge: float = COV_RIDGE) -> None:
        self.dim = s_ref.shape[1]
        self.ridge = float(ridge)

        mu = s_ref.mean(dim=0)
        xc = (s_ref - mu).to(torch.float64)
        cov = (xc.T @ xc) / float(xc.shape[0])
        diag_mean = float(cov.diag().mean().item())
        cov_reg = cov + (self.ridge * diag_mean) * torch.eye(self.dim, dtype=torch.float64)

        evals, evecs = torch.linalg.eigh(cov_reg)
        evals_clamped = torch.clamp(evals, min=1e-8)

        w_inv_sqrt = evecs @ torch.diag(1.0 / torch.sqrt(evals_clamped)) @ evecs.T
        w_sqrt = evecs @ torch.diag(torch.sqrt(evals_clamped)) @ evecs.T

        self.mu = mu.to(torch.float32)
        self.w_inv_sqrt = w_inv_sqrt.to(torch.float32)
        self.w_sqrt = w_sqrt.to(torch.float32)
        self.eig_min = float(evals.min().item())
        self.eig_max = float(evals.max().item())
        self.condition_number = float(self.eig_max / max(self.eig_min, 1e-12))

    def whiten(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.mu) @ self.w_inv_sqrt

    def posterior_slab_probs(
        self, w_obs: torch.Tensor, pi_slab: float, tau_slab: float, tau_spike: float = TAU_SPIKE
    ) -> torch.Tensor:
        v0 = 1.0 + tau_spike * tau_spike
        v1 = 1.0 + tau_slab * tau_slab
        lp0 = math.log(1.0 - pi_slab) - 0.5 * (math.log(2.0 * math.pi * v0) + w_obs.pow(2) / v0)
        lp1 = math.log(pi_slab) - 0.5 * (math.log(2.0 * math.pi * v1) + w_obs.pow(2) / v1)
        return torch.sigmoid(lp1 - lp0)

    @torch.no_grad()
    def sample_clean_summaries(
        self,
        w_obs: torch.Tensor,
        p_slab: torch.Tensor,
        tau_slab: float,
        tau_spike: float = TAU_SPIKE,
        num_samples: int = NUM_SAMPLES,
    ) -> torch.Tensor:
        B, D = w_obs.shape
        v0 = 1.0 + tau_spike * tau_spike
        v1 = 1.0 + tau_slab * tau_slab
        sd0 = math.sqrt((tau_spike * tau_spike) / v0)
        sd1 = math.sqrt((tau_slab * tau_slab) / v1)

        z_ind = torch.bernoulli(p_slab.unsqueeze(1).expand(B, num_samples, D))
        eps = torch.randn(B, num_samples, D, device=w_obs.device, dtype=w_obs.dtype)
        w0 = (w_obs / v0).unsqueeze(1) + sd0 * eps
        w1 = (w_obs / v1).unsqueeze(1) + sd1 * eps
        w_clean = (1.0 - z_ind) * w0 + z_ind * w1
        return self.mu.view(1, 1, D) + w_clean @ self.w_sqrt


def _covariance_diagnostics(
    denoiser: FullCovWhitenedRNPE, s_obs: torch.Tensor, regime_names: np.ndarray
) -> Dict[str, Any]:
    w_obs = denoiser.whiten(s_obs).cpu().numpy()
    mahala = np.linalg.norm(w_obs, axis=1)
    by_reg: Dict[str, Any] = {}
    for reg in REGIMES:
        m = regime_names == reg
        by_reg[reg] = {
            "mahala_median": float(np.median(mahala[m])),
            "mahala_mean": float(np.mean(mahala[m])),
            "max_abs_w_median": float(np.median(np.max(np.abs(w_obs[m]), axis=1))),
            "med_abs_w": float(np.median(np.abs(w_obs[m]))),
        }
    return {
        "summary_dim": denoiser.dim,
        "ridge": denoiser.ridge,
        "eig_min": denoiser.eig_min,
        "eig_max": denoiser.eig_max,
        "condition_number": denoiser.condition_number,
        "by_regime": by_reg,
    }


def _slab_activation_by_regime(p_slab: torch.Tensor, regime_names: np.ndarray) -> Dict[str, float]:
    per_outbreak = p_slab.mean(dim=-1).cpu().numpy()
    out = {reg: float(np.mean(per_outbreak[regime_names == reg])) for reg in REGIMES}
    out["OVERALL"] = float(np.mean(per_outbreak))
    return out


@torch.no_grad()
def evaluate_track_a_point(
    a2: A2NaiveNPE,
    denoiser: FullCovWhitenedRNPE,
    s_obs: torch.Tensor,
    w_obs: torch.Tensor,
    rt_true: np.ndarray,
    regime_names: np.ndarray,
    pi_slab: float,
    tau_slab: float,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    N = s_obs.shape[0]
    use_rnpe = pi_slab > 0.0
    p_slab = (
        denoiser.posterior_slab_probs(w_obs, pi_slab=pi_slab, tau_slab=tau_slab)
        if use_rnpe
        else torch.zeros_like(w_obs)
    )

    rt_chunks: List[np.ndarray] = []
    runtimes_ms = np.zeros(N, dtype=np.float64)
    total_sec = 0.0

    for st in range(0, N, EVAL_BATCH_SIZE):
        en = min(st + EVAL_BATCH_SIZE, N)
        B = en - st
        t0 = time.perf_counter()
        if use_rnpe:
            s_clean = denoiser.sample_clean_summaries(
                w_obs[st:en], p_slab[st:en], tau_slab=tau_slab, num_samples=NUM_SAMPLES
            )
            s_flat = s_clean.reshape(B * NUM_SAMPLES, denoiser.dim)
            u = torch.randn(B * NUM_SAMPLES, D_THETA)
            z_samp = a2.flow.sample_from_base(u, s_flat).reshape(B, NUM_SAMPLES, D_THETA)
            th_np = a2.theta_tx.inverse(z_samp).cpu().numpy()
        else:
            z_samp = a2.flow.sample(s_obs[st:en], num_samples=NUM_SAMPLES)
            th_np = a2.theta_tx.inverse(z_samp).cpu().numpy()
        rt_b = theta_to_Rt(th_np).astype(np.float32)
        dt = time.perf_counter() - t0
        total_sec += dt
        runtimes_ms[st:en] = (dt * 1000.0) / float(B)
        rt_chunks.append(rt_b)

    rt_samples = np.concatenate(rt_chunks, axis=0)
    name = (
        f"A2_WardRNPE_pi{pi_slab:.2f}_tau{tau_slab:.1f}"
        if use_rnpe
        else "A2_Clean_Verification"
    )
    res = evaluate_predictions(
        rt_true=rt_true,
        regime_names=regime_names,
        rt_samples=rt_samples,
        runtimes_ms=runtimes_ms,
        method_name=name,
    )
    res["pi_slab"] = float(pi_slab)
    res["tau_slab"] = float(tau_slab)
    res["tau_spike"] = float(TAU_SPIKE)
    res["mean_slab_prob_by_regime"] = _slab_activation_by_regime(p_slab, regime_names)
    res["timing"] = {
        "batch100_total_ms_700": float(total_sec * 1000.0),
        "batch100_ms_per_outbreak": float((total_sec * 1000.0) / float(N)),
        "batch100_throughput_outbreaks_per_sec": float(float(N) / max(total_sec, 1e-9)),
    }
    return res


@torch.no_grad()
def evaluate_track_b_point(
    b3: JointTriangleNPE,
    denoiser: FullCovWhitenedRNPE,
    y_obs_np: np.ndarray,
    tri_feats_t: torch.Tensor,
    s_obs: torch.Tensor,
    w_obs: torch.Tensor,
    rt_true: np.ndarray,
    yf14_true: np.ndarray,
    regime_names: np.ndarray,
    pi_slab: float,
    tau_slab: float,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    N = s_obs.shape[0]
    use_rnpe = pi_slab > 0.0
    p_slab = (
        denoiser.posterior_slab_probs(w_obs, pi_slab=pi_slab, tau_slab=tau_slab)
        if use_rnpe
        else torch.zeros_like(w_obs)
    )

    rt_chunks: List[np.ndarray] = []
    yf14_chunks: List[np.ndarray] = []
    runtimes_ms = np.zeros(N, dtype=np.float64)
    total_sec = 0.0

    for st in range(0, N, EVAL_BATCH_SIZE):
        en = min(st + EVAL_BATCH_SIZE, N)
        B = en - st
        t0 = time.perf_counter()
        if use_rnpe:
            s_clean = denoiser.sample_clean_summaries(
                w_obs[st:en], p_slab[st:en], tau_slab=tau_slab, num_samples=NUM_SAMPLES
            )
            s_flat = s_clean.reshape(B * NUM_SAMPLES, denoiser.dim)
            th_flat = b3.theta_flow.sample(s_flat, num_samples=1, temp=1.0).squeeze(1)
            th_norm = b3.theta_flow._standardize(th_flat)
            z_flat = b3.z_flow.sample(
                torch.cat([s_flat, th_norm], dim=-1), num_samples=1, temp=1.0
            ).squeeze(1)
            th_np = clamp_theta_np(th_flat.reshape(B, NUM_SAMPLES, D_THETA).cpu().numpy())
            z_np = np.clip(z_flat.reshape(B, NUM_SAMPLES, D_ZCOMP).cpu().numpy(), 0.0, Z_COMP_MAX)
        else:
            s_b = s_obs[st:en]
            th_b = b3.theta_flow.sample(s_b, num_samples=NUM_SAMPLES, temp=1.0)
            th_norm = b3.theta_flow._standardize(th_b)
            s_exp = s_b.unsqueeze(1).expand(B, NUM_SAMPLES, denoiser.dim)
            z_ctx = torch.cat([s_exp, th_norm], dim=-1).reshape(B * NUM_SAMPLES, -1)
            z_b = b3.z_flow.sample(z_ctx, num_samples=1, temp=1.0).reshape(B, NUM_SAMPLES, D_ZCOMP)
            th_np = clamp_theta_np(th_b.cpu().numpy())
            z_np = np.clip(z_b.cpu().numpy(), 0.0, Z_COMP_MAX)

        rt_b = theta_to_Rt(th_np).astype(np.float32)
        yf14_b = reconstruct_y_final14(y_obs_np[st:en, -D_ZCOMP:], z_np)
        dt = time.perf_counter() - t0
        total_sec += dt
        runtimes_ms[st:en] = (dt * 1000.0) / float(B)
        rt_chunks.append(rt_b)
        yf14_chunks.append(yf14_b)

    rt_samples = np.concatenate(rt_chunks, axis=0)
    yf14_samples = np.concatenate(yf14_chunks, axis=0)
    ood_scores = b3.ood.score(torch.cat([s_obs, tri_feats_t], dim=-1).cpu().numpy())
    ood_thr = float(b3.ood.q95.item())

    name = (
        f"B3_WardRNPE_pi{pi_slab:.2f}_tau{tau_slab:.1f}"
        if use_rnpe
        else "B3_Clean_Verification"
    )
    res = evaluate_predictions(
        rt_true=rt_true,
        regime_names=regime_names,
        rt_samples=rt_samples,
        yfinal14_samples=yf14_samples,
        yfinal14_true=yf14_true,
        runtimes_ms=runtimes_ms,
        ood_scores=ood_scores,
        ood_q95_thr=ood_thr,
        method_name=name,
    )
    res["pi_slab"] = float(pi_slab)
    res["tau_slab"] = float(tau_slab)
    res["tau_spike"] = float(TAU_SPIKE)
    res["mean_slab_prob_by_regime"] = _slab_activation_by_regime(p_slab, regime_names)
    res["ood_q95_threshold"] = ood_thr
    res["timing"] = {
        "batch100_total_ms_700": float(total_sec * 1000.0),
        "batch100_ms_per_outbreak": float((total_sec * 1000.0) / float(N)),
        "batch100_throughput_outbreaks_per_sec": float(float(N) / max(total_sec, 1e-9)),
    }
    return res


def _compact_row(res: Dict[str, Any], is_track_b: bool) -> Dict[str, Any]:
    ov = res["OVERALL"]
    r0 = res["by_layer"]["WellSpecified"]
    la = res["by_layer"]["LayerA_InFamily"]
    lb = res["by_layer"]["LayerB_HeldOut"]
    row: Dict[str, Any] = {
        "method": res["method"],
        "pi_slab": res.get("pi_slab"),
        "tau_slab": res.get("tau_slab"),
        "overall_rt84_mae": ov["rt_full84_mae"],
        "overall_rt84_wis": ov["rt_full84_wis"],
        "overall_rt84_cov90": ov["rt_full84_cov90"],
        "overall_rt14_mae": ov["rt_recent14_mae"],
        "overall_rt14_wis": ov["rt_recent14_wis"],
        "overall_rt14_cov90": ov["rt_recent14_cov90"],
        "overall_brier": ov["p_rt_gt1_brier"],
        "overall_ece": ov["p_rt_gt1_ece"],
        "r0_rt84_mae": r0["rt_full84_mae"],
        "r0_rt84_cov90": r0["rt_full84_cov90"],
        "layer_a_rt14_wis": la["rt_recent14_wis"],
        "layer_a_rt14_cov90": la["rt_recent14_cov90"],
        "layer_b_rt14_wis": lb["rt_recent14_wis"],
        "layer_b_rt14_cov90": lb["rt_recent14_cov90"],
    }
    if is_track_b:
        row.update(
            {
                "overall_nowcast_rel_mae": ov["nowcast_rel_mae"],
                "overall_nowcast_log_wis": ov["nowcast_log_wis"],
                "overall_nowcast_cov90": ov["nowcast_cov90"],
                "r0_nowcast_rel_mae": r0["nowcast_rel_mae"],
                "layer_a_nowcast_rel_mae": la["nowcast_rel_mae"],
                "layer_b_nowcast_rel_mae": lb["nowcast_rel_mae"],
            }
        )
    return row


def main() -> None:
    t_start = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Load unmodified clean-R0 checkpoints
    theta_low = np.array([LOG_RT_MIN] * 6 + [LOG_I0_LOW, LOG_PHI_LOW], dtype=np.float32)
    theta_high = np.array([LOG_RT_MAX] * 6 + [LOG_I0_HIGH, LOG_PHI_HIGH], dtype=np.float32)

    a2 = A2NaiveNPE(theta_low, theta_high, summary_dim=48)
    a2_ckpt = torch.load(CKPT_A_PATH, map_location="cpu", weights_only=False)
    a2.load_state_dict(a2_ckpt["state_dict"])
    a2.eval()

    b3 = JointTriangleNPE(summary_dim=96, flow_layers=8, flow_hidden=160)
    b3_ckpt = torch.load(CKPT_B_PATH, map_location="cpu", weights_only=True)
    b3.load_state_dict(b3_ckpt)
    b3.eval()

    # 2. Generate fixed clean-R0 reference bank and fit full covariance Sigma_s
    t_ref0 = time.perf_counter()
    rng_ref = np.random.default_rng(REF_SEED)
    _, i_lat_ref, _, acc_ref = sample_valid_latent(N_REF_BANK, rng_ref, w_gi=W_GI)
    T_ref, y_ref, _ = simulate_triangle(i_lat_ref, "R0_WellSpecified", rng_ref)
    tri_ref = extract_triangle_features(y_ref, T_ref)

    with torch.no_grad():
        yo_ref_t = torch.from_numpy(y_ref.astype(np.float32))
        tr_ref_t = torch.from_numpy(tri_ref.astype(np.float32))
        sa_ref = torch.cat(
            [a2.encoder(yo_ref_t[i : i + 512]) for i in range(0, N_REF_BANK, 512)], dim=0
        )
        sb_ref = torch.cat(
            [
                b3.encoder(yo_ref_t[i : i + 512], tr_ref_t[i : i + 512])
                for i in range(0, N_REF_BANK, 512)
            ],
            dim=0,
        )

    denoiser_a = FullCovWhitenedRNPE(sa_ref, ridge=COV_RIDGE)
    denoiser_b = FullCovWhitenedRNPE(sb_ref, ridge=COV_RIDGE)
    ref_time_s = time.perf_counter() - t_ref0
    print(
        f"[RefBank] N={N_REF_BANK} clean R0 draws (acc={acc_ref:.3f}) encoded in {ref_time_s:.2f}s | "
        f"A2 cond={denoiser_a.condition_number:.1f}, B3 cond={denoiser_b.condition_number:.1f}",
        flush=True,
    )

    # 3. Load frozen_suite_700.npz and pre-encode frozen clean summaries
    suite_path = os.path.join(BENCHMARK_DIR, "frozen_suite_700.npz")
    suite = np.load(suite_path, allow_pickle=True)
    y_obs_np = suite["y_obs"].astype(np.float32)
    T_obs_np = suite["T_obs"].astype(np.float32)
    rt_true_np = suite["Rt_true"].astype(np.float64)
    yf14_true_np = suite["y_final"][:, -D_ZCOMP:].astype(np.float64)
    regime_names = suite["regime_names"].astype(str)
    tri_feats_np = extract_triangle_features(y_obs_np, T_obs_np)

    with torch.no_grad():
        yo_suite_t = torch.from_numpy(y_obs_np)
        tr_suite_t = torch.from_numpy(tri_feats_np)
        sa_obs = a2.encoder(yo_suite_t)
        sb_obs = b3.encoder(yo_suite_t, tr_suite_t)
        wa_obs = denoiser_a.whiten(sa_obs)
        wb_obs = denoiser_b.whiten(sb_obs)

    cov_diag_a = _covariance_diagnostics(denoiser_a, sa_obs, regime_names)
    cov_diag_b = _covariance_diagnostics(denoiser_b, sb_obs, regime_names)

    # 4. Clean verification baselines (pi_slab = 0.0)
    a2_clean_check = evaluate_track_a_point(
        a2, denoiser_a, sa_obs, wa_obs, rt_true_np, regime_names, 0.0, 0.0, seed=1000
    )
    b3_clean_check = evaluate_track_b_point(
        b3,
        denoiser_b,
        y_obs_np,
        tr_suite_t,
        sb_obs,
        wb_obs,
        rt_true_np,
        yf14_true_np,
        regime_names,
        0.0,
        0.0,
        seed=2000,
    )

    # 5. Run 12-point hyperparameter sweep for Track A and Track B
    track_a_sweep: List[Dict[str, Any]] = []
    track_b_sweep: List[Dict[str, Any]] = []

    print("\n=== Running 12-point Ward (2022) RNPE Sweep on Track A & Track B ===", flush=True)
    idx_pt = 0
    for pi_slab in PI_SLAB_GRID:
        for tau_slab in TAU_SLAB_GRID:
            idx_pt += 1
            res_a = evaluate_track_a_point(
                a2,
                denoiser_a,
                sa_obs,
                wa_obs,
                rt_true_np,
                regime_names,
                pi_slab,
                tau_slab,
                seed=1000 + idx_pt,
            )
            res_b = evaluate_track_b_point(
                b3,
                denoiser_b,
                y_obs_np,
                tr_suite_t,
                sb_obs,
                wb_obs,
                rt_true_np,
                yf14_true_np,
                regime_names,
                pi_slab,
                tau_slab,
                seed=2000 + idx_pt,
            )
            track_a_sweep.append(res_a)
            track_b_sweep.append(res_b)

            oa, ob = res_a["OVERALL"], res_b["OVERALL"]
            print(
                f"[{idx_pt:02d}/12] pi={pi_slab:.2f} tau={tau_slab:.1f} | "
                f"A: MAE={oa['rt_full84_mae']:.4f} WIS={oa['rt_full84_wis']:.4f} "
                f"C90={oa['rt_full84_cov90']:.3f} recWIS={oa['rt_recent14_wis']:.4f} "
                f"({res_a['timing']['batch100_total_ms_700']:.0f}ms) | "
                f"B: MAE={ob['rt_full84_mae']:.4f} WIS={ob['rt_full84_wis']:.4f} "
                f"C90={ob['rt_full84_cov90']:.3f} recWIS={ob['rt_recent14_wis']:.4f} "
                f"NC_rMAE={ob['nowcast_rel_mae']:.4f} ({res_b['timing']['batch100_total_ms_700']:.0f}ms)",
                flush=True,
            )

    # 6. Load v1 reference results for direct comparison
    v1_refs: Dict[str, Any] = {}
    if os.path.exists(TRACK_A_V1_PATH):
        with open(TRACK_A_V1_PATH, "r", encoding="utf-8") as f:
            v1_refs["track_a_v1"] = json.load(f)
    if os.path.exists(TRACK_B_V1_PATH):
        with open(TRACK_B_V1_PATH, "r", encoding="utf-8") as f:
            v1_refs["track_b_v1"] = json.load(f)

    summary_table_a = [_compact_row(r, is_track_b=False) for r in track_a_sweep]
    summary_table_b = [_compact_row(r, is_track_b=True) for r in track_b_sweep]

    # Add v1 references to compact summary tables
    if "track_a_v1" in v1_refs:
        for k in ("A2_Naive_NPE", "A3_Generic_Robust_NPE", "A4_Structured_Surveillance_NPE"):
            if k in v1_refs["track_a_v1"]:
                summary_table_a.append(_compact_row(v1_refs["track_a_v1"][k], is_track_b=False))
    if "track_b_v1" in v1_refs:
        for k in ("B3_Naive_NPE_Tri", "B4_Generic_Robust_NPE_Tri", "B5_Structured_Surveillance_NPE_Tri"):
            if k in v1_refs["track_b_v1"]:
                summary_table_b.append(_compact_row(v1_refs["track_b_v1"][k], is_track_b=True))

    payload: Dict[str, Any] = {
        "metadata": {
            "description": (
                "Faithful post-hoc Ward et al. (2022, NeurIPS) RNPE 12-point sweep "
                "on unmodified clean-R0 checkpoints (A2_Naive_NPE.pt, B3_Naive_NPE_Tri.pt)."
            ),
            "formulation": (
                "Full-covariance Sigma_s estimated on N=15,000 clean R0 summaries; "
                "ZCA-whitened spike-and-slab posterior denoising p(w_clean | w_obs); "
                "no training-time noising and no heuristic base-scale inflation."
            ),
            "reference_bank_n": N_REF_BANK,
            "reference_seed": REF_SEED,
            "reference_build_time_s": float(ref_time_s),
            "tau_spike": TAU_SPIKE,
            "cov_ridge": COV_RIDGE,
            "num_posterior_samples": NUM_SAMPLES,
            "grid": {
                "pi_slab": list(PI_SLAB_GRID),
                "tau_slab": list(TAU_SLAB_GRID),
            },
            "total_sweep_wall_time_s": float(time.perf_counter() - t_start),
        },
        "covariance_diagnostics": {
            "track_a": cov_diag_a,
            "track_b": cov_diag_b,
        },
        "clean_verification": {
            "A2_Clean_Verification": a2_clean_check,
            "B3_Clean_Verification": b3_clean_check,
        },
        "v1_references": v1_refs,
        "summary_tables": {
            "track_a": summary_table_a,
            "track_b": summary_table_b,
        },
        "track_a_sweep": track_a_sweep,
        "track_b_sweep": track_b_sweep,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nCompleted full 12-point RNPE sweep in {time.perf_counter() - t_start:.2f}s.", flush=True)
    print(f"Saved results to: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
