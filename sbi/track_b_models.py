"""
Triangle-Aware Joint SBI Models for Track B (t2-formal-study).

Implements the 3 Track B engines sharing the exact (y_obs, tri_feats) contract:
  - B3_Naive_NPE_Tri: Trained on R0_WellSpecified (y_obs, tri_feats).
  - B4_Generic_Robust_NPE_Tri: Ward et al. (2022) RNPE on identical (y_obs, tri_feats)
    embeddings with unstructured spike-and-slab summary perturbations and inference
    shrinkage/inflation (NO surveillance-nuisance training).
  - B5_Structured_Surveillance_NPE_Tri: Trained amortized over smooth
    simulate_generalized_nuisance (strictly NO R5 & NO R6), dual-branch scale-decoupled
    count encoder with explicit chain-ladder preliminary uplift feature
    log1p(y_obs[-14:] / F_hat) fused with 26D triangle features, plus split-conformal
    calibration on N_cal=1,500 generalized draws for BOTH theta and z_comp (90% target)
    and Mahalanobis OOD detector on fused (summary, tri_feats).
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BENCHMARK_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "benchmark")
)
if BENCHMARK_DIR not in sys.path:
    sys.path.insert(0, BENCHMARK_DIR)

from simulator import (
    D_TRI_FEATURES,
    LOG_I0_HIGH,
    LOG_I0_LOW,
    LOG_PHI_HIGH,
    LOG_PHI_LOW,
    LOG_RT_MAX,
    LOG_RT_MIN,
    N_SPLINE,
    T_HORIZON,
    W_GI,
    extract_triangle_features,
    sample_valid_latent,
    simulate_generalized_nuisance,
    simulate_triangle,
    theta_to_Rt,
)

D_THETA: int = 8
D_ZCOMP: int = 14
Z_COMP_MAX: float = 15.5


def compute_z_comp(y_obs: np.ndarray, y_final: np.ndarray) -> np.ndarray:
    """Compute 14D non-negative log-completion increment for t = 70..83."""
    yo = np.maximum(np.asarray(y_obs, dtype=np.float32)[:, -D_ZCOMP:], 0.0)
    yf = np.maximum(np.asarray(y_final, dtype=np.float32)[:, -D_ZCOMP:], 0.0)
    return np.maximum(np.log1p(yf) - np.log1p(yo), 0.0).astype(np.float32)


def reconstruct_y_final14(y_obs_recent14: np.ndarray, z_comp: np.ndarray) -> np.ndarray:
    """Reconstruct Y_final14 from y_obs[:, -14:] and predicted z_comp draws without IEEE-754 z=0 roundoff."""
    yo = np.maximum(np.asarray(y_obs_recent14, dtype=np.float64), 0.0)
    zc = np.clip(np.asarray(z_comp, dtype=np.float64), 0.0, Z_COMP_MAX)
    if yo.ndim == 2 and zc.ndim == 3:
        yo = yo[:, None, :]
    return np.where(zc <= 0.0, yo, np.maximum(np.expm1(np.log1p(yo) + zc), yo))


def clamp_theta_np(theta: np.ndarray) -> np.ndarray:
    """Clamp theta draws to valid prior domain."""
    th = np.array(theta, dtype=np.float64, copy=True)
    th[..., :N_SPLINE] = np.clip(th[..., :N_SPLINE], LOG_RT_MIN, LOG_RT_MAX)
    th[..., 6] = np.clip(th[..., 6], LOG_I0_LOW, LOG_I0_HIGH)
    th[..., 7] = np.clip(th[..., 7], LOG_PHI_LOW, LOG_PHI_HIGH)
    return th


def _make_orthogonal_matrix(dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed)
    mat = torch.randn(dim, dim, generator=g, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    diag = torch.sign(torch.diag(r))
    diag[diag == 0] = 1.0
    q = q * diag.unsqueeze(0)
    return q


class _ResMLP(nn.Module):
    """Compact residual MLP conditioner for affine coupling layers."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.h1 = nn.Linear(hidden_dim, hidden_dim)
        self.h2 = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_proj(x))
        h = h + F.gelu(self.h1(h))
        h = h + F.gelu(self.h2(h))
        return self.out_proj(h)


class _AffineCouplingLayer(nn.Module):
    """Single affine coupling layer preceded by a fixed orthogonal rotation."""

    def __init__(
        self,
        dim: int,
        context_dim: int,
        hidden_dim: int,
        flip: bool,
        ortho_seed: int,
        scale_bound: float = 2.5,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.d_a = dim // 2
        self.d_b = dim - self.d_a
        self.flip = flip
        self.scale_bound = scale_bound

        q = _make_orthogonal_matrix(dim, ortho_seed)
        self.register_buffer("q_fwd", q)
        self.register_buffer("q_inv", q.t().contiguous())

        in_a = self.d_b if flip else self.d_a
        out_b = self.d_a if flip else self.d_b
        self.net = _ResMLP(in_a + context_dim, hidden_dim, 2 * out_b)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = x @ self.q_fwd
        if not self.flip:
            za, zb = z[..., : self.d_a], z[..., self.d_a :]
        else:
            zb, za = z[..., : self.d_b], z[..., self.d_b :]

        params = self.net(torch.cat([za, ctx], dim=-1))
        shift, raw_s = params.chunk(2, dim=-1)
        log_s = self.scale_bound * torch.tanh(raw_s / self.scale_bound)
        yb = zb * torch.exp(log_s) + shift

        if not self.flip:
            y = torch.cat([za, yb], dim=-1)
        else:
            y = torch.cat([yb, za], dim=-1)
        return y, log_s.sum(dim=-1)

    def inverse(self, y: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        if not self.flip:
            ya, yb = y[..., : self.d_a], y[..., self.d_a :]
        else:
            yb, ya = y[..., : self.d_b], y[..., self.d_b :]

        params = self.net(torch.cat([ya, ctx], dim=-1))
        shift, raw_s = params.chunk(2, dim=-1)
        log_s = self.scale_bound * torch.tanh(raw_s / self.scale_bound)
        zb = (yb - shift) * torch.exp(-log_s)

        if not self.flip:
            z = torch.cat([ya, zb], dim=-1)
        else:
            z = torch.cat([zb, ya], dim=-1)
        return z @ self.q_inv


class ConditionalAffineFlow(nn.Module):
    """Conditional RealNVP-style Normalizing Flow with orthogonal mixing."""

    def __init__(
        self,
        dim: int,
        context_dim: int,
        n_layers: int = 8,
        hidden_dim: int = 160,
        seed: int = 100,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.context_dim = context_dim
        self.register_buffer("target_mean", torch.zeros(dim))
        self.register_buffer("target_std", torch.ones(dim))

        self.layers = nn.ModuleList(
            [
                _AffineCouplingLayer(
                    dim=dim,
                    context_dim=context_dim,
                    hidden_dim=hidden_dim,
                    flip=(k % 2 == 1),
                    ortho_seed=seed + 37 * k,
                )
                for k in range(n_layers)
            ]
        )

    def set_target_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.target_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.target_std.copy_(torch.as_tensor(np.maximum(std, 1e-4), dtype=torch.float32))

    def _standardize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.target_mean) / self.target_std

    def _unstandardize(self, x_norm: torch.Tensor) -> torch.Tensor:
        return x_norm * self.target_std + self.target_mean

    def log_prob(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        u = self._standardize(x)
        log_det = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        for layer in self.layers:
            u, ld = layer(u, ctx)
            log_det = log_det + ld
        log_pz = -0.5 * (u.pow(2).sum(dim=-1) + self.dim * np.log(2.0 * np.pi))
        log_jac_std = -torch.log(self.target_std).sum()
        return log_pz + log_det + log_jac_std

    @torch.no_grad()
    def sample(
        self,
        ctx: torch.Tensor,
        num_samples: int = 1,
        temp: float | torch.Tensor = 1.0,
    ) -> torch.Tensor:
        """
        ctx: (B, context_dim) -> returns (B, num_samples, dim).
        """
        B = ctx.shape[0]
        u = torch.randn(B, num_samples, self.dim, device=ctx.device, dtype=ctx.dtype)
        if isinstance(temp, torch.Tensor):
            t_b = temp.view(B, 1, 1)
            u = u * t_b
        elif temp != 1.0:
            u = u * float(temp)

        ctx_exp = ctx.unsqueeze(1).expand(B, num_samples, self.context_dim)
        u_flat = u.reshape(B * num_samples, self.dim)
        ctx_flat = ctx_exp.reshape(B * num_samples, self.context_dim)

        x_norm = u_flat
        for layer in reversed(self.layers):
            x_norm = layer.inverse(x_norm, ctx_flat)

        x = self._unstandardize(x_norm)
        return x.reshape(B, num_samples, self.dim)


class SharedTriangleCountEncoder(nn.Module):
    """
    Scale-decoupled (y_obs, tri_feats) encoder shared by B3 and B4.
    Produces an unnormalized linear summary embedding `s` so OOD shifts
    remain faithfully reflected in standardized summary coordinates.
    """

    def __init__(self, summary_dim: int = 96) -> None:
        super().__init__()
        self.summary_dim = summary_dim
        self.register_buffer("tri_mean", torch.zeros(D_TRI_FEATURES))
        self.register_buffer("tri_std", torch.ones(D_TRI_FEATURES))
        self.register_buffer("scale_mean", torch.zeros(6))
        self.register_buffer("scale_std", torch.ones(6))

        t = torch.linspace(-1.0, 1.0, T_HORIZON, dtype=torch.float32)
        ang = 2.0 * np.pi * torch.arange(T_HORIZON, dtype=torch.float32) / 7.0
        self.register_buffer("t_pos", t.view(1, 1, T_HORIZON))
        self.register_buffer("sin_wd", torch.sin(ang).view(1, 1, T_HORIZON))
        self.register_buffer("cos_wd", torch.cos(ang).view(1, 1, T_HORIZON))

        self.conv = nn.Sequential(
            nn.Conv1d(5, 48, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 64, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.temp_proj = nn.Linear(64 * 6, 96)
        self.aux_mlp = nn.Sequential(
            nn.Linear(D_TRI_FEATURES + 6, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(96 + 64, 128),
            nn.GELU(),
            nn.Linear(128, summary_dim),
        )

    @staticmethod
    def _extract_raw_scale_vec(y_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_y = torch.log1p(y_obs.clamp(min=0.0))
        scale_m = log_y[:, :63].mean(dim=1, keepdim=True)
        std_m = log_y[:, :63].std(dim=1, keepdim=True)
        rec_rel = log_y[:, -14:].mean(dim=1, keepdim=True) - scale_m
        day0 = log_y[:, 0:1]
        day_last_rel = log_y[:, -1:] - scale_m
        log_max = log_y.max(dim=1, keepdim=True).values
        scale_vec = torch.cat([scale_m, std_m, rec_rel, day0, day_last_rel, log_max], dim=1)
        return log_y, scale_m, scale_vec

    def fit_stats(self, y_obs: np.ndarray, tri_feats: np.ndarray) -> None:
        yo_t = torch.as_tensor(y_obs, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_feats, dtype=torch.float32)
        _, _, sv = self._extract_raw_scale_vec(yo_t)
        self.tri_mean.copy_(tr_t.mean(dim=0))
        self.tri_std.copy_(tr_t.std(dim=0).clamp(min=1e-4))
        self.scale_mean.copy_(sv.mean(dim=0))
        self.scale_std.copy_(sv.std(dim=0).clamp(min=1e-4))

    def forward(self, y_obs: torch.Tensor, tri_feats: torch.Tensor) -> torch.Tensor:
        B = y_obs.shape[0]
        log_y, scale_m, scale_vec = self._extract_raw_scale_vec(y_obs)
        shape_y = (log_y - scale_m).unsqueeze(1)
        dlog_y = F.pad(log_y[:, 1:] - log_y[:, :-1], (1, 0)).unsqueeze(1)

        t_pos = self.t_pos.expand(B, 1, T_HORIZON)
        sin_wd = self.sin_wd.expand(B, 1, T_HORIZON)
        cos_wd = self.cos_wd.expand(B, 1, T_HORIZON)

        x_seq = torch.cat([shape_y, dlog_y, t_pos, sin_wd, cos_wd], dim=1)
        h_seq = self.conv(x_seq)  # (B, 64, 84)
        # Pool into 6 x 14-day windows aligning with spline horizon
        h_win = h_seq.view(B, 64, 6, 14).mean(dim=-1).reshape(B, 64 * 6)
        h_temp = F.gelu(self.temp_proj(h_win))

        tri_std = (tri_feats - self.tri_mean) / self.tri_std
        sv_std = (scale_vec - self.scale_mean) / self.scale_std
        h_aux = self.aux_mlp(torch.cat([tri_std, sv_std], dim=1))
        return self.fuse(torch.cat([h_temp, h_aux], dim=1))


class _ResConv1dBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.c2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.c1(x))
        h = self.c2(h)
        return F.gelu(x + h)


class StructuredSurveillanceEncoder(nn.Module):
    """
    B5 dual-branch scale-decoupled count encoder fused with 26D triangle features,
    including explicit chain-ladder preliminary uplift feature log1p(y_obs[-14:] / F_hat).
    """

    def __init__(self, summary_dim: int = 112, ablate_cl: bool = False) -> None:
        super().__init__()
        self.summary_dim = summary_dim
        # Ablation switch: remove every chain-ladder-derived input while keeping
        # the architecture (and therefore the weight shapes) unchanged.
        self.ablate_cl = bool(ablate_cl)
        self.register_buffer("tri_mean", torch.zeros(D_TRI_FEATURES))
        self.register_buffer("tri_std", torch.ones(D_TRI_FEATURES))
        self.register_buffer("scl_mean", torch.zeros(6 + 2 * D_ZCOMP))
        self.register_buffer("scl_std", torch.ones(6 + 2 * D_ZCOMP))

        t = torch.linspace(-1.0, 1.0, T_HORIZON, dtype=torch.float32)
        ang = 2.0 * np.pi * torch.arange(T_HORIZON, dtype=torch.float32) / 7.0
        self.register_buffer("t_pos", t.view(1, 1, T_HORIZON))
        self.register_buffer("sin_wd", torch.sin(ang).view(1, 1, T_HORIZON))
        self.register_buffer("cos_wd", torch.cos(ang).view(1, 1, T_HORIZON))

        # Temporal branch: 8 channels
        self.stem = nn.Sequential(
            nn.Conv1d(8, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.res1 = _ResConv1dBlock(96, dilation=1)
        self.res2 = _ResConv1dBlock(96, dilation=2)
        self.res3 = _ResConv1dBlock(96, dilation=4)
        self.temp_proj = nn.Linear(96 * 7, 128)

        # Scale + chain-ladder uplift branch
        self.scl_mlp = nn.Sequential(
            nn.Linear(6 + 2 * D_ZCOMP, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        # Triangle diagnostic branch
        self.tri_mlp = nn.Sequential(
            nn.Linear(D_TRI_FEATURES, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(128 + 64 + 64, 160),
            nn.GELU(),
            nn.Linear(160, summary_dim),
        )

    def _build_features(
        self, y_obs: torch.Tensor, tri_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        log_y = torch.log1p(y_obs.clamp(min=0.0))
        scale_m = log_y[:, :63].mean(dim=1, keepdim=True)
        std_m = log_y[:, :63].std(dim=1, keepdim=True)
        rec_rel = log_y[:, -14:].mean(dim=1, keepdim=True) - scale_m

        # F_hat[0..13] corresponds to lags 0..13; t=70..83 corresponds to lags 13..0
        f_hat_rec = torch.clamp(tri_feats[:, :D_ZCOMP].flip(dims=[1]), min=0.01, max=1.0)
        y_cl_rec = y_obs[:, -D_ZCOMP:].clamp(min=0.0) / f_hat_rec
        log_y_cl_rec = torch.log1p(y_cl_rec)
        z_cl = torch.clamp(log_y_cl_rec - log_y[:, -D_ZCOMP:], min=0.0, max=Z_COMP_MAX)

        if self.ablate_cl:
            # Remove every chain-ladder-derived input: the uplift channel, the
            # chain-ladder reconstruction in the temporal branch, and the three
            # CL scalars. Weight shapes are unchanged, so the ablation is a pure
            # information removal rather than an architecture change.
            log_y_cl_rec = log_y[:, -D_ZCOMP:]
            z_cl = torch.zeros_like(z_cl)

        cl_rel_14 = log_y_cl_rec - scale_m
        cl_rec_mean_rel = log_y_cl_rec.mean(dim=1, keepdim=True) - scale_m
        day0 = log_y[:, 0:1]
        log_max_cl = torch.maximum(log_y.max(dim=1, keepdim=True).values, log_y_cl_rec.max(dim=1, keepdim=True).values)

        scl_vec = torch.cat(
            [scale_m, std_m, rec_rel, cl_rec_mean_rel, day0, log_max_cl, cl_rel_14, z_cl],
            dim=1,
        )
        return log_y, scale_m, log_y_cl_rec, z_cl, scl_vec, tri_feats

    def fit_stats(self, y_obs: np.ndarray, tri_feats: np.ndarray) -> None:
        yo_t = torch.as_tensor(y_obs, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_feats, dtype=torch.float32)
        _, _, _, _, scl_vec, _ = self._build_features(yo_t, tr_t)
        self.tri_mean.copy_(tr_t.mean(dim=0))
        self.tri_std.copy_(tr_t.std(dim=0).clamp(min=1e-4))
        self.scl_mean.copy_(scl_vec.mean(dim=0))
        self.scl_std.copy_(scl_vec.std(dim=0).clamp(min=1e-4))

    def encode_with_aux(
        self, y_obs: torch.Tensor, tri_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = y_obs.shape[0]
        log_y, scale_m, log_y_cl_rec, z_cl, scl_vec, _ = self._build_features(y_obs, tri_feats)

        shape_y = (log_y - scale_m).unsqueeze(1)
        dlog_y = F.pad(log_y[:, 1:] - log_y[:, :-1], (1, 0)).unsqueeze(1)

        log_y_cl_full = torch.cat([log_y[:, :-D_ZCOMP], log_y_cl_rec], dim=1)
        shape_cl = (log_y_cl_full - scale_m).unsqueeze(1)
        dlog_cl = F.pad(log_y_cl_full[:, 1:] - log_y_cl_full[:, :-1], (1, 0)).unsqueeze(1)

        z_cl_full = F.pad(z_cl, (T_HORIZON - D_ZCOMP, 0)).unsqueeze(1)
        t_pos = self.t_pos.expand(B, 1, T_HORIZON)
        sin_wd = self.sin_wd.expand(B, 1, T_HORIZON)
        cos_wd = self.cos_wd.expand(B, 1, T_HORIZON)

        x_seq = torch.cat(
            [shape_y, dlog_y, shape_cl, dlog_cl, z_cl_full, t_pos, sin_wd, cos_wd],
            dim=1,
        )
        h = self.stem(x_seq)
        h = self.res1(h)
        h = self.res2(h)
        h = self.res3(h)

        h_win = h.view(B, 96, 6, 14).mean(dim=-1).reshape(B, 96 * 6)
        h_last7 = h[:, :, -7:].mean(dim=-1)
        h_temp = F.gelu(self.temp_proj(torch.cat([h_win, h_last7], dim=1)))

        scl_std = (scl_vec - self.scl_mean) / self.scl_std
        tri_std = (tri_feats - self.tri_mean) / self.tri_std
        h_scl = self.scl_mlp(scl_std)
        h_tri = self.tri_mlp(tri_std)
        summary = self.fuse(torch.cat([h_temp, h_scl, h_tri], dim=1))
        z_cl_std = (z_cl - self.scl_mean[-D_ZCOMP:]) / self.scl_std[-D_ZCOMP:]
        return summary, z_cl_std, tri_std

    def forward(self, y_obs: torch.Tensor, tri_feats: torch.Tensor) -> torch.Tensor:
        summary, _, _ = self.encode_with_aux(y_obs, tri_feats)
        return summary


class MahalanobisOOD(nn.Module):
    """Regularized Mahalanobis OOD detector on fused (summary, tri_feats)."""

    def __init__(self, dim: int, reg: float = 1e-2) -> None:
        super().__init__()
        self.dim = dim
        self.reg = reg
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("prec", torch.eye(dim))
        self.register_buffer("q95", torch.tensor(0.0))

    def fit(self, vecs: np.ndarray, n_folds: int = 5) -> Tuple[float, float]:
        V = np.asarray(vecs, dtype=np.float64)
        N = V.shape[0]
        # 5-fold out-of-fold evaluation avoids in-sample covariance shrinkage bias in q95
        oof_scores = np.empty(N, dtype=np.float64)
        fold_idx = np.arange(N) % n_folds
        for f in range(n_folds):
            tr_m = fold_idx != f
            va_m = fold_idx == f
            m_f = V[tr_m].mean(axis=0)
            s_f = np.maximum(V[tr_m].std(axis=0), 1e-4)
            vz_tr = (V[tr_m] - m_f) / s_f
            cov_f = np.cov(vz_tr, rowvar=False) + self.reg * np.eye(self.dim)
            prec_f = np.linalg.inv(cov_f)
            vz_va = (V[va_m] - m_f) / s_f
            d2_va = np.einsum("bi,ij,bj->b", vz_va, prec_f, vz_va)
            oof_scores[va_m] = np.sqrt(np.maximum(d2_va, 0.0))

        q95 = float(np.quantile(oof_scores, 0.95))

        v_mean = V.mean(axis=0)
        v_std = np.maximum(V.std(axis=0), 1e-4)
        Vz = (V - v_mean) / v_std
        cov = np.cov(Vz, rowvar=False) + self.reg * np.eye(self.dim)
        prec = np.linalg.inv(cov)

        self.mean.copy_(torch.as_tensor(v_mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(v_std, dtype=torch.float32))
        self.prec.copy_(torch.as_tensor(prec, dtype=torch.float32))
        self.q95.copy_(torch.tensor(q95, dtype=torch.float32))
        return q95, float(np.median(oof_scores))

    def score(self, vecs: np.ndarray) -> np.ndarray:
        v_mean = self.mean.cpu().numpy()
        v_std = self.std.cpu().numpy()
        prec = self.prec.cpu().numpy()
        vz = (np.asarray(vecs, dtype=np.float64) - v_mean) / v_std
        d2 = np.einsum("bi,ij,bj->b", vz, prec, vz)
        return np.sqrt(np.maximum(d2, 0.0))


class JointTriangleNPE(nn.Module):
    """
    Joint Triangle-Aware NPE for B3_Naive_NPE_Tri:
      p(theta | x) * p(z_comp | x, theta)
    """

    def __init__(self, summary_dim: int = 96, flow_layers: int = 8, flow_hidden: int = 160) -> None:
        super().__init__()
        self.encoder = SharedTriangleCountEncoder(summary_dim=summary_dim)
        self.theta_flow = ConditionalAffineFlow(
            dim=D_THETA,
            context_dim=summary_dim,
            n_layers=flow_layers,
            hidden_dim=flow_hidden,
            seed=101,
        )
        self.z_flow = ConditionalAffineFlow(
            dim=D_ZCOMP,
            context_dim=summary_dim + D_THETA,
            n_layers=flow_layers,
            hidden_dim=flow_hidden,
            seed=202,
        )
        self.ood = MahalanobisOOD(summary_dim + D_TRI_FEATURES)

    def fit_stats(
        self, y_obs: np.ndarray, tri_feats: np.ndarray, theta: np.ndarray, z_comp: np.ndarray
    ) -> None:
        self.encoder.fit_stats(y_obs, tri_feats)
        self.theta_flow.set_target_stats(theta.mean(axis=0), theta.std(axis=0))
        self.z_flow.set_target_stats(z_comp.mean(axis=0), z_comp.std(axis=0))

    def loss(
        self,
        y_obs: torch.Tensor,
        tri_feats: torch.Tensor,
        theta: torch.Tensor,
        z_comp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.encoder(y_obs, tri_feats)
        lp_th = self.theta_flow.log_prob(theta, s)
        th_norm = self.theta_flow._standardize(theta)
        z_ctx = torch.cat([s, th_norm], dim=-1)
        lp_z = self.z_flow.log_prob(z_comp, z_ctx)
        loss_th = -lp_th.mean()
        loss_z = -lp_z.mean()
        return loss_th + loss_z, loss_th, loss_z

    @torch.no_grad()
    def fit_ood(self, y_cal: np.ndarray, tri_cal: np.ndarray) -> Tuple[float, float]:
        self.eval()
        yo_t = torch.as_tensor(y_cal, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_cal, dtype=torch.float32)
        vecs = []
        for i in range(0, yo_t.shape[0], 512):
            s = self.encoder(yo_t[i : i + 512], tr_t[i : i + 512])
            vecs.append(torch.cat([s, tr_t[i : i + 512]], dim=-1).cpu().numpy())
        return self.ood.fit(np.concatenate(vecs, axis=0))

    @torch.no_grad()
    def compute_ood_scores(self, y_obs: np.ndarray, tri_feats: np.ndarray) -> np.ndarray:
        self.eval()
        yo_t = torch.as_tensor(y_obs, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_feats, dtype=torch.float32)
        s = self.encoder(yo_t, tr_t)
        return self.ood.score(torch.cat([s, tr_t], dim=-1).cpu().numpy())

    @torch.no_grad()
    def sample_joint(
        self, y_obs: np.ndarray, tri_feats: np.ndarray, num_samples: int = 300
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        yo_t = torch.as_tensor(y_obs, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_feats, dtype=torch.float32)
        s = self.encoder(yo_t, tr_t)
        B = yo_t.shape[0]
        th = self.theta_flow.sample(s, num_samples=num_samples)  # (B, S, 8)
        th_norm = self.theta_flow._standardize(th)
        s_exp = s.unsqueeze(1).expand(B, num_samples, s.shape[1])
        z_ctx = torch.cat([s_exp, th_norm], dim=-1).reshape(B * num_samples, -1)
        z_samps = self.z_flow.sample(z_ctx, num_samples=1).reshape(B, num_samples, D_ZCOMP)

        th_np = clamp_theta_np(th.cpu().numpy())
        z_np = np.clip(z_samps.cpu().numpy(), 0.0, Z_COMP_MAX)
        yf14_np = reconstruct_y_final14(y_obs[:, -D_ZCOMP:], z_np)
        ood_scores = self.ood.score(torch.cat([s, tr_t], dim=-1).cpu().numpy())
        return th_np, z_np, yf14_np, ood_scores


class WardRNPEJoint(nn.Module):
    """
    B4_Generic_Robust_NPE_Tri:
    Adapted RNPE baseline operating on identical (y_obs, tri_feats) embeddings extracted
    from B3's frozen encoder, trained on R0_WellSpecified with unstructured spike-and-slab
    summary perturbations, and evaluated with Gaussian-mixture spike-and-slab summary
    shrinkage/denoising plus misspecification-scaled dispersion inflation. (A clean-flow
    post-hoc Ward et al. 2022 RNPE 12-point sweep without training noising or heuristic
    inflation is evaluated separately in sbi/run_rnpe_sweep.py.)
    """

    def __init__(
        self,
        frozen_encoder: SharedTriangleCountEncoder,
        summary_dim: int = 96,
        flow_layers: int = 8,
        flow_hidden: int = 160,
        pi_slab_train: float = 0.20,
        sigma_spike: float = 0.05,
        sigma_slab_train: float = 1.50,
        pi_slab_inf: float = 0.20,
        sigma_slab_inf: float = 2.00,
        inflation_coef: float = 0.65,
    ) -> None:
        super().__init__()
        self.encoder = frozen_encoder
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        self.summary_dim = summary_dim
        self.pi_slab_train = pi_slab_train
        self.sigma_spike = sigma_spike
        self.sigma_slab_train = sigma_slab_train
        self.pi_slab_inf = pi_slab_inf
        self.sigma_slab_inf = sigma_slab_inf
        self.inflation_coef = inflation_coef

        self.register_buffer("s_mean", torch.zeros(summary_dim))
        self.register_buffer("s_std", torch.ones(summary_dim))

        self.theta_flow = ConditionalAffineFlow(
            dim=D_THETA,
            context_dim=summary_dim,
            n_layers=flow_layers,
            hidden_dim=flow_hidden,
            seed=303,
        )
        self.z_flow = ConditionalAffineFlow(
            dim=D_ZCOMP,
            context_dim=summary_dim + D_THETA,
            n_layers=flow_layers,
            hidden_dim=flow_hidden,
            seed=404,
        )
        self.ood = MahalanobisOOD(summary_dim + D_TRI_FEATURES)

    @torch.no_grad()
    def fit_embedding_and_target_stats(
        self, y_obs: np.ndarray, tri_feats: np.ndarray, theta: np.ndarray, z_comp: np.ndarray
    ) -> torch.Tensor:
        self.encoder.eval()
        yo_t = torch.as_tensor(y_obs, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_feats, dtype=torch.float32)
        chunks = []
        for i in range(0, yo_t.shape[0], 1024):
            chunks.append(self.encoder(yo_t[i : i + 1024], tr_t[i : i + 1024]))
        s_all = torch.cat(chunks, dim=0)
        self.s_mean.copy_(s_all.mean(dim=0))
        self.s_std.copy_(s_all.std(dim=0).clamp(min=1e-4))
        self.theta_flow.set_target_stats(theta.mean(axis=0), theta.std(axis=0))
        self.z_flow.set_target_stats(z_comp.mean(axis=0), z_comp.std(axis=0))
        return (s_all - self.s_mean) / self.s_std

    def _perturb_spike_slab(self, s_std: torch.Tensor) -> torch.Tensor:
        B, D = s_std.shape
        # Per-sample slab rate centered around pi_slab_train for broad misspec coverage
        p_slab = torch.empty(B, 1, device=s_std.device).uniform_(0.05, 0.35)
        is_slab = torch.bernoulli(p_slab.expand(B, D))
        eps_spike = torch.randn_like(s_std) * self.sigma_spike
        eps_slab = torch.clamp(torch.randn_like(s_std) * self.sigma_slab_train, -6.0, 6.0)
        eps = (1.0 - is_slab) * eps_spike + is_slab * eps_slab
        return s_std + eps

    def loss_from_std_emb(
        self,
        s_std: torch.Tensor,
        theta: torch.Tensor,
        z_comp: torch.Tensor,
        perturb: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_in = self._perturb_spike_slab(s_std) if perturb else s_std
        lp_th = self.theta_flow.log_prob(theta, s_in)
        th_norm = self.theta_flow._standardize(theta)
        lp_z = self.z_flow.log_prob(z_comp, torch.cat([s_in, th_norm], dim=-1))
        loss_th = -lp_th.mean()
        loss_z = -lp_z.mean()
        return loss_th + loss_z, loss_th, loss_z

    def _denoise_spike_slab(
        self, s_obs: torch.Tensor, num_samples: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Closed-form coordinate-wise spike-and-slab posterior p(s_clean | s_obs)
        assuming s_clean ~ N(0, 1) under well-specified R0 prior.
        Returns (s_clean_draws (B, S, D), mean_slab_prob (B,)).
        """
        v0 = 1.0 + self.sigma_spike ** 2
        v1 = 1.0 + self.sigma_slab_inf ** 2
        log_p0 = np.log(1.0 - self.pi_slab_inf) - 0.5 * (np.log(2.0 * np.pi * v0) + s_obs.pow(2) / v0)
        log_p1 = np.log(self.pi_slab_inf) - 0.5 * (np.log(2.0 * np.pi * v1) + s_obs.pow(2) / v1)
        w_slab = torch.sigmoid(log_p1 - log_p0)  # (B, D)

        mu0 = s_obs / v0
        sd0 = np.sqrt((self.sigma_spike ** 2) / v0)
        mu1 = s_obs / v1
        sd1 = np.sqrt((self.sigma_slab_inf ** 2) / v1)

        B, D = s_obs.shape
        w_exp = w_slab.unsqueeze(1).expand(B, num_samples, D)
        z_ind = torch.bernoulli(w_exp)
        eps = torch.randn(B, num_samples, D, device=s_obs.device, dtype=s_obs.dtype)
        s0 = mu0.unsqueeze(1) + sd0 * eps
        s1 = mu1.unsqueeze(1) + sd1 * eps
        s_clean = (1.0 - z_ind) * s0 + z_ind * s1
        return s_clean, w_slab.mean(dim=-1)

    @torch.no_grad()
    def sample_joint(
        self, y_obs: np.ndarray, tri_feats: np.ndarray, num_samples: int = 300
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.eval()
        yo_t = torch.as_tensor(y_obs, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_feats, dtype=torch.float32)
        s_raw = self.encoder(yo_t, tr_t)
        s_obs = (s_raw - self.s_mean) / self.s_std
        B = yo_t.shape[0]

        s_clean, mean_w_slab = self._denoise_spike_slab(s_obs, num_samples)  # (B, S, D)
        tau = 1.0 + self.inflation_coef * mean_w_slab  # (B,)
        tau_flat = tau.unsqueeze(1).expand(B, num_samples).reshape(B * num_samples)

        s_flat = s_clean.reshape(B * num_samples, self.summary_dim)
        th_flat = self.theta_flow.sample(s_flat, num_samples=1, temp=tau_flat).squeeze(1)
        th_norm_flat = self.theta_flow._standardize(th_flat)
        z_ctx_flat = torch.cat([s_flat, th_norm_flat], dim=-1)
        z_flat = self.z_flow.sample(z_ctx_flat, num_samples=1, temp=tau_flat).squeeze(1)

        th_np = clamp_theta_np(th_flat.reshape(B, num_samples, D_THETA).cpu().numpy())
        z_np = np.clip(z_flat.reshape(B, num_samples, D_ZCOMP).cpu().numpy(), 0.0, Z_COMP_MAX)
        yf14_np = reconstruct_y_final14(y_obs[:, -D_ZCOMP:], z_np)
        ood_scores = self.ood.score(torch.cat([s_raw, tr_t], dim=-1).cpu().numpy())
        return th_np, z_np, yf14_np, ood_scores


class StructuredSurveillanceJointNPE(nn.Module):
    """
    B5_Structured_Surveillance_NPE_Tri:
      - Dual-branch scale-decoupled count encoder with explicit chain-ladder preliminary
        uplift feature log1p(y_obs[-14:] / F_hat) fused with 26D triangle features.
      - Joint factorized flow p(theta | x) * p(z_comp | x, theta).
      - Split-conformal calibration (alpha_theta, alpha_z) on N_cal=1,500 generalized
        draws (90% nominal target).
      - Mahalanobis OOD detector on fused (summary, tri_feats) with cal_q95 threshold.
    """

    def __init__(self, summary_dim: int = 112, flow_layers: int = 8, flow_hidden: int = 176,
                 ablate_cl: bool = False) -> None:
        super().__init__()
        self.encoder = StructuredSurveillanceEncoder(summary_dim=summary_dim, ablate_cl=ablate_cl)
        self.theta_flow = ConditionalAffineFlow(
            dim=D_THETA,
            context_dim=summary_dim,
            n_layers=flow_layers,
            hidden_dim=flow_hidden,
            seed=505,
        )
        # z_flow conditions on [summary, z_cl_std, tri_std, theta_norm]
        self.z_flow = ConditionalAffineFlow(
            dim=D_ZCOMP,
            context_dim=summary_dim + D_ZCOMP + D_TRI_FEATURES + D_THETA,
            n_layers=flow_layers,
            hidden_dim=flow_hidden,
            seed=606,
        )

        # Split-conformal scaling & boundary-margin buffers (identity before calibration)
        self.register_buffer("alpha_theta", torch.ones(D_THETA))
        self.register_buffer("alpha_z", torch.ones(D_ZCOMP))
        self.register_buffer("delta_z", torch.zeros(D_ZCOMP))

        # Mahalanobis OOD detector on fused (summary, tri_feats)
        self.ood = MahalanobisOOD(summary_dim + D_TRI_FEATURES)

    def fit_stats(
        self, y_obs: np.ndarray, tri_feats: np.ndarray, theta: np.ndarray, z_comp: np.ndarray
    ) -> None:
        self.encoder.fit_stats(y_obs, tri_feats)
        self.theta_flow.set_target_stats(theta.mean(axis=0), theta.std(axis=0))
        self.z_flow.set_target_stats(z_comp.mean(axis=0), z_comp.std(axis=0))

    def loss(
        self,
        y_obs: torch.Tensor,
        tri_feats: torch.Tensor,
        theta: torch.Tensor,
        z_comp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        summary, z_cl_std, tri_std = self.encoder.encode_with_aux(y_obs, tri_feats)
        lp_th = self.theta_flow.log_prob(theta, summary)
        th_norm = self.theta_flow._standardize(theta)
        z_ctx = torch.cat([summary, z_cl_std, tri_std, th_norm], dim=-1)
        lp_z = self.z_flow.log_prob(z_comp, z_ctx)
        loss_th = -lp_th.mean()
        loss_z = -lp_z.mean()
        return loss_th + loss_z, loss_th, loss_z

    @torch.no_grad()
    def sample_raw(
        self, y_obs: np.ndarray, tri_feats: np.ndarray, num_samples: int = 300
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample uncalibrated posterior draws plus fused OOD feature vectors."""
        self.eval()
        yo_t = torch.as_tensor(y_obs, dtype=torch.float32)
        tr_t = torch.as_tensor(tri_feats, dtype=torch.float32)
        summary, z_cl_std, tri_std = self.encoder.encode_with_aux(yo_t, tr_t)
        B = yo_t.shape[0]

        th = self.theta_flow.sample(summary, num_samples=num_samples)  # (B, S, 8)
        th_norm = self.theta_flow._standardize(th)

        sum_exp = summary.unsqueeze(1).expand(B, num_samples, summary.shape[1])
        zcl_exp = z_cl_std.unsqueeze(1).expand(B, num_samples, D_ZCOMP)
        tri_exp = tri_std.unsqueeze(1).expand(B, num_samples, D_TRI_FEATURES)
        z_ctx = torch.cat([sum_exp, zcl_exp, tri_exp, th_norm], dim=-1).reshape(B * num_samples, -1)
        z_samps = self.z_flow.sample(z_ctx, num_samples=1).reshape(B, num_samples, D_ZCOMP)

        ood_vec = torch.cat([summary, tr_t], dim=-1).cpu().numpy()
        return th.cpu().numpy(), z_samps.cpu().numpy(), ood_vec

    @torch.no_grad()
    def fit_calibration_and_ood(
        self,
        y_cal: np.ndarray,
        tri_cal: np.ndarray,
        theta_cal: np.ndarray,
        z_cal: np.ndarray,
        num_samples: int = 300,
        target_level: float = 0.90,
        batch_size: int = 256,
    ) -> Dict[str, object]:
        """
        Perform split-conformal calibration on N_cal generalized nuisance draws
        for BOTH theta and z_comp (90% nominal target), and fit Mahalanobis OOD
        detector on fused (summary, tri_feats).
        """
        N = y_cal.shape[0]
        th_draws_all, z_draws_all, ood_vecs = [], [], []
        for i in range(0, N, batch_size):
            th_b, z_b, ov_b = self.sample_raw(
                y_cal[i : i + batch_size], tri_cal[i : i + batch_size], num_samples=num_samples
            )
            th_draws_all.append(th_b)
            z_draws_all.append(z_b)
            ood_vecs.append(ov_b)

        th_draws = np.concatenate(th_draws_all, axis=0)  # (N, S, 8)
        z_draws = np.concatenate(z_draws_all, axis=0)    # (N, S, 14)
        V = np.concatenate(ood_vecs, axis=0).astype(np.float64)  # (N, D_ood)

        q_conf = min(np.ceil((N + 1) * target_level) / N, 0.999)

        # 1. Split-conformal scaling on theta (per-parameter + Rt-level alignment)
        th_med = np.median(th_draws, axis=1, keepdims=True)
        th_q05 = np.quantile(th_draws, 0.05, axis=1)[:, None, :]
        th_q95 = np.quantile(th_draws, 0.95, axis=1)[:, None, :]
        th_hw_lo = np.maximum(th_med[:, 0, :] - th_q05[:, 0, :], 1e-4)
        th_hw_hi = np.maximum(th_q95[:, 0, :] - th_med[:, 0, :], 1e-4)
        th_scores = np.maximum(
            (th_med[:, 0, :] - theta_cal) / th_hw_lo,
            (theta_cal - th_med[:, 0, :]) / th_hw_hi,
        )
        alpha_th = np.clip(np.quantile(th_scores, q_conf, axis=0), 0.70, 2.50)

        # Record uncalibrated coverage on generalized calibration set before conformal scaling
        rt_raw_cal = theta_to_Rt(clamp_theta_np(th_draws))
        rt_true_cal = theta_to_Rt(theta_cal)
        raw_cal_cov90_rt84 = float(
            np.mean(
                (rt_true_cal >= np.quantile(rt_raw_cal, 0.05, axis=1))
                & (rt_true_cal <= np.quantile(rt_raw_cal, 0.95, axis=1))
            )
        )
        raw_cal_cov90_rt14 = float(
            np.mean(
                (rt_true_cal[:, -14:] >= np.quantile(rt_raw_cal[:, :, -14:], 0.05, axis=1))
                & (rt_true_cal[:, -14:] <= np.quantile(rt_raw_cal[:, :, -14:], 0.95, axis=1))
            )
        )

        # Refine scalar multiplier gamma_rt on c0..c5 so Rt(t) achieves >= target_level on N_cal
        th_dev = th_draws - th_med
        gamma_rt = 1.0
        for g in np.linspace(0.85, 1.50, 66):
            a_try = alpha_th.copy()
            a_try[:N_SPLINE] *= g
            th_try = clamp_theta_np(th_med + a_try[None, None, :] * th_dev)
            rt_try = theta_to_Rt(th_try)
            lo_r = np.quantile(rt_try, 0.05, axis=1)
            hi_r = np.quantile(rt_try, 0.95, axis=1)
            cov_r = float(np.mean((rt_true_cal >= lo_r) & (rt_true_cal <= hi_r)))
            if cov_r >= q_conf:
                gamma_rt = float(g)
                break
        alpha_th[:N_SPLINE] = np.clip(alpha_th[:N_SPLINE] * gamma_rt, 0.70, 2.50)

        # 2. Asymmetric Split-Conformal scaling + optional one-sided lower-tail shift on z_comp
        yo_rec = np.maximum(y_cal[:, -D_ZCOMP:], 0.0)
        yf_true_cal = reconstruct_y_final14(yo_rec, z_cal)
        yf_raw_cal = reconstruct_y_final14(yo_rec, np.clip(z_draws, 0.0, Z_COMP_MAX))
        raw_cal_cov90_z = float(
            np.mean(
                (yf_true_cal >= np.quantile(yf_raw_cal, 0.05, axis=1))
                & (yf_true_cal <= np.quantile(yf_raw_cal, 0.95, axis=1))
            )
        )
        z_med = np.median(z_draws, axis=1, keepdims=True)
        z_dev = z_draws - z_med

        alpha_z = np.ones(D_ZCOMP, dtype=np.float64)
        delta_z = np.zeros(D_ZCOMP, dtype=np.float64)
        # Enforce unilateral conformal inflation (>= 1.00) so well-calibrated horizons
        # are never shrunk below nominal flow dispersion.
        alpha_grid = np.linspace(1.00, 2.00, 101)
        delta_grid = np.linspace(0.0, 0.60, 241)

        for k in range(D_ZCOMP):
            yo_k = yo_rec[:, k : k + 1]
            yt_k = yf_true_cal[:, k]
            zm_k = z_med[:, :, k]
            zd_k = z_dev[:, :, k]
            found = False
            for a in alpha_grid:
                zc_k = np.clip(zm_k + a * zd_k, 0.0, Z_COMP_MAX)
                yf_k = reconstruct_y_final14(yo_k, zc_k)
                lo_y = np.quantile(yf_k, 0.05, axis=1)
                hi_y = np.quantile(yf_k, 0.95, axis=1)
                if float(np.mean((yt_k >= lo_y) & (yt_k <= hi_y))) >= q_conf:
                    alpha_z[k] = float(a)
                    delta_z[k] = 0.0
                    found = True
                    break
            if not found:
                best_a = 1.0
                for a_hi in alpha_grid:
                    zc_hi = np.clip(zm_k + a_hi * zd_k, 0.0, Z_COMP_MAX)
                    yf_hi = reconstruct_y_final14(yo_k, zc_hi)
                    hi_y = np.quantile(yf_hi, 0.95, axis=1)
                    if float(np.mean(yt_k <= hi_y)) >= (1.0 - (1.0 - q_conf) / 2.0):
                        best_a = float(a_hi)
                        break
                alpha_z[k] = best_a
                z_sc = zm_k + best_a * zd_k
                neg_mask = zd_k < 0.0
                for dlt in delta_grid:
                    zc_k = np.clip(np.where(neg_mask, z_sc - dlt, z_sc), 0.0, Z_COMP_MAX)
                    yf_k = reconstruct_y_final14(yo_k, zc_k)
                    lo_y = np.quantile(yf_k, 0.05, axis=1)
                    hi_y = np.quantile(yf_k, 0.95, axis=1)
                    if float(np.mean((yt_k >= lo_y) & (yt_k <= hi_y))) >= q_conf:
                        delta_z[k] = float(dlt)
                        found = True
                        break
                if not found:
                    delta_z[k] = float(delta_grid[-1])

        self.alpha_theta.copy_(torch.as_tensor(alpha_th, dtype=torch.float32))
        self.alpha_z.copy_(torch.as_tensor(alpha_z, dtype=torch.float32))
        self.delta_z.copy_(torch.as_tensor(delta_z, dtype=torch.float32))

        # Fit regularized Mahalanobis OOD detector on standardized V = [summary, tri_feats]
        q95, cal_med = self.ood.fit(V)

        return {
            "alpha_theta": [float(x) for x in alpha_th],
            "gamma_rt": float(gamma_rt),
            "alpha_z": [float(x) for x in alpha_z],
            "delta_z": [float(x) for x in delta_z],
            "raw_cal_cov90_rt84": raw_cal_cov90_rt84,
            "raw_cal_cov90_rt14": raw_cal_cov90_rt14,
            "raw_cal_cov90_z": raw_cal_cov90_z,
            "ood_q95": q95,
            "ood_cal_median": cal_med,
        }

    def compute_ood_scores(self, ood_vec: np.ndarray) -> np.ndarray:
        return self.ood.score(ood_vec)

    @torch.no_grad()
    def sample_joint(
        self, y_obs: np.ndarray, tri_feats: np.ndarray, num_samples: int = 300
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        th_raw, z_raw, ood_vec = self.sample_raw(y_obs, tri_feats, num_samples=num_samples)
        alpha_th = self.alpha_theta.cpu().numpy()[None, None, :]
        alpha_z = self.alpha_z.cpu().numpy()[None, None, :]
        delta_z = self.delta_z.cpu().numpy()[None, None, :]

        th_med = np.median(th_raw, axis=1, keepdims=True)
        th_cal = clamp_theta_np(th_med + alpha_th * (th_raw - th_med))

        z_med = np.median(z_raw, axis=1, keepdims=True)
        z_dev = z_raw - z_med
        z_sc = z_med + alpha_z * z_dev
        z_cal = np.clip(
            np.where(z_dev < 0.0, z_sc - delta_z, z_sc),
            0.0,
            Z_COMP_MAX,
        )

        yf14 = reconstruct_y_final14(y_obs[:, -D_ZCOMP:], z_cal)
        ood_scores = self.compute_ood_scores(ood_vec)
        return th_cal, z_cal, yf14, ood_scores
