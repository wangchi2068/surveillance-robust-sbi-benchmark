"""
Track A (Count-Only, y_obs ONLY) SBI Architectures for T2 Formal Study.

Implements:
  - ThetaTransform: smooth padded-logit bijection between bounded 8D theta
    [c0..c5, log_I0, log_phi_proc] and standardized unconstrained space.
  - ScaleDecoupledCountEncoder: per-trajectory scale-normalized log1p(y_obs)
    fed into a multi-scale dilated 1D-CNN + explicit scale covariates.
  - DualBranchSurveillanceEncoder: Branch A (scale-normalized counts, log_scale,
    linear/exp truncation horizons, zero flag) + Branch B (7d rolling-sum
    weekday-invariant growth rates, 21d/11d local log-ratios & z-scores,
    truncation horizons) + explicit scale covariates.
  - ConditionalAffineCouplingFlow: 6-layer conditional affine coupling flow.
  - A2_Naive_NPE, A3_Generic_Robust_NPE (Ward et al., 2022 RNPE),
    and A4_Structured_Surveillance_NPE (with Split-Conformal calibration and
    Mahalanobis summary-space OOD scoring).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThetaTransform(nn.Module):
    """Smooth invertible transform between bounded 8D theta and standardized unconstrained z."""

    def __init__(
        self,
        low: np.ndarray | torch.Tensor,
        high: np.ndarray | torch.Tensor,
        pad_frac: float = 0.02,
    ) -> None:
        super().__init__()
        low_t = torch.as_tensor(low, dtype=torch.float32)
        high_t = torch.as_tensor(high, dtype=torch.float32)
        span = high_t - low_t
        pad = pad_frac * span
        self.register_buffer("low", low_t)
        self.register_buffer("high", high_t)
        self.register_buffer("low_pad", low_t - pad)
        self.register_buffer("high_pad", high_t + pad)
        self.register_buffer("z_mean", torch.zeros_like(low_t))
        self.register_buffer("z_std", torch.ones_like(low_t))

    def to_raw_unconstrained(self, theta: torch.Tensor) -> torch.Tensor:
        th = torch.clamp(theta, self.low, self.high)
        p = (th - self.low_pad) / (self.high_pad - self.low_pad)
        p = torch.clamp(p, 1e-4, 1.0 - 1e-4)
        return torch.log(p) - torch.log1p(-p)

    @torch.no_grad()
    def fit(self, theta_train: torch.Tensor) -> None:
        z = self.to_raw_unconstrained(theta_train)
        self.z_mean.copy_(z.mean(dim=0))
        self.z_std.copy_(torch.clamp(z.std(dim=0, unbiased=False), min=1e-3))

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        z = self.to_raw_unconstrained(theta)
        return (z - self.z_mean) / self.z_std

    def inverse(self, z_norm: torch.Tensor) -> torch.Tensor:
        z = z_norm * self.z_std + self.z_mean
        p = torch.sigmoid(z)
        theta = self.low_pad + (self.high_pad - self.low_pad) * p
        return torch.clamp(theta, self.low, self.high)


def compute_scale_covariates(y_obs: torch.Tensor) -> torch.Tensor:
    """Explicit 4D scale covariates: [log1p(mean(y)), log1p(std(y)), log1p(y[0]), log1p(y[83])]."""
    y = torch.clamp(y_obs, min=0.0)
    y_mean = y.mean(dim=-1)
    y_std = y.std(dim=-1, unbiased=False)
    return torch.stack(
        [
            torch.log1p(y_mean),
            torch.log1p(y_std),
            torch.log1p(y[:, 0]),
            torch.log1p(y[:, -1]),
        ],
        dim=-1,
    )


class DilatedResBlock1D(nn.Module):
    """Residual dilated 1D convolution block with batch-size-1 safe GroupNorm."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class MultiScaleCNN1D(nn.Module):
    """Multi-scale dilated 1D-CNN with temporal-block + tail + peak pooling."""

    def __init__(self, in_channels: int, hidden_channels: int = 48, out_dim: int = 48) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, hidden_channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [DilatedResBlock1D(hidden_channels, kernel_size=3, dilation=d) for d in (1, 2, 4, 8)]
        )
        self.pool_blocks = nn.AdaptiveAvgPool1d(6)
        pooled_dim = hidden_channels * 8  # 6 temporal bins + global max + recent-7d mean
        self.proj = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        f_bins = self.pool_blocks(h).flatten(start_dim=1)
        f_max = h.max(dim=-1).values
        f_tail = h[:, :, -7:].mean(dim=-1)
        return self.proj(torch.cat([f_bins, f_max, f_tail], dim=-1))


class ScaleDecoupledCountEncoder(nn.Module):
    """
    Scale-decoupled encoder for Count-Only y_obs (used by A2 and A3).
    Normalizes each log1p(y_obs) trajectory by its own mean & std, passes through
    multi-scale dilated 1D-CNN, and fuses with explicit 4D scale covariates.
    """

    def __init__(self, T: int = 84, summary_dim: int = 48, cnn_channels: int = 48) -> None:
        super().__init__()
        self.T = T
        self.summary_dim = summary_dim
        t_grid = torch.linspace(-1.0, 1.0, T, dtype=torch.float32)
        self.register_buffer("t_grid", t_grid)
        self.register_buffer("cov_mean", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("cov_std", torch.ones(4, dtype=torch.float32))

        self.cnn = MultiScaleCNN1D(in_channels=2, hidden_channels=cnn_channels, out_dim=summary_dim)
        self.fuse = nn.Sequential(
            nn.Linear(summary_dim + 4, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, summary_dim),
        )

    @torch.no_grad()
    def fit_covariates(self, y_train: torch.Tensor) -> None:
        cov = compute_scale_covariates(y_train)
        self.cov_mean.copy_(cov.mean(dim=0))
        self.cov_std.copy_(torch.clamp(cov.std(dim=0, unbiased=False), min=1e-3))

    def forward(self, y_obs: torch.Tensor) -> torch.Tensor:
        B = y_obs.shape[0]
        y = torch.clamp(y_obs, min=0.0)
        x_log = torch.log1p(y)
        mu = x_log.mean(dim=-1, keepdim=True)
        sd = torch.clamp(x_log.std(dim=-1, unbiased=False, keepdim=True), min=0.25)
        x_norm = (x_log - mu) / sd

        t_ch = self.t_grid.unsqueeze(0).expand(B, -1)
        seq = torch.stack([x_norm, t_ch], dim=1)  # (B, 2, 84)
        cnn_feat = self.cnn(seq)

        cov = (compute_scale_covariates(y) - self.cov_mean) / self.cov_std
        return self.fuse(torch.cat([cnn_feat, cov], dim=-1))


class DualBranchSurveillanceEncoder(nn.Module):
    """
    Dual-branch scale-decoupled encoder for A4_Structured_Surveillance_NPE:
      - Branch A: scale-normalized log1p(y_obs), log_scale, linear & exponential
        truncation horizon [83-t], zero flag -> multi-scale dilated 1D-CNN.
      - Branch B: 7-day rolling-sum weekday-invariant growth rates (1d, 5d, 7d),
        21-day & 11-day local log-ratios & z-scores, truncation horizon ->
        multi-scale dilated 1D-CNN + shock-peak pooling.
      - Explicit 4D scale covariates fused alongside both branches.
    """

    def __init__(self, T: int = 84, summary_dim: int = 64, cnn_channels: int = 48) -> None:
        super().__init__()
        self.T = T
        self.summary_dim = summary_dim

        horizon = (T - 1) - torch.arange(T, dtype=torch.float32)
        h_lin = horizon / float(T - 1)
        h_exp = torch.exp(-horizon / 7.0)
        self.register_buffer("h_lin", h_lin)
        self.register_buffer("h_exp", h_exp)
        self.register_buffer("cov_mean", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("cov_std", torch.ones(4, dtype=torch.float32))

        # Causal normalization divisor for 7-day rolling sum at t < 6
        w_div = torch.clamp(torch.arange(1, T + 1, dtype=torch.float32), max=7.0) / 7.0
        self.register_buffer("w_div", w_div)

        self.branch_a = MultiScaleCNN1D(in_channels=5, hidden_channels=cnn_channels, out_dim=48)
        self.branch_b = MultiScaleCNN1D(in_channels=9, hidden_channels=cnn_channels, out_dim=48)
        self.fuse = nn.Sequential(
            nn.Linear(48 + 48 + 4 + 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, summary_dim),
        )

    @torch.no_grad()
    def fit_covariates(self, y_train: torch.Tensor) -> None:
        cov = compute_scale_covariates(y_train)
        self.cov_mean.copy_(cov.mean(dim=0))
        self.cov_std.copy_(torch.clamp(cov.std(dim=0, unbiased=False), min=1e-3))

    @staticmethod
    def _local_stats(x: torch.Tensor, window: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Centered replicate-padded local mean and std over `window` days."""
        pad = window // 2
        xp = F.pad(x.unsqueeze(1), (pad, pad), mode="replicate")
        mu = F.avg_pool1d(xp, kernel_size=window, stride=1).squeeze(1)
        mu2 = F.avg_pool1d(xp * xp, kernel_size=window, stride=1).squeeze(1)
        var = torch.clamp(mu2 - mu * mu, min=0.0)
        return mu, torch.sqrt(var)

    def forward(self, y_obs: torch.Tensor) -> torch.Tensor:
        B = y_obs.shape[0]
        y = torch.clamp(y_obs, min=0.0)
        x_log = torch.log1p(y)
        mu = x_log.mean(dim=-1, keepdim=True)
        sd = torch.clamp(x_log.std(dim=-1, unbiased=False, keepdim=True), min=0.25)
        x_norm = (x_log - mu) / sd

        cov = (compute_scale_covariates(y) - self.cov_mean) / self.cov_std
        log_scale_ch = cov[:, 0:1].expand(B, self.T)
        h_lin_ch = self.h_lin.unsqueeze(0).expand(B, self.T)
        h_exp_ch = self.h_exp.unsqueeze(0).expand(B, self.T)
        zero_flag = (y <= 0.0).to(torch.float32)

        # Branch A: (B, 5, 84)
        seq_a = torch.stack([x_norm, log_scale_ch, h_lin_ch, h_exp_ch, zero_flag], dim=1)
        feat_a = self.branch_a(seq_a)

        # Branch B: 7-day rolling-sum weekday-invariant growth + 21d/11d local ratios & z-scores
        y_pad = F.pad(y.unsqueeze(1), (6, 0), mode="constant", value=0.0)
        w7 = F.avg_pool1d(y_pad, kernel_size=7, stride=1).squeeze(1) * 7.0
        w7 = w7 / self.w_div.unsqueeze(0)
        c_s = torch.clamp(0.02 * y.mean(dim=-1, keepdim=True), min=1.0)
        log_w = torch.log(w7 + c_s)

        g1 = torch.zeros_like(log_w)
        g1[:, 1:] = log_w[:, 1:] - log_w[:, :-1]
        g1 = torch.clamp(g1, -2.5, 2.5)

        g5 = torch.zeros_like(log_w)
        g5[:, 5:] = (log_w[:, 5:] - log_w[:, :-5]) / 5.0
        g5[:, 1:5] = (log_w[:, 1:5] - log_w[:, 0:1]) / torch.arange(1, 5, device=y.device, dtype=y.dtype)
        g5 = torch.clamp(g5, -1.5, 1.5)

        g7 = torch.zeros_like(log_w)
        g7[:, 7:] = (log_w[:, 7:] - log_w[:, :-7]) / 7.0
        g7[:, 1:7] = (log_w[:, 1:7] - log_w[:, 0:1]) / torch.arange(1, 7, device=y.device, dtype=y.dtype)
        g7 = torch.clamp(g7, -1.5, 1.5)

        mu21, sd21 = self._local_stats(x_log, 21)
        mu11, sd11 = self._local_stats(x_log, 11)
        lr21 = torch.clamp(x_log - mu21, -4.0, 4.0)
        lr11 = torch.clamp(x_log - mu11, -4.0, 4.0)
        zs21 = torch.clamp(lr21 / torch.clamp(sd21, min=0.15), -5.0, 5.0)
        zs11 = torch.clamp(lr11 / torch.clamp(sd11, min=0.15), -5.0, 5.0)

        seq_b = torch.stack(
            [g1, g5, g7, lr21, lr11, zs21, zs11, h_lin_ch, h_exp_ch], dim=1
        )
        feat_b = self.branch_b(seq_b)

        # Explicit high-frequency / tail diagnostics that preserve shock OOD sensitivity
        abs_z11_max = zs11.abs().max(dim=-1, keepdim=True).values / 5.0
        tail_drop = (x_log[:, -7:].mean(dim=-1, keepdim=True) - x_log[:, -21:-7].mean(dim=-1, keepdim=True)) / 3.0
        g1_abs_max = g1.abs().max(dim=-1, keepdim=True).values / 2.5

        return self.fuse(torch.cat([feat_a, feat_b, cov, abs_z11_max, tail_drop, g1_abs_max], dim=-1))


class AffineCouplingLayer(nn.Module):
    """Single conditional affine coupling layer over 8D parameters."""

    def __init__(self, dim: int, cond_dim: int, mask: torch.Tensor, hidden_dim: int = 128) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer("mask", mask.to(torch.float32))
        n_active = int(mask.sum().item())
        n_pass = dim - n_active
        self.register_buffer("active_idx", torch.where(mask > 0.5)[0])
        self.register_buffer("pass_idx", torch.where(mask < 0.5)[0])

        self.net = nn.Sequential(
            nn.Linear(n_active + cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * n_pass),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _params(self, z_active: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        st = self.net(torch.cat([z_active, cond], dim=-1))
        s_raw, t = st.chunk(2, dim=-1)
        s = 2.0 * torch.tanh(s_raw)
        return s, t

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_a = z[:, self.active_idx]
        z_p = z[:, self.pass_idx]
        s, t = self._params(z_a, cond)
        u_p = z_p * torch.exp(s) + t
        u = z.clone()
        u[:, self.pass_idx] = u_p
        log_det = s.sum(dim=-1)
        return u, log_det

    def inverse(self, u: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        u_a = u[:, self.active_idx]
        u_p = u[:, self.pass_idx]
        s, t = self._params(u_a, cond)
        z_p = (u_p - t) * torch.exp(-s)
        z = u.clone()
        z[:, self.pass_idx] = z_p
        return z


class ConditionalAffineCouplingFlow(nn.Module):
    """6-layer conditional affine coupling normalizing flow."""

    _DEFAULT_MASKS = (
        (1, 1, 1, 1, 0, 0, 0, 0),
        (0, 0, 0, 0, 1, 1, 1, 1),
        (1, 0, 1, 0, 1, 0, 1, 0),
        (0, 1, 0, 1, 0, 1, 0, 1),
        (1, 1, 0, 0, 1, 1, 0, 0),
        (0, 0, 1, 1, 0, 0, 1, 1),
    )

    def __init__(self, dim: int = 8, cond_dim: int = 48, hidden_dim: int = 128, n_layers: int = 6) -> None:
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        layers = []
        for idx in range(n_layers):
            m = torch.tensor(self._DEFAULT_MASKS[idx % len(self._DEFAULT_MASKS)], dtype=torch.float32)
            layers.append(AffineCouplingLayer(dim=dim, cond_dim=cond_dim, mask=m, hidden_dim=hidden_dim))
        self.layers = nn.ModuleList(layers)
        self.log_norm_const = -0.5 * dim * math.log(2.0 * math.pi)

    def log_prob(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        u = z
        total_log_det = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        for layer in self.layers:
            u, ld = layer(u, cond)
            total_log_det = total_log_det + ld
        log_base = self.log_norm_const - 0.5 * (u * u).sum(dim=-1)
        return log_base + total_log_det

    def sample_from_base(self, u: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        z = u
        for layer in reversed(self.layers):
            z = layer.inverse(z, cond)
        return z

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, num_samples: int = 300, base_scale: float = 1.0) -> torch.Tensor:
        B = cond.shape[0]
        cond_exp = cond.unsqueeze(1).expand(B, num_samples, self.cond_dim).reshape(B * num_samples, self.cond_dim)
        u = torch.randn(B * num_samples, self.dim, device=cond.device, dtype=cond.dtype) * base_scale
        z = self.sample_from_base(u, cond_exp)
        return z.reshape(B, num_samples, self.dim)


class A2NaiveNPE(nn.Module):
    """A2_Naive_NPE: Scale-decoupled 1D-CNN + 6-layer Conditional Affine Coupling Flow on R0."""

    def __init__(self, theta_low: np.ndarray, theta_high: np.ndarray, summary_dim: int = 48) -> None:
        super().__init__()
        self.theta_tx = ThetaTransform(theta_low, theta_high)
        self.encoder = ScaleDecoupledCountEncoder(T=84, summary_dim=summary_dim, cnn_channels=48)
        self.flow = ConditionalAffineCouplingFlow(dim=8, cond_dim=summary_dim, hidden_dim=128, n_layers=6)

    def loss(self, y_obs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        z = self.theta_tx(theta)
        h = self.encoder(y_obs)
        return -self.flow.log_prob(z, h).mean()

    @torch.no_grad()
    def sample_posterior(self, y_obs: torch.Tensor, num_samples: int = 300) -> torch.Tensor:
        h = self.encoder(y_obs)
        z_samp = self.flow.sample(h, num_samples=num_samples)
        return self.theta_tx.inverse(z_samp)


class A3GenericRobustNPE(nn.Module):
    """
    A3_Generic_Robust_NPE: Faithful Ward et al. (2022) RNPE on the R0 simulator.

    Stage 1 trains an R0 summary encoder S(y) and standardizes summaries on R0_train.
    Stage 2 freezes S(y) and trains the 6-layer Conditional Affine Coupling Flow with
    unstructured heavy-tailed Student-t / spike-and-slab noise injection in standardized
    summary space.
    Inference denoises s_obs via an IRLS Laplace posterior under a Gaussian R0 summary
    prior + coordinate-wise spike-and-slab Student-t error model (summary shrinkage
    and uncertainty inflation).
    """

    def __init__(
        self,
        theta_low: np.ndarray,
        theta_high: np.ndarray,
        summary_dim: int = 32,
        tau_spike: float = 0.12,
        tau_slab: float = 1.50,
        slab_df: float = 3.0,
        pi_slab: float = 0.25,
    ) -> None:
        super().__init__()
        self.summary_dim = summary_dim
        self.tau_spike = tau_spike
        self.tau_slab = tau_slab
        self.slab_df = slab_df
        self.pi_slab = pi_slab

        self.theta_tx = ThetaTransform(theta_low, theta_high)
        self.encoder = ScaleDecoupledCountEncoder(T=84, summary_dim=summary_dim, cnn_channels=48)
        self.pretrain_flow = ConditionalAffineCouplingFlow(dim=8, cond_dim=summary_dim, hidden_dim=128, n_layers=6)
        self.robust_flow = ConditionalAffineCouplingFlow(dim=8, cond_dim=summary_dim, hidden_dim=128, n_layers=6)

        self.register_buffer("s_mean", torch.zeros(summary_dim, dtype=torch.float32))
        self.register_buffer("s_std", torch.ones(summary_dim, dtype=torch.float32))
        self.register_buffer("s_prec", torch.eye(summary_dim, dtype=torch.float32))

    def pretrain_loss(self, y_obs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        z = self.theta_tx(theta)
        h = self.encoder(y_obs)
        return -self.pretrain_flow.log_prob(z, h).mean()

    @torch.no_grad()
    def fit_summary_prior(self, y_train: torch.Tensor, batch_size: int = 512) -> None:
        feats = []
        for start in range(0, y_train.shape[0], batch_size):
            feats.append(self.encoder(y_train[start : start + batch_size]))
        s_all = torch.cat(feats, dim=0)
        mean = s_all.mean(dim=0)
        std = torch.clamp(s_all.std(dim=0, unbiased=False), min=1e-3)
        s_norm = (s_all - mean) / std
        cov = (s_norm.T @ s_norm) / float(s_norm.shape[0])
        cov = cov + 0.02 * torch.eye(self.summary_dim, device=cov.device, dtype=cov.dtype)
        prec = torch.linalg.inv(cov)
        self.s_mean.copy_(mean)
        self.s_std.copy_(std)
        self.s_prec.copy_(prec)

    @torch.no_grad()
    def encode_standardized(self, y_obs: torch.Tensor) -> torch.Tensor:
        return (self.encoder(y_obs) - self.s_mean) / self.s_std

    def _inject_rnpe_noise(self, s_norm: torch.Tensor) -> torch.Tensor:
        """Unstructured spike-and-slab + Student-t noise injection during RNPE training."""
        B, D = s_norm.shape
        dev, dt = s_norm.device, s_norm.dtype
        # Apply strong multi-scale heavy-tailed corruption on 60% of batch items
        corrupt_row = (torch.rand(B, 1, device=dev) < 0.60)
        pi_row = torch.empty(B, 1, device=dev, dtype=dt).uniform_(0.10, 0.55)
        slab_mask = (torch.rand(B, D, device=dev) < pi_row) & corrupt_row

        # Student-t(df=slab_df) via Normal / sqrt(Gamma(df/2, df/2) / (df/2))
        half_df = 0.5 * self.slab_df
        chi2_like = torch.distributions.Gamma(half_df, half_df).sample((B, D)).to(dev, dt)
        t_draws = torch.randn(B, D, device=dev, dtype=dt) / torch.sqrt(torch.clamp(chi2_like, min=1e-4))
        slab_scale = torch.exp(torch.empty(B, 1, device=dev, dtype=dt).uniform_(math.log(0.25), math.log(2.5)))

        eps_spike = torch.randn(B, D, device=dev, dtype=dt) * 0.08
        eps_slab = t_draws * slab_scale
        eps = torch.where(slab_mask, eps_slab, eps_spike)
        return s_norm + eps

    def robust_loss(self, y_obs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self.theta_tx(theta)
            s_norm = self.encode_standardized(y_obs)
        return self.robust_loss_from_summary(s_norm, z)

    def robust_loss_from_summary(self, s_norm: torch.Tensor, z_theta: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            s_noisy = self._inject_rnpe_noise(s_norm)
        return -self.robust_flow.log_prob(z_theta, s_noisy).mean()

    @torch.no_grad()
    def denoise_and_inflate(
        self, s_obs: torch.Tensor, n_iters: int = 8
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        IRLS Laplace approximation to p(s | s_obs) under N(0, Sigma_s) prior and
        spike-and-slab Student-t error model. Returns (s_hat, L_prec_post, outlier_frac).
        """
        B, D = s_obs.shape
        dev, dt = s_obs.device, s_obs.dtype
        tau0_sq = self.tau_spike ** 2
        tau1_sq = self.tau_slab ** 2
        nu = self.slab_df

        log_c_spike = math.log(1.0 - self.pi_slab) - 0.5 * math.log(2.0 * math.pi * tau0_sq)
        log_c_slab = (
            math.log(self.pi_slab)
            + math.lgamma(0.5 * (nu + 1.0))
            - math.lgamma(0.5 * nu)
            - 0.5 * math.log(nu * math.pi * tau1_sq)
        )

        s_hat = s_obs.clone()
        P0 = self.s_prec.unsqueeze(0).expand(B, D, D)
        eye_d = torch.eye(D, device=dev, dtype=dt).unsqueeze(0)

        w = torch.full((B, D), 1.0 / tau0_sq, device=dev, dtype=dt)
        gamma_slab = torch.zeros(B, D, device=dev, dtype=dt)
        L_post = eye_d.expand(B, D, D)

        for _ in range(n_iters):
            r = s_obs - s_hat
            r_sq = r * r
            lp_spike = log_c_spike - 0.5 * r_sq / tau0_sq
            lp_slab = log_c_slab - 0.5 * (nu + 1.0) * torch.log1p(r_sq / (nu * tau1_sq))
            gamma_slab = torch.sigmoid(lp_slab - lp_spike)

            w_spike = 1.0 / tau0_sq
            w_slab = (nu + 1.0) / (nu * tau1_sq + r_sq)
            w = (1.0 - gamma_slab) * w_spike + gamma_slab * w_slab

            P_post = P0 + torch.diag_embed(w) + 1e-4 * eye_d
            L_post = torch.linalg.cholesky(P_post)
            rhs = (w * s_obs).unsqueeze(-1)
            s_hat = torch.cholesky_solve(rhs, L_post).squeeze(-1)

        outlier_frac = gamma_slab.mean(dim=-1)
        return s_hat, L_post, outlier_frac

    @torch.no_grad()
    def sample_posterior(self, y_obs: torch.Tensor, num_samples: int = 300) -> torch.Tensor:
        B = y_obs.shape[0]
        D = self.summary_dim
        s_obs = self.encode_standardized(y_obs)
        s_hat, L_post, outlier_frac = self.denoise_and_inflate(s_obs)

        # Sample clean summaries from N(s_hat, P_post^{-1}) via L_post^T delta = xi
        xi = torch.randn(B, D, num_samples, device=y_obs.device, dtype=y_obs.dtype)
        delta = torch.linalg.solve_triangular(L_post.mT, xi, upper=True).transpose(1, 2)  # (B, S, D)
        s_draws = (s_hat.unsqueeze(1) + delta).reshape(B * num_samples, D)

        # Uncertainty inflation in base space proportional to slab activation
        base_scale = (1.0 + 0.35 * outlier_frac).unsqueeze(1).expand(B, num_samples).reshape(B * num_samples, 1)
        u = torch.randn(B * num_samples, 8, device=y_obs.device, dtype=y_obs.dtype) * base_scale
        z_samp = self.robust_flow.sample_from_base(u, s_draws).reshape(B, num_samples, 8)
        return self.theta_tx.inverse(z_samp)


class A4StructuredSurveillanceNPE(nn.Module):
    """
    A4_Structured_Surveillance_NPE:
      - Dual-branch scale-decoupled encoder amortized over smooth generalized nuisances
      - 6-layer Conditional Affine Coupling Flow
      - Mahalanobis summary-space OOD scoring (with cal_q95 threshold)
      - Post-hoc Split-Conformal quantile/scale calibration on log-Rt trajectories
    """

    def __init__(
        self,
        theta_low: np.ndarray,
        theta_high: np.ndarray,
        log_rt_min: float,
        log_rt_max: float,
        summary_dim: int = 64,
    ) -> None:
        super().__init__()
        self.summary_dim = summary_dim
        self.log_rt_min = float(log_rt_min)
        self.log_rt_max = float(log_rt_max)

        self.theta_tx = ThetaTransform(theta_low, theta_high)
        self.encoder = DualBranchSurveillanceEncoder(T=84, summary_dim=summary_dim, cnn_channels=48)
        self.flow = ConditionalAffineCouplingFlow(dim=8, cond_dim=summary_dim, hidden_dim=128, n_layers=6)

        self.register_buffer("ood_mean", torch.zeros(summary_dim, dtype=torch.float32))
        self.register_buffer("ood_chol", torch.eye(summary_dim, dtype=torch.float32))
        self.register_buffer("cal_q95", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("conformal_kappa", torch.ones(84, dtype=torch.float32))

    def loss(self, y_obs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        z = self.theta_tx(theta)
        h = self.encoder(y_obs)
        return -self.flow.log_prob(z, h).mean()

    @torch.no_grad()
    def fit_ood_mahalanobis(self, y_train: torch.Tensor, batch_size: int = 512) -> None:
        feats = []
        for start in range(0, y_train.shape[0], batch_size):
            feats.append(self.encoder(y_train[start : start + batch_size]))
        h_all = torch.cat(feats, dim=0)
        mean = h_all.mean(dim=0)
        centered = h_all - mean
        cov = (centered.T @ centered) / float(h_all.shape[0])
        diag_mean = torch.clamp(cov.diag().mean(), min=1e-4)
        cov_reg = cov + (1e-3 * diag_mean) * torch.eye(self.summary_dim, device=cov.device, dtype=cov.dtype)
        chol = torch.linalg.cholesky(cov_reg)
        self.ood_mean.copy_(mean)
        self.ood_chol.copy_(chol)

    @torch.no_grad()
    def compute_ood_score_from_h(self, h: torch.Tensor) -> torch.Tensor:
        diff = (h - self.ood_mean).T  # (D, B)
        whitened = torch.linalg.solve_triangular(self.ood_chol, diff, upper=False)
        return torch.linalg.vector_norm(whitened, dim=0)  # (B,)

    @torch.no_grad()
    def compute_ood_score(self, y_obs: torch.Tensor) -> torch.Tensor:
        return self.compute_ood_score_from_h(self.encoder(y_obs))

    @torch.no_grad()
    def sample_posterior_raw(self, y_obs: torch.Tensor, num_samples: int = 300) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(y_obs)
        ood = self.compute_ood_score_from_h(h)
        z_samp = self.flow.sample(h, num_samples=num_samples)
        return self.theta_tx.inverse(z_samp), ood

    @torch.no_grad()
    def fit_calibration(
        self,
        y_cal: torch.Tensor,
        rt_cal_true: np.ndarray,
        theta_to_rt_fn,
        num_samples: int = 300,
        target_coverage: float = 0.90,
        batch_size: int = 256,
    ) -> Dict[str, float]:
        """
        Fit Mahalanobis cal_q95 threshold and Split-Conformal per-day scale factor
        `conformal_kappa[0..83]` on held-out generalized-nuisance calibration draws.
        """
        N = y_cal.shape[0]
        rt_raw_list = []
        ood_list = []
        for start in range(0, N, batch_size):
            yb = y_cal[start : start + batch_size]
            th_s, ood_b = self.sample_posterior_raw(yb, num_samples=num_samples)
            rt_b = theta_to_rt_fn(th_s.cpu().numpy())  # (b, S, 84)
            rt_raw_list.append(rt_b)
            ood_list.append(ood_b.cpu().numpy())

        rt_raw = np.concatenate(rt_raw_list, axis=0)  # (N, S, 84)
        ood_cal = np.concatenate(ood_list, axis=0)

        q95 = float(np.quantile(ood_cal, 0.95))
        self.cal_q95.copy_(torch.tensor(q95, dtype=torch.float32, device=self.cal_q95.device))

        # Split-Conformal scale calibration in log-Rt space around posterior median
        log_s = np.log(np.clip(rt_raw, np.exp(self.log_rt_min), np.exp(self.log_rt_max)))
        log_true = np.log(np.clip(rt_cal_true, np.exp(self.log_rt_min), np.exp(self.log_rt_max)))

        med = np.median(log_s, axis=1)  # (N, 84)
        q_lo = np.quantile(log_s, 0.05, axis=1)
        q_hi = np.quantile(log_s, 0.95, axis=1)
        h_lo = np.maximum(med - q_lo, 1e-3)
        h_hi = np.maximum(q_hi - med, 1e-3)

        # Signed conformal multiplier gamma_{i,t}: true in scaled [q_lo, q_hi] iff gamma <= kappa_t
        gamma = np.maximum((med - log_true) / h_lo, (log_true - med) / h_hi)  # (N, 84)
        q_level = min(target_coverage * (1.0 + 1.0 / float(N)), 0.995)
        kappa_raw = np.quantile(gamma, q_level, axis=0)  # (84,)

        # Smooth mildly across time without blurring the right-truncated tail [70..83]
        kappa_smooth = kappa_raw.copy()
        for t in range(70):
            lo_w, hi_w = max(0, t - 2), min(70, t + 3)
            kappa_smooth[t] = float(np.mean(kappa_raw[lo_w:hi_w]))
        for t in range(70, 84):
            lo_w, hi_w = max(70, t - 1), min(84, t + 2)
            kappa_smooth[t] = float(np.mean(kappa_raw[lo_w:hi_w]))
        kappa_smooth = np.clip(kappa_smooth, 0.85, 2.50)

        self.conformal_kappa.copy_(
            torch.tensor(kappa_smooth, dtype=torch.float32, device=self.conformal_kappa.device)
        )

        # Compute raw vs calibrated coverage on calibration set for diagnostics
        raw_cov90 = float(np.mean((log_true >= q_lo) & (log_true <= q_hi)))
        raw_cov90_rec = float(np.mean((log_true[:, -14:] >= q_lo[:, -14:]) & (log_true[:, -14:] <= q_hi[:, -14:])))
        return {
            "cal_q95": q95,
            "raw_cal_cov90_full84": raw_cov90,
            "raw_cal_cov90_recent14": raw_cov90_rec,
            "kappa_mean_0_69": float(np.mean(kappa_smooth[:70])),
            "kappa_mean_70_83": float(np.mean(kappa_smooth[70:])),
        }

    def apply_conformal_to_rt(self, rt_samples: np.ndarray) -> np.ndarray:
        """Apply calibrated log-Rt conformal scale around the posterior median."""
        kappa = self.conformal_kappa.detach().cpu().numpy()[None, None, :]  # (1, 1, 84)
        log_s = np.log(np.maximum(rt_samples, 1e-6))
        med = np.median(log_s, axis=1, keepdims=True)
        log_cal = np.clip(med + kappa * (log_s - med), self.log_rt_min, self.log_rt_max)
        return np.exp(log_cal).astype(np.float32)

    @torch.no_grad()
    def sample_posterior_with_ood(
        self,
        y_obs: torch.Tensor,
        theta_to_rt_fn,
        num_samples: int = 300,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        th_s, ood = self.sample_posterior_raw(y_obs, num_samples=num_samples)
        th_np = th_s.cpu().numpy()
        rt_raw = theta_to_rt_fn(th_np)
        rt_cal = self.apply_conformal_to_rt(rt_raw)
        return th_np, rt_cal, ood.cpu().numpy()
