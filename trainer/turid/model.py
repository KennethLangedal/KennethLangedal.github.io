"""TURID: Target-Uncertainty Representations from Iterative Dynamic-programming.

Architecture:
1. `TuridSheetEncoder`:
   - 37-dim rich Maxi Yatzy sheet features (20 open-cell bits + 17 scalar context
     features covering upper deficit/required-face-ratio, roll-bank saturation per
     remaining turn, hard high-variance cell count, and bailout cell count).
   - 4-block FiLM-modulated LayerNorm-SiLU ResNet (`hidden_dim=256`, `embed_dim=128`),
     where the 17 scalar context features modulate every residual block multiplicatively.
   - Dual heads with clean separation:
       * `ev_head`: dedicated scalar EV head (`Linear(128, 1)`), trained via Exact
         Expectimax Bellman Fitted Value Iteration (never degraded by distribution loss).
       * `dist_net`: 2-layer 131-bin remaining-score distribution head trained on the
         FROZEN Stage-1A backbone via Exact 1-Turn Distributional Bellman backups.
2. `TuridNet`:
   - Summarizes ANY number of opponents (2P-5P+) into an exact Target-Uncertainty
     representation:
       * Exact integer step handling for finished opponents (fixes 5-pt bin smearing
         in close endgames like 474 vs 473).
       * Exact shifted active-opponent CDF product (`active_F`, `active_G`).
       * Exact closed-form analytical win-probability prior `P_dist`.
       * 11-point local payoff profile `E_opp(my_exp + delta)` plus explicit local
         slope and +/-60, +/-100 risk-convexity features + target quantiles.
   - Twin-Head (ensemble) zero-initialized residual win network (`head1`, `head2`)
     producing `V = sigmoid(logit(P_dist) + 0.5 * (d1 + d2))`, with exact `delta = 0`
     enforced identically at terminal sheets (`mask == FULL_MASK`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure `trainer/` is importable for shared exact `maxi_rules`
_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from maxi_rules import BONUS_TARGET, FULL_MASK, N_CELLS

BIN_STEP = 5
MAX_SCORE = 650
N_BINS = MAX_SCORE // BIN_STEP + 1  # 131 bins: 0, 5, ..., 650
SHEET_FEAT_DIM = 37
FILM_CTX_DIM = 17
TARGET_FEAT_DIM = 28

PROFILE_OFFSETS = (-150.0, -100.0, -60.0, -30.0, -15.0, 0.0, 15.0, 30.0, 60.0, 100.0, 150.0)
QUANTILE_PROBS = (0.10, 0.25, 0.50, 0.75, 0.90)
HARD_CELL_INDICES = (11, 14, 16, 17, 19)     # 5-of-a-kind, Full Straight, Castle, Tower, Maxi Yatzy
BAILOUT_CELL_INDICES = (0, 1, 6, 18)         # Ones, Twos, One Pair, Chance
LOG1P_15 = math.log1p(15.0)


def build_turid_sheet_features(
    mask: torch.Tensor,
    upper: torch.Tensor,
    extra: torch.Tensor,
) -> torch.Tensor:
    """Vectorized 37-dim sheet feature builder for arbitrary tensor shape `[*shape]`."""
    device = mask.device
    orig_shape = mask.shape
    m_flat = mask.reshape(-1).to(torch.int64)
    u_flat = upper.reshape(-1).to(torch.float32)
    e_flat = extra.reshape(-1).to(torch.float32).clamp(min=0.0)

    shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
    open_bits = (((m_flat.unsqueeze(-1) >> shifts) & 1) == 0).to(torch.float32)  # [N, 20]

    upper_open = open_bits[:, :6]
    lower_open = open_bits[:, 6:]
    open_upper_cnt = upper_open.sum(dim=-1, keepdim=True)
    open_lower_cnt = lower_open.sum(dim=-1, keepdim=True)
    total_open = open_upper_cnt + open_lower_cnt

    face_vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], device=device)
    filled_upper = 1.0 - upper_open
    par_so_far = (filled_upper * (4.0 * face_vals)).sum(dim=-1, keepdim=True)
    max_rem_upper = (upper_open * (6.0 * face_vals)).sum(dim=-1, keepdim=True)

    u_col = u_flat.unsqueeze(-1)
    u_clamped = u_col.clamp(0.0, float(BONUS_TARGET))
    u_prog = u_clamped / float(BONUS_TARGET)
    u_done = (u_clamped >= float(BONUS_TARGET)).to(torch.float32)
    u_pace = ((u_clamped - par_so_far) / float(BONUS_TARGET)).clamp(-1.5, 1.5)
    u_reach = ((u_clamped + max_rem_upper) >= float(BONUS_TARGET)).to(torch.float32)
    u_headroom = ((u_clamped + max_rem_upper - float(BONUS_TARGET)) / float(BONUS_TARGET)).clamp(-1.0, 1.0)
    u_deficit_raw = (float(BONUS_TARGET) - u_clamped).clamp(min=0.0, max=float(BONUS_TARGET))
    u_deficit = u_deficit_raw / float(BONUS_TARGET)

    # Fraction of maximum possible remaining upper score needed to hit bonus
    raw_ratio = (u_deficit_raw / max_rem_upper.clamp(min=1.0)).clamp(0.0, 1.5)
    u_req_ratio = torch.where(
        u_clamped >= float(BONUS_TARGET),
        torch.zeros_like(raw_ratio),
        torch.where(max_rem_upper <= 0.0, torch.full_like(raw_ratio, 1.5), raw_ratio),
    )

    active = (total_open > 0).to(torch.float32)
    e_eff = e_flat.unsqueeze(-1) * active
    e_lin = e_eff.clamp(max=20.0) / 10.0
    e_pos = (e_eff > 0).to(torch.float32)
    e_log = torch.log1p(e_eff.clamp(max=20.0)) / LOG1P_15
    e_per_turn = (e_eff / total_open.clamp(min=1.0)).clamp(0.0, 3.0) / 3.0
    e_useful = torch.minimum(e_eff, total_open * 2.5) / 20.0

    turns_rem = total_open / 20.0
    open_hard_cnt = open_bits[:, HARD_CELL_INDICES].sum(dim=-1, keepdim=True) / 5.0
    open_bailout_cnt = open_bits[:, BAILOUT_CELL_INDICES].sum(dim=-1, keepdim=True) / 4.0

    feats = torch.cat(
        [
            open_bits,
            u_prog,
            u_done,
            u_pace,
            u_reach,
            u_headroom,
            u_deficit,
            u_req_ratio,
            e_lin,
            e_pos,
            e_log,
            e_per_turn,
            e_useful,
            turns_rem,
            open_upper_cnt / 6.0,
            open_lower_cnt / 14.0,
            open_hard_cnt,
            open_bailout_cnt,
        ],
        dim=-1,
    )
    return feats.reshape(*orig_shape, SHEET_FEAT_DIM)


def two_hot_encode(values: torch.Tensor, n_bins: int = N_BINS, step: int = BIN_STEP) -> torch.Tensor:
    v = values.to(torch.float32).clamp(0.0, float((n_bins - 1) * step)) / float(step)
    lo = torch.floor(v).to(torch.int64).clamp(0, n_bins - 1)
    hi = (lo + 1).clamp(0, n_bins - 1)
    frac = v - lo.to(torch.float32)
    out = torch.zeros(*values.shape, n_bins, device=values.device, dtype=torch.float32)
    out.scatter_add_(-1, lo.unsqueeze(-1), (1.0 - frac).unsqueeze(-1))
    out.scatter_add_(-1, hi.unsqueeze(-1), frac.unsqueeze(-1))
    return out


def shift_distribution(
    probs: torch.Tensor,
    shift_points: torch.Tensor,
    step: int = BIN_STEP,
) -> torch.Tensor:
    """Shift a remaining-score PMF `probs[..., N_BINS]` right by `shift_points[...]`."""
    orig_shape = probs.shape[:-1]
    n_bins = probs.shape[-1]
    p_flat = probs.reshape(-1, n_bins)
    s_flat = shift_points.reshape(-1).to(torch.float32).clamp(0.0, float((n_bins - 1) * step)) / float(step)

    lo = torch.floor(s_flat).to(torch.int64)
    frac = (s_flat - lo.to(torch.float32)).unsqueeze(-1)
    idx = torch.arange(n_bins, device=probs.device, dtype=torch.int64).unsqueeze(0)
    dst_lo = (idx + lo.unsqueeze(-1)).clamp(0, n_bins - 1)
    dst_hi = (dst_lo + 1).clamp(0, n_bins - 1)

    out = torch.zeros_like(p_flat)
    out.scatter_add_(-1, dst_lo, p_flat * (1.0 - frac))
    out.scatter_add_(-1, dst_hi, p_flat * frac)
    return out.reshape(*orig_shape, n_bins)


class FiLMResBlock(nn.Module):
    """Residual block modulated multiplicatively by scalar sheet context via FiLM."""

    def __init__(self, dim: int, ctx_dim: int = FILM_CTX_DIM) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.film = nn.Linear(ctx_dim, 2 * dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(x)))
        gamma, beta = self.film(ctx).chunk(2, dim=-1)
        h = h * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        h = self.ln2(self.fc2(h))
        return F.silu(x + h)


class TuridSheetEncoder(nn.Module):
    """Dual-head FiLM-ResNet afterstate encoder (clean scalar EV + calibrated 131-bin dist)."""

    def __init__(
        self,
        hidden_dim: int = 256,
        embed_dim: int = 128,
        n_blocks: int = 4,
        dist_hidden: int = 192,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.n_blocks = n_blocks
        self.dist_hidden = dist_hidden

        self.in_proj = nn.Linear(SHEET_FEAT_DIM, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([FiLMResBlock(hidden_dim, FILM_CTX_DIM) for _ in range(n_blocks)])

        self.embed_head = nn.Linear(hidden_dim, embed_dim)
        self.ev_head = nn.Linear(embed_dim, 1)

        # Separate distributional branch trained with backbone frozen so EV never degrades
        self.dist_fc1 = nn.Linear(hidden_dim, dist_hidden)
        self.dist_ln1 = nn.LayerNorm(dist_hidden)
        self.dist_out = nn.Linear(dist_hidden, N_BINS)

        self.register_buffer(
            "atoms",
            torch.arange(N_BINS, dtype=torch.float32) * float(BIN_STEP),
            persistent=False,
        )

    def encode_trunk(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
    ) -> torch.Tensor:
        feats = build_turid_sheet_features(mask, upper, extra)
        ctx = feats[..., 20:]  # [..., 17]
        h = F.silu(self.in_ln(self.in_proj(feats)))
        for block in self.blocks:
            h = block(h, ctx)
        return h

    def forward_ev(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast EV-only forward pass returning `(embed, ev)` with exact `ev=0` at `FULL_MASK`."""
        h = self.encode_trunk(mask, upper, extra)
        embed = F.silu(self.embed_head(h))
        ev = self.ev_head(embed).squeeze(-1)
        is_term = (mask == FULL_MASK)
        ev = torch.where(is_term, torch.zeros_like(ev), ev)
        return embed, ev

    def forward_dist_from_trunk(self, h: torch.Tensor) -> torch.Tensor:
        dh = F.silu(self.dist_ln1(self.dist_fc1(h)))
        return self.dist_out(dh)

    def forward(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass returning `(embed, dist_logits, ev)` using the sharp `ev_head`."""
        h = self.encode_trunk(mask, upper, extra)
        embed = F.silu(self.embed_head(h))
        ev = self.ev_head(embed).squeeze(-1)
        logits = self.forward_dist_from_trunk(h)
        is_term = (mask == FULL_MASK)
        ev = torch.where(is_term, torch.zeros_like(ev), ev)
        return embed, logits, ev

    def remaining_probs(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(embed, probs, ev)` with exact point-mass at bin 0 and `ev=0` for terminal sheets."""
        embed, logits, ev = self.forward(mask, upper, extra)
        probs = F.softmax(logits, dim=-1)
        is_term = (mask == FULL_MASK)
        if is_term.any():
            zero_dist = torch.zeros_like(probs)
            zero_dist[..., 0] = 1.0
            probs = torch.where(is_term.unsqueeze(-1), zero_dist, probs)
        return embed, probs, ev


def eval_equity_at_scores(
    scores: torch.Tensor,         # [N, L] float32 candidate total scores
    active_f: torch.Tensor,       # [N, N_BINS] strict CDF product of active opponents
    active_g: torch.Tensor,       # [N, N_BINS] inclusive CDF product of active opponents
    fin_max: torch.Tensor,        # [N] float32 max finished opponent score (-1 if none)
    fin_max_cnt: torch.Tensor,    # [N] float32 count of finished opponents at fin_max (0 if none)
) -> torch.Tensor:
    """Exact combined equity `E_opp(score)` with integer-exact finished-opponent step handling."""
    N, L = scores.shape
    device = scores.device

    # Linear interpolation of active-opponent F and G on [0, 650] with exact boundary clamping
    pos = scores / float(BIN_STEP)
    lo = torch.floor(pos).to(torch.int64)
    frac = pos - lo.to(torch.float32)

    lo_c = lo.clamp(0, N_BINS - 1)
    hi_c = (lo + 1).clamp(0, N_BINS - 1)
    row_idx = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(-1).expand(-1, L)

    f_val = (1.0 - frac) * active_f[row_idx, lo_c] + frac * active_f[row_idx, hi_c]
    g_val = (1.0 - frac) * active_g[row_idx, lo_c] + frac * active_g[row_idx, hi_c]

    below_0 = scores < 0.0
    above_max = scores >= float(MAX_SCORE)
    f_val = torch.where(below_0, torch.zeros_like(f_val), torch.where(above_max, torch.ones_like(f_val), f_val))
    g_val = torch.where(below_0, torch.zeros_like(g_val), torch.where(above_max, torch.ones_like(g_val), g_val))

    eq_active = 0.5 * (f_val + g_val)

    # Combine with exact integer finished-opponent step function when fin_max >= 0
    fm = fin_max.unsqueeze(-1)
    fc = fin_max_cnt.unsqueeze(-1)
    has_fin = fm >= 0.0

    # Strict loss if score < fin_max - 0.5; tie band if |score - fin_max| <= 0.5; beat finished if > fin_max + 0.5
    lt_fin = scores < (fm - 0.5)
    tie_fin = (~lt_fin) & (scores <= (fm + 0.5))

    tie_eq = f_val / (1.0 + fc) + (g_val - f_val).clamp(min=0.0) / (2.0 + fc)
    eq_with_fin = torch.where(lt_fin, torch.zeros_like(eq_active), torch.where(tie_fin, tie_eq, eq_active))
    return torch.where(has_fin, eq_with_fin, eq_active).clamp(0.0, 1.0)


class ResidualWinMLP(nn.Module):
    """Single zero-initialized residual logit head for Twin-Head Double-Q evaluation."""

    def __init__(self, in_dim: int, res_dim: int = 160) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, res_dim)
        self.ln1 = nn.LayerNorm(res_dim)
        self.fc2 = nn.Linear(res_dim, res_dim)
        self.ln2 = nn.LayerNorm(res_dim)
        self.out = nn.Linear(res_dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(x)))
        h = F.silu(self.ln2(self.fc2(h)))
        return self.out(h).squeeze(-1).clamp(-6.0, 6.0)


class TuridNet(nn.Module):
    """TURID: Target-Uncertainty Twin-Head Residual Win-Probability Network (2-5+ players)."""

    def __init__(
        self,
        hidden_dim: int = 256,
        embed_dim: int = 128,
        n_blocks: int = 4,
        dist_hidden: int = 192,
        res_dim: int = 160,
    ) -> None:
        super().__init__()
        self.encoder = TuridSheetEncoder(
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            n_blocks=n_blocks,
            dist_hidden=dist_hidden,
        )
        self.embed_dim = embed_dim
        self.res_dim = res_dim
        in_dim = embed_dim + TARGET_FEAT_DIM
        self.head1 = ResidualWinMLP(in_dim, res_dim)
        self.head2 = ResidualWinMLP(in_dim, res_dim)

        self.register_buffer(
            "profile_offsets",
            torch.tensor(PROFILE_OFFSETS, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "quantile_probs",
            torch.tensor(QUANTILE_PROBS, dtype=torch.float32),
            persistent=False,
        )

    @torch.no_grad()
    def encode_opponents(
        self,
        opp_mask: torch.Tensor,     # [B, K_max] int32
        opp_upper: torch.Tensor,    # [B, K_max] int32
        opp_extra: torch.Tensor,    # [B, K_max] int32
        opp_score: torch.Tensor,    # [B, K_max] int32 (banked score + bonus)
        opp_valid: torch.Tensor,    # [B, K_max] bool
    ) -> dict[str, torch.Tensor]:
        """Summarize any number of opponents into exact Target-Uncertainty context ONCE per turn."""
        B, K = opp_mask.shape
        device = opp_mask.device
        atoms = self.encoder.atoms

        _, opp_rem_probs, opp_ev = self.encoder.remaining_probs(opp_mask, opp_upper, opp_extra)
        is_fin = (opp_mask == FULL_MASK)
        opp_dist_ev = (opp_rem_probs * atoms.view(1, 1, -1)).sum(dim=-1)
        align_shift = torch.where(is_fin, torch.zeros_like(opp_ev), (opp_ev - opp_dist_ev).clamp(-25.0, 25.0))
        opp_final_probs = shift_distribution(opp_rem_probs, opp_score.to(torch.float32) + align_shift)  # [B, K, N_BINS]

        active_valid = opp_valid & (~is_fin)
        fin_valid = opp_valid & is_fin

        g_cdf = torch.cumsum(opp_final_probs, dim=-1).clamp(0.0, 1.0)
        f_cdf = F.pad(g_cdf[..., :-1], (1, 0), value=0.0)

        act_3d = active_valid.unsqueeze(-1)
        active_f = torch.where(act_3d, f_cdf, torch.ones_like(f_cdf)).prod(dim=1)  # [B, N_BINS]
        active_g = torch.where(act_3d, g_cdf, torch.ones_like(g_cdf)).prod(dim=1)  # [B, N_BINS]

        fin_scores = torch.where(fin_valid, opp_score.to(torch.float32), torch.full_like(opp_score, -1.0, dtype=torch.float32))
        fin_max = fin_scores.max(dim=1).values  # [B], -1.0 if none
        fin_max_cnt = (fin_valid & (opp_score.to(torch.float32) == fin_max.unsqueeze(1))).sum(dim=1).to(torch.float32)
        has_active = active_valid.any(dim=1)

        # Combined inclusive CDF of M = max_j S_j on 5-pt bin grid for mean, std, and quantiles
        ge_fin = atoms.unsqueeze(0) >= (fin_max.unsqueeze(1) - 1e-4)
        g_m = torch.where(fin_max.unsqueeze(1) >= 0.0, active_g * ge_fin.to(torch.float32), active_g)
        g_m[:, -1] = 1.0
        g_prev = F.pad(g_m[:, :-1], (1, 0), value=0.0)
        p_m = (g_m - g_prev).clamp(min=0.0)
        p_m = p_m / p_m.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        mu_m = (p_m * atoms.unsqueeze(0)).sum(dim=-1)
        var_m = (p_m * (atoms.unsqueeze(0) - mu_m.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
        std_m = torch.sqrt(var_m + 1e-4)

        # Quantiles Q_10, Q_25, Q_50, Q_75, Q_90 of M via searchsorted on g_m
        qp = self.quantile_probs.unsqueeze(0).expand(B, -1)  # [B, 5]
        q_idx = torch.searchsorted(g_m.contiguous(), qp.contiguous()).clamp(0, N_BINS - 1)
        q_vals = q_idx.to(torch.float32) * float(BIN_STEP)

        # When all opponents are finished, use exact integer fin_max with std=0
        all_fin = (~has_active) & (fin_max >= 0.0)
        mu_m = torch.where(all_fin, fin_max, mu_m)
        std_m = torch.where(all_fin, torch.zeros_like(std_m), std_m)
        q_vals = torch.where(all_fin.unsqueeze(-1), fin_max.unsqueeze(-1).expand(-1, 5), q_vals)

        shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
        opp_open = (((opp_mask.to(torch.int64).unsqueeze(-1) >> shifts) & 1) == 0).sum(dim=-1).to(torch.float32)
        v_f = opp_valid.to(torch.float32)
        n_opps = v_f.sum(dim=1).clamp(min=1.0)
        mean_opp_open = (opp_open * v_f).sum(dim=1) / n_opps
        max_opp_open = torch.where(opp_valid, opp_open, torch.zeros_like(opp_open)).max(dim=1).values

        return {
            "active_f": active_f,            # [B, N_BINS]
            "active_g": active_g,            # [B, N_BINS]
            "fin_max": fin_max,              # [B]
            "fin_max_cnt": fin_max_cnt,      # [B]
            "mu_m": mu_m,                    # [B]
            "std_m": std_m,                  # [B]
            "q_vals": q_vals,                # [B, 5]
            "mean_opp_open": mean_opp_open,  # [B]
            "max_opp_open": max_opp_open,    # [B]
            "n_opps": n_opps,                # [B]
        }

    def extract_res_features(
        self,
        my_embed: torch.Tensor,      # [N, embed_dim]
        my_rem_probs: torch.Tensor,  # [N, N_BINS]
        my_ev: torch.Tensor,         # [N]
        my_mask: torch.Tensor,       # [N] int32
        my_score: torch.Tensor,      # [N] int32
        game_idx: torch.Tensor,      # [N] int64
        opp_ctx: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(res_in[N, E+28], p_dist[N], my_open[N], is_term[N])` cleanly."""
        device = my_mask.device
        atoms = self.encoder.atoms

        af = opp_ctx["active_f"][game_idx]
        ag = opp_ctx["active_g"][game_idx]
        fm = opp_ctx["fin_max"][game_idx]
        fc = opp_ctx["fin_max_cnt"][game_idx]

        score_f = my_score.to(torch.float32)
        is_term = (my_mask == FULL_MASK)
        dist_ev = (my_rem_probs * atoms.unsqueeze(0)).sum(dim=-1)
        align_shift = torch.where(is_term, torch.zeros_like(my_ev), (my_ev - dist_ev).clamp(-25.0, 25.0))
        eff_score = score_f + align_shift
        grid_scores = eff_score.unsqueeze(-1) + atoms.unsqueeze(0)
        eq_grid = eval_equity_at_scores(grid_scores, af, ag, fm, fc)
        p_dist = (my_rem_probs * eq_grid).sum(dim=-1).clamp(0.0, 1.0)

        my_exp = score_f + my_ev
        prof_scores = my_exp.unsqueeze(-1) + self.profile_offsets.unsqueeze(0)
        prof_u = eval_equity_at_scores(prof_scores, af, ag, fm, fc)

        slope_30 = prof_u[:, 7] - prof_u[:, 3]
        curv_60 = prof_u[:, 8] + prof_u[:, 2] - 2.0 * prof_u[:, 5]
        curv_100 = prof_u[:, 9] + prof_u[:, 1] - 2.0 * prof_u[:, 5]

        my_var = (my_rem_probs * (atoms.unsqueeze(0) - dist_ev.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
        my_std = torch.sqrt(my_var + 1e-4)

        shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
        my_open = (((my_mask.to(torch.int64).unsqueeze(-1) >> shifts) & 1) == 0).sum(dim=-1).to(torch.float32)

        p_clamped = p_dist.clamp(1e-5, 1.0 - 1e-5)
        logit_prior = torch.logit(p_clamped)

        q_gaps = ((my_exp.unsqueeze(-1) - opp_ctx["q_vals"][game_idx]) / 100.0).clamp(-4.0, 4.0)
        mu_gap = ((my_exp - opp_ctx["mu_m"][game_idx]) / 100.0).clamp(-4.0, 4.0)

        target_feats = torch.cat(
            [
                (logit_prior.clamp(-8.0, 8.0) / 4.0).unsqueeze(-1),
                p_dist.unsqueeze(-1),
                prof_u,
                slope_30.unsqueeze(-1),
                curv_60.unsqueeze(-1),
                curv_100.unsqueeze(-1),
                q_gaps,
                mu_gap.unsqueeze(-1),
                (my_std / 100.0).unsqueeze(-1),
                (opp_ctx["std_m"][game_idx] / 100.0).unsqueeze(-1),
                (my_open / 20.0).unsqueeze(-1),
                (opp_ctx["max_opp_open"][game_idx] / 20.0).unsqueeze(-1),
                ((my_open - opp_ctx["mean_opp_open"][game_idx]) / 20.0).unsqueeze(-1),
                ((opp_ctx["n_opps"][game_idx] - 1.0) / 3.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        res_in = torch.cat([my_embed, target_feats], dim=-1)
        is_term = (my_mask == FULL_MASK)
        return res_in, p_dist, my_open, is_term

    def forward_heads_from_features(
        self,
        res_in: torch.Tensor,
        p_dist: torch.Tensor,
        is_term: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast Twin-Head forward directly from precomputed `(res_in, p_dist, is_term)`."""
        d1 = self.head1(res_in)
        d2 = self.head2(res_in)
        d1 = torch.where(is_term, torch.zeros_like(d1), d1)
        d2 = torch.where(is_term, torch.zeros_like(d2), d2)

        logit_prior = torch.logit(p_dist.clamp(1e-5, 1.0 - 1e-5))
        w1 = torch.where(is_term, p_dist, torch.sigmoid(logit_prior + d1))
        w2 = torch.where(is_term, p_dist, torch.sigmoid(logit_prior + d2))
        w_avg = torch.where(is_term, p_dist, torch.sigmoid(logit_prior + 0.5 * (d1 + d2)))
        return w_avg, w1, w2, d1, d2

    def evaluate_from_encoded_self(
        self,
        my_embed: torch.Tensor,      # [N, embed_dim]
        my_rem_probs: torch.Tensor,  # [N, N_BINS]
        my_ev: torch.Tensor,         # [N]
        my_mask: torch.Tensor,       # [N] int32
        my_score: torch.Tensor,      # [N] int32
        game_idx: torch.Tensor,      # [N] int64
        opp_ctx: dict[str, torch.Tensor],
        use_residual: bool = True,
        return_both_heads: bool = False,
    ):
        """Evaluate candidate self afterstates given precomputed self encoding & opponent context."""
        if not use_residual:
            atoms = self.encoder.atoms
            af = opp_ctx["active_f"][game_idx]
            ag = opp_ctx["active_g"][game_idx]
            fm = opp_ctx["fin_max"][game_idx]
            fc = opp_ctx["fin_max_cnt"][game_idx]
            is_term = (my_mask == FULL_MASK)
            dist_ev = (my_rem_probs * atoms.unsqueeze(0)).sum(dim=-1)
            align_shift = torch.where(is_term, torch.zeros_like(my_ev), (my_ev - dist_ev).clamp(-25.0, 25.0))
            eff_score = my_score.to(torch.float32) + align_shift
            grid_scores = eff_score.unsqueeze(-1) + atoms.unsqueeze(0)
            eq_grid = eval_equity_at_scores(grid_scores, af, ag, fm, fc)
            p_dist = (my_rem_probs * eq_grid).sum(dim=-1).clamp(0.0, 1.0)
            if return_both_heads:
                return p_dist, p_dist, p_dist, torch.zeros_like(p_dist), torch.zeros_like(p_dist)
            return p_dist, p_dist

        res_in, p_dist, _, is_term = self.extract_res_features(
            my_embed, my_rem_probs, my_ev, my_mask, my_score, game_idx, opp_ctx
        )
        w_avg, w1, w2, d1, d2 = self.forward_heads_from_features(res_in, p_dist, is_term)
        if return_both_heads:
            return w_avg, w1, w2, d1, d2
        return w_avg, p_dist

    def evaluate_self_afterstates(
        self,
        my_mask: torch.Tensor,
        my_upper: torch.Tensor,
        my_extra: torch.Tensor,
        my_score: torch.Tensor,
        game_idx: torch.Tensor,
        opp_ctx: dict[str, torch.Tensor],
        use_residual: bool = True,
        return_both_heads: bool = False,
    ):
        with torch.no_grad():
            my_embed, my_rem_probs, my_ev = self.encoder.remaining_probs(my_mask, my_upper, my_extra)
        return self.evaluate_from_encoded_self(
            my_embed, my_rem_probs, my_ev, my_mask, my_score, game_idx, opp_ctx,
            use_residual=use_residual, return_both_heads=return_both_heads,
        )
