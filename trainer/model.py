"""Option B+ Neural Architecture for 6-dice Maxi Yatzy (2-5 players).

Components:
1. `SheetEncoder`: Shared residual MLP mapping a single player's afterstate
   `(mask, upper, extra)` -> `(embed[D], rem_dist_logits[N_BINS])`.
   - `rem_dist` covers remaining score 0..650 in 5-point bins (131 atoms).
   - Expected remaining score is the exact expectation `sum(z * softmax(logits))`.
2. `MaxiWinNet`: Two-Tower + Residual AlphaZero Win-Probability Solver for 2-5 players:
   - Runs `SheetEncoder` once per opponent to obtain opponent embeddings and
     final-score distributions, then builds the exact combined opponent equity
     curve `E_opp[0..130]` (probability of beating/tying max opponent score).
   - Evaluates candidate self afterstates in a single batch, computes the
     exact closed-form distributional win-probability prior `P_dist(win)`, and
     applies a zero-initialized residual multiplayer win head `Delta_theta`
     using permutation-invariant DeepSets/Attention pooling over opponents:
         V(s_me', {s_opp}) = sigmoid(logit(P_dist) + Delta_theta(...))
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from maxi_rules import BONUS_TARGET, N_CELLS

BIN_STEP = 5
MAX_SCORE = 650
N_BINS = MAX_SCORE // BIN_STEP + 1  # 131 bins: 0, 5, 10, ..., 650
MAX_BANK_ENCODE = 12

# Input feature dimension for a single player's afterstate:
# - 20 open-cell bits (1.0 if OPEN, 0.0 if FILLED)
# - 1 upper progress: min(upper, 84) / 84.0
# - 1 upper bonus achieved flag: 1.0 if upper >= 84 else 0.0
# - 1 upper pace diff: (upper - expected_upper_for_filled_upper_cells) / 84.0
# - 1 upper still reachable flag: 1.0 if upper + max_possible_remaining_upper >= 84 else 0.0
# - 1 upper remaining headroom: (upper + max_possible_remaining_upper - 84) / 84.0 (clamped -1..1)
# - 1 banked rolls scaled: min(extra, 20) / 10.0
# - 1 banked rolls > 0 flag
# - 1 banked rolls capped quadratic / saturation: log1p(extra) / log1p(15)
# - 1 turns remaining: open_count / 20.0
# - 1 upper open count: open_upper_count / 6.0
# - 1 lower open count: open_lower_count / 14.0
SHEET_FEAT_DIM = 31


def build_sheet_features(
    mask: torch.Tensor,
    upper: torch.Tensor,
    extra: torch.Tensor,
) -> torch.Tensor:
    """Vectorized feature construction for any tensor shape `[*shape]`.

    Args:
        mask: int32/int64 bitmask of filled cells (`bit c == 1` means filled).
        upper: int32/float upper section sum (raw or clamped to 84).
        extra: int32/float banked rolls carried into the next turn.

    Returns:
        float32 tensor of shape `[*shape, SHEET_FEAT_DIM]`.
    """
    device = mask.device
    orig_shape = mask.shape
    m_flat = mask.reshape(-1).to(torch.int64)
    u_flat = upper.reshape(-1).to(torch.float32)
    e_flat = extra.reshape(-1).to(torch.float32).clamp(min=0.0)

    shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
    # 1.0 if cell is OPEN, 0.0 if FILLED
    open_bits = (((m_flat.unsqueeze(-1) >> shifts) & 1) == 0).to(torch.float32)  # [N, 20]

    upper_open = open_bits[:, :6]
    lower_open = open_bits[:, 6:]
    open_upper_cnt = upper_open.sum(dim=-1, keepdim=True)
    open_lower_cnt = lower_open.sum(dim=-1, keepdim=True)
    turns_rem = (open_upper_cnt + open_lower_cnt) / 20.0

    # Par upper pace for Maxi Yatzy is 4 dice per upper face: 4, 8, 12, 16, 20, 24 (sum = 84)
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

    # Terminal states (no open cells) have zero useful banked rolls
    active = (open_upper_cnt + open_lower_cnt > 0).to(torch.float32)
    e_eff = e_flat.unsqueeze(-1) * active
    e_lin = e_eff.clamp(max=20.0) / 10.0
    e_pos = (e_eff > 0).to(torch.float32)
    e_log = torch.log1p(e_eff.clamp(max=20.0)) / torch.log1p(torch.tensor(15.0, device=device))

    feats = torch.cat(
        [
            open_bits,
            u_prog,
            u_done,
            u_pace,
            u_reach,
            u_headroom,
            e_lin,
            e_pos,
            e_log,
            turns_rem,
            open_upper_cnt / 6.0,
            open_lower_cnt / 14.0,
        ],
        dim=-1,
    )
    return feats.reshape(*orig_shape, SHEET_FEAT_DIM)


def two_hot_encode(values: torch.Tensor, n_bins: int = N_BINS, step: int = BIN_STEP) -> torch.Tensor:
    """Project continuous/integer scores in `[0, (n_bins-1)*step]` to exact two-hot distribution."""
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
    """Shift a remaining-score distribution `probs[..., N_BINS]` right by `shift_points[...]`."""
    orig_shape = probs.shape[:-1]
    n_bins = probs.shape[-1]
    p_flat = probs.reshape(-1, n_bins)
    s_flat = shift_points.reshape(-1).to(torch.float32).clamp(0.0, float((n_bins - 1) * step)) / float(step)

    lo = torch.floor(s_flat).to(torch.int64)  # [N]
    frac = (s_flat - lo.to(torch.float32)).unsqueeze(-1)  # [N, 1]

    idx = torch.arange(n_bins, device=probs.device, dtype=torch.int64).unsqueeze(0)  # [1, B]
    dst_lo = (idx + lo.unsqueeze(-1)).clamp(0, n_bins - 1)
    dst_hi = (dst_lo + 1).clamp(0, n_bins - 1)

    out = torch.zeros_like(p_flat)
    out.scatter_add_(-1, dst_lo, p_flat * (1.0 - frac))
    out.scatter_add_(-1, dst_hi, p_flat * frac)
    return out.reshape(*orig_shape, n_bins)


class ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(x)))
        h = self.ln2(self.fc2(h))
        return F.silu(x + h)


class SheetEncoder(nn.Module):
    """Single-player afterstate encoder predicting embedding + remaining score distribution."""

    def __init__(self, hidden_dim: int = 192, embed_dim: int = 96, n_blocks: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.in_proj = nn.Linear(SHEET_FEAT_DIM, hidden_dim)
        self.in_ln = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim) for _ in range(n_blocks)])
        self.embed_head = nn.Linear(hidden_dim, embed_dim)
        self.dist_head = nn.Linear(hidden_dim, N_BINS)
        self.register_buffer(
            "atoms",
            torch.arange(N_BINS, dtype=torch.float32) * float(BIN_STEP),
            persistent=False,
        )

    def forward(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(embed, logits, ev)` where `ev` is exact expected remaining score (0 if terminal)."""
        feats = build_sheet_features(mask, upper, extra)
        h = F.silu(self.in_ln(self.in_proj(feats)))
        for block in self.blocks:
            h = block(h)
        embed = F.silu(self.embed_head(h))
        logits = self.dist_head(h)

        probs = F.softmax(logits, dim=-1)
        ev = (probs * self.atoms).sum(dim=-1)

        # Terminal sheets (`mask == FULL_MASK`) have 0 remaining score identically
        is_terminal = (mask == ((1 << N_CELLS) - 1))
        ev = torch.where(is_terminal, torch.zeros_like(ev), ev)
        return embed, logits, ev

    def remaining_probs(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(embed, probs, ev)` with exact point-mass at bin 0 for terminal sheets."""
        embed, logits, ev = self.forward(mask, upper, extra)
        probs = F.softmax(logits, dim=-1)
        is_terminal = (mask == ((1 << N_CELLS) - 1))
        if is_terminal.any():
            zero_dist = torch.zeros_like(probs)
            zero_dist[..., 0] = 1.0
            probs = torch.where(is_terminal.unsqueeze(-1), zero_dist, probs)
        return embed, probs, ev


class MaxiWinNet(nn.Module):
    """Two-Tower + Residual AlphaZero Win-Probability Network for 2-5 players."""

    def __init__(
        self,
        hidden_dim: int = 192,
        embed_dim: int = 96,
        n_blocks: int = 3,
        opp_dim: int = 96,
        res_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = SheetEncoder(hidden_dim=hidden_dim, embed_dim=embed_dim, n_blocks=n_blocks)
        self.embed_dim = embed_dim
        self.opp_dim = opp_dim

        # Per-opponent encoder combining opponent sheet embedding + score/expected total
        # Inputs: opp_embed[embed_dim] + [opp_score/500, opp_exp_total/500, opp_turns_rem/20, opp_std/100]
        self.opp_phi = nn.Sequential(
            nn.Linear(embed_dim + 4, opp_dim),
            nn.LayerNorm(opp_dim),
            nn.SiLU(),
            nn.Linear(opp_dim, opp_dim),
            nn.LayerNorm(opp_dim),
            nn.SiLU(),
        )

        # Residual multiplayer win-probability head:
        # Inputs:
        # - self_embed [embed_dim]
        # - opp_mean_pool [opp_dim]
        # - opp_max_pool [opp_dim]
        # - scalar context [9]:
        #     logit(P_dist), P_dist,
        #     (my_exp - max_opp_exp)/100, (my_score - max_opp_score)/100,
        #     my_std/100, max_opp_std/100,
        #     (n_opps - 1)/3, my_turns_rem/20, (my_turns_rem - mean_opp_turns_rem)/20
        in_res = embed_dim + 2 * opp_dim + 9
        self.res_net = nn.Sequential(
            nn.Linear(in_res, res_dim),
            nn.LayerNorm(res_dim),
            nn.SiLU(),
            nn.Linear(res_dim, res_dim),
            nn.LayerNorm(res_dim),
            nn.SiLU(),
        )
        self.res_out = nn.Linear(res_dim, 1)
        # Zero-init final residual layer so Step 0 equals exact Stage-1 analytical win prob!
        nn.init.zeros_(self.res_out.weight)
        nn.init.zeros_(self.res_out.bias)

    def encode_opponents(
        self,
        opp_mask: torch.Tensor,     # [B, K_max] int32
        opp_upper: torch.Tensor,    # [B, K_max] int32
        opp_extra: torch.Tensor,    # [B, K_max] int32
        opp_score: torch.Tensor,    # [B, K_max] int32 (banked score + bonus)
        opp_valid: torch.Tensor,    # [B, K_max] bool (True for active opponent seats)
    ) -> dict[str, torch.Tensor]:
        """Run Opponent Tower ONCE per turn for a batch of B games."""
        B, K = opp_mask.shape
        device = opp_mask.device

        opp_embed, opp_rem_probs, opp_ev = self.encoder.remaining_probs(opp_mask, opp_upper, opp_extra)
        # Shift each opponent's remaining distribution by their banked score -> final score PMF
        opp_final_probs = shift_distribution(opp_rem_probs, opp_score)  # [B, K, N_BINS]

        # Strict CDF F(b) = P(S < 5*b) and inclusive CDF G(b) = P(S <= 5*b)
        g_cdf = torch.cumsum(opp_final_probs, dim=-1).clamp(0.0, 1.0)
        f_cdf = F.pad(g_cdf[..., :-1], (1, 0), value=0.0)

        # Masked opponents contribute multiplicative identity (1.0) to product of CDFs
        valid_3d = opp_valid.unsqueeze(-1)
        f_masked = torch.where(valid_3d, f_cdf, torch.ones_like(f_cdf))
        g_masked = torch.where(valid_3d, g_cdf, torch.ones_like(g_cdf))

        prod_f = f_masked.prod(dim=1)  # [B, N_BINS]
        prod_g = g_masked.prod(dim=1)  # [B, N_BINS]
        # Equity curve E_opp[b] = P(beat all) + 0.5 * P(tie for 1st)
        opp_equity = 0.5 * (prod_f + prod_g)  # [B, N_BINS]

        # Opponent statistics for the residual head
        atoms = self.encoder.atoms
        opp_exp_total = opp_score.to(torch.float32) + opp_ev  # [B, K]
        opp_var = (opp_rem_probs * (atoms - opp_ev.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
        opp_std = torch.sqrt(opp_var + 1e-4)

        shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
        opp_open = (((opp_mask.to(torch.int64).unsqueeze(-1) >> shifts) & 1) == 0).sum(dim=-1).to(torch.float32)

        opp_in = torch.cat(
            [
                opp_embed,
                (opp_score.to(torch.float32) / 500.0).unsqueeze(-1),
                (opp_exp_total / 500.0).unsqueeze(-1),
                (opp_open / 20.0).unsqueeze(-1),
                (opp_std / 100.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        opp_h = self.opp_phi(opp_in)  # [B, K, opp_dim]

        v_f = opp_valid.to(torch.float32).unsqueeze(-1)
        n_opps = v_f.sum(dim=1).clamp(min=1.0)  # [B, 1]
        opp_mean_pool = (opp_h * v_f).sum(dim=1) / n_opps
        opp_max_pool = torch.where(valid_3d, opp_h, torch.full_like(opp_h, -1e9)).max(dim=1).values

        neg_inf = torch.full_like(opp_exp_total, -1e9)
        max_opp_exp = torch.where(opp_valid, opp_exp_total, neg_inf).max(dim=1).values
        max_opp_score = torch.where(opp_valid, opp_score.to(torch.float32), neg_inf).max(dim=1).values
        max_opp_std = torch.where(opp_valid, opp_std, torch.zeros_like(opp_std)).max(dim=1).values
        mean_opp_turns = (opp_open * opp_valid.to(torch.float32)).sum(dim=1) / n_opps.squeeze(-1)

        return {
            "opp_equity": opp_equity,          # [B, N_BINS]
            "opp_mean_pool": opp_mean_pool,    # [B, opp_dim]
            "opp_max_pool": opp_max_pool,      # [B, opp_dim]
            "max_opp_exp": max_opp_exp,        # [B]
            "max_opp_score": max_opp_score,    # [B]
            "max_opp_std": max_opp_std,        # [B]
            "mean_opp_turns": mean_opp_turns,  # [B]
            "n_opps": n_opps.squeeze(-1),      # [B]
        }

    def evaluate_self_afterstates(
        self,
        my_mask: torch.Tensor,     # [N] int32
        my_upper: torch.Tensor,    # [N] int32
        my_extra: torch.Tensor,    # [N] int32
        my_score: torch.Tensor,    # [N] int32 (banked score + bonus after scoring)
        game_idx: torch.Tensor,    # [N] int64 index into opp_ctx batch [0..B-1]
        opp_ctx: dict[str, torch.Tensor],
        use_residual: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate flat batch of `N` candidate self afterstates against precomputed `opp_ctx`.

        Returns:
            `(win_prob[N], p_dist[N])` — final residual win probability and analytical prior.
        """
        device = my_mask.device
        my_embed, my_rem_probs, my_ev = self.encoder.remaining_probs(my_mask, my_upper, my_extra)

        # Analytical win probability via shifted dot-product against opponent equity curve
        # Pad equity curve on the right with 1.0 (scores > 650 beat everything)
        opp_eq = opp_ctx["opp_equity"]  # [B, N_BINS]
        opp_eq_pad = F.pad(opp_eq, (0, N_BINS + 1), value=1.0)  # [B, 2*N_BINS + 1]

        s_pos = my_score.to(torch.float32).clamp(0.0, float(MAX_SCORE)) / float(BIN_STEP)
        lo = torch.floor(s_pos).to(torch.int64)  # [N]
        frac = (s_pos - lo.to(torch.float32)).unsqueeze(-1)  # [N, 1]

        bin_idx = torch.arange(N_BINS, device=device, dtype=torch.int64).unsqueeze(0)  # [1, N_BINS]
        g_lo = lo.unsqueeze(-1) + bin_idx
        g_hi = g_lo + 1
        row_idx = game_idx.unsqueeze(-1).expand(-1, N_BINS)

        eq_lo = opp_eq_pad[row_idx, g_lo]
        eq_hi = opp_eq_pad[row_idx, g_hi]
        eq_shifted = (1.0 - frac) * eq_lo + frac * eq_hi
        p_dist = (my_rem_probs * eq_shifted).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)

        if not use_residual:
            return p_dist, p_dist

        # Residual AlphaZero Win Head
        atoms = self.encoder.atoms
        my_exp = my_score.to(torch.float32) + my_ev
        my_var = (my_rem_probs * (atoms - my_ev.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
        my_std = torch.sqrt(my_var + 1e-4)

        shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
        my_open = (((my_mask.to(torch.int64).unsqueeze(-1) >> shifts) & 1) == 0).sum(dim=-1).to(torch.float32)

        logit_prior = torch.logit(p_dist)
        ctx_scalars = torch.stack(
            [
                logit_prior.clamp(-8.0, 8.0) / 4.0,
                p_dist,
                ((my_exp - opp_ctx["max_opp_exp"][game_idx]) / 100.0).clamp(-4.0, 4.0),
                ((my_score.to(torch.float32) - opp_ctx["max_opp_score"][game_idx]) / 100.0).clamp(-4.0, 4.0),
                my_std / 100.0,
                opp_ctx["max_opp_std"][game_idx] / 100.0,
                (opp_ctx["n_opps"][game_idx] - 1.0) / 3.0,
                my_open / 20.0,
                (my_open - opp_ctx["mean_opp_turns"][game_idx]) / 20.0,
            ],
            dim=-1,
        )
        res_in = torch.cat(
            [
                my_embed,
                opp_ctx["opp_mean_pool"][game_idx],
                opp_ctx["opp_max_pool"][game_idx],
                ctx_scalars,
            ],
            dim=-1,
        )
        delta = self.res_out(self.res_net(res_in)).squeeze(-1).clamp(-6.0, 6.0)
        win_prob = torch.sigmoid(logit_prior + delta)
        return win_prob, p_dist
