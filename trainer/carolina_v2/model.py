"""CaROLINa v2: EV-Opening -> Mean-Aligned Cross-Attention Residual Max-Win Network.

Key upgrades over CaROLINa v1 (while keeping CaROLINa v1 untouched):
1. **EV-Opening -> Max-Win-Endgame Phase Split**:
   Plays pure near-optimal Max-EV (~492.55 EV) while `open_cells > switch_open[K]`,
   preventing early-turn EV hemorrhage and maximization bias, then switches cleanly
   into Context-Aware Max-Win for the high-leverage mid/late game.
2. **Mean-Aligned Distributional Prior (`P_dist`)**:
   Recenter `dist_net`'s 131-bin PMF by `clamp(ev_head - dist_ev, -25, +25)` before
   computing opponent equity inner products, eliminating 131-bin mean quantization
   error while preserving bimodal Bonus/Maxi-Yatzy variance and exact integer
   finished-opponent handling.
3. **Query Cross-Attention Opponent Tower**:
   Replaces blind DeepSets mean/max pooling with 4-head Query Cross-Attention
   (`Q = self_afterstate`, `K, V = opponents`) so CaROLINa v2 dynamically attends
   to the real leaderboard threats rather than averaging busted opponents.
4. **Exact Terminal Boundary**:
   Enforces `delta = 0` identically at `FULL_MASK` so final-turn decisions are
   100% monotone and integer-exact against finished opponents.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from maxi_rules import FULL_MASK, N_CELLS
from turid.model import (
    BIN_STEP,
    N_BINS,
    PROFILE_OFFSETS,
    TuridSheetEncoder,
    eval_equity_at_scores,
    shift_distribution,
)

# Default EV->Max-Win switch thresholds (play EV while open_cells > threshold, Max-Win when <= threshold)
DEFAULT_SWITCH_OPEN = {2: 11, 3: 13, 4: 15, 5: 16}
ATTN_HEADS = 4
ATTN_DIM = 64
SCALAR_CTX_DIM = 14


class CarolinaV2Net(nn.Module):
    """EV-Opening -> Mean-Aligned Cross-Attention Residual Max-Win Network."""

    def __init__(
        self,
        hidden_dim: int = 256,
        embed_dim: int = 128,
        n_blocks: int = 4,
        dist_hidden: int = 192,
        opp_dim: int = 128,
        res_dim: int = 160,
        switch_open: dict[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.encoder = TuridSheetEncoder(
            hidden_dim=hidden_dim,
            embed_dim=embed_dim,
            n_blocks=n_blocks,
            dist_hidden=dist_hidden,
        )
        self.embed_dim = embed_dim
        self.opp_dim = opp_dim
        self.res_dim = res_dim
        self.switch_open = dict(DEFAULT_SWITCH_OPEN if switch_open is None else switch_open)

        # Per-opponent encoder: [opp_embed(128), score/500, exp/500, open/20, std/100] -> opp_dim(128)
        self.opp_fc1 = nn.Linear(embed_dim + 4, opp_dim)
        self.opp_ln1 = nn.LayerNorm(opp_dim)
        self.opp_fc2 = nn.Linear(opp_dim, opp_dim)
        self.opp_ln2 = nn.LayerNorm(opp_dim)

        # 4-head Query Cross-Attention (Q from self afterstate, K/V from opponents)
        self.q_proj = nn.Linear(embed_dim + 4, ATTN_DIM)
        self.k_proj = nn.Linear(opp_dim, ATTN_DIM)
        self.v_proj = nn.Linear(opp_dim, opp_dim)

        # Zero-initialized residual win head
        in_res = embed_dim + opp_dim + SCALAR_CTX_DIM
        self.res_fc1 = nn.Linear(in_res, res_dim)
        self.res_ln1 = nn.LayerNorm(res_dim)
        self.res_fc2 = nn.Linear(res_dim, res_dim)
        self.res_ln2 = nn.LayerNorm(res_dim)
        self.res_out = nn.Linear(res_dim, 1)
        nn.init.zeros_(self.res_out.weight)
        nn.init.zeros_(self.res_out.bias)

        self.register_buffer(
            "profile_offsets",
            torch.tensor(PROFILE_OFFSETS, dtype=torch.float32),
            persistent=False,
        )

    def should_play_ev(self, open_cells: int, k_players: int) -> bool:
        if k_players <= 1:
            return True
        k_clamped = max(2, min(5, int(k_players)))
        return open_cells > self.switch_open.get(k_clamped, 12)

    def encode_opponents(
        self,
        opp_mask: torch.Tensor,     # [B, K_max] int32
        opp_upper: torch.Tensor,    # [B, K_max] int32
        opp_extra: torch.Tensor,    # [B, K_max] int32
        opp_score: torch.Tensor,    # [B, K_max] int32
        opp_valid: torch.Tensor,    # [B, K_max] bool
    ) -> dict[str, torch.Tensor]:
        """Run frozen SheetEncoder + trainable OppTower ONCE per turn."""
        B, K = opp_mask.shape
        device = opp_mask.device
        atoms = self.encoder.atoms

        with torch.no_grad():
            opp_embed, opp_rem_probs, opp_ev = self.encoder.remaining_probs(opp_mask, opp_upper, opp_extra)
            dist_ev = (opp_rem_probs * atoms.view(1, 1, -1)).sum(dim=-1)
            is_fin = (opp_mask == FULL_MASK)
            # Mean-align active opponents' remaining distribution to sharp ev_head!
            align_shift = torch.where(is_fin, torch.zeros_like(opp_ev), (opp_ev - dist_ev).clamp(-25.0, 25.0))
            eff_opp_score = opp_score.to(torch.float32) + align_shift
            opp_final_probs = shift_distribution(opp_rem_probs, eff_opp_score)

            active_valid = opp_valid & (~is_fin)
            fin_valid = opp_valid & is_fin

            g_cdf = torch.cumsum(opp_final_probs, dim=-1).clamp(0.0, 1.0)
            f_cdf = F.pad(g_cdf[..., :-1], (1, 0), value=0.0)
            act_3d = active_valid.unsqueeze(-1)
            active_f = torch.where(act_3d, f_cdf, torch.ones_like(f_cdf)).prod(dim=1)
            active_g = torch.where(act_3d, g_cdf, torch.ones_like(g_cdf)).prod(dim=1)

            fin_scores = torch.where(fin_valid, opp_score.to(torch.float32), torch.full_like(opp_score, -1.0, dtype=torch.float32))
            fin_max = fin_scores.max(dim=1).values
            fin_max_cnt = (fin_valid & (opp_score.to(torch.float32) == fin_max.unsqueeze(1))).sum(dim=1).to(torch.float32)
            has_active = active_valid.any(dim=1)

            ge_fin = atoms.unsqueeze(0) >= (fin_max.unsqueeze(1) - 1e-4)
            g_m = torch.where(fin_max.unsqueeze(1) >= 0.0, active_g * ge_fin.to(torch.float32), active_g)
            g_m[:, -1] = 1.0
            g_prev = F.pad(g_m[:, :-1], (1, 0), value=0.0)
            p_m = (g_m - g_prev).clamp(min=0.0)
            p_m = p_m / p_m.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            mu_m = (p_m * atoms.unsqueeze(0)).sum(dim=-1)
            var_m = (p_m * (atoms.unsqueeze(0) - mu_m.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
            std_m = torch.sqrt(var_m + 1e-4)

            all_fin = (~has_active) & (fin_max >= 0.0)
            mu_m = torch.where(all_fin, fin_max, mu_m)
            std_m = torch.where(all_fin, torch.zeros_like(std_m), std_m)

            opp_var = (opp_rem_probs * (atoms.view(1, 1, -1) - dist_ev.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
            opp_std = torch.where(is_fin, torch.zeros_like(opp_var), torch.sqrt(opp_var + 1e-4))
            opp_exp = opp_score.to(torch.float32) + opp_ev

            shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
            opp_open = (((opp_mask.to(torch.int64).unsqueeze(-1) >> shifts) & 1) == 0).sum(dim=-1).to(torch.float32)
            v_f = opp_valid.to(torch.float32)
            n_opps = v_f.sum(dim=1).clamp(min=1.0)
            mean_opp_open = (opp_open * v_f).sum(dim=1) / n_opps
            max_opp_open = torch.where(opp_valid, opp_open, torch.zeros_like(opp_open)).max(dim=1).values
            max_opp_exp = torch.where(opp_valid, opp_exp, torch.full_like(opp_exp, -1e9)).max(dim=1).values

            opp_in = torch.cat(
                [
                    opp_embed,
                    (opp_score.to(torch.float32) / 500.0).unsqueeze(-1),
                    (opp_exp / 500.0).unsqueeze(-1),
                    (opp_open / 20.0).unsqueeze(-1),
                    (opp_std / 100.0).unsqueeze(-1),
                ],
                dim=-1,
            )

        # Trainable opponent token projections (K, V for cross-attention)
        oh = F.silu(self.opp_ln1(self.opp_fc1(opp_in)))
        oh = F.silu(self.opp_ln2(self.opp_fc2(oh)))  # [B, K, opp_dim]
        opp_k = self.k_proj(oh)                       # [B, K, ATTN_DIM]
        opp_v = self.v_proj(oh)                       # [B, K, opp_dim]

        return {
            "active_f": active_f,
            "active_g": active_g,
            "fin_max": fin_max,
            "fin_max_cnt": fin_max_cnt,
            "mu_m": mu_m,
            "std_m": std_m,
            "max_opp_exp": max_opp_exp,
            "mean_opp_open": mean_opp_open,
            "max_opp_open": max_opp_open,
            "n_opps": n_opps,
            "opp_valid": opp_valid,
            "opp_in": opp_in,
            "opp_k": opp_k,
            "opp_v": opp_v,
        }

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Mean-Aligned `P_dist` + 4-head Cross-Attention residual win probability."""
        device = my_mask.device
        atoms = self.encoder.atoms
        is_term = (my_mask == FULL_MASK)

        af = opp_ctx["active_f"][game_idx]
        ag = opp_ctx["active_g"][game_idx]
        fm = opp_ctx["fin_max"][game_idx]
        fc = opp_ctx["fin_max_cnt"][game_idx]

        score_f = my_score.to(torch.float32)
        dist_ev = (my_rem_probs * atoms.unsqueeze(0)).sum(dim=-1)
        # Mean-align non-terminal remaining PMF to sharp 492.5-EV `ev_head`!
        align_shift = torch.where(is_term, torch.zeros_like(my_ev), (my_ev - dist_ev).clamp(-25.0, 25.0))
        eff_score = score_f + align_shift

        grid_scores = eff_score.unsqueeze(-1) + atoms.unsqueeze(0)
        eq_grid = eval_equity_at_scores(grid_scores, af, ag, fm, fc)
        p_dist = (my_rem_probs * eq_grid).sum(dim=-1).clamp(0.0, 1.0)

        if not use_residual:
            return p_dist, p_dist

        my_exp = score_f + my_ev
        prof_scores = my_exp.unsqueeze(-1) + self.profile_offsets.unsqueeze(0)
        prof_u = eval_equity_at_scores(prof_scores, af, ag, fm, fc)
        slope_30 = prof_u[:, 7] - prof_u[:, 3]
        curv_60 = prof_u[:, 8] + prof_u[:, 2] - 2.0 * prof_u[:, 5]
        curv_100 = prof_u[:, 9] + prof_u[:, 1] - 2.0 * prof_u[:, 5]

        my_var = (my_rem_probs * (atoms.unsqueeze(0) - dist_ev.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
        my_std = torch.where(is_term, torch.zeros_like(my_var), torch.sqrt(my_var + 1e-4))
        shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
        my_open = (((my_mask.to(torch.int64).unsqueeze(-1) >> shifts) & 1) == 0).sum(dim=-1).to(torch.float32)

        # 4-head Query Cross-Attention over opponents
        q_in = torch.cat(
            [
                my_embed,
                (score_f / 500.0).unsqueeze(-1),
                (my_exp / 500.0).unsqueeze(-1),
                (my_open / 20.0).unsqueeze(-1),
                (my_std / 100.0).unsqueeze(-1),
            ],
            dim=-1,
        )  # [N, embed_dim + 4]
        N = my_mask.shape[0]
        K = opp_ctx["opp_k"].shape[1]
        head_k = ATTN_DIM // ATTN_HEADS
        head_v = self.opp_dim // ATTN_HEADS

        q = self.q_proj(q_in).view(N, ATTN_HEADS, head_k)                                   # [N, H, dk]
        k_t = opp_ctx["opp_k"][game_idx].view(N, K, ATTN_HEADS, head_k).permute(0, 2, 1, 3) # [N, H, K, dk]
        v_t = opp_ctx["opp_v"][game_idx].view(N, K, ATTN_HEADS, head_v).permute(0, 2, 1, 3) # [N, H, K, dv]
        mask_k = opp_ctx["opp_valid"][game_idx].view(N, 1, K)                               # [N, 1, K]

        attn_logits = (q.unsqueeze(2) * k_t).sum(dim=-1) / math.sqrt(float(head_k))         # [N, H, K]
        attn_logits = attn_logits.masked_fill(~mask_k, -1e9)
        attn_w = F.softmax(attn_logits, dim=-1)                                             # [N, H, K]
        opp_ctx_vec = (attn_w.unsqueeze(-1) * v_t).sum(dim=2).reshape(N, self.opp_dim)      # [N, opp_dim]

        p_clamped = p_dist.clamp(1e-5, 1.0 - 1e-5)
        logit_prior = torch.logit(p_clamped)

        scalars = torch.stack(
            [
                logit_prior.clamp(-8.0, 8.0) / 4.0,
                p_dist,
                slope_30,
                curv_60,
                curv_100,
                ((my_exp - opp_ctx["mu_m"][game_idx]) / 100.0).clamp(-4.0, 4.0),
                ((my_exp - opp_ctx["max_opp_exp"][game_idx]) / 100.0).clamp(-4.0, 4.0),
                my_std / 100.0,
                opp_ctx["std_m"][game_idx] / 100.0,
                my_open / 20.0,
                opp_ctx["max_opp_open"][game_idx] / 20.0,
                (my_open - opp_ctx["mean_opp_open"][game_idx]) / 20.0,
                (opp_ctx["n_opps"][game_idx] - 1.0) / 3.0,
                prof_u[:, 5],  # E_opp(my_exp)
            ],
            dim=-1,
        )  # [N, 14]

        res_in = torch.cat([my_embed, opp_ctx_vec, scalars], dim=-1)
        rh = F.silu(self.res_ln1(self.res_fc1(res_in)))
        rh = F.silu(self.res_ln2(self.res_fc2(rh)))
        delta = self.res_out(rh).squeeze(-1).clamp(-6.0, 6.0)
        delta = torch.where(is_term, torch.zeros_like(delta), delta)
        win_prob = torch.where(is_term, p_dist, torch.sigmoid(logit_prior + delta))
        return win_prob, p_dist

    @torch.no_grad()
    def eval_leaves(
        self,
        dp,
        mask: torch.Tensor,
        upper: torch.Tensor,
        score: torch.Tensor,
        rolls_in_hand: torch.Tensor,
        opp_ctx: dict[str, torch.Tensor],
        use_residual: bool = True,
        chunk_size: int = 16384,
    ) -> torch.Tensor:
        """Deduplicated GPU leaf evaluation for `TuridDPEngine`."""
        from maxi_rules import BONUS_POINTS, BONUS_TARGET

        B = mask.shape[0]
        M = dp.tables.n_outcomes
        S = dp.n_sheet_trans
        R_max = int(rolls_in_hand.max().item())

        open_s = (mask.unsqueeze(1) & dp.sheet_trans_bits.unsqueeze(0)) == 0
        k_grid = torch.arange(R_max, device=dp.device, dtype=torch.int64)
        valid_k = k_grid.unsqueeze(0) < rolls_in_hand.unsqueeze(1)
        active_s = open_s.unsqueeze(2) & valid_k.unsqueeze(1)

        bs, ss, ks = active_s.nonzero(as_tuple=True)
        nm_s = mask[bs] | dp.sheet_trans_bits[ss]
        nu_s = (upper[bs] + dp.sheet_trans_upper_add[ss]).clamp(max=BONUS_TARGET)
        is_term_s = (nm_s == FULL_MASK)
        ne_s = torch.where(is_term_s, torch.zeros_like(ks, dtype=torch.int32), ks.to(torch.int32))

        emb_flat, probs_flat, ev_flat = self.encoder.remaining_probs(nm_s, nu_s, ne_s)
        s_lookup = torch.full((B, S, R_max), -1, device=dp.device, dtype=torch.int64)
        s_lookup[bs, ss, ks] = torch.arange(bs.shape[0], device=dp.device, dtype=torch.int64)

        open_m = (mask.unsqueeze(1) & dp.outcome_bits.unsqueeze(0)) == 0
        active_m = open_m.unsqueeze(2) & valid_k.unsqueeze(1)
        bm, mm, km = active_m.nonzero(as_tuple=True)

        n_active = bm.shape[0]
        win_flat = torch.empty(n_active, device=dp.device, dtype=torch.float32)

        for start in range(0, n_active, chunk_size):
            end = min(start + chunk_size, n_active)
            bm_c, mm_c, km_c = bm[start:end], mm[start:end], km[start:end]
            flat_s_idx = s_lookup[bm_c, dp.outcome_to_sheet_trans[mm_c], km_c]
            u_b = upper[bm_c]
            pts_m = dp.outcome_score[mm_c]
            cross_bonus = dp.outcome_is_upper[mm_c] & (u_b < BONUS_TARGET) & ((u_b + pts_m) >= BONUS_TARGET)
            new_score = score[bm_c] + pts_m + cross_bonus.to(torch.int32) * BONUS_POINTS

            w_chunk, _ = self.evaluate_from_encoded_self(
                emb_flat[flat_s_idx],
                probs_flat[flat_s_idx],
                ev_flat[flat_s_idx],
                nm_s[flat_s_idx],
                new_score,
                bm_c,
                opp_ctx,
                use_residual=use_residual,
            )
            win_flat[start:end] = w_chunk

        leaf_vals = torch.full((B, M, R_max), -1e9, device=dp.device, dtype=torch.float32)
        leaf_vals[bm, mm, km] = win_flat
        return leaf_vals
