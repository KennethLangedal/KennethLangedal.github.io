"""GPU-batched Exact Within-Turn Expectimax & Distributional Bellman DP for TURID.

Extends exact 462-roll / 462-hold Maxi Yatzy DP with:
1. Fast Stage-1A scalar EV leaf evaluation (`eval_stage1_ev_leaves`).
2. Exact 1-Turn Distributional Bellman Backup (`exact_dist_bellman_backup`),
   propagating full 131-bin score PMFs backward through `T_hold_to_roll` and `p0`
   with ZERO dice-sampling variance under a frozen optimal EV policy.
3. Deduplicated Stage-2 TURID Target-Uncertainty leaf evaluation (`eval_stage2_leaves`)
   supporting exact finished-opponent integer precision and optional EV-early cutoff.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from maxi_rules import (
    BONUS_POINTS,
    BONUS_TARGET,
    FULL_MASK,
    N_CELLS,
    MaxiTables,
    build_maxi_tables,
)
from turid.model import (
    N_BINS,
    TuridNet,
    TuridSheetEncoder,
    shift_distribution,
)


@dataclass
class TurnSolution:
    v_roll: torch.Tensor
    score_val: torch.Tensor
    best_cell: torch.Tensor
    best_hold_val: torch.Tensor
    best_hold_id: torch.Tensor
    v_turn_start: torch.Tensor


@dataclass
class TurnRollout:
    chosen_cell: torch.Tensor
    chosen_points: torch.Tensor
    chosen_bonus: torch.Tensor
    chosen_banked: torch.Tensor
    new_mask: torch.Tensor
    new_upper: torch.Tensor
    new_score: torch.Tensor
    new_extra: torch.Tensor
    v_turn_start: torch.Tensor


class TuridDPEngine:
    """Exact GPU-batched 1-turn Expectimax & Distributional DP engine for Maxi Yatzy."""

    def __init__(self, device: torch.device, tables: MaxiTables | None = None) -> None:
        self.device = device
        self.tables = tables if tables is not None else build_maxi_tables()
        t = self.tables

        self.t_hold_to_roll = torch.from_numpy(t.t_hold_to_roll).to(device)      # [462, 462]
        self.t_hold_to_roll_T = self.t_hold_to_roll.t().contiguous()             # [462, 462]
        self.t_cdf = torch.cumsum(self.t_hold_to_roll, dim=-1)
        self.t_cdf[:, -1] = 1.0

        self.p0 = torch.from_numpy(t.p_initial_roll).to(device)                  # [462]
        self.p0_cdf = torch.cumsum(self.p0, dim=-1)
        self.p0_cdf[-1] = 1.0

        self.roll_to_holds = torch.from_numpy(t.roll_to_holds).to(device=device, dtype=torch.int64)
        self.roll_hold_count = torch.from_numpy(t.roll_hold_count).to(device=device, dtype=torch.int64)
        self.score = torch.from_numpy(t.score).to(device=device, dtype=torch.int32)

        self.outcome_cell = torch.from_numpy(t.outcome_cell).to(device=device, dtype=torch.int64)
        self.outcome_score = torch.from_numpy(t.outcome_score).to(device=device, dtype=torch.int32)
        self.outcome_is_upper = torch.from_numpy(t.outcome_is_upper).to(device=device, dtype=torch.bool)
        self.roll_cell_to_outcome = torch.from_numpy(t.roll_cell_to_outcome).to(device=device, dtype=torch.int64)

        self.n_sheet_trans = t.n_sheet_trans
        self.sheet_trans_cell = torch.from_numpy(t.sheet_trans_cell).to(device=device, dtype=torch.int64)
        self.sheet_trans_upper_add = torch.from_numpy(t.sheet_trans_upper_add).to(device=device, dtype=torch.int32)
        self.outcome_to_sheet_trans = torch.from_numpy(t.outcome_to_sheet_trans).to(device=device, dtype=torch.int64)

        self.cell_shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
        self.cell_bits = (1 << self.cell_shifts).to(torch.int32)
        self.sheet_trans_bits = (1 << self.sheet_trans_cell).to(torch.int32)
        self.outcome_bits = (1 << self.outcome_cell).to(torch.int32)

    @torch.no_grad()
    def eval_stage1_ev_leaves(
        self,
        encoder: TuridSheetEncoder,
        mask: torch.Tensor,          # [B] int32
        upper: torch.Tensor,         # [B] int32
        rolls_in_hand: torch.Tensor, # [B] int64 (3 + extra)
    ) -> torch.Tensor:
        """Compute `leaf_vals[B, M, R_max] = immediate_gain + ev_head(afterstate)`."""
        B = mask.shape[0]
        S = self.n_sheet_trans
        R_max = int(rolls_in_hand.max().item())

        open_s = (mask.unsqueeze(1) & self.sheet_trans_bits.unsqueeze(0)) == 0
        k_grid = torch.arange(R_max, device=self.device, dtype=torch.int64)
        valid_k = k_grid.unsqueeze(0) < rolls_in_hand.unsqueeze(1)
        active = open_s.unsqueeze(2) & valid_k.unsqueeze(1)

        b_idx, s_idx, k_idx = active.nonzero(as_tuple=True)
        new_mask = mask[b_idx] | self.sheet_trans_bits[s_idx]
        new_upper = (upper[b_idx] + self.sheet_trans_upper_add[s_idx]).clamp(max=BONUS_TARGET)
        is_term = (new_mask == FULL_MASK)
        new_extra = torch.where(is_term, torch.zeros_like(k_idx, dtype=torch.int32), k_idx.to(torch.int32))

        _, ev_flat = encoder.forward_ev(new_mask, new_upper, new_extra)
        ev_s = torch.full((B, S, R_max), -1e9, device=self.device, dtype=torch.float32)
        ev_s[b_idx, s_idx, k_idx] = ev_flat

        ev_m = ev_s[:, self.outcome_to_sheet_trans, :]

        u_before = upper.unsqueeze(1)
        pts = self.outcome_score.unsqueeze(0)
        cross_bonus = (
            self.outcome_is_upper.unsqueeze(0)
            & (u_before < BONUS_TARGET)
            & ((u_before + pts) >= BONUS_TARGET)
        )
        gain = pts.to(torch.float32) + cross_bonus.to(torch.float32) * float(BONUS_POINTS)
        leaf_vals = ev_m + gain.unsqueeze(2)

        open_m = (mask.unsqueeze(1) & self.outcome_bits.unsqueeze(0)) == 0
        leaf_vals = leaf_vals.masked_fill(~open_m.unsqueeze(2), -1e9)
        return leaf_vals

    @torch.no_grad()
    def solve_turns(
        self,
        leaf_vals: torch.Tensor,     # [B, M, R_max]
        mask: torch.Tensor,          # [B] int32
        rolls_in_hand: torch.Tensor, # [B] int64
    ) -> TurnSolution:
        """Exact backward Expectimax DP over all 462 canonical rolls and 462 holds."""
        B = mask.shape[0]
        R_max = leaf_vals.shape[2]
        open_cells = ((mask.unsqueeze(1) & self.cell_bits.unsqueeze(0)) == 0)

        v_roll = torch.empty((R_max, B, 462), device=self.device, dtype=torch.float32)
        score_val = torch.empty((R_max, B, 462), device=self.device, dtype=torch.float32)
        best_cell = torch.empty((R_max, B, 462), device=self.device, dtype=torch.int64)
        best_hold_val = torch.full((R_max, B, 462), -1e9, device=self.device, dtype=torch.float32)
        best_hold_id = torch.zeros((R_max, B, 462), device=self.device, dtype=torch.int64)

        r_grid = torch.arange(462, device=self.device).unsqueeze(0).expand(B, -1)

        for k in range(R_max):
            c_vals = leaf_vals[:, :, k][:, self.roll_cell_to_outcome]
            c_vals = c_vals.masked_fill(~open_cells.unsqueeze(1), -1e9)
            s_val_k, b_cell_k = c_vals.max(dim=-1)
            score_val[k] = s_val_k
            best_cell[k] = b_cell_k

            if k == 0:
                v_roll[0] = s_val_k
            else:
                ev_h = v_roll[k - 1] @ self.t_hold_to_roll_T
                cand_h = ev_h[:, self.roll_to_holds]
                bh_val, bh_pos = cand_h.max(dim=-1)
                bh_id = self.roll_to_holds[r_grid, bh_pos]
                best_hold_val[k] = bh_val
                best_hold_id[k] = bh_id
                v_roll[k] = torch.maximum(s_val_k, bh_val)

        b_idx = torch.arange(B, device=self.device)
        k0 = (rolls_in_hand - 1).clamp(min=0, max=R_max - 1)
        v_start = (v_roll[k0, b_idx] * self.p0.unsqueeze(0)).sum(dim=-1)

        return TurnSolution(
            v_roll=v_roll,
            score_val=score_val,
            best_cell=best_cell,
            best_hold_val=best_hold_val,
            best_hold_id=best_hold_id,
            v_turn_start=v_start,
        )

    @torch.no_grad()
    def eval_fixed_policy_turns(
        self,
        sol_policy: TurnSolution,
        leaf_vals_eval: torch.Tensor,  # [B, M, R_max] from target_net
        rolls_in_hand: torch.Tensor,   # [B] int64
    ) -> torch.Tensor:
        """Exact Double-Expectimax evaluation of `sol_policy`'s fixed turn decisions using `leaf_vals_eval`.

        Eliminates both single-turn dice variance AND maximization overestimation bias.
        """
        B = leaf_vals_eval.shape[0]
        R_max = leaf_vals_eval.shape[2]
        b_grid = torch.arange(B, device=self.device, dtype=torch.int64).unsqueeze(1).expand(-1, 462)
        r_grid = torch.arange(462, device=self.device, dtype=torch.int64).unsqueeze(0).expand(B, -1)

        v_roll = torch.empty((R_max, B, 462), device=self.device, dtype=torch.float32)
        for k in range(R_max):
            bc = sol_policy.best_cell[k]
            m_idx = self.roll_cell_to_outcome[r_grid, bc]
            s_eval = leaf_vals_eval[b_grid, m_idx, k]
            if k == 0:
                v_roll[0] = s_eval
            else:
                ev_h = v_roll[k - 1] @ self.t_hold_to_roll_T
                h_eval = ev_h[b_grid, sol_policy.best_hold_id[k]]
                do_score = sol_policy.score_val[k] >= sol_policy.best_hold_val[k]
                v_roll[k] = torch.where(do_score, s_eval, h_eval)

        b_idx = torch.arange(B, device=self.device)
        k0 = (rolls_in_hand - 1).clamp(min=0, max=R_max - 1)
        return (v_roll[k0, b_idx] * self.p0.unsqueeze(0)).sum(dim=-1)

    @torch.no_grad()
    def exact_dist_bellman_backup(
        self,
        policy_encoder: TuridSheetEncoder,
        target_encoder: TuridSheetEncoder,
        mask: torch.Tensor,          # [B] int32 (non-terminal states)
        upper: torch.Tensor,         # [B] int32
        rolls_in_hand: torch.Tensor, # [B] int64
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 1-Turn Distributional Bellman backup under `policy_encoder`'s optimal EV policy.

        Returns:
            `(target_dist[B, N_BINS], ev_bellman[B])` with ZERO dice-sampling variance.
        """
        B = mask.shape[0]
        S = self.n_sheet_trans
        R_max = int(rolls_in_hand.max().item())

        # Step 1: Solve exact optimal EV turn policy
        ev_leaves = self.eval_stage1_ev_leaves(policy_encoder, mask, upper, rolls_in_hand)
        sol = self.solve_turns(ev_leaves, mask, rolls_in_hand)

        # Step 2: Evaluate target remaining-score PMFs on deduplicated (b, s, k) transitions
        open_s = (mask.unsqueeze(1) & self.sheet_trans_bits.unsqueeze(0)) == 0
        k_grid = torch.arange(R_max, device=self.device, dtype=torch.int64)
        valid_k = k_grid.unsqueeze(0) < rolls_in_hand.unsqueeze(1)
        active_s = open_s.unsqueeze(2) & valid_k.unsqueeze(1)

        bs, ss, ks = active_s.nonzero(as_tuple=True)
        nm_s = mask[bs] | self.sheet_trans_bits[ss]
        nu_s = (upper[bs] + self.sheet_trans_upper_add[ss]).clamp(max=BONUS_TARGET)
        is_term_s = (nm_s == FULL_MASK)
        ne_s = torch.where(is_term_s, torch.zeros_like(ks, dtype=torch.int32), ks.to(torch.int32))

        _, probs_flat, _ = target_encoder.remaining_probs(nm_s, nu_s, ne_s)
        probs_s = torch.zeros((B, S, R_max, N_BINS), device=self.device, dtype=torch.float32)
        probs_s[bs, ss, ks] = probs_flat

        # Precompute immediate gain[B, M]
        u_before = upper.unsqueeze(1)
        pts = self.outcome_score.unsqueeze(0)
        cross_bonus = (
            self.outcome_is_upper.unsqueeze(0)
            & (u_before < BONUS_TARGET)
            & ((u_before + pts) >= BONUS_TARGET)
        )
        gain_bm = pts.to(torch.float32) + cross_bonus.to(torch.float32) * float(BONUS_POINTS)  # [B, M]

        # Step 3: Exact backward propagation of 131-bin PMF over k = 0 .. R_max - 1
        k0 = (rolls_in_hand - 1).clamp(min=0, max=R_max - 1)
        dist_start = torch.zeros((B, N_BINS), device=self.device, dtype=torch.float32)
        b_grid = torch.arange(B, device=self.device, dtype=torch.int64).unsqueeze(1).expand(-1, 462)
        r_grid = torch.arange(462, device=self.device, dtype=torch.int64).unsqueeze(0).expand(B, -1)

        dist_roll: torch.Tensor | None = None
        for k in range(R_max):
            bc = sol.best_cell[k]                                   # [B, 462]
            m_chosen = self.roll_cell_to_outcome[r_grid, bc]        # [B, 462]
            s_chosen = self.outcome_to_sheet_trans[m_chosen]        # [B, 462]
            g_chosen = gain_bm[b_grid, m_chosen]                    # [B, 462]
            leaf_p = probs_s[b_grid, s_chosen, k]                   # [B, 462, N_BINS]
            score_dist = shift_distribution(leaf_p, g_chosen)       # [B, 462, N_BINS]

            if k == 0:
                dist_roll = score_dist
            else:
                assert dist_roll is not None
                # Exact reroll PMF: [462, 462] @ [462, B*N_BINS] -> [B, 462, N_BINS]
                prev_2d = dist_roll.permute(1, 0, 2).reshape(462, B * N_BINS)
                hold_dist = (self.t_hold_to_roll @ prev_2d).reshape(462, B, N_BINS).permute(1, 0, 2)
                reroll_dist = hold_dist[b_grid, sol.best_hold_id[k]]
                do_score = (sol.score_val[k] >= sol.best_hold_val[k]).unsqueeze(-1)
                dist_roll = torch.where(do_score, score_dist, reroll_dist)

            at_k0 = (k0 == k)
            if at_k0.any():
                idx_k = at_k0.nonzero(as_tuple=True)[0]
                d_k = (dist_roll[idx_k] * self.p0.view(1, 462, 1)).sum(dim=1)
                dist_start[idx_k] = d_k

        dist_start = dist_start / dist_start.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return dist_start, sol.v_turn_start

    @torch.no_grad()
    def eval_stage2_leaves(
        self,
        net: TuridNet,
        mask: torch.Tensor,          # [B] int32
        upper: torch.Tensor,         # [B] int32
        score: torch.Tensor,         # [B] int32
        rolls_in_hand: torch.Tensor, # [B] int64
        opp_ctx: dict[str, torch.Tensor],
        use_residual: bool = True,
        chunk_size: int = 16384,
    ) -> torch.Tensor:
        """Compute `leaf_vals[B, M, R_max]` = `P(win)` via deduplicated SheetEncoder + TURID head."""
        B = mask.shape[0]
        M = self.tables.n_outcomes
        S = self.n_sheet_trans
        R_max = int(rolls_in_hand.max().item())

        open_s = (mask.unsqueeze(1) & self.sheet_trans_bits.unsqueeze(0)) == 0
        k_grid = torch.arange(R_max, device=self.device, dtype=torch.int64)
        valid_k = k_grid.unsqueeze(0) < rolls_in_hand.unsqueeze(1)
        active_s = open_s.unsqueeze(2) & valid_k.unsqueeze(1)

        bs, ss, ks = active_s.nonzero(as_tuple=True)
        nm_s = mask[bs] | self.sheet_trans_bits[ss]
        nu_s = (upper[bs] + self.sheet_trans_upper_add[ss]).clamp(max=BONUS_TARGET)
        is_term_s = (nm_s == FULL_MASK)
        ne_s = torch.where(is_term_s, torch.zeros_like(ks, dtype=torch.int32), ks.to(torch.int32))

        emb_flat, probs_flat, ev_flat = net.encoder.remaining_probs(nm_s, nu_s, ne_s)

        s_lookup = torch.full((B, S, R_max), -1, device=self.device, dtype=torch.int64)
        s_lookup[bs, ss, ks] = torch.arange(bs.shape[0], device=self.device, dtype=torch.int64)

        open_m = (mask.unsqueeze(1) & self.outcome_bits.unsqueeze(0)) == 0
        active_m = open_m.unsqueeze(2) & valid_k.unsqueeze(1)
        bm, mm, km = active_m.nonzero(as_tuple=True)

        n_active = bm.shape[0]
        win_flat = torch.empty(n_active, device=self.device, dtype=torch.float32)

        for start in range(0, n_active, chunk_size):
            end = min(start + chunk_size, n_active)
            bm_c = bm[start:end]
            mm_c = mm[start:end]
            km_c = km[start:end]

            flat_s_idx = s_lookup[bm_c, self.outcome_to_sheet_trans[mm_c], km_c]
            u_b = upper[bm_c]
            pts_m = self.outcome_score[mm_c]
            cross_bonus = self.outcome_is_upper[mm_c] & (u_b < BONUS_TARGET) & ((u_b + pts_m) >= BONUS_TARGET)
            new_score = score[bm_c] + pts_m + cross_bonus.to(torch.int32) * BONUS_POINTS

            w_chunk, _ = net.evaluate_from_encoded_self(
                emb_flat[flat_s_idx],
                probs_flat[flat_s_idx],
                ev_flat[flat_s_idx],
                nm_s[flat_s_idx],
                new_score,
                bm_c,
                opp_ctx,
                use_residual=use_residual,
                return_both_heads=False,
            )
            win_flat[start:end] = w_chunk

        leaf_vals = torch.full((B, M, R_max), -1e9, device=self.device, dtype=torch.float32)
        leaf_vals[bm, mm, km] = win_flat
        return leaf_vals

    @torch.no_grad()
    def simulate_turns(
        self,
        sol: TurnSolution,
        leaf_vals: torch.Tensor,
        mask: torch.Tensor,
        upper: torch.Tensor,
        score: torch.Tensor,
        rolls_in_hand: torch.Tensor,
        explore_eps: float = 0.0,
        score_temp: float = 0.0,
    ) -> TurnRollout:
        """Roll out one full Maxi Yatzy turn per game in batch `B` using exact dice sampling."""
        B = mask.shape[0]
        b_idx = torch.arange(B, device=self.device)
        open_cells = ((mask.unsqueeze(1) & self.cell_bits.unsqueeze(0)) == 0)

        u0 = torch.rand(B, device=self.device)
        cur_roll = torch.searchsorted(self.p0_cdf, u0).clamp(0, 461)
        rem = (rolls_in_hand - 1).clamp(min=0)
        done = torch.zeros(B, device=self.device, dtype=torch.bool)

        chosen_cell = torch.zeros(B, device=self.device, dtype=torch.int64)
        chosen_banked = torch.zeros(B, device=self.device, dtype=torch.int32)
        final_roll = cur_roll.clone()

        while not done.all():
            act = ~done
            ab = b_idx[act]
            ak = rem[act]
            ar = cur_roll[act]

            s_val = sol.score_val[ak, ab, ar]
            h_val = sol.best_hold_val[ak, ab, ar]

            do_score = (ak == 0) | (s_val >= h_val)
            if explore_eps > 0.0:
                flip = (ak > 0) & (torch.rand(ab.shape[0], device=self.device) < explore_eps * 0.5)
                do_score = torch.where(flip, ~do_score, do_score)

            if do_score.any():
                sb = ab[do_score]
                sk = ak[do_score]
                sr = ar[do_score]
                if score_temp > 0.0:
                    out_idx = self.roll_cell_to_outcome[sr]
                    c_vals = leaf_vals[sb.unsqueeze(1), out_idx, sk.unsqueeze(1)]
                    c_vals = c_vals.masked_fill(~open_cells[sb], -1e9)
                    probs = F.softmax((c_vals - c_vals.max(dim=-1, keepdim=True).values) / score_temp, dim=-1)
                    picked = torch.multinomial(probs, 1).squeeze(-1)
                else:
                    picked = sol.best_cell[sk, sb, sr]
                chosen_cell[sb] = picked
                chosen_banked[sb] = sk.to(torch.int32)
                final_roll[sb] = sr
                done[sb] = True

            do_reroll = ~do_score
            if do_reroll.any():
                rb = ab[do_reroll]
                rk = ak[do_reroll]
                rr = ar[do_reroll]
                h_id = sol.best_hold_id[rk, rb, rr]
                if explore_eps > 0.0:
                    rand_h_mask = torch.rand(rb.shape[0], device=self.device) < explore_eps
                    if rand_h_mask.any():
                        cnts = self.roll_hold_count[rr[rand_h_mask]]
                        rand_pos = (torch.rand(cnts.shape[0], device=self.device) * cnts.to(torch.float32)).to(torch.int64)
                        h_id = h_id.clone()
                        h_id[rand_h_mask] = self.roll_to_holds[rr[rand_h_mask], rand_pos]

                u = torch.rand(rb.shape[0], device=self.device)
                next_r = torch.searchsorted(self.t_cdf[h_id], u.unsqueeze(-1)).squeeze(-1).clamp(0, 461)
                cur_roll[rb] = next_r
                rem[rb] = rk - 1

        pts = self.score[final_roll, chosen_cell]
        is_upper = chosen_cell < 6
        cross_bonus = is_upper & (upper < BONUS_TARGET) & ((upper + pts) >= BONUS_TARGET)
        bonus_gained = cross_bonus.to(torch.int32) * BONUS_POINTS

        new_mask = mask | (1 << chosen_cell).to(torch.int32)
        new_upper = torch.where(is_upper, (upper + pts).clamp(max=BONUS_TARGET), upper)
        new_score = score + pts + bonus_gained
        new_extra = torch.where(new_mask == FULL_MASK, torch.zeros_like(chosen_banked), chosen_banked)

        return TurnRollout(
            chosen_cell=chosen_cell,
            chosen_points=pts,
            chosen_bonus=bonus_gained,
            chosen_banked=chosen_banked,
            new_mask=new_mask,
            new_upper=new_upper,
            new_score=new_score,
            new_extra=new_extra,
            v_turn_start=sol.v_turn_start,
        )
