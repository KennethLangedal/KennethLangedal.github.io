"""GPU-batched Exact Within-Turn Expectimax DP and Turn Simulation for Maxi Yatzy.

Given any leaf evaluation function (Stage 1 scalar EV or Stage 2 win probability),
computes the 100% exact optimal within-turn policy across all 462 canonical rolls,
462 proper holds, and all banked-roll counts `0..R-1`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from maxi_rules import (
    BONUS_POINTS,
    BONUS_TARGET,
    FULL_MASK,
    N_CELLS,
    ROLLS_PER_TURN,
    MaxiTables,
    build_maxi_tables,
)
from model import BIN_STEP, MAX_SCORE, N_BINS, MaxiWinNet, SheetEncoder


@dataclass
class TurnSolution:
    v_roll: torch.Tensor        # [R_max, B, 462] exact value of roll r with k rolls left
    score_val: torch.Tensor     # [R_max, B, 462] best immediate-score value with k rolls left
    best_cell: torch.Tensor     # [R_max, B, 462] best open cell for each (k, b, r)
    ev_hold: torch.Tensor       # [R_max, B, 462] EV of each proper hold h when k rolls left (k>=1)
    best_hold_val: torch.Tensor # [R_max, B, 462] best reroll hold value when k rolls left (k>=1)
    best_hold_id: torch.Tensor  # [R_max, B, 462] best hold id in 0..461 when k rolls left (k>=1)
    v_turn_start: torch.Tensor  # [B] exact Expectimax value at start of turn (before roll 1)


@dataclass
class TurnRollout:
    chosen_cell: torch.Tensor    # [B] int64
    chosen_points: torch.Tensor  # [B] int32 (cell points, excluding bonus)
    chosen_bonus: torch.Tensor   # [B] int32 (100 if upper bonus crossed this turn, else 0)
    chosen_banked: torch.Tensor  # [B] int32 (rolls banked into next turn; 0 if game finished)
    new_mask: torch.Tensor       # [B] int32
    new_upper: torch.Tensor      # [B] int32
    new_score: torch.Tensor      # [B] int32 (total banked score + bonus)
    new_extra: torch.Tensor      # [B] int32
    v_turn_start: torch.Tensor   # [B] float32 exact start-of-turn Expectimax backup


class MaxiDPEngine:
    """Holds static Maxi Yatzy DP tensors on a target torch.device (CUDA or CPU)."""

    def __init__(self, device: torch.device, tables: MaxiTables | None = None) -> None:
        self.device = device
        self.tables = tables if tables is not None else build_maxi_tables()
        t = self.tables

        self.t_hold_to_roll = torch.from_numpy(t.t_hold_to_roll).to(device)  # [462, 462]
        self.t_hold_to_roll_T = self.t_hold_to_roll.t().contiguous()         # [462, 462]
        self.t_cdf = torch.cumsum(self.t_hold_to_roll, dim=-1)
        self.t_cdf[:, -1] = 1.0

        self.p0 = torch.from_numpy(t.p_initial_roll).to(device)              # [462]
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
    def eval_stage1_leaves(
        self,
        encoder: SheetEncoder,
        mask: torch.Tensor,          # [B] int32
        upper: torch.Tensor,         # [B] int32
        rolls_in_hand: torch.Tensor, # [B] int64 (3 + extra)
    ) -> torch.Tensor:
        """Compute `leaf_vals[B, M, R_max]` = `immediate_gain + EV_rem(afterstate)` using <=56 deduplicated transitions."""
        B = mask.shape[0]
        M = self.tables.n_outcomes
        S = self.n_sheet_trans
        R_max = int(rolls_in_hand.max().item())

        # Determine which (b, s, k) sheet transitions are open and reachable (k < rolls_in_hand[b])
        open_s = (mask.unsqueeze(1) & self.sheet_trans_bits.unsqueeze(0)) == 0  # [B, S]
        k_grid = torch.arange(R_max, device=self.device, dtype=torch.int64)     # [R_max]
        valid_k = k_grid.unsqueeze(0) < rolls_in_hand.unsqueeze(1)              # [B, R_max]
        active = open_s.unsqueeze(2) & valid_k.unsqueeze(1)                     # [B, S, R_max]

        b_idx, s_idx, k_idx = active.nonzero(as_tuple=True)
        new_mask = mask[b_idx] | self.sheet_trans_bits[s_idx]
        new_upper = (upper[b_idx] + self.sheet_trans_upper_add[s_idx]).clamp(max=BONUS_TARGET)
        is_term = (new_mask == FULL_MASK)
        new_extra = torch.where(is_term, torch.zeros_like(k_idx, dtype=torch.int32), k_idx.to(torch.int32))

        _, _, ev_flat = encoder(new_mask, new_upper, new_extra)
        ev_s = torch.full((B, S, R_max), -1e9, device=self.device, dtype=torch.float32)
        ev_s[b_idx, s_idx, k_idx] = ev_flat

        # Map deduplicated sheet transition EVs back to all M outcomes and add immediate gain
        ev_m = ev_s[:, self.outcome_to_sheet_trans, :]  # [B, M, R_max]

        # Immediate gain = outcome_score + (100 if crossing 84 upper bonus now)
        u_before = upper.unsqueeze(1)                                       # [B, 1]
        pts = self.outcome_score.unsqueeze(0)                               # [1, M]
        cross_bonus = (
            self.outcome_is_upper.unsqueeze(0)
            & (u_before < BONUS_TARGET)
            & ((u_before + pts) >= BONUS_TARGET)
        )
        gain = pts.to(torch.float32) + cross_bonus.to(torch.float32) * float(BONUS_POINTS)  # [B, M]
        leaf_vals = ev_m + gain.unsqueeze(2)

        # Mask closed outcomes cleanly
        open_m = (mask.unsqueeze(1) & self.outcome_bits.unsqueeze(0)) == 0  # [B, M]
        leaf_vals = leaf_vals.masked_fill(~open_m.unsqueeze(2), -1e9)
        return leaf_vals

    @torch.no_grad()
    def eval_stage2_leaves(
        self,
        net: MaxiWinNet,
        mask: torch.Tensor,          # [B] int32
        upper: torch.Tensor,         # [B] int32
        score: torch.Tensor,         # [B] int32 (banked score + bonus)
        rolls_in_hand: torch.Tensor, # [B] int64
        opp_ctx: dict[str, torch.Tensor],
        use_residual: bool = True,
    ) -> torch.Tensor:
        """Compute `leaf_vals[B, M, R_max]` = `P(win)` using deduplicated SheetEncoder + batched residual head."""
        B = mask.shape[0]
        M = self.tables.n_outcomes
        S = self.n_sheet_trans
        R_max = int(rolls_in_hand.max().item())

        # Step 1: Run SheetEncoder ONLY on active deduplicated (b, s, k) sheet transitions (<=56 * R)
        open_s = (mask.unsqueeze(1) & self.sheet_trans_bits.unsqueeze(0)) == 0
        k_grid = torch.arange(R_max, device=self.device, dtype=torch.int64)
        valid_k = k_grid.unsqueeze(0) < rolls_in_hand.unsqueeze(1)
        active_s = open_s.unsqueeze(2) & valid_k.unsqueeze(1)  # [B, S, R_max]

        bs, ss, ks = active_s.nonzero(as_tuple=True)
        nm_s = mask[bs] | self.sheet_trans_bits[ss]
        nu_s = (upper[bs] + self.sheet_trans_upper_add[ss]).clamp(max=BONUS_TARGET)
        is_term_s = (nm_s == FULL_MASK)
        ne_s = torch.where(is_term_s, torch.zeros_like(ks, dtype=torch.int32), ks.to(torch.int32))

        emb_flat, probs_flat, ev_flat = net.encoder.remaining_probs(nm_s, nu_s, ne_s)

        # Store flat index of each active (b, s, k) so active outcomes can gather directly!
        s_lookup = torch.full((B, S, R_max), -1, device=self.device, dtype=torch.int64)
        s_lookup[bs, ss, ks] = torch.arange(bs.shape[0], device=self.device, dtype=torch.int64)

        # Step 2: Gather active (b, m, k) outcomes in VRAM-safe chunks
        open_m = (mask.unsqueeze(1) & self.outcome_bits.unsqueeze(0)) == 0
        active_m = open_m.unsqueeze(2) & valid_k.unsqueeze(1)  # [B, M, R_max]
        bm, mm, km = active_m.nonzero(as_tuple=True)

        opp_eq = opp_ctx["opp_equity"]  # [B, N_BINS]
        opp_eq_pad = F.pad(opp_eq, (0, N_BINS + 1), value=1.0)
        bin_idx = torch.arange(N_BINS, device=self.device, dtype=torch.int64).unsqueeze(0)
        atoms = net.encoder.atoms

        n_active = bm.shape[0]
        win_flat = torch.empty(n_active, device=self.device, dtype=torch.float32)
        chunk_size = 65536

        for start in range(0, n_active, chunk_size):
            end = min(start + chunk_size, n_active)
            bm_c = bm[start:end]
            mm_c = mm[start:end]
            km_c = km[start:end]

            flat_s_idx = s_lookup[bm_c, self.outcome_to_sheet_trans[mm_c], km_c]
            my_rem_probs = probs_flat[flat_s_idx]

            # Immediate gain and new total score for each active (b, m, k)
            u_b = upper[bm_c]
            pts_m = self.outcome_score[mm_c]
            cross_bonus = self.outcome_is_upper[mm_c] & (u_b < BONUS_TARGET) & ((u_b + pts_m) >= BONUS_TARGET)
            new_score = score[bm_c] + pts_m + cross_bonus.to(torch.int32) * BONUS_POINTS

            # Closed-form analytical win prob prior P_dist(win)
            s_pos = new_score.to(torch.float32).clamp(0.0, float(MAX_SCORE)) / float(BIN_STEP)
            lo = torch.floor(s_pos).to(torch.int64)
            frac = (s_pos - lo.to(torch.float32)).unsqueeze(-1)
            g_lo = lo.unsqueeze(-1) + bin_idx
            row_idx = bm_c.unsqueeze(-1).expand(-1, N_BINS)
            eq_shifted = (1.0 - frac) * opp_eq_pad[row_idx, g_lo] + frac * opp_eq_pad[row_idx, g_lo + 1]
            p_dist = (my_rem_probs * eq_shifted).sum(dim=-1).clamp(1e-5, 1.0 - 1e-5)

            if not use_residual:
                win_flat[start:end] = p_dist
            else:
                my_embed = emb_flat[flat_s_idx]
                my_ev = ev_flat[flat_s_idx]
                my_mask = nm_s[flat_s_idx]

                my_exp = new_score.to(torch.float32) + my_ev
                my_var = (my_rem_probs * (atoms - my_ev.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0)
                my_std = torch.sqrt(my_var + 1e-4)
                my_open = (((my_mask.to(torch.int64).unsqueeze(-1) >> self.cell_shifts) & 1) == 0).sum(dim=-1).to(torch.float32)

                logit_prior = torch.logit(p_dist)
                ctx_scalars = torch.stack(
                    [
                        logit_prior.clamp(-8.0, 8.0) / 4.0,
                        p_dist,
                        ((my_exp - opp_ctx["max_opp_exp"][bm_c]) / 100.0).clamp(-4.0, 4.0),
                        ((new_score.to(torch.float32) - opp_ctx["max_opp_score"][bm_c]) / 100.0).clamp(-4.0, 4.0),
                        my_std / 100.0,
                        opp_ctx["max_opp_std"][bm_c] / 100.0,
                        (opp_ctx["n_opps"][bm_c] - 1.0) / 3.0,
                        my_open / 20.0,
                        (my_open - opp_ctx["mean_opp_turns"][bm_c]) / 20.0,
                    ],
                    dim=-1,
                )
                res_in = torch.cat(
                    [
                        my_embed,
                        opp_ctx["opp_mean_pool"][bm_c],
                        opp_ctx["opp_max_pool"][bm_c],
                        ctx_scalars,
                    ],
                    dim=-1,
                )
                delta = net.res_out(net.res_net(res_in)).squeeze(-1).clamp(-6.0, 6.0)
                win_flat[start:end] = torch.sigmoid(logit_prior + delta)

        leaf_vals = torch.full((B, M, R_max), -1e9, device=self.device, dtype=torch.float32)
        leaf_vals[bm, mm, km] = win_flat
        return leaf_vals

    @torch.no_grad()
    def solve_turns(
        self,
        leaf_vals: torch.Tensor,     # [B, M, R_max]
        mask: torch.Tensor,          # [B] int32
        rolls_in_hand: torch.Tensor, # [B] int64
    ) -> TurnSolution:
        """Exact backward Expectimax DP over all 462 rolls and 0..R_max-1 banked rolls."""
        B = mask.shape[0]
        R_max = leaf_vals.shape[2]
        open_cells = ((mask.unsqueeze(1) & self.cell_bits.unsqueeze(0)) == 0)  # [B, 20]

        v_roll = torch.empty((R_max, B, 462), device=self.device, dtype=torch.float32)
        score_val = torch.empty((R_max, B, 462), device=self.device, dtype=torch.float32)
        best_cell = torch.empty((R_max, B, 462), device=self.device, dtype=torch.int64)
        ev_hold = torch.zeros((R_max, B, 462), device=self.device, dtype=torch.float32)
        best_hold_val = torch.full((R_max, B, 462), -1e9, device=self.device, dtype=torch.float32)
        best_hold_id = torch.zeros((R_max, B, 462), device=self.device, dtype=torch.int64)

        for k in range(R_max):
            # Map leaf outcomes [B, M] -> [B, 462, 20]
            c_vals = leaf_vals[:, :, k][:, self.roll_cell_to_outcome]
            c_vals = c_vals.masked_fill(~open_cells.unsqueeze(1), -1e9)
            s_val_k, b_cell_k = c_vals.max(dim=-1)
            score_val[k] = s_val_k
            best_cell[k] = b_cell_k

            if k == 0:
                v_roll[0] = s_val_k
            else:
                # Exact reroll expectation: EV_hold[b, h] = sum_r' T[h, r'] * V_roll[k-1, b, r']
                ev_h = v_roll[k - 1] @ self.t_hold_to_roll_T  # [B, 462]
                ev_hold[k] = ev_h
                cand_h = ev_h[:, self.roll_to_holds]           # [B, 462, max_holds]
                bh_val, bh_pos = cand_h.max(dim=-1)            # [B, 462]
                bh_id = self.roll_to_holds[
                    torch.arange(462, device=self.device).unsqueeze(0).expand(B, -1),
                    bh_pos,
                ]
                best_hold_val[k] = bh_val
                best_hold_id[k] = bh_id
                v_roll[k] = torch.maximum(s_val_k, bh_val)

        # Start-of-turn Expectimax value (before the mandatory first roll)
        b_idx = torch.arange(B, device=self.device)
        k0 = (rolls_in_hand - 1).clamp(min=0, max=R_max - 1)
        v_start = (v_roll[k0, b_idx] * self.p0.unsqueeze(0)).sum(dim=-1)

        return TurnSolution(
            v_roll=v_roll,
            score_val=score_val,
            best_cell=best_cell,
            ev_hold=ev_hold,
            best_hold_val=best_hold_val,
            best_hold_id=best_hold_id,
            v_turn_start=v_start,
        )

    @torch.no_grad()
    def simulate_turns(
        self,
        sol: TurnSolution,
        leaf_vals: torch.Tensor,     # [B, M, R_max]
        mask: torch.Tensor,          # [B] int32
        upper: torch.Tensor,         # [B] int32
        score: torch.Tensor,         # [B] int32
        rolls_in_hand: torch.Tensor, # [B] int64
        explore_eps: float = 0.0,
        score_temp: float = 0.0,
    ) -> TurnRollout:
        """Roll out one full Maxi Yatzy turn per game in batch `B` using exact dice sampling."""
        B = mask.shape[0]
        b_idx = torch.arange(B, device=self.device)
        open_cells = ((mask.unsqueeze(1) & self.cell_bits.unsqueeze(0)) == 0)

        # Sample initial 6-dice roll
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

            # Decide whether to score now or reroll
            do_score = (ak == 0) | (s_val >= h_val)
            if explore_eps > 0.0:
                # Occasionally flip score-vs-reroll when k > 0 for exploration
                flip = (ak > 0) & (torch.rand(ab.shape[0], device=self.device) < explore_eps * 0.5)
                do_score = torch.where(flip, ~do_score, do_score)

            # Process games that score now
            if do_score.any():
                sb = ab[do_score]
                sk = ak[do_score]
                sr = ar[do_score]
                if score_temp > 0.0:
                    # Boltzmann exploration over open cells
                    out_idx = self.roll_cell_to_outcome[sr]  # [Ns, 20]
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

            # Process games that reroll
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
