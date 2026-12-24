"""TURID Stage 2: Exact Target-Uncertainty Bellman + Transition-Balanced Self-Play.

Loads the frozen Stage-1 `TuridSheetEncoder` (~494+ EV + Exact Distributional Bellman)
into `TuridNet`, keeps the encoder 100% FROZEN (preventing drift and enabling 100x faster
cached-feature SGD), and trains the Twin-Head Residual Win Network in two phases:

Phase 2A — Zero-Variance Exact Target-Bellman:
  2A-1: Bottom-Up Sweep (`my_open = 1 -> 20`) with exact 25/25/25/25% K-balance across
        2P-5P and exact integer finished-opponent endgames.
  2A-2: On-Policy Exact Target-Bellman Refinement on real transition-balanced 2P-5P games.

Phase 2B — Closed-Loop Transition-Balanced Multiplayer Self-Play:
  - Fine-tunes on closed-loop 2P-5P games (`games_per_k = {2:48, 3:32, 4:22, 5:16}`)
    blending next-turn closed-loop Expectimax backup (`0.65`) + realized win equity (`0.35`),
    with leak-free mixed-game handling (only recording hero seat 0 in mixed Max-EV games),
    independent Twin-Head minibatch diversity, and smooth early-turn residual regularization.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import sys
import time
from pathlib import Path


def _set_keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = (0x80000000 | 0x00000001) if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass

import torch
import torch.nn.functional as F

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from maxi_rules import BONUS_POINTS, BONUS_TARGET, FULL_MASK, N_CELLS, ROLLS_PER_TURN
from turid.dp import TuridDPEngine
from turid.model import TARGET_FEAT_DIM, TuridNet
from turid.train_stage1 import sample_states_at_open_count

MAX_OPPS = 4
BALANCED_GAMES_PER_K = {2: 48, 3: 32, 4: 22, 5: 16}


class CachedWinBuffer:
    """Stores pre-encoded `(res_in, p_dist, my_open, target_win)` for ultra-fast frozen-encoder SGD."""

    def __init__(self, capacity: int, in_dim: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.res_in = torch.zeros((capacity, in_dim), dtype=torch.float32, device=device)
        self.p_dist = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.my_open = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.target_win = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        res_in: torch.Tensor,
        p_dist: torch.Tensor,
        my_open: torch.Tensor,
        target_win: torch.Tensor,
    ) -> None:
        n = res_in.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self.res_in.copy_(res_in[-self.capacity:])
            self.p_dist.copy_(p_dist[-self.capacity:])
            self.my_open.copy_(my_open[-self.capacity:])
            self.target_win.copy_(target_win[-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.res_in[self.ptr:end] = res_in
            self.p_dist[self.ptr:end] = p_dist
            self.my_open[self.ptr:end] = my_open
            self.target_win[self.ptr:end] = target_win
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.res_in[self.ptr:] = res_in[:first]
            self.p_dist[self.ptr:] = p_dist[:first]
            self.my_open[self.ptr:] = my_open[:first]
            self.target_win[self.ptr:] = target_win[:first]
            self.res_in[:rem] = res_in[first:]
            self.p_dist[:rem] = p_dist[first:]
            self.my_open[:rem] = my_open[first:]
            self.target_win[:rem] = target_win[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.res_in[idx], self.p_dist[idx], self.my_open[idx], self.target_win[idx]


def compute_win_equities(final_scores: torch.Tensor) -> torch.Tensor:
    best = final_scores.max(dim=1, keepdim=True).values
    is_win = (final_scores == best).to(torch.float32)
    return is_win / is_win.sum(dim=1, keepdim=True)


def gather_opponents(
    masks: torch.Tensor,
    uppers: torch.Tensor,
    extras: torch.Tensor,
    scores: torch.Tensor,
    seat: int,
):
    B, K = masks.shape
    device = masks.device
    opp_seats = [j for j in range(K) if j != seat]
    n_opps = len(opp_seats)

    o_mask = torch.zeros((B, MAX_OPPS), dtype=torch.int32, device=device)
    o_upper = torch.zeros((B, MAX_OPPS), dtype=torch.int32, device=device)
    o_extra = torch.zeros((B, MAX_OPPS), dtype=torch.int32, device=device)
    o_score = torch.zeros((B, MAX_OPPS), dtype=torch.int32, device=device)
    o_valid = torch.zeros((B, MAX_OPPS), dtype=torch.bool, device=device)

    idx = torch.tensor(opp_seats, device=device, dtype=torch.int64)
    o_mask[:, :n_opps] = masks[:, idx]
    o_upper[:, :n_opps] = uppers[:, idx]
    o_extra[:, :n_opps] = extras[:, idx]
    o_score[:, :n_opps] = scores[:, idx]
    o_valid[:, :n_opps] = True
    return o_mask, o_upper, o_extra, o_score, o_valid


@torch.no_grad()
def sample_synthetic_target_scenarios(
    net: TuridNet,
    my_open: int,
    n: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Generate `n` K-balanced (25% each for 2P-5P) multiplayer scenarios at exact `my_open`."""
    my_m, my_u, my_e = sample_states_at_open_count(my_open, n, device)
    _, my_ev = net.encoder.forward_ev(my_m, my_u, my_e)

    if my_open >= N_CELLS:
        my_s = torch.zeros(n, dtype=torch.int32, device=device)
    else:
        prog = ((N_CELLS - my_open) / float(N_CELLS)) ** 0.5
        base = (494.0 - my_ev) + torch.randn(n, device=device) * (62.0 * prog)
        min_s = my_u.to(torch.float32) + (my_u >= BONUS_TARGET).to(torch.float32) * float(BONUS_POINTS)
        my_s = torch.maximum(base, min_s).clamp(0.0, 620.0).round().to(torch.int32)

    # Exact uniform 25% each for n_opps in {1, 2, 3, 4} (2P, 3P, 4P, 5P)
    n_opps = torch.randint(1, MAX_OPPS + 1, (n,), device=device)
    slot_ids = torch.arange(MAX_OPPS, device=device).unsqueeze(0)
    o_valid = slot_ids < n_opps.unsqueeze(1)  # [n, 4]

    o_mask = torch.zeros((n, MAX_OPPS), dtype=torch.int32, device=device)
    o_upper = torch.zeros((n, MAX_OPPS), dtype=torch.int32, device=device)
    o_extra = torch.zeros((n, MAX_OPPS), dtype=torch.int32, device=device)
    o_score = torch.zeros((n, MAX_OPPS), dtype=torch.int32, device=device)

    # Sample opponents per regime: same turn, 1 turn ahead, or finished
    for j in range(MAX_OPPS):
        if my_open >= N_CELLS:
            # Turn 1: opponent either hasn't gone (20) or just finished turn 1 (19)
            use_19 = torch.rand(n, device=device) < 0.50
            m19, u19, e19 = sample_states_at_open_count(N_CELLS - 1, n, device)
            _, ev19 = net.encoder.forward_ev(m19, u19, e19)
            s19 = (494.0 - ev19 + torch.randn(n, device=device) * 18.0).clamp(0.0, 120.0).round().to(torch.int32)
            o_mask[:, j] = torch.where(use_19, m19, torch.zeros_like(m19))
            o_upper[:, j] = torch.where(use_19, u19, torch.zeros_like(u19))
            o_extra[:, j] = torch.where(use_19, e19, torch.zeros_like(e19))
            o_score[:, j] = torch.where(use_19, s19, torch.zeros_like(s19))
        else:
            m_same, u_same, e_same = sample_states_at_open_count(my_open, n, device)
            _, ev_same = net.encoder.forward_ev(m_same, u_same, e_same)
            prog_s = ((N_CELLS - my_open) / float(N_CELLS)) ** 0.5
            s_same = (494.0 - ev_same + torch.randn(n, device=device) * (62.0 * prog_s))
            min_ss = u_same.to(torch.float32) + (u_same >= BONUS_TARGET).to(torch.float32) * float(BONUS_POINTS)
            s_same = torch.maximum(s_same, min_ss).clamp(0.0, 620.0).round().to(torch.int32)

            if my_open > 1:
                m_prev, u_prev, e_prev = sample_states_at_open_count(my_open - 1, n, device)
                _, ev_prev = net.encoder.forward_ev(m_prev, u_prev, e_prev)
                prog_p = ((N_CELLS - (my_open - 1)) / float(N_CELLS)) ** 0.5
                s_prev = (494.0 - ev_prev + torch.randn(n, device=device) * (62.0 * prog_p))
                min_sp = u_prev.to(torch.float32) + (u_prev >= BONUS_TARGET).to(torch.float32) * float(BONUS_POINTS)
                s_prev = torch.maximum(s_prev, min_sp).clamp(0.0, 620.0).round().to(torch.int32)
            else:
                m_prev = torch.full((n,), FULL_MASK, dtype=torch.int32, device=device)
                u_prev = torch.full((n,), BONUS_TARGET, dtype=torch.int32, device=device)
                e_prev = torch.zeros(n, dtype=torch.int32, device=device)
                s_prev = (my_s.to(torch.float32) + my_ev + torch.randn(n, device=device) * 70.0).clamp(150.0, 630.0).round().to(torch.int32)

            # Finished opponent centered near hero expected total to cover tight leading/trailing endgames
            m_fin = torch.full((n,), FULL_MASK, dtype=torch.int32, device=device)
            u_fin = torch.full((n,), BONUS_TARGET, dtype=torch.int32, device=device)
            e_fin = torch.zeros(n, dtype=torch.int32, device=device)
            s_fin = (my_s.to(torch.float32) + my_ev + torch.randn(n, device=device) * 75.0).clamp(150.0, 630.0).round().to(torch.int32)

            r = torch.rand(n, device=device)
            use_fin = (r < 0.15) if my_open <= 8 else (r < 0.05)
            use_prev = (~use_fin) & (r < 0.55)
            o_mask[:, j] = torch.where(use_fin, m_fin, torch.where(use_prev, m_prev, m_same))
            o_upper[:, j] = torch.where(use_fin, u_fin, torch.where(use_prev, u_prev, u_same))
            o_extra[:, j] = torch.where(use_fin, e_fin, torch.where(use_prev, e_prev, e_same))
            o_score[:, j] = torch.where(use_fin, s_fin, torch.where(use_prev, s_prev, s_same))

    return {
        "my_mask": my_m,
        "my_upper": my_u,
        "my_extra": my_e,
        "my_score": my_s,
        "opp_mask": o_mask,
        "opp_upper": o_upper,
        "opp_extra": o_extra,
        "opp_score": o_score,
        "opp_valid": o_valid,
    }


@torch.no_grad()
def compute_exact_target_bellman_batch(
    dp: TuridDPEngine,
    policy_net: TuridNet,
    target_net: TuridNet,
    scen: dict[str, torch.Tensor],
    chunk_size: int = 128,
    max_rolls_cap: int = 16,
    double_expectimax: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute pre-encoded `(res_in, p_dist, my_open, exact_bellman_win)` for `scen`."""
    n = scen["my_mask"].shape[0]
    device = dp.device
    in_dim = policy_net.embed_dim + TARGET_FEAT_DIM

    all_res_in = torch.empty((n, in_dim), dtype=torch.float32, device=device)
    all_p_dist = torch.empty(n, dtype=torch.float32, device=device)
    all_open = torch.empty(n, dtype=torch.float32, device=device)
    all_tgt = torch.empty(n, dtype=torch.float32, device=device)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        m = scen["my_mask"][start:end]
        u = scen["my_upper"][start:end]
        e = scen["my_extra"][start:end]
        s = scen["my_score"][start:end]
        om = scen["opp_mask"][start:end]
        ou = scen["opp_upper"][start:end]
        oe = scen["opp_extra"][start:end]
        os_ = scen["opp_score"][start:end]
        ov = scen["opp_valid"][start:end]

        opp_ctx = target_net.encode_opponents(om, ou, oe, os_, ov)
        B = m.shape[0]
        g_idx = torch.arange(B, device=device, dtype=torch.int64)
        my_emb, my_probs, my_ev = target_net.encoder.remaining_probs(m, u, e)
        r_in, p_d, m_op, _ = target_net.extract_res_features(my_emb, my_probs, my_ev, m, s, g_idx, opp_ctx)

        rh = (ROLLS_PER_TURN + e).clamp(max=max_rolls_cap).to(torch.int64)
        if double_expectimax and (policy_net is not target_net):
            lv_pol = dp.eval_stage2_leaves(policy_net, m, u, s, rh, opp_ctx, use_residual=True)
            sol_pol = dp.solve_turns(lv_pol, m, rh)
            lv_tgt = dp.eval_stage2_leaves(target_net, m, u, s, rh, opp_ctx, use_residual=True)
            v_tgt = dp.eval_fixed_policy_turns(sol_pol, lv_tgt, rh).clamp(0.0, 1.0)
        else:
            lv_tgt = dp.eval_stage2_leaves(target_net, m, u, s, rh, opp_ctx, use_residual=True)
            sol = dp.solve_turns(lv_tgt, m, rh)
            v_tgt = sol.v_turn_start.clamp(0.0, 1.0)

        all_res_in[start:end] = r_in
        all_p_dist[start:end] = p_d
        all_open[start:end] = m_op
        all_tgt[start:end] = v_tgt

    return all_res_in, all_p_dist, all_open, all_tgt


@torch.no_grad()
def play_mp_games_collect(
    dp: TuridDPEngine,
    actor_net: TuridNet,
    k_players: int,
    batch_size: int,
    mode: str = "closed_loop",  # "open_loop_bellman" or "closed_loop"
    explore_eps: float = 0.0,
    score_temp: float = 0.0,
    td_weight: float = 0.65,
    mix_ev_prob: float = 0.25,
    max_rolls_cap: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate `batch_size` full `k_players` games and return cached `(res_in, p_dist, my_open, target_win)`.

    Leak-free mixed-game handling: in mixed games where seats > 0 play Max-EV, ONLY seat 0
    (TURID hero) transitions are recorded.
    """
    device = dp.device
    masks = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    uppers = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    scores = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    extras = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)

    is_mixed = (torch.rand(batch_size, device=device) < mix_ev_prob) if mix_ev_prob > 0 else torch.zeros(batch_size, dtype=torch.bool, device=device)

    rec_res_in = [[None] * k_players for _ in range(N_CELLS)]
    rec_p_dist = [[None] * k_players for _ in range(N_CELLS)]
    rec_my_open = [[None] * k_players for _ in range(N_CELLS)]
    rec_v_start = [[None] * k_players for _ in range(N_CELLS)]

    b_idx = torch.arange(batch_size, device=device, dtype=torch.int64)

    for rnd in range(N_CELLS):
        for seat in range(k_players):
            o_m, o_u, o_e, o_s, o_v = gather_opponents(masks, uppers, extras, scores, seat)
            opp_ctx = actor_net.encode_opponents(o_m, o_u, o_e, o_s, o_v)
            rh = (ROLLS_PER_TURN + extras[:, seat]).clamp(max=max_rolls_cap).to(torch.int64)

            if mode == "open_loop_bellman":
                # Record start-of-turn state with its exact 1-turn Bellman backup
                my_emb, my_probs, my_ev = actor_net.encoder.remaining_probs(masks[:, seat], uppers[:, seat], extras[:, seat])
                r_in, p_d, m_op, _ = actor_net.extract_res_features(
                    my_emb, my_probs, my_ev, masks[:, seat], scores[:, seat], b_idx, opp_ctx
                )
                rec_res_in[rnd][seat] = r_in
                rec_p_dist[rnd][seat] = p_d
                rec_my_open[rnd][seat] = m_op

            leaf_vals = dp.eval_stage2_leaves(
                actor_net, masks[:, seat], uppers[:, seat], scores[:, seat], rh, opp_ctx, use_residual=True
            )
            sol = dp.solve_turns(leaf_vals, masks[:, seat], rh)
            rec_v_start[rnd][seat] = sol.v_turn_start.clamp(0.0, 1.0)

            if seat > 0 and is_mixed.any():
                ev_leaves = dp.eval_stage1_ev_leaves(actor_net.encoder, masks[:, seat], uppers[:, seat], rh)
                ev_sol = dp.solve_turns(ev_leaves, masks[:, seat], rh)
                r_act = dp.simulate_turns(sol, leaf_vals, masks[:, seat], uppers[:, seat], scores[:, seat], rh, explore_eps, score_temp)
                r_ev = dp.simulate_turns(ev_sol, ev_leaves, masks[:, seat], uppers[:, seat], scores[:, seat], rh, 0.0, 0.0)
                new_m = torch.where(is_mixed, r_ev.new_mask, r_act.new_mask)
                new_u = torch.where(is_mixed, r_ev.new_upper, r_act.new_upper)
                new_s = torch.where(is_mixed, r_ev.new_score, r_act.new_score)
                new_e = torch.where(is_mixed, r_ev.new_extra, r_act.new_extra)
            else:
                ro = dp.simulate_turns(sol, leaf_vals, masks[:, seat], uppers[:, seat], scores[:, seat], rh, explore_eps, score_temp)
                new_m, new_u, new_s, new_e = ro.new_mask, ro.new_upper, ro.new_score, ro.new_extra

            masks[:, seat] = new_m
            uppers[:, seat] = new_u
            scores[:, seat] = new_s
            extras[:, seat] = new_e

            if mode == "closed_loop" and rnd < N_CELLS - 1:
                # Record non-terminal afterstate (rnd == 19 afterstates are terminal FULL_MASK with exact delta=0)
                my_emb, my_probs, my_ev = actor_net.encoder.remaining_probs(new_m, new_u, new_e)
                r_in, p_d, m_op, _ = actor_net.extract_res_features(
                    my_emb, my_probs, my_ev, new_m, new_s, b_idx, opp_ctx
                )
                rec_res_in[rnd][seat] = r_in
                rec_p_dist[rnd][seat] = p_d
                rec_my_open[rnd][seat] = m_op

    equities = compute_win_equities(scores)
    res_list, pd_list, op_list, tgt_list = [], [], [], []

    for rnd in range(N_CELLS):
        for seat in range(k_players):
            if mode == "closed_loop" and rnd == N_CELLS - 1:
                continue  # terminal FULL_MASK has exact delta=0
            keep = torch.ones(batch_size, dtype=torch.bool, device=device) if seat == 0 else (~is_mixed)
            if not keep.any():
                continue

            if mode == "open_loop_bellman":
                tgt = rec_v_start[rnd][seat]
            else:
                z = equities[:, seat]
                v_next = rec_v_start[rnd + 1][seat]
                tgt = (1.0 - td_weight) * z + td_weight * v_next

            res_list.append(rec_res_in[rnd][seat][keep])
            pd_list.append(rec_p_dist[rnd][seat][keep])
            op_list.append(rec_my_open[rnd][seat][keep])
            tgt_list.append(tgt[keep])

    return (
        torch.cat(res_list, dim=0),
        torch.cat(pd_list, dim=0),
        torch.cat(op_list, dim=0),
        torch.cat(tgt_list, dim=0),
    )


@torch.no_grad()
def evaluate_turid_vs_ev(
    dp: TuridDPEngine,
    net: TuridNet,
    k_players: int,
    games_per_seat: int = 200,
    use_residual: bool = True,
    max_rolls_cap: int = 16,
    max_batch: int = 64,
) -> dict[str, float]:
    """Seat-balanced arena: 1 TURID agent vs (K-1) TURID-MaxEV (~495 EV) agents."""
    net.eval()
    device = dp.device
    total_eq = 0.0
    total_games = 0
    hero_scores, ev_scores = [], []

    for hero_seat in range(k_players):
        rem = games_per_seat
        while rem > 0:
            B = min(rem, max_batch)
            rem -= B
            masks = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            uppers = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            scores = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            extras = torch.zeros((B, k_players), dtype=torch.int32, device=device)

            for _rnd in range(N_CELLS):
                for seat in range(k_players):
                    rh = (ROLLS_PER_TURN + extras[:, seat]).clamp(max=max_rolls_cap).to(torch.int64)
                    if seat == hero_seat:
                        o_m, o_u, o_e, o_s, o_v = gather_opponents(masks, uppers, extras, scores, seat)
                        opp_ctx = net.encode_opponents(o_m, o_u, o_e, o_s, o_v)
                        lv = dp.eval_stage2_leaves(net, masks[:, seat], uppers[:, seat], scores[:, seat], rh, opp_ctx, use_residual=use_residual)
                    else:
                        lv = dp.eval_stage1_ev_leaves(net.encoder, masks[:, seat], uppers[:, seat], rh)
                    sol = dp.solve_turns(lv, masks[:, seat], rh)
                    ro = dp.simulate_turns(sol, lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh)
                    masks[:, seat] = ro.new_mask
                    uppers[:, seat] = ro.new_upper
                    scores[:, seat] = ro.new_score
                    extras[:, seat] = ro.new_extra

            eq = compute_win_equities(scores)[:, hero_seat]
            total_eq += float(eq.sum().item())
            total_games += B
            hero_scores.append(scores[:, hero_seat].to(torch.float32))
            others = [j for j in range(k_players) if j != hero_seat]
            ev_scores.append(scores[:, others].to(torch.float32).reshape(-1))

    win_rate = 100.0 * total_eq / total_games
    par_rate = 100.0 / k_players
    hs = torch.cat(hero_scores)
    es = torch.cat(ev_scores)
    return {
        "win_rate": win_rate,
        "edge": win_rate - par_rate,
        "hero_mean": float(hs.mean().item()),
        "hero_std": float(hs.std().item()),
        "ev_mean": float(es.mean().item()),
        "ev_std": float(es.std().item()),
        "games": total_games,
    }


def sgd_step_twin_heads(
    net: TuridNet,
    buf: CachedWinBuffer,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    delta_reg: float,
    extra_batch=None,
) -> tuple[float, float]:
    """Train `head1` and `head2` on independent minibatch samples for ensemble diversity."""
    net.train()
    if extra_batch is not None:
        r1, p1, o1, t1 = extra_batch[0]
        r2, p2, o2, t2 = extra_batch[1]
    else:
        r1, p1, o1, t1 = buf.sample(batch_size)
        r2, p2, o2, t2 = buf.sample(batch_size)

    lp1 = torch.logit(p1.clamp(1e-5, 1.0 - 1e-5))
    lp2 = torch.logit(p2.clamp(1e-5, 1.0 - 1e-5))

    d1 = net.head1(r1)
    d2 = net.head2(r2)
    w1 = torch.sigmoid(lp1 + d1).clamp(1e-5, 1.0 - 1e-5)
    w2 = torch.sigmoid(lp2 + d2).clamp(1e-5, 1.0 - 1e-5)

    bce1 = F.binary_cross_entropy(w1, t1.clamp(0.0, 1.0))
    bce2 = F.binary_cross_entropy(w2, t2.clamp(0.0, 1.0))

    # Smooth early-turn residual regularization (stronger when my_open is high, lighter in endgame)
    rw1 = delta_reg * (1.0 + 3.0 * (o1 / 20.0).pow(2))
    rw2 = delta_reg * (1.0 + 3.0 * (o2 / 20.0).pow(2))
    reg = 0.5 * ((rw1 * d1.pow(2)).mean() + (rw2 * d2.pow(2)).mean())

    loss = 0.5 * (bce1 + bce2) + reg
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(net.head1.parameters()) + list(net.head2.parameters()), 2.0)
    optimizer.step()
    mean_abs_d = 0.5 * (float(d1.abs().mean().item()) + float(d2.abs().mean().item()))
    return 0.5 * (float(bce1.item()) + float(bce2.item())), mean_abs_d


def main() -> None:
    parser = argparse.ArgumentParser(description="TURID Stage 2: Exact Target-Bellman + Balanced Self-Play")
    parser.add_argument("--stage1", type=str, default="checkpoints/turid_stage1_best.pt")
    parser.add_argument("--sweep-states", type=int, default=1536, help="Scenarios per open_count level in Phase 2A-1")
    parser.add_argument("--sweep-steps", type=int, default=100, help="SGD steps per level in Phase 2A-1")
    parser.add_argument("--onpolicy-2a-iters", type=int, default=45, help="On-policy exact Target-Bellman iters (2A-2)")
    parser.add_argument("--selfplay-iters", type=int, default=160, help="Closed-loop self-play iters (2B)")
    parser.add_argument("--grad-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--res-dim", type=int, default=160)
    parser.add_argument("--delta-reg", type=float, default=3e-4, help="L2 regularization on residual logit delta")
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-games-per-seat", type=int, default=200)
    parser.add_argument("--out", type=str, default="checkpoints/turid_stage2_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"TURID Stage 2 on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    base_dir = Path(__file__).resolve().parent
    s1_path = base_dir / args.stage1
    ckpt = torch.load(s1_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    dp = TuridDPEngine(device)
    net = TuridNet(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        dist_hidden=cfg["dist_hidden"],
        res_dim=args.res_dim,
    ).to(device)
    net.encoder.load_state_dict(ckpt["encoder"])

    # Freeze Stage-1 encoder 100% permanently during Stage 2
    for p in net.encoder.parameters():
        p.requires_grad_(False)
    net.encoder.eval()

    head_params = list(net.head1.parameters()) + list(net.head2.parameters())
    out_path = base_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Loaded frozen TURID Stage-1 encoder from {s1_path} (solo EV={ckpt.get('best_mean', 0.0):.2f})", flush=True)

    # Zero-Shot Arena (TURID Step-0 analytical prior P_dist vs ~495 Max-EV!)
    print("\n--- Zero-Shot TURID Stage-1 Analytical Prior vs TURID-MaxEV Arena ---", flush=True)
    zs_edges = []
    zs_stats = {}
    for k in (2, 3, 4, 5):
        st = evaluate_turid_vs_ev(dp, net, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=False)
        zs_edges.append(st["edge"])
        zs_stats[f"{k}p"] = st
        print(
            f"  {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
            f"turid={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}",
            flush=True,
        )
    best_avg_edge = sum(zs_edges) / len(zs_edges)
    print(f"  ZERO-SHOT AVG EDGE vs ~495 EV: {best_avg_edge:+.2f}%", flush=True)

    # Save zero-shot baseline first so best checkpoint is guaranteed >= zero-shot
    def save_ckpt(path: Path, avg_edge: float, arena_stats: dict, phase_tag: str) -> None:
        torch.save(
            {
                "model": net.state_dict(),
                "config": {
                    "hidden_dim": cfg["hidden_dim"],
                    "embed_dim": cfg["embed_dim"],
                    "n_blocks": cfg["n_blocks"],
                    "dist_hidden": cfg["dist_hidden"],
                    "res_dim": args.res_dim,
                },
                "avg_edge": avg_edge,
                "best_avg_edge": max(best_avg_edge, avg_edge),
                "arena_stats": arena_stats,
                "phase": phase_tag,
            },
            path,
        )

    save_ckpt(out_path, best_avg_edge, zs_stats, "zero_shot")

    in_dim = net.embed_dim + TARGET_FEAT_DIM
    buf = CachedWinBuffer(args.buffer_size, in_dim, device)

    # =====================================================================
    # PHASE 2A-1: Bottom-Up Exact Target-Bellman Sweep (my_open = 1 -> 20)
    # =====================================================================
    if args.sweep_states > 0:
        print(f"\n--- Phase 2A-1: Bottom-Up Exact Target-Bellman Sweep (c = 1..20, balanced 2P-5P) ---", flush=True)
        target_net = copy.deepcopy(net).to(device)
        target_net.eval()
        opt_2a1 = torch.optim.AdamW(head_params, lr=1.0e-3, weight_decay=1e-4)

        for c in range(1, N_CELLS + 1):
            target_net.load_state_dict(net.state_dict())
            target_net.eval()
            n_c = 512 if c == N_CELLS else args.sweep_states
            scen = sample_synthetic_target_scenarios(net, c, n_c, device)
            r_c, p_c, o_c, t_c = compute_exact_target_bellman_batch(
                dp, target_net, target_net, scen, chunk_size=128, double_expectimax=False
            )
            buf.add(r_c, p_c, o_c, t_c)

            bce_sum = 0.0
            d_sum = 0.0
            for _ in range(args.sweep_steps):
                bs_cur = args.batch_size // 2 if buf.size > n_c else args.batch_size
                bs_prev = args.batch_size - bs_cur
                pairs = []
                for _h in range(2):
                    ic = torch.randint(0, n_c, (bs_cur,), device=device)
                    br, bp, bo, bt = r_c[ic], p_c[ic], o_c[ic], t_c[ic]
                    if bs_prev > 0 and buf.size > 0:
                        pr, pp, po, pt = buf.sample(bs_prev)
                        br = torch.cat([br, pr]); bp = torch.cat([bp, pp])
                        bo = torch.cat([bo, po]); bt = torch.cat([bt, pt])
                    pairs.append((br, bp, bo, bt))
                bce, md = sgd_step_twin_heads(net, buf, opt_2a1, args.batch_size, args.delta_reg, extra_batch=pairs)
                bce_sum += bce
                d_sum += md

            print(
                f"[2A-1 c={c:2d}/20] bce={bce_sum/args.sweep_steps:.4f} |delta|={d_sum/args.sweep_steps:.3f} "
                f"buf={buf.size:6d} ({time.time() - t0:.1f}s)",
                flush=True,
            )

        # Evaluate after Phase 2A-1
        print("\n  >>> ARENA EVAL AFTER PHASE 2A-1 (Bottom-Up Exact Target-Bellman):", flush=True)
        edges, stats_2a1 = [], {}
        for k in (2, 3, 4, 5):
            st = evaluate_turid_vs_ev(dp, net, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=True)
            edges.append(st["edge"]); stats_2a1[f"{k}p"] = st
            print(
                f"      {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
                f"turid={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}",
                flush=True,
            )
        avg_2a1 = sum(edges) / len(edges)
        marker = ""
        if avg_2a1 > best_avg_edge:
            best_avg_edge = avg_2a1
            save_ckpt(out_path, avg_2a1, stats_2a1, "phase_2a1")
            marker = " *BEST*"
        print(f"      AVG EDGE vs ~495 EV: {avg_2a1:+.2f}%{marker}", flush=True)

    # =====================================================================
    # PHASE 2A-2: On-Policy Exact Target-Bellman on Real Balanced 2P-5P Games
    # =====================================================================
    print(f"\n--- Phase 2A-2: On-Policy Exact Target-Bellman Refinement ({args.onpolicy_2a_iters} iters) ---", flush=True)
    actor_net = copy.deepcopy(net).to(device)
    actor_net.eval()
    opt_2a2 = torch.optim.AdamW(head_params, lr=4e-4, weight_decay=1e-4)
    sched_2a2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2a2, T_max=args.onpolicy_2a_iters, eta_min=5e-5)

    for it in range(1, args.onpolicy_2a_iters + 1):
        actor_net.eval()
        for k, n_games in BALANCED_GAMES_PER_K.items():
            # Use half batch per iter in 2A-2 for speed (~3.5k exact transitions/iter)
            r_in, p_d, m_op, tgt = play_mp_games_collect(
                dp, actor_net, k_players=k, batch_size=max(8, n_games // 2),
                mode="open_loop_bellman", explore_eps=0.02, score_temp=0.005, mix_ev_prob=0.25,
            )
            buf.add(r_in, p_d, m_op, tgt)

        bce_sum = 0.0
        d_sum = 0.0
        for _ in range(args.grad_steps):
            bce, md = sgd_step_twin_heads(net, buf, opt_2a2, args.batch_size, args.delta_reg)
            bce_sum += bce; d_sum += md
        sched_2a2.step()

        with torch.no_grad():
            for tp, p in zip(actor_net.parameters(), net.parameters()):
                tp.data.mul_(0.90).add_(p.data, alpha=0.10)

        if it == 1 or it % 10 == 0 or it == args.onpolicy_2a_iters:
            print(
                f"[2A-2 {it:3d}/{args.onpolicy_2a_iters}] bce={bce_sum/args.grad_steps:.4f} "
                f"|delta|={d_sum/args.grad_steps:.3f} lr={sched_2a2.get_last_lr()[0]:.2e} "
                f"buf={buf.size:6d} ({time.time() - t0:.1f}s)",
                flush=True,
            )

        if it == args.onpolicy_2a_iters:
            print("\n  >>> ARENA EVAL AFTER PHASE 2A-2 (On-Policy Exact Target-Bellman):", flush=True)
            edges, stats_2a2 = [], {}
            for k in (2, 3, 4, 5):
                st = evaluate_turid_vs_ev(dp, net, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=True)
                edges.append(st["edge"]); stats_2a2[f"{k}p"] = st
                print(
                    f"      {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
                    f"turid={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}",
                    flush=True,
                )
            avg_2a2 = sum(edges) / len(edges)
            marker = ""
            if avg_2a2 > best_avg_edge:
                best_avg_edge = avg_2a2
                save_ckpt(out_path, avg_2a2, stats_2a2, "phase_2a2")
                marker = " *BEST*"
            print(f"      AVG EDGE vs ~495 EV: {avg_2a2:+.2f}%{marker}", flush=True)

    # =====================================================================
    # PHASE 2B: Closed-Loop Transition-Balanced Multiplayer Self-Play
    # =====================================================================
    print(f"\n--- Phase 2B: Closed-Loop Transition-Balanced Self-Play ({args.selfplay_iters} iters) ---", flush=True)
    # Start Phase 2B from best Phase-2A checkpoint
    best_ckpt = torch.load(out_path, map_location=device, weights_only=True)
    net.load_state_dict(best_ckpt["model"])
    actor_net.load_state_dict(net.state_dict())
    actor_net.eval()

    # Fresh closed-loop buffer seeded lightly with 25% of Phase-2A buffer for stability
    cl_buf = CachedWinBuffer(args.buffer_size, in_dim, device)
    if buf.size > 0:
        seed_n = min(25_000, buf.size)
        sr, sp, so, st_ = buf.sample(seed_n)
        cl_buf.add(sr, sp, so, st_)

    opt_2b = torch.optim.AdamW(head_params, lr=2.5e-4, weight_decay=1e-4)
    sched_2b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2b, T_max=args.selfplay_iters, eta_min=2e-5)

    for it in range(1, args.selfplay_iters + 1):
        frac = it / args.selfplay_iters
        explore_eps = max(0.005, 0.03 * (1.0 - frac))
        score_temp = max(0.002, 0.012 * (1.0 - frac))
        td_weight = 0.65

        actor_net.eval()
        for k, n_games in BALANCED_GAMES_PER_K.items():
            r_in, p_d, m_op, tgt = play_mp_games_collect(
                dp, actor_net, k_players=k, batch_size=max(8, n_games // 2),
                mode="closed_loop", explore_eps=explore_eps, score_temp=score_temp,
                td_weight=td_weight, mix_ev_prob=0.25,
            )
            cl_buf.add(r_in, p_d, m_op, tgt)

        bce_sum = 0.0
        d_sum = 0.0
        for _ in range(args.grad_steps):
            bce, md = sgd_step_twin_heads(net, cl_buf, opt_2b, args.batch_size, args.delta_reg)
            bce_sum += bce; d_sum += md
        sched_2b.step()

        with torch.no_grad():
            for tp, p in zip(actor_net.parameters(), net.parameters()):
                tp.data.mul_(0.92).add_(p.data, alpha=0.08)

        if it == 1 or it % 10 == 0:
            print(
                f"[2B {it:3d}/{args.selfplay_iters}] bce={bce_sum/args.grad_steps:.4f} "
                f"|delta|={d_sum/args.grad_steps:.3f} lr={sched_2b.get_last_lr()[0]:.2e} "
                f"buf={cl_buf.size:6d} ({time.time() - t0:.1f}s)",
                flush=True,
            )

        if it % args.eval_every == 0 or it == args.selfplay_iters:
            print(f"  >>> ARENA EVAL (2B iter {it}, {args.eval_games_per_seat} games/seat vs ~495 EV):", flush=True)
            edges, arena_stats = [], {}
            for k in (2, 3, 4, 5):
                st = evaluate_turid_vs_ev(dp, net, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=True)
                edges.append(st["edge"]); arena_stats[f"{k}p"] = st
                print(
                    f"      {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
                    f"turid={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}",
                    flush=True,
                )
            avg_edge = sum(edges) / len(edges)
            latest_path = out_path.with_name(out_path.stem + "_latest" + out_path.suffix)
            save_ckpt(latest_path, avg_edge, arena_stats, f"2b_iter_{it}")
            marker = ""
            if avg_edge > best_avg_edge:
                best_avg_edge = avg_edge
                save_ckpt(out_path, avg_edge, arena_stats, f"2b_iter_{it}")
                marker = " *BEST*"
            print(f"      AVG EDGE across 2P-5P: {avg_edge:+.2f}%{marker}", flush=True)

    print(f"\nTURID Stage 2 complete in {(time.time() - t0)/60.0:.1f} min -> {out_path} (best avg edge={best_avg_edge:+.2f}%)", flush=True)


if __name__ == "__main__":
    _set_keep_awake(True)
    try:
        main()
    finally:
        _set_keep_awake(False)
