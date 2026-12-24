"""TURID Stage 1: Exact Expectimax Bellman + Bottom-Up DAG Curriculum Trainer.

Phase 1A — Exact Expectimax Fitted Value Iteration (`ev_head` + FiLM trunk):
  1A-1: Bottom-Up DAG Sweep (`open_count = 1 -> 20`). Because Maxi Yatzy is an
        acyclic DAG layered by open cells, `open_count = 1` has 100% exact ground-truth
        Expectimax Bellman targets, and each subsequent layer builds cleanly on
        converged lower layers with ZERO dice-sampling variance.
  1A-2: On-Policy Double-Expectimax Refinement. Plays full games under the learned
        policy and regresses visited states (+ exploring partial sheets) onto exact
        zero-variance Double-Expectimax Bellman targets `T^{pi} V_target`.

Phase 1B — Frozen-Backbone Exact 1-Turn Distributional Bellman (`dist_net`):
  - Freezes the entire FiLM trunk, `embed_head`, and `ev_head` so Stage-1A EV
    (targeting ~493-496 vs 496.63 par) is 100% preserved with ZERO degradation.
  - Trains the 131-bin `dist_net` bottom-up (`open_count = 1 -> 20`) and then
    on-policy using Exact 1-Turn Distributional Bellman backups (`T @ dist_roll`).
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from maxi_rules import BONUS_TARGET, FULL_MASK, N_CELLS, ROLLS_PER_TURN
from turid.dp import TuridDPEngine
from turid.model import N_BINS, TuridSheetEncoder, two_hot_encode

# Natural order affinity (slight bias toward realistic mid-game masks when sampling)
CELL_FILL_PRIORITY = [
    0.3, 0.4, 0.5, 0.6, 0.7, 0.8,   # Upper (often filled early/mid)
    0.7, 0.6, 0.4,                  # Pairs
    0.6, 0.5, 0.2,                  # 3/4/5 of a kind
    0.5, 0.5, 0.2,                  # Straights
    0.5, 0.3, 0.2,                  # FH / Castle / Tower
    0.2, 0.0,                       # Chance / Maxi Yatzy (often saved later)
]

CELL_PAR = [
    4.2, 8.4, 12.6, 16.8, 21.0, 25.2,
    11.5, 20.0, 24.0,
    16.5, 21.0, 23.0,
    14.5, 19.0, 17.5,
    25.5, 26.0, 27.5,
    31.0, 58.0,
]


def heuristic_ev(mask: torch.Tensor, upper: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
    device = mask.device
    par = torch.tensor(CELL_PAR, device=device, dtype=torch.float32)
    face_max = torch.tensor([6.0, 12.0, 18.0, 24.0, 30.0, 36.0], device=device, dtype=torch.float32)
    shifts = torch.arange(N_CELLS, device=device, dtype=torch.int64)
    open_b = (((mask.to(torch.int64).unsqueeze(1) >> shifts) & 1) == 0).to(torch.float32)
    ev = (open_b * par).sum(dim=-1)
    max_rem_u = (open_b[:, :6] * face_max).sum(dim=-1)
    u = upper.to(torch.float32)
    can = (u < float(BONUS_TARGET)) & ((u + max_rem_u) >= float(BONUS_TARGET))
    p_bon = torch.sigmoid(((u + max_rem_u * (4.0 / 6.0)) - float(BONUS_TARGET)) / 8.0)
    ev = ev + can.to(torch.float32) * 100.0 * p_bon
    open_cnt = open_b.sum(dim=-1)
    ev = ev + torch.minimum(extra.to(torch.float32), open_cnt * 2.0) * 6.0
    return torch.where(mask == FULL_MASK, torch.zeros_like(ev), ev)


def sample_states_at_open_count(
    open_count: int,
    n: int,
    device: torch.device,
    max_extra_cap: int = 13,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `n` valid Maxi Yatzy states with exact `open_count` in `1..20`."""
    if open_count >= N_CELLS:
        z = torch.zeros(n, dtype=torch.int32, device=device)
        return z, z, z

    # 60% uniform subset of open cells, 40% natural-order biased subset
    scores = torch.rand((n, N_CELLS), device=device)
    prio = torch.tensor(CELL_FILL_PRIORITY, device=device).unsqueeze(0)
    biased = torch.rand((n, N_CELLS), device=device) - 0.65 * prio
    use_biased = (torch.rand(n, device=device) < 0.40).unsqueeze(1)
    key = torch.where(use_biased, biased, scores)

    order = key.argsort(dim=-1)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(N_CELLS, device=device).unsqueeze(0).expand(n, -1))
    is_filled = ranks >= open_count  # exact (20 - open_count) filled bits
    shifts = torch.arange(N_CELLS, device=device, dtype=torch.int32)
    mask = (is_filled.to(torch.int32) << shifts.unsqueeze(0)).sum(dim=-1)

    face_max = torch.tensor([6, 12, 18, 24, 30, 36], device=device, dtype=torch.int32)
    filled_upper = is_filled[:, :6].to(torch.int32)
    max_filled_u = (filled_upper * face_max.unsqueeze(0)).sum(dim=-1).clamp(max=BONUS_TARGET)
    max_rem_u = ((1 - filled_upper) * face_max.unsqueeze(0)).sum(dim=-1)

    # Mix three upper regimes: bonus-achieved, bonus-cliff focused, and uniform
    u_uni = (torch.rand(n, device=device) * (max_filled_u.to(torch.float32) + 1.0)).to(torch.int32)
    par_target = (float(BONUS_TARGET) - max_rem_u.to(torch.float32) * (4.0 / 6.0))
    u_cliff = (par_target + torch.randn(n, device=device) * 14.0).round().to(torch.int32)
    u_cliff = torch.minimum(u_cliff.clamp(min=0), max_filled_u)
    u_done = max_filled_u

    r_u = torch.rand(n, device=device)
    upper = torch.where(
        (r_u < 0.25) & (max_filled_u >= BONUS_TARGET),
        u_done,
        torch.where(r_u < 0.72, u_cliff, u_uni),
    ).clamp(0, BONUS_TARGET)

    filled_cnt = N_CELLS - open_count
    max_e = min(max_extra_cap, 2 * filled_cnt)
    if max_e <= 0:
        extra = torch.zeros(n, dtype=torch.int32, device=device)
    else:
        e_small = torch.randint(0, min(4, max_e) + 1, (n,), device=device, dtype=torch.int32)
        e_med = torch.randint(0, min(8, max_e) + 1, (n,), device=device, dtype=torch.int32)
        e_full = torch.randint(0, max_e + 1, (n,), device=device, dtype=torch.int32)
        r_e = torch.rand(n, device=device)
        extra = torch.where(r_e < 0.50, e_small, torch.where(r_e < 0.85, e_med, e_full))

    return mask, upper, extra


def sample_mixed_partial_states(n: int, device: torch.device, max_extra_cap: int = 13):
    """Sample `n` partial states roughly uniformly across `open_count = 1..19`."""
    per_c = max(1, n // (N_CELLS - 1))
    ms, us, es = [], [], []
    for c in range(1, N_CELLS):
        m, u, e = sample_states_at_open_count(c, per_c, device, max_extra_cap=max_extra_cap)
        ms.append(m); us.append(u); es.append(e)
    return torch.cat(ms)[:n], torch.cat(us)[:n], torch.cat(es)[:n]


class ScalarBellmanBuffer:
    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.mask = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.upper = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.extra = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.target = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, mask: torch.Tensor, upper: torch.Tensor, extra: torch.Tensor, target: torch.Tensor) -> None:
        n = mask.shape[0]
        if n >= self.capacity:
            self.mask.copy_(mask[-self.capacity:])
            self.upper.copy_(upper[-self.capacity:])
            self.extra.copy_(extra[-self.capacity:])
            self.target.copy_(target[-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.mask[self.ptr:end] = mask
            self.upper[self.ptr:end] = upper
            self.extra[self.ptr:end] = extra
            self.target[self.ptr:end] = target
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.mask[self.ptr:] = mask[:first]
            self.upper[self.ptr:] = upper[:first]
            self.extra[self.ptr:] = extra[:first]
            self.target[self.ptr:] = target[:first]
            self.mask[:rem] = mask[first:]
            self.upper[:rem] = upper[first:]
            self.extra[:rem] = extra[first:]
            self.target[:rem] = target[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.mask[idx], self.upper[idx], self.extra[idx], self.target[idx]


class DistBellmanBuffer:
    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.mask = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.upper = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.extra = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.target_dist = torch.zeros((capacity, N_BINS), dtype=torch.float32, device=device)
        self.target_ev = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
        target_dist: torch.Tensor,
        target_ev: torch.Tensor,
    ) -> None:
        n = mask.shape[0]
        if n >= self.capacity:
            self.mask.copy_(mask[-self.capacity:])
            self.upper.copy_(upper[-self.capacity:])
            self.extra.copy_(extra[-self.capacity:])
            self.target_dist.copy_(target_dist[-self.capacity:])
            self.target_ev.copy_(target_ev[-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.mask[self.ptr:end] = mask
            self.upper[self.ptr:end] = upper
            self.extra[self.ptr:end] = extra
            self.target_dist[self.ptr:end] = target_dist
            self.target_ev[self.ptr:end] = target_ev
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.mask[self.ptr:] = mask[:first]
            self.upper[self.ptr:] = upper[:first]
            self.extra[self.ptr:] = extra[:first]
            self.target_dist[self.ptr:] = target_dist[:first]
            self.target_ev[self.ptr:] = target_ev[:first]
            self.mask[:rem] = mask[first:]
            self.upper[:rem] = upper[first:]
            self.extra[:rem] = extra[first:]
            self.target_dist[:rem] = target_dist[first:]
            self.target_ev[:rem] = target_ev[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (
            self.mask[idx],
            self.upper[idx],
            self.extra[idx],
            self.target_dist[idx],
            self.target_ev[idx],
        )


@torch.no_grad()
def compute_exact_ev_bellman(
    dp: TuridDPEngine,
    policy_encoder: TuridSheetEncoder,
    target_encoder: TuridSheetEncoder,
    mask: torch.Tensor,
    upper: torch.Tensor,
    extra: torch.Tensor,
    chunk_size: int = 256,
    max_rolls_cap: int = 16,
    double_expectimax: bool = True,
) -> torch.Tensor:
    """Compute zero-variance 1-turn Exact Expectimax Bellman target for a batch of states."""
    n = mask.shape[0]
    out = torch.empty(n, dtype=torch.float32, device=dp.device)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        m, u, e = mask[start:end], upper[start:end], extra[start:end]
        rh = (ROLLS_PER_TURN + e).clamp(max=max_rolls_cap).to(torch.int64)
        if double_expectimax and (policy_encoder is not target_encoder):
            lv_pol = dp.eval_stage1_ev_leaves(policy_encoder, m, u, rh)
            sol_pol = dp.solve_turns(lv_pol, m, rh)
            lv_tgt = dp.eval_stage1_ev_leaves(target_encoder, m, u, rh)
            out[start:end] = dp.eval_fixed_policy_turns(sol_pol, lv_tgt, rh)
        else:
            lv_tgt = dp.eval_stage1_ev_leaves(target_encoder, m, u, rh)
            sol = dp.solve_turns(lv_tgt, m, rh)
            out[start:end] = sol.v_turn_start
    return out


@torch.no_grad()
def compute_exact_dist_bellman(
    dp: TuridDPEngine,
    policy_encoder: TuridSheetEncoder,
    target_encoder: TuridSheetEncoder,
    mask: torch.Tensor,
    upper: torch.Tensor,
    extra: torch.Tensor,
    chunk_size: int = 64,
    max_rolls_cap: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute zero-variance 1-turn Exact Distributional Bellman targets in VRAM-safe chunks."""
    n = mask.shape[0]
    dists = torch.empty((n, N_BINS), dtype=torch.float32, device=dp.device)
    evs = torch.empty(n, dtype=torch.float32, device=dp.device)
    atoms = target_encoder.atoms.unsqueeze(0)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        m, u, e = mask[start:end], upper[start:end], extra[start:end]
        rh = (ROLLS_PER_TURN + e).clamp(max=max_rolls_cap).to(torch.int64)
        d, _ = dp.exact_dist_bellman_backup(policy_encoder, target_encoder, m, u, rh)
        dists[start:end] = d
        # Exact mean of the distributional Bellman backup (real score points, never biased by ev_head)
        evs[start:end] = (d * atoms).sum(dim=-1)
    return dists, evs


@torch.no_grad()
def rollout_onpolicy_exact_ev(
    dp: TuridDPEngine,
    policy_encoder: TuridSheetEncoder,
    target_encoder: TuridSheetEncoder,
    batch_size: int,
    explore_eps: float = 0.0,
    mc_anchor_beta: float = 0.20,
    max_rolls_cap: int = 16,
) -> dict[str, torch.Tensor]:
    """Play full games and collect visited states with Exact Expectimax TD(beta) targets.

    Combines zero-variance 1-turn Double-Expectimax (`1 - beta`) with realized multi-turn
    continuation (`beta`, anchored at exact `v_bellman[19]` on the final turn) to eliminate
    both single-turn dice noise AND any accumulated bootstrapping overestimation.
    """
    device = dp.device
    m = torch.zeros(batch_size, dtype=torch.int32, device=device)
    u = torch.zeros(batch_size, dtype=torch.int32, device=device)
    s = torch.zeros(batch_size, dtype=torch.int32, device=device)
    e = torch.zeros(batch_size, dtype=torch.int32, device=device)

    ms, us, es, v_bells, gains = [], [], [], [], []
    maxi = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(N_CELLS):
        rh = (ROLLS_PER_TURN + e).clamp(max=max_rolls_cap).to(torch.int64)
        lv_pol = dp.eval_stage1_ev_leaves(policy_encoder, m, u, rh)
        sol_pol = dp.solve_turns(lv_pol, m, rh)

        if policy_encoder is target_encoder:
            v_tgt = sol_pol.v_turn_start
        else:
            lv_tgt = dp.eval_stage1_ev_leaves(target_encoder, m, u, rh)
            v_tgt = dp.eval_fixed_policy_turns(sol_pol, lv_tgt, rh)

        ms.append(m); us.append(u); es.append(e); v_bells.append(v_tgt)
        ro = dp.simulate_turns(sol_pol, lv_pol, m, u, s, rh, explore_eps=explore_eps)
        gains.append((ro.chosen_points + ro.chosen_bonus).to(torch.float32))
        maxi |= (ro.chosen_cell == 19) & (ro.chosen_points == 100)
        m, u, s, e = ro.new_mask, ro.new_upper, ro.new_score, ro.new_extra

    # Exact Expectimax TD(beta): turn 19 is 100% exact ground truth, earlier turns anchor via beta
    tgts: list[torch.Tensor | None] = [None] * N_CELLS
    G = v_bells[N_CELLS - 1]
    tgts[N_CELLS - 1] = G
    for t in range(N_CELLS - 2, -1, -1):
        if mc_anchor_beta > 0.0:
            G = (1.0 - mc_anchor_beta) * v_bells[t] + mc_anchor_beta * (gains[t] + G)
        else:
            G = v_bells[t]
        tgts[t] = G

    return {
        "mask": torch.cat(ms, dim=0),
        "upper": torch.cat(us, dim=0),
        "extra": torch.cat(es, dim=0),
        "target_ev": torch.cat([t for t in tgts if t is not None], dim=0),
        "final_score": s.to(torch.float32),
        "bonus_hit": (u >= BONUS_TARGET).to(torch.float32),
        "maxi_hit": maxi.to(torch.float32),
    }


@torch.no_grad()
def evaluate_ev_policy(
    dp: TuridDPEngine,
    encoder: TuridSheetEncoder,
    n_games: int = 2048,
    batch_size: int = 256,
    check_dist_calib: bool = False,
) -> dict[str, float]:
    encoder.eval()
    scores, bonuses, maxis = [], [], []
    dist_diffs = []
    done = 0
    while done < n_games:
        bs = min(batch_size, n_games - done)
        res = rollout_onpolicy_exact_ev(dp, encoder, encoder, bs, explore_eps=0.0)
        scores.append(res["final_score"])
        bonuses.append(res["bonus_hit"])
        maxis.append(res["maxi_hit"])
        if check_dist_calib and len(dist_diffs) < 4:
            _, probs, ev_h = encoder.remaining_probs(res["mask"], res["upper"], res["extra"])
            dist_ev = (probs * encoder.atoms.unsqueeze(0)).sum(dim=-1)
            dist_diffs.append((dist_ev - ev_h).pow(2).mean())
        done += bs
    all_s = torch.cat(scores)
    all_b = torch.cat(bonuses)
    all_m = torch.cat(maxis)
    z = torch.zeros(1, dtype=torch.int32, device=dp.device)
    _, probs0, par_pred = encoder.remaining_probs(z, z, z)
    dist_par = float((probs0 * encoder.atoms.unsqueeze(0)).sum().item())
    out = {
        "mean": float(all_s.mean().item()),
        "std": float(all_s.std().item()),
        "p90": float(torch.quantile(all_s, 0.90).item()),
        "bonus_pct": 100.0 * float(all_b.mean().item()),
        "maxi_pct": 100.0 * float(all_m.mean().item()),
        "par_pred": float(par_pred.item()),
        "dist_par": dist_par,
    }
    if dist_diffs:
        out["dist_ev_rmse"] = float(torch.stack(dist_diffs).mean().sqrt().item())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="TURID Stage 1: Exact Bellman Bottom-Up + Frozen Dist Trainer")
    parser.add_argument("--sweep-states-ev", type=int, default=4096, help="States per open_count level in Phase 1A-1")
    parser.add_argument("--sweep-steps-ev", type=int, default=220, help="Grad steps per level in Phase 1A-1")
    parser.add_argument("--refine-iters-ev", type=int, default=160, help="On-policy exact Bellman iters in Phase 1A-2")
    parser.add_argument("--games-per-iter", type=int, default=192)
    parser.add_argument("--partial-per-iter", type=int, default=512)
    parser.add_argument("--grad-steps-ev", type=int, default=48)
    parser.add_argument("--sweep-states-dist", type=int, default=1536, help="States per level in Phase 1B-1")
    parser.add_argument("--sweep-steps-dist", type=int, default=90, help="Grad steps per level in Phase 1B-1")
    parser.add_argument("--refine-iters-dist", type=int, default=60, help="On-policy exact dist Bellman iters in Phase 1B-2")
    parser.add_argument("--dist-games-per-iter", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--dist-hidden", type=int, default=192)
    parser.add_argument("--eval-games", type=int, default=2048)
    parser.add_argument("--polish-dist", type=str, default="", help="Optional: load existing Stage-1 ckpt and polish frozen dist_net with Exact Bellman + unbiased MC")
    parser.add_argument("--polish-iters", type=int, default=50)
    parser.add_argument("--out", type=str, default="checkpoints/turid_stage1_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"TURID Stage 1 on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    dp = TuridDPEngine(device)
    encoder = TuridSheetEncoder(
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        n_blocks=args.n_blocks,
        dist_hidden=args.dist_hidden,
    ).to(device)
    out_path = Path(__file__).resolve().parent / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.polish_dist:
        load_p = Path(args.polish_dist)
        if not load_p.is_absolute():
            load_p = Path(__file__).resolve().parent / load_p
        ck = torch.load(load_p, map_location=device, weights_only=True)
        encoder = TuridSheetEncoder(**ck["config"]).to(device)
        encoder.load_state_dict(ck["encoder"])
        best_ev_mean = float(ck.get("best_mean", 0.0))
        for n, p in encoder.named_parameters():
            p.requires_grad_(n.startswith("dist_"))
        dist_params = [p for n, p in encoder.named_parameters() if n.startswith("dist_")]
        target_dist_enc = copy.deepcopy(encoder).to(device)
        target_dist_enc.eval()
        for p in target_dist_enc.parameters():
            p.requires_grad_(False)

        print(f"--- Polishing frozen dist_net on {load_p} (locked EV={best_ev_mean:.2f}) with Exact Bellman + Unbiased MC ---", flush=True)
        opt_p = torch.optim.AdamW(dist_params, lr=5e-4, weight_decay=1e-4)
        sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=args.polish_iters, eta_min=2e-5)
        bell_buf = DistBellmanBuffer(45_000, device)
        mc_buf = DistBellmanBuffer(90_000, device)

        for it in range(1, args.polish_iters + 1):
            encoder.eval()
            # 1) Unbiased full-game MC remaining scores (256 games = 5,120 states)
            m = torch.zeros(256, dtype=torch.int32, device=device)
            u = torch.zeros(256, dtype=torch.int32, device=device)
            s = torch.zeros(256, dtype=torch.int32, device=device)
            e = torch.zeros(256, dtype=torch.int32, device=device)
            ms, us, es, ss = [], [], [], []
            for _ in range(N_CELLS):
                rh = (ROLLS_PER_TURN + e).clamp(max=16).to(torch.int64)
                lv = dp.eval_stage1_ev_leaves(encoder, m, u, rh)
                sol = dp.solve_turns(lv, m, rh)
                ms.append(m); us.append(u); es.append(e); ss.append(s)
                ro = dp.simulate_turns(sol, lv, m, u, s, rh)
                m, u, s, e = ro.new_mask, ro.new_upper, ro.new_score, ro.new_extra
            all_m = torch.cat(ms); all_u = torch.cat(us); all_e = torch.cat(es); all_s = torch.cat(ss)
            fs = s.to(torch.float32).unsqueeze(0).expand(N_CELLS, -1).reshape(-1)
            mc_rem = (fs - all_s.to(torch.float32)).clamp(min=0.0)
            mc_buf.add(all_m, all_u, all_e, two_hot_encode(mc_rem), mc_rem)

            # 2) Exact 1-turn distributional Bellman on subset of real states + random partial sheets
            sub_idx = torch.randperm(all_m.shape[0], device=device)[:512]
            pm, pu, pe = sample_mixed_partial_states(256, device)
            bm_in = torch.cat([all_m[sub_idx], pm])
            bu_in = torch.cat([all_u[sub_idx], pu])
            be_in = torch.cat([all_e[sub_idx], pe])
            td, tv = compute_exact_dist_bellman(dp, encoder, target_dist_enc, bm_in, bu_in, be_in, chunk_size=64)
            bell_buf.add(bm_in, bu_in, be_in, td, tv)

            encoder.train()
            loss_sum = 0.0
            for _ in range(48):
                # 50% Exact 1-Turn Distributional Bellman + 50% Unbiased MC remaining score
                bm1, bu1, be1, bd1, bv1 = bell_buf.sample(args.batch_size // 2)
                bm2, bu2, be2, bd2, bv2 = mc_buf.sample(args.batch_size // 2)
                bm = torch.cat([bm1, bm2]); bu = torch.cat([bu1, bu2]); be = torch.cat([be1, be2])
                bd = torch.cat([bd1, bd2]); bv = torch.cat([bv1, bv2])
                with torch.no_grad():
                    trunk_h = encoder.encode_trunk(bm, bu, be)
                logits = encoder.forward_dist_from_trunk(trunk_h)
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()
                dist_ev = (probs * encoder.atoms.unsqueeze(0)).sum(dim=-1)
                ce = -(bd * log_p).sum(dim=-1).mean()
                mean_mse = F.mse_loss(dist_ev / 100.0, bv / 100.0)
                loss = ce + 3.0 * mean_mse
                opt_p.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dist_params, 2.0)
                opt_p.step()
                loss_sum += float(loss.item())

            sched_p.step()
            with torch.no_grad():
                for tp, p in zip(target_dist_enc.parameters(), encoder.parameters()):
                    tp.data.mul_(0.85).add_(p.data, alpha=0.15)

            if it == 1 or it % 10 == 0 or it == args.polish_iters:
                z = torch.zeros(1, dtype=torch.int32, device=device)
                encoder.eval()
                with torch.no_grad():
                    _, p0, ev0 = encoder.remaining_probs(z, z, z)
                    d0 = float((p0 * encoder.atoms.unsqueeze(0)).sum().item())
                print(
                    f"[Polish {it:2d}/{args.polish_iters}] loss={loss_sum/48:.3f} "
                    f"dist_par={d0:.2f} (true_EV={best_ev_mean:.2f}, ev_head={ev0.item():.2f}) ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        st = evaluate_ev_policy(dp, encoder, n_games=args.eval_games, check_dist_calib=True)
        torch.save(
            {
                "encoder": encoder.state_dict(),
                "config": ck["config"],
                "best_mean": max(best_ev_mean, st["mean"]),
                "stats": st,
                "polished": True,
            },
            out_path,
        )
        print(
            f"Polished TURID Stage 1 saved -> {out_path} | "
            f"EV={st['mean']:.2f} (std={st['std']:.1f}, p90={st['p90']:.0f}, bonus={st['bonus_pct']:.1f}%, maxi={st['maxi_pct']:.1f}%) "
            f"dist_par={st['dist_par']:.2f} ({(time.time()-t0)/60.0:.1f} min)",
            flush=True,
        )
        return

    # =====================================================================
    # PHASE 1A-0: 3-second heuristic warmup (prevents early-level max bias)
    # =====================================================================
    ev_params = [p for n, p in encoder.named_parameters() if not n.startswith("dist_")]
    w_opt = torch.optim.AdamW(ev_params, lr=2e-3, weight_decay=1e-4)
    encoder.train()
    w_loss = 0.0
    for _ in range(250):
        wm, wu, we = sample_mixed_partial_states(1024, device)
        _, wp = encoder.forward_ev(wm, wu, we)
        loss = F.mse_loss(wp / 100.0, heuristic_ev(wm, wu, we) / 100.0)
        w_opt.zero_grad(set_to_none=True)
        loss.backward()
        w_opt.step()
        w_loss = float(loss.item())
    print(f"[1A-0 Warmup] Heuristic init done in {time.time() - t0:.1f}s (rmse={100*(w_loss**0.5):.2f})", flush=True)

    # =====================================================================
    # PHASE 1A-1: Bottom-Up Exact Expectimax Bellman Sweep (open_count 1->20)
    # =====================================================================
    print(f"\n--- Phase 1A-1: Bottom-Up Exact Expectimax Bellman Sweep (c = 1..20) ---", flush=True)
    opt_s = torch.optim.AdamW(ev_params, lr=8e-4, weight_decay=1e-4)
    ev_buf = ScalarBellmanBuffer(160_000, device)
    target_encoder = copy.deepcopy(encoder).to(device)
    target_encoder.eval()

    for c in range(1, N_CELLS + 1):
        target_encoder.load_state_dict(encoder.state_dict())
        target_encoder.eval()
        n_c = 256 if c == N_CELLS else args.sweep_states_ev
        m_c, u_c, e_c = sample_states_at_open_count(c, n_c, device)
        v_c = compute_exact_ev_bellman(dp, target_encoder, target_encoder, m_c, u_c, e_c, double_expectimax=False)
        ev_buf.add(m_c, u_c, e_c, v_c)

        encoder.train()
        mse_sum = 0.0
        for _ in range(args.sweep_steps_ev):
            # Mix 55% current level c + 45% prior buffer so earlier layers stay razor-sharp
            bs_cur = args.batch_size // 2 if ev_buf.size > n_c else args.batch_size
            bs_prev = args.batch_size - bs_cur
            idx_c = torch.randint(0, n_c, (bs_cur,), device=device)
            bm, bu, be, bt = m_c[idx_c], u_c[idx_c], e_c[idx_c], v_c[idx_c]
            if bs_prev > 0 and ev_buf.size > 0:
                pm, pu, pe, pt = ev_buf.sample(bs_prev)
                bm = torch.cat([bm, pm]); bu = torch.cat([bu, pu])
                be = torch.cat([be, pe]); bt = torch.cat([bt, pt])

            _, pred = encoder.forward_ev(bm, bu, be)
            loss = F.mse_loss(pred / 100.0, bt / 100.0)
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ev_params, 2.0)
            opt_s.step()
            mse_sum += float(loss.item())

        rmse = 100.0 * ((mse_sum / args.sweep_steps_ev) ** 0.5)
        print(
            f"[1A-1 c={c:2d}/20] mean_v={v_c.mean().item():6.2f} rmse={rmse:5.2f} "
            f"buf={ev_buf.size:6d} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    st_sweep = evaluate_ev_policy(dp, encoder, n_games=args.eval_games)
    print(
        f"  >>> AFTER BOTTOM-UP SWEEP ({args.eval_games} games): "
        f"mean={st_sweep['mean']:.2f} (par=496.63) std={st_sweep['std']:.1f} p90={st_sweep['p90']:.0f} "
        f"bonus={st_sweep['bonus_pct']:.1f}% maxi={st_sweep['maxi_pct']:.1f}% pred_par={st_sweep['par_pred']:.2f}",
        flush=True,
    )

    best_ev_mean = st_sweep["mean"]
    best_ev_state = copy.deepcopy(encoder.state_dict())

    # =====================================================================
    # PHASE 1A-2: On-Policy Double-Expectimax Bellman Refinement
    # =====================================================================
    print(f"\n--- Phase 1A-2: On-Policy Double-Expectimax Refinement ({args.refine_iters_ev} iters) ---", flush=True)
    target_encoder.load_state_dict(encoder.state_dict())
    target_encoder.eval()

    # Fresh rolling buffer seeded with 12k sweep states so stale sweep targets flush quickly
    refine_buf = ScalarBellmanBuffer(65_000, device)
    if ev_buf.size > 0:
        sm, su, se, st_ = ev_buf.sample(min(12_000, ev_buf.size))
        refine_buf.add(sm, su, se, st_)
    ev_buf = refine_buf

    opt_r = torch.optim.AdamW(ev_params, lr=5e-4, weight_decay=1e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=args.refine_iters_ev, eta_min=2e-5)

    for it in range(1, args.refine_iters_ev + 1):
        frac = it / args.refine_iters_ev
        explore_eps = max(0.0, 0.03 * (1.0 - frac))

        encoder.eval()
        ep = rollout_onpolicy_exact_ev(dp, encoder, target_encoder, batch_size=args.games_per_iter, explore_eps=explore_eps)
        ev_buf.add(ep["mask"], ep["upper"], ep["extra"], ep["target_ev"])

        if args.partial_per_iter > 0:
            pm, pu, pe = sample_mixed_partial_states(args.partial_per_iter, device)
            pv = compute_exact_ev_bellman(dp, encoder, target_encoder, pm, pu, pe, double_expectimax=True)
            ev_buf.add(pm, pu, pe, pv)

        encoder.train()
        mse_sum = 0.0
        for _ in range(args.grad_steps_ev):
            bm, bu, be, bt = ev_buf.sample(args.batch_size)
            _, pred = encoder.forward_ev(bm, bu, be)
            loss = F.mse_loss(pred / 100.0, bt / 100.0)
            opt_r.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ev_params, 2.0)
            opt_r.step()
            mse_sum += float(loss.item())

        sched_r.step()
        with torch.no_grad():
            for tp, p in zip(target_encoder.parameters(), encoder.parameters()):
                tp.data.mul_(0.92).add_(p.data, alpha=0.08)

        if it == 1 or it % 10 == 0:
            rmse = 100.0 * ((mse_sum / args.grad_steps_ev) ** 0.5)
            print(
                f"[1A-2 {it:3d}/{args.refine_iters_ev}] "
                f"mean={ep['final_score'].mean().item():6.2f} "
                f"bonus={100*ep['bonus_hit'].mean().item():5.1f}% "
                f"maxi={100*ep['maxi_hit'].mean().item():5.1f}% "
                f"rmse={rmse:5.2f} lr={sched_r.get_last_lr()[0]:.2e} ({time.time() - t0:.1f}s)",
                flush=True,
            )

        if it % 20 == 0 or it == args.refine_iters_ev:
            st = evaluate_ev_policy(dp, encoder, n_games=args.eval_games)
            marker = ""
            if st["mean"] > best_ev_mean:
                best_ev_mean = st["mean"]
                best_ev_state = copy.deepcopy(encoder.state_dict())
                marker = " *BEST*"
            print(
                f"  >>> 1A-2 EVAL ({args.eval_games} games): "
                f"mean={st['mean']:.2f} (par=496.63) std={st['std']:.1f} p90={st['p90']:.0f} "
                f"bonus={st['bonus_pct']:.1f}% maxi={st['maxi_pct']:.1f}% pred_par={st['par_pred']:.2f}{marker}",
                flush=True,
            )

    # Restore best Phase 1A weights & FREEZE everything except `dist_*`
    encoder.load_state_dict(best_ev_state)
    for n, p in encoder.named_parameters():
        p.requires_grad_(n.startswith("dist_"))

    dist_params = [p for n, p in encoder.named_parameters() if n.startswith("dist_")]
    target_dist_enc = copy.deepcopy(encoder).to(device)
    target_dist_enc.eval()
    for p in target_dist_enc.parameters():
        p.requires_grad_(False)

    # =====================================================================
    # PHASE 1B-1: Frozen-Backbone Bottom-Up Exact Distributional Bellman
    # =====================================================================
    print(f"\n--- Phase 1B-1: Frozen-Backbone Exact 1-Turn Distributional Bellman Sweep (EV locked at {best_ev_mean:.2f}) ---", flush=True)
    opt_d1 = torch.optim.AdamW(dist_params, lr=1.5e-3, weight_decay=1e-4)
    dist_buf = DistBellmanBuffer(80_000, device)

    for c in range(1, N_CELLS + 1):
        target_dist_enc.load_state_dict(encoder.state_dict())
        target_dist_enc.eval()
        n_c = 128 if c == N_CELLS else args.sweep_states_dist
        m_c, u_c, e_c = sample_states_at_open_count(c, n_c, device)
        d_c, v_c = compute_exact_dist_bellman(dp, encoder, target_dist_enc, m_c, u_c, e_c, chunk_size=64)
        dist_buf.add(m_c, u_c, e_c, d_c, v_c)

        encoder.train()
        kl_sum = 0.0
        ev_diff_sum = 0.0
        for _ in range(args.sweep_steps_dist):
            bs_cur = args.batch_size // 2 if dist_buf.size > n_c else args.batch_size
            bs_prev = args.batch_size - bs_cur
            idx_c = torch.randint(0, n_c, (bs_cur,), device=device)
            bm, bu, be, bd, bv = m_c[idx_c], u_c[idx_c], e_c[idx_c], d_c[idx_c], v_c[idx_c]
            if bs_prev > 0 and dist_buf.size > 0:
                pm, pu, pe, pd, pv = dist_buf.sample(bs_prev)
                bm = torch.cat([bm, pm]); bu = torch.cat([bu, pu]); be = torch.cat([be, pe])
                bd = torch.cat([bd, pd]); bv = torch.cat([bv, pv])

            with torch.no_grad():
                trunk_h = encoder.encode_trunk(bm, bu, be)
            logits = encoder.forward_dist_from_trunk(trunk_h)
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            dist_ev = (probs * encoder.atoms.unsqueeze(0)).sum(dim=-1)

            # Exact cross-entropy against exact Bellman target distribution + mean consistency
            ce = -(bd * log_p).sum(dim=-1).mean()
            ent = -(bd * torch.log(bd.clamp(min=1e-8))).sum(dim=-1).mean()
            kl = (ce - ent).clamp(min=0.0)
            mean_mse = F.mse_loss(dist_ev / 100.0, bv / 100.0)
            loss = ce + 2.5 * mean_mse

            opt_d1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dist_params, 2.0)
            opt_d1.step()
            kl_sum += float(kl.item())
            ev_diff_sum += float(mean_mse.item())

        print(
            f"[1B-1 c={c:2d}/20] kl={kl_sum/args.sweep_steps_dist:.4f} "
            f"mean_rmse={100*(ev_diff_sum/args.sweep_steps_dist)**0.5:4.2f} "
            f"buf={dist_buf.size:6d} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    # =====================================================================
    # PHASE 1B-2: On-Policy Exact Distributional Bellman Refinement
    # =====================================================================
    print(f"\n--- Phase 1B-2: On-Policy Exact Distributional Refinement ({args.refine_iters_dist} iters) ---", flush=True)
    target_dist_enc.load_state_dict(encoder.state_dict())
    target_dist_enc.eval()
    opt_d2 = torch.optim.AdamW(dist_params, lr=6e-4, weight_decay=1e-4)
    sched_d2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d2, T_max=args.refine_iters_dist, eta_min=3e-5)

    best_calib_rmse = 1e9
    for it in range(1, args.refine_iters_dist + 1):
        encoder.eval()
        ep = rollout_onpolicy_exact_ev(dp, encoder, encoder, batch_size=args.dist_games_per_iter, explore_eps=0.0)
        pm, pu, pe = sample_mixed_partial_states(256, device)
        all_m = torch.cat([ep["mask"], pm])
        all_u = torch.cat([ep["upper"], pu])
        all_e = torch.cat([ep["extra"], pe])

        td, tv = compute_exact_dist_bellman(dp, encoder, target_dist_enc, all_m, all_u, all_e, chunk_size=64)
        dist_buf.add(all_m, all_u, all_e, td, tv)

        encoder.train()
        kl_sum = 0.0
        ev_diff_sum = 0.0
        for _ in range(48):
            bm, bu, be, bd, bv = dist_buf.sample(args.batch_size)
            with torch.no_grad():
                trunk_h = encoder.encode_trunk(bm, bu, be)
            logits = encoder.forward_dist_from_trunk(trunk_h)
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            dist_ev = (probs * encoder.atoms.unsqueeze(0)).sum(dim=-1)

            ce = -(bd * log_p).sum(dim=-1).mean()
            ent = -(bd * torch.log(bd.clamp(min=1e-8))).sum(dim=-1).mean()
            kl = (ce - ent).clamp(min=0.0)
            mean_mse = F.mse_loss(dist_ev / 100.0, bv / 100.0)
            loss = ce + 2.5 * mean_mse

            opt_d2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dist_params, 2.0)
            opt_d2.step()
            kl_sum += float(kl.item())
            ev_diff_sum += float(mean_mse.item())

        sched_d2.step()
        with torch.no_grad():
            for tp, p in zip(target_dist_enc.parameters(), encoder.parameters()):
                tp.data.mul_(0.90).add_(p.data, alpha=0.10)

        if it == 1 or it % 10 == 0 or it == args.refine_iters_dist:
            st = evaluate_ev_policy(dp, encoder, n_games=1024 if it < args.refine_iters_dist else args.eval_games, check_dist_calib=True)
            rmse_cal = st.get("dist_ev_rmse", 99.0)
            marker = ""
            if rmse_cal < best_calib_rmse or it == args.refine_iters_dist:
                if rmse_cal < best_calib_rmse:
                    best_calib_rmse = rmse_cal
                    marker = " *BEST*"
                    torch.save(
                        {
                            "encoder": encoder.state_dict(),
                            "config": {
                                "hidden_dim": args.hidden_dim,
                                "embed_dim": args.embed_dim,
                                "n_blocks": args.n_blocks,
                                "dist_hidden": args.dist_hidden,
                            },
                            "best_mean": best_ev_mean,
                            "stats": st,
                            "iter": it,
                        },
                        out_path,
                    )
            print(
                f"[1B-2 {it:2d}/{args.refine_iters_dist}] kl={kl_sum/48:.4f} "
                f"mean_rmse={100*(ev_diff_sum/48)**0.5:4.2f} | "
                f"EV={st['mean']:.2f} pred_par={st['par_pred']:.2f} dist_par={st['dist_par']:.2f} "
                f"dist_vs_ev_rmse={rmse_cal:.2f} ({time.time() - t0:.1f}s){marker}",
                flush=True,
            )

    print(f"\nTURID Stage 1 complete in {(time.time() - t0)/60.0:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
