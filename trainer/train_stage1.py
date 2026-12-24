"""Stage 1: Two-Phase Distributional Warm-Start Trainer for 6-dice Maxi Yatzy.

Phase 1A — Surgical Scalar EV Policy Iteration:
  - Attaches a clean scalar `ev_head` on top of `SheetEncoder`'s embedding (so
    131-bin cross-entropy noise never corrupts category/hold decisions).
  - 5-second supervised warmup on a simple additive Maxi Yatzy heuristic over
    random partial sheets (eliminates Upper Bonus cold start & cell confounding).
  - Pure MSE TD(lambda) Policy Iteration (unbiased expectation, never L1/Huber
    median bias on bimodal +100 Bonus / +100 Maxi Yatzy rewards!) with full
    greedy games + Exploring Starts partial sheets.

Phase 1B — Stationary 131-Bin Score Distribution Calibration:
  - Freezes the converged near-optimal Phase-1A policy (~485-494 EV) and trains
    `SheetEncoder.dist_head` on pure realized MC remaining-score distributions
    across both full games and Exploring Starts partial sheets.
  - Saves `SheetEncoder` weights to `trainer/checkpoints/stage1_best.pt` ready
    for Stage 2 (2-5P AlphaZero Max-Win self-play) and zero-dependency Node.js export.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from maxi_dp import MaxiDPEngine
from maxi_rules import BONUS_POINTS, BONUS_TARGET, FULL_MASK, N_CELLS, ROLLS_PER_TURN
from model import BIN_STEP, N_BINS, SheetEncoder, shift_distribution, two_hot_encode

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
    ev = ev + can.to(torch.float32) * float(BONUS_POINTS) * p_bon
    open_cnt = open_b.sum(dim=-1)
    ev = ev + torch.minimum(extra.to(torch.float32), open_cnt * 2.0) * 6.0
    return torch.where(mask == FULL_MASK, torch.zeros_like(ev), ev)


class ScalarEVNet(nn.Module):
    """Training wrapper adding a clean scalar EV head on top of `SheetEncoder`."""

    def __init__(self, encoder: SheetEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.ev_head = nn.Linear(encoder.embed_dim, 1)

    def forward(
        self,
        mask: torch.Tensor,
        upper: torch.Tensor,
        extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embed, logits, _ = self.encoder(mask, upper, extra)
        ev = self.ev_head(embed).squeeze(-1)
        ev = torch.where(mask == FULL_MASK, torch.zeros_like(ev), ev)
        return embed, logits, ev


class EVReplayBuffer:
    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.mask = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.upper = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.extra = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.target_ev = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, mask: torch.Tensor, upper: torch.Tensor, extra: torch.Tensor, target_ev: torch.Tensor) -> None:
        n = mask.shape[0]
        if n >= self.capacity:
            self.mask.copy_(mask[-self.capacity:])
            self.upper.copy_(upper[-self.capacity:])
            self.extra.copy_(extra[-self.capacity:])
            self.target_ev.copy_(target_ev[-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.mask[self.ptr:end] = mask
            self.upper[self.ptr:end] = upper
            self.extra[self.ptr:end] = extra
            self.target_ev[self.ptr:end] = target_ev
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.mask[self.ptr:] = mask[:first]
            self.upper[self.ptr:] = upper[:first]
            self.extra[self.ptr:] = extra[:first]
            self.target_ev[self.ptr:] = target_ev[:first]
            self.mask[:rem] = mask[first:]
            self.upper[:rem] = upper[first:]
            self.extra[:rem] = extra[first:]
            self.target_ev[:rem] = target_ev[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.mask[idx], self.upper[idx], self.extra[idx], self.target_ev[idx]


class DistReplayBuffer:
    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.mask = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.upper = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.extra = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.mc_rem = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, mask: torch.Tensor, upper: torch.Tensor, extra: torch.Tensor, mc_rem: torch.Tensor) -> None:
        n = mask.shape[0]
        if n >= self.capacity:
            self.mask.copy_(mask[-self.capacity:])
            self.upper.copy_(upper[-self.capacity:])
            self.extra.copy_(extra[-self.capacity:])
            self.mc_rem.copy_(mc_rem[-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.mask[self.ptr:end] = mask
            self.upper[self.ptr:end] = upper
            self.extra[self.ptr:end] = extra
            self.mc_rem[self.ptr:end] = mc_rem
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.mask[self.ptr:] = mask[:first]
            self.upper[self.ptr:] = upper[:first]
            self.extra[self.ptr:] = extra[:first]
            self.mc_rem[self.ptr:] = mc_rem[:first]
            self.mask[:rem] = mask[first:]
            self.upper[:rem] = upper[first:]
            self.extra[:rem] = extra[first:]
            self.mc_rem[:rem] = mc_rem[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.mask[idx], self.upper[idx], self.extra[idx], self.mc_rem[idx]


def sample_random_partial_sheets(batch_size: int, device: torch.device):
    open_cnt = torch.randint(1, N_CELLS, (batch_size,), device=device)
    order = torch.rand((batch_size, N_CELLS), device=device).argsort(dim=-1)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(N_CELLS, device=device).unsqueeze(0).expand(batch_size, -1))
    is_filled = ranks >= open_cnt.unsqueeze(1)
    shifts = torch.arange(N_CELLS, device=device, dtype=torch.int32)
    mask = (is_filled.to(torch.int32) << shifts.unsqueeze(0)).sum(dim=-1)

    face_max = torch.tensor([6, 12, 18, 24, 30, 36], device=device, dtype=torch.int32)
    filled_upper = is_filled[:, :6].to(torch.int32)
    max_filled_upper = (filled_upper * face_max.unsqueeze(0)).sum(dim=-1).clamp(max=BONUS_TARGET)
    max_rem_upper = ((1 - filled_upper) * face_max.unsqueeze(0)).sum(dim=-1)

    u_uni = (torch.rand(batch_size, device=device) * (max_filled_upper.to(torch.float32) + 1.0)).to(torch.int32)
    cliff_lo = (BONUS_TARGET - max_rem_upper).clamp(min=0)
    cliff_hi = max_filled_upper.clamp(min=0)
    valid_cliff = cliff_hi >= cliff_lo
    span = (cliff_hi - cliff_lo + 1).clamp(min=1).to(torch.float32)
    u_cliff = cliff_lo + (torch.rand(batch_size, device=device) * span).to(torch.int32)
    use_cliff = valid_cliff & (torch.rand(batch_size, device=device) < 0.55)
    upper = torch.where(use_cliff, u_cliff, u_uni).clamp(0, BONUS_TARGET)

    filled_cnt = (N_CELLS - open_cnt).clamp(min=0).to(torch.int32)
    max_extra = (2 * filled_cnt).clamp(max=14)
    e_low = torch.randint(0, 6, (batch_size,), device=device, dtype=torch.int32)
    e_high = (torch.rand(batch_size, device=device) * (max_extra.to(torch.float32) + 1.0)).to(torch.int32)
    extra = torch.where(torch.rand(batch_size, device=device) < 0.5, e_low, e_high).clamp(max=max_extra).to(torch.int32)
    return mask, upper, extra


@torch.no_grad()
def rollout_full_td(
    dp: MaxiDPEngine,
    policy_net: nn.Module,
    target_net: nn.Module,
    batch_size: int,
    lam: float = 0.80,
    max_rolls_cap: int = 16,
) -> dict[str, torch.Tensor]:
    device = dp.device
    m = torch.zeros(batch_size, dtype=torch.int32, device=device)
    u = torch.zeros(batch_size, dtype=torch.int32, device=device)
    s = torch.zeros(batch_size, dtype=torch.int32, device=device)
    e = torch.zeros(batch_size, dtype=torch.int32, device=device)

    ms, us, es, ss, gains, v_nexts = [], [], [], [], [], []
    maxi = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(N_CELLS):
        rh = (ROLLS_PER_TURN + e).clamp(max=max_rolls_cap).to(torch.int64)
        lv = dp.eval_stage1_leaves(policy_net, m, u, rh)
        sol = dp.solve_turns(lv, m, rh)
        ro = dp.simulate_turns(sol, lv, m, u, s, rh)
        _, _, vn = target_net(ro.new_mask, ro.new_upper, ro.new_extra)

        ms.append(m); us.append(u); es.append(e); ss.append(s)
        gains.append((ro.chosen_points + ro.chosen_bonus).to(torch.float32))
        v_nexts.append(vn)
        maxi |= (ro.chosen_cell == 19) & (ro.chosen_points == 100)
        m, u, s, e = ro.new_mask, ro.new_upper, ro.new_score, ro.new_extra

    G = torch.zeros(batch_size, device=device, dtype=torch.float32)
    tgts = [None] * N_CELLS
    for t in range(N_CELLS - 1, -1, -1):
        G = gains[t] + (1.0 - lam) * v_nexts[t] + lam * G
        tgts[t] = G

    final_s = s.to(torch.float32)
    all_s = torch.stack(ss, dim=0).reshape(-1).to(torch.float32)
    mc_rem = (final_s.unsqueeze(0).expand(N_CELLS, -1).reshape(-1) - all_s).clamp(min=0.0)

    return {
        "mask": torch.stack(ms, dim=0).reshape(-1),
        "upper": torch.stack(us, dim=0).reshape(-1),
        "extra": torch.stack(es, dim=0).reshape(-1),
        "target_ev": torch.stack(tgts, dim=0).reshape(-1),
        "mc_rem": mc_rem,
        "final_score": final_s,
        "bonus_hit": (u >= BONUS_TARGET).to(torch.float32),
        "maxi_hit": maxi.to(torch.float32),
    }


@torch.no_grad()
def rollout_exploring_starts_mc(
    dp: MaxiDPEngine,
    policy_net: nn.Module,
    batch_size: int,
    max_rolls_cap: int = 16,
) -> dict[str, torch.Tensor]:
    device = dp.device
    mask, upper, extra = sample_random_partial_sheets(batch_size, device)
    score = torch.zeros(batch_size, dtype=torch.int32, device=device)

    rec_g, rec_m, rec_u, rec_e, rec_s = [], [], [], [], []
    while True:
        active = (mask != FULL_MASK)
        if not active.any():
            break
        a_idx = active.nonzero(as_tuple=True)[0]
        am, au, as_, ae = mask[a_idx], upper[a_idx], score[a_idx], extra[a_idx]
        rh = (ROLLS_PER_TURN + ae).clamp(max=max_rolls_cap).to(torch.int64)
        lv = dp.eval_stage1_leaves(policy_net, am, au, rh)
        sol = dp.solve_turns(lv, am, rh)
        ro = dp.simulate_turns(sol, lv, am, au, as_, rh)

        rec_g.append(a_idx); rec_m.append(am); rec_u.append(au); rec_e.append(ae); rec_s.append(as_)
        mask[a_idx] = ro.new_mask
        upper[a_idx] = ro.new_upper
        score[a_idx] = ro.new_score
        extra[a_idx] = ro.new_extra

    all_g = torch.cat(rec_g, dim=0)
    all_m = torch.cat(rec_m, dim=0)
    all_u = torch.cat(rec_u, dim=0)
    all_e = torch.cat(rec_e, dim=0)
    all_s = torch.cat(rec_s, dim=0)
    mc_rem = (score[all_g] - all_s).to(torch.float32).clamp(min=0.0)
    return {"mask": all_m, "upper": all_u, "extra": all_e, "mc_rem": mc_rem}


@torch.no_grad()
def evaluate_policy(dp: MaxiDPEngine, net: nn.Module, n_games: int = 1024, batch_size: int = 256) -> dict[str, float]:
    net.eval()
    scores, bonuses, maxis = [], [], []
    done = 0
    while done < n_games:
        bs = min(batch_size, n_games - done)
        res = rollout_full_td(dp, net, net, bs, lam=1.0)
        scores.append(res["final_score"])
        bonuses.append(res["bonus_hit"])
        maxis.append(res["maxi_hit"])
        done += bs
    all_s = torch.cat(scores)
    all_b = torch.cat(bonuses)
    all_m = torch.cat(maxis)
    z = torch.zeros(1, dtype=torch.int32, device=dp.device)
    _, _, par_pred = net(z, z, z)
    return {
        "mean": float(all_s.mean().item()),
        "std": float(all_s.std().item()),
        "p90": float(torch.quantile(all_s, 0.90).item()),
        "bonus_pct": 100.0 * float(all_b.mean().item()),
        "maxi_pct": 100.0 * float(all_m.mean().item()),
        "par_pred": float(par_pred.item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Two-Phase Distributional Maxi Yatzy Trainer")
    parser.add_argument("--iters-ev", type=int, default=450, help="Phase 1A scalar EV iterations")
    parser.add_argument("--iters-dist", type=int, default=160, help="Phase 1B distribution calibration iterations")
    parser.add_argument("--games-per-iter", type=int, default=192, help="Full greedy games per iter")
    parser.add_argument("--es-per-iter", type=int, default=64, help="Exploring-starts games per iter")
    parser.add_argument("--grad-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--lam", type=float, default=0.80, help="TD(lambda) for Phase 1A")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--n-blocks", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-games", type=int, default=1024)
    parser.add_argument("--out", type=str, default="checkpoints/stage1_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 1 training on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    dp = MaxiDPEngine(device)
    encoder = SheetEncoder(args.hidden_dim, args.embed_dim, args.n_blocks).to(device)
    ev_net = ScalarEVNet(encoder).to(device)

    out_path = Path(__file__).resolve().parent / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Phase 1A-0: Fast heuristic warmup (eliminates cold start & cell confounding) ---
    t0 = time.time()
    w_opt = torch.optim.AdamW(ev_net.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(300):
        m, u, e = sample_random_partial_sheets(1024, device)
        _, _, pred = ev_net(m, u, e)
        loss = F.mse_loss(pred / 100.0, heuristic_ev(m, u, e) / 100.0)
        w_opt.zero_grad(set_to_none=True)
        loss.backward()
        w_opt.step()
    print(f"[Warmup] Heuristic regression done in {time.time() - t0:.1f}s (rmse={100*(loss.item()**0.5):.2f})", flush=True)

    # --- Phase 1A: Pure MSE TD(lambda) Scalar EV Policy Iteration ---
    target_ev_net = copy.deepcopy(ev_net).to(device)
    target_ev_net.eval()
    opt_a = torch.optim.AdamW(ev_net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=args.iters_ev, eta_min=args.lr * 0.05)
    ev_buf = EVReplayBuffer(args.buffer_size, device)

    best_ev_mean = -1.0
    best_ev_state = copy.deepcopy(ev_net.state_dict())

    print(f"\n--- Phase 1A: Scalar EV Policy Iteration ({args.iters_ev} iters, lam={args.lam}) ---", flush=True)
    for it in range(1, args.iters_ev + 1):
        ev_net.eval()
        ep = rollout_full_td(dp, ev_net, target_ev_net, batch_size=args.games_per_iter, lam=args.lam)
        ev_buf.add(ep["mask"], ep["upper"], ep["extra"], ep["target_ev"])

        if args.es_per_iter > 0:
            ep_es = rollout_exploring_starts_mc(dp, ev_net, batch_size=args.es_per_iter)
            ev_buf.add(ep_es["mask"], ep_es["upper"], ep_es["extra"], ep_es["mc_rem"])

        ev_net.train()
        mse_sum = 0.0
        for _ in range(args.grad_steps):
            if ev_buf.size < args.batch_size:
                break
            m, u, e, t_ev = ev_buf.sample(args.batch_size)
            _, _, pred = ev_net(m, u, e)
            loss = F.mse_loss(pred / 100.0, t_ev / 100.0)
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ev_net.parameters(), 2.0)
            opt_a.step()
            mse_sum += float(loss.item())

        sched_a.step()
        with torch.no_grad():
            for tp, p in zip(target_ev_net.parameters(), ev_net.parameters()):
                tp.data.mul_(0.88).add_(p.data, alpha=0.12)

        if it == 1 or it % 10 == 0:
            rmse = 100.0 * ((mse_sum / max(1, args.grad_steps)) ** 0.5)
            print(
                f"[1A {it:4d}/{args.iters_ev}] "
                f"mean={ep['final_score'].mean().item():6.2f} "
                f"bonus={100*ep['bonus_hit'].mean().item():5.1f}% "
                f"maxi={100*ep['maxi_hit'].mean().item():5.1f}% "
                f"rmse={rmse:5.2f} lr={sched_a.get_last_lr()[0]:.2e} ({time.time() - t0:.1f}s)",
                flush=True,
            )

        if it % args.eval_every == 0 or it == args.iters_ev:
            st = evaluate_policy(dp, ev_net, n_games=args.eval_games)
            marker = ""
            if st["mean"] > best_ev_mean:
                best_ev_mean = st["mean"]
                best_ev_state = copy.deepcopy(ev_net.state_dict())
                marker = " *BEST*"
            print(
                f"  >>> 1A EVAL ({args.eval_games} games): "
                f"mean={st['mean']:.2f} (par=496.63) std={st['std']:.1f} p90={st['p90']:.0f} "
                f"bonus={st['bonus_pct']:.1f}% maxi={st['maxi_pct']:.1f}% pred_par={st['par_pred']:.2f}{marker}",
                flush=True,
            )

    # Restore best Phase 1A policy and freeze a teacher copy for Phase 1B
    ev_net.load_state_dict(best_ev_state)
    teacher = copy.deepcopy(ev_net).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # --- Phase 1B: Calibrate 131-bin `SheetEncoder.dist_head` on Frozen Optimal Policy ---
    print(f"\n--- Phase 1B: Calibrating 131-Bin Score Distribution ({args.iters_dist} iters on {best_ev_mean:.2f} policy) ---", flush=True)
    # Fine-tune full encoder so `dist_head` + `embed_head` capture sharp distribution & exact EV
    opt_b = torch.optim.AdamW(encoder.parameters(), lr=8e-4, weight_decay=1e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=args.iters_dist, eta_min=5e-5)
    dist_buf = DistReplayBuffer(180_000, device)

    best_dist_mean = -1.0
    for it in range(1, args.iters_dist + 1):
        ep_f = rollout_full_td(dp, teacher, teacher, batch_size=args.games_per_iter, lam=1.0)
        dist_buf.add(ep_f["mask"], ep_f["upper"], ep_f["extra"], ep_f["mc_rem"])
        ep_es = rollout_exploring_starts_mc(dp, teacher, batch_size=max(64, args.es_per_iter * 2))
        dist_buf.add(ep_es["mask"], ep_es["upper"], ep_es["extra"], ep_es["mc_rem"])

        encoder.train()
        ce_sum = 0.0
        ev_mse_sum = 0.0
        for _ in range(48):
            if dist_buf.size < args.batch_size:
                break
            m, u, e, mc_rem = dist_buf.sample(args.batch_size)
            _, logits, ev_from_dist = encoder(m, u, e)
            with torch.no_grad():
                _, _, teacher_ev = teacher(m, u, e)
            t_dist = two_hot_encode(mc_rem)
            ce = -(t_dist * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
            # Anchor distribution mean directly to the sharp Phase-1A teacher EV + MC!
            ev_anchor = F.mse_loss(ev_from_dist / 100.0, (0.5 * mc_rem + 0.5 * teacher_ev) / 100.0)
            loss = ce + 8.0 * ev_anchor

            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 2.0)
            opt_b.step()
            ce_sum += float(ce.item())
            ev_mse_sum += float(ev_anchor.item())

        sched_b.step()

        if it == 1 or it % 20 == 0 or it == args.iters_dist:
            st = evaluate_policy(dp, encoder, n_games=args.eval_games)
            marker = ""
            if st["mean"] > best_dist_mean:
                best_dist_mean = st["mean"]
                torch.save(
                    {
                        "encoder": encoder.state_dict(),
                        "config": {
                            "hidden_dim": args.hidden_dim,
                            "embed_dim": args.embed_dim,
                            "n_blocks": args.n_blocks,
                        },
                        "best_mean": best_dist_mean,
                        "phase1a_best_mean": best_ev_mean,
                        "stats": st,
                        "iter": it,
                    },
                    out_path,
                )
                marker = " *BEST*"
            print(
                f"[1B {it:3d}/{args.iters_dist}] ce={ce_sum/48:.3f} ev_rmse={100*(ev_mse_sum/48)**0.5:5.2f} | "
                f"EVAL: mean={st['mean']:.2f} (par=496.63) std={st['std']:.1f} p90={st['p90']:.0f} "
                f"bonus={st['bonus_pct']:.1f}% maxi={st['maxi_pct']:.1f}% pred_par={st['par_pred']:.2f} "
                f"({time.time() - t0:.1f}s){marker}",
                flush=True,
            )


if __name__ == "__main__":
    main()
