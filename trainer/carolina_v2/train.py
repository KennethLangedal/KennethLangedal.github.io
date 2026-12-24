"""CaROLINa v2 Trainer: EV-Opening -> Cross-Attention Mean-Aligned Max-Win Endgame.

Loads the frozen 492.5-EV dual-head encoder (`turid_stage1_best.pt`), plays pure Max-EV
during the opening phase (`open_cells > switch_open[K]`), and dedicates 100% of the
Cross-Attention Opponent Tower + Residual Win Head training to the high-leverage
mid/late Max-Win phase (`open_cells <= switch_open[K]`)!

Keeps Windows awake (`ES_SYSTEM_REQUIRED`) while running unattended.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from carolina_v2.model import CarolinaV2Net, DEFAULT_SWITCH_OPEN
from maxi_rules import FULL_MASK, N_CELLS, ROLLS_PER_TURN
from turid.dp import TuridDPEngine
from turid.train_stage2 import compute_win_equities, gather_opponents

MAX_OPPS = 4
BALANCED_GAMES_PER_K = {2: 32, 3: 24, 4: 18, 5: 14}


def set_keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = (0x80000000 | 0x00000001) if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


class CarolinaV2ReplayBuffer:
    """Stores raw mid/late-game afterstate boards for fast frozen-encoder Cross-Attention SGD."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self.my_mask = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.my_upper = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.my_extra = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.my_score = torch.zeros(capacity, dtype=torch.int32, device=device)
        self.opp_mask = torch.zeros((capacity, MAX_OPPS), dtype=torch.int32, device=device)
        self.opp_upper = torch.zeros((capacity, MAX_OPPS), dtype=torch.int32, device=device)
        self.opp_extra = torch.zeros((capacity, MAX_OPPS), dtype=torch.int32, device=device)
        self.opp_score = torch.zeros((capacity, MAX_OPPS), dtype=torch.int32, device=device)
        self.opp_valid = torch.zeros((capacity, MAX_OPPS), dtype=torch.bool, device=device)
        self.target_win = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, batch: dict[str, torch.Tensor]) -> None:
        n = batch["my_mask"].shape[0]
        if n == 0:
            return
        fields = [
            "my_mask", "my_upper", "my_extra", "my_score",
            "opp_mask", "opp_upper", "opp_extra", "opp_score", "opp_valid",
            "target_win",
        ]
        if n >= self.capacity:
            for f in fields:
                getattr(self, f).copy_(batch[f][-self.capacity:])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            for f in fields:
                getattr(self, f)[self.ptr:end] = batch[f]
        else:
            first = self.capacity - self.ptr
            rem = n - first
            for f in fields:
                dst = getattr(self, f)
                dst[self.ptr:] = batch[f][:first]
                dst[:rem] = batch[f][first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return {
            "my_mask": self.my_mask[idx],
            "my_upper": self.my_upper[idx],
            "my_extra": self.my_extra[idx],
            "my_score": self.my_score[idx],
            "opp_mask": self.opp_mask[idx],
            "opp_upper": self.opp_upper[idx],
            "opp_extra": self.opp_extra[idx],
            "opp_score": self.opp_score[idx],
            "opp_valid": self.opp_valid[idx],
            "target_win": self.target_win[idx],
        }


@torch.no_grad()
def play_ev_opening_mp_batch(
    dp: TuridDPEngine,
    actor_net: CarolinaV2Net,
    k_players: int,
    batch_size: int,
    explore_eps: float = 0.0,
    score_temp: float = 0.0,
    td_weight: float = 0.65,
    mix_ev_prob: float = 0.30,
    max_rolls_cap: int = 16,
) -> dict[str, torch.Tensor]:
    """Play K-player games: EV opening (`open > switch_open[K]`) -> Max-Win endgame (`open <= switch_open[K]`).

    Only records transitions in the Max-Win phase (with leak-free mixed-game filtering).
    """
    device = dp.device
    masks = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    uppers = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    scores = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    extras = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)

    is_mixed = (torch.rand(batch_size, device=device) < mix_ev_prob) if mix_ev_prob > 0 else torch.zeros(batch_size, dtype=torch.bool, device=device)

    rec_m, rec_u, rec_e, rec_s = [[None] * k_players for _ in range(N_CELLS)], [[None] * k_players for _ in range(N_CELLS)], [[None] * k_players for _ in range(N_CELLS)], [[None] * k_players for _ in range(N_CELLS)]
    rec_om, rec_ou, rec_oe, rec_os, rec_ov = [[None] * k_players for _ in range(N_CELLS)], [[None] * k_players for _ in range(N_CELLS)], [[None] * k_players for _ in range(N_CELLS)], [[None] * k_players for _ in range(N_CELLS)], [[None] * k_players for _ in range(N_CELLS)]
    rec_v_start = [[None] * k_players for _ in range(N_CELLS)]

    for rnd in range(N_CELLS):
        open_left = N_CELLS - rnd
        in_ev_opening = actor_net.should_play_ev(open_left, k_players)
        for seat in range(k_players):
            rh = (ROLLS_PER_TURN + extras[:, seat]).clamp(max=max_rolls_cap).to(torch.int64)
            if in_ev_opening:
                ev_lv = dp.eval_stage1_ev_leaves(actor_net.encoder, masks[:, seat], uppers[:, seat], rh)
                ev_sol = dp.solve_turns(ev_lv, masks[:, seat], rh)
                ro = dp.simulate_turns(ev_sol, ev_lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh, explore_eps=explore_eps * 0.5)
                masks[:, seat] = ro.new_mask
                uppers[:, seat] = ro.new_upper
                scores[:, seat] = ro.new_score
                extras[:, seat] = ro.new_extra
                continue

            o_m, o_u, o_e, o_s, o_v = gather_opponents(masks, uppers, extras, scores, seat)
            opp_ctx = actor_net.encode_opponents(o_m, o_u, o_e, o_s, o_v)
            w_lv = actor_net.eval_leaves(dp, masks[:, seat], uppers[:, seat], scores[:, seat], rh, opp_ctx, use_residual=True)
            w_sol = dp.solve_turns(w_lv, masks[:, seat], rh)
            rec_v_start[rnd][seat] = w_sol.v_turn_start.clamp(0.0, 1.0)

            if seat > 0 and is_mixed.any():
                ev_lv = dp.eval_stage1_ev_leaves(actor_net.encoder, masks[:, seat], uppers[:, seat], rh)
                ev_sol = dp.solve_turns(ev_lv, masks[:, seat], rh)
                r_act = dp.simulate_turns(w_sol, w_lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh, explore_eps, score_temp)
                r_ev = dp.simulate_turns(ev_sol, ev_lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh, 0.0, 0.0)
                new_m = torch.where(is_mixed, r_ev.new_mask, r_act.new_mask)
                new_u = torch.where(is_mixed, r_ev.new_upper, r_act.new_upper)
                new_s = torch.where(is_mixed, r_ev.new_score, r_act.new_score)
                new_e = torch.where(is_mixed, r_ev.new_extra, r_act.new_extra)
            else:
                ro = dp.simulate_turns(w_sol, w_lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh, explore_eps, score_temp)
                new_m, new_u, new_s, new_e = ro.new_mask, ro.new_upper, ro.new_score, ro.new_extra

            masks[:, seat] = new_m
            uppers[:, seat] = new_u
            scores[:, seat] = new_s
            extras[:, seat] = new_e

            if rnd < N_CELLS - 1:
                rec_m[rnd][seat] = new_m
                rec_u[rnd][seat] = new_u
                rec_e[rnd][seat] = new_e
                rec_s[rnd][seat] = new_s
                rec_om[rnd][seat] = o_m
                rec_ou[rnd][seat] = o_u
                rec_oe[rnd][seat] = o_e
                rec_os[rnd][seat] = o_s
                rec_ov[rnd][seat] = o_v

    equities = compute_win_equities(scores)
    out = {k: [] for k in ["my_mask", "my_upper", "my_extra", "my_score", "opp_mask", "opp_upper", "opp_extra", "opp_score", "opp_valid", "target_win"]}

    for rnd in range(N_CELLS - 1):
        open_left = N_CELLS - rnd
        if actor_net.should_play_ev(open_left, k_players):
            continue
        for seat in range(k_players):
            keep = torch.ones(batch_size, dtype=torch.bool, device=device) if seat == 0 else (~is_mixed)
            if not keep.any():
                continue
            z = equities[:, seat]
            v_next = rec_v_start[rnd + 1][seat]
            tgt = (1.0 - td_weight) * z + td_weight * v_next
            out["my_mask"].append(rec_m[rnd][seat][keep])
            out["my_upper"].append(rec_u[rnd][seat][keep])
            out["my_extra"].append(rec_e[rnd][seat][keep])
            out["my_score"].append(rec_s[rnd][seat][keep])
            out["opp_mask"].append(rec_om[rnd][seat][keep])
            out["opp_upper"].append(rec_ou[rnd][seat][keep])
            out["opp_extra"].append(rec_oe[rnd][seat][keep])
            out["opp_score"].append(rec_os[rnd][seat][keep])
            out["opp_valid"].append(rec_ov[rnd][seat][keep])
            out["target_win"].append(tgt[keep])

    return {k: torch.cat(v, dim=0) for k, v in out.items()}


@torch.no_grad()
def evaluate_v2_vs_ev(
    dp: TuridDPEngine,
    net: CarolinaV2Net,
    k_players: int,
    games_per_seat: int = 200,
    use_residual: bool = True,
    max_rolls_cap: int = 16,
    max_batch: int = 64,
) -> dict[str, float]:
    """Seat-balanced arena: 1 CaROLINa v2 (EV->Max-Win) vs (K-1) 492.5 Max-EV opponents."""
    net.eval()
    device = dp.device
    total_eq = 0.0
    total_games = 0
    h_scores, o_scores = [], []

    for hero_seat in range(k_players):
        rem = games_per_seat
        while rem > 0:
            B = min(rem, max_batch)
            rem -= B
            masks = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            uppers = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            scores = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            extras = torch.zeros((B, k_players), dtype=torch.int32, device=device)

            for rnd in range(N_CELLS):
                open_left = N_CELLS - rnd
                hero_ev_phase = net.should_play_ev(open_left, k_players)
                for seat in range(k_players):
                    rh = (ROLLS_PER_TURN + extras[:, seat]).clamp(max=max_rolls_cap).to(torch.int64)
                    if seat == hero_seat and not hero_ev_phase:
                        o_m, o_u, o_e, o_s, o_v = gather_opponents(masks, uppers, extras, scores, seat)
                        opp_ctx = net.encode_opponents(o_m, o_u, o_e, o_s, o_v)
                        lv = net.eval_leaves(dp, masks[:, seat], uppers[:, seat], scores[:, seat], rh, opp_ctx, use_residual=use_residual)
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
            h_scores.append(scores[:, hero_seat].to(torch.float32))
            others = [j for j in range(k_players) if j != hero_seat]
            o_scores.append(scores[:, others].to(torch.float32).reshape(-1))

    win_rate = 100.0 * total_eq / total_games
    par = 100.0 / k_players
    hs = torch.cat(h_scores)
    os_ = torch.cat(o_scores)
    return {
        "win_rate": win_rate,
        "edge": win_rate - par,
        "hero_mean": float(hs.mean().item()),
        "hero_std": float(hs.std().item()),
        "ev_mean": float(os_.mean().item()),
        "ev_std": float(os_.std().item()),
        "games": total_games,
    }


def parse_switch_open(spec: str) -> dict[int, int]:
    out = dict(DEFAULT_SWITCH_OPEN)
    if not spec:
        return out
    for part in spec.split(","):
        k_s, v_s = part.strip().split(":")
        out[int(k_s)] = int(v_s)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="CaROLINa v2 Trainer (EV-Opening -> Mean-Aligned Cross-Attention Max-Win)")
    parser.add_argument("--stage1", type=str, default="../turid/checkpoints/turid_stage1_best.pt")
    parser.add_argument("--switch-open", type=str, default="2:11,3:13,4:15,5:16", help="K:open_threshold map (EV while open>T)")
    parser.add_argument("--iters", type=int, default=140)
    parser.add_argument("--grad-steps", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--buffer-size", type=int, default=160_000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--delta-reg", type=float, default=2e-4)
    parser.add_argument("--opp-dim", type=int, default=128)
    parser.add_argument("--res-dim", type=int, default=160)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-games-per-seat", type=int, default=200)
    parser.add_argument("--out", type=str, default="checkpoints/carolina_v2_best.pt")
    args = parser.parse_args()

    set_keep_awake(True)
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        base_dir = Path(__file__).resolve().parent
        s1_path = Path(args.stage1) if Path(args.stage1).is_absolute() else (base_dir / args.stage1).resolve()
        ckpt = torch.load(s1_path, map_location=device, weights_only=True)
        cfg = ckpt["config"]
        sw = parse_switch_open(args.switch_open)

        print(f"CaROLINa v2 training on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
        print(f"Switch thresholds (EV while open > T, Max-Win when open <= T): {sw}", flush=True)

        dp = TuridDPEngine(device)
        net = CarolinaV2Net(
            hidden_dim=cfg["hidden_dim"],
            embed_dim=cfg["embed_dim"],
            n_blocks=cfg["n_blocks"],
            dist_hidden=cfg["dist_hidden"],
            opp_dim=args.opp_dim,
            res_dim=args.res_dim,
            switch_open=sw,
        ).to(device)
        net.encoder.load_state_dict(ckpt["encoder"])

        # Keep Stage-1 encoder 100% frozen
        for p in net.encoder.parameters():
            p.requires_grad_(False)
        net.encoder.eval()

        train_params = [p for n, p in net.named_parameters() if not n.startswith("encoder.")]
        out_path = base_dir / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()

        # Zero-Shot Arena (EV-Opening -> Mean-Aligned P_dist, delta=0!)
        print("\n--- Zero-Shot CaROLINa v2 (EV-Opening -> Mean-Aligned P_dist) vs 492.5 Max-EV ---", flush=True)
        zs_edges, zs_stats = [], {}
        for k in (2, 3, 4, 5):
            st = evaluate_v2_vs_ev(dp, net, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=False)
            zs_edges.append(st["edge"]); zs_stats[f"{k}p"] = st
            print(
                f"  {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
                f"v2={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}",
                flush=True,
            )
        best_avg_edge = sum(zs_edges) / len(zs_edges)
        print(f"  ZERO-SHOT AVG EDGE vs 492.5 Max-EV: {best_avg_edge:+.2f}%", flush=True)

        def save_ckpt(path: Path, avg_edge: float, stats: dict, iter_num: int) -> None:
            torch.save(
                {
                    "model": net.state_dict(),
                    "config": {
                        "hidden_dim": cfg["hidden_dim"],
                        "embed_dim": cfg["embed_dim"],
                        "n_blocks": cfg["n_blocks"],
                        "dist_hidden": cfg["dist_hidden"],
                        "opp_dim": args.opp_dim,
                        "res_dim": args.res_dim,
                        "switch_open": sw,
                    },
                    "avg_edge": avg_edge,
                    "best_avg_edge": max(best_avg_edge, avg_edge),
                    "arena_stats": stats,
                    "iter": iter_num,
                },
                path,
            )

        save_ckpt(out_path, best_avg_edge, zs_stats, 0)

        actor_net = copy.deepcopy(net).to(device)
        actor_net.eval()
        opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * 0.05)
        buf = CarolinaV2ReplayBuffer(args.buffer_size, device)

        for it in range(1, args.iters + 1):
            frac = it / args.iters
            explore_eps = max(0.005, 0.035 * (1.0 - frac))
            score_temp = max(0.002, 0.015 * (1.0 - frac))

            actor_net.eval()
            for k, n_games in BALANCED_GAMES_PER_K.items():
                ep = play_ev_opening_mp_batch(
                    dp, actor_net, k_players=k, batch_size=n_games,
                    explore_eps=explore_eps, score_temp=score_temp,
                    td_weight=0.65, mix_ev_prob=0.30,
                )
                buf.add(ep)

            net.train()
            net.encoder.eval()
            bce_sum = 0.0
            d_sum = 0.0
            for _ in range(args.grad_steps):
                if buf.size < args.batch_size:
                    break
                b = buf.sample(args.batch_size)
                opp_ctx = net.encode_opponents(b["opp_mask"], b["opp_upper"], b["opp_extra"], b["opp_score"], b["opp_valid"])
                with torch.no_grad():
                    my_emb, my_probs, my_ev = net.encoder.remaining_probs(b["my_mask"], b["my_upper"], b["my_extra"])
                g_idx = torch.arange(args.batch_size, device=device, dtype=torch.int64)
                win_prob, p_dist = net.evaluate_from_encoded_self(
                    my_emb, my_probs, my_ev, b["my_mask"], b["my_score"], g_idx, opp_ctx, use_residual=True
                )
                wp_c = win_prob.clamp(1e-5, 1.0 - 1e-5)
                bce = F.binary_cross_entropy(wp_c, b["target_win"].clamp(0.0, 1.0))
                delta_approx = torch.logit(wp_c) - torch.logit(p_dist.clamp(1e-5, 1.0 - 1e-5))
                loss = bce + args.delta_reg * delta_approx.pow(2).mean()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_params, 2.0)
                opt.step()
                bce_sum += float(bce.item())
                d_sum += float(delta_approx.abs().mean().item())

            sched.step()
            with torch.no_grad():
                for tp, p in zip(actor_net.parameters(), net.parameters()):
                    tp.data.mul_(0.90).add_(p.data, alpha=0.10)

            if it == 1 or it % 10 == 0:
                print(
                    f"[v2 {it:3d}/{args.iters}] bce={bce_sum/max(1,args.grad_steps):.4f} "
                    f"|delta|={d_sum/max(1,args.grad_steps):.3f} lr={sched.get_last_lr()[0]:.2e} "
                    f"buf={buf.size:6d} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

            if it % args.eval_every == 0 or it == args.iters:
                print(f"  >>> ARENA EVAL (v2 iter {it}, {args.eval_games_per_seat} games/seat vs 492.5 Max-EV):", flush=True)
                edges, stats = [], {}
                for k in (2, 3, 4, 5):
                    st = evaluate_v2_vs_ev(dp, net, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=True)
                    edges.append(st["edge"]); stats[f"{k}p"] = st
                    print(
                        f"      {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
                        f"v2={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}",
                        flush=True,
                    )
                avg_edge = sum(edges) / len(edges)
                latest_p = out_path.with_name(out_path.stem + "_latest" + out_path.suffix)
                save_ckpt(latest_p, avg_edge, stats, it)
                marker = ""
                if avg_edge > best_avg_edge:
                    best_avg_edge = avg_edge
                    save_ckpt(out_path, avg_edge, stats, it)
                    marker = " *BEST*"
                print(f"      AVG EDGE vs 492.5 Max-EV: {avg_edge:+.2f}%{marker}", flush=True)

        print(f"\nCaROLINa v2 training complete in {(time.time() - t0)/60.0:.1f} min -> {out_path} (best avg edge={best_avg_edge:+.2f}%)", flush=True)
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    main()
