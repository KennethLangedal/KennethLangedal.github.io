"""Stage 2: Multiplayer AlphaZero Self-Play Trainer (2-5 Players, Maxi Yatzy).

Loads the Stage 1 Distributional `SheetEncoder` into `MaxiWinNet`, then trains
the permutation-invariant Opponent Encoder + Residual Win-Probability Head via
GPU-batched 2-5 player self-play with exact 1-turn Expectimax DP.

Continuously benchmarks against a frozen Max-EV baseline across 2P, 3P, 4P, and
5P rooms (seat-balanced) to verify true win-rate gains over EV-optimal play.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from maxi_dp import MaxiDPEngine
from maxi_rules import BONUS_TARGET, N_CELLS, ROLLS_PER_TURN
from model import MaxiWinNet, two_hot_encode

MAX_PLAYERS = 5
MAX_OPPS = MAX_PLAYERS - 1  # 4


class MPReplayBuffer:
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
        self.mc_rem = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, batch: dict[str, torch.Tensor]) -> None:
        n = batch["my_mask"].shape[0]
        fields = [
            "my_mask", "my_upper", "my_extra", "my_score",
            "opp_mask", "opp_upper", "opp_extra", "opp_score", "opp_valid",
            "target_win", "mc_rem",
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
            "mc_rem": self.mc_rem[idx],
        }


def compute_win_equities(final_scores: torch.Tensor) -> torch.Tensor:
    """Compute exact win equity `[B, K]` where ties split 1.0 equally among winners."""
    best = final_scores.max(dim=1, keepdim=True).values
    is_win = (final_scores == best).to(torch.float32)
    return is_win / is_win.sum(dim=1, keepdim=True)


def gather_opponents(
    masks: torch.Tensor,   # [B, K]
    uppers: torch.Tensor,  # [B, K]
    extras: torch.Tensor,  # [B, K]
    scores: torch.Tensor,  # [B, K]
    seat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack the K-1 opponents of `seat` into fixed width MAX_OPPS=4 tensors with boolean valid mask."""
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
def play_mp_selfplay_batch(
    dp: MaxiDPEngine,
    actor_net: MaxiWinNet,
    ev_encoder,
    k_players: int,
    batch_size: int,
    explore_eps: float = 0.0,
    score_temp: float = 0.0,
    td_weight: float = 0.35,
    use_residual: bool = True,
    mix_ev_prob: float = 0.20,
    max_rolls_cap: int = 16,
) -> dict[str, torch.Tensor]:
    """Simulate `batch_size` full `k_players`-player Maxi Yatzy games on GPU.

    Uses a single exact 1-turn DP pass per turn (2x faster) via the frozen `actor_net`
    snapshot, and mixes `mix_ev_prob` games with Max-EV opponents for robustness
    against both EV-optimal and adaptive opponents.
    """
    device = dp.device
    masks = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    uppers = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    scores = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)
    extras = torch.zeros((batch_size, k_players), dtype=torch.int32, device=device)

    # For a fraction of games, make seats 1..K-1 play pure Max-EV so the hero learns
    # both Nash self-play adaptation AND exploitation of EV-optimal opponents.
    is_mixed_game = (torch.rand(batch_size, device=device) < mix_ev_prob) if (ev_encoder is not None and mix_ev_prob > 0) else torch.zeros(batch_size, dtype=torch.bool, device=device)

    rec_my_mask = [[None] * k_players for _ in range(N_CELLS)]
    rec_my_upper = [[None] * k_players for _ in range(N_CELLS)]
    rec_my_extra = [[None] * k_players for _ in range(N_CELLS)]
    rec_my_score = [[None] * k_players for _ in range(N_CELLS)]
    rec_opp_mask = [[None] * k_players for _ in range(N_CELLS)]
    rec_opp_upper = [[None] * k_players for _ in range(N_CELLS)]
    rec_opp_extra = [[None] * k_players for _ in range(N_CELLS)]
    rec_opp_score = [[None] * k_players for _ in range(N_CELLS)]
    rec_opp_valid = [[None] * k_players for _ in range(N_CELLS)]
    rec_v_start = [[None] * k_players for _ in range(N_CELLS)]

    for rnd in range(N_CELLS):
        for seat in range(k_players):
            o_mask, o_upper, o_extra, o_score, o_valid = gather_opponents(masks, uppers, extras, scores, seat)
            opp_ctx = actor_net.encode_opponents(o_mask, o_upper, o_extra, o_score, o_valid)

            rolls_in_hand = (ROLLS_PER_TURN + extras[:, seat]).clamp(max=max_rolls_cap).to(torch.int64)
            leaf_vals = dp.eval_stage2_leaves(
                actor_net,
                masks[:, seat],
                uppers[:, seat],
                scores[:, seat],
                rolls_in_hand,
                opp_ctx,
                use_residual=use_residual,
            )
            sol = dp.solve_turns(leaf_vals, masks[:, seat], rolls_in_hand)
            rec_v_start[rnd][seat] = sol.v_turn_start.clamp(0.0, 1.0)

            # In mixed games, seats > 0 act using Max-EV policy instead of actor_net
            if seat > 0 and is_mixed_game.any():
                ev_leaves = dp.eval_stage1_leaves(ev_encoder, masks[:, seat], uppers[:, seat], rolls_in_hand)
                ev_sol = dp.solve_turns(ev_leaves, masks[:, seat], rolls_in_hand)
                r_actor = dp.simulate_turns(
                    sol, leaf_vals, masks[:, seat], uppers[:, seat], scores[:, seat], rolls_in_hand,
                    explore_eps=explore_eps, score_temp=score_temp,
                )
                r_ev = dp.simulate_turns(
                    ev_sol, ev_leaves, masks[:, seat], uppers[:, seat], scores[:, seat], rolls_in_hand,
                    explore_eps=0.0, score_temp=0.0,
                )
                m_mix = is_mixed_game
                new_mask = torch.where(m_mix, r_ev.new_mask, r_actor.new_mask)
                new_upper = torch.where(m_mix, r_ev.new_upper, r_actor.new_upper)
                new_score = torch.where(m_mix, r_ev.new_score, r_actor.new_score)
                new_extra = torch.where(m_mix, r_ev.new_extra, r_actor.new_extra)
            else:
                rollout = dp.simulate_turns(
                    sol,
                    leaf_vals,
                    masks[:, seat],
                    uppers[:, seat],
                    scores[:, seat],
                    rolls_in_hand,
                    explore_eps=explore_eps,
                    score_temp=score_temp,
                )
                new_mask = rollout.new_mask
                new_upper = rollout.new_upper
                new_score = rollout.new_score
                new_extra = rollout.new_extra

            masks[:, seat] = new_mask
            uppers[:, seat] = new_upper
            scores[:, seat] = new_score
            extras[:, seat] = new_extra

            rec_my_mask[rnd][seat] = new_mask
            rec_my_upper[rnd][seat] = new_upper
            rec_my_extra[rnd][seat] = new_extra
            rec_my_score[rnd][seat] = new_score
            rec_opp_mask[rnd][seat] = o_mask
            rec_opp_upper[rnd][seat] = o_upper
            rec_opp_extra[rnd][seat] = o_extra
            rec_opp_score[rnd][seat] = o_score
            rec_opp_valid[rnd][seat] = o_valid

    equities = compute_win_equities(scores)  # [B, K]

    # Assemble training targets for all rounds & seats (skipping round 19 last seat where game already ended)
    out_lists = {
        k: [] for k in [
            "my_mask", "my_upper", "my_extra", "my_score",
            "opp_mask", "opp_upper", "opp_extra", "opp_score", "opp_valid",
            "target_win", "mc_rem",
        ]
    }
    for rnd in range(N_CELLS):
        for seat in range(k_players):
            if rnd == N_CELLS - 1 and seat == k_players - 1:
                continue  # terminal board: everyone already finished
            z = equities[:, seat]
            if rnd < N_CELLS - 1:
                # 1-round Expectimax TD backup from this player's next turn start
                v_next = rec_v_start[rnd + 1][seat]
                target = (1.0 - td_weight) * z + td_weight * v_next
            else:
                target = z
            mc_rem = (scores[:, seat] - rec_my_score[rnd][seat]).to(torch.float32).clamp(min=0.0)
            out_lists["my_mask"].append(rec_my_mask[rnd][seat])
            out_lists["my_upper"].append(rec_my_upper[rnd][seat])
            out_lists["my_extra"].append(rec_my_extra[rnd][seat])
            out_lists["my_score"].append(rec_my_score[rnd][seat])
            out_lists["opp_mask"].append(rec_opp_mask[rnd][seat])
            out_lists["opp_upper"].append(rec_opp_upper[rnd][seat])
            out_lists["opp_extra"].append(rec_opp_extra[rnd][seat])
            out_lists["opp_score"].append(rec_opp_score[rnd][seat])
            out_lists["opp_valid"].append(rec_opp_valid[rnd][seat])
            out_lists["target_win"].append(target)
            out_lists["mc_rem"].append(mc_rem)

    result = {k: torch.cat(v, dim=0) for k, v in out_lists.items()}
    result["mean_score"] = scores.to(torch.float32).mean()
    return result


@torch.no_grad()
def evaluate_vs_ev_baseline(
    dp: MaxiDPEngine,
    win_net: MaxiWinNet,
    ev_encoder,
    k_players: int,
    games_per_seat: int = 128,
    use_residual: bool = True,
    max_rolls_cap: int = 16,
    max_batch: int = 64,
) -> dict[str, float]:
    """Seat-balanced arena: 1 Max-Win bot vs (K-1) Max-EV bots across all K seat positions."""
    win_net.eval()
    ev_encoder.eval()
    device = dp.device

    total_eq = 0.0
    total_games = 0
    win_scores = []
    ev_scores = []

    for hero_seat in range(k_players):
        rem_games = games_per_seat
        while rem_games > 0:
            B = min(rem_games, max_batch)
            rem_games -= B
            masks = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            uppers = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            scores = torch.zeros((B, k_players), dtype=torch.int32, device=device)
            extras = torch.zeros((B, k_players), dtype=torch.int32, device=device)

            for _rnd in range(N_CELLS):
                for seat in range(k_players):
                    rolls_in_hand = (ROLLS_PER_TURN + extras[:, seat]).clamp(max=max_rolls_cap).to(torch.int64)
                    if seat == hero_seat:
                        o_mask, o_upper, o_extra, o_score, o_valid = gather_opponents(masks, uppers, extras, scores, seat)
                        opp_ctx = win_net.encode_opponents(o_mask, o_upper, o_extra, o_score, o_valid)
                        leaf_vals = dp.eval_stage2_leaves(
                            win_net,
                            masks[:, seat],
                            uppers[:, seat],
                            scores[:, seat],
                            rolls_in_hand,
                            opp_ctx,
                            use_residual=use_residual,
                        )
                    else:
                        leaf_vals = dp.eval_stage1_leaves(ev_encoder, masks[:, seat], uppers[:, seat], rolls_in_hand)

                    sol = dp.solve_turns(leaf_vals, masks[:, seat], rolls_in_hand)
                    rollout = dp.simulate_turns(sol, leaf_vals, masks[:, seat], uppers[:, seat], scores[:, seat], rolls_in_hand)
                    masks[:, seat] = rollout.new_mask
                    uppers[:, seat] = rollout.new_upper
                    scores[:, seat] = rollout.new_score
                    extras[:, seat] = rollout.new_extra

            eq = compute_win_equities(scores)[:, hero_seat]
            total_eq += float(eq.sum().item())
            total_games += B
            win_scores.append(scores[:, hero_seat].to(torch.float32))
            other_seats = [j for j in range(k_players) if j != hero_seat]
            ev_scores.append(scores[:, other_seats].to(torch.float32).reshape(-1))

    win_rate = 100.0 * total_eq / total_games
    par_rate = 100.0 / k_players
    ws = torch.cat(win_scores)
    es = torch.cat(ev_scores)
    return {
        "win_rate": win_rate,
        "edge": win_rate - par_rate,
        "hero_mean": float(ws.mean().item()),
        "hero_std": float(ws.std().item()),
        "ev_mean": float(es.mean().item()),
        "ev_std": float(es.std().item()),
        "games": total_games,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: 2-5 Player Maxi Yatzy AlphaZero Max-Win Trainer")
    parser.add_argument("--stage1", type=str, default="checkpoints/stage1_best.pt", help="Stage 1 checkpoint")
    parser.add_argument("--iters", type=int, default=300, help="Self-play + gradient update iterations")
    parser.add_argument("--games-per-k", type=int, default=24, help="Parallel games per K in {2,3,4,5} per iter")
    parser.add_argument("--grad-steps", type=int, default=40, help="SGD steps per iteration")
    parser.add_argument("--batch-size", type=int, default=1024, help="Training minibatch size")
    parser.add_argument("--buffer-size", type=int, default=400_000, help="Replay buffer capacity")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for multiplayer residual head")
    parser.add_argument("--encoder-lr-scale", type=float, default=0.05, help="Relative LR for pretrained encoder")
    parser.add_argument("--opp-dim", type=int, default=128)
    parser.add_argument("--res-dim", type=int, default=160)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-games-per-seat", type=int, default=128)
    parser.add_argument("--out", type=str, default="checkpoints/stage2_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 2 training on device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    base_dir = Path(__file__).resolve().parent
    s1_path = base_dir / args.stage1
    ckpt = torch.load(s1_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    dp = MaxiDPEngine(device)
    net = MaxiWinNet(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        opp_dim=args.opp_dim,
        res_dim=args.res_dim,
    ).to(device)
    net.encoder.load_state_dict(ckpt["encoder"])

    # Frozen Stage-1 EV baseline for arena benchmarking
    ev_baseline = copy.deepcopy(net.encoder).to(device)
    ev_baseline.eval()
    for p in ev_baseline.parameters():
        p.requires_grad_(False)

    print(f"Loaded Stage 1 encoder from {s1_path} (solo mean={ckpt.get('best_mean', 0.0):.2f})")

    # Baseline Zero-Shot Arena (Stage 1 analytical prior P_dist before Stage 2 self-play)
    print("\n--- Zero-Shot Stage 1 Distributional Max-Win vs Max-EV Arena ---")
    for k in (2, 3, 4, 5):
        st = evaluate_vs_ev_baseline(dp, net, ev_baseline, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=False)
        print(
            f"  {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
            f"hero={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}"
        )

    actor_net = copy.deepcopy(net).to(device)
    actor_net.eval()

    head_params = [p for n, p in net.named_parameters() if not n.startswith("encoder.")]
    enc_params = [p for n, p in net.named_parameters() if n.startswith("encoder.")]
    param_groups = [{"params": head_params, "lr": args.lr}]
    if args.encoder_lr_scale > 0.0:
        param_groups.append({"params": enc_params, "lr": args.lr * args.encoder_lr_scale})
    else:
        for p in enc_params:
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters, eta_min=args.lr * 0.05)
    buf = MPReplayBuffer(args.buffer_size, device)

    out_path = base_dir / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_avg_edge = -1e9
    t0 = time.time()

    for it in range(1, args.iters + 1):
        frac = it / args.iters
        explore_eps = max(0.01, 0.08 * (1.0 - frac))
        score_temp = max(0.005, 0.04 * (1.0 - frac))
        td_weight = min(0.40, 0.15 + 0.25 * frac)

        actor_net.eval()
        for k in (2, 3, 4, 5):
            ep = play_mp_selfplay_batch(
                dp,
                actor_net,
                ev_baseline,
                k_players=k,
                batch_size=args.games_per_k,
                explore_eps=explore_eps,
                score_temp=score_temp,
                td_weight=td_weight,
                use_residual=True,
                mix_ev_prob=0.20,
            )
            buf.add(ep)

        net.train()
        bce_sum = 0.0
        for _ in range(args.grad_steps):
            if buf.size < args.batch_size:
                break
            b = buf.sample(args.batch_size)
            opp_ctx = net.encode_opponents(b["opp_mask"], b["opp_upper"], b["opp_extra"], b["opp_score"], b["opp_valid"])
            game_idx = torch.arange(args.batch_size, device=device, dtype=torch.int64)
            win_prob, _ = net.evaluate_self_afterstates(
                b["my_mask"], b["my_upper"], b["my_extra"], b["my_score"], game_idx, opp_ctx, use_residual=True
            )
            win_prob_c = win_prob.clamp(1e-5, 1.0 - 1e-5)
            bce = F.binary_cross_entropy(win_prob_c, b["target_win"])

            loss = bce
            if args.encoder_lr_scale > 0.0:
                # Anchor encoder distribution with realized MC remaining score so P_dist stays calibrated
                _, logits, _ = net.encoder(b["my_mask"], b["my_upper"], b["my_extra"])
                mc_dist = two_hot_encode(b["mc_rem"])
                dist_anchor = -(mc_dist * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                loss = bce + 0.05 * dist_anchor

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
            bce_sum += float(bce.item())

        scheduler.step()

        tau = 0.15
        with torch.no_grad():
            for tp, p in zip(actor_net.parameters(), net.parameters()):
                tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

        if it == 1 or it % 10 == 0:
            elapsed = time.time() - t0
            print(
                f"[Iter {it:4d}/{args.iters}] "
                f"bce={bce_sum / max(1, args.grad_steps):.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} "
                f"buf={buf.size:6d} ({elapsed:.1f}s)",
                flush=True,
            )

        if it % args.eval_every == 0 or it == args.iters:
            edges = []
            arena_stats = {}
            print(f"  >>> ARENA EVAL (iter {it}, {args.eval_games_per_seat} games/seat):", flush=True)
            for k in (2, 3, 4, 5):
                st = evaluate_vs_ev_baseline(
                    dp, net, ev_baseline, k_players=k, games_per_seat=args.eval_games_per_seat, use_residual=True
                )
                arena_stats[f"{k}p"] = st
                edges.append(st["edge"])
                print(
                    f"      {k}P: win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}%) | "
                    f"hero={st['hero_mean']:.1f}±{st['hero_std']:.1f} vs ev={st['ev_mean']:.1f}±{st['ev_std']:.1f}",
                    flush=True,
                )
            avg_edge = sum(edges) / len(edges)
            ckpt_payload = {
                "model": net.state_dict(),
                "config": {
                    "hidden_dim": cfg["hidden_dim"],
                    "embed_dim": cfg["embed_dim"],
                    "n_blocks": cfg["n_blocks"],
                    "opp_dim": net.opp_dim,
                    "res_dim": args.res_dim,
                },
                "avg_edge": avg_edge,
                "best_avg_edge": max(best_avg_edge, avg_edge),
                "arena_stats": arena_stats,
                "iter": it,
            }
            latest_path = out_path.with_name(out_path.stem + "_latest" + out_path.suffix)
            torch.save(ckpt_payload, latest_path)
            marker = ""
            if avg_edge > best_avg_edge:
                best_avg_edge = avg_edge
                torch.save(ckpt_payload, out_path)
                marker = " *BEST*"
            print(f"      AVG EDGE across 2P-5P: {avg_edge:+.2f}%{marker}", flush=True)


if __name__ == "__main__":
    main()
