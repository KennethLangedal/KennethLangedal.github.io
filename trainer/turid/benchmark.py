"""Head-to-head Arena & Diagnostics: TURID vs CaROLINa vs TURID-MaxEV.

Evaluates:
1. TURID vs CaROLINa (`trainer/checkpoints/stage2_best.pt`) across 2P, 3P, 4P, 5P
2. TURID vs TURID-MaxEV (~495 EV) across 2P, 3P, 4P, 5P
3. Optional EV-early -> Max-Win-late cutoff ablation on TURID (testing 2P-5P)
4. Endgame & situational diagnostics (including exact 474 vs 473 finished-opp check)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from maxi_dp import MaxiDPEngine
from maxi_rules import CELL_LABELS, FULL_MASK, N_CELLS, ROLLS_PER_TURN, build_maxi_tables, dice_to_roll_id
from model import MaxiWinNet
from turid.dp import TuridDPEngine
from turid.model import TuridNet
from turid.train_stage2 import compute_win_equities, gather_opponents


def load_turid(ckpt_path: Path, device: torch.device) -> TuridNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    net = TuridNet(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        dist_hidden=cfg["dist_hidden"],
        res_dim=cfg.get("res_dim", 160),
    ).to(device)
    if "model" in ckpt:
        net.load_state_dict(ckpt["model"])
    else:
        net.encoder.load_state_dict(ckpt["encoder"])
    net.eval()
    return net


def load_carolina(ckpt_path: Path, device: torch.device) -> MaxiWinNet:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    net = MaxiWinNet(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        opp_dim=cfg.get("opp_dim", 96),
        res_dim=cfg.get("res_dim", 128),
    ).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    return net


@torch.no_grad()
def run_arena(
    turid_dp: TuridDPEngine,
    carolina_dp: MaxiDPEngine,
    turid: TuridNet,
    opponent_mode: str,  # "turid_ev" | "carolina" | "turid_pdist"
    carolina: MaxiWinNet | None,
    k_players: int,
    games_per_seat: int = 200,
    turid_use_residual: bool = True,
    turid_ev_early_open: int = 20,  # if open_cells > this, TURID plays pure EV
    max_rolls_cap: int = 16,
    max_batch: int = 64,
) -> dict[str, float]:
    """Seat-balanced arena: 1 TURID vs (K-1) opponents."""
    device = turid_dp.device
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
                for seat in range(k_players):
                    rh = (ROLLS_PER_TURN + extras[:, seat]).clamp(max=max_rolls_cap).to(torch.int64)
                    if seat == hero_seat:
                        if open_left > turid_ev_early_open:
                            lv = turid_dp.eval_stage1_ev_leaves(turid.encoder, masks[:, seat], uppers[:, seat], rh)
                        else:
                            o_m, o_u, o_e, o_s, o_v = gather_opponents(masks, uppers, extras, scores, seat)
                            opp_ctx = turid.encode_opponents(o_m, o_u, o_e, o_s, o_v)
                            lv = turid_dp.eval_stage2_leaves(
                                turid, masks[:, seat], uppers[:, seat], scores[:, seat], rh, opp_ctx,
                                use_residual=turid_use_residual,
                            )
                        sol = turid_dp.solve_turns(lv, masks[:, seat], rh)
                        ro = turid_dp.simulate_turns(sol, lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh)
                    elif opponent_mode == "turid_ev":
                        lv = turid_dp.eval_stage1_ev_leaves(turid.encoder, masks[:, seat], uppers[:, seat], rh)
                        sol = turid_dp.solve_turns(lv, masks[:, seat], rh)
                        ro = turid_dp.simulate_turns(sol, lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh)
                    elif opponent_mode == "turid_pdist":
                        o_m, o_u, o_e, o_s, o_v = gather_opponents(masks, uppers, extras, scores, seat)
                        opp_ctx = turid.encode_opponents(o_m, o_u, o_e, o_s, o_v)
                        lv = turid_dp.eval_stage2_leaves(
                            turid, masks[:, seat], uppers[:, seat], scores[:, seat], rh, opp_ctx, use_residual=False
                        )
                        sol = turid_dp.solve_turns(lv, masks[:, seat], rh)
                        ro = turid_dp.simulate_turns(sol, lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh)
                    elif opponent_mode == "carolina":
                        assert carolina is not None
                        o_m, o_u, o_e, o_s, o_v = gather_opponents(masks, uppers, extras, scores, seat)
                        opp_ctx = carolina.encode_opponents(o_m, o_u, o_e, o_s, o_v)
                        lv = carolina_dp.eval_stage2_leaves(
                            carolina, masks[:, seat], uppers[:, seat], scores[:, seat], rh, opp_ctx, use_residual=True
                        )
                        sol = carolina_dp.solve_turns(lv, masks[:, seat], rh)
                        ro = carolina_dp.simulate_turns(sol, lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh)
                    else:
                        raise ValueError(f"Unknown opponent_mode: {opponent_mode}")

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
    se = 100.0 * math.sqrt((par / 100.0) * (1.0 - par / 100.0) / total_games)
    hs = torch.cat(h_scores)
    os_ = torch.cat(o_scores)
    return {
        "win_rate": win_rate,
        "edge": win_rate - par,
        "se": se,
        "hero_mean": float(hs.mean().item()),
        "hero_std": float(hs.std().item()),
        "hero_p90": float(torch.quantile(hs, 0.90).item()),
        "opp_mean": float(os_.mean().item()),
        "opp_std": float(os_.std().item()),
        "opp_p90": float(torch.quantile(os_, 0.90).item()),
        "games": total_games,
    }


def fmt_dice(counts) -> str:
    out = []
    for f, c in enumerate(counts):
        out.extend([str(f + 1)] * int(c))
    return "".join(out) or "(reroll all)"


@torch.no_grad()
def run_diagnostics(dp: TuridDPEngine, net: TuridNet) -> None:
    device = dp.device
    tables = build_maxi_tables()

    def check(name, my_mask, my_upper, my_score, opps, dice, rolls_left):
        rid = dice_to_roll_id(dice, tables)
        rh = torch.tensor([rolls_left + 1], dtype=torch.int64, device=device)
        m = torch.tensor([my_mask], dtype=torch.int32, device=device)
        u = torch.tensor([my_upper], dtype=torch.int32, device=device)
        s = torch.tensor([my_score], dtype=torch.int32, device=device)

        ev_lv = dp.eval_stage1_ev_leaves(net.encoder, m, u, rh)
        ev_sol = dp.solve_turns(ev_lv, m, rh)
        ev_sv = float(ev_sol.score_val[rolls_left, 0, rid].item())
        ev_hv = float(ev_sol.best_hold_val[rolls_left, 0, rid].item())
        if rolls_left == 0 or ev_sv >= ev_hv:
            ev_act = f"SCORE {CELL_LABELS[int(ev_sol.best_cell[rolls_left, 0, rid].item())]} (ev +{ev_sv:.1f})"
        else:
            ev_act = f"KEEP {fmt_dice(tables.hold_counts[int(ev_sol.best_hold_id[rolls_left, 0, rid].item())])} (ev +{ev_hv:.1f})"

        om = torch.zeros((1, 4), dtype=torch.int32, device=device)
        ou = torch.zeros((1, 4), dtype=torch.int32, device=device)
        oe = torch.zeros((1, 4), dtype=torch.int32, device=device)
        os_ = torch.zeros((1, 4), dtype=torch.int32, device=device)
        ov = torch.zeros((1, 4), dtype=torch.bool, device=device)
        for j, (pm, pu, pe, ps) in enumerate(opps):
            om[0, j], ou[0, j], oe[0, j], os_[0, j], ov[0, j] = pm, pu, pe, ps, True

        ctx = net.encode_opponents(om, ou, oe, os_, ov)
        w_lv = dp.eval_stage2_leaves(net, m, u, s, rh, ctx, use_residual=True)
        w_sol = dp.solve_turns(w_lv, m, rh)
        w_sv = float(w_sol.score_val[rolls_left, 0, rid].item())
        w_hv = float(w_sol.best_hold_val[rolls_left, 0, rid].item())
        if rolls_left == 0 or w_sv >= w_hv:
            w_act = f"SCORE {CELL_LABELS[int(w_sol.best_cell[rolls_left, 0, rid].item())]} (win {100*w_sv:.1f}%)"
        else:
            w_act = f"KEEP {fmt_dice(tables.hold_counts[int(w_sol.best_hold_id[rolls_left, 0, rid].item())])} (win {100*w_hv:.1f}%)"

        print(f"\n[{name}] dice={''.join(map(str, sorted(dice)))} rolls_left={rolls_left}")
        print(f"  TURID-EV -> {ev_act}")
        print(f"  TURID    -> {w_act}")

    open_fh_my = FULL_MASK & ~((1 << 15) | (1 << 19))
    open_ch_my = FULL_MASK & ~((1 << 18) | (1 << 19))
    open_chance = FULL_MASK & ~(1 << 18)

    check("Late-game LEADING (+15), FH+MY open, rolled 555666", open_fh_my, 84, 440, [(FULL_MASK, 84, 0, 425)], [5, 5, 5, 6, 6, 6], 2)
    check("Late-game TRAILING (-90), FH+MY open, rolled 555666", open_fh_my, 84, 440, [(FULL_MASK, 84, 0, 530)], [5, 5, 5, 6, 6, 6], 2)
    check("Last-turn EXACT 1-pt cutoff (446+28=474 beats 473!), Chance open", open_chance, 84, 446, [(FULL_MASK, 84, 0, 473)], [3, 4, 5, 5, 5, 6], 2)
    check("Late-game TRAILING (-65), Chance+MY open, rolled 666643", open_ch_my, 84, 440, [(FULL_MASK, 84, 0, 505)], [6, 6, 6, 6, 4, 3], 2)
    check("5P Turn 1, rolled 123456 (Full Straight=21)", 0, 0, 0, [(0, 0, 0, 0)] * 4, [1, 2, 3, 4, 5, 6], 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="TURID Head-to-Head Arena & Diagnostics")
    parser.add_argument("--turid", type=str, default="checkpoints/turid_stage2_best.pt")
    parser.add_argument("--carolina", type=str, default="../checkpoints/stage2_best.pt")
    parser.add_argument("--games-per-seat", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ablate-ev-early", action="store_true", help="Also test EV-early cutoffs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = Path(__file__).resolve().parent

    turid_path = Path(args.turid) if Path(args.turid).is_absolute() else (base / args.turid)
    carolina_path = Path(args.carolina) if Path(args.carolina).is_absolute() else (base / args.carolina).resolve()

    turid = load_turid(turid_path, device)
    carolina = load_carolina(carolina_path, device) if carolina_path.exists() else None
    turid_dp = TuridDPEngine(device)
    carolina_dp = MaxiDPEngine(device)

    print(f"=== BENCHMARK 1: TURID vs TURID-MaxEV (~495 EV) ({args.games_per_seat} games/seat) ===", flush=True)
    edges = []
    for k in (2, 3, 4, 5):
        st = run_arena(turid_dp, carolina_dp, turid, "turid_ev", None, k, args.games_per_seat)
        edges.append(st["edge"])
        print(
            f"  {k}P ({st['games']:4d}g): win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}% ± {1.96*st['se']:.2f}%) | "
            f"TURID={st['hero_mean']:.1f}±{st['hero_std']:.1f} (p90={st['hero_p90']:.0f}) vs "
            f"EV={st['opp_mean']:.1f}±{st['opp_std']:.1f} (p90={st['opp_p90']:.0f})",
            flush=True,
        )
    print(f"  AVG EDGE vs TURID-MaxEV: {sum(edges)/len(edges):+.2f}%", flush=True)

    if carolina is not None:
        print(f"\n=== BENCHMARK 2: TURID vs CaROLINa ({args.games_per_seat} games/seat) ===", flush=True)
        c_edges = []
        for k in (2, 3, 4, 5):
            st = run_arena(turid_dp, carolina_dp, turid, "carolina", carolina, k, args.games_per_seat)
            c_edges.append(st["edge"])
            print(
                f"  {k}P ({st['games']:4d}g): win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}% ± {1.96*st['se']:.2f}%) | "
                f"TURID={st['hero_mean']:.1f}±{st['hero_std']:.1f} (p90={st['hero_p90']:.0f}) vs "
                f"CaROLINa={st['opp_mean']:.1f}±{st['opp_std']:.1f} (p90={st['opp_p90']:.0f})",
                flush=True,
            )
        print(f"  AVG EDGE vs CaROLINa: {sum(c_edges)/len(c_edges):+.2f}%", flush=True)

    if args.ablate_ev_early:
        print(f"\n=== BENCHMARK 3: EV-Early Cutoff Ablation (TURID vs TURID-MaxEV) ===", flush=True)
        for cutoff in (20, 14, 10):
            eb = []
            parts = []
            for k in (2, 3, 4, 5):
                st = run_arena(turid_dp, carolina_dp, turid, "turid_ev", None, k, min(150, args.games_per_seat), turid_ev_early_open=cutoff)
                eb.append(st["edge"])
                parts.append(f"{k}P:{st['edge']:+.2f}%")
            print(f"  EV while open>{cutoff:2d}: " + "  ".join(parts) + f"  | AVG={sum(eb)/len(eb):+.2f}%", flush=True)

    print("\n=== DIAGNOSTICS ===", flush=True)
    run_diagnostics(turid_dp, turid)


if __name__ == "__main__":
    main()
