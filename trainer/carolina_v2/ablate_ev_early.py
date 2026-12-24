"""Controlled EV-Early Ablation on CaROLINa v1 + Full 4-Way Tournament.

Answers two questions rigorously with seat-balanced games across 2P, 3P, 4P, 5P:
1. Does playing EV in the start and switching to Max-Win later improve CaROLINa v1
   (both with original Stage-1 EV and with TURID's 492.5 EV)?
2. Full tournament comparing CaROLINa v1, CaROLINa v2 (EV->Max-Win), TURID, and 492.5 Max-EV!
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

from carolina_v2.model import CarolinaV2Net
from maxi_dp import MaxiDPEngine
from maxi_rules import N_CELLS, ROLLS_PER_TURN
from model import MaxiWinNet, SheetEncoder
from turid.dp import TuridDPEngine
from turid.model import TuridNet, TuridSheetEncoder
from turid.train_stage2 import compute_win_equities, gather_opponents


def load_carolina_v1(device: torch.device, trainer_dir: Path) -> tuple[MaxiWinNet, SheetEncoder]:
    ck2 = torch.load(trainer_dir / "checkpoints/stage2_best.pt", map_location=device, weights_only=True)
    cfg2 = ck2["config"]
    net = MaxiWinNet(
        hidden_dim=cfg2["hidden_dim"],
        embed_dim=cfg2["embed_dim"],
        n_blocks=cfg2["n_blocks"],
        opp_dim=cfg2.get("opp_dim", 96),
        res_dim=cfg2.get("res_dim", 128),
    ).to(device)
    net.load_state_dict(ck2["model"])
    net.eval()

    ck1 = torch.load(trainer_dir / "checkpoints/stage1_best.pt", map_location=device, weights_only=True)
    cfg1 = ck1["config"]
    enc1 = SheetEncoder(cfg1["hidden_dim"], cfg1["embed_dim"], cfg1["n_blocks"]).to(device)
    enc1.load_state_dict(ck1["encoder"])
    enc1.eval()
    return net, enc1


def load_turid_stage1(device: torch.device, trainer_dir: Path) -> TuridSheetEncoder:
    ck = torch.load(trainer_dir / "turid/checkpoints/turid_stage1_best.pt", map_location=device, weights_only=True)
    enc = TuridSheetEncoder(**ck["config"]).to(device)
    enc.load_state_dict(ck["encoder"])
    enc.eval()
    return enc


def load_turid(device: torch.device, trainer_dir: Path) -> TuridNet:
    ck = torch.load(trainer_dir / "turid/checkpoints/turid_stage2_best.pt", map_location=device, weights_only=True)
    cfg = ck["config"]
    net = TuridNet(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        dist_hidden=cfg["dist_hidden"],
        res_dim=cfg.get("res_dim", 160),
    ).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net


def load_carolina_v2(device: torch.device, trainer_dir: Path) -> CarolinaV2Net:
    ck = torch.load(trainer_dir / "carolina_v2/checkpoints/carolina_v2_best.pt", map_location=device, weights_only=True)
    cfg = ck["config"]
    sw = {int(k): int(v) for k, v in cfg["switch_open"].items()}
    net = CarolinaV2Net(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        dist_hidden=cfg["dist_hidden"],
        opp_dim=cfg["opp_dim"],
        res_dim=cfg["res_dim"],
        switch_open=sw,
    ).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net


@torch.no_grad()
def play_matchup(
    hero_fn,
    opp_fn,
    turid_dp: TuridDPEngine,
    k_players: int,
    games_per_seat: int = 200,
    max_batch: int = 64,
    max_rolls_cap: int = 16,
) -> dict[str, float]:
    """Generic seat-balanced arena: 1 hero vs (K-1) opponents."""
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
                    fn = hero_fn if seat == hero_seat else opp_fn
                    lv = fn(masks, uppers, scores, extras, seat, open_left, k_players, rh)
                    sol = turid_dp.solve_turns(lv, masks[:, seat], rh)
                    ro = turid_dp.simulate_turns(sol, lv, masks[:, seat], uppers[:, seat], scores[:, seat], rh)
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


def make_policy_fn(kind: str, dp_t: TuridDPEngine, dp_c: MaxiDPEngine, models: dict, switch_open: int | None = None):
    def fn(masks, uppers, scores, extras, seat, open_left, k_players, rh):
        if kind == "ev_492":
            return dp_t.eval_stage1_ev_leaves(models["turid_enc"], masks[:, seat], uppers[:, seat], rh)
        if kind == "ev_c1":
            return dp_c.eval_stage1_leaves(models["c1_enc"], masks[:, seat], uppers[:, seat], rh)
        if kind == "carolina_v1":
            if switch_open is not None and open_left > switch_open:
                return dp_c.eval_stage1_leaves(models["c1_enc"], masks[:, seat], uppers[:, seat], rh)
            om, ou, oe, os_, ov = gather_opponents(masks, uppers, extras, scores, seat)
            ctx = models["c1"].encode_opponents(om, ou, oe, os_, ov)
            return dp_c.eval_stage2_leaves(models["c1"], masks[:, seat], uppers[:, seat], scores[:, seat], rh, ctx, use_residual=True)
        if kind == "carolina_v1_ev492_open":
            if switch_open is not None and open_left > switch_open:
                return dp_t.eval_stage1_ev_leaves(models["turid_enc"], masks[:, seat], uppers[:, seat], rh)
            om, ou, oe, os_, ov = gather_opponents(masks, uppers, extras, scores, seat)
            ctx = models["c1"].encode_opponents(om, ou, oe, os_, ov)
            return dp_c.eval_stage2_leaves(models["c1"], masks[:, seat], uppers[:, seat], scores[:, seat], rh, ctx, use_residual=True)
        if kind == "turid":
            if switch_open is not None and open_left > switch_open:
                return dp_t.eval_stage1_ev_leaves(models["turid_enc"], masks[:, seat], uppers[:, seat], rh)
            om, ou, oe, os_, ov = gather_opponents(masks, uppers, extras, scores, seat)
            ctx = models["turid"].encode_opponents(om, ou, oe, os_, ov)
            return dp_t.eval_stage2_leaves(models["turid"], masks[:, seat], uppers[:, seat], scores[:, seat], rh, ctx, use_residual=True)
        if kind == "carolina_v2":
            net2 = models["c2"]
            use_ev = (open_left > switch_open) if switch_open is not None else net2.should_play_ev(open_left, k_players)
            if use_ev:
                return dp_t.eval_stage1_ev_leaves(net2.encoder, masks[:, seat], uppers[:, seat], rh)
            om, ou, oe, os_, ov = gather_opponents(masks, uppers, extras, scores, seat)
            ctx = net2.encode_opponents(om, ou, oe, os_, ov)
            return net2.eval_leaves(dp_t, masks[:, seat], uppers[:, seat], scores[:, seat], rh, ctx, use_residual=True)
        if kind == "carolina_v2_pdist":
            net2 = models["c2"]
            use_ev = (open_left > switch_open) if switch_open is not None else net2.should_play_ev(open_left, k_players)
            if use_ev:
                return dp_t.eval_stage1_ev_leaves(net2.encoder, masks[:, seat], uppers[:, seat], rh)
            om, ou, oe, os_, ov = gather_opponents(masks, uppers, extras, scores, seat)
            ctx = net2.encode_opponents(om, ou, oe, os_, ov)
            return net2.eval_leaves(dp_t, masks[:, seat], uppers[:, seat], scores[:, seat], rh, ctx, use_residual=False)
        raise ValueError(kind)
    return fn


def main() -> None:
    parser = argparse.ArgumentParser(description="EV-Early Ablation & 4-Way Tournament")
    parser.add_argument("--mode", choices=["ablate_v1", "tournament"], default="ablate_v1")
    parser.add_argument("--games-per-seat", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer_dir = Path(__file__).resolve().parent.parent
    dp_t = TuridDPEngine(device)
    dp_c = MaxiDPEngine(device)

    c1, c1_enc = load_carolina_v1(device, trainer_dir)
    turid_enc = load_turid_stage1(device, trainer_dir)
    models: dict = {"c1": c1, "c1_enc": c1_enc, "turid_enc": turid_enc}

    if args.mode == "ablate_v1":
        print(f"=== ABLATION 1: Original CaROLINa v1 playing its own Stage-1 EV while open > T (vs CaROLINa v1 from Turn 1) ===", flush=True)
        opp_c1 = make_policy_fn("carolina_v1", dp_t, dp_c, models, switch_open=20)
        for sw in (16, 14, 12, 10, 8):
            hero = make_policy_fn("carolina_v1", dp_t, dp_c, models, switch_open=sw)
            edges, parts = [], []
            for k in (2, 3, 4, 5):
                st = play_matchup(hero, opp_c1, dp_t, k, games_per_seat=args.games_per_seat)
                edges.append(st["edge"])
                parts.append(f"{k}P:{st['edge']:+5.2f}% (m={st['hero_mean']:.0f} vs {st['opp_mean']:.0f})")
            print(f"  EV(c1) while open>{sw:2d} ({20-sw:2d} EV turns): " + " | ".join(parts) + f" || AVG={sum(edges)/4:+.2f}%", flush=True)

        print(f"\n=== ABLATION 2: Mean-Aligned P_dist (492.5 EV backbone, zero training) playing 492.5 EV while open > T vs 492.5 Max-EV ===", flush=True)
        # Quick check of optimal switch_open using fresh zero-init CarolinaV2Net with Mean-Aligned P_dist!
        ck1 = torch.load(trainer_dir / "turid/checkpoints/turid_stage1_best.pt", map_location=device, weights_only=True)
        cfg1 = ck1["config"]
        c2_zs = CarolinaV2Net(**cfg1).to(device)
        c2_zs.encoder.load_state_dict(ck1["encoder"])
        c2_zs.eval()
        models["c2"] = c2_zs
        opp_ev492 = make_policy_fn("ev_492", dp_t, dp_c, models)
        for sw in (20, 16, 14, 12, 10, 8):
            hero = make_policy_fn("carolina_v2_pdist", dp_t, dp_c, models, switch_open=sw)
            edges, parts = [], []
            for k in (2, 3, 4, 5):
                st = play_matchup(hero, opp_ev492, dp_t, k, games_per_seat=args.games_per_seat)
                edges.append(st["edge"])
                parts.append(f"{k}P:{st['edge']:+5.2f}% (m={st['hero_mean']:.0f})")
            print(f"  MeanAligned P_dist, EV while open>{sw:2d}: " + " | ".join(parts) + f" || AVG={sum(edges)/4:+.2f}%", flush=True)
        return

    # Full 4-way tournament
    models["turid"] = load_turid(device, trainer_dir)
    models["c2"] = load_carolina_v2(device, trainer_dir)

    matchups = [
        ("CaROLINa v2 (EV->MaxWin) vs 492.5 Max-EV", "carolina_v2", "ev_492"),
        ("CaROLINa v2 (EV->MaxWin) vs CaROLINa v1", "carolina_v2", "carolina_v1"),
        ("TURID vs 492.5 Max-EV", "turid", "ev_492"),
        ("TURID vs CaROLINa v1", "turid", "carolina_v1"),
        ("CaROLINa v2 vs TURID", "carolina_v2", "turid"),
        ("CaROLINa v1 vs 492.5 Max-EV", "carolina_v1", "ev_492"),
    ]
    for title, h_kind, o_kind in matchups:
        print(f"\n=== {title} ({args.games_per_seat} games/seat) ===", flush=True)
        h_fn = make_policy_fn(h_kind, dp_t, dp_c, models)
        o_fn = make_policy_fn(o_kind, dp_t, dp_c, models)
        edges = []
        for k in (2, 3, 4, 5):
            st = play_matchup(h_fn, o_fn, dp_t, k, games_per_seat=args.games_per_seat)
            edges.append(st["edge"])
            print(
                f"  {k}P ({st['games']:4d}g): win={st['win_rate']:5.2f}% (edge {st['edge']:+5.2f}% ± {1.96*st['se']:.2f}%) | "
                f"hero={st['hero_mean']:.1f}±{st['hero_std']:.1f} (p90={st['hero_p90']:.0f}) vs "
                f"opp={st['opp_mean']:.1f}±{st['opp_std']:.1f} (p90={st['opp_p90']:.0f})",
                flush=True,
            )
        print(f"  AVG EDGE across 2P-5P: {sum(edges)/4:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
