"""Situational variance diagnostics for MaxiWinNet vs Max-EV baseline.

Inspects concrete game states (trailing big, leading big, 5-player turn 1)
to verify that the Max-Win bot dynamically shifts between high-variance
lines when behind and safe lines when ahead.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from maxi_dp import MaxiDPEngine
from maxi_rules import CELL_LABELS, build_maxi_tables, dice_to_roll_id
from model import MaxiWinNet


def fmt_dice(counts) -> str:
    out = []
    for f, c in enumerate(counts):
        out.extend([str(f + 1)] * int(c))
    return "".join(out)


def fmt_hold(counts) -> str:
    s = fmt_dice(counts)
    return s if s else "(reroll all)"


@torch.no_grad()
def inspect_scenario(
    name: str,
    dp: MaxiDPEngine,
    net: MaxiWinNet,
    my_mask: int,
    my_upper: int,
    my_score: int,
    my_extra: int,
    opps: list[tuple[int, int, int, int]],  # [(mask, upper, extra, score), ...]
    dice: list[int],
    rolls_left_after_roll: int,
    use_residual: bool = True,
) -> None:
    device = dp.device
    tables = build_maxi_tables()
    roll_id = dice_to_roll_id(dice, tables)
    r_in_hand = rolls_left_after_roll + 1

    m = torch.tensor([my_mask], dtype=torch.int32, device=device)
    u = torch.tensor([my_upper], dtype=torch.int32, device=device)
    s = torch.tensor([my_score], dtype=torch.int32, device=device)
    rh = torch.tensor([r_in_hand], dtype=torch.int64, device=device)

    # Max-EV choice
    ev_leaves = dp.eval_stage1_leaves(net.encoder, m, u, rh)
    ev_sol = dp.solve_turns(ev_leaves, m, rh)
    ev_score_v = float(ev_sol.score_val[rolls_left_after_roll, 0, roll_id].item())
    ev_hold_v = float(ev_sol.best_hold_val[rolls_left_after_roll, 0, roll_id].item())
    if rolls_left_after_roll == 0 or ev_score_v >= ev_hold_v:
        ev_act = f"SCORE {CELL_LABELS[int(ev_sol.best_cell[rolls_left_after_roll, 0, roll_id].item())]} (exp +{ev_score_v:.1f})"
    else:
        hid = int(ev_sol.best_hold_id[rolls_left_after_roll, 0, roll_id].item())
        ev_act = f"KEEP {fmt_hold(tables.hold_counts[hid])} (exp +{ev_hold_v:.1f})"

    # Max-Win choice
    om = torch.zeros((1, 4), dtype=torch.int32, device=device)
    ou = torch.zeros((1, 4), dtype=torch.int32, device=device)
    oe = torch.zeros((1, 4), dtype=torch.int32, device=device)
    os_ = torch.zeros((1, 4), dtype=torch.int32, device=device)
    ov = torch.zeros((1, 4), dtype=torch.bool, device=device)
    for j, (pm, pu, pe, ps) in enumerate(opps):
        om[0, j], ou[0, j], oe[0, j], os_[0, j], ov[0, j] = pm, pu, pe, ps, True

    opp_ctx = net.encode_opponents(om, ou, oe, os_, ov)
    w_leaves = dp.eval_stage2_leaves(net, m, u, s, rh, opp_ctx, use_residual=use_residual)
    w_sol = dp.solve_turns(w_leaves, m, rh)
    w_score_v = float(w_sol.score_val[rolls_left_after_roll, 0, roll_id].item())
    w_hold_v = float(w_sol.best_hold_val[rolls_left_after_roll, 0, roll_id].item())
    if rolls_left_after_roll == 0 or w_score_v >= w_hold_v:
        w_act = f"SCORE {CELL_LABELS[int(w_sol.best_cell[rolls_left_after_roll, 0, roll_id].item())]} (win {100*w_score_v:.1f}%)"
    else:
        hid = int(w_sol.best_hold_id[rolls_left_after_roll, 0, roll_id].item())
        w_act = f"KEEP {fmt_hold(tables.hold_counts[hid])} (win {100*w_hold_v:.1f}%)"

    print(f"\n[{name}] dice={''.join(map(str, sorted(dice)))} rolls_left={rolls_left_after_roll}")
    print(f"  Max-EV  -> {ev_act}")
    print(f"  Max-Win -> {w_act}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = Path(__file__).resolve().parent / ckpt_path
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    net = MaxiWinNet(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        opp_dim=cfg.get("opp_dim", 96),
        res_dim=cfg.get("res_dim", 128),
    ).to(device)
    use_res = "model" in ckpt
    if use_res:
        net.load_state_dict(ckpt["model"])
    else:
        net.encoder.load_state_dict(ckpt["encoder"])
    net.eval()

    dp = MaxiDPEngine(device)

    # Scenario 1: Late game (2 cells open: Full House [15] & Maxi Yatzy [19]), rolled 5-5-5-6-6-6 (Castle/Full House=28!)
    # Compare Leading by 40 vs Trailing by 60 against a finished opponent!
    open_fh_my = ((1 << 20) - 1) & ~((1 << 15) | (1 << 19))
    full_mask = (1 << 20) - 1

    inspect_scenario(
        "Late-game LEADING (+40), rolled 555666 (FH=28 open, Maxi Yatzy=100 open)",
        dp, net,
        my_mask=open_fh_my, my_upper=84, my_score=440, my_extra=0,
        opps=[(full_mask, 84, 0, 425)],
        dice=[5, 5, 5, 6, 6, 6], rolls_left_after_roll=2, use_residual=use_res,
    )
    inspect_scenario(
        "Late-game TRAILING (-65), rolled 555666 (FH=28 open, Maxi Yatzy=100 open)",
        dp, net,
        my_mask=open_fh_my, my_upper=84, my_score=440, my_extra=0,
        opps=[(full_mask, 84, 0, 530)],
        dice=[5, 5, 5, 6, 6, 6], rolls_left_after_roll=2, use_residual=use_res,
    )
    inspect_scenario(
        "5-Player Turn 1 (4 opponents), rolled 1-2-3-4-5-6 (Full Straight=21)",
        dp, net,
        my_mask=0, my_upper=0, my_score=0, my_extra=0,
        opps=[(0, 0, 0, 0)] * 4,
        dice=[1, 2, 3, 4, 5, 6], rolls_left_after_roll=2, use_residual=use_res,
    )


if __name__ == "__main__":
    main()
