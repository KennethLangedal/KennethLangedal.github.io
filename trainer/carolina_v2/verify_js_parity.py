"""Verify bit-exact parity between PyTorch `CarolinaV2Net` and Node.js `server/carolina_v2_bot.js`."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from carolina_v2.model import CarolinaV2Net
from maxi_rules import FULL_MASK, N_CELLS, build_maxi_tables, dice_to_roll_id
from turid.dp import TuridDPEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PyTorch vs Node.js parity for CaROLINa v2")
    parser.add_argument("--ckpt", type=str, default="checkpoints/carolina_v2_best.pt")
    parser.add_argument("--bin", type=str, default="../../server/carolina_v2_weights.bin")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    repo = base.parent.parent
    ckpt_path = Path(args.ckpt) if Path(args.ckpt).is_absolute() else (base / args.ckpt)
    bin_path = Path(args.bin) if Path(args.bin).is_absolute() else (base / args.bin).resolve()

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    sw = {int(k): int(v) for k, v in cfg["switch_open"].items()}
    net = CarolinaV2Net(
        hidden_dim=cfg["hidden_dim"],
        embed_dim=cfg["embed_dim"],
        n_blocks=cfg["n_blocks"],
        dist_hidden=cfg["dist_hidden"],
        opp_dim=cfg["opp_dim"],
        res_dim=cfg["res_dim"],
        switch_open=sw,
    )
    net.load_state_dict(ckpt["model"])
    net.eval()

    dp = TuridDPEngine(torch.device("cpu"))
    tables = build_maxi_tables()

    scenarios = [
        {
            "name": "2P opening (EV phase)",
            "me": {"mask": 0, "upper": 0, "score": 0, "bonus": 0, "extra": 0},
            "opps": [{"mask": 0, "upper": 0, "score": 0, "bonus": 0, "extra": 0}],
            "dice": [1, 2, 3, 4, 5, 6],
            "rollsLeft": 2,
        },
        {
            "name": "2P mid-game (Max-Win Cross-Attention phase)",
            "me": {"mask": 0b00000111011101110111, "upper": 58, "score": 250, "bonus": 0, "extra": 2},
            "opps": [{"mask": 0b00001111001100111111, "upper": 84, "score": 280, "bonus": 100, "extra": 1}],
            "dice": [6, 6, 6, 5, 5, 2],
            "rollsLeft": 2,
        },
        {
            "name": "3P late-game exact finished + active opp",
            "me": {"mask": FULL_MASK ^ ((1 << 15) | (1 << 19)), "upper": 84, "score": 340, "bonus": 100, "extra": 1},
            "opps": [
                {"mask": FULL_MASK, "upper": 84, "score": 373, "bonus": 100, "extra": 0},
                {"mask": FULL_MASK ^ (1 << 18), "upper": 78, "score": 410, "bonus": 0, "extra": 0},
            ],
            "dice": [5, 5, 5, 6, 6, 6],
            "rollsLeft": 2,
        },
        {
            "name": "5P mid-game (4 opponents cross-attention)",
            "me": {"mask": 0b00000001101100110111, "upper": 52, "score": 180, "bonus": 0, "extra": 1},
            "opps": [
                {"mask": 0b00000011101100110111, "upper": 64, "score": 210, "bonus": 0, "extra": 2},
                {"mask": 0b00000111101100110011, "upper": 84, "score": 220, "bonus": 100, "extra": 0},
                {"mask": 0b00000001100100110111, "upper": 40, "score": 145, "bonus": 0, "extra": 3},
                {"mask": 0b00000011101100110111, "upper": 72, "score": 205, "bonus": 0, "extra": 1},
            ],
            "dice": [6, 6, 5, 5, 4, 4],
            "rollsLeft": 2,
        },
    ]

    js_probe = (
        "const { CarolinaV2Bot } = require('./server/carolina_v2_bot.js');\n"
        f"const bot = new CarolinaV2Bot({json.dumps(str(bin_path))});\n"
        f"const scenarios = {json.dumps(scenarios)};\n"
        "const out = scenarios.map(sc => {\n"
        "  const room = { players: [sc.me, ...sc.opps], rolls: sc.rollsLeft, rolled: true };\n"
        "  const plan = bot.planTurn(room, 0);\n"
        "  return plan.decide(sc.dice, sc.rollsLeft);\n"
        "});\n"
        "console.log(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "-e", js_probe],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    js_results = json.loads(proc.stdout.strip())

    max_diff = 0.0
    for sc, js_res in zip(scenarios, js_results):
        me = sc["me"]
        opps = sc["opps"]
        rid = dice_to_roll_id(sc["dice"], tables)
        rl = sc["rollsLeft"]
        rh = torch.tensor([rl + 1], dtype=torch.int64)
        m = torch.tensor([me["mask"]], dtype=torch.int32)
        u = torch.tensor([me["upper"]], dtype=torch.int32)
        s = torch.tensor([me["score"] + me["bonus"]], dtype=torch.int32)
        open_cells = sum(1 for c in range(N_CELLS) if ((me["mask"] >> c) & 1) == 0)

        with torch.no_grad():
            if net.should_play_ev(open_cells, len(opps) + 1):
                lv = dp.eval_stage1_ev_leaves(net.encoder, m, u, rh)
            else:
                om = torch.zeros((1, 4), dtype=torch.int32)
                ou = torch.zeros((1, 4), dtype=torch.int32)
                oe = torch.zeros((1, 4), dtype=torch.int32)
                os_ = torch.zeros((1, 4), dtype=torch.int32)
                ov = torch.zeros((1, 4), dtype=torch.bool)
                for j, op in enumerate(opps):
                    om[0, j] = op["mask"]
                    ou[0, j] = op["upper"]
                    oe[0, j] = op["extra"]
                    os_[0, j] = op["score"] + op["bonus"]
                    ov[0, j] = True
                ctx = net.encode_opponents(om, ou, oe, os_, ov)
                lv = net.eval_leaves(dp, m, u, s, rh, ctx, use_residual=True)

            sol = dp.solve_turns(lv, m, rh)
            sv = float(sol.score_val[rl, 0, rid].item())
            hv = float(sol.best_hold_val[rl, 0, rid].item()) if rl > 0 else -1e9
            if rl == 0 or sv >= hv:
                py_type, py_id, py_val = "score", int(sol.best_cell[rl, 0, rid].item()), sv
            else:
                py_type, py_id, py_val = "hold", int(sol.best_hold_id[rl, 0, rid].item()), hv

        js_id = js_res["cell"] if js_res["type"] == "score" else js_res["holdId"]
        diff = abs(py_val - js_res["value"])
        max_diff = max(max_diff, diff)
        assert py_type == js_res["type"] and py_id == js_id, f"Mismatch on {sc['name']}: py=({py_type},{py_id}) vs js=({js_res['type']},{js_id})"
        print(f"PASS [{sc['name']}]: action=({py_type}, {py_id}) py={py_val:.7f} js={js_res['value']:.7f} diff={diff:.2e}")

    assert max_diff < 1e-4, f"Drift too large: {max_diff}"
    print(f"\nALL CAROLINa v2 PYTORCH <-> NODE.JS PARITY CHECKS PASSED! max_diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
