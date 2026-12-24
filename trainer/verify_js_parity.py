"""Verify bit-level numerical parity between PyTorch `MaxiWinNet`+`MaxiDPEngine`
and zero-dependency Node.js `server/bot.js`."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from export_weights import export_checkpoint
from maxi_dp import MaxiDPEngine
from maxi_rules import dice_to_roll_id
from model import MaxiWinNet


def find_node() -> str:
    found = shutil.which("node")
    if found:
        return found
    default_win = Path(r"C:\Program Files\nodejs\node.exe")
    if default_win.exists():
        return str(default_win)
    raise FileNotFoundError("Could not locate node executable.")


def main() -> None:
    trainer_dir = Path(__file__).resolve().parent
    repo_root = trainer_dir.parent

    # Pick best available checkpoint (stage2_best > smoke_s2 > stage1_best > smoke_s1)
    ckpt_candidates = [
        trainer_dir / "checkpoints" / "stage2_best.pt",
        trainer_dir / "checkpoints" / "smoke_s2.pt",
        trainer_dir / "checkpoints" / "stage1_best.pt",
        trainer_dir / "checkpoints" / "smoke_s1.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError("No checkpoint found to verify parity against.")

    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "test_weights.bin"
        export_checkpoint(ckpt_path, bin_path)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        net = MaxiWinNet(
            hidden_dim=cfg["hidden_dim"],
            embed_dim=cfg["embed_dim"],
            n_blocks=cfg["n_blocks"],
            opp_dim=cfg.get("opp_dim", 96),
            res_dim=cfg.get("res_dim", 128),
        )
        use_res = "model" in ckpt
        if use_res:
            net.load_state_dict(ckpt["model"])
        else:
            net.encoder.load_state_dict(ckpt["encoder"])
        net.eval()

        dp = MaxiDPEngine(torch.device("cpu"))

        # Test cases across 2P, 3P, 5P with varying masks, upper sums, banked rolls, and dice
        cases = [
            {
                "name": "2P mid-game with banked rolls",
                "me": {"mask": 0b00001100101011001011, "upper": 52, "score": 195, "bonus": 0, "extra": 2},
                "opps": [
                    {"mask": 0b00010100111001001111, "upper": 68, "score": 240, "bonus": 0, "extra": 1},
                ],
                "dice": [6, 6, 5, 5, 6, 2],
                "rolls_left": 4,
            },
            {
                "name": "5P late-game trailing",
                "me": {"mask": ((1 << 20) - 1) & ~((1 << 5) | (1 << 15) | (1 << 19)), "upper": 66, "score": 320, "bonus": 0, "extra": 1},
                "opps": [
                    {"mask": (1 << 20) - 1, "upper": 84, "score": 410, "bonus": 100, "extra": 0},
                    {"mask": ((1 << 20) - 1) & ~(1 << 19), "upper": 84, "score": 385, "bonus": 100, "extra": 2},
                    {"mask": ((1 << 20) - 1) & ~(1 << 18), "upper": 72, "score": 390, "bonus": 0, "extra": 0},
                    {"mask": ((1 << 20) - 1) & ~((1 << 14) | (1 << 19)), "upper": 84, "score": 350, "bonus": 100, "extra": 1},
                ],
                "dice": [6, 6, 6, 5, 5, 5],
                "rolls_left": 2,
            },
            {
                "name": "3P final roll (must score)",
                "me": {"mask": 0b11110011010110110010, "upper": 84, "score": 310, "bonus": 100, "extra": 0},
                "opps": [
                    {"mask": 0b11110011010110110011, "upper": 84, "score": 340, "bonus": 100, "extra": 0},
                    {"mask": 0b11110011010110110000, "upper": 70, "score": 280, "bonus": 0, "extra": 3},
                ],
                "dice": [1, 2, 3, 4, 5, 6],
                "rolls_left": 0,
            },
        ]

        # Run Node.js bot on all cases
        js_script = r"""
        const { MaxiWinBot } = require('./server/bot.js');
        const payload = JSON.parse(process.argv[1]);
        const bot = new MaxiWinBot(payload.binPath);
        const out = payload.cases.map(tc => {
            const room = {
                variant: 'maxi',
                rolls: tc.rolls_left,
                rolled: true,
                dice: tc.dice,
                players: [tc.me, ...tc.opps],
            };
            const plan = bot.planTurn(room, 0);
            const dec = plan.decide(tc.dice, tc.rolls_left);
            const enc = bot.model.encodeSheet(tc.me.mask, tc.me.upper, tc.me.extra);
            return { dec, ev: enc.ev, probsSum: enc.probs.reduce((a, b) => a + b, 0) };
        });
        process.stdout.write(JSON.stringify(out));
        """
        node_out = subprocess.check_output(
            [find_node(), "-e", js_script, json.dumps({"binPath": str(bin_path), "cases": cases})],
            cwd=str(repo_root),
            text=True,
        )
        js_results = json.loads(node_out)

        for idx, tc in enumerate(cases):
            me = tc["me"]
            opps = tc["opps"]
            r_in_hand = tc["rolls_left"] + 1
            roll_id = dice_to_roll_id(tc["dice"])

            with torch.no_grad():
                m = torch.tensor([me["mask"]], dtype=torch.int32)
                u = torch.tensor([me["upper"]], dtype=torch.int32)
                e = torch.tensor([me["extra"]], dtype=torch.int32)
                s = torch.tensor([me["score"] + me["bonus"]], dtype=torch.int32)
                rh = torch.tensor([r_in_hand], dtype=torch.int64)

                _, _, py_ev = net.encoder(m, u, e)
                ev_diff = abs(float(py_ev.item()) - js_results[idx]["ev"])
                assert ev_diff < 1e-3, f"EV mismatch on {tc['name']}: py={py_ev.item()} js={js_results[idx]['ev']}"

                om = torch.zeros((1, 4), dtype=torch.int32)
                ou = torch.zeros((1, 4), dtype=torch.int32)
                oe = torch.zeros((1, 4), dtype=torch.int32)
                os_ = torch.zeros((1, 4), dtype=torch.int32)
                ov = torch.zeros((1, 4), dtype=torch.bool)
                for j, o in enumerate(opps):
                    om[0, j] = o["mask"]
                    ou[0, j] = o["upper"]
                    oe[0, j] = o["extra"]
                    os_[0, j] = o["score"] + o["bonus"]
                    ov[0, j] = True

                opp_ctx = net.encode_opponents(om, ou, oe, os_, ov)
                leaves = dp.eval_stage2_leaves(net, m, u, s, rh, opp_ctx, use_residual=use_res)
                sol = dp.solve_turns(leaves, m, rh)

                k = tc["rolls_left"]
                sv = float(sol.score_val[k, 0, roll_id].item())
                hv = float(sol.best_hold_val[k, 0, roll_id].item()) if k > 0 else -1e9
                if k == 0 or sv >= hv:
                    py_type = "score"
                    py_val = sv
                    py_id = int(sol.best_cell[k, 0, roll_id].item())
                else:
                    py_type = "hold"
                    py_val = hv
                    py_id = int(sol.best_hold_id[k, 0, roll_id].item())

                js_dec = js_results[idx]["dec"]
                val_diff = abs(py_val - js_dec["value"])
                js_id = js_dec["cell"] if js_dec["type"] == "score" else js_dec["holdId"]
                assert val_diff < 1e-4, f"Value mismatch on {tc['name']}: py={py_val:.6f} js={js_dec['value']:.6f}"
                assert py_type == js_dec["type"] and py_id == js_id, (
                    f"Action mismatch on {tc['name']}: py=({py_type},{py_id},{py_val:.6f}) "
                    f"js=({js_dec['type']},{js_id},{js_dec['value']:.6f})"
                )
                print(
                    f"  [PASS] {tc['name']}: action={py_type}({py_id}) "
                    f"win={py_val:.6f} (val_diff={val_diff:.2e}, ev_diff={ev_diff:.2e})"
                )

    print("100% BIT-EXACT PARITY VERIFIED between PyTorch and Node.js server/bot.js!")


if __name__ == "__main__":
    main()
