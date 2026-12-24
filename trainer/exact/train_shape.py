"""Fits server/maxi_shape.bin: how a sheet's remaining score is spread around its exact mean.

    trainer/.venv/Scripts/python trainer/exact/train_shape.py <maxi-ev-v1.f32> <playouts.bin>

Labels are actual scores from exact Max-EV playouts (make_playouts.c), measured
relative to the exact mean from the table, so nothing is bootstrapped from the
network's own output. A second head learns the mean itself, for machines without
the table. About four minutes on a laptop GPU for 60 million sheets.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN, BLOCKS, INPUTS = 160, 3, 32
LOW, WIDTH, BINS = -324.0, 6.0, 96  # bin centres, in points relative to the mean
TARGET, FULL = 84, (1 << 20) - 1


def table_index():
    """Vectorised twin of rowIndex() in server/maxi_exact.js."""
    pop = np.array([bin(i).count("1") for i in range(1 << 14)], dtype=np.int64)
    cls, count = np.full((64, TARGET + 1), -1, np.int64), np.zeros(64, np.int64)
    for um in range(64):
        sums, left, dead = {0}, 0, None
        for f in range(6):
            if um >> f & 1:
                sums = {min(TARGET, s + q * (f + 1)) for s in sums for q in range(7)}
            else:
                left += 6 * (f + 1)
        for s in sorted(sums):
            if s + left < TARGET and dead is not None:
                cls[um, s] = dead
                continue
            if s + left < TARGET:
                dead = count[um]
            cls[um, s] = count[um]
            count[um] += 1
    rows = count[None] * (2 * (np.arange(15)[:, None] + pop[:64][None]) + 1)
    inner = np.concatenate([np.zeros((15, 1), np.int64), np.cumsum(rows, 1)], 1)
    block = np.concatenate([[0], np.cumsum(inner[pop, 64])])

    def index(mask, upper, banked):
        um, low = mask & 63, mask >> 6
        return block[low] + inner[pop[low], um] + cls[um, upper] * (2 * (pop[low] + pop[um]) + 1) + banked

    return index, int(block[-1])


def load(table: Path, playouts: Path):
    index, states = table_index()
    ev = np.memmap(table, np.float32, "r")
    assert len(ev) == states, "not a complete table"
    rec = np.fromfile(playouts, dtype=[("mask", "<u4"), ("upper", "u1"), ("banked", "u1"), ("left", "<u2")])
    mean = np.empty(len(rec), np.float32)
    for a in range(0, len(rec), 4_000_000):
        part = rec[a : a + 4_000_000]
        at = index(part["mask"].astype(np.int64), part["upper"].astype(np.int64), part["banked"].astype(np.int64))
        order = np.argsort(at)  # sequential reads are far faster
        mean[a + order] = ev[at[order]]
    delta = rec["left"] - mean
    bias, se = float(delta.mean()), float(delta.std() / math.sqrt(len(rec) / 13))
    print(f"{len(rec):,} sheets; playouts minus exact mean = {bias:+.3f} (noise about {se:.3f})")
    assert abs(bias) < 5 * se, "playouts and table disagree: rules or numbering differ"
    return rec, mean, delta.astype(np.float32)


BITS, FACES = torch.arange(20), torch.arange(1, 7).float()


def features(mask, upper, banked):
    """Must match features() in server/maxi_shape.js."""
    open_ = ((mask[:, None] >> BITS.to(mask.device)) & 1 == 0).float()
    faces = FACES.to(mask.device)
    u, e = upper.float(), banked.float()
    n, left, par = open_.sum(1), 6 * (open_[:, :6] * faces).sum(1), 4 * ((1 - open_[:, :6]) * faces).sum(1)
    done, dead = (u >= TARGET).float(), (u + left < TARGET).float()
    live = 1 - done - dead
    rest = [
        u / 84, done, dead, live * (u - par) / 20, live * (84 - u) / left.clamp(min=1),
        open_[:, :6].sum(1) / 6, n / 20, e / 20, torch.log1p(e) / 3.7, (e == 0).float(), e.clamp(max=4) / 4,
        (e / (n + 1)).clamp(max=3) / 3,
    ]
    return torch.cat([open_, torch.stack(rest, 1)], 1)


class ShapeNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.i = nn.Linear(INPUTS, HIDDEN)
        self.a = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in range(BLOCKS))
        self.b = nn.ModuleList(nn.Linear(HIDDEN, HIDDEN) for _ in range(BLOCKS))
        self.p = nn.Linear(HIDDEN, BINS)
        self.v = nn.Linear(HIDDEN, 1)
        for layer in self.b:
            nn.init.zeros_(layer.weight)

    def forward(self, x):
        h = F.silu(self.i(x))
        for a, b in zip(self.a, self.b):
            h = h + b(F.silu(a(h)))
        h = F.silu(h)
        return self.p(h), 100 * self.v(h)[:, 0]


def losses(net, mask, upper, banked, mean, delta):
    logits, value = net(features(mask, upper, banked))
    logp = F.log_softmax(logits, 1)
    # Split each score between its two nearest bins, which keeps the mean intact.
    at = ((delta - LOW) / WIDTH).clamp(0, BINS - 1.001)
    lo, frac = at.long(), at - at.floor()
    nll = -(logp.gather(1, lo[:, None])[:, 0] * (1 - frac) + logp.gather(1, lo[:, None] + 1)[:, 0] * frac)
    offset = (logp.exp() * (LOW + WIDTH * torch.arange(BINS, device=delta.device))).sum(1)
    return nll, offset, value - mean


def export(net: ShapeNet, path: Path) -> None:
    state = {k: v.detach().cpu().numpy().astype("<f4") for k, v in net.state_dict().items()}
    header = json.dumps(dict(format="maxi-shape-v1", hidden=HIDDEN, blocks=BLOCKS, bins=BINS, lo=LOW, width=WIDTH, inputs=INPUTS, tensors=list(state))).encode()
    header += b" " * (-(len(header) + 4) % 16)
    path.write_bytes(struct.pack("<I", len(header)) + header + b"".join(v.tobytes() for v in state.values()))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("table", type=Path)
    cli.add_argument("playouts", type=Path)
    cli.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "server" / "maxi_shape.bin")
    cli.add_argument("--steps", type=int, default=24000)
    cli.add_argument("--batch", type=int, default=16384)
    args = cli.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rec, mean, delta = load(args.table, args.playouts)
    data = [torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in (rec["mask"].astype(np.int32), rec["upper"], rec["banked"], mean, delta)]
    del rec
    held_out = min(500_000, len(mean) // 10)
    n = len(mean) - held_out

    net, avg = ShapeNet().to(device), ShapeNet().to(device)
    avg.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    started = time.time()
    for step in range(args.steps):
        for group in opt.param_groups:
            group["lr"] = 2.5e-3 * min(1, (step + 1) / 500) * (0.5 * (1 + math.cos(math.pi * step / args.steps)) + 0.004)
        i = torch.randint(0, n, (args.batch,), device=device)
        nll, offset, err = losses(net, *(d[i] for d in data))
        loss = nll.mean() + 5e-4 * offset.square().mean() + 0.02 * F.smooth_l1_loss(err, torch.zeros_like(err), beta=2.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(avg.parameters()), list(net.parameters()), 1 - min(0.999, (step + 1) / (step + 10)))
            if step % (args.steps // 6) == 0 or step == args.steps - 1:
                parts = [losses(avg, *(d[a : a + 50_000] for d in data)) for a in range(n, n + held_out, 50_000)]
                nll, offset, err = (torch.cat(x) for x in zip(*parts))
                print(f"step {step:6d}  held-out: nll {nll.mean():.4f}  mean error {err.square().mean().sqrt():.2f} pts  {time.time() - started:.0f}s", flush=True)
    export(avg, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
