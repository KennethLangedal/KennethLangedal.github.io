"""Export CaROLINa v2 checkpoint to `server/carolina_v2_weights.bin` (`carolina-v2-net-v1`)."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import torch

_TRAINER_DIR = str(Path(__file__).resolve().parent.parent)
if _TRAINER_DIR not in sys.path:
    sys.path.insert(0, _TRAINER_DIR)

from carolina_v2.model import CarolinaV2Net


def export_carolina_v2(ckpt_path: Path, out_path: Path) -> None:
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
    state = net.state_dict()

    tensors_meta = []
    chunks = []
    byte_offset = 0
    total_params = 0

    for name, tensor in state.items():
        if name.endswith(".atoms") or name.endswith(".profile_offsets"):
            continue
        arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
        raw = arr.tobytes()
        tensors_meta.append({
            "name": name,
            "shape": list(arr.shape),
            "offset": byte_offset,
            "length": int(arr.size),
        })
        chunks.append(raw)
        byte_offset += len(raw)
        total_params += int(arr.size)

    manifest = {
        "format": "carolina-v2-net-v1",
        "stage": 2,
        "config": {
            "hidden_dim": net.encoder.hidden_dim,
            "embed_dim": net.encoder.embed_dim,
            "n_blocks": net.encoder.n_blocks,
            "dist_hidden": net.encoder.dist_hidden,
            "opp_dim": net.opp_dim,
            "res_dim": net.res_dim,
            "switch_open": {str(k): v for k, v in sw.items()},
        },
        "tensors": tensors_meta,
    }
    header_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(header_bytes) % 4)) % 4

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(header_bytes) + pad))
        f.write(header_bytes)
        if pad:
            f.write(b" " * pad)
        for chunk in chunks:
            f.write(chunk)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported CaROLINa v2 ({total_params:,} params) -> {out_path} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CaROLINa v2 checkpoint to Node.js binary")
    parser.add_argument("--ckpt", type=str, default="checkpoints/carolina_v2_best.pt")
    parser.add_argument("--out", type=str, default="../../server/carolina_v2_weights.bin")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    ckpt_path = Path(args.ckpt) if Path(args.ckpt).is_absolute() else (base / args.ckpt)
    out_path = Path(args.out) if Path(args.out).is_absolute() else (base / args.out).resolve()
    export_carolina_v2(ckpt_path, out_path)


if __name__ == "__main__":
    main()
