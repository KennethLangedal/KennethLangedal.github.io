"""Export a trained TURID Stage-1 or Stage-2 checkpoint to `server/turid_weights.bin`.

Binary format (`turid-net-v1`):
- 4 bytes: uint32 little-endian header length `H`
- `H` bytes: UTF-8 JSON manifest `{ format, stage, config, tensors: [{ name, shape, offset, length }] }`
- Padding to 4-byte boundary
- Raw little-endian float32 tensor buffers concatenated in order.
"""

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

from turid.model import TuridNet


def export_turid_checkpoint(ckpt_path: Path, out_path: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]

    if "model" in ckpt:
        net = TuridNet(
            hidden_dim=cfg["hidden_dim"],
            embed_dim=cfg["embed_dim"],
            n_blocks=cfg["n_blocks"],
            dist_hidden=cfg["dist_hidden"],
            res_dim=cfg.get("res_dim", 160),
        )
        net.load_state_dict(ckpt["model"])
        stage = 2
    else:
        net = TuridNet(
            hidden_dim=cfg["hidden_dim"],
            embed_dim=cfg["embed_dim"],
            n_blocks=cfg["n_blocks"],
            dist_hidden=cfg["dist_hidden"],
        )
        net.encoder.load_state_dict(ckpt["encoder"])
        stage = 1

    state = net.state_dict()
    tensors_meta = []
    chunks = []
    byte_offset = 0
    total_params = 0

    for name, tensor in state.items():
        if name.endswith(".atoms") or name.endswith(".profile_offsets") or name.endswith(".quantile_probs"):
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
        "format": "turid-net-v1",
        "stage": stage,
        "config": {
            "hidden_dim": net.encoder.hidden_dim,
            "embed_dim": net.encoder.embed_dim,
            "n_blocks": net.encoder.n_blocks,
            "dist_hidden": net.encoder.dist_hidden,
            "res_dim": net.res_dim,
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
    print(f"Exported TURID stage-{stage} model ({total_params:,} params) -> {out_path} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TURID checkpoint to Node.js binary")
    parser.add_argument("--ckpt", type=str, default="checkpoints/turid_stage2_best.pt")
    parser.add_argument("--out", type=str, default="../../server/turid_weights.bin")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = base / ckpt_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (base / out_path).resolve()
    export_turid_checkpoint(ckpt_path, out_path)


if __name__ == "__main__":
    main()
