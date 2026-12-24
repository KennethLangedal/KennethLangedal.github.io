"""End-to-end training & export runner for TURID:
Target-Uncertainty Representations from Iterative Dynamic-programming.

Keeps CaROLINa (`server/bot_weights.bin`, `trainer/checkpoints/*`) 100% untouched
and writes TURID checkpoints to `trainer/turid/checkpoints/` and runtime weights
to `server/turid_weights.bin`.
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import time
from pathlib import Path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def run_step(title: str, cmd: list[str], cwd: Path, log_file) -> None:
    banner = f"\n{'=' * 72}\n>>> {title}\n>>> CMD: {' '.join(cmd)}\n{'=' * 72}\n"
    print(banner, flush=True)
    log_file.write(banner)
    log_file.flush()

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_file.write(line)
        log_file.flush()
    rc = proc.wait()
    elapsed = (time.time() - t0) / 60.0
    footer = f"\n>>> {title} finished in {elapsed:.1f} min (exit={rc})\n"
    print(footer, flush=True)
    log_file.write(footer)
    log_file.flush()
    if rc != 0:
        raise RuntimeError(f"Step '{title}' failed with exit code {rc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end TURID Trainer & Exporter")
    parser.add_argument("--skip-stage1", action="store_true")
    args = parser.parse_args()

    turid_dir = Path(__file__).resolve().parent
    ckpt_dir = turid_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "turid_run.log"
    py = sys.executable

    set_keep_awake(True)
    t_all = time.time()
    try:
        with open(log_path, "a" if args.skip_stage1 else "w", encoding="utf-8") as lf:
            if not args.skip_stage1:
                run_step(
                    "TURID STAGE 1: Exact Expectimax Bellman Bottom-Up + Frozen Exact Distributional Bellman",
                    [py, "-u", "train_stage1.py", "--out", "checkpoints/turid_stage1_best.pt"],
                    turid_dir,
                    lf,
                )
                run_step(
                    "INTERMEDIATE EXPORT: TURID Stage 1 -> server/turid_weights.bin",
                    [py, "-u", "export_weights.py", "--ckpt", "checkpoints/turid_stage1_best.pt", "--out", "../../server/turid_weights.bin"],
                    turid_dir,
                    lf,
                )

            run_step(
                "TURID STAGE 2: Exact Target-Uncertainty Bellman + Transition-Balanced Self-Play",
                [py, "-u", "train_stage2.py", "--stage1", "checkpoints/turid_stage1_best.pt", "--out", "checkpoints/turid_stage2_best.pt"],
                turid_dir,
                lf,
            )

            run_step(
                "FINAL EXPORT: TURID Stage 2 -> server/turid_weights.bin",
                [py, "-u", "export_weights.py", "--ckpt", "checkpoints/turid_stage2_best.pt", "--out", "../../server/turid_weights.bin"],
                turid_dir,
                lf,
            )

            run_step(
                "PARITY CHECK: PyTorch <-> Node.js Bit-Exact Verification",
                [py, "-u", "verify_js_parity.py", "--ckpt", "checkpoints/turid_stage2_best.pt", "--bin", "../../server/turid_weights.bin"],
                turid_dir,
                lf,
            )

            run_step(
                "BENCHMARK: TURID vs TURID-MaxEV vs CaROLINa + Diagnostics",
                [py, "-u", "benchmark.py", "--turid", "checkpoints/turid_stage2_best.pt", "--games-per-seat", "250", "--ablate-ev-early"],
                turid_dir,
                lf,
            )

            print(f"\nALL TURID STEPS COMPLETE in {(time.time() - t_all)/60.0:.1f} min!\n", flush=True)
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    main()
