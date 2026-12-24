"""End-to-end Deep Training Runner for 6-dice Maxi Yatzy (2-5 Players, Option B+).

Runs:
  1. Stage 1: Distributional SheetEncoder (1000 iters, 128 games/iter = 128,000 games)
  2. Stage 2: Multiplayer AlphaZero Self-Play (600 iters, 2P-5P mixed + arena vs Max-EV)
  3. Situational Variance Diagnostics
  4. Weight Export -> `server/bot_weights.bin`

Also requests Windows `ES_SYSTEM_REQUIRED` while active so a locked screen never
auto-sleeps mid-run (display still turns off normally).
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
    parser = argparse.ArgumentParser(description="End-to-end Deep Training Runner for 6-dice Maxi Yatzy")
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help="Skip Stage 1 and intermediate export; resume directly from Stage 2 using existing checkpoints/stage1_best.pt",
    )
    args = parser.parse_args()

    trainer_dir = Path(__file__).resolve().parent
    ckpt_dir = trainer_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "deep_run.log"
    py = sys.executable

    if args.skip_stage1 and not (ckpt_dir / "stage1_best.pt").exists():
        raise FileNotFoundError(f"Cannot skip Stage 1: {ckpt_dir / 'stage1_best.pt'} not found")

    set_keep_awake(True)
    t_all = time.time()
    log_mode = "a" if args.skip_stage1 else "w"
    try:
        with open(log_path, log_mode, encoding="utf-8") as lf:
            if args.skip_stage1:
                resume_banner = f"\n\n{'#' * 72}\n>>> RESUMING FROM STAGE 2 ({time.strftime('%Y-%m-%d %H:%M:%S')})\n{'#' * 72}\n"
                print(resume_banner, flush=True)
                lf.write(resume_banner)
                lf.flush()
            else:
                run_step(
                    "STAGE 1: Two-Phase Distributional SheetEncoder (1A: 450 EV iters + 1B: 160 Dist iters)",
                    [
                        py, "-u", "train_stage1.py",
                        "--iters-ev", "450",
                        "--iters-dist", "160",
                        "--games-per-iter", "192",
                        "--es-per-iter", "64",
                        "--grad-steps", "40",
                        "--batch-size", "1024",
                        "--buffer-size", "100000",
                        "--hidden-dim", "256",
                        "--embed-dim", "128",
                        "--n-blocks", "4",
                        "--lr", "6e-4",
                        "--lam", "0.80",
                        "--eval-every", "50",
                        "--eval-games", "1024",
                        "--out", "checkpoints/stage1_best.pt",
                    ],
                    trainer_dir,
                    lf,
                )

                # Export Stage-1 weights immediately so the app already has a working Stage-1 model
                # while Stage 2 trains!
                run_step(
                    "INTERMEDIATE EXPORT: Stage 1 Distributional Model -> server/bot_weights.bin",
                    [py, "-u", "export_weights.py", "--ckpt", "checkpoints/stage1_best.pt", "--out", "../server/bot_weights.bin"],
                    trainer_dir,
                    lf,
                )

            run_step(
                "STAGE 2: 2-5P AlphaZero Max-Win Self-Play (600 iters x 96 MP games = 57.6k MP games)",
                [
                    py, "-u", "train_stage2.py",
                    "--stage1", "checkpoints/stage1_best.pt",
                    "--iters", "600",
                    "--games-per-k", "24",
                    "--grad-steps", "48",
                    "--batch-size", "1024",
                    "--buffer-size", "100000",
                    "--lr", "8e-4",
                    "--encoder-lr-scale", "0.03",
                    "--opp-dim", "128",
                    "--res-dim", "160",
                    "--eval-every", "40",
                    "--eval-games-per-seat", "256",
                    "--out", "checkpoints/stage2_best.pt",
                ],
                trainer_dir,
                lf,
            )

            run_step(
                "DIAGNOSTICS: Situational High-Variance Checks",
                [py, "-u", "diagnostics.py", "--ckpt", "checkpoints/stage2_best.pt"],
                trainer_dir,
                lf,
            )

            run_step(
                "FINAL EXPORT: Stage 2 AlphaZero Max-Win Model -> server/bot_weights.bin",
                [py, "-u", "export_weights.py", "--ckpt", "checkpoints/stage2_best.pt", "--out", "../server/bot_weights.bin"],
                trainer_dir,
                lf,
            )

            total_min = (time.time() - t_all) / 60.0
            done_msg = f"\nALL DEEP RUN STEPS COMPLETE in {total_min:.1f} min!\n"
            print(done_msg, flush=True)
            lf.write(done_msg)
            lf.flush()
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    main()
