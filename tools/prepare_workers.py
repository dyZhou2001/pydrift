from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simfile", required=True)
    parser.add_argument("--activation", required=True)
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--input-par", default=None)
    parser.add_argument("--allow-placeholder-run-all", action="store_true")
    parser.add_argument("--clean-existing-io", action="store_true")
    parser.add_argument("--no-activate", action="store_true")
    args = parser.parse_args()

    script = Path(__file__).with_name("make_run_all_from_simfile.py")

    for i in range(args.num_workers):
        out_dir = Path(args.runs_dir) / f"worker_{i:02d}"
        cmd = [
            sys.executable,
            str(script),
            "--simfile", args.simfile,
            "--activation", args.activation,
            "--out-dir", str(out_dir),
        ]

        if args.input_par:
            cmd += ["--input-par", args.input_par]
        if args.allow_placeholder_run_all:
            cmd += ["--allow-placeholder-run-all"]
        if args.clean_existing_io:
            cmd += ["--clean-existing-io"]
        if args.no_activate:
            cmd += ["--no-activate"]

        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
