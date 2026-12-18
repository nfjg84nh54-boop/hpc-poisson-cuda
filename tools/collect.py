#!/usr/bin/env python3
"""Check a complete comparison series and extract shareable LSF output."""
import argparse
import math
from pathlib import Path
import subprocess
import sys

from check import CASES


def collect(files, steps):
    expected = {(m, n, limit, mode, ranks, threads)
                for m, n, limit in [(80, 80, 0), (128, 96, 0), (16384, 16384, steps)]
                for mode, ranks, threads in CASES + (("seq", 1, 1),)}
    found, lines = {}, []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "Successfully completed." not in text:
            raise ValueError(f"{path}: missing LSF success record")
        lines.append("# " + path.name)
        for line in text.splitlines():
            if line.startswith("GPU rank="):
                lines.append(line)
            if not line.startswith("RESULT "):
                continue
            r = dict(pair.split("=", 1) for pair in line.split()[1:])
            key = (int(r["M"]), int(r["N"]), int(r["limit"]), r["mode"],
                   int(r["ranks"]), int(r["threads"]))
            if key not in expected or key in found:
                raise ValueError(f"Unexpected or repeated run: {key}")
            if float(r["delta"]) != 1e-8 or not all(math.isfinite(float(r[k]))
                                                    for k in ("diff", "center", "total", "solve")):
                raise ValueError(f"Invalid result: {key}")
            if key[2]:
                if int(r["steps"]) != steps:
                    raise ValueError(f"Wrong step count: {key}")
            elif float(r["diff"]) >= float(r["delta"]):
                raise ValueError(f"No convergence: {key}")
            found[key] = r
            lines.append(line)
    if expected != found.keys():
        raise ValueError(f"Missing runs: {sorted(expected - found.keys())}")
    for key, r in found.items():
        ref = found[key[:3] + ("seq", 1, 1)]
        if r["steps"] != ref["steps"] or abs(float(r["center"]) - float(ref["center"])) > 1e-8:
            raise ValueError(f"Mismatch vs serial reference: {key}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--directory", default=".", help="directory with check_*.txt")
    parser.add_argument("--steps", default=8, type=int)
    args = parser.parse_args()
    times = collect(args.logs, args.steps)
    checks = subprocess.check_output([sys.executable, str(Path(__file__).with_name("check.py")),
                                      args.directory], universal_newlines=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/times.log").write_text(times, encoding="utf-8")
    Path("results/checks.log").write_text(checks, encoding="utf-8")
    print(checks, end="")
