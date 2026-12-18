#!/usr/bin/env python3
"""Compare all grid nodes, including the boundary, with the serial solution."""

import argparse
import math
import os
import sys

CASES = (("omp", 1, 20), ("mpi", 20, 1), ("hybrid", 20, 8),
         ("cuda", 1, 1), ("cuda", 2, 1))
TOL = 1e-8


def read_grid(path, m, n):
    values = []
    with open(path, encoding="ascii") as stream:
        for k, line in enumerate(stream):
            i, j = divmod(k, n + 1)
            try:
                x, y, w = map(float, line.split())
            except ValueError:
                raise ValueError("%s:%d: expected x y w" % (path, k + 1))
            if not all(map(math.isfinite, (x, y, w))):
                raise ValueError("%s:%d: non-finite value" % (path, k + 1))
            # Coordinates are written with ten decimal places, y varies fastest.
            if i > m or abs(x - 3*i/m) > 1e-10 or abs(y - 3*j/n) > 1e-10:
                raise ValueError("%s:%d: incorrect grid coordinates" % (path, k + 1))
            values.append(w)
    if len(values) != (m + 1) * (n + 1):
        raise ValueError("%s: incomplete grid (%d nodes)" % (path, len(values)))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default=".")
    directory = parser.parse_args().directory
    failed = False
    for m, n in ((80, 80), (128, 96)):
        prefix = os.path.join(directory, "check_%d_%d_" % (m, n))
        ref = read_grid(prefix + "seq.txt", m, n)
        for mode, ranks, threads in CASES:
            suffix = mode + str(ranks) if mode == "cuda" else mode
            path = prefix + suffix + ".txt"
            values = read_grid(path, m, n)
            error = max(abs(a - b) for a, b in zip(values, ref))
            print("CHECK mode=%s M=%d N=%d ranks=%d threads=%d max_abs=%.16e nodes=%d"
                  % (mode, m, n, ranks, threads, error, len(values)))
            if error > TOL:
                print("%s: max_abs exceeds %g" % (path, TOL), file=sys.stderr)
                failed = True
    return int(failed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
