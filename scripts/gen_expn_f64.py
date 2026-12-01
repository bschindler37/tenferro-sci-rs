# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Generate or check the binary64 E_n fixtures."""

import argparse
import math
from pathlib import Path
import platform
import struct

import mpmath as mp


DATA = Path(__file__).resolve().parents[1] / "crates/specials/tests/data/expn_f64.csv"
CF_DATA = DATA.with_name("expn_cf_f64.csv")
GENERATED = "2026-12-01"


def integral(n, x):
    # t = 1 + u / (x + n) in the defining integral (DLMF 8.19.2).
    scale = x + n

    def integrand(u):
        t = u / scale
        return mp.exp(-x * t - n * mp.log1p(t))

    return mp.exp(-x) / scale * mp.quad(integrand, [0, 1, 4, 16, 64, mp.inf])


def neighbors(x):
    return (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf))


def bits(x):
    return struct.pack(">d", x).hex()


def range_edges(n):
    for exponent in (1022, 1075):
        guess = exponent * mp.log(2) - mp.log(n + 700)
        edge = mp.findroot(lambda x: mp.log(integral(n, x)) + exponent * mp.log(2), guess)
        yield from neighbors(float(edge))


def large_order_inputs():
    cases = {(200, float.fromhex("0x1.b5d9dbc709b60p+8"))}
    for n in (50, 51, 52, 60, 100, 200, 500, 1000, 2**63 - 1):
        cases.update((n, x) for x in (math.ulp(0.0), 0.125, 10.0, 600.0, 730.0, 745.0))
        cases.update((n, x) for x in neighbors(1.0))
        cases.update((n, x) for x in neighbors(float(n) / 2) if x <= 745.0)
        cases.update((n, x) for x in neighbors(709.782712893384))

    with mp.workdps(75):
        for n in (51, 200, 2**63 - 1):
            # Include the nearest inputs on both sides of the output boundaries.
            cases.update((n, x) for x in range_edges(n))
    return sorted(cases)


def cf_inputs():
    cases = {(2, float.fromhex("0x1.2037a46a10f40p+0")),
             (5, float.fromhex("0x1.38abd0ae38370p+0"))}
    for n in (2, 3, 5, 20, 50):
        for edge in (1.0, 4.0, 16.0, 64.0, 709.782712893384):
            cases.update((n, x) for x in neighbors(edge))
    for n in (2, 50):
        for edge in (1.5, 2.0, 3.0, 400.0):
            cases.update((n, x) for x in neighbors(edge))
    for n in (5, 6, 12, 13, 24, 25):
        cases.update((n, x) for x in (math.nextafter(1.0, math.inf), 2.5, 4.0))
    with mp.workdps(75):
        for n in (2, 5, 50):
            cases.update((n, x) for x in range_edges(n))
    return sorted(cases)


def fixture(cases):
    lines = [
        f"# Generated {GENERATED} with mpmath {mp.__version__}, Python {platform.python_version()}.",
        "# Values are rounded from quadrature. SciPy parity is checked in reference.rs.",
        "# n,x_bits,reference_bits",
    ]
    for n, x in cases:
        with mp.workdps(75):
            reference = float(integral(n, mp.mpf(x)))
        with mp.workdps(120):
            assert reference == float(integral(n, mp.mpf(x))), (n, x)
        lines.append(f"{n},{bits(x)},{bits(reference)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, inputs in ((DATA, large_order_inputs), (CF_DATA, cf_inputs)):
        generated = fixture(inputs())
        if args.check:
            if path.read_text() != generated:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.write_text(generated)
