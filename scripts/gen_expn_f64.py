# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Generate or check the binary64 E_n fixtures and the tables of the power series.

Run with `uv run scripts/gen_expn_f64.py --check` to check the committed outputs. For x <= 1 the
kernel evaluates the power series of DLMF 8.19.8 as one polynomial in z = -x; its coefficients
come from 1/k!, 1/m and psi(n) = H_(n-1) - gamma (DLMF 5.4.14), each in two words, and its
length from a table by the binade of x.
"""

import argparse
import math
from pathlib import Path
import platform
import random
import struct

import mpmath as mp


DATA = Path(__file__).resolve().parents[1] / "crates/specials/tests/data/expn_f64.csv"
CF_DATA = DATA.with_name("expn_cf_f64.csv")
SERIES_DATA = DATA.with_name("expn_series_f64.csv")
TABLES = Path(__file__).resolve().parents[1] / "crates/specials/src/xsf/expn/series_tables.rs"
# Terms of the series: enough for x = 1; the kernel indexes RECIP by |k - n + 1| <= 49.
MAX_TERMS, MAX_ORDER = 23, 50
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


def series_inputs():
    # The worst inputs of the tenferro-sci-benchmark sweep of 2026-12-01 (Arb).
    cases = {(2, float.fromhex("0x1.ab909e83e5ef7p-1")), (2, float.fromhex("0x1.7bda0b9f48008p-1")),
             (3, float.fromhex("0x1.cf7f4abbbd7d8p-1")), (3, float.fromhex("0x1.d007117fb0a18p-1"))}
    rng = random.Random(20261201)
    for n in (2, 3, 4, 5, 6, 7, 8, 10, 20, 30, 49, 50):
        cases.update((n, x) for x in (math.ulp(0.0), 1e-300, 2.0**-30, math.nextafter(1.0, 0.0), 1.0))
        cases.update((n, 2.0**-k) for k in range(1, 9))
        cases.update((n, 1.0 - 2.0**-k) for k in (2, 3, 4, 6, 10, 20, 40))
        cases.update((n, rng.uniform(0.5, 1.0)) for _ in range(12))
        cases.update((n, rng.uniform(0.0, 0.5)) for _ in range(6))
    return sorted(cases)


def series_terms():
    # The number of terms for x in [2^-(i+1), 2^-i] (the first entry includes x = 1; the last
    # covers every smaller x): the terms from there on, with the logarithmic factor
    # psi(50) - ln x + 1 as their largest multiplier, add up to at most 2^-62 of E_50, the
    # smallest value of the binade for 2 <= n <= 50 (DLMF 8.19.8).
    table = []
    for i in range(64):
        hi, lo = mp.mpf(2) ** -i, mp.mpf(2) ** -(i + 1)
        floor = mp.expint(MAX_ORDER, hi)
        weight = mp.digamma(MAX_ORDER) - mp.log(lo) + 1
        k = 1
        while mp.nsum(lambda j: hi**j / mp.factorial(j), [k, mp.inf]) * weight > mp.mpf(2) ** -62 * floor:
            k += 1
        table.append(max(k, 2))
    assert table[0] <= MAX_TERMS
    return table


def series_tables():
    def words(v):
        hi = float(v)
        return hi, float(v - mp.mpf(hi))

    def tables():
        return ([words(1 / mp.factorial(k)) for k in range(MAX_TERMS)],
                [words(mp.mpf(1) / m) for m in range(1, MAX_ORDER)],
                [words(mp.digamma(n)) for n in range(2, MAX_ORDER + 1)],
                series_terms())

    with mp.workdps(90):
        inv_fact, recip, psi, terms = tables()
    with mp.workdps(160):
        assert (inv_fact, recip, psi, terms) == tables()

    def pairs(name, comment, rows):
        return [f"// {comment}", f"pub(super) const {name}: [(f64, f64); {len(rows)}] = [",
                *(f"    ({hi!r}, {lo!r})," for hi, lo in rows), "];", ""]

    lines = [
        "//! Tables of the binary64 E_n power series (DLMF 8.19.8, 5.4.14), as (high, low) words.",
        "//! Generated by scripts/gen_expn_f64.py.",
        "",
        *pairs("INV_FACT", f"1 / k! for 0 <= k < {MAX_TERMS}.", inv_fact),
        *pairs("RECIP", f"1 / m for 1 <= m < {MAX_ORDER}.", recip),
        *pairs("PSI", f"psi(n) = H_(n-1) - gamma for 2 <= n <= {MAX_ORDER}.", psi),
        "// The number of terms for x in [2^-(i+1), 2^-i]; the last entry covers every smaller x.",
        "#[rustfmt::skip]",
        f"pub(super) const TERMS: [u8; {len(terms)}] = [",
        *(f"    {', '.join(str(t) for t in terms[j:j + 16])}," for j in range(0, len(terms), 16)),
        "];",
    ]
    return "\n".join(lines) + "\n"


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
    outputs = [(DATA, lambda: fixture(large_order_inputs())), (CF_DATA, lambda: fixture(cf_inputs())),
               (SERIES_DATA, lambda: fixture(series_inputs())), (TABLES, series_tables)]
    for path, make in outputs:
        generated = make()
        if args.check:
            if path.read_text() != generated:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(generated)
