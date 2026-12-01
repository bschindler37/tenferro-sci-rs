### Added

- `specials`: the real Kelvin functions `ber`, `bei`, `ker`, `kei` and their
  derivatives `berp`, `beip`, `kerp`, `keip`, for `f64` (xsf's `klvna`) and
  `Df64` (series, trapezoidal integrals and Hankel expansions from the DLMF,
  within `8 ε (1 + |x|)` of the modulus of each pair, `ε = 2^-106`). Where
  xsf's intermediates overflow or round (`1003.78 < |x| < 1010` and
  `|x| > f64::MAX / (2 pi)` for the first kind, subnormal `x`), `f64` returns the finite value, and `keip` keeps the
  term `x/4` that xsf loses once `x^2/4` is subnormal (`x < 2.98e-154`); the
  second kind is `0` at `+inf` (xsf: NaN). (#66)
