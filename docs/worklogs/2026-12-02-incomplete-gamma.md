# Incomplete gamma foundation of #14

This slice supplies P(a,x), Q(a,x), and their inverses in x. It leaves #14 open
for incomplete beta, the distribution wrappers and the Kolmogorov/Smirnov
functions. The core stays independent of tenferro and adds no dependencies.

The f64 paths translate the pinned xsf public gamma wrappers and Cephes igam /
igami kernels. The adaptive algorithms use the defining DLMF series and
continued fraction, and Temme's uniform expansion near a=x for a>=200. An exact
rational formal-series generator supplies double-double coefficients, rather
than widening the upstream f64 constants. Logarithmic prefactors avoid large
log-gamma subtraction. Inverse refinement uses the smaller tail and retains
both input words; an f64 answer is used only as a starting estimate.

A logarithmic prefactor's rounding error becomes relative error after exp.
The forward accuracy budget therefore includes a term proportional to the
absolute logarithm of the result. Near underflow, the absolute spacing of the
low word sets the attainable accuracy. Both terms are explicit in rustdoc and
in the oracle assertions; none is a relaxed fixture-specific tolerance.

The reference oracle uses mpmath gamma integrals and independently refined
inverses. For large shape it integrates the standardized gamma density or
expands that density directly, with no Temme coefficients shared with Rust.
Scaling the peak before quadrature is essential: an unscaled tiny integral
can falsely appear stable at two precisions because quadrature stops early.
Finite positive Poisson sums independently check the density expansion and
scaled quadrature at 256 and 640 bits, including a tail near 7.61e-212.

Mathematical accuracy and upstream parity remain separate. The GCC tolerance column is used throughout. On Darwin/aarch64 only, two
explicit inverse fallback rows (41 and 356) also allow the existing upstream
Darwin tolerance. These rows have zero GCC allowance beyond epsilon but
nonzero Darwin allowances; there is no blanket platform tolerance increase. All inputs also have
independent arbitrary-precision checks. SciPy 1.16.3 predates the pinned xsf
fix for tiny shape, and its flushed subnormal tails are checked as documented
upstream disagreements rather than made mathematical reference values.

All numerical loops are scalar, allocation-free and bounded. The uniform
expansion has fixed table dimensions; the ordinary series/fraction paths stop
at convergence. No hardware throughput or cross-platform determinism claim is
made by this implementation.

Requested cases are fingerprinted from the generators' input lists before
oracle evaluation, including both words and the applicable f64 subset. Tests
match those fingerprints against the fixtures and require a mathematical or
input-derived special-value assertion at every xsref input for each type.
Parity qualifications cannot bypass those assertions. Comparator mutations
verify rejection of zero for a representable tail, non-finite/wrong-sign
answers and loss of a Df64 low word.

Review follow-up: exhausted f64 series/fraction iterations retry the bounded
adaptive algorithm at f64 precision. The large-shape uniform branch recovers
representable tails beyond xsf's narrow asymptotic band without increasing the
original iteration cap. The two reported inputs are included in the generated
mathematical fixtures and case fingerprints; positive Poisson tail sums check
their oracle values at 256 and 640 bits. Zero and non-finite inverse shapes
reject every interior probability before complementary-tail recursion, while
the endpoint conventions remain explicit. The Boost applicability notice also
covers the igami-derived inverse file.

The dispatcher cross-provider review also found cancellation in adaptive P for
small shapes and tiny x: the Q-specific small-shape branch formed P as 1-Q.
It now evaluates the positive lower series directly when x<=a, retaining the
direct Q series for upper tails. Generated forward cases (0.09,1e-300),
(0.05,1e-100), (0.01,1e-200) and inverse cases (0.09,1e-27), (0.05,1e-5)
exercise this gap in the original input grid. Both the inverse oracle and
round-trip checks cover the inherited inverse error; the round-trip budget
accounts explicitly for subnormal spacing in a tiny root's low word.
