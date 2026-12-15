# Total Flatness and Isometry Rigidity of Wide-Angle Afocal, Retroreflecting, and Zero-Deflection Smooth Euclidean Billiards

**Authors:** Peiwei Wu, Qian Peng (corresponding author: `qianpeng@student.unimelb.edu.au`)

## Overview

This repository contains the LaTeX source (`main.tex`), compiled preprint (`main.pdf`), and standalone symbolic/numerical verification suite (`verify/verify.py`) for the paper *Total Flatness and Isometry Rigidity of Wide-Angle Afocal, Retroreflecting, and Zero-Deflection Smooth Euclidean Billiards*.

### Main Results (All Dimensions $d \ge 2$, All Reflection Counts $q \ge 1$)

1. **Formal Afocal Isometry Rigidity & Physical Total Flatness (Theorem 1):**
   - Any formal $q$-reflection chain $M_1, \dots, M_q \subset \mathbb{R}^d$ whose outgoing direction $u_q(x_\perp, u_0) = \psi(u_0)$ is formally independent of the transverse impact parameter $x_\perp$ must realize a fixed affine Euclidean isometry $\Phi(X) = OX + t$ equal to the product $h_W$ of reflections in its formally flat hyperplanes.
   - Under strictly positive physical flight lengths $\ell_1^*, \dots, \ell_{q-1}^* > 0$, **every mirror $M_1, \dots, M_q$ is formally flat**, yielding exact **corner-cube rigidity** ($q \ge d$) for retroreflection ($u_q = -u_0$), exact **periscope rigidity** ($q \ge 2$, $t \neq 0$) for zero deflection ($u_q = +u_0$), and total flatness for stigmatic mirror imaging.
2. **Uniform Finite-Order Nondegeneracy, Measure Zero, and Sharp Dimension $2d - 3$ (Theorem 2):**
   - Uniform computable order bound $N_{\mathrm{af}}(d, q)$ whenever at least one contact has $\operatorname{rank} S_{i_0} \ge 1$, giving $C^{N_{\mathrm{af}}(d, q)+1}$ sufficiency and $O(\varepsilon^{1/N_{\mathrm{af}}(d, q)})$ local measure bounds for near-constant-deflection rays.
   - Liouville measure zero on countable $C^\infty$ mirror systems with $\mathcal{H}^{d-1}(F_\infty) = 0$ against arbitrary countable-valued direction slices (including retroreflection, zero resistance, constant deflection, and afocal scattering), a countable union of smooth hypersurfaces of Hausdorff dimension at most $2d - 3$ when $F_\infty = \emptyset$, and a countable-$C^\infty$ invisibility obstruction in all $d \ge 2$ allowing flat faces.
3. **Complete Sharpness (Theorem 3):**
   - Signed-flight curved cancellations ($\sum \ell_i = 0$) show positivity of physical flights is essential for total flatness.
   - Smith–Volterra–Cantor Whitney $C^\infty$ mirror systems show $\mathcal{H}^{d-1}(F_\infty) = 0$ cannot be weakened to having no flat open subsets.
   - Unobstructed exterior spherical-cap obstacles attain Hausdorff dimension $2d - 3$ in every $d \ge 2$ for both exact retroreflection ($q = 2$, $c = 1/\sqrt{2}$) and exact zero deflection ($q = 3$, $c^* = (1+\sqrt{33})/8$).

## Repository Structure

- `main.tex` — Complete LaTeX source of the manuscript.
- `main.pdf` — Compiled PDF preprint.
- `verify/verify.py` — Standalone Python (`numpy`, `sympy`; run without `-O`) script providing symbolic and numerical diagnostics for the planar cotangent ansatz and four-block identity, dual-form and moving-contact stationarity tests, signed-flight curved cancellations, one-hit truncated jets and reflection ranks, fixed spherical exterior itineraries, and 10-stage Smith–Volterra–Cantor planar endpoint reflections.

## Reproducing the Verification and PDF

```bash
python3 verify/verify.py
tectonic main.tex
```

## License

This work is licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
