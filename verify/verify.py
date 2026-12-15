"""Companion calculations for the paper on total flatness of afocal billiards.

Run with Python 3, NumPy (numpy) and SymPy (sympy), with assertions enabled.

1. Planar cotangent ansatz and four-block identity symbolically, plus
   numerical four-block compositions in dimensions 2 and 3.
2. Paraboloid and central quadric calculations (d=2,3), a wedge determinant
   (d=3), and normal D-stationarity for orthogonal cylinders (d=4) and
   a moving generator of a cone interchanged with a sphere (d=3).
3. Numerical signed flights for two inversions and a translation. The last
   root is initialized near the predicted negative sum of the positive flights.
4. Section 6 one-hit jet calculations illustrating N_af(d,1)=2 in d=2,3,4,
   the 3D normal wedge polynomial, and sampled reflection ranks in d=2,3,4.
5. A concave bowl (q=2) and a unit ball with a radius-two cap (q=3).
   Vary the frame in d=2,3,4 with the obstacles fixed. Check the output
   lines and finite differences in c. Check ten Smith-Volterra-Cantor
   stages and planar reflection laws at prescribed endpoints.

These are diagnostics. They do not certify the analytic arguments for
reduction, termination, clearance, dimension, measure or convergence.
"""

import math
from bisect import bisect_right
from decimal import Decimal, localcontext

if not __debug__:
    raise RuntimeError("Run without -O so assertions execute.")

import numpy as np
import sympy as sp


def test_1_symplectic_and_4block_commutator():
    print("[Test 1] Planar cotangent ansatz and four translated blocks")

    # --- Symbolic d = 2 ---
    q, p, w1, w2, z1, z2 = sp.symbols("q p w1 w2 z1 z2", real=True)
    psi = sp.Function("psi")(q)
    F = sp.Function("F")(q)
    psip = sp.diff(psi, q)
    Fp = sp.diff(F, q)

    def shift_2d(angle, vx, vy):
        return -vx * sp.sin(angle) + vy * sp.cos(angle)

    # Work on the branch psi'(q) != 0. Translation changes only momentum.
    def forward(angle, momentum, vx, vy):
        target = psi.subs(q, angle)
        shifted = momentum - shift_2d(angle, vx, vy)
        out = (shifted - Fp.subs(q, angle)) / psip.subs(q, angle)
        return target, out + shift_2d(target, vx, vy)

    def inverse(target, momentum, vx, vy):
        # Both inverse calls have target psi(q), whose local preimage is q.
        assert target == psi
        shifted = momentum - shift_2d(target, vx, vy)
        return q, sp.expand(shifted * psip + Fp + shift_2d(q, vx, vy))

    jac = sp.Matrix(forward(q, p, 0, 0)).jacobian([q, p])
    assert sp.cancel(jac.det() - 1) == 0
    q1, p1 = forward(q, p, w1, w2)
    q2, p2 = inverse(q1, p1, 0, 0)
    delta_w = psip * shift_2d(psi, w1, w2) - shift_2d(q, w1, w2)
    assert q2 == q and sp.expand(p2 - p - delta_w) == 0
    assert sp.diff(p2 - p, p) == 0
    # Compose T_z Phi T_{-z}, then T_{w+z} Phi^{-1} T_{-w-z}.
    q3, p3 = forward(q2, p2, z1, z2)
    q4, p4 = inverse(q3, p3, w1 + z1, w2 + z2)
    assert q4 == q and sp.cancel(p4 - p) == 0

    # --- Numerical d = 2 with nonlinear psi and nonlinear F ---
    def psi_num(th):
        return 1.3 * th + 0.15 * math.sin(2.0 * th)

    def psip_num(th):
        return 1.3 + 0.30 * math.cos(2.0 * th)

    def psi_inv_num(y):
        th = y / 1.3
        for _ in range(15):
            th -= (psi_num(th) - y) / psip_num(th)
        return th

    def Fp_num(th):
        return 0.4 * math.cos(3.0 * th) - 0.2 * math.sin(th)

    def Phi_num(th, pp):
        return psi_num(th), (pp - Fp_num(th)) / psip_num(th)

    def Phi_inv_num(th2, pp2):
        th = psi_inv_num(th2)
        return th, pp2 * psip_num(th) + Fp_num(th)

    def T_num(th, pp, vx, vy):
        return th, pp + (-vx * math.sin(th) + vy * math.cos(th))

    rng = np.random.default_rng(42)
    max_err_2d = 0.0
    for _ in range(30):
        th0, pp0 = rng.uniform(-0.8, 0.8, 2)
        wv = rng.uniform(-0.5, 0.5, 2)
        zv = rng.uniform(-0.5, 0.5, 2)
        s = T_num(*Phi_num(*T_num(th0, pp0, -wv[0], -wv[1])), wv[0], wv[1])
        s = Phi_inv_num(*s)
        assert abs(s[0] - th0) < 1e-14
        s = T_num(*Phi_num(*T_num(*s, -zv[0], -zv[1])), zv[0], zv[1])
        s = T_num(
            *Phi_inv_num(*T_num(*s, -(wv[0] + zv[0]), -(wv[1] + zv[1]))),
            wv[0] + zv[0],
            wv[1] + zv[1],
        )
        assert abs(s[0] - th0) < 1e-13 and abs(s[1] - pp0) < 1e-13
        max_err_2d = max(max_err_2d, abs(s[0] - th0), abs(s[1] - pp0))

    # --- Numerical d = 3 on T*S^2 with nonlinear psi and nonlinear F ---
    def du_3d(qvec):
        q1, q2 = qvec
        r = math.sqrt(1.0 - q1 * q1 - q2 * q2)
        return np.array([[1.0, 0.0], [0.0, 1.0], [-q1 / r, -q2 / r]])

    def psi_3d(qvec):
        q1, q2 = qvec
        return np.array(
            [0.8 * q1 + 0.1 * q2 + 0.12 * q1 * q2, -0.15 * q1 + 0.9 * q2 + 0.08 * q1 * q1]
        )

    def J_psi_3d(qvec):
        q1, q2 = qvec
        return np.array([[0.8 + 0.12 * q2, 0.1 + 0.12 * q1], [-0.15 + 0.16 * q1, 0.9]])

    def psi_3d_inv(yvec):
        qv = yvec.copy()
        for _ in range(15):
            qv = qv - np.linalg.solve(J_psi_3d(qv), psi_3d(qv) - yvec)
        return qv

    def dF_3d(qvec):
        q1, q2 = qvec
        return np.array([0.3 * q1 * q1 - 0.2 * q2, -0.2 * q1 + 0.4 * q2 * q2])

    def Phi_3d(qvec, pvec):
        yq = psi_3d(qvec)
        J = J_psi_3d(qvec)
        yp = np.linalg.solve(J.T, pvec - dF_3d(qvec))
        return yq, yp

    def Phi_3d_inv(yq, yp):
        qvec = psi_3d_inv(yq)
        J = J_psi_3d(qvec)
        pvec = J.T @ yp + dF_3d(qvec)
        return qvec, pvec

    def T_3d(qvec, pvec, wvec):
        return qvec, pvec + du_3d(qvec).T @ wvec

    max_err_3d = 0.0
    for _ in range(30):
        q0 = rng.uniform(-0.3, 0.3, 2)
        p0 = rng.uniform(-0.5, 0.5, 2)
        wv = rng.uniform(-0.4, 0.4, 3)
        zv = rng.uniform(-0.4, 0.4, 3)
        s = T_3d(*Phi_3d(*T_3d(q0, p0, -wv)), wv)
        s = Phi_3d_inv(*s)
        assert np.linalg.norm(s[0] - q0) < 1e-13
        s = T_3d(*Phi_3d(*T_3d(*s, -zv)), zv)
        s = T_3d(*Phi_3d_inv(*T_3d(*s, -(wv + zv))), wv + zv)
        assert np.linalg.norm(s[0] - q0) < 1e-13 and np.linalg.norm(s[1] - p0) < 1e-13
        max_err_3d = max(max_err_3d, np.linalg.norm(s[0] - q0), np.linalg.norm(s[1] - p0))
    print("  PASS  Symbolic d=2 determinant, fiber shift and four-block identity.")
    print(f"        30 trials each, max errors d=2 {max_err_2d:.2e}, d=3 {max_err_3d:.2e}.")


def test_2_dual_forms_and_stationarity():
    print("[Test 2] Symbolic dual forms, wedge determinant and moving contacts")

    # Paraboloids in the differentiated pencil equation of Section 4.
    # In d=2 the coefficient matrix is invertible for every nonzero real b.
    b1, b2, v1, v2, eta = sp.symbols("b1 b2 v1 v2 eta", real=True)
    x, y, z, c = sp.symbols("x y z c")
    form = 2 * (b1 * x + b2 * y) * (v1 * x + v2 * y) - eta * (x * x + y * y)
    coeffs = sp.Poly(form, x, y).coeffs()
    mat, rhs = sp.linear_eq_to_matrix(coeffs, [v1, v2, eta])
    assert rhs == sp.zeros(3, 1)
    assert sp.expand(mat.det() + 4 * (b1**2 + b2**2)) == 0

    # In d=3 the symmetric matrix on the left is singular.
    b = sp.Matrix([b1, b2, sp.Symbol("b3")])
    v = sp.Matrix([v1, v2, sp.Symbol("v3")])
    assert sp.expand((b * v.T + v * b.T).det()) == 0

    # Central case: compare both nonconstant powers of c after the shear.
    a = sp.Symbol("a", nonzero=True)
    for d in (2, 3):
        n = sp.Matrix([x, y, z][:d])
        shift = c + n.dot(v[:d, :])
        bn = n.dot(b[:d, :])
        shifted = sp.Poly(a * shift**2 + 2 * bn * shift + sp.Symbol("C"), c)
        assert shifted.nth(2) == a
        assert sp.expand(shifted.nth(1) - 2 * (a * n.dot(v[:d, :]) + bn)) == 0

    # The 3D wedge test modulo the flat direction e_3.
    normal = sp.Matrix(sp.symbols("n1:4"))
    r = sp.Matrix(sp.symbols("r1:4"))
    delta = sp.Matrix(sp.symbols("d1:4"))
    wedge = sp.Matrix.hstack(sp.eye(3)[:, 2], normal, r - delta).det()
    assert [wedge.diff(u) for u in delta] == [normal[1], -normal[0], 0]

    # D = d/dt. Use rational coordinates on the unit circle.
    t = sp.Symbol("t", real=True)
    U, V = (1 - t**2) / (1 + t**2), 2 * t / (1 + t**2)
    assert sp.cancel(U**2 + V**2 - 1) == 0

    def zero(vector):
        assert all(sp.cancel(entry) == 0 for entry in vector)

    # Two orthogonal circular cylinders in R^4 with different translations.
    # Each tangent reflection changes only passive coordinates of the other.
    nA, nB = sp.Matrix([U, V, 0, 0]), sp.Matrix([0, 0, V, U])
    sA, sB = sp.Matrix([t, 0, 0, t**2]), sp.Matrix([0, -t, t, 0])
    Q = sA + nA + sp.Matrix([0, 0, t, 2])
    P = sB + nB + sp.Matrix([1, t**2, 0, 0])
    Qnew = Q - 2 * nB.dot(Q - P) * nB
    Pnew = P - 2 * nA.dot(P - Q) * nA
    assert nA.dot(nB) == 0
    for X, Y, N, s in ((Q, Qnew, nA, sA), (P, Pnew, nB, sB)):
        assert any(sp.cancel(entry) != 0 for entry in Y - X)
        assert sp.cancel(N.dot(s.diff(t))) != 0
        assert sp.cancel(N.dot(X.diff(t) - s.diff(t))) == 0
        assert sp.cancel(N.dot(Y.diff(t) - s.diff(t))) == 0

    # Same block after removing its shift. P slides on a moving generator
    # of x^2+y^2=z^2, and Q on the unit sphere is reflected across T_P.
    # All identities are rational in t, away from singular parameters.
    P = (2 + t) * sp.Matrix([U, V, 1])
    Q = sp.Matrix([0, U, V])
    N = sp.Matrix([U, V, -1])
    H = sp.eye(3) - N * N.T  # N.N = 2, and the tangent plane contains 0.
    assert sp.cancel(N.dot(N) - 2) == sp.cancel(N.dot(P)) == 0
    assert sp.cancel(Q.dot(Q) - 1) == 0
    assert sp.cancel(N.diff(t).dot(N.diff(t))) != 0
    assert sp.cancel(N.dot(P.diff(t))) == sp.cancel(Q.dot(Q.diff(t))) == 0

    # R_Q(P) = P+2(1-Q.P)Q. Intersect the line from Q to R_Q(P)
    # with the generator through P.
    denom = sp.cancel(2 * P.dot(Q) - 1)
    assert denom != 0 and sp.cancel(denom - 1) != 0
    Pnew = (P / denom).applyfunc(sp.cancel)
    Qnew = (H * Q).applyfunc(sp.cancel)
    reflected_P = P - 2 * Q.dot(P - Q) * Q
    zero(Pnew - Q - (reflected_P - Q) / denom)
    assert sp.cancel(Qnew.dot(Qnew) - 1) == 0
    assert sp.cancel(N.dot(Pnew.diff(t))) == 0
    assert sp.cancel(Qnew.dot(Qnew.diff(t))) == 0

    # Compare both parts of R_P R_Q = R_Qnew R_Pnew. Reduce each
    # rational factor before composing the affine maps.
    def tangent(X, normal):
        norm_sq = sp.cancel(normal.dot(normal))
        linear = sp.eye(3) - 2 * normal * normal.T / norm_sq
        offset = 2 * sp.cancel(normal.dot(X)) * normal / norm_sq
        return linear.applyfunc(sp.cancel), offset.applyfunc(sp.cancel)

    A, a0 = tangent(Q, Q)
    B, b0 = tangent(P, N)
    Ap, ap = tangent(Qnew, Qnew)
    Bp, bp = tangent(Pnew, N)
    zero(B * A - Ap * Bp)
    zero(B * a0 + b0 - Ap * bp - ap)
    print("  PASS  Paraboloid determinants, central shift coefficients (d=2,3), 3D wedge.")
    print("        Normal stationarity for two cylinders (d=4) and a sphere/cone")
    print("        swap (d=3), including the latter's affine reflection product.")


def reflect(u, normal):
    """Numerical reflection with a possibly nonunit normal."""
    return u - (2.0 * (u @ normal) / (normal @ normal)) * normal


def foot(P, u):
    return P - ((P @ u) / (u @ u)) * u


def test_3_signed_cancellation():
    print("[Test 3] Numerical signed flights for two inversions and a translation")
    tol = 1e-13
    rng = np.random.default_rng(123)

    def curved_hit(X, u, surface, guess):
        # Newton iteration near a specified contact, without a first-hit search.
        time = guess
        for _ in range(20):
            value, gradient = surface(X + time * u)
            assert abs(gradient @ u) > 1e-8
            time -= value / (gradient @ u)
            if abs(value) < 1e-15:
                break
        P = X + time * u
        value, gradient = surface(P)
        assert abs(value) < tol and abs(gradient @ u) > 1e-8
        return time, P, reflect(u, gradient)

    def cubic(P):
        x, y = P
        h = x - y
        value = x + y - 3.0 - 0.12 * h**2 - 0.04 * h**3
        slope = 0.24 * h + 0.12 * h**2
        return value, np.array([1.0 - slope, 1.0 + slope])

    def paraboloid(P):
        x, y, z = P
        value = x + y + z - 4.0 - 0.1 * (x - y) ** 2 - 0.08 * (y - z) ** 2
        dx, dz = 0.2 * (x - y), 0.16 * (y - z)
        return value, np.array([1.0 - dx, 1.0 + dx - dz, 1.0 + dz])

    def graph(P):
        x, y = P
        return x - 0.5 - 0.1 * y**2 - 0.05 * y**3, np.array([1.0, -0.2 * y - 0.15 * y**2])

    def trial(X, u0, surface, guess, sign, offset):
        # h(X) = sign * X + offset. Pull the final graph back by h^{-1}.
        def image(Y):
            value, gradient = surface(sign * (Y - offset))
            return value, sign * gradient

        d = len(X)
        first, P1, u = curved_hit(X, u0, surface, guess)
        assert first > 0
        if d == 3:
            # Each coordinate plane leaves all later crossing times unchanged.
            assert np.all(P1 > 0) and np.all(u < 0)
            order = np.argsort(-P1 / u)
            planes = [(j, 0.0) for j in order]
        elif sign == -1:
            planes = [(0, 0.0), (1, 0.0)]  # x=0, then y=0
        else:
            planes = [(0, 0.0), (0, 1.0)]  # x=0, then x=1 gives t=(+2, 0)

        P = P1
        flights = []
        for j, level in planes:
            assert abs(u[j]) > 1e-8
            length = (level - P[j]) / u[j]
            P = P + length * u
            assert abs(P[j] - level) < tol
            u = reflect(u, np.eye(d)[j])
            flights.append(length)

        # Perturb the predicted negative sum before solving for the paired root.
        last, Pend, uend = curved_hit(P, u, image, -sum(flights) + 0.01)
        if d == 3:
            l1, l2, l3 = flights
            l4 = last
            assert l1 > 0 and l2 > 0 and l3 > 0 and l4 < 0
            assert abs(l4 + (l1 + l2 + l3)) < tol
        else:
            l1, l2 = flights
            l3 = last
            assert l1 > 0 and l2 > 0 and l3 < 0
            assert abs(l3 + (l1 + l2)) < tol
        assert np.linalg.norm(Pend - (sign * P1 + offset)) < tol
        expected_foot = foot(sign * X + offset, sign * u0)
        assert np.linalg.norm(foot(Pend, uend) - expected_foot) < tol
        error = np.linalg.norm(uend - sign * u0)
        assert error < tol
        return error

    errors = np.zeros((3, 30))
    for i in range(30):
        X = np.array([0.5, 0.7]) + rng.uniform(-0.15, 0.15, 2)
        angle = math.atan2(0.8, 0.6) + rng.uniform(-0.15, 0.15)
        u = np.array([math.cos(angle), math.sin(angle)])
        errors[0, i] = trial(X, u, cubic, 1.5, -1, np.zeros(2))

    for i in range(30):
        X = np.array([0.5, 0.6, 0.7]) + rng.uniform(-0.1, 0.1, 3)
        u = np.array([0.5, 0.6, 0.62]) + rng.uniform(-0.08, 0.08, 3)
        errors[1, i] = trial(X, u / np.linalg.norm(u), paraboloid, 2.0, -1, np.zeros(3))

    for i in range(30):
        X = np.array([0.0, 0.2]) + rng.uniform(-0.05, 0.05, 2)
        u = np.array([0.85, 0.52]) + rng.uniform(-0.05, 0.05, 2)
        errors[2, i] = trial(X, u / np.linalg.norm(u), graph, 0.6, 1, np.array([2.0, 0.0]))

    print("  PASS  30 trials each with positive prefix, negative last flight and")
    print("        zero sum, paired contact, foot and direction within 1e-13.")
    print(
        f"        Max direction errors for inversions (d=2,3) and t=(+2, 0) "
        f"{', '.join(f'{e:.2e}' for e in errors.max(axis=1))}."
    )


def wedge_squared(X, Y):
    return sum(
        (X[i] * Y[j] - X[j] * Y[i]) ** 2 for i in range(len(X)) for j in range(i + 1, len(X))
    )


def one_hit_jets(d):
    """Check the order-one witness and the order-two identities of Section 6."""
    m = d - 1
    b = sp.Matrix(sp.symbols(f"b0:{m}"))
    a = sp.Matrix(sp.symbols(f"a0:{m}", real=True))
    s = b.col_join(a)
    origin = dict.fromkeys(s, 0)
    P = sp.Matrix([*b, 0])
    u0 = sp.Matrix([*a, 1])
    u1 = sp.Matrix([0] * m + [-1])
    n = u0 - u1

    # T_1: algebraic residuals through degree one, differential residuals
    # through degree zero. No inter-contact flight occurs when q=1.
    algebraic = [u0.dot(u0) - 1, u1.dot(u1) - 1]
    algebraic.extend(u0[j] - a[j] * u0[-1] for j in range(m))
    algebraic.extend(P[j] - b[j] - a[j] * P[-1] for j in range(m))
    for residual in algebraic:
        assert all(coeff == 0 or sum(powers) > 1 for powers, coeff in sp.Poly(residual, *s).terms())
    differential = [n.dot(P.diff(x)) for x in s]
    differential.extend(b.col_join(a).jacobian(s) - sp.eye(2 * m))
    differential.extend(u1.jacobian(b))
    assert all(expr.subs(origin) == 0 for expr in differential)
    assert u0[-1] ** 2 > 0 and n.dot(n).subs(origin) > 0
    assert P.jacobian(s).subs(origin).rank() == m
    wedge = sum(wedge_squared(n, n.diff(x)) for x in s)
    assert wedge.subs(origin) == 4 * m > 0

    # T_2: use an arbitrary central slope, not the order-one witness.
    # For each b_k, slope and unit equations force D_b u0 = dr*w = 0.
    # D_b u1 = 0 is the afocal equation, hence D_b n = 0.
    w = sp.Matrix([*a, 1])
    r = sp.Symbol("r", real=True, nonzero=True)
    dr = sp.Symbol("dr")
    assert w.dot(w).is_positive
    unit_derivative = 2 * (r * w).dot(dr * w)
    assert sp.solve(unit_derivative, dr) == [0]
    db_n = (dr * w).subs(dr, 0) - sp.zeros(d, 1)
    assert db_n == sp.zeros(d, 1)

    # B has columns P_{b_k} = e_k + tau_k*w. In this basis w is transverse.
    tau = sp.Matrix(sp.symbols(f"tau0:{m}"))
    B = sp.eye(d)[:, :m] + w * tau.T
    assert sp.expand(B.row_join(w).det()) == 1
    N = sp.Matrix(sp.symbols(f"N0:{d}"))  # central n
    V = sp.Matrix(sp.symbols(f"V0:{d}"))  # arbitrary n_{a_j}
    A = sp.Matrix(sp.symbols(f"A0:{d}"))  # P_{a_j}
    C = sp.Matrix(sp.symbols(f"C0:{d}"))  # P_{a_j b_k}
    h, k = sp.symbols("h k")  # increments in a_j and b_k
    at_zero = {h: 0, k: 0}
    for j in range(m):
        column = B[:, j]
        # Only the mixed second coefficient of P enters the subtraction.
        position = h * A + k * column + h * k * C
        normal = N + h * V + k * db_n
        eq_b = normal.dot(position.diff(k))
        eq_a = normal.dot(position.diff(h))
        assert eq_b.subs(at_zero) == N.dot(column)
        cross = (eq_b.diff(h) - eq_a.diff(k)).subs(at_zero)
        assert sp.expand(cross - V.dot(column)) == 0

    # Thus B^T N = B^T V = 0. Check the exact decomposition for both
    # vectors: the part other than the multiple of D is linear in B^T X.
    D = (-tau).col_join(sp.Matrix([1 + tau.dot(a)]))
    assert (B.T * D).applyfunc(sp.expand) == sp.zeros(m, 1)
    assert sp.expand(w.dot(D)) == 1
    for X in (N, V):
        residuals = B.T * X
        remainder = sp.Matrix([*residuals, -a.dot(residuals)])
        assert (X - w.dot(X) * D - remainder).applyfunc(sp.expand) == sp.zeros(d, 1)
    # With the residuals zero all a-wedges vanish. The b-wedges vanish too.
    assert wedge_squared(w.dot(N) * D, w.dot(V) * D).expand() == 0
    assert wedge_squared(N, db_n) == 0


def test_4_jets_wedge_and_ranks():
    print("[Test 4] Section 6 one-hit jets, 3D wedge polynomial and reflection ranks")
    for d in (2, 3, 4):
        one_hit_jets(d)

    # n = lam*nu and Z = D_s nu = S(D_s P). Compute the polynomial
    # remainder before imposing nu.nu = 1 and nu.Z = 0.
    nu = sp.Matrix(sp.symbols("nu0:3"))
    Z = sp.Matrix(sp.symbols("z0:3"))
    lam, dlam = sp.symbols("lam dlam")
    n, dn = lam * nu, dlam * nu + lam * Z
    difference = wedge_squared(n, dn) - n.dot(n) ** 2 * Z.dot(Z)
    constraints = lam**4 * (nu.dot(Z) ** 2 + nu.dot(nu) * (nu.dot(nu) - 1) * Z.dot(Z))
    assert sp.expand(difference + constraints) == 0

    # Cartan-Dieudonne lower bound on samples of k reflections.
    rng = np.random.default_rng(99)
    for d in (2, 3, 4):
        for k in range(1, d + 2):
            O = np.eye(d)
            for _ in range(k):
                v = rng.normal(size=d)
                v /= np.linalg.norm(v)
                O = (np.eye(d) - 2.0 * np.outer(v, v)) @ O
            assert np.linalg.matrix_rank(np.eye(d) - O, tol=1e-10) <= k
    print("  PASS  q=1 degree-one witness and degree-two wedge obstruction (d=2,3,4),")
    print("        3D wedge polynomial and sampled rank(I-O) <= k (d=2,3,4).")


class SphericalCap:
    """Fixed axis, round face and rim parameters of the solid in Section 9."""

    def __init__(self, axis, radius, face, rim):
        assert 0 < face < rim < radius
        assert abs(axis @ axis - 1) < 1e-14
        self.axis = axis.copy()
        self.radius, self.face, self.rim = radius, face, rim
        self.delta, self.A = 0.05, 2.0
        self.min_height = math.sqrt(radius**2 - rim**2)
        self.outer_bound = radius + 2 * self.delta

    def check_face(self, P):
        x = self.axis @ P
        y = P - x * self.axis
        assert np.linalg.norm(y) < self.face
        assert x > self.min_height
        assert abs(x - math.sqrt(self.radius**2 - y @ y)) < 1e-13
        assert abs(P @ P - self.radius**2) < 1e-13

    def boundary_value(self, P):
        # Left side minus right side in the defining inequality of Section 9.
        x = self.axis @ P
        y = P - x * self.axis
        s, b, B = y @ y, self.face**2, self.rim**2
        h = 0.0 if s <= b else self.delta**2 * math.exp(self.A / (B - b) - self.A / (s - b))
        return (x - math.sqrt(self.radius**2 - s) - self.delta) ** 2 + h - self.delta**2


def bowl_itinerary(c, e1, e2, bowl):
    # From the +e1 end of the line, hit the upper-left then lower-left
    # portions of the concave unit bowl in the ray's frame at c=1/sqrt(2).
    u0 = -e1
    P1 = -math.sqrt(1 - c * c) * e1 + c * e2
    bowl.check_face(P1)
    assert np.linalg.norm(foot(P1, u0) - c * e2) < 1e-13
    assert P1 @ u0 > 0
    u1 = reflect(u0, P1)
    length = -2 * (P1 @ u1)
    assert length > 0
    P2 = P1 + length * u1
    bowl.check_face(P2)
    assert P1 @ u1 < 0 < P2 @ u1
    u2 = reflect(u1, P2)

    # From either contact, the outer tail first runs inside the sphere.
    # At the other sphere crossing it is below the cap and moving lower.
    for P, v in ((P1, -u0), (P2, u2)):
        assert abs(bowl.boundary_value(P)) < 1e-13
        crossing = -2 * (P @ v)
        assert crossing > 0 and bowl.axis @ v < 0
        assert bowl.axis @ (P + crossing * v) < bowl.min_height
    return u2, foot(P2, u2), (P1, P2)


def ball_cap_itinerary(c, e1, e2, cap):
    # Unit ball, concentric radius-two cap, then unit ball again.
    u0 = e1
    P1 = -math.sqrt(1 - c * c) * e1 + c * e2
    assert abs(P1 @ P1 - 1) < 1e-13 and P1 @ u0 < 0
    assert np.linalg.norm(foot(P1, u0) - c * e2) < 1e-13
    u1 = reflect(u0, P1)
    b = P1 @ u1
    length1 = -b + math.sqrt(b * b + cap.radius**2 - 1)
    assert length1 > 0
    P2 = P1 + length1 * u1
    cap.check_face(P2)
    assert abs(cap.boundary_value(P2)) < 1e-13
    assert 0 < P1 @ u1 < P2 @ u1

    u2 = reflect(u1, P2)
    b = P2 @ u2
    length2 = -b - math.sqrt(b * b - cap.radius**2 + 1)
    assert length2 > 0
    P3 = P2 + length2 * u2
    assert abs(P3 @ P3 - 1) < 1e-13 and P2 @ u2 < P3 @ u2 < 0
    u3 = reflect(u2, P3)

    # Each tail recedes from the ball. Check its height at both ends of
    # the part inside the cap's bounding sphere, even for tilted frames.
    for P, v in ((P1, -u0), (P3, u3)):
        b = P @ v
        assert b > 0
        exit_time = -b + math.sqrt(b * b + cap.outer_bound**2 - P @ P)
        assert exit_time > 0
        assert max(cap.axis @ P, cap.axis @ (P + exit_time * v)) < cap.min_height
    return u3, foot(P3, u3), (P1, P2, P3)


def check_spherical_itineraries():
    rng = np.random.default_rng(2026)
    c_bowl = 1 / math.sqrt(2)
    c_star = (1 + math.sqrt(33)) / 8
    step = 1e-6
    slopes = []
    for d in (2, 3, 4):
        E1, E2 = np.eye(d)[:2]
        # Construct both obstacles once per dimension. Only the ray varies.
        bowl = SphericalCap(-E1, radius=1.0, face=0.8, rim=0.9)
        cap = SphericalCap(E2, radius=2.0, face=0.5, rim=0.75)
        assert cap.min_height > 1.8
        for solid, radial in ((bowl, E2), (cap, E1)):
            rim_point = (solid.min_height + solid.delta) * solid.axis + solid.rim * radial
            assert abs(solid.boundary_value(rim_point)) < 1e-13

        frames = [(E1, E2)]
        for _ in range(15):
            e1 = E1 + rng.uniform(-0.01, 0.01, d)
            e1 /= np.linalg.norm(e1)
            e2 = E2 + rng.uniform(-0.01, 0.01, d)
            e2 -= (e1 @ e2) * e1
            e2 /= np.linalg.norm(e2)
            assert 0 < np.linalg.norm(e1 - E1) < 0.05
            assert 0 < np.linalg.norm(e2 - E2) < 0.05
            frames.append((e1, e2))

        for e1, e2 in frames:
            assert abs(e1 @ e2) < 1e-14
            # At the prescribed offsets the bowl reverses direction and
            # negates the foot, while the ball and cap preserve both.
            measurements = []
            for trace, solid, c, incoming, sign, expected in (
                (bowl_itinerary, bowl, c_bowl, -e1, -1, 4 * math.sqrt(2)),
                (
                    ball_cap_itinerary,
                    cap,
                    c_star,
                    e1,
                    1,
                    4 / math.sqrt(1 - c_star**2) - 2 / math.sqrt(4 - c_star**2),
                ),
            ):
                initial_foot = c * e2
                outgoing, final_foot, contacts = trace(c, e1, e2, solid)
                assert np.linalg.norm(outgoing - sign * incoming) < 1e-13
                assert np.linalg.norm(final_foot - sign * initial_foot) < 1e-13
                if solid is bowl:
                    P1, P2 = contacts
                    assert np.linalg.norm(P2 + c * (e1 + e2)) < 1e-13
                else:
                    P1, P2, P3 = contacts
                    assert np.linalg.norm(P2 - 2 * e2) < 1e-13
                    assert np.linalg.norm(P3 - (math.sqrt(1 - c * c) * e1 + c * e2)) < 1e-13
                    assert abs(np.linalg.norm(P2 - P1) - np.linalg.norm(P3 - P2)) < 1e-13
                # Differentiate in c at fixed frame and obstacle. Expected
                # norms are about 5.657 for q=2 and 6.335 for q=3.
                plus, _, _ = trace(c + step, e1, e2, solid)
                minus, _, _ = trace(c - step, e1, e2, solid)
                slope = np.linalg.norm((plus - minus) / (2 * step))
                assert abs(slope - expected) < 1e-8
                measurements.append(slope)
            slopes.append(measurements)
    dc2, dc3 = np.mean(slopes, axis=0)
    print("  PASS  Fixed bowl and ball-plus-cap geometries in d=2,3,4, each at")
    print("        the reference frame and 15 perturbations. Face, flight, tail,")
    print(f"        direction and foot checks. Mean |du/dc| q=2 {dc2:.3f}, q=3 {dc3:.3f}.")


def check_cantor_endpoints():
    # All interval endpoints are dyadic. Wider decimal exponents keep
    # exp(-4^10 - 4) positive at the shortest gap midpoints.
    with localcontext() as ctx:
        ctx.prec = 50
        ctx.Emin = -2_000_000
        zero, one = Decimal(0), Decimal(1)
        intervals = [(zero, one)]
        gaps = []
        for stage in range(1, 11):
            length = Decimal(4) ** (-stage)
            surviving = []
            for a, b in intervals:
                left, right = (a + b - length) / 2, (a + b + length) / 2
                assert a < left < right < b and right - left == length
                gaps.append((left, right))
                surviving.extend(((a, left), (right, b)))
            intervals = surviving
        gaps.sort()
        starts = [a for a, _ in gaps]
        cover = sum(b - a for a, b in intervals)
        assert len(gaps) == 1023 and len(intervals) == 1024
        assert cover + sum(b - a for a, b in gaps) == one
        assert cover == Decimal("0.50048828125")

        def psi_and_deriv(x):
            # The finite sum on [0,1] has at most one active gap.
            i = bisect_right(starts, x) - 1
            if i < 0:
                return zero, zero
            a, b = gaps[i]
            if not a < x < b:
                return zero, zero
            L = b - a
            t = (x - a) / L
            z = t * (one - t)
            value = (-one / L - one / z).exp()
            return value, value * (one - 2 * t) / (L * z * z)

        for a, b in gaps:
            value, slope = psi_and_deriv((a + b) / 2)
            assert value == (-one / (b - a) - 4).exp() > 0 and slope == 0
            assert psi_and_deriv((3 * a + b) / 4)[1] > 0
            assert psi_and_deriv((a + 3 * b) / 4)[1] < 0
        for interval in intervals:
            for x in interval:
                assert psi_and_deriv(x) == (zero, zero)

        def endpoint(x, vertical=False, height=0):
            # x = psi(y) has normal (1,-psi'(y)). Exchange coordinates
            # for the graph y = height + psi(x).
            value, derivative = psi_and_deriv(x)
            point = np.array([float(value), float(x)])
            normal = np.array([1.0, -float(derivative)])
            if vertical:
                return point, normal
            return point[::-1] + np.array([0.0, height]), normal[::-1]

        def check_pair(first, second, incident, sign):
            P, n1 = first
            Q, n2 = second
            u0 = incident / np.linalg.norm(incident)
            assert abs(u0 @ n1) > 1e-8
            u1 = reflect(u0, n1)
            chord = Q - P
            assert np.linalg.norm(chord) > 0
            assert np.linalg.norm(u1 - chord / np.linalg.norm(chord)) < 1e-14
            assert abs(u1 @ n2) > 1e-8
            u2 = reflect(u1, n2)
            assert np.linalg.norm(u2 - sign * u0) < 1e-14

        # Prescribe the incident vector independently of the normal data.
        # Check the middle chord and both reflection laws, without a
        # first-intersection search or a test of escaping continuations.
        pairs = 0
        for a, _ in intervals[100:200:10]:
            for _, b in intervals[800:900:10]:
                x, y = float(a), float(b)
                check_pair(endpoint(b, vertical=True), endpoint(a), np.array([-x, -y]), -1)
                check_pair(endpoint(a), endpoint(b, height=1), np.array([y - x, -1.0]), 1)
                pairs += 1
        assert pairs == 100
    print(
        f"  PASS  10-stage cover |K_10| = {cover:.11f}, all {len(gaps):,} gap midpoints positive."
    )
    print(f"        Planar endpoint reflections for {pairs} corner and {pairs} parallel pairs.")
    print("        The limiting measure |K| = 1/2 is derived in Section 8.")


def test_5_spherical_and_cantor_samples():
    print("[Test 5] Spherical itineraries and finite-stage planar endpoint reflections")
    check_spherical_itineraries()
    check_cantor_endpoints()


if __name__ == "__main__":
    test_1_symplectic_and_4block_commutator()
    test_2_dual_forms_and_stationarity()
    test_3_signed_cancellation()
    test_4_jets_wedge_and_ranks()
    test_5_spherical_and_cantor_samples()
    print("\nAll five sets of symbolic and numerical checks passed.")
