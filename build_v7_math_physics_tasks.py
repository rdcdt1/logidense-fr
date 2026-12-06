"""100% Procedural Competition Math & Quantitative Physics Dataset Builder (`build_v7_math_physics_tasks.py`).

ZERO external benchmark contamination (no MATH / OpenR1-Math / Physics / MMLU-Pro text).
Generates 8 families x 2 distinct templates (= 16 Olympiad math + quantitative physics archetypes)
with exact rational (`fractions.Fraction`) gold answers, independent cross-verification on every
problem, clean `\\boxed{...}` prompting matching Plain-CoT `math_l5`/`physics_hard`, and a strict
SHA-256 zero-overlap audit against BOTH `dev_2026` AND `lockbox_99999`!

Usage:
  python -u build_v7_math_physics_tasks.py --per-family 120 --holdout-per-family 15
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
from fractions import Fraction
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from verify_v7_math_physics import format_gold_str, grade_v7_math_physics_plain


def _fmt_poly_terms(coeffs: list[tuple[int, str]]) -> str:
    parts = []
    for c, var in coeffs:
        if c == 0:
            continue
        if not parts:
            if var:
                if c == 1:
                    parts.append(var)
                elif c == -1:
                    parts.append(f"-{var}")
                else:
                    parts.append(f"{c}{var}")
            else:
                parts.append(str(c))
        else:
            sign = " + " if c > 0 else " - "
            ac = abs(c)
            if var:
                parts.append(f"{sign}{var}" if ac == 1 else f"{sign}{ac}{var}")
            else:
                parts.append(f"{sign}{ac}")
    return "".join(parts) if parts else "0"


def _signed(c: int) -> str:
    return f"+ {c}" if c >= 0 else f"- {abs(c)}"


# =========================================================================== #
# Family 1: v7_algebra_systems_vieta (2 templates)
# =========================================================================== #
def gen_algebra_systems_vieta(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Cubic Vieta symmetric rational / power sum (exact integer roots OR general rational Vieta!)
        # Use general coefficients a*x^3 + b*x^2 + c*x + d = 0 with a != 0, d != 0
        a = rng.choice([1, 2, 3])
        b = rng.randint(-9, 9)
        c = rng.randint(-9, 9)
        d = rng.choice([x for x in range(-9, 10) if x != 0])
        # Elementary symmetric sums:
        e1 = Fraction(-b, a)   # r1 + r2 + r3
        e2 = Fraction(c, a)    # r1*r2 + r2*r3 + r3*r1
        e3 = Fraction(-d, a)   # r1*r2*r3
        mode = idx % 3
        poly = _fmt_poly_terms([(a, "x^3"), (b, "x^2"), (c, "x"), (d, "")])
        if mode == 0:
            # r1^3 + r2^3 + r3^3 = e1^3 - 3*e1*e2 + 3*e3
            ans = e1**3 - 3 * e1 * e2 + 3 * e3
            # Independent check via Newton's identities: p1=e1, p2=e1^2-2e2, p3=e1*p2 - e2*p1 + 3*e3
            p1 = e1
            p2 = e1 * p1 - 2 * e2
            p3 = e1 * p2 - e2 * p1 + 3 * e3
            assert ans == p3
            q = (
                f"Let r_1, r_2, r_3 be the three (possibly complex) roots of the cubic polynomial "
                f"{poly} = 0. Compute the exact value of r_1^3 + r_2^3 + r_3^3. "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "vieta_cubic_p3"
        elif mode == 1:
            # 1/r1^2 + 1/r2^2 + 1/r3^2 = (e2^2 - 2*e1*e3) / e3^2
            ans = (e2**2 - 2 * e1 * e3) / (e3**2)
            # Independent check: (1/r1 + 1/r2 + 1/r3)^2 - 2*(1/(r1*r2) + ...)
            s1_inv = e2 / e3
            s2_inv = e1 / e3
            assert ans == s1_inv**2 - 2 * s2_inv
            q = (
                f"Let r_1, r_2, r_3 be the three (possibly complex) roots of {poly} = 0. "
                f"Compute the exact value of 1/r_1^2 + 1/r_2^2 + 1/r_3^2. "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "vieta_cubic_inv_sq"
        else:
            # (r1 - k)(r2 - k)(r3 - k) = -P(k)/a
            k = rng.choice([-3, -2, -1, 1, 2, 3])
            p_k = a * (k**3) + b * (k**2) + c * k + d
            ans = Fraction(-p_k, a)
            # Independent check via expanding e3 - k*e2 + k^2*e1 - k^3
            ans2 = e3 - k * e2 + (k**2) * e1 - Fraction(k**3, 1)
            assert ans == ans2
            sign_k = f"- {k}" if k > 0 else f"+ {abs(k)}"
            q = (
                f"Let r_1, r_2, r_3 be the three roots of {poly} = 0. "
                f"Compute the exact value of (r_1 {sign_k})(r_2 {sign_k})(r_3 {sign_k}). "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "vieta_cubic_shifted_prod"
        return {"id": f"v7_alg_v_{idx:04d}", "subfamily": "v7_algebra_systems_vieta", "template": tpl, "prompt": q, "gold": format_gold_str(ans)}
    else:
        # Functional equation: A * f(x) + B * f(C - x) = D * x + E -> find f(x0)
        while True:
            A = rng.randint(2, 7)
            B = rng.choice([x for x in range(-6, 7) if x != 0 and abs(x) != A])
            C = rng.randint(2, 12)
            D = rng.randint(-8, 9)
            E = rng.randint(-15, 15)
            x0 = rng.randint(-6, 12)
            if x0 == C - x0:
                continue
            det = A * A - B * B
            if det != 0:
                break
        # At x = x0: A f(x0) + B f(C - x0) = D*x0 + E = rhs1
        # At x = C - x0: B f(x0) + A f(C - x0) = D*(C - x0) + E = rhs2
        rhs1 = D * x0 + E
        rhs2 = D * (C - x0) + E
        fx0 = Fraction(A * rhs1 - B * rhs2, det)
        f_comp = Fraction(A * rhs2 - B * rhs1, det)
        # Independent substitution check!
        assert A * fx0 + B * f_comp == rhs1
        assert A * f_comp + B * fx0 == rhs2
        rhs_str = _fmt_poly_terms([(D, "x"), (E, "")])
        b_str = f"+ {B}f({C} - x)" if B > 0 else f"- {abs(B)}f({C} - x)"
        q = (
            f"A function f: R -> R satisfies the functional equation\n"
            f"  {A}f(x) {b_str} = {rhs_str}\n"
            f"for all real numbers x. Find the exact value of f({x0}). "
            f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_alg_f_{idx:04d}", "subfamily": "v7_algebra_systems_vieta", "template": "functional_involutive_eq", "prompt": q, "gold": format_gold_str(fx0)}


# =========================================================================== #
# Family 2: v7_counting_prob_exact (2 templates)
# =========================================================================== #
def gen_counting_prob_exact(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Two-stage Bayesian Urn without replacement -> exact reduced fraction!
        r1, b1 = rng.randint(2, 7), rng.randint(2, 7)
        r2, b2 = rng.randint(2, 7), rng.randint(2, 7)
        if r1 * (r2 + b2) == r2 * (r1 + b1):
            r2 += 1
        # Prior: pick Urn 1 with prob p1 = w1 / (w1 + w2)
        w1, w2 = rng.randint(1, 3), rng.randint(1, 3)
        p_u1 = Fraction(w1, w1 + w2)
        p_u2 = Fraction(w2, w1 + w2)
        # Draw 2 balls without replacement -> both red!
        p_rr_u1 = Fraction(math.comb(r1, 2), math.comb(r1 + b1, 2))
        p_rr_u2 = Fraction(math.comb(r2, 2), math.comb(r2 + b2, 2))
        num = p_u1 * p_rr_u1
        den = num + p_u2 * p_rr_u2
        ans = num / den
        # Independent sequential conditional multiplication check
        seq1 = p_u1 * Fraction(r1, r1 + b1) * Fraction(r1 - 1, r1 + b1 - 1)
        seq2 = p_u2 * Fraction(r2, r2 + b2) * Fraction(r2 - 1, r2 + b2 - 1)
        assert ans == seq1 / (seq1 + seq2)
        prior_txt = (
            "an urn is selected uniformly at random"
            if w1 == w2 else
            f"Urn A is chosen with probability {w1}/{w1+w2} and Urn B with probability {w2}/{w1+w2}"
        )
        q = (
            f"Urn A contains {r1} red balls and {b1} blue balls. "
            f"Urn B contains {r2} red balls and {b2} blue balls. "
            f"First, {prior_txt}. Then two balls are drawn at random from the chosen urn WITHOUT replacement. "
            f"Given that both drawn balls are red, what is the exact probability that Urn A was chosen? "
            f"Express your answer as a reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_cnt_b_{idx:04d}", "subfamily": "v7_counting_prob_exact", "template": "conditional_bayes_urn", "prompt": q, "gold": format_gold_str(ans)}
    else:
        # Bounded Stars-and-Bars via Inclusion-Exclusion (4 variables with upper bounds)
        # x1 + x2 + x3 + x4 = S, 0 <= xi <= ui
        u = [rng.randint(3, 8) for _ in range(4)]
        s_lo = max(4, min(u) + 1)
        s_hi = sum(u) - 2
        S = rng.randint(s_lo, max(s_lo, s_hi))
        # IE formula:
        ie_ans = 0
        for mask in range(16):
            sub = 0
            bits = 0
            for i in range(4):
                if (mask >> i) & 1:
                    sub += u[i] + 1
                    bits += 1
            rem = S - sub
            if rem >= 0:
                term = math.comb(rem + 3, 3)
                ie_ans += (-term if (bits % 2 == 1) else term)
        # Independent exact DP check!
        dp = [0] * (S + 1)
        dp[0] = 1
        for ui in u:
            ndp = [0] * (S + 1)
            for s in range(S + 1):
                if dp[s]:
                    for v in range(min(ui, S - s) + 1):
                        ndp[s + v] += dp[s]
            dp = ndp
        assert ie_ans == dp[S]
        q = (
            f"How many integer quadruples (x_1, x_2, x_3, x_4) satisfy\n"
            f"  x_1 + x_2 + x_3 + x_4 = {S}\n"
            f"subject to the bounds 0 <= x_1 <= {u[0]}, 0 <= x_2 <= {u[1]}, "
            f"0 <= x_3 <= {u[2]}, and 0 <= x_4 <= {u[3]}? "
            f"Put your exact integer answer inside \\boxed{{...}}."
        )
        return {"id": f"v7_cnt_s_{idx:04d}", "subfamily": "v7_counting_prob_exact", "template": "stars_bars_bounded_ie", "prompt": q, "gold": str(ie_ans)}


# =========================================================================== #
# Family 3: v7_geometry_analytic (2 templates)
# =========================================================================== #
def gen_geometry_analytic(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Triangle from 3 integer vertices -> exact squared altitude OR exact area / inradius ratio
        while True:
            x1, y1 = rng.randint(-6, 6), rng.randint(-6, 6)
            x2, y2 = rng.randint(-6, 6), rng.randint(-6, 6)
            x3, y3 = rng.randint(-6, 6), rng.randint(-6, 6)
            area2 = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
            if area2 >= 6:
                break
        # Altitude squared from C=(x3,y3) to line AB: h^2 = area2^2 / |AB|^2
        ab2 = (x2 - x1) ** 2 + (y2 - y1) ** 2
        h2 = Fraction(area2 * area2, ab2)
        # Independent check via projection formula: |AC|^2 - ((AC . AB)^2 / |AB|^2)
        ac_x, ac_y = x3 - x1, y3 - y1
        ab_x, ab_y = x2 - x1, y2 - y1
        ac2 = ac_x * ac_x + ac_y * ac_y
        dot = ac_x * ab_x + ac_y * ab_y
        h2_check = Fraction(ac2, 1) - Fraction(dot * dot, ab2)
        assert h2 == h2_check
        q = (
            f"Consider triangle ABC with vertices A({x1}, {y1}), B({x2}, {y2}), and C({x3}, {y3}) "
            f"in the Cartesian plane. Let h be the length of the altitude from vertex C to the line AB. "
            f"Compute the exact value of h^2 as an integer or reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_geo_a_{idx:04d}", "subfamily": "v7_geometry_analytic", "template": "triangle_altitude_sq", "prompt": q, "gold": format_gold_str(h2)}
    else:
        # 3D Tetrahedron volume OR squared distance from point P to plane ax+by+cz=d
        if (idx // 2) % 2 == 0:
            while True:
                a, b, c = rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)
                if a * a + b * b + c * c > 0 and (a != 0) + (b != 0) + (c != 0) >= 2:
                    break
            d = rng.randint(-12, 12)
            px, py, pz = rng.randint(-6, 6), rng.randint(-6, 6), rng.randint(-6, 6)
            num = (a * px + b * py + c * pz - d) ** 2
            den = a * a + b * b + c * c
            ans = Fraction(num, den)
            # Independent check: pick a point Q on plane, project PQ onto normal n=(a,b,c)
            if a != 0:
                q_pt = (Fraction(d, a), Fraction(0), Fraction(0))
            elif b != 0:
                q_pt = (Fraction(0), Fraction(d, b), Fraction(0))
            else:
                q_pt = (Fraction(0), Fraction(0), Fraction(d, c))
            proj_num = a * (px - q_pt[0]) + b * (py - q_pt[1]) + c * (pz - q_pt[2])
            assert ans == (proj_num * proj_num) / den
            plane_lhs = _fmt_poly_terms([(a, "x"), (b, "y"), (c, "z")])
            q = (
                f"In 3D Euclidean space, let D be the shortest distance from the point P({px}, {py}, {pz}) "
                f"to the plane {plane_lhs} = {d}. Compute the exact value of D^2 as an integer or reduced "
                f"fraction inside \\boxed{{...}}."
            )
            tpl = "point_plane_dist_sq"
        else:
            # 3D Tetrahedron volume from 4 vertices: |det([B-A, C-A, D-A])| / 6
            while True:
                pts = [(rng.randint(-4, 5), rng.randint(-4, 5), rng.randint(-4, 5)) for _ in range(4)]
                u = [pts[1][k] - pts[0][k] for k in range(3)]
                v = [pts[2][k] - pts[0][k] for k in range(3)]
                w = [pts[3][k] - pts[0][k] for k in range(3)]
                cx, cy, cz = u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]
                det = abs(cx * w[0] + cy * w[1] + cz * w[2])
                if det >= 6:
                    break
            ans = Fraction(det, 6)
            # Independent 3x3 Sarrus expansion check
            det2 = abs(
                u[0] * (v[1] * w[2] - v[2] * w[1])
                - u[1] * (v[0] * w[2] - v[2] * w[0])
                + u[2] * (v[0] * w[1] - v[1] * w[0])
            )
            assert det == det2
            A, B, C, D = pts
            q = (
                f"Find the exact volume of the tetrahedron with 3D vertices "
                f"A{A}, B{B}, C{C}, and D{D}. "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "tetrahedron_volume_3d"
        return {"id": f"v7_geo_3_{idx:04d}", "subfamily": "v7_geometry_analytic", "template": tpl, "prompt": q, "gold": format_gold_str(ans)}


# =========================================================================== #
# Family 4: v7_sequences_series_poly (2 templates)
# =========================================================================== #
def gen_sequences_series_poly(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Telescoping partial-fraction sum: sum_{k=lo}^{hi} C / ((p*k + q)*(p*k + q + p))
        p = rng.randint(1, 4)
        q_off = rng.randint(1, 5)
        C = rng.randint(1, 7)
        lo = rng.randint(1, 5)
        hi = lo + rng.randint(12, 35)
        # Closed form: (C / p) * (1/(p*lo + q_off) - 1/(p*(hi+1) + q_off))
        ans = Fraction(C, p) * (Fraction(1, p * lo + q_off) - Fraction(1, p * (hi + 1) + q_off))
        # Independent exact direct summation check!
        s_direct = sum(Fraction(C, (p * k + q_off) * (p * k + q_off + p)) for k in range(lo, hi + 1))
        assert ans == s_direct
        term1 = f"{p}k + {q_off}" if p > 1 else f"k + {q_off}"
        term2 = f"{p}k + {q_off + p}" if p > 1 else f"k + {q_off + p}"
        q = (
            f"Compute the exact value of the finite telescoping series:\n"
            f"  S = sum_{{k={lo}}}^{{{hi}}} {C} / (({term1})({term2}))\n"
            f"Express your answer as a reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_seq_t_{idx:04d}", "subfamily": "v7_sequences_series_poly", "template": "telescoping_partial_frac", "prompt": q, "gold": format_gold_str(ans)}
    else:
        # Polynomial remainder theorem modulo (x - r1)(x - r2):
        # P(x) leaves remainder y1 when divided by (x - r1), and y2 when divided by (x - r2).
        # Find R(x0) where R(x) is the remainder of P(x) divided by (x - r1)(x - r2), OR even richer:
        # given explicit high-degree P(x) = c1*x^n + c2*x^m + c3*x + c4, find R(x0) when divided by (x - r1)(x - r2)!
        r1 = rng.choice([-3, -2, -1, 1, 2])
        r2 = rng.choice([x for x in [-2, -1, 1, 2, 3] if x != r1])
        c1, c2, c3, c4 = rng.choice([-2, -1, 1, 2, 3]), rng.randint(-4, 4), rng.randint(-6, 6), rng.randint(-8, 8)
        n_exp = rng.randint(5, 11)
        m_exp = rng.randint(2, n_exp - 1)
        x0 = rng.choice([x for x in range(-5, 6) if x not in (r1, r2)])

        def _eval_p(xv: int) -> int:
            return c1 * (xv ** n_exp) + c2 * (xv ** m_exp) + c3 * xv + c4

        y1, y2 = _eval_p(r1), _eval_p(r2)
        # Linear remainder R(x) = a*x + b satisfies a*r1 + b = y1, a*r2 + b = y2
        a_coef = Fraction(y2 - y1, r2 - r1)
        b_coef = Fraction(y1, 1) - a_coef * r1
        ans = a_coef * x0 + b_coef
        # Independent Lagrange interpolation check!
        lag = Fraction(y1 * (x0 - r2), r1 - r2) + Fraction(y2 * (x0 - r1), r2 - r1)
        assert ans == lag
        p_str = _fmt_poly_terms([(c1, f"x^{n_exp}"), (c2, f"x^{m_exp}"), (c3, "x"), (c4, "")])
        f1 = f"(x - {r1})" if r1 > 0 else f"(x + {abs(r1)})"
        f2 = f"(x - {r2})" if r2 > 0 else f"(x + {abs(r2)})"
        q = (
            f"Let R(x) be the polynomial remainder (of degree at most 1) when\n"
            f"  P(x) = {p_str}\n"
            f"is divided by {f1}{f2}. Compute the exact value of R({x0}). "
            f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_seq_p_{idx:04d}", "subfamily": "v7_sequences_series_poly", "template": "poly_remainder_crt", "prompt": q, "gold": format_gold_str(ans)}


# =========================================================================== #
# Family 5: v7_number_theory_olympiad (2 templates)
# =========================================================================== #
def _vp_fact(n: int, p: int) -> int:
    s = 0
    cur = p
    while cur <= n:
        s += n // cur
        cur *= p
    return s


def gen_number_theory_olympiad(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Exact p-adic valuation v_p(C(N, K)) via Legendre's formula (and Kummer carry check!)
        p = rng.choice([2, 3, 5, 7])
        N = rng.randint(45, 280)
        K = rng.randint(10, N - 10)
        ans = _vp_fact(N, p) - _vp_fact(K, p) - _vp_fact(N - K, p)
        # Independent check via Kummer's theorem (base-p carries adding K + (N - K))!
        a, b = K, N - K
        carry = 0
        carries = 0
        while a > 0 or b > 0 or carry > 0:
            s = (a % p) + (b % p) + carry
            if s >= p:
                carry = 1
                carries += 1
            else:
                carry = 0
            a //= p
            b //= p
        assert ans == carries
        q = (
            f"Find the largest non-negative integer e such that {p}^e divides the binomial coefficient "
            f"C({N}, {K}) = {N}! / ({K}! * {N - K}!). "
            f"Put your exact integer answer inside \\boxed{{...}}."
        )
        return {"id": f"v7_nt_p_{idx:04d}", "subfamily": "v7_number_theory_olympiad", "template": "legendre_kummer_vp", "prompt": q, "gold": str(ans)}
    else:
        # 3-modulus Chinese Remainder Theorem smallest integer >= L
        mods_pool = [(5, 7, 11), (4, 9, 11), (5, 8, 9), (7, 9, 13), (3, 7, 13), (5, 7, 12)]
        m1, m2, m3 = mods_pool[(idx // 2) % len(mods_pool)]
        r1, r2, r3 = rng.randint(0, m1 - 1), rng.randint(0, m2 - 1), rng.randint(0, m3 - 1)
        M = m1 * m2 * m3
        # Exact CRT
        M1, M2, M3 = M // m1, M // m2, M // m3
        x0 = (r1 * M1 * pow(M1, -1, m1) + r2 * M2 * pow(M2, -1, m2) + r3 * M3 * pow(M3, -1, m3)) % M
        L = rng.randint(100, 1200)
        k = (L - x0 + M - 1) // M
        ans = x0 + k * M
        # Independent brute-force scan from L upward!
        scan = L
        while not (scan % m1 == r1 and scan % m2 == r2 and scan % m3 == r3):
            scan += 1
        assert ans == scan
        q = (
            f"Find the smallest integer x >= {L} satisfying all three congruences:\n"
            f"  x ≡ {r1} (mod {m1}),   x ≡ {r2} (mod {m2}),   x ≡ {r3} (mod {m3}).\n"
            f"Put your exact integer answer inside \\boxed{{...}}."
        )
        return {"id": f"v7_nt_c_{idx:04d}", "subfamily": "v7_number_theory_olympiad", "template": "crt_lower_bound", "prompt": q, "gold": str(ans)}


# =========================================================================== #
# Family 6: v7_trig_complex_matrices (2 templates)
# =========================================================================== #
def _gmul(z1: tuple[int, int], z2: tuple[int, int]) -> tuple[int, int]:
    return (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])


def gen_trig_complex_matrices(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Exact Gaussian complex rational expression: Re( ((a+bi)^n) / (c+di) )
        a = rng.choice([-2, -1, 1, 2])
        b = rng.choice([-2, -1, 1, 2])
        n = rng.randint(3, 6)
        c = rng.choice([-3, -2, -1, 1, 2, 3])
        d = rng.choice([-3, -2, -1, 1, 2, 3])
        cur = (1, 0)
        for _ in range(n):
            cur = _gmul(cur, (a, b))
        # (u + vi) / (c + di) = ((u + vi)(c - di)) / (c^2 + d^2)
        u, v = cur
        re_num = u * c + v * d
        im_num = v * c - u * d
        den = c * c + d * d
        ask_re = (idx // 2) % 2 == 0
        ans = Fraction(re_num, den) if ask_re else Fraction(im_num, den)
        # Independent floating-point sanity check via Python complex!
        z_flt = (complex(a, b) ** n) / complex(c, d)
        chk = z_flt.real if ask_re else z_flt.imag
        assert abs(float(ans) - chk) < 1e-9
        part_name = "real part Re(z)" if ask_re else "imaginary part Im(z)"
        z1_s = f"{a} + {b}i" if b > 0 else f"{a} - {abs(b)}i"
        z2_s = f"{c} + {d}i" if d > 0 else f"{c} - {abs(d)}i"
        q = (
            f"Let z = ({z1_s})^{n} / ({z2_s}), where i = sqrt(-1). "
            f"Compute the exact {part_name}. "
            f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_cm_z_{idx:04d}", "subfamily": "v7_trig_complex_matrices", "template": "gaussian_complex_ratio", "prompt": q, "gold": format_gold_str(ans)}
    else:
        # 2x2 integer matrix A -> compute Tr(A^k) via eigenvalues / Cayley-Hamilton vs direct matmul!
        # Construct matrix with clean distinct integer eigenvalues l1, l2 via P * diag(l1, l2) * P^{-1} (det P = 1)
        l1 = rng.choice([-3, -2, -1, 1, 2, 3])
        l2 = rng.choice([x for x in [-3, -2, -1, 1, 2, 3, 4] if x != l1])
        p = rng.choice([-2, -1, 1, 2])
        q_v = rng.choice([-1, 0, 1])
        # Unimodular P = [[1, p], [q_v, 1 + p*q_v]], det(P) = 1, P^{-1} = [[1+pq, -p], [-q, 1]]
        p00, p01, p10, p11 = 1, p, q_v, 1 + p * q_v
        i00, i01, i10, i11 = p11, -p01, -p10, p00
        # A = P * diag(l1, l2) * P^{-1}
        a00 = p00 * l1 * i00 + p01 * l2 * i10
        a01 = p00 * l1 * i01 + p01 * l2 * i11
        a10 = p10 * l1 * i00 + p11 * l2 * i10
        a11 = p10 * l1 * i01 + p11 * l2 * i11
        k = rng.randint(4, 7)
        ans = (l1 ** k) + (l2 ** k)
        # Independent direct matrix exponentiation check!
        def _mm(X, Y):
            return [
                [X[0][0] * Y[0][0] + X[0][1] * Y[1][0], X[0][0] * Y[0][1] + X[0][1] * Y[1][1]],
                [X[1][0] * Y[0][0] + X[1][1] * Y[1][0], X[1][0] * Y[0][1] + X[1][1] * Y[1][1]],
            ]
        A = [[a00, a01], [a10, a11]]
        cur = [[1, 0], [0, 1]]
        for _ in range(k):
            cur = _mm(cur, A)
        assert cur[0][0] + cur[1][1] == ans
        q = (
            f"Let A be the 2x2 matrix:\n"
            f"  A = [[{a00}, {a01}], [{a10}, {a11}]]\n"
            f"Compute the exact trace Tr(A^{k}) (the sum of the diagonal entries of A^{k}). "
            f"Put your exact integer answer inside \\boxed{{...}}."
        )
        return {"id": f"v7_cm_m_{idx:04d}", "subfamily": "v7_trig_complex_matrices", "template": "matrix_2x2_trace_power", "prompt": q, "gold": str(ans)}


# =========================================================================== #
# Family 7: v7_physics_mechanics_energy (2 templates)
# =========================================================================== #
def gen_physics_mechanics_energy(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Block sliding down Pythagorean incline with friction -> exact v^2 at bottom (work-energy vs kinematics!)
        triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17)]
        opp, adj, hyp = triples[(idx // 2) % len(triples)]
        sin_t = Fraction(opp, hyp)
        cos_t = Fraction(adj, hyp)
        # Ensure mu < tan(theta) = opp / adj so block accelerates downward
        mu_den = rng.choice([4, 5, 8, 10])
        max_mu_num = max(1, int(Fraction(opp, adj) * mu_den) - 1)
        mu_num = rng.randint(1, min(max_mu_num, mu_den - 1))
        mu = Fraction(mu_num, mu_den)
        a_net = Fraction(10, 1) * (sin_t - mu * cos_t)  # g = 10 m/s^2
        assert a_net > 0
        m = rng.randint(2, 12)
        L = rng.randint(4, 25)
        v0 = rng.randint(0, 6)
        # Work-energy: 1/2 m v^2 - 1/2 m v0^2 = m g L sin(t) - mu m g cos(t) L -> v^2 = v0^2 + 2 * a_net * L
        v2 = Fraction(v0 * v0, 1) + 2 * a_net * L
        # Independent check via explicit work & energy with mass m!
        ke0 = Fraction(1, 2) * m * v0 * v0
        w_grav = m * 10 * L * sin_t
        w_fric = -mu * m * 10 * cos_t * L
        ke1 = ke0 + w_grav + w_fric
        assert Fraction(2, m) * ke1 == v2
        q = (
            f"A block of mass m = {m} kg starts sliding down a rough inclined plane of length L = {L} m "
            f"with initial speed v_0 = {v0} m/s. The incline angle θ satisfies sin(θ) = {opp}/{hyp} and "
            f"cos(θ) = {adj}/{hyp}, the coefficient of kinetic friction is μ = {format_gold_str(mu)}, "
            f"and gravitational acceleration is g = 10 m/s^2. "
            f"Find the exact value of v^2 (in m^2/s^2) when the block reaches the bottom of the incline. "
            f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_ph_m_{idx:04d}", "subfamily": "v7_physics_mechanics_energy", "template": "incline_friction_work_energy", "prompt": q, "gold": format_gold_str(v2)}
    else:
        # 1D Elastic OR Perfectly Inelastic Collision -> exact post-collision velocity or KE fraction lost!
        m1 = rng.randint(2, 12)
        m2 = rng.randint(2, 12)
        v1 = rng.randint(3, 15)
        v2 = rng.randint(-8, v1 - 1)
        if (idx // 2) % 2 == 0:
            # Perfectly elastic 1D collision -> exact final velocity of mass m1:
            # v1' = ((m1 - m2) v1 + 2 m2 v2) / (m1 + m2)
            v1p = Fraction((m1 - m2) * v1 + 2 * m2 * v2, m1 + m2)
            v2p = Fraction((m2 - m1) * v2 + 2 * m1 * v1, m1 + m2)
            # Independent conservation of momentum AND kinetic energy checks!
            assert m1 * v1p + m2 * v2p == m1 * v1 + m2 * v2
            assert m1 * (v1p ** 2) + m2 * (v2p ** 2) == m1 * (v1 ** 2) + m2 * (v2 ** 2)
            ans = v1p
            q = (
                f"Two carts undergo a head-on 1D perfectly elastic collision on a frictionless track. "
                f"Cart 1 has mass m_1 = {m1} kg and initial velocity v_1 = {v1} m/s; "
                f"Cart 2 has mass m_2 = {m2} kg and initial velocity v_2 = {v2} m/s. "
                f"Find the exact final velocity v_1' (in m/s) of Cart 1 immediately after the collision. "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "elastic_1d_collision"
        else:
            # Perfectly inelastic collision -> exact kinetic energy lost (in Joules)!
            vf = Fraction(m1 * v1 + m2 * v2, m1 + m2)
            ke_i = Fraction(1, 2) * (m1 * v1 * v1 + m2 * v2 * v2)
            ke_f = Fraction(1, 2) * (m1 + m2) * (vf ** 2)
            ke_lost = ke_i - ke_f
            # Independent reduced-mass identity: Delta KE = 1/2 * (m1*m2/(m1+m2)) * (v1 - v2)^2
            ke_lost2 = Fraction(1, 2) * Fraction(m1 * m2, m1 + m2) * ((v1 - v2) ** 2)
            assert ke_lost == ke_lost2
            ans = ke_lost
            q = (
                f"Two carts undergo a 1D perfectly inelastic collision and stick together on a frictionless track. "
                f"Cart 1 has mass m_1 = {m1} kg and initial velocity v_1 = {v1} m/s; "
                f"Cart 2 has mass m_2 = {m2} kg and initial velocity v_2 = {v2} m/s. "
                f"Compute the exact kinetic energy LOST (in Joules) during the collision. "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "inelastic_1d_ke_loss"
        return {"id": f"v7_ph_c_{idx:04d}", "subfamily": "v7_physics_mechanics_energy", "template": tpl, "prompt": q, "gold": format_gold_str(ans)}


# =========================================================================== #
# Family 8: v7_physics_circuits_thermo (2 templates)
# =========================================================================== #
def gen_physics_circuits_thermo(rng: random.Random, idx: int) -> dict[str, Any]:
    if idx % 2 == 0:
        # Series-parallel resistor network with EMF V and internal resistance r -> exact branch power or current!
        V = rng.choice([12, 18, 24, 30, 36, 48])
        r_int = rng.randint(1, 4)
        R1 = rng.randint(2, 12)
        R2 = rng.randint(2, 12)
        R3 = rng.randint(2, 12)
        # Circuit: V + internal r_int + series R1 + parallel(R2, R3)
        r_par = Fraction(R2 * R3, R2 + R3)
        r_tot = Fraction(r_int + R1, 1) + r_par
        i_tot = Fraction(V, 1) / r_tot
        v_par = i_tot * r_par
        i_r2 = v_par / R2
        i_r3 = v_par / R3
        # Independent KCL + KVL check!
        assert i_r2 + i_r3 == i_tot
        assert i_tot * (r_int + R1) + i_r2 * R2 == V
        p_r2 = (i_r2 ** 2) * R2
        assert p_r2 == (v_par ** 2) / R2
        q = (
            f"A DC battery with EMF V = {V} V and internal resistance r = {r_int} Ω is connected in series "
            f"with a resistor R_1 = {R1} Ω and a parallel combination of two resistors R_2 = {R2} Ω and "
            f"R_3 = {R3} Ω. Compute the exact electrical power dissipated in resistor R_2 (in Watts). "
            f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
        )
        return {"id": f"v7_ph_r_{idx:04d}", "subfamily": "v7_physics_circuits_thermo", "template": "resistor_network_power", "prompt": q, "gold": format_gold_str(p_r2)}
    else:
        # Either 3-liquid calorimetry mixing OR thin-lens optical magnification (both exact rational!)
        if (idx // 2) % 2 == 0:
            # 3 liquids mixed in insulated calorimeter -> exact equilibrium temperature T_eq
            m = [rng.randint(1, 6) for _ in range(3)]
            c = [rng.randint(1, 5) for _ in range(3)]
            T = sorted([rng.randint(10, 95) for _ in range(3)])
            if T[0] == T[2]:
                T[2] += 15
            num = sum(m[i] * c[i] * T[i] for i in range(3))
            den = sum(m[i] * c[i] for i in range(3))
            t_eq = Fraction(num, den)
            # Independent net heat transfer == 0 check!
            assert sum(m[i] * c[i] * (t_eq - T[i]) for i in range(3)) == 0
            q = (
                f"Three liquids are mixed inside a perfectly insulated calorimeter (zero heat loss):\n"
                f"- Liquid 1: mass {m[0]} kg, specific heat {c[0]} kJ/(kg·K), initial temperature {T[0]} °C\n"
                f"- Liquid 2: mass {m[1]} kg, specific heat {c[1]} kJ/(kg·K), initial temperature {T[1]} °C\n"
                f"- Liquid 3: mass {m[2]} kg, specific heat {c[2]} kJ/(kg·K), initial temperature {T[2]} °C\n"
                f"Assuming no phase changes, find the exact final equilibrium temperature (in °C). "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "calorimetry_3liquid"
            ans = t_eq
        else:
            # Two-lens optical system (thin lens 1 + thin lens 2 separated by distance d) -> final image position!
            while True:
                f1 = rng.randint(6, 20)
                do1 = rng.randint(f1 + 3, 3 * f1)
                di1 = Fraction(f1 * do1, do1 - f1)
                sep = rng.randint(int(di1) + 4, int(di1) + 25)
                do2 = Fraction(sep, 1) - di1
                f2 = rng.randint(5, 18)
                if do2 != f2 and do2 > 0:
                    di2 = (f2 * do2) / (do2 - f2)
                    break
            # Independent thin-lens equation verification on both lenses!
            assert Fraction(1, do1) + Fraction(1, di1) == Fraction(1, f1)
            assert Fraction(1, do2) + Fraction(1, di2) == Fraction(1, f2)
            ans = di2
            q = (
                f"Two thin converging lenses are aligned on a shared optical axis and separated by d = {sep} cm. "
                f"Lens 1 has focal length f_1 = {f1} cm and Lens 2 has focal length f_2 = {f2} cm. "
                f"An object is placed {do1} cm to the left of Lens 1. Using the standard thin-lens equation "
                f"(1/f = 1/d_o + 1/d_i, with positive d_i to the right of a lens), find the exact final image "
                f"distance d_{{i,2}} (in cm) relative to Lens 2. "
                f"Express your answer as an exact integer or reduced fraction inside \\boxed{{...}}."
            )
            tpl = "two_lens_optics"
        return {"id": f"v7_ph_t_{idx:04d}", "subfamily": "v7_physics_circuits_thermo", "template": tpl, "prompt": q, "gold": format_gold_str(ans)}


GENERATORS = [
    ("v7_algebra_systems_vieta", gen_algebra_systems_vieta),
    ("v7_counting_prob_exact", gen_counting_prob_exact),
    ("v7_geometry_analytic", gen_geometry_analytic),
    ("v7_sequences_series_poly", gen_sequences_series_poly),
    ("v7_number_theory_olympiad", gen_number_theory_olympiad),
    ("v7_trig_complex_matrices", gen_trig_complex_matrices),
    ("v7_physics_mechanics_energy", gen_physics_mechanics_energy),
    ("v7_physics_circuits_thermo", gen_physics_circuits_thermo),
]


def _qhash(txt: str) -> str:
    return hashlib.sha256(txt.strip().encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 100% Procedural V7 Competition Math & Physics RLVR Dataset")
    ap.add_argument("--per-family", type=int, default=120)
    ap.add_argument("--holdout-per-family", type=int, default=15)
    ap.add_argument("--seed", type=int, default=202607)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "v7_math_physics_tasks.jsonl"))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = random.Random(args.seed)
    total_per = args.per_family + args.holdout_per_family

    all_tasks: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    tpl_counts: dict[str, int] = {}

    for fam_name, fn in GENERATORS:
        produced = 0
        attempt = 0
        while produced < total_per:
            t = fn(rng, attempt)
            attempt += 1
            h = _qhash(t["prompt"])
            if h in seen_prompts:
                continue
            seen_prompts.add(h)
            t["split"] = "rlvr_train" if produced < args.per_family else "holdout_eval"
            t["source"] = "procedural_v7_math_physics"

            # Verify exact grader accepts canonical \boxed{gold} AND \frac format!
            g = t["gold"]
            res1 = grade_v7_math_physics_plain(t, f"Step by step...\nTherefore the answer is \\boxed{{{g}}}.")
            assert res1["ans_ok"], f"Grader rejected canonical gold on {t['id']}: {res1}"
            if "/" in g:
                num, den = g.split("/")
                tex = f"-\\frac{{{abs(int(num))}}}{{{den}}}" if int(num) < 0 else f"\\frac{{{num}}}{{{den}}}"
                res2 = grade_v7_math_physics_plain(t, f"Thus \\boxed{{{tex}}}.")
                assert res2["ans_ok"], f"Grader rejected LaTeX frac {tex} on {t['id']}: {res2}"

            tpl_counts[t["template"]] = tpl_counts.get(t["template"], 0) + 1
            all_tasks.append(t)
            produced += 1
        print(f"[v7_build] Generated {produced} unique verified tasks for {fam_name}", flush=True)

    # Strict SHA-256 zero-overlap audit against BOTH dev_2026 AND lockbox_99999!
    from eval_frontier_hard import ALL_SUITES, load_suite_items
    from eval_lockbox_holdout import load_strictly_disjoint_lockbox

    ext_hashes: set[str] = set()
    for s in ALL_SUITES:
        for it in load_suite_items(s, limit=30, seed=2026):
            ext_hashes.add(_qhash(it.get("prompt") or it.get("question") or ""))
        for it in load_strictly_disjoint_lockbox(s, limit=25, dev_limit=30, dev_seed=2026, lock_seed=99999):
            ext_hashes.add(_qhash(it.get("prompt") or it.get("question") or ""))

    overlap = len(seen_prompts & ext_hashes)
    assert overlap == 0, f"Contamination detected: {overlap} hashes overlapped!"

    with open(args.out, "w", encoding="utf-8") as f:
        for t in all_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    n_tr = sum(1 for t in all_tasks if t["split"] == "rlvr_train")
    n_ho = sum(1 for t in all_tasks if t["split"] == "holdout_eval")
    print(
        f"\n[v7_build] DONE -> {args.out}\n"
        f"  Total={len(all_tasks)} (rlvr_train={n_tr}, holdout_eval={n_ho}, unique={len(seen_prompts)}, templates={len(tpl_counts)})\n"
        f"  Template counts: {dict(sorted(tpl_counts.items()))}\n"
        f"  SHA-256 overlap vs dev_2026 + lockbox_99999 ({len(ext_hashes)} external items): {overlap} (ZERO!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
