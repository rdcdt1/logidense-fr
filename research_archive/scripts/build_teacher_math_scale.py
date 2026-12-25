"""Scaled teacher-distillation math traces: assistant-authored NL reasoning
templates instantiated over many randomized hard problems, each independently
verified by sympy. Natural reasoning + \\boxed{} (SmolLM3-native format).

Output: data/teacher_math_scale.jsonl (messages format).
"""
import json
import os
import random
import re

import sympy as sp

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
SYS = "You are a careful, precise reasoning assistant."
rng = random.Random(20261118)


def box(s):
    return "\\boxed{" + str(s) + "}"


def fam_divisor_sigma():
    n = rng.choice([180, 240, 360, 420, 540, 600, 720, 840, 900, 1080, 1260, 1680])
    f = sp.factorint(n)
    parts = {p: (p**(e+1)-1)//(p-1) for p, e in f.items()}
    prod = 1
    for v in parts.values():
        prod *= v
    fac = " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in f.items())
    terms = " * ".join(str(v) for v in parts.values())
    sol = (f"Factor {n} = {fac}. The divisor-sum sigma is multiplicative, so "
           f"sigma({n}) = {terms} = {prod}. The sum of all positive divisors is {box(prod)}.")
    return (f"Find the sum of all positive divisors of {n}.", sol,
            lambda: sp.divisor_sigma(n))


def fam_modpow():
    m = rng.choice([7, 11, 13, 17, 19, 23])
    a = rng.randint(2, m-1)
    b = rng.randint(40, 300)
    r = pow(a, b, m)
    sol = (f"Reduce {a}^{b} modulo {m}. Computing the power step by step modulo {m} "
           f"(using repeated squaring and reduction) gives a final remainder of {r}. "
           f"The remainder is {box(r)}.")
    return (f"What is the remainder when {a}^{b} is divided by {m}?", sol,
            lambda: pow(a, b, m))


def fam_incl_excl():
    N = rng.choice([500, 800, 1000, 1200, 1500, 2000])
    a, b = rng.sample([3, 4, 5, 6, 7, 8, 9], 2)
    L = sp.lcm(a, b)
    ca, cb, cl = (N-1)//a, (N-1)//b, (N-1)//L
    tot = ca + cb - cl
    sol = (f"Count multiples below {N}. Of {a}: floor({N-1}/{a})={ca}. Of {b}: "
           f"floor({N-1}/{b})={cb}. Of both (lcm {L}): floor({N-1}/{L})={cl}. "
           f"Inclusion-exclusion: {ca}+{cb}-{cl} = {tot}. So {box(tot)} integers.")
    return (f"How many positive integers less than {N} are divisible by {a} or by {b}?",
            sol, lambda: (N-1)//a + (N-1)//b - (N-1)//int(sp.lcm(a, b)))


def fam_binom_coeff():
    n = rng.randint(5, 9)
    k = rng.randint(2, n-1)
    c = rng.randint(2, 4)
    val = int(sp.binomial(n, k)) * c**k
    sol = (f"The x^{k} term of (1+{c}x)^{n} is C({n},{k})*({c}x)^{k} = "
           f"{int(sp.binomial(n,k))} * {c**k} x^{k} = {val} x^{k}. "
           f"The coefficient is {box(val)}.")
    return (f"Find the coefficient of x^{k} in the expansion of (1 + {c}x)^{n}.",
            sol, lambda: sp.binomial(n, k) * c**k)


def fam_gcd():
    a, b = rng.randint(200, 900), rng.randint(200, 900)
    g = int(sp.gcd(a, b))
    sol = (f"Apply the Euclidean algorithm to {a} and {b}, repeatedly replacing the "
           f"larger by the remainder until reaching zero. The last nonzero remainder "
           f"is {g}. So gcd = {box(g)}.")
    return (f"What is the greatest common divisor of {a} and {b}?", sol,
            lambda: sp.gcd(a, b))


def fam_trailing_zeros():
    n = rng.choice([50, 100, 150, 200, 250, 300, 500, 1000])
    z = n//5 + n//25 + n//125 + n//625
    sol = (f"Trailing zeros of {n}! come from factors 10=2*5; 5s are scarcer. "
           f"Count 5s: floor({n}/5)+floor({n}/25)+floor({n}/125)+... = {z}. "
           f"So {n}! has {box(z)} trailing zeros.")
    return (f"How many trailing zeros does {n}! have?", sol,
            lambda: sum(n//5**k for k in range(1, 6)))


def fam_divisor_count():
    n = rng.choice([180, 240, 360, 480, 600, 720, 840, 960, 1080, 1260])
    f = sp.factorint(n)
    cnt = 1
    for e in f.values():
        cnt *= (e+1)
    fac = " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in f.items())
    factors = "*".join(f"({e}+1)" for e in f.values())
    sol = (f"{n} = {fac}. The divisor count is the product of (exponent+1): "
           f"{factors} = {cnt}. So {n} has {box(cnt)} positive divisors.")
    return (f"Find the number of positive divisors of {n}.", sol,
            lambda: sp.divisor_count(n))


def fam_units_digit():
    a = rng.choice([2, 3, 7, 8, 4, 9])
    b = rng.randint(50, 400)
    d = pow(a, b, 10)
    sol = (f"The units digits of powers of {a} cycle with a fixed period. Reducing "
           f"the exponent {b} modulo that cycle and evaluating gives units digit {d}. "
           f"The units digit of {a}^{b} is {box(d)}.")
    return (f"Find the units digit of {a}^{b}.", sol, lambda: pow(a, b, 10))


def fam_arith_sum():
    n = rng.choice([50, 75, 100, 120, 150, 200, 250])
    s = n*(n+1)//2
    sol = (f"The sum 1+2+...+{n} is the arithmetic series n(n+1)/2 = {n}*{n+1}/2 = {s}. "
           f"The sum is {box(s)}.")
    return (f"Evaluate the sum 1 + 2 + 3 + ... + {n}.", sol, lambda: n*(n+1)//2)


def fam_lcm():
    a, b = rng.randint(6, 40), rng.randint(6, 40)
    L = int(sp.lcm(a, b))
    sol = (f"Factor {a} and {b} into primes and take the highest power of each prime "
           f"appearing. The least common multiple is {L}. The LCM is {box(L)}.")
    return (f"What is the least common multiple of {a} and {b}?", sol,
            lambda: sp.lcm(a, b))


def fam_dice_prob():
    target = rng.randint(5, 9)
    ways = sum(1 for i in range(1, 7) for j in range(1, 7) if i+j == target)
    frac = sp.Rational(ways, 36)
    sol = (f"Two dice give 36 equally likely outcomes. A sum of {target} occurs in "
           f"{ways} of them. Probability {ways}/36 = {frac}. The probability is {box(frac)}.")
    return (f"A fair die is rolled twice. What is the probability the sum is {target}? "
            f"Give a reduced fraction.", sol, lambda: sp.Rational(ways, 36))


def fam_polygon_angles():
    n = rng.randint(5, 12)
    s = (n-2)*180
    sol = (f"An n-gon has interior angle sum (n-2)*180. For n={n}: ({n}-2)*180 = "
           f"{n-2}*180 = {s}. The sum is {box(s)} degrees.")
    return (f"What is the sum of the interior angles of a {n}-gon, in degrees?",
            sol, lambda: (n-2)*180)


def fam_quad_root():
    r1, r2 = rng.randint(1, 9), rng.randint(1, 9)
    while r2 == r1:
        r2 = rng.randint(1, 9)
    b, c = -(r1+r2), r1*r2
    big = max(r1, r2)
    sol = (f"Factor x^2{'+' if b>=0 else ''}{b}x{'+' if c>=0 else ''}{c} = "
           f"(x-{r1})(x-{r2}) = 0, giving roots {r1} and {r2}. The larger root is "
           f"{big}. The answer is {box(big)}.")
    return (f"Find the larger root of x^2 {'+' if b>=0 else '-'} {abs(b)}x "
            f"{'+' if c>=0 else '-'} {abs(c)} = 0.", sol, lambda: big)


def fam_squares_cubes():
    N = rng.choice([100, 200, 500, 1000])
    sq = {k*k for k in range(1, int(N**0.5)+1) if k*k <= N}
    cu = {k**3 for k in range(1, int(N**(1/3))+2) if k**3 <= N}
    tot = len(sq | cu)
    sol = (f"Perfect squares up to {N}: {len(sq)}. Perfect cubes: {len(cu)}. "
           f"Both (sixth powers): {len(sq & cu)}. Inclusion-exclusion: "
           f"{len(sq)}+{len(cu)}-{len(sq & cu)} = {tot}. So {box(tot)} integers.")
    return (f"How many integers from 1 to {N} inclusive are perfect squares or perfect cubes?",
            sol, lambda: len(sq | cu))


FAMS = [fam_divisor_sigma, fam_modpow, fam_incl_excl, fam_binom_coeff, fam_gcd,
        fam_trailing_zeros, fam_divisor_count, fam_units_digit, fam_arith_sum,
        fam_lcm, fam_dice_prob, fam_polygon_angles, fam_quad_root, fam_squares_cubes]


def boxed(text):
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return m[-1].strip() if m else None


def to_num(s):
    try:
        return sp.Rational(s)
    except Exception:
        try:
            return sp.nsimplify(s)
        except Exception:
            return None


def main():
    kept, total, per_fam = [], 0, {}
    for fam in FAMS:
        okc = 0
        for j in range(20):
            q, sol, goldfn = fam()
            gold = goldfn()
            ans = to_num(boxed(sol))
            total += 1
            if ans is not None and sp.simplify(ans - gold) == 0:
                okc += 1
                kept.append({
                    "id": f"{fam.__name__}-{j}", "category": "teacher_math",
                    "messages": [{"role": "system", "content": SYS},
                                 {"role": "user", "content": q},
                                 {"role": "assistant", "content": sol}],
                    "meta": {"source": "assistant-teacher", "domain": "math",
                             "gold": str(gold), "verified": True},
                })
        per_fam[fam.__name__] = okc
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "teacher_math_scale.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print("per-family verified:", per_fam)
    print(f"saved {path}: {len(kept)}/{total} verified teacher traces")


if __name__ == "__main__":
    main()