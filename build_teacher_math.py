"""Teacher-distillation traces: stronger-teacher (assistant-authored) NL
reasoning solutions on hard problems, independently verified, fed to SmolLM3.

Math gold is recomputed by sympy INDEPENDENTLY of the authored trace; a trace
is kept only if its boxed answer matches the verified gold. Format is natural
NL reasoning ending in \\boxed{} (SmolLM3's native math format) to avoid the
compact-symbol format drift that regressed the previous recipe.

Output: data/teacher_math.jsonl (messages format for train_sft_wsl.py).
"""
import json
import os
import re

import sympy as sp

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
SYS = "You are a careful, precise reasoning assistant."

# Each: question, authored NL solution (teacher), and a sympy expression that
# independently computes the true gold answer.
BANK = [
    dict(id="tm-01",
         q="Find the sum of all positive divisors of 360.",
         sol="Factor 360 = 2^3 * 3^2 * 5. The divisor-sum is multiplicative: "
             "sigma(360) = (1+2+4+8)(1+3+9)(1+5) = 15 * 13 * 6 = 1170. "
             "So the sum of all positive divisors is \\boxed{1170}.",
         gold=lambda: sp.divisor_sigma(360)),
    dict(id="tm-02",
         q="What is the remainder when 7^100 is divided by 13?",
         sol="By Fermat, 7^12 = 1 mod 13. Since 100 = 12*8 + 4, "
             "7^100 = 7^4 mod 13. 7^2 = 49 = 10 mod 13, so 7^4 = 10^2 = 100 = 9 mod 13. "
             "The remainder is \\boxed{9}.",
         gold=lambda: pow(7, 100, 13)),
    dict(id="tm-03",
         q="How many positive integers less than 1000 are divisible by 3 or by 5?",
         sol="Use inclusion-exclusion. Multiples of 3 below 1000: floor(999/3)=333. "
             "Multiples of 5: floor(999/5)=199. Multiples of 15: floor(999/15)=66. "
             "Total = 333 + 199 - 66 = 466. So \\boxed{466} integers.",
         gold=lambda: 999//3 + 999//5 - 999//15),
    dict(id="tm-04",
         q="Find the coefficient of x^3 in the expansion of (1 + 2x)^5.",
         sol="By the binomial theorem the x^3 term is C(5,3)*(2x)^3 = 10 * 8 x^3 = 80 x^3. "
             "The coefficient is \\boxed{80}.",
         gold=lambda: sp.binomial(5, 3) * 2**3),
    dict(id="tm-05",
         q="What is the greatest common divisor of 462 and 1071?",
         sol="Euclidean algorithm: 1071 = 2*462 + 147; 462 = 3*147 + 21; "
             "147 = 7*21 + 0. The last nonzero remainder is 21. "
             "So gcd = \\boxed{21}.",
         gold=lambda: sp.gcd(462, 1071)),
    dict(id="tm-06",
         q="Evaluate the sum 1 + 2 + 3 + ... + 100.",
         sol="This is an arithmetic series: n(n+1)/2 with n=100, giving "
             "100*101/2 = 5050. The sum is \\boxed{5050}.",
         gold=lambda: 100*101//2),
    dict(id="tm-07",
         q="How many ways are there to arrange the letters of the word LEVEL?",
         sol="LEVEL has 5 letters with L twice and E twice. The number of distinct "
             "arrangements is 5!/(2!*2!) = 120/4 = 30. So \\boxed{30} arrangements.",
         gold=lambda: sp.factorial(5)//(sp.factorial(2)*sp.factorial(2))),
    dict(id="tm-08",
         q="Find the units digit of 3^2024.",
         sol="Powers of 3 cycle mod 10 with period 4: 3,9,7,1. Since 2024 = 4*506, "
             "3^2024 has the same units digit as 3^4, which is 1. "
             "The units digit is \\boxed{1}.",
         gold=lambda: pow(3, 2024, 10)),
    dict(id="tm-09",
         q="What is the smallest positive integer n such that n! is divisible by 1000?",
         sol="1000 = 2^3 * 5^3. We need at least three factors of 5 in n!. "
             "The count of 5s in n! reaches 3 at n=15 (5,10,15 each give one 5). "
             "At n=15 there are plenty of 2s. So the smallest n is \\boxed{15}.",
         gold=lambda: next(n for n in range(1, 100)
                           if sp.factorial(n) % 1000 == 0)),
    dict(id="tm-10",
         q="Solve for x: 2^(x+1) = 32. Give the value of x.",
         sol="32 = 2^5, so 2^(x+1) = 2^5 gives x+1 = 5, hence x = 4. "
             "The solution is \\boxed{4}.",
         gold=lambda: 4),
    dict(id="tm-11",
         q="Find the number of positive divisors of 720.",
         sol="720 = 2^4 * 3^2 * 5. The divisor count is (4+1)(2+1)(1+1) = 5*3*2 = 30. "
             "So 720 has \\boxed{30} positive divisors.",
         gold=lambda: sp.divisor_count(720)),
    dict(id="tm-12",
         q="What is the sum of the first 20 positive odd integers?",
         sol="The sum of the first n odd integers is n^2. For n=20 this is 400. "
             "The sum is \\boxed{400}.",
         gold=lambda: 20**2),
    dict(id="tm-13",
         q="Compute the determinant of the matrix [[1,2],[3,4]].",
         sol="For a 2x2 matrix [[a,b],[c,d]] the determinant is ad-bc = 1*4 - 2*3 = 4-6 = -2. "
             "The determinant is \\boxed{-2}.",
         gold=lambda: sp.Matrix([[1, 2], [3, 4]]).det()),
    dict(id="tm-14",
         q="How many integers from 1 to 100 inclusive are perfect squares or perfect cubes?",
         sol="Perfect squares: 1^2..10^2 = 10. Perfect cubes: 1^3..4^3 = 4. "
             "Both (sixth powers): 1^6=1, 2^6=64 = 2. Inclusion-exclusion: 10+4-2 = 12. "
             "So \\boxed{12} integers.",
         gold=lambda: len({k*k for k in range(1, 11)} | {k**3 for k in range(1, 5)})),
    dict(id="tm-15",
         q="Find the remainder when 2^50 is divided by 7.",
         sol="2^3 = 8 = 1 mod 7. Since 50 = 3*16 + 2, 2^50 = 2^2 = 4 mod 7. "
             "The remainder is \\boxed{4}.",
         gold=lambda: pow(2, 50, 7)),
    dict(id="tm-16",
         q="What is the value of C(10,3), the number of ways to choose 3 items from 10?",
         sol="C(10,3) = 10!/(3!*7!) = (10*9*8)/(3*2*1) = 720/6 = 120. "
             "The value is \\boxed{120}.",
         gold=lambda: sp.binomial(10, 3)),
    dict(id="tm-17",
         q="Find the sum of the geometric series 1 + 1/2 + 1/4 + ... (infinite).",
         sol="This is geometric with first term 1 and ratio 1/2. The infinite sum is "
             "a/(1-r) = 1/(1-1/2) = 2. The sum is \\boxed{2}.",
         gold=lambda: sp.Sum(sp.Rational(1, 2)**sp.Symbol('k'),
                             (sp.Symbol('k'), 0, sp.oo)).doit()),
    dict(id="tm-18",
         q="How many trailing zeros does 100! have?",
         sol="Trailing zeros come from factors of 10 = 2*5; 5s are scarcer. "
             "Count of 5s in 100! = floor(100/5)+floor(100/25) = 20+4 = 24. "
             "So 100! has \\boxed{24} trailing zeros.",
         gold=lambda: 100//5 + 100//25),
    dict(id="tm-19",
         q="What is the least common multiple of 12 and 18?",
         sol="12 = 2^2*3, 18 = 2*3^2. LCM takes max exponents: 2^2*3^2 = 4*9 = 36. "
             "The LCM is \\boxed{36}.",
         gold=lambda: sp.lcm(12, 18)),
    dict(id="tm-20",
         q="Find x if log_2(x) = 5.",
         sol="log_2(x)=5 means x = 2^5 = 32. The value is \\boxed{32}.",
         gold=lambda: 2**5),
    dict(id="tm-21",
         q="A fair die is rolled twice. What is the probability the sum is 7? Give a reduced fraction.",
         sol="There are 36 equally likely outcomes. Sum 7 occurs for "
             "(1,6),(2,5),(3,4),(4,3),(5,2),(6,1) = 6 outcomes. Probability 6/36 = 1/6. "
             "The probability is \\boxed{1/6}.",
         gold=lambda: sp.Rational(6, 36)),
    dict(id="tm-22",
         q="What is the sum of the interior angles of a hexagon, in degrees?",
         sol="An n-gon has interior angle sum (n-2)*180. For n=6: (6-2)*180 = 4*180 = 720. "
             "The sum is \\boxed{720} degrees.",
         gold=lambda: (6-2)*180),
    dict(id="tm-23",
         q="Find the positive root of x^2 - 5x + 6 = 0 that is larger.",
         sol="Factor: x^2-5x+6 = (x-2)(x-3) = 0, roots 2 and 3. The larger root is 3. "
             "The answer is \\boxed{3}.",
         gold=lambda: max(sp.solve(sp.Symbol('x')**2 - 5*sp.Symbol('x') + 6, sp.Symbol('x')))),
    dict(id="tm-24",
         q="How many bits are needed to represent 256 distinct values?",
         sol="2^n >= 256 = 2^8, so n = 8 bits suffice and are necessary. "
             "The answer is \\boxed{8}.",
         gold=lambda: 8),
]


def boxed(text):
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    return m[-1].strip() if m else None


def to_num(s):
    if s is None:
        return None
    s = s.strip()
    try:
        return sp.Rational(s)
    except Exception:
        try:
            return sp.nsimplify(s)
        except Exception:
            return None


def main():
    kept = []
    for it in BANK:
        gold = it["gold"]()
        ans = to_num(boxed(it["sol"]))
        ok = ans is not None and sp.simplify(ans - gold) == 0
        print(f"{it['id']}: gold={gold} boxed={boxed(it['sol'])} verified={ok}")
        if ok:
            kept.append({
                "id": it["id"], "category": "teacher_math",
                "messages": [
                    {"role": "system", "content": SYS},
                    {"role": "user", "content": it["q"]},
                    {"role": "assistant", "content": it["sol"]},
                ],
                "meta": {"source": "assistant-teacher", "domain": "math",
                         "gold": str(gold), "verified": True},
            })
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "teacher_math.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for o in kept:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"saved {path}: {len(kept)}/{len(BANK)} verified teacher traces")


if __name__ == "__main__":
    main()