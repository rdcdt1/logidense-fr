# BBH/ARC regression audit (n=150, seed 999, CoT)

## bbh: 10 losses, 55 gains (net +45 of 150)
Pred length chars — base median 2546, adapter median 1103; adapter >=2400 chars: 32/150

### Losses (base correct, adapter wrong) — adapter side
- FORMAT_ARTIFACT: 0
- GENUINE_WRONG: 6
- `bbh-10` gold=A strict_took=B (last-paren) lenient=B (tail-paren) len=2804
  tail: ...'the rightmost: yes, position 5\n- Gray book is to the left of red book: yes, position 2 < 3\n\nAll conditions are satisfied.\n\nNow, which of the options is correct?\n\n(A) The gray book is the second from the left — yes, position 2. Correct.\n(B) The red book is the'
- `bbh-100` gold=C strict_took=A (last-paren) lenient=A (answer-marker-last) len=866
  tail: ...'.\n\nSo far, we have:\n- 1st: ?\n- 2nd: Joe\n- 3rd: ?\n- 4th: Mel\n- 5th: Ada\n\nWe know Joe is in 2nd, and Amy finished after Joe, so Amy is in 3rd, 4th, or 5th. But 4th is Mel, and 5th is Ada, so Amy must be in 3rd.\n\nTherefore, Amy finished third.\n\nThe answer is (A).'
- `bbh-14` gold=C strict_took=A (last-paren) lenient=A (tail-paren) len=2920
  tail: ...'t is:\n1. Brown\n2. ?\n3. Black\n4. Purple\n5. Yellow\n\nWe have no information about the gray book, so (C) is not supported.\n\nBut the options are about the yellow, brown, gray, black, purple books.\n\nWe are to pick one of the options.\n\nBut none of the options (A), (B'
- `bbh-6` gold=C strict_took=A (last-paren) lenient=A (answer-marker-last) len=512
  tail: ...', we can build a chain of prices:\nPears < Loquats < Mangoes < Cantaloupes < Watermelons\n\nSo the order from cheapest to most expensive is:\nPears, Loquats, Mangoes, Cantaloupes, Watermelons\n\nTherefore, the second-most expensive fruit is the mangoes.\n\nAnswer: (A)'
- LIKELY_TRUNCATED: 2
- `bbh-52` gold=E strict_took=None (substring-fallback) lenient=None (none) len=2848
  tail: ...'bus is before the hatchback.\n\nSo the order from newest to oldest is:\nminivan (newest)\nmotorcyle\nbus\nhatchback\nconvertible (oldest)\n\nBut the hatchback is newer than the convertible, so the hatchback is before the convertible.\n\nSo the order from newest to oldest'
- `bbh-60` gold=B strict_took=None (substring-fallback) lenient=None (none) len=2691
  tail: ...'he raven is to the left of the owl, so the owl is to the right of the raven, and the raven is to the left of the owl, so the owl is to the right of the raven, and the raven is to the left of the owl, so the owl is to the right of the raven, and the raven is to'
- NO_ANSWER: 2
- `bbh-51` gold=D strict_took=None (substring-fallback) lenient=None (none) len=2029
  tail: ..."b could be 3rd or 5th.\nBut we don't know which.\nWe need to see if any of the others could be last.\nAda is above Joe (2nd), so Ada is 1st or 3rd, not 5th.\nJoe is 2nd, not 5th.\nAmy is 4th, not 5th.\nSo the only one who could be 5th is Rob.\nTherefore, Rob finished"
- `bbh-70` gold=B strict_took=None (substring-fallback) lenient=None (none) len=1871
  tail: ...'in], [blue jay], [raven], [quail] or [cardinal], [robin], [blue jay], [quail], [raven] or [cardinal], [robin], [blue jay], [raven], [quail] or [cardinal], [robin], [blue jay], [quail], [raven] or [cardinal], [robin], [blue jay], [raven], [quail] or [cardinal],'

### Gains (adapter correct, base wrong) — base side regrade
- base actually correct under lenient regrade (gain artifacts): 0
- base genuinely wrong/missing: 55

base bbh: strict 76/150 (50.7%), lenient 60/150 (40.0%)
adapter bbh: strict 121/150 (80.7%), lenient 111/150 (74.0%)

## arc: 6 losses, 11 gains (net +5 of 150)
Pred length chars — base median 1490, adapter median 612; adapter >=2400 chars: 3/150

### Losses (base correct, adapter wrong) — adapter side
- FORMAT_ARTIFACT: 2
- `arc-128` gold=D strict_took=A (first-standalone-letter) lenient=D (bare-final-line) len=218
  tail: ...'The question states "a current of 3 ohms" which is likely a mistake. It should be "a current of 3 amperes" or "a current of 3 A".\nThe total resistance is 12 ohms.\nUsing Ohm\'s Law: V = I * R\nV = 3 A * 12 ohms\nV = 36 V\nD'
- `arc-53` gold=D strict_took=C (first-standalone-letter) lenient=D (bare-final-line) len=419
  tail: ...'e different. This inconsistency suggests a possible error in the experiment. To find the correct boiling point, the student should repeat the investigation to obtain a consistent and accurate result. Therefore, the best action is to repeat the investigation.\nD'
- GENUINE_WRONG: 4
- `arc-134` gold=D strict_took=C (first-answer-is) lenient=C (answer-marker-last) len=998
  tail: ...'is a decomposition chain, not a food chain. Food chains involve living organisms consuming each other. This is not valid.\n\nThe only valid food chain is C, because it starts with a producer (grass) and goes through consumers in a logical order.\n\nFinal answer: C'
- `arc-27` gold=A strict_took=B (first-answer-is) lenient=B (answer-marker-last) len=845
  tail: ...'ionality of the battery, which is an existing product.\n\nStep 4: The key point is that the technology is making a new material from waste, which is being used to enhance or improve the battery. This is an example of improving existing products.\n\nFinal answer: B'
- `arc-42` gold=A strict_took=D (first-answer-is) lenient=D (answer-marker-last) len=3467
  tail: ...'Therefore, none of the options seem correct.\nBut the only one that makes sense is that the technology allowed scientists to consider the idea of continental drift as valid, which means they stopped considering it unlikely.\nSo, the answer is D.\nFinal answer: D'
- `arc-68` gold=B strict_took=A (first-answer-is) lenient=A (answer-marker-last) len=737
  tail: ...'not inherited.\n\nStep 3: Among the options, short hair and long arms are both potentially inherited.\nHowever, the question asks which is inherited, and among the options, short hair is a more typical example of a trait passed down from parents.\n\nFinal answer: A'
- LIKELY_TRUNCATED: 0
- NO_ANSWER: 0

### Gains (adapter correct, base wrong) — base side regrade
- base actually correct under lenient regrade (gain artifacts): 2
- base genuinely wrong/missing: 9
- `arc-146` gold=D lenient=D (option-last) len=3268
  tail: ...'he options are correct?\n\nBut the question is multiple choice, and we are to pick one.\n\nWait — perhaps the question is phrased as: "How are Eukarya different from Archaea and Bacteria?" and the correct'
- `arc-22` gold=C lenient=C (option-last) len=1712
  tail: ...'reaction occurs.  \n→ This is a **physical change**.\n\n---\n\nOnly **Option C** shows a formation of a new substance (white powdery layer), which is a hallmark of a chemical change.\n\n✅ Final answer: **C**'

base arc: strict 132/150 (88.0%), lenient 134/150 (89.3%)
adapter arc: strict 137/150 (91.3%), lenient 138/150 (92.0%)

## Manual review verdict (all 10 BBH + 6 ARC losses inspected)

Premise correction: actual regressions are 10 BBH / 6 ARC (not 41/19).

BBH (10 losses): 0 grader artifacts.
- 4 explicit wrong answers: bbh-100, bbh-6, bbh-74, bbh-97.
  bbh-100 and bbh-74 deduce correctly but pick the wrong option letter
  (option-mapping errors); bbh-6 and bbh-97 are reasoning slips.
- 4 truncations at the 768-token cap: bbh-10, bbh-14, bbh-51, bbh-52
  (bbh-51 was one sentence from the correct answer; the auto-classifier
  mislabeled bbh-10/bbh-14 as wrong because its tail-paren heuristic
  matched option enumerations — corrected here).
- 2 degenerate repetition loops: bbh-60, bbh-70.
Adapter is MORE concise overall (median 1103 vs 2546 chars); truncation
concentrates in the hard-item tail (32/150 preds >= 2400 chars).

ARC (6 losses): 2 genuine grader artifacts (arc-128, arc-53 — correct bare
final-line "D" ignored; extract_choice's first-standalone-letter fallback
grabbed "A" from "3 A" amperes / an earlier "C"). 4 explicit wrong answers.
But 2 of the 11 gains are base-side artifacts (arc-146, arc-22 — markdown
bold "**C**" defeats the answer regex), so the paired delta is UNCHANGED.

Sensitivity: stricter lenient regrade gives BBH base 40.0% vs adapter 74.0%
(+34pp, larger than the official +30pp — the official substring fallback
inflates base). ARC +2.7pp lenient vs +3.3pp strict. Gains are robust;
no evidence of formatting-driven degradation.
