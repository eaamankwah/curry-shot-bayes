"""
Stephen Curry 2022-2023 Season Shot Analysis
Probability & Conditional Probability (Bayes' Theorem)
"""

import pandas as pd
import numpy as np
from scipy.stats import binom
from math import comb

# ── Load Data ──────────────────────────────────────────────────────────────────
df = pd.read_csv('stephen_curry_shots_2023.csv')
total   = len(df)
makes   = int(df['result'].sum())
misses  = total - makes

# ── Section 1: Overall Shooting Statistics ─────────────────────────────────────
p_make  = makes  / total          # P(Make)
p_miss  = misses / total          # P(Miss)
p_3pt   = (df['shot_type'] == 3).sum() / total   # P(3-pointer)
p_2pt   = (df['shot_type'] == 2).sum() / total   # P(2-pointer)

print("=" * 60)
print("SECTION 1 – OVERALL SHOOTING STATISTICS")
print("=" * 60)
print(f"Total shots  : {total}")
print(f"Makes        : {makes}")
print(f"Misses       : {misses}")
print(f"P(Make)      = {makes}/{total} = {p_make:.4f}  ({p_make*100:.2f}%)")
print(f"P(Miss)      = {misses}/{total} = {p_miss:.4f}  ({p_miss*100:.2f}%)")
print(f"P(3-pointer) = {(df['shot_type']==3).sum()}/{total} = {p_3pt:.4f}  ({p_3pt*100:.2f}%)")
print(f"P(2-pointer) = {(df['shot_type']==2).sum()}/{total} = {p_2pt:.4f}  ({p_2pt*100:.2f}%)")

# ── Section 2: Binomial Probabilities ──────────────────────────────────────────
# P(exactly 3 makes in next 4 shots)  ~  Binomial(n=4, p=p_make, k=3)
p_3_of_4      = binom.pmf(3, 4, p_make)
# P(exactly 4 three-pointers in next 5 shots)  ~  Binomial(n=5, p=p_3pt, k=4)
p_4_of_5_3pt  = binom.pmf(4, 5, p_3pt)

print("\n" + "=" * 60)
print("SECTION 2 – BINOMIAL PROBABILITIES")
print("=" * 60)
print("\nP(exactly 3 makes in next 4 shots):")
print(f"  X ~ Binomial(n=4, p={p_make:.4f})")
print(f"  P(X=3) = C(4,3) × {p_make:.4f}³ × {p_miss:.4f}¹")
print(f"         = {comb(4,3)} × {p_make**3:.6f} × {p_miss:.4f}")
print(f"         = {p_3_of_4:.6f}  ({p_3_of_4*100:.4f}%)")

print(f"\nP(exactly 4 three-pointers in next 5 shots):")
print(f"  X ~ Binomial(n=5, p={p_3pt:.4f})")
print(f"  P(X=4) = C(5,4) × {p_3pt:.4f}⁴ × {1-p_3pt:.4f}¹")
print(f"         = {comb(5,4)} × {p_3pt**4:.6f} × {1-p_3pt:.4f}")
print(f"         = {p_4_of_5_3pt:.6f}  ({p_4_of_5_3pt*100:.4f}%)")

print("\nAssumptions (Binomial Distribution):")
print("  1. Fixed number of trials (n is set).")
print("  2. Each trial is independent.")
print("  3. Exactly two outcomes: Make (success) or Miss (failure).")
print("  4. Constant probability of success p across all trials.")
print("  NOTE: Independence is questionable in basketball – fatigue,")
print("  defensive adjustments, and momentum may correlate shots.")

# ── Section 3: Conditional Probabilities – Future (Bayes' Theorem) ─────────────
make_and_3pt  = int(((df['result'] == True) & (df['shot_type'] == 3)).sum())
make_and_2pt  = int(((df['result'] == True) & (df['shot_type'] == 2)).sum())
lead_and_3pt  = int(((df['lead']   == True) & (df['shot_type'] == 3)).sum())
lead_and_2pt  = int(((df['lead']   == True) & (df['shot_type'] == 2)).sum())
total_lead    = int((df['lead'] == True).sum())

p_make_and_3pt    = make_and_3pt / total
p_make_and_2pt    = make_and_2pt / total
p_make_given_3pt  = p_make_and_3pt / p_3pt   # P(Make | 3pt)
p_make_given_2pt  = p_make_and_2pt / p_2pt   # P(Make | 2pt)

p_lead            = total_lead / total
p_3pt_given_lead  = lead_and_3pt / total_lead
p_2pt_given_lead  = lead_and_2pt / total_lead

# Bayes: P(Lead | 3pt) = P(3pt | Lead) × P(Lead) / P(3pt)
p_lead_given_3pt  = (p_3pt_given_lead * p_lead) / p_3pt
# Bayes: P(Lead | 2pt) = P(2pt | Lead) × P(Lead) / P(2pt)
p_lead_given_2pt  = (p_2pt_given_lead * p_lead) / p_2pt

print("\n" + "=" * 60)
print("SECTION 3 – CONDITIONAL PROBABILITIES (FUTURE)")
print("=" * 60)

print("\n--- Given next shot is a THREE-POINTER ---")
print(f"\nP(Make | 3pt) = P(Make ∩ 3pt) / P(3pt)")
print(f"              = ({make_and_3pt}/{total}) / {p_3pt:.4f}")
print(f"              = {p_make_and_3pt:.4f} / {p_3pt:.4f}")
print(f"              = {p_make_given_3pt:.4f}  ({p_make_given_3pt*100:.2f}%)")

print(f"\nP(Lead | 3pt) via Bayes' Theorem:")
print(f"  P(Lead)        = {total_lead}/{total} = {p_lead:.4f}")
print(f"  P(3pt | Lead)  = {lead_and_3pt}/{total_lead} = {p_3pt_given_lead:.4f}")
print(f"  P(Lead | 3pt)  = P(3pt|Lead) × P(Lead) / P(3pt)")
print(f"                 = {p_3pt_given_lead:.4f} × {p_lead:.4f} / {p_3pt:.4f}")
print(f"                 = {p_lead_given_3pt:.4f}  ({p_lead_given_3pt*100:.2f}%)")

print("\n--- Given next shot is a TWO-POINTER ---")
print(f"\nP(Make | 2pt) = P(Make ∩ 2pt) / P(2pt)")
print(f"              = ({make_and_2pt}/{total}) / {p_2pt:.4f}")
print(f"              = {p_make_and_2pt:.4f} / {p_2pt:.4f}")
print(f"              = {p_make_given_2pt:.4f}  ({p_make_given_2pt*100:.2f}%)")

print(f"\nP(Lead | 2pt) via Bayes' Theorem:")
print(f"  P(2pt | Lead)  = {lead_and_2pt}/{total_lead} = {p_2pt_given_lead:.4f}")
print(f"  P(Lead | 2pt)  = P(2pt|Lead) × P(Lead) / P(2pt)")
print(f"                 = {p_2pt_given_lead:.4f} × {p_lead:.4f} / {p_2pt:.4f}")
print(f"                 = {p_lead_given_2pt:.4f}  ({p_lead_given_2pt*100:.2f}%)")

# ── Section 4: Conditional Probabilities – Retrospective (Bayes' Theorem) ──────
# P(3pt | Made) = P(Made | 3pt) × P(3pt) / P(Made)
p_3pt_given_make = (p_make_given_3pt * p_3pt) / p_make
# P(2pt | Made) = P(Made | 2pt) × P(2pt) / P(Made)
p_2pt_given_make = (p_make_given_2pt * p_2pt) / p_make

print("\n" + "=" * 60)
print("SECTION 4 – CONDITIONAL PROBABILITIES (RETROSPECTIVE)")
print("=" * 60)

print(f"\nP(3pt | Made) via Bayes' Theorem:")
print(f"  Notation: event A = '3-pointer', event B = 'Made'")
print(f"  P(3pt | Made) = P(Made | 3pt) × P(3pt) / P(Made)")
print(f"                = {p_make_given_3pt:.4f} × {p_3pt:.4f} / {p_make:.4f}")
print(f"                = {p_3pt_given_make:.4f}  ({p_3pt_given_make*100:.2f}%)")

print(f"\nP(2pt | Made) via Bayes' Theorem:")
print(f"  P(2pt | Made) = P(Made | 2pt) × P(2pt) / P(Made)")
print(f"                = {p_make_given_2pt:.4f} × {p_2pt:.4f} / {p_make:.4f}")
print(f"                = {p_2pt_given_make:.4f}  ({p_2pt_given_make*100:.2f}%)")

print(f"\nVerification by direct counting:")
print(f"  P(3pt | Made) = {make_and_3pt}/{makes} = {make_and_3pt/makes:.4f}  ✓")
print(f"  P(2pt | Made) = {make_and_2pt}/{makes} = {make_and_2pt/makes:.4f}  ✓")

print("\n" + "=" * 60)
print("BINOMIAL ASSUMPTION DISCUSSION")
print("=" * 60)
print("""
The four assumptions of a Binomial distribution are:
 1. Fixed number of trials n.
 2. Only two outcomes per trial (success/failure).
 3. Constant probability of success p.
 4. Independent trials.

Are the assumptions violated?
  • Assumptions 1 & 2 are satisfied by construction.
  • Assumption 3 (constant p) is LIKELY VIOLATED: shot difficulty
    varies by distance, quarter, defensive pressure, and fatigue,
    meaning p is not truly constant across all 1,434 attempts.
  • Assumption 4 (independence) is LIKELY VIOLATED: momentum,
    hot-hand effects, and defensive adjustments after made shots
    can cause consecutive shots to be correlated.

Conclusion: The binomial model is a useful approximation but its
assumptions of constant p and independence are simplifications
that may not hold perfectly for real basketball data.
""")
