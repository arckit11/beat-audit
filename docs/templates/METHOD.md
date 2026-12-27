# Method

Research project. Not a medical device. Not for diagnosis.

## The question

A classifier labels every beat of a day-long ECG. The **burden** is the share of beats that are premature
ventricular contractions (PVCs). For one patient that share can be wrong. If a person checks a few randomly
chosen strips, what range of burdens is still possible, and is the claimed 95% really 95%?

## Strips

A recording is cut into strips of 10 consecutive usable beats, about 8 seconds. A strip never crosses a pause of
more than 4 seconds or a segment boundary. For strip *i*, `y` is the true share of PVCs, known only after
checking, and `f` is the share the model called. The burden is the average of all `y`.

We choose the strips at random. This is what makes the intervals valid although PVCs come in runs: the randomness
comes from our choice, not from the heart. Nothing assumes that neighbouring beats are independent.

## Methods

| ID | In words | Guarantee |
|---|---|---|
| M0 | The model's burden, nobody checks | None |
| M1 | Average of checked `y`, plus or minus 1.96 standard errors | Large samples only |
| M2 | Prediction-powered inference (PPI): the model's burden plus the average checked error `y - f` | Large samples only |
| M3 | M2 inside two groups: strips with a PVC call ("flagged") and strips without | Large samples only |
| M4 | Exact Clopper-Pearson interval on one random beat from each checked strip | Every patient |
| M5 | Betting interval on `y` | Every patient |
| M6 | Betting intervals on `y - f` in the two groups, added together | Every patient |
| M7 | The combined method below | On average over patients like the reference patients |

**Why the usual interval fails.** If no checked strip has a PVC, the spread is 0 and the interval becomes a single
point. It looks certain and is often wrong. After *n* random strips without a problem, a problem rate of about 3 in
*n* is still possible (the rule of three). No method can do better for every patient unless it borrows information.

**Betting, in one paragraph.** To test whether the burden is *m*, play a game that is fair if it really is *m*. Money
that grows 40-fold in a fair game is rare: it happens at most 1 time in 40. So every *m* against which the money
grew that much is ruled out, and what is left is the interval. This holds at any sample size and for any pattern
of PVCs.

## The combined method, M7

The checks are split evenly between flagged and unflagged strips.

1. **Unflagged strips: what did the model miss?** The missed rate starts from a Beta distribution fitted to the missed
   rates of other patients. With a 10% chance it starts from a vague Beta(0.5, 5) instead, for patients who are not
   like the others. The checked strips update both, and also which of the two is more believable. The missed PVCs in
   the unchecked strips are then drawn as a whole number, so "none" is possible.
2. **Flagged strips: how wrong is the model?** The model is trusted by a factor *t* between 0 and 1: the slope of `y`
   against `f` in the checked strips. If all flags are false alarms, *t* is 0 and the model is ignored. The average
   of `y - t f` gets a Student *t* distribution. Its variance includes five pseudo-observations of the typical variance
   in other patients, so it cannot be zero.
3. **Combine.** Random values from both parts are weighted by group size and added. The middle 95% is the interval.

**What it assumes:** random choice of strips inside each group, and that a new patient resembles the reference
patients. The second assumption is the price of a narrower interval. If it fails, so does the guarantee.

**One approximation:** a strip with 3 PVCs in 10 beats counts as 0.3 of a success. A simulation test in
`tests/unit/test_audit.py` checks that coverage stays at 95% or more where the prior is right.

## When may checking stop?

Looking at a 95% interval again and again until it looks good makes mistakes more likely. For the question "is the
burden above 10%?" there is a separate rule. Two bettors play, one on "above" and one on "below". Checking
stops when either has multiplied the starting money by 20. A wrong answer then has a probability of at most 5%,
no matter how often one looks. After 2,000 strips the answer is "undecided".

## The classifiers

Both see one ECG lead at 128 Hz, filtered to 0.5 to 40 Hz and scaled by the median beat height.

- **LightGBM:** beat shape, difference from the average of nearby beats, and eight ratios of the times between beats.
- **CNN:** a 0.7 s window around the beat (also as its difference from nearby beats), a 6 s window for rhythm, and the
  same eight ratios. The deployed model averages three training runs.

Every patient has the same weight in training. The threshold for calling a PVC comes from cross-validation in which no
patient is in both training and test.

## Data

| Role | Databases |
|---|---|
| Training | MIT-BIH Arrhythmia, MIT-BIH Supraventricular, St Petersburg INCART |
| Development, where the audit methods were chosen | Long-Term AF, MIT-BIH Long-Term |
| Confirmation, run once | Icentia11k |

Methods, settings and tables were fixed before any confirmation signal was downloaded. The SHA-256 fingerprint of that
[plan](PREREGISTRATION.md) is in `reports/confirmation/preregistration.sha256`, committed before the results. The plan's text was
published afterwards, unchanged.

## Sources

- Angelopoulos et al., [Prediction-powered inference](https://www.science.org/doi/10.1126/science.adi6000), 2023, and PPI++
- Fisch et al., [Stratified prediction-powered inference](https://arxiv.org/abs/2406.04291), 2024
- Waudby-Smith and Ramdas, [Estimating means of bounded random variables by betting](https://arxiv.org/abs/2010.09686)
- Clopper and Pearson, Biometrika, 1934
- Schmidli et al., Robust meta-analytic-predictive priors, Biometrics, 2014
