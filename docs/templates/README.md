# Beat Audit

**How many short ECG strips must a person check before a patient's abnormal-beat percentage can be trusted?**

On {{ cell("confirmation/e2_coverage.csv", "patients", set="A", model="lightgbm", group="all", method="M7", budget=200) }} typical patients that were never used before, with 200 strips checked:

- **The usual "95%" interval held the true burden only {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M1", budget=200), 1) }}% of the time.** Adding a classifier in the usual way made it
  worse: {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M2", budget=200), 1) }}%.
- **A method that combines the classifier, the checked strips and earlier patients reached {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M7", budget=200), 1) }}%**, with an interval
  {{ round(100 * (1 - cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M7", budget=200) / cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M4", budget=200))) }}% narrower than the exact one.
- **The classifier hardly reduced the checking needed to say whether the burden is above 10%.** On {{ cell("confirmation/e2_coverage.csv", "patients", set="B", model="lightgbm", group="all", method="M7", budget=200) }} hard patients the typical number of
  strips was {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-adjusted")) }} with it and {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="B", model="lightgbm", group="all", threshold=0.1, strategy="labels only")) }} without it. Letting it choose the strips doubled the work.
- **All of this needs a careful reviewer.** With 1% of beats mislabelled, average coverage of the combined method fell to {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M7", budget=200, condition="1% of beats mislabelled")) }}% on development recordings.

**Research project. Not a medical device. Not for diagnosis.**

**[Try it in the browser](https://arckit11.github.io/beat-audit/):** check strips yourself and watch the error range shrink.

![Coverage and width of seven methods against strips checked, on 200 unseen patients](reports/confirmation/coverage_A_lightgbm.png)

## The problem

Doctors often act on a *burden*: the percentage of a patient's heartbeats that are premature ventricular contractions
(PVCs). About 10% is [commonly treated as the level that can harm heart function](https://pmc.ncbi.nlm.nih.gov/articles/PMC12047460/).
A classifier gives one number with no error range, and it can be badly wrong for one patient while looking good on average.

So a person checks some randomly chosen strips of 10 beats. This project asks two things. Is the resulting "95%"
interval really right 95% of the time, for each kind of patient? And does the classifier reduce the checking?

## Results on patients nobody had looked at

The plan, settings and decision rules were fixed before any signal of these patients was downloaded
([the plan](docs/PREREGISTRATION.md)). Its [SHA-256 fingerprint](reports/confirmation/preregistration.sha256) was
[committed before the run](https://github.com/arckit11/beat-audit/commit/6510838). The plan itself was published after the run,
unchanged: `sha256sum docs/PREREGISTRATION.md` gives the same fingerprint. The run was done once (stopped and resumed once
on purpose, to test that it can be), on patients from [Icentia11k](https://physionet.org/content/icentia11k-continuous-ecg/). "Checking" is simulated with the reference labels.

**Set A: 200 typical patients.** Coverage is how often the interval contains the true burden (target 95%), averaged over
patients, with a 95% bootstrap interval. Width is in percentage points of burden. PVCs are rare here: half of these patients
have a burden of {{ pct(cell("confirmation/m0_model_alone.csv", "median_burden", set="A", model="lightgbm"), 2) }}% or less.

| Method | Coverage, 100 strips | Coverage, 200 strips | Patients below 90%, 200 strips | Average width, 200 strips |
|---|---|---|---|---|
| M1 Usual interval, labels only | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M1", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M1", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="A", model="lightgbm", group="all", method="M1", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="A", model="lightgbm", group="all", method="M1", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M1", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M1", budget=200), 2) }} |
| M2 Usual interval with the model (PPI) | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M2", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M2", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="A", model="lightgbm", group="all", method="M2", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="A", model="lightgbm", group="all", method="M2", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M2", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M2", budget=200), 2) }} |
| M3 Usual interval, two groups | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M3", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M3", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="A", model="lightgbm", group="all", method="M3", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="A", model="lightgbm", group="all", method="M3", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M3", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M3", budget=200), 2) }} |
| M4 Exact interval, one beat per strip | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M4", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M4", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="A", model="lightgbm", group="all", method="M4", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="A", model="lightgbm", group="all", method="M4", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M4", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M4", budget=200), 2) }} |
| M5 Betting interval, labels only | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M5", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M5", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="A", model="lightgbm", group="all", method="M5", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="A", model="lightgbm", group="all", method="M5", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M5", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M5", budget=200), 2) }} |
| M6 Betting interval, two groups | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M6", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M6", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="A", model="lightgbm", group="all", method="M6", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="A", model="lightgbm", group="all", method="M6", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M6", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M6", budget=200), 2) }} |
| M7 **Combined method** | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M7", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M7", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="A", model="lightgbm", group="all", method="M7", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="A", model="lightgbm", group="all", method="M7", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M7", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="A", model="lightgbm", group="all", method="M7", budget=200), 2) }} |

**Set B: {{ cell("confirmation/e2_coverage.csv", "patients", set="B", model="lightgbm", group="all", method="M7", budget=200) }} hard patients** with a burden from 2 to 20%, chosen with the labels and therefore always shown apart.

| Method | Coverage, 100 strips | Coverage, 200 strips | Patients below 90%, 200 strips | Average width, 200 strips |
|---|---|---|---|---|
| M1 Usual interval, labels only | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M1", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M1", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="B", model="lightgbm", group="all", method="M1", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="B", model="lightgbm", group="all", method="M1", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M1", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M1", budget=200), 2) }} |
| M2 Usual interval with the model (PPI) | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M2", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M2", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="B", model="lightgbm", group="all", method="M2", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="B", model="lightgbm", group="all", method="M2", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M2", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M2", budget=200), 2) }} |
| M3 Usual interval, two groups | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M3", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M3", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="B", model="lightgbm", group="all", method="M3", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="B", model="lightgbm", group="all", method="M3", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M3", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M3", budget=200), 2) }} |
| M4 Exact interval, one beat per strip | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M4", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M4", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="B", model="lightgbm", group="all", method="M4", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="B", model="lightgbm", group="all", method="M4", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M4", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M4", budget=200), 2) }} |
| M5 Betting interval, labels only | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M5", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M5", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="B", model="lightgbm", group="all", method="M5", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="B", model="lightgbm", group="all", method="M5", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M5", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M5", budget=200), 2) }} |
| M6 Betting interval, two groups | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M6", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M6", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="B", model="lightgbm", group="all", method="M6", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="B", model="lightgbm", group="all", method="M6", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M6", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M6", budget=200), 2) }} |
| M7 **Combined method** | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M7", budget=100), 1) }}% | {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M7", budget=200), 1) }}% ({{ pct(cell("confirmation/e2_coverage.csv", "coverage_low", set="B", model="lightgbm", group="all", method="M7", budget=200), 1) }} to {{ pct(cell("confirmation/e2_coverage.csv", "coverage_high", set="B", model="lightgbm", group="all", method="M7", budget=200), 1) }}) | {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M7", budget=200) }} | {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M7", budget=200), 2) }} |

### Verdicts, by the rules fixed in advance

| | Hypothesis | Verdict |
|---|---|---|
| H1 | The usual 95% intervals cover clearly less than 95% | {{ field("confirmation/hypotheses.json", "H1") }} |
| H2 | The combined method reaches 95% and is narrower than the exact interval | {{ field("confirmation/hypotheses.json", "H2") }} |
| H3 | A better classifier gives narrower intervals for patients with 5% or more | {{ field("confirmation/hypotheses.json", "H3") }} |
| H4 | Settings learned on one database still work on another device and other patients | {{ field("confirmation/hypotheses.json", "H4") }} |

No hypothesis was rejected, but one could not be shown, and the others need context:

- **H1 is about patients with few PVCs.** Often no checked strip holds one. The usual interval then has almost no width and
  misses the truth. In Set B, labels alone nearly reach the target ({{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M1", budget=200), 1) }}%).
- **H2: the combined method is cautious.** It covers {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="A", model="lightgbm", group="all", method="M7", budget=200), 1) }}% and {{ pct(cell("confirmation/e2_coverage.csv", "coverage", set="B", model="lightgbm", group="all", method="M7", budget=200), 1) }}% where 95% was asked, so its intervals are wider than they need
  to be. The exact interval is a weak rival because it uses one beat per strip. In Set B the narrowest interval with a
  guarantee is the betting one (M5), and the combined method is {{ round(100 * (1 - cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M7", budget=200) / cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M5", budget=200))) }}% narrower than that. Against the usual labels-only interval
  in Set B, it is only {{ round(100 * (1 - cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M7", budget=200) / cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M1", budget=200))) }}% narrower.
- **H2 does not say what the classifier adds.** The combined method also learns from earlier patients. A later comparison is
  [below](#what-does-the-classifier-add).
- **H3 is open.** The CNN had the smaller average burden error in Set B ({{ pct(cell("confirmation/m0_model_alone.csv", "mean_error", set="B", model="cnn"), 2) }} against {{ pct(cell("confirmation/m0_model_alone.csv", "mean_error", set="B", model="lightgbm"), 2) }} points), the reverse of the
  development recordings. Its intervals were narrower on average, by {{ pct(abs(cell("confirmation/e3_width_by_model.csv", "cnn_minus_lightgbm", set="B", method="M7", budget=200)), 2) }} points, but the 95% range of CNN minus LightGBM runs from
  {{ pct(cell("confirmation/e3_width_by_model.csv", "difference_low", set="B", method="M7", budget=200), 2) }} to {{ pct(cell("confirmation/e3_width_by_model.csv", "difference_high", set="B", method="M7", budget=200), 2) }} and includes 0.
- **The guarantee is an average.** Patients covered less than 90% of the time: {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M7", budget=100) }} in Set A and {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M7", budget=100) }} in Set B with 100 strips, {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="A", model="lightgbm", group="all", method="M7", budget=200) }} and {{ cell("confirmation/e2_coverage.csv", "patients_below_90", set="B", model="lightgbm", group="all", method="M7", budget=200) }}
  with 200 strips.

Beats that the Icentia11k annotators could not classify are left out, and they are common: half of the patients have more than
{{ pct(cell("confirmation/m0_model_alone.csv", "median_q_share", set="A", model="lightgbm"), 1) }}% (Set A) or {{ pct(cell("confirmation/m0_model_alone.csv", "median_q_share", set="B", model="lightgbm"), 1) }}% (Set B). If every one were a PVC, the answer to "above 10%?" could change for {{ field("confirmation/unclassifiable_beats.json", "A.patients_whose_10_percent_answer_could_change") }} of {{ cell("confirmation/e2_coverage.csv", "patients", set="A", model="lightgbm", group="all", method="M7", budget=200) }} patients
in Set A and {{ field("confirmation/unclassifiable_beats.json", "B.patients_whose_10_percent_answer_could_change") }} of {{ cell("confirmation/e2_coverage.csv", "patients", set="B", model="lightgbm", group="all", method="M7", budget=200) }} in Set B. That is the extreme case, but the burdens here are only as good as those labels.

### The model alone

| | Set A | Set B |
|---|---|---|
| Typical burden error, points: LightGBM | {{ pct(cell("confirmation/m0_model_alone.csv", "median_error", set="A", model="lightgbm"), 2) }} | {{ pct(cell("confirmation/m0_model_alone.csv", "median_error", set="B", model="lightgbm"), 2) }} |
| Typical burden error, points: CNN | {{ pct(cell("confirmation/m0_model_alone.csv", "median_error", set="A", model="cnn"), 2) }} | {{ pct(cell("confirmation/m0_model_alone.csv", "median_error", set="B", model="cnn"), 2) }} |
| Worst burden error, points: LightGBM | {{ pct(cell("confirmation/m0_model_alone.csv", "worst_error", set="A", model="lightgbm"), 2) }} | {{ pct(cell("confirmation/m0_model_alone.csv", "worst_error", set="B", model="lightgbm"), 2) }} |
| Worst burden error, points: CNN | {{ pct(cell("confirmation/m0_model_alone.csv", "worst_error", set="A", model="cnn"), 2) }} | {{ pct(cell("confirmation/m0_model_alone.csv", "worst_error", set="B", model="cnn"), 2) }} |
| Patients on the wrong side of 10%: LightGBM | {{ cell("confirmation/m0_model_alone.csv", "wrong_side_of_10%", set="A", model="lightgbm") }} | {{ cell("confirmation/m0_model_alone.csv", "wrong_side_of_10%", set="B", model="lightgbm") }} |
| Patients on the wrong side of 10%: CNN | {{ cell("confirmation/m0_model_alone.csv", "wrong_side_of_10%", set="A", model="cnn") }} | {{ cell("confirmation/m0_model_alone.csv", "wrong_side_of_10%", set="B", model="cnn") }} |

### Is the burden above 10%?

A separate stopping rule may be checked after every strip and is wrong at most 5% of the time.

| How strips are used | Typical strips needed, Set A | Set B | Average, Set B | Wrong, Set B | Undecided, Set B |
|---|---|---|---|---|---|
| Random strips, labels only | {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="A", model="lightgbm", group="all", threshold=0.1, strategy="labels only")) }} | {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="B", model="lightgbm", group="all", threshold=0.1, strategy="labels only")) }} | {{ round(cell("confirmation/e4_decisions.csv", "strips_mean", set="B", model="lightgbm", group="all", threshold=0.1, strategy="labels only")) }} | {{ pct(cell("confirmation/e4_decisions.csv", "wrong", set="B", model="lightgbm", group="all", threshold=0.1, strategy="labels only"), 2) }}% | {{ pct(cell("confirmation/e4_decisions.csv", "undecided", set="B", model="lightgbm", group="all", threshold=0.1, strategy="labels only"), 1) }}% |
| Random strips, corrected by the model | {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="A", model="lightgbm", group="all", threshold=0.1, strategy="model-adjusted")) }} | {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-adjusted")) }} | {{ round(cell("confirmation/e4_decisions.csv", "strips_mean", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-adjusted")) }} | {{ pct(cell("confirmation/e4_decisions.csv", "wrong", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-adjusted"), 2) }}% | {{ pct(cell("confirmation/e4_decisions.csv", "undecided", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-adjusted"), 1) }}% |
| Strips chosen with the model | {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="A", model="lightgbm", group="all", threshold=0.1, strategy="model-chosen")) }} | {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-chosen")) }} | {{ round(cell("confirmation/e4_decisions.csv", "strips_mean", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-chosen")) }} | {{ pct(cell("confirmation/e4_decisions.csv", "wrong", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-chosen"), 2) }}% | {{ pct(cell("confirmation/e4_decisions.csv", "undecided", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-chosen"), 1) }}% |

"Undecided" means no answer after 2,000 strips. The classifier's correction lowers the average in Set B from {{ round(cell("confirmation/e4_decisions.csv", "strips_mean", set="B", model="lightgbm", group="all", threshold=0.1, strategy="labels only")) }} to {{ round(cell("confirmation/e4_decisions.csv", "strips_mean", set="B", model="lightgbm", group="all", threshold=0.1, strategy="model-adjusted")) }} strips, but the
typical patient needs almost the same number. For Set B patients within 5 points of the line, the typical
number is {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="B", model="lightgbm", group="within 5 points", threshold=0.1, strategy="labels only")) }} without it and {{ round(cell("confirmation/e4_decisions.csv", "strips_median", set="B", model="lightgbm", group="within 5 points", threshold=0.1, strategy="model-adjusted")) }} with it.

### What does the classifier add?

**Exploratory: done after the final test, and not part of the plan.** The combined method was run again on the same patients
without the classifier, so that it learns only from the checked strips and from earlier patients. With 200 strips:

| | Width with the classifier | Width without | Narrower with it (95% range) | Coverage with | Coverage without |
|---|---|---|---|---|---|
| Set A | {{ pct(cell("exploratory/m7_without_classifier.csv", "width_with", set="A", group="all", budget=200), 2) }} | {{ pct(cell("exploratory/m7_without_classifier.csv", "width_without", set="A", group="all", budget=200), 2) }} | {{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_with", set="A", group="all", budget=200), 0) }}% ({{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_low", set="A", group="all", budget=200), 0) }} to {{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_high", set="A", group="all", budget=200), 0) }}%) | {{ pct(cell("exploratory/m7_without_classifier.csv", "coverage_with", set="A", group="all", budget=200), 1) }}% | {{ pct(cell("exploratory/m7_without_classifier.csv", "coverage_without", set="A", group="all", budget=200), 1) }}% |
| Set B | {{ pct(cell("exploratory/m7_without_classifier.csv", "width_with", set="B", group="all", budget=200), 2) }} | {{ pct(cell("exploratory/m7_without_classifier.csv", "width_without", set="B", group="all", budget=200), 2) }} | {{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_with", set="B", group="all", budget=200), 0) }}% ({{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_low", set="B", group="all", budget=200), 0) }} to {{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_high", set="B", group="all", budget=200), 0) }}%) | {{ pct(cell("exploratory/m7_without_classifier.csv", "coverage_with", set="B", group="all", budget=200), 1) }}% | {{ pct(cell("exploratory/m7_without_classifier.csv", "coverage_without", set="B", group="all", budget=200), 1) }}% |

For typical patients (Set A), the classifier makes the range about {{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_with", set="A", group="all", budget=200), 0) }}% narrower on average. Two warnings:

- **The gain is mostly for patients with more PVCs.** For the {{ cell("exploratory/m7_without_classifier.csv", "patients", set="A", group="under 1%", budget=200) }} of {{ cell("exploratory/m7_without_classifier.csv", "patients", set="A", group="all", budget=200) }} patients with a burden under 1%, it is {{ pct(cell("exploratory/m7_without_classifier.csv", "narrower_with", set="A", group="under 1%", budget=200), 0) }}%.
- **Part of the gap is caution, not the classifier.** Without it, the method covers nearly 100% where 95% was asked, so its range is
  wider than it needs to be. This matters most in Set B, where even the usual labels-only interval has a width of only {{ pct(cell("confirmation/e2_coverage.csv", "width_mean", set="B", model="lightgbm", group="all", method="M1", budget=200), 2) }}.

### What if new patients differ from the reference patients?

A prior from more similar patients helped in Set A and made little difference in Set B. Coverage of the combined method with 200 strips, when its prior comes from the development databases or from 50 other
Icentia11k patients (Set C):

| | Prior from development | Prior from Set C |
|---|---|---|
| Set A | {{ pct(cell("confirmation/e5_prior.csv", "coverage", set="A", model="lightgbm", group="all", budget=200, prior="development"), 1) }}%, width {{ pct(cell("confirmation/e5_prior.csv", "width_mean", set="A", model="lightgbm", group="all", budget=200, prior="development"), 2) }} | {{ pct(cell("confirmation/e5_prior.csv", "coverage", set="A", model="lightgbm", group="all", budget=200, prior="set C"), 1) }}%, width {{ pct(cell("confirmation/e5_prior.csv", "width_mean", set="A", model="lightgbm", group="all", budget=200, prior="set C"), 2) }} |
| Set B | {{ pct(cell("confirmation/e5_prior.csv", "coverage", set="B", model="lightgbm", group="all", budget=200, prior="development"), 1) }}%, width {{ pct(cell("confirmation/e5_prior.csv", "width_mean", set="B", model="lightgbm", group="all", budget=200, prior="development"), 2) }} | {{ pct(cell("confirmation/e5_prior.csv", "coverage", set="B", model="lightgbm", group="all", budget=200, prior="set C"), 1) }}%, width {{ pct(cell("confirmation/e5_prior.csv", "width_mean", set="B", model="lightgbm", group="all", budget=200, prior="set C"), 2) }} |

## The biggest weakness: reviewer mistakes

All of the above assumes a reviewer who agrees with the reference labels. On the 91 development recordings, with 200 strips:

| Reviewer | Combined method | Exact interval |
|---|---|---|
| Never wrong | {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M7", budget=200, condition="0% of beats mislabelled")) }}% | {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M4", budget=200, condition="0% of beats mislabelled")) }}% |
| 1% of beats wrong | {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M7", budget=200, condition="1% of beats mislabelled")) }}% | {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M4", budget=200, condition="1% of beats mislabelled")) }}% |
| 3% of beats wrong | {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M7", budget=200, condition="3% of beats mislabelled")) }}% | {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M4", budget=200, condition="3% of beats mislabelled")) }}% |

Most patients have so few PVCs that a few false labels swamp the real ones. No method here corrects for that.

## The classifiers

Tested on MIT-BIH DS2, patients that were not in training. Recall / precision for each class:

| Model | Normal | Supraventricular | **PVC** | Fusion |
|---|---|---|---|---|
| LightGBM, the main model | {{ pct(field("e1/lightgbm.json", "ds2.classes.N.recall")) }} / {{ pct(field("e1/lightgbm.json", "ds2.classes.N.precision")) }} | {{ pct(field("e1/lightgbm.json", "ds2.classes.S.recall")) }} / {{ pct(field("e1/lightgbm.json", "ds2.classes.S.precision")) }} | {{ pct(field("e1/lightgbm.json", "ds2.classes.V.recall")) }} / {{ pct(field("e1/lightgbm.json", "ds2.classes.V.precision")) }} | {{ pct(field("e1/lightgbm.json", "ds2.classes.F.recall")) }} / {{ pct(field("e1/lightgbm.json", "ds2.classes.F.precision")) }} |
| CNN, average of 3 runs | {{ pct(field("e1/cnn.json", "ds2.classes.N.recall")) }} / {{ pct(field("e1/cnn.json", "ds2.classes.N.precision")) }} | {{ pct(field("e1/cnn.json", "ds2.classes.S.recall")) }} / {{ pct(field("e1/cnn.json", "ds2.classes.S.precision")) }} | {{ pct(field("e1/cnn.json", "ds2.classes.V.recall")) }} / {{ pct(field("e1/cnn.json", "ds2.classes.V.precision")) }} | {{ pct(field("e1/cnn.json", "ds2.classes.F.recall")) }} / {{ pct(field("e1/cnn.json", "ds2.classes.F.precision")) }} |

The CNN did not beat the simpler model here or on the development recordings, so LightGBM was made the main one before the
confirmation run. Records 201 and 202 are one person on both sides of
this standard split; results without 202 are in `reports/e1/`.

**How a wrong split inflates scores.** If beats instead of patients are split at random, LightGBM's recall for
supraventricular beats jumps from {{ pct(field("e1/lightgbm.json", "ds2.classes.S.recall")) }}% to {{ pct(field("e1/lightgbm.json", "LEAKED_random_beat_split.classes.S.recall")) }}%. The second number is wrong: the model has seen the same patients.

## What is new here, and what is not

The statistical parts exist already. We found no published test of them for the burden of single ECG patients. That is
not proof that there is none.

| Work | What it does | What is different here |
|---|---|---|
| [Prediction-powered inference](https://www.science.org/doi/10.1126/science.adi6000) and [stratified PPI](https://arxiv.org/abs/2406.04291) | Combine many predictions with a few labels | Tested per patient on ECG, where abnormal beats are rare and come in runs |
| [Sharing information across tasks](https://arxiv.org/html/2605.29249v1) | Borrows calibration from other tasks | We borrow across patients |
| [Prediction-powered corpus mining](https://arxiv.org/abs/2612.27149v1) | Counts rare features in medical text | One number per corpus, not per patient |
| [Betting-based intervals](https://arxiv.org/abs/2010.09686) | Valid at any sample size | Used here as a baseline with a guarantee |
| [Active learning for heartbeats](https://papers.nips.cc/paper/4091-active-learning-applied-to-patient-adaptive-heartbeat-classification) | Picks beats to improve the classifier | Gives no error range for the burden |
| [Uncertainty-aware ECG classification](https://www.mdpi.com/2504-4990/8/12/443) | Lets the model skip uncertain ECGs | About single predictions, not a patient's total |

## Run it

The demo page needs only Node.js:

```bash
git clone https://github.com/arckit11/beat-audit.git
cd beat-audit/web
npm ci
npm run build
npm run preview    # then open http://127.0.0.1:4173
```

Everything else needs Linux, [uv](https://docs.astral.sh/uv), an NVIDIA GPU, about 30 GB of disk and some hours:

```bash
make setup preflight
uv run beataudit download
uv run beataudit prepare train && uv run beataudit prepare development
uv run beataudit train lightgbm && uv run beataudit train cnn
uv run beataudit predict lightgbm && uv run beataudit predict cnn
uv run beataudit evaluate e2 lightgbm    # also m0, e4, e6
uv run beataudit explore                 # after the confirmation run: without the classifier
make verify check-claims
```

`beataudit confirm` refuses to run unless the plan matches its committed fingerprint. Every number on this page is
filled in from `reports/`, and `make check-claims` fails if one differs.

## More

- [Method](docs/METHOD.md): every formula in words
- [Limitations](docs/LIMITATIONS.md)
- [Data and licences](docs/THIRD_PARTY.md)
