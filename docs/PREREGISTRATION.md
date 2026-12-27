# Preregistration of the confirmation run

Written 2026-12-27, before any signal of the confirmation patients was downloaded and before any prediction for them
existed. Only the label files were read, to choose the patients. This file stays local; its SHA-256 is committed.

Code commit: 28f200459ed72a0f811a75915400bb9d8eebdb92
Patient lists (sets A, B, C) SHA-256: e768294c76d7b2694c67b6770a2b6d9f34d5daeaccb3a412a9cf592071d7fcde

| File | SHA-256 |
|---|---|
| `artifacts/models/lightgbm.json` | 33e85d1ccf4ecd5449cb87c4a9583f35e1d08fc487ae466830af775a3ea11749 |
| `artifacts/models/lightgbm.txt` | d60bbdd148d590dce41431dfdec47844038a052d50110d955c5e908d2c688341 |
| `artifacts/models/cnn.json` | 6d4a97e10df87a4c745845af0d657d7b95b94ba37e66534fd0f321365ec6fe55 |
| `artifacts/models/cnn_seed1.pt` | 1a93bc0cb4e8169b586b795633bb70b1637891edd2faf5284d665abf732cfe8c |
| `artifacts/models/cnn_seed2.pt` | 0891cf2b2ee15a9b044f679144f02117fd3981832a9d00a52f22a0a75c3c34e7 |
| `artifacts/models/cnn_seed3.pt` | 6f3a8c8744d9947768f83aca2eaa843b919a67051ca805d3887f9b6ebfc09a01 |
| `config/frozen_prior.json` | be407d099232d0dde70b1c82e400282002f5bd3cf8d5feae6107f61f54540b40 |
| `config/audit.yaml` | 5c3ab61f0d0a1c5b69032307266960eaa92383165c1e39b502c8a7980faf0940 |
| `config/data.yaml` | cbd168f6b0abf3ef1d826f01d2fde50800236c57bb4ae7de058759f715d32675 |
| `config/model.yaml` | 576b6533a556cfb27521dc35c28d26f8b6d07737f59fc7f6ce75e4baa81e9ace |

## Patients

Icentia11k, p00000 to p00059 excluded, the rest shuffled with seed 20261227, first 1,500 scanned, first 20 complete segments each.
At least 20,000 usable beats and at most 50% Q beats: 1367 qualified, 24 had too few usable beats, 109 too many Q beats.

- Set A: first 200 that qualify. Main result.
- Set C: next 50. Used only to re-fit the prior (E5).
- Set B: the next with a burden from 2 to 20%. The plan wanted 100; only 87 were found in the 1,500. Always reported separately, because it was chosen with the labels.

## Methods and settings

M0 to M7 as in the code commit. M7 is the final version (whole beats, 10% vague prior, tuned trust), with the prior frozen on all
91 development patients. Budgets 50, 100, 200, 400 strips. 1,000 random draws per patient. Seeds from config/audit.yaml.
Main model: LightGBM. The CNN (average of 3 seeds) is run and reported in the same way.
Reviewers are simulated from the reference labels. Q beats are left out.

## Decision rules

Average coverage is the mean over patients. "Interval" is the 95% bootstrap interval over patients. Main model unless stated.

- **H1** (usual intervals are too optimistic). Set A, M1 and M2, at 100 and at 200 strips. Supported if the upper end of the interval of average coverage is below 95% in all four cases. Not supported if average coverage is 95% or more in any of them. Otherwise unclear.
- **H2** (the combined method is honest and narrower). Set A, M7 at 100 and 200 strips. Supported if average coverage is at least 95% and the mean width is below that of M4 at both. Not supported if the upper end of the coverage interval is below 95%, or M7 is not narrower, at either. Otherwise unclear.
- **H3** (a better classifier gives narrower intervals for patients with 5% or more). Set B, patients with burden of 5% or more, M7 at 200 strips. The better classifier is the one with the smaller mean burden error (M0) in Set B. Supported if its mean width is smaller and the bootstrap interval of the difference excludes 0. Not supported if it is wider and the interval excludes 0. Otherwise unclear.
- **H4** (settings learned on LTAFDB and LTDB still work). M7 with the frozen prior at 100 and 200 strips. Supported if average coverage is at least 95% in Set A and in Set B at both. Not supported if the upper end of the coverage interval is below 95% in any of the four. Otherwise unclear.

Targets: S1 average coverage of M7 at 100 and 200 strips at least 95%; S2 at most 10% of patients below 90% coverage;
S3 M7 at least 25% narrower than M4; S4 strips needed for the 10% question and the wrong-decision rate.

## Tables, all written once by `beataudit confirm`

- reports/confirmation/m0_model_alone.csv
- reports/confirmation/e2_coverage.csv and e2_patients.csv (patient names replaced by numbers)
- reports/confirmation/e3_width_by_model.csv
- reports/confirmation/e4_decisions.csv
- reports/confirmation/e5_prior.csv
- reports/confirmation/unclassifiable_beats.json

## After opening

Fixing a crash is allowed and is logged in DECISIONS.md. Changing a method, setting, patient list or rule is not.
Anything else looked at afterwards is labelled exploratory.
