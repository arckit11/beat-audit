# Limitations

Research project. Not a medical device. Not for diagnosis.

1. **The reviewer is simulated.** "Checking" means revealing the reference label. No cardiologist took part, so nothing
   here says how long checking takes or how a doctor would do it.
2. **The reviewer never makes a mistake, and that matters a lot.** When 1% of beats were mislabelled at random, average
   coverage of the combined method with 200 strips fell from
   {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M7", budget=200, condition="0% of beats mislabelled")) }}% to {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M7", budget=200, condition="1% of beats mislabelled")) }}%.
   The exact interval fell to {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M4", budget=200, condition="1% of beats mislabelled")) }}%. Most patients have very few PVCs, so a few false "PVC" labels swamp the true
   ones. No method here corrects for this.
3. **The guarantee of the combined method is an average one.** It is meant to be right 95% of the time over patients like
   the reference patients, not for each patient. Use the exact or betting interval when every patient needs a
   guarantee.
4. **The reference is not perfect truth.** Labels in Long-Term AF and Icentia11k began as software output that trained
   staff reviewed.
5. **Beat positions are given.** With a simple automatic detector instead, coverage of the combined method with 200 strips was
   {{ pct(cell("e6/development_lightgbm.csv", "coverage", group="all", method="M7", budget=200, condition="beats found automatically")) }}% on development recordings, and {{ cell("e6/development_lightgbm.csv", "patients_below_90", group="all", method="M7", budget=200, condition="beats found automatically") }} of 91 patients were below 90%.
6. **The interval is about this recording.** A patient's burden changes from day to day. One study found a
   [typical change of about 1.2 times between consecutive days](https://www.medrxiv.org/content/10.1101/2024.06.10.24308734.full.pdf).
7. **Beats marked "could not be classified" are left out** of Icentia11k. If all of them were PVCs, the burden would be
   higher; the report `reports/confirmation/unclassifiable_beats.json` gives the worst case.
8. **One region, one device.** Icentia11k patients come mostly from one region and one device maker.
9. **The combined method was designed on the 91 development recordings.** Its results there are optimistic. Only the confirmation
   results count as a test.
10. **Set B was chosen with the labels** (burden from 2 to 20%). It shows hard cases and says nothing about how common they are.
11. **The CNN was improved once after its first benchmark and development scores had been seen.** The change was chosen by
    cross-validation on the training data, but the decision to look for one was not blind.
