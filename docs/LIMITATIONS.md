# Limitations

Research project. Not a medical device. Not for diagnosis.

1. **The reviewer is simulated.** "Checking" means revealing the reference label. No cardiologist took part, so nothing
   here says how long checking takes or how a doctor would do it.
2. **The reviewer never makes a mistake, and that matters a lot.** When 1% of beats were mislabelled at random, average
   coverage of the combined method with 200 strips fell from
   99.5% to 41.4%.
   The exact interval fell to 62.6%. Most patients have very few PVCs, so a few false "PVC" labels swamp the true
   ones. No method here corrects for this.
3. **The guarantee of the combined method is an average one.** It is meant to be right 95% of the time over patients like
   the reference patients, not for each patient. Use the exact or betting interval when every patient needs a
   guarantee.
4. **The reference is not perfect truth.** Labels in Long-Term AF and Icentia11k began as software output that trained
   staff reviewed.
5. **Beat positions are given.** With a simple automatic detector instead, coverage of the combined method with 200 strips was
   95.7% on development recordings, and 7 of 91 patients were below 90%.
6. **The interval is about this recording.** A patient's burden changes from day to day. One study found a
   [typical change of about 1.2 times between consecutive days](https://www.medrxiv.org/content/10.1101/2024.06.10.24308734.full.pdf).
7. **Many beats could not be classified by the annotators, and they are left out.** Half of the patients have more than 16.4% such
   beats in Set A and 12.0% in Set B. If every one were a PVC, the answer to "above 10%?" could change for 144 of 200 patients in
   Set A and 59 of 87 in Set B. That is the extreme case.
8. **One region, one device.** Icentia11k patients come mostly from one region and one device maker.
9. **The combined method was designed on the 91 development recordings.** Its results there are optimistic. Only the confirmation
   results count as a test.
10. **Set B was chosen with the labels** (burden from 2 to 20%). It shows hard cases and says nothing about how common they are.
11. **The CNN was improved once after its first benchmark and development scores had been seen.** The change was chosen by
    cross-validation on the training data, but the decision to look for one was not blind.
12. **The combined method is too cautious.** It covered 99.2% (Set A) and 97.9% (Set B) with 200 strips where 95% was asked.
13. **What the classifier adds was only looked at after the final test.** The combined method was run again without it on the same
    patients. That comparison is exploratory, and part of the gap comes from the version without the classifier being
    overcautious.
14. **Reviewer mistakes and automatic beat finding were tested on development recordings only**, and with LightGBM only.
15. **Set B has 87 patients, not the planned 100.** No more qualified among the 1,500 patients that were scanned.
