# Explainable University Rankings: can we trust what SHAP says?

A model that predicts the rank of 16 Indian management institutes from 39 published figures, and explains each rank with
SHAP. Then the harder question: **would the same explanation appear by luck?** Two tests give the answer.

![Importance and stability of the top features](assets/shap_trust.png)

*Left: SHAP importance. Right: how often a feature stays in the top 5 when the data are resampled. Grey bars did not pass
the luck test, and none did.*

## Results

Each institute is predicted by a model that never saw it (leave-one-out). The error is in rank positions.

| Model | Mean error | Rank correlation |
|---|---|---|
| Predict the average rank | 16.4 | – |
| Random Forest, 39 published totals | 8.8 | 0.84 |
| Random Forest, figures per student | 13.3 | 0.74 |
| **Number of students alone** | **7.6** | 0.74 |

- **The model works.** With the ranks shuffled, none of 200 runs did as well (p = 0.005).
- **The explanation is weak.** SHAP puts *female students* first, but that column mostly measures size (correlation 0.84 with
  the number of students). It stays in the top 5 in 55% of resamples.
- **No feature passes** the luck test after correction for testing 39 of them.
- **Per student, the picture changes.** Female students drop to seventh place and *median salary* leads, in the top 5 in 80% of
  resamples.

### Why did this institute get this rank?

![SHAP explanation of two institutes](assets/shap_two_universities.png)

SHAP splits a prediction into the push of each feature, so one institute can be explained on its own.

## How it works

1. **Held-out SHAP.** The values are computed for the institute the model has not seen, not on training data.
2. **Luck test.** The ranks are shuffled 200 times and the whole analysis is repeated. A feature must beat the *best* feature
   of the shuffled runs, which corrects for looking at 39 at once.
3. **Stability test.** The institutes are resampled 200 times, and I count how often each feature reaches the top 5.
4. **Size control.** Totals are divided by the number of students to separate "large" from "good".

## What I learned

- **A good prediction does not make its explanation true.** Many columns carry the same information, and SHAP shares the credit
  between them almost by chance.
- **Always try the simplest rival.** One column beat 39.
- **With 16 rows, say what you cannot know.** In 2022 I reported female students as the main driver. These tests show that the
  data cannot support that claim.

## Run it

```bash
pip install -r requirements.txt
python run_all.py        # writes every number and figure above
python -m pytest
```

## Data

`data/nirf_management_2022.csv` holds figures that the institutes published for the
[NIRF India Rankings 2022](https://www.nirfindia.org/Rankings/2022/ManagementRanking.html), Management category. My MBA project group
collected them by hand from the public reports. One entry error is repaired in the code: a library budget that was a copy of the
salary bill.

The 16 institutes are not a random sample, so the results describe this table and not all universities.

## Status of this code

A new analysis, written in 2026, of a table from a 2022 MBA group project.
