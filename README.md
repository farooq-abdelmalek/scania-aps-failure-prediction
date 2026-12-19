# Scania APS failure prediction

Given a recorded truck fault, can we tell whether it involves the air pressure system (APS)? Only 1,086 of the 60,000 labeled faults involved the APS. A classifier that always predicted “other” would be 98.19% accurate but would miss every APS failure.

I compared five classifiers using **balanced accuracy**, the average of APS recall and specificity. Random Forest ranked last at its default threshold. Changing the decision threshold alone improved its mean validation score by **14.16 percentage points**.

[Exploratory analysis](notebooks/01_exploration.ipynb) · [Modeling and tuning](notebooks/02_modeling.ipynb) · [Project report (PDF)](reports/scania-aps.pdf) · [Check the results without Kaggle](#check-the-results-without-kaggle)

## Why Random Forest?

On the same 12,000 holdout cases, Random Forest detected **212 of 217 APS faults**. Compared with XGBoost, it found one more fault and raised 81 fewer false alarms. Logistic regression raised the fewest false alarms, but it missed 13 APS faults compared with five for Random Forest.

![Confusion matrices for raw-feature logistic regression, XGBoost and Random Forest. The models missed 13, 6 and 5 APS faults and generated 383, 572 and 491 false alarms, respectively.](figures/holdout-matrices.png)

High recall did not guarantee reliable alerts. Of the 703 cases Random Forest flagged, only 212 involved the APS. That gives **97.70% recall but 30.16% precision**.

### What do the errors cost?

The [original Scania benchmark](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) assigns 500 units to a missed APS fault and 10 to a false alarm. By that measure, one miss costs as much as 50 false alarms. I used this as a secondary check, not as the tuning objective or an estimate of actual expenses.

![Reference costs split by missed faults and false alarms. Logistic regression totals 10,330 units, XGBoost 8,720 and Random Forest 7,410.](figures/holdout-cost.png)

Compared with logistic regression, Random Forest avoided eight misses at the cost of 108 extra false alarms. That saved 4,000 units on misses and added 1,080 on false alarms, a net reduction of **2,920 units**.

## What changed when the threshold moved?

I applied two cutoffs to the same out-of-fold scores from a 120-tree Random Forest. Lowering the threshold caught 278 more APS failures at the expense of 1,735 additional false alarms. The trees did not change.

| Score threshold | Mean CV balanced accuracy | Missed APS failures | False alarms |
| ---: | ---: | ---: | ---: |
| 0.50 | 0.8189 | 313 | 89 |
| 0.05 | 0.9605 | 35 | 1,824 |

![Random Forest validation scores across thresholds. Recall falls as the threshold rises, while specificity increases. Balanced accuracy peaks at 0.05 for the 120-tree model.](figures/rf-threshold.png)

The initial comparison also included logistic regression, a linear SVM, a decision tree and XGBoost. Logistic regression led at the default decision rules (0.9510) and improved slightly with log-transformed features (0.9534). Averaging the tuned tree ensembles matched Random Forest to four decimal places, so I kept the simpler single-model pipeline.

The selected forest used 300 trees, a minimum leaf size of two and class weights computed separately for each bootstrap sample. For this configuration, the best tested decision rule was **APS score > 0.04**. This cutoff is specific to the fitted model and does not imply a calibrated 4% failure risk.

## Final comparison

The table reports balanced accuracy. The report records the public score at submission time. The private scores came from Kaggle after the course competition closed. Both leaderboard rows are historical results, not scores that can be calculated locally from the unlabeled test file.

| Evaluation | XGBoost | Random Forest |
| --- | ---: | ---: |
| Development, five-fold mean | 0.9625 | 0.9627 |
| Local holdout | 0.9619 | 0.9676 |
| Kaggle public | 0.96483 | 0.96998 |
| Kaggle private | 0.96947 | **0.97154** |

### Validation design

- A stratified split with seed 42 allocated 48,000 rows to development and 12,000 to the holdout. The 16,000 unlabeled competition rows were separate.
- Five shuffled, stratified folds generated out-of-fold scores. Each training fold supplied its own medians, missingness indicators and, for linear models, scaling parameters. XGBoost handled missing values directly.
- I fixed the thresholds before comparing the finalists on the holdout. Because that comparison informed model selection, the holdout is not an independent final test. The 0.0002 gap in development scores alone does not establish superiority.

## Check the results without Kaggle

The [modeling notebook](notebooks/02_modeling.ipynb) includes saved outputs. To check the arithmetic independently, run this command from the repository root with Python 3.12. It uses only the standard library.

```bash
python scripts/holdout_summary.py
```

The [summary script](scripts/holdout_summary.py) calculates balanced accuracy, recall, specificity, precision and reference cost from the aggregate confusion matrices in [Table 12 of the report](reports/scania-aps.pdf#page=9). It does not retrain the classifiers or verify the leaderboard. With Matplotlib installed, add `--plot` to regenerate the two holdout figures.

## Reproduce the holdout result

Training requires the original course files from *PPCU – Data mining and machine learning 2026*. The competition required an invitation, and this repository does not redistribute the files. If you need the exact split, request access from the course organizers.

The [public UCI dataset](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) is available for separate experiments. Its training set contains 1,000 APS cases, compared with 1,086 in the course training set. Substituting it would change the experiment.

Place the following files in a local `data/` directory at the repository root:

| File | Expected contents | Required for |
| --- | --- | --- |
| `X_train.csv` | 60,000 rows × 170 numeric features, no ID column | Script and notebooks |
| `y_train.csv` | Zero-based `Id` in row order and `Prediction` (`neg` or `pos`) | Script and notebooks |
| `X_test.csv` | 16,000 rows with the same feature columns | Notebooks |
| `dt_submission.csv` | Example submission for checking IDs | Optional |

From the repository root, run the following in a POSIX shell using Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/evaluate.py
```

The [evaluation script](scripts/evaluate.py) fits the selected forest on the development partition without repeating the search. It should report balanced accuracy **0.9676**, recall **0.9770**, specificity **0.9583** and precision **0.3016**. To use a different input directory, pass `--data-dir /path/to/data`.

### Run the full experiments

```bash
python -m pip install -r requirements-notebooks.txt
python -m jupyterlab
```

Each notebook runs independently. The repository copies use `data/` instead of the original Colab location and omit row-level previews. The modeling notebook refits the selected forest on all labeled rows and writes `outputs/aps_rf_final_submission.csv`.

### Run tests without competition data

Install `requirements.txt` as shown above, then run:

```bash
python -m unittest discover -s tests -v
```

The tests check the aggregate results against Table 12 and use synthetic inputs to check the threshold boundary, error costs, missing values, label encoding and row alignment.

---

Farouk Abdelmalek · Bioinformatics MSc · Pázmány Péter Catholic University · Data Mining and Machine Learning, 2026
