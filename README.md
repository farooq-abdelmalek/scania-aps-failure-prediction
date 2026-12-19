# Scania APS failure prediction

Given a recorded truck fault, can we tell whether it involves the air pressure system (APS)? Only 1,086 of the 60,000 labeled faults involved the APS. A classifier that always predicted “other” would be 98.19% accurate but would miss every APS failure.

I compared five classifiers using **balanced accuracy**, the average of APS recall and specificity. Random Forest ranked last at its default threshold. Changing the decision threshold alone improved its mean validation score by **14.16 percentage points**.

[Exploratory analysis](notebooks/01_exploration.ipynb) · [Modeling and tuning](notebooks/02_modeling.ipynb) · [Project report (PDF)](reports/scania-aps.pdf) · [Reproduce the holdout result](#reproduce-the-holdout-result)

## What changed when the threshold moved?

I applied two cutoffs to the same out-of-fold scores from a 120-tree Random Forest. Lowering the threshold caught 278 more APS failures at the expense of 1,735 additional false alarms. The trees did not change.

| Score threshold | Mean CV balanced accuracy | Missed APS failures | False alarms |
| ---: | ---: | ---: | ---: |
| 0.50 | 0.8189 | 313 | 89 |
| 0.05 | 0.9605 | 35 | 1,824 |

![Random Forest validation scores across thresholds. Recall falls as the threshold rises, while specificity increases. Balanced accuracy peaks at 0.05 for the 120-tree model.](figures/rf-threshold.png)

The initial comparison also included logistic regression, a linear SVM, a decision tree and XGBoost. Logistic regression led at the default decision rules (0.9510) and improved slightly with log-transformed features (0.9534). Averaging the tuned tree ensembles matched Random Forest to four decimal places, so I kept the simpler single-model pipeline.

## Final comparison

All scores below are balanced accuracy. The report records the public leaderboard at submission time. The private scores became available after the competition closed.

| Evaluation | XGBoost | Random Forest |
| --- | ---: | ---: |
| Development, five-fold mean | 0.9625 | 0.9627 |
| Local holdout | 0.9619 | 0.9676 |
| Kaggle public | 0.96483 | 0.96998 |
| Kaggle private | 0.96947 | **0.97154** |

The selected forest used 300 trees, a minimum leaf size of two and class weights computed separately for each bootstrap sample. For this configuration, the best tested decision rule was **APS score > 0.04**. This cutoff is specific to the fitted model and does not imply a calibrated 4% failure risk.

On the holdout, Random Forest detected **212 of 217 APS failures** and raised **491 false alarms**. It caught one more failure than XGBoost with 81 fewer false alarms. Precision was still only 30.16%: roughly seven in ten alerts were false. The [Scania benchmark](https://doi.org/10.24432/C51S51) assigns 500 units to a missed failure and 10 to a false alarm. That gives a reference cost of 7,410 for Random Forest versus 8,720 for XGBoost. I tuned for balanced accuracy, not cost.

### Validation design

- A stratified split with seed 42 allocated 48,000 rows to development and 12,000 to the holdout. The 16,000 unlabeled competition rows were separate.
- Five shuffled, stratified folds generated out-of-fold scores. Each training fold supplied its own medians, missingness indicators and, for linear models, scaling parameters. XGBoost handled missing values directly.
- I fixed the thresholds before comparing the finalists on the holdout. Because that comparison informed model selection, the holdout is not an independent final test. The 0.0002 gap in development scores alone does not establish superiority.

## Reproduce the holdout result

Use Python 3.12. The [competition files](https://www.kaggle.com/competitions/ppcu-data-mining-and-machine-learning-2026/data) are not redistributed here. Access may require enrollment. The original Scania benchmark documents the problem, but its files are not a drop-in replacement for the course split.

Place the following files in a local `data/` directory at the repository root:

| File | Expected contents | Required for |
| --- | --- | --- |
| `X_train.csv` | 60,000 rows × 170 numeric features, no ID column | Script and notebooks |
| `y_train.csv` | Zero-based `Id` in row order and `Prediction` (`neg` or `pos`) | Script and notebooks |
| `X_test.csv` | 16,000 rows with the same feature columns | Notebooks |
| `dt_submission.csv` | Example submission for checking IDs | Optional |

From the repository root, run the following in a POSIX shell:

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

Each notebook runs independently. The repository copies use `data/` instead of the original Colab location and omit row-level previews. The modeling notebook refits the selected forest on all labeled rows and writes `outputs/aps_rf_final_submission.csv`. Kaggle scores come from the [competition leaderboard](https://www.kaggle.com/competitions/ppcu-data-mining-and-machine-learning-2026/leaderboard), not from local access to hidden labels.

### Run tests without competition data

```bash
python -m unittest discover -s tests -v
```

The tests cover the threshold boundary, error costs, missing values, label encoding and row alignment using synthetic inputs.

---

Farouk Abdelmalek · Bioinformatics MSc · Pázmány Péter Catholic University · Data Mining and Machine Learning, 2026
