# Predicting Term Deposit Subscriptions from Bank Marketing Calls

DATA 3461 Machine Learning final project, Fall 2026
Ahnaf Harappa and Sunaihra Zeb Lamia

We use the UCI Bank Marketing data to predict whether a customer will subscribe to a term deposit, using only information the bank has before the call (call duration is left out). We compare a baseline, logistic regression, a random forest and gradient boosting.

## Results (test set, 6,177 calls)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (always "no") | 0.113 | 0.500 | 0.000 | 0.000 | 0.000 |
| Gradient boosting, threshold 0.5 | 0.496 | 0.819 | 0.650 | 0.249 | 0.360 |
| Gradient boosting, threshold 0.174 (final) | 0.496 | 0.819 | 0.461 | 0.619 | 0.529 |

The top 20% of customers ranked by the model contains 68% of all subscribers.

## Files

```
data/bank-additional-full.csv        dataset
notebooks/bank_term_deposit.ipynb    main notebook (all results)
notebooks/demo.ipynb                 short demo: load the saved model and score customers
demo/demo_recording.mp4              screen recording of demo.ipynb running (used in the presentation)
src/features.py                      data loading and preprocessing used by the notebook and demo
src/predict.py                       demo script that scores customers with the saved model
src/report_figures.py                makes the combined figures used in the report
models/final_model.joblib            saved model and threshold (made by the notebook)
figures/                             plots
results/                             result tables saved by the notebook
```

## Setup

Python 3.10 or newer.

```bash
cd bank-term-deposit-ml
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

Run the notebook from top to bottom:

```bash
jupyter notebook notebooks/bank_term_deposit.ipynb
```

or without opening it:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/bank_term_deposit.ipynb
```

This takes about 5 to 10 minutes (mostly the grid search) and rewrites the files in figures/, results/ and models/. The random seed is 42 everywhere.

Demo: open notebooks/demo.ipynb and run all cells (needs models/final_model.joblib, which is included). Or from the command line:

```bash
python src/predict.py                                       # two example customers
python src/predict.py --csv data/bank-additional-full.csv   # score every row in a file
```

If the saved model doesn't load because of a different scikit-learn version, run the notebook once to rebuild it.

## Data

Bank Marketing dataset, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/222/bank+marketing

We use bank-additional-full.csv (41,188 rows). It is included here under its CC BY 4.0 license. To download it yourself, get the zip from the link above, open bank-additional.zip inside it, and copy bank-additional-full.csv into data/.

Moro, S., Cortez, P., and Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems, 62, 22-31.
