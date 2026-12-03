# Concrete Compressive Strength Prediction: ANN, SVR and RF

Code for the University of Bath EE52036 group report (Nikky Shahidi and Caleb Toh, 2026). It compares an artificial neural network (ANN), support vector regression (SVR) and a random forest (RF) on the UCI Concrete Compressive Strength dataset.

## Results (test set, 155 samples)
| Model | R² | RMSE (MPa) | MAE (MPa) |
|---|---|---|---|
| Random forest (300 trees) | 0.913 | 4.78 | 3.37 |
| ANN (MLP, two hidden layers of 64) | 0.903 | 5.04 | 3.54 |
| SVR (RBF kernel) | 0.864 | 5.98 | 3.88 |

## Files
| File | Content |
|---|---|
| `ann.py` | ANN: data exploration, tuning, test results, 10-fold CV, 10 seeds, permutation importance |
| `svr.py` | SVR: tuning, test results, mean baseline, permutation importance, 10-fold CV |
| `rf.py` | RF: tuning, test results, permutation importance, 10-fold CV, 10 seeds |
| `final_evaluation.py` | All three models together: Table 3, bootstrap 95% intervals and paired differences, CV, seeds, permutation importance |
| `make_figures.py` | All report figures (saved in `figures/`) |
| `Concrete_Data.xls` | Dataset (Yeh, 1998), from the [UCI repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) |

## How to run
```
pip install pandas numpy scikit-learn matplotlib seaborn xlrd
python ann.py
```
Keep `Concrete_Data.xls` in the same folder as the scripts. Run `ann.py` and `rf.py` before `final_evaluation.py`, because it reads their tuning results (`ann_tuning_results.csv`, `rf_tuning_results.csv`). Tested with Python 3.14.4 and scikit-learn 1.9.1.

## Setup
All models use the same split: 720 training, 155 validation and 155 test samples, `random_state=42`. Running the scripts reproduces all numbers and figures in the report.
