"""
Support Vector Regression (RBF) for concrete compressive strength (UCI, Yeh 1998).
Same data split and evaluation as the ANN (ann.py) and RF (rf.py) so results are comparable:
train 720 / validation 155 / test 155, random_state=42, all 1030 rows kept.
"""

# ---------------- Step 1: load data ----------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_validate, ParameterGrid
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_excel("Concrete_Data.xls")
df.columns = ["cement", "slag", "fly_ash", "water", "superplasticizer",
              "coarse_agg", "fine_agg", "age", "strength"]
print(df.shape)

# ---------------- Step 2: X / y and the shared split ----------------
X = df.drop(columns="strength")
y = df["strength"]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=155, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=155, random_state=42)
print(X_train.shape, X_val.shape, X_test.shape)
assert (len(X_train), len(X_val), len(X_test)) == (720, 155, 155)

# Scaling is done inside a Pipeline so the scaler is fitted only on the rows
# passed to fit() (no leakage into validation or test data).
def make_svr(C=1.0, epsilon=0.1, gamma="scale"):
    return Pipeline([("scaler", StandardScaler()),
                     ("svr", SVR(kernel="rbf", C=C, epsilon=epsilon, gamma=gamma))])

# ---------------- Step 3: evaluation helper ----------------
def evaluate(model, X, y, name):
    pred = model.predict(X)
    r2 = r2_score(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    mae = mean_absolute_error(y, pred)
    print(f"{name:10s} R2={r2:.3f}  RMSE={rmse:.2f}  MAE={mae:.2f}")
    return r2, rmse, mae

# ---------------- Step 4: first (default) SVR ----------------
svr = make_svr()
svr.fit(X_train, y_train)
evaluate(svr, X_train, y_train, "Train")
evaluate(svr, X_val, y_val, "Validation")

# ---------------- Step 5: tuning on the validation set ----------------
param_grid = {"C": [10, 100, 1000],
              "epsilon": [0.1, 0.5, 1.0],
              "gamma": ["scale", 0.01, 0.1, 1.0]}

results = []
for p in ParameterGrid(param_grid):
    m = make_svr(**p)
    m.fit(X_train, y_train)
    pred_tr = m.predict(X_train)
    pred_va = m.predict(X_val)
    results.append({
        "C": p["C"], "epsilon": p["epsilon"], "gamma": p["gamma"],
        "train_R2": r2_score(y_train, pred_tr),
        "val_R2": r2_score(y_val, pred_va),
        "val_RMSE": np.sqrt(mean_squared_error(y_val, pred_va)),
        "val_MAE": mean_absolute_error(y_val, pred_va),
    })

res = pd.DataFrame(results).sort_values("val_RMSE")
res.to_csv("svr_tuning_results.csv", index=False)
print(res.head(10).to_string(index=False))
best = res.iloc[0]
best_gamma = best["gamma"] if best["gamma"] == "scale" else float(best["gamma"])
best_params = dict(C=float(best["C"]), epsilon=float(best["epsilon"]), gamma=best_gamma)
print("Best:", best_params)

# ---------------- Step 6: final model on train+val, test once ----------------
final_svr = make_svr(**best_params)
final_svr.fit(X_temp, y_temp)
evaluate(final_svr, X_temp, y_temp, "Train+Val")
test_r2, test_rmse, test_mae = evaluate(final_svr, X_test, y_test, "TEST")

# Mean baseline (predicts the train+val mean for every test row)
baseline = DummyRegressor(strategy="mean").fit(X_temp, y_temp)
evaluate(baseline, X_test, y_test, "Baseline")

y_pred = final_svr.predict(X_test)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(y_test, y_pred, alpha=0.7)
lims = [0, max(y_test.max(), y_pred.max()) + 5]
ax[0].plot(lims, lims, "r--")
ax[0].set_xlabel("Actual strength (MPa)"); ax[0].set_ylabel("Predicted strength (MPa)")
ax[0].set_title(f"SVR test set: R2={test_r2:.3f}, RMSE={test_rmse:.2f}")
ax[1].scatter(y_pred, y_test - y_pred, alpha=0.7)
ax[1].axhline(0, color="r", ls="--")
ax[1].set_xlabel("Predicted strength (MPa)"); ax[1].set_ylabel("Residual (MPa)")
ax[1].set_title("Residuals")
plt.tight_layout(); plt.savefig("svr_test_results.png", dpi=150); plt.show()

# ---------------- Step 7: feature importance ----------------
# SVR with an RBF kernel has no built-in importance, so permutation importance is used.
imp = pd.DataFrame({
    "permutation": permutation_importance(final_svr, X_test, y_test, n_repeats=30,
                                          random_state=42, n_jobs=-1).importances_mean,
}, index=X.columns).sort_values("permutation", ascending=False)
print(imp.round(3))
imp.plot.barh(figsize=(7, 4.5)); plt.gca().invert_yaxis()
plt.xlabel("Importance"); plt.title("SVR feature importance")
plt.tight_layout(); plt.savefig("svr_feature_importance.png", dpi=150); plt.show()

# ---------------- Step 8: robustness ----------------
# (a) 10-fold cross-validation on all 1030 rows (same KFold as the ANN and RF)
kf = KFold(n_splits=10, shuffle=True, random_state=42)
cv = cross_validate(make_svr(**best_params), X, y, cv=kf,
                    scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"))
print(f"10-fold CV  R2={cv['test_r2'].mean():.3f}±{cv['test_r2'].std():.3f}  "
      f"RMSE={-cv['test_neg_root_mean_squared_error'].mean():.2f}±{cv['test_neg_root_mean_squared_error'].std():.2f}  "
      f"MAE={-cv['test_neg_mean_absolute_error'].mean():.2f}±{cv['test_neg_mean_absolute_error'].std():.2f}")

# (b) Random seeds are not needed: SVR training is deterministic, so repeating
#     it on the same split would give identical results.
