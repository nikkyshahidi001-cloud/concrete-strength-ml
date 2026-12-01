"""
Random Forest regressor for concrete compressive strength (UCI, Yeh 1998).
Same data split and evaluation as the ANN (ann.py) so results are comparable:
train 720 / validation 155 / test 155, random_state=42, all 1030 rows kept.
"""

# ---------------- Step 1: load data ----------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.ensemble import RandomForestRegressor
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
# No scaling: tree splits only compare one feature with a threshold,
# so the scale of the inputs does not change the model.

# ---------------- Step 3: evaluation helper ----------------
def evaluate(model, X, y, name):
    pred = model.predict(X)
    r2 = r2_score(y, pred)
    rmse = np.sqrt(mean_squared_error(y, pred))
    mae = mean_absolute_error(y, pred)
    print(f"{name:10s} R2={r2:.3f}  RMSE={rmse:.2f}  MAE={mae:.2f}")
    return r2, rmse, mae

# ---------------- Step 4: first (default) Random Forest ----------------
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
evaluate(rf, X_train, y_train, "Train")
evaluate(rf, X_val, y_val, "Validation")

# ---------------- Step 5: tuning on the validation set ----------------
results = []
for n_est in [100, 300, 500]:
    for depth in [None, 10, 20]:
        for leaf in [1, 2, 4]:
            for feat in [1.0, 0.5, "sqrt"]:
                m = RandomForestRegressor(n_estimators=n_est, max_depth=depth,
                                          min_samples_leaf=leaf, max_features=feat,
                                          random_state=42, n_jobs=-1)
                m.fit(X_train, y_train)
                pred_tr = m.predict(X_train)
                pred_va = m.predict(X_val)
                results.append({
                    "n_estimators": n_est, "max_depth": depth,
                    "min_samples_leaf": leaf, "max_features": feat,
                    "train_R2": r2_score(y_train, pred_tr),
                    "val_R2": r2_score(y_val, pred_va),
                    "val_RMSE": np.sqrt(mean_squared_error(y_val, pred_va)),
                    "val_MAE": mean_absolute_error(y_val, pred_va),
                })

res = pd.DataFrame(results).sort_values("val_RMSE")
res.to_csv("rf_tuning_results.csv", index=False)
print(res.head(10).to_string(index=False))
best = res.iloc[0]
best_params = dict(n_estimators=int(best["n_estimators"]),
                   max_depth=None if pd.isna(best["max_depth"]) else int(best["max_depth"]),
                   min_samples_leaf=int(best["min_samples_leaf"]),
                   max_features=best["max_features"])
print("Best:", best_params)

# ---------------- Step 6: final model on train+val, test once ----------------
final_rf = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
final_rf.fit(X_temp, y_temp)
evaluate(final_rf, X_temp, y_temp, "Train+Val")
test_r2, test_rmse, test_mae = evaluate(final_rf, X_test, y_test, "TEST")

y_pred = final_rf.predict(X_test)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(y_test, y_pred, alpha=0.7)
lims = [0, max(y_test.max(), y_pred.max()) + 5]
ax[0].plot(lims, lims, "r--")
ax[0].set_xlabel("Actual strength (MPa)"); ax[0].set_ylabel("Predicted strength (MPa)")
ax[0].set_title(f"RF test set: R2={test_r2:.3f}, RMSE={test_rmse:.2f}")
ax[1].scatter(y_pred, y_test - y_pred, alpha=0.7)
ax[1].axhline(0, color="r", ls="--")
ax[1].set_xlabel("Predicted strength (MPa)"); ax[1].set_ylabel("Residual (MPa)")
ax[1].set_title("Residuals")
plt.tight_layout(); plt.savefig("rf_test_results.png", dpi=150); plt.show()

# ---------------- Step 7: feature importance ----------------
imp = pd.DataFrame({
    "impurity": final_rf.feature_importances_,
    "permutation": permutation_importance(final_rf, X_test, y_test, n_repeats=30,
                                          random_state=42, n_jobs=-1).importances_mean,
}, index=X.columns).sort_values("permutation", ascending=False)
print(imp.round(3))
imp.plot.barh(figsize=(7, 4.5)); plt.gca().invert_yaxis()
plt.xlabel("Importance"); plt.title("Random Forest feature importance")
plt.tight_layout(); plt.savefig("rf_feature_importance.png", dpi=150); plt.show()

# ---------------- Step 8: robustness ----------------
# (a) 10-fold cross-validation on all 1030 rows (same KFold as the ANN)
kf = KFold(n_splits=10, shuffle=True, random_state=42)
cv = cross_validate(RandomForestRegressor(**best_params, random_state=42, n_jobs=-1),
                    X, y, cv=kf,
                    scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"))
print(f"10-fold CV  R2={cv['test_r2'].mean():.3f}±{cv['test_r2'].std():.3f}  "
      f"RMSE={-cv['test_neg_root_mean_squared_error'].mean():.2f}±{cv['test_neg_root_mean_squared_error'].std():.2f}  "
      f"MAE={-cv['test_neg_mean_absolute_error'].mean():.2f}±{cv['test_neg_mean_absolute_error'].std():.2f}")

# (b) 10 different random seeds on the same final split
seed_r2 = []
for s in range(10):
    m = RandomForestRegressor(**best_params, random_state=s, n_jobs=-1).fit(X_temp, y_temp)
    seed_r2.append(r2_score(y_test, m.predict(X_test)))
print(f"10 seeds    test R2={np.mean(seed_r2):.3f}±{np.std(seed_r2):.3f}")
