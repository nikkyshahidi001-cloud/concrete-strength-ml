import pandas as pd
import numpy as np
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_excel("Concrete_Data.xls")

df.columns = ["cement", "slag", "fly_ash", "water", "superplasticizer",
              "coarse_agg", "fine_agg", "age", "strength"]

print(df.shape)
print(df.head())
print(df.describe().round(2))
print(df.isnull().sum())
print(df.duplicated().sum()) 

import matplotlib.pyplot as plt
import seaborn as sns

#df = df.drop_duplicates().reset_index(drop=True)   # optional: remove 25 duplicate rows
print(df.shape)

corr = df.corr()
print(corr["strength"].sort_values(ascending=False).round(2))

plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()

df.hist(bins=30, figsize=(12, 9))
plt.tight_layout()
plt.savefig("histograms.png", dpi=300)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(df["cement"], df["strength"], s=10, alpha=0.5)
axes[0].set_xlabel("Cement (kg/m³)")
axes[0].set_ylabel("Strength (MPa)")
axes[1].scatter(df["age"], df["strength"], s=10, alpha=0.5)
axes[1].set_xlabel("Age (days)")
axes[1].set_ylabel("Strength (MPa)")
plt.tight_layout()
plt.savefig("scatter_cement_age.png", dpi=300)
plt.show()

from sklearn.model_selection import train_test_split

X = df.drop(columns="strength")
y = df["strength"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=155, random_state=42)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=155, random_state=42)

print(X_train.shape, X_val.shape, X_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

print(X_train_s.mean(axis=0).round(2))
print(X_train_s.std(axis=0).round(2))
print(X_val_s.mean(axis=0).round(2))

from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor

mlp = MLPRegressor(hidden_layer_sizes=(8,),
                   activation="relu",
                   solver="adam",
                   learning_rate_init=0.001,
                   max_iter=2000,
                   random_state=42)

ann = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())

ann.fit(X_train_s, y_train)

print("Iterations:", ann.regressor_.n_iter_)
print("Train R2:", round(ann.score(X_train_s, y_train), 3))
print("Val   R2:", round(ann.score(X_val_s, y_val), 3))

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def evaluate(model, X, y, name):
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    print(f"{name:6s} | R2 = {r2:.3f} | RMSE = {rmse:.2f} MPa | MAE = {mae:.2f} MPa")
    return r2, rmse, mae

evaluate(ann, X_train_s, y_train, "Train")
evaluate(ann, X_val_s, y_val, "Val")

param_grid = {
    "hidden_layer_sizes": [(8,), (16,), (32,), (64,), (32, 16), (64, 32), (64, 64)],
    "alpha": [0.0001, 0.001, 0.01],
    "learning_rate_init": [0.001, 0.01],
}

results = []

for hls in param_grid["hidden_layer_sizes"]:
    for alpha in param_grid["alpha"]:
        for lr in param_grid["learning_rate_init"]:
            mlp = MLPRegressor(hidden_layer_sizes=hls, activation="relu", solver="adam",
                               alpha=alpha, learning_rate_init=lr,
                               max_iter=2000, random_state=42)
            model = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
            model.fit(X_train_s, y_train)
            y_val_pred = model.predict(X_val_s)
            results.append({
                "hidden_layers": str(hls),
                "alpha": alpha,
                "lr": lr,
                "train_R2": model.score(X_train_s, y_train),
                "val_R2": r2_score(y_val, y_val_pred),
                "val_RMSE": np.sqrt(mean_squared_error(y_val, y_val_pred)),
            })

results_df = pd.DataFrame(results).sort_values("val_RMSE")
print(results_df.head(10).round(4).to_string(index=False))
results_df.to_csv("ann_tuning_results.csv", index=False)

best = results_df.iloc[0]
print("\nBest settings:", best["hidden_layers"], "alpha =", best["alpha"], "lr =", best["lr"])

best_hls = (64, 64)
best_alpha = 0.001
best_lr = 0.001

final_scaler = StandardScaler()
X_temp_f = final_scaler.fit_transform(X_temp)
X_test_f = final_scaler.transform(X_test)

final_mlp = MLPRegressor(hidden_layer_sizes=best_hls, activation="relu", solver="adam",
                         alpha=best_alpha, learning_rate_init=best_lr,
                         max_iter=2000, random_state=42)
final_ann = TransformedTargetRegressor(regressor=final_mlp, transformer=StandardScaler())
final_ann.fit(X_temp_f, y_temp)

evaluate(final_ann, X_temp_f, y_temp, "Train+Val")
test_r2, test_rmse, test_mae = evaluate(final_ann, X_test_f, y_test, "Test")

y_test_pred = final_ann.predict(X_test_f)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(y_test, y_test_pred, s=15, alpha=0.7)
lims = [0, 90]
axes[0].plot(lims, lims, "r--", label="Perfect prediction")
axes[0].set_xlim(lims)
axes[0].set_ylim(lims)
axes[0].set_xlabel("Actual strength (MPa)")
axes[0].set_ylabel("Predicted strength (MPa)")
axes[0].set_title(f"ANN on test set (R² = {test_r2:.3f})")
axes[0].legend()

residuals = y_test - y_test_pred
axes[1].scatter(y_test_pred, residuals, s=15, alpha=0.7)
axes[1].axhline(0, color="r", linestyle="--")
axes[1].set_xlabel("Predicted strength (MPa)")
axes[1].set_ylabel("Residual (actual - predicted, MPa)")
axes[1].set_title("Residuals on test set")

plt.tight_layout()
plt.savefig("ann_test_results.png", dpi=300)
plt.show()

from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_validate

cv_model = Pipeline([
    ("scaler", StandardScaler()),
    ("ann", TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=best_hls, activation="relu", solver="adam",
                               alpha=best_alpha, learning_rate_init=best_lr,
                               max_iter=2000, random_state=42),
        transformer=StandardScaler())),
])

kfold = KFold(n_splits=10, shuffle=True, random_state=42)
cv = cross_validate(cv_model, X, y, cv=kfold,
                    scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"))

cv_r2 = cv["test_r2"]
cv_rmse = -cv["test_neg_root_mean_squared_error"]
cv_mae = -cv["test_neg_mean_absolute_error"]

print("R2 per fold:", cv_r2.round(3))
print(f"10-fold CV | R2 = {cv_r2.mean():.3f} ± {cv_r2.std():.3f} | "
      f"RMSE = {cv_rmse.mean():.2f} ± {cv_rmse.std():.2f} MPa | "
      f"MAE = {cv_mae.mean():.2f} ± {cv_mae.std():.2f} MPa")

seed_r2 = []
for seed in range(10):
    mlp = MLPRegressor(hidden_layer_sizes=best_hls, activation="relu", solver="adam",
                       alpha=best_alpha, learning_rate_init=best_lr,
                       max_iter=2000, random_state=seed)
    model = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
    model.fit(X_temp_f, y_temp)
    seed_r2.append(r2_score(y_test, model.predict(X_test_f)))

seed_r2 = np.array(seed_r2)
print("Test R2 per seed:", seed_r2.round(3))
print(f"Seeds | Test R2 = {seed_r2.mean():.3f} ± {seed_r2.std():.3f}")
from sklearn.inspection import permutation_importance

imp = permutation_importance(final_ann, X_test_f, y_test, n_repeats=30,
                             random_state=42, n_jobs=-1)
print(pd.Series(imp.importances_mean, index=X.columns)
      .sort_values(ascending=False).round(3))