import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    r2_score
)

# =====================================================
# LOAD DATASET
# =====================================================

housing = fetch_california_housing()

X = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

y = housing.target

print("Dataset Shape:", X.shape)

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape:", X_test.shape)

# =====================================================
# BASELINE MODEL
# =====================================================

baseline_model = DecisionTreeRegressor(
    random_state=42
)

baseline_model.fit(X_train, y_train)

baseline_pred = baseline_model.predict(X_test)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_pred
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_pred
)

print("\n========== BASELINE MODEL ==========")
print("RMSE:", baseline_rmse)
print("R2 Score:", baseline_r2)

# =====================================================
# CROSS VALIDATION
# =====================================================

cv_scores = cross_val_score(
    baseline_model,
    X,
    y,
    cv=5,
    scoring='r2'
)

print("\n========== CROSS VALIDATION ==========")
print("CV Scores:", cv_scores)
print("Average CV Score:", cv_scores.mean())

# =====================================================
# HYPERPARAMETER TUNING
# =====================================================

param_grid = {
    'max_depth': [3, 5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\n========== GRID SEARCH ==========")
print("Best Parameters:")
print(grid_search.best_params_)

print("\nBest CV Score:")
print(grid_search.best_score_)

# =====================================================
# BEST MODEL
# =====================================================

best_model = grid_search.best_estimator_

best_predictions = best_model.predict(X_test)

best_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        best_predictions
    )
)

best_r2 = r2_score(
    y_test,
    best_predictions
)

print("\n========== TUNED MODEL ==========")
print("RMSE:", best_rmse)
print("R2 Score:", best_r2)

# =====================================================
# RANDOM FOREST COMPARISON
# =====================================================

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        rf_pred
    )
)

rf_r2 = r2_score(
    y_test,
    rf_pred
)

print("\n========== RANDOM FOREST ==========")
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

# =====================================================
# VISUALIZATION
# =====================================================

plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.5
)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")

plt.show()

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance)

# =====================================================
# SAVE MODEL
# =====================================================

import joblib

joblib.dump(
    best_model,
    "best_house_price_model.pkl"
)

print("\nModel Saved Successfully!")