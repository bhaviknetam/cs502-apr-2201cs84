# SVR Regression Analysis on California Housing Dataset
---

## 1. Introduction

The California Housing dataset contains information about housing blocks in California. The goal of this analysis is to predict the **median house value** (`target`) using Support Vector Regression (SVR) and visualize how each feature affects the prediction.

**Dataset Features:**

| Feature    | Description                                     |
| ---------- | ----------------------------------------------- |
| MedInc     | Median income of the block group (in \$10,000s) |
| HouseAge   | Median house age in the block group             |
| AveRooms   | Average number of rooms per household           |
| AveBedrms  | Average number of bedrooms per household        |
| Population | Population of the block group                   |
| AveOccup   | Average household occupancy                     |
| Latitude   | Latitude of the block group                     |
| Longitude  | Longitude of the block group                    |
| target     | Median house value in \$100,000s                |

---

## 2. Code and Implementation

### 2.1 Import Libraries and Load Dataset

```python
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Load California Housing dataset
housing = fetch_california_housing()
X = housing.data
y = housing.target
feature_names = housing.feature_names

# Convert to DataFrame for overview
df = pd.DataFrame(X, columns=housing.feature_names)
df['target'] = y
print("First 5 rows of dataset:")
print(df.head())
```

**Output Screenshot:**
![Dataset Head](images/data.jpeg)

---

### 2.2 Split Data and Feature Scaling

```python
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Feature scaling
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).ravel()
```

---

### 2.3 Train SVR Model

```python
# Initialize and train SVR with RBF kernel
svr_model = SVR(kernel='rbf')
svr_model.fit(X_train_scaled, y_train_scaled)

# Make predictions on test set
y_pred_scaled = svr_model.predict(X_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1,1)).ravel()

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.4f}")
print(f"R^2 Score: {r2:.4f}")
```

**Output Screenshot:**
![SVR Metrics](images/metrics.jpeg)

---

### 2.4 Visualize SVR Regression Curve for All Features

```python
plt.figure(figsize=(20, 15))

for idx, feature in enumerate(feature_names):
    # Dense range for the feature
    X_feature_range = np.linspace(X[:, idx].min(), X[:, idx].max(), 500).reshape(-1, 1)
    
    # Fix other features to mean
    X_fixed = np.tile(np.mean(X_train, axis=0), (500, 1))
    X_fixed[:, idx] = X_feature_range.ravel()
    
    # Scale
    X_fixed_scaled = scaler_X.transform(X_fixed)
    
    # Predict
    y_pred_range_scaled = svr_model.predict(X_fixed_scaled)
    y_pred_range = scaler_y.inverse_transform(y_pred_range_scaled.reshape(-1,1))
    
    # Plot
    plt.subplot(3, 3, idx+1)
    plt.scatter(X[:, idx], y, color='blue', alpha=0.3, label='Data')
    plt.plot(X_feature_range, y_pred_range, color='red', linewidth=2, label='SVR Curve')
    plt.xlabel(feature)
    plt.ylabel('Median House Value')
    plt.title(f'SVR vs {feature}')
    plt.legend()

plt.tight_layout()
plt.show()
```

**Output Screenshots:**

![SVR Plots](images/plot.png)
* SVR with RBF kernel is non-linear, so the curve is smooth, not straight.
---

## 3. Analysis and Observations

* **MedInc (Median Income):** Strong positive effect on house prices.
* **HouseAge:** Older houses tend to have slightly lower median value.
* **AveRooms & AveBedrms:** Average rooms and bedrooms show moderate effect.
* **Population & AveOccup:** Less significant effect.
* **Latitude & Longitude:** Geographic location influences prices.

**Conclusion:** SVR captures **non-linear relationships** effectively. The regression curves provide insights into the impact of each feature on median house value.
