import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["MedHouseVal"] = data.target

df = df.drop_duplicates()

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df.drop("MedHouseVal", axis=1))
df_scaled = pd.DataFrame(scaled_features, columns=data.feature_names)
df_scaled["MedHouseVal"] = df["MedHouseVal"]

X = df_scaled.drop("MedHouseVal", axis=1)
y = df_scaled["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

plt.figure(figsize=(10,5))
sns.histplot(df["MedHouseVal"], kde=True)
plt.savefig("eda_price_distribution.png")

plt.figure(figsize=(10,5))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.savefig("eda_heatmap.png")

df_scaled["RoomsPerHousehold"] = df["AveRooms"] 

X = df_scaled.drop("MedHouseVal", axis=1)
y = df_scaled["MedHouseVal"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# After model.fit(X_train, y_train)
print("len(X_train.columns) =", len(X_train.columns))
print("len(model.coef_)", len(model.coef_))

importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_
})

importance = importance.sort_values(by="Coefficient", ascending=False)
print(importance)

import matplotlib.pyplot as plt  


plt.figure(figsize=(10, 6))
plt.bar(importance["Feature"], importance["Coefficient"])
plt.xticks(rotation=45)
plt.xlabel("Feature")
plt.ylabel("Coefficient")
plt.title("Feature Importance (Linear Regression Coefficients)")
plt.tight_layout()
plt.savefig("feature_importance.png") 
plt.show()

