import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = '../data/Project4_Ag_Prediction of Agriculture Crop Production In India/produce.csv'

df = pd.read_csv(DATA_PATH)
print("=== Data Load Complete ===")
print("Shape:", df.shape)
print(df.head())

year_cols = [c for c in df.columns if c.strip().startswith('3-')]

df_long = df.melt(
    id_vars=['Particulars', 'Frequency', 'Unit'],
    value_vars=year_cols,
    var_name='Year',
    value_name='Production'
)

df_long['Year'] = df_long['Year'].str.extract(r'(\d{4})').astype(int)
df_long['Production'] = pd.to_numeric(df_long['Production'], errors='coerce')

print("\n=== After Reshape ===")
print("Shape:", df_long.shape)

df_long = df_long.dropna(subset=['Production'])
print("After cleaning shape:", df_long.shape)

plt.figure(figsize=(12, 5))
df_long.groupby('Year')['Production'].sum().plot(kind='line', marker='o', color='green')
plt.title('Total Production Year-wise')
plt.xlabel('Year')
plt.ylabel('Production')
plt.tight_layout()
plt.savefig('../data/yearwise_production.png')
print("Graph 1 saved!")

plt.figure(figsize=(12, 5))
top10 = df_long.groupby('Particulars')['Production'].sum().sort_values(ascending=False).head(10)
top10.plot(kind='bar', color='orange')
plt.title('Top 10 Crops by Total Production')
plt.tight_layout()
plt.savefig('../data/top10_crops.png')
print("Graph 2 saved!")

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df_long['Crop_encoded'] = le.fit_transform(df_long['Particulars'])

X = df_long[['Crop_encoded', 'Year']]
y = df_long['Production']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining: {X_train.shape}, Testing: {X_test.shape}")

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("=== Model Training Done ===")

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== Model Results ===")
print(f"Mean Absolute Error : {mae:.2f}")
print(f"R2 Score            : {r2:.2f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.xlabel('Actual Production')
plt.ylabel('Predicted Production')
plt.title('Actual vs Predicted Production')
plt.tight_layout()
plt.savefig('../data/actual_vs_predicted.png')
print("Graph 3 saved!")

print("\n=== PROJECT COMPLETE ===")