# train_model.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, PowerTransformer
import pickle

# Load your data
df = pd.read_csv("customer.csv")  # Replace with your CSV file

# Separate numeric and categorical columns
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = df.select_dtypes(include=['object']).columns

# Correct skewness for numeric columns
skewed_cols = df[numeric_cols].skew()[abs(df[numeric_cols].skew()) > 0.5].index
for col in skewed_cols:
    if (df[col] > 0).all():
        df[col] = np.log1p(df[col])
    else:
        pt = PowerTransformer(method='yeo-johnson')
        df[col] = pt.fit_transform(df[[col]])

# Encode categorical columns
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le  # Save encoders for later use

# Features and target
features = ['MonthlyCharges', 'tenure', 'SeniorCitizen', 'Contract']  # Update as needed
target = 'Churn'

X = df[features]
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Save model and encoders using pickle
with open("random_forest_model.pkl", "wb") as f:
    pickle.dump(rf, f)

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(le_dict, f)

print("Model and encoders saved successfully using pickle.")
