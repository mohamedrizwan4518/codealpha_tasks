# ============================================
# CodeAlpha – Machine Learning Internship
# Task 4: Disease Prediction from Medical Data
# ============================================

# STEP 1: Import Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# STEP 2: Load Dataset
data = pd.read_csv("dataset.csv")

print("First 5 rows of the dataset:")
print(data.head())

# STEP 3: Dataset Information
print("\nDataset Info:")
print(data.info())

print("\nDataset Description:")
print(data.describe())

# STEP 4: Handle Missing Values (if any)
data.fillna(data.mean(), inplace=True)

# STEP 5: Separate Features and Target
X = data.drop("target", axis=1)
y = data["target"]

print("\nFeatures (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

# STEP 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain-test split completed!")

# STEP 7: Train the Model (Logistic Regression)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model training completed!")

# STEP 8: Make Predictions
y_pred = model.predict(X_test)

# STEP 9: Model Evaluation
print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# STEP 10: Test with New Sample Data
# Format: [age, blood_pressure, cholesterol, heart_rate]
sample_data = [[50, 140, 230, 85]]
prediction = model.predict(sample_data)

print("\nNew Sample Prediction:")
if prediction[0] == 1:
    print("Result: Disease Detected")
else:
    print("Result: No Disease Detected")
