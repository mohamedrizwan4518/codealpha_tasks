# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv("dataset.csv")
print("First 5 rows of the dataset:")
print(data.head())

# Dataset information
print("\nDataset Info:")
print(data.info())

print("\nDataset Description:")
print(data.describe())

# Handle missing values
data.fillna(data.mean(), inplace=True)

# Separate features and target
X = data.drop("creditworthy", axis=1)
y = data["creditworthy"]

print("\nFeatures (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

# STEP 6: Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTrain-Test split done!")

# STEP 7: Train the Model (Logistic Regression)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model training completed!")

# STEP 8: Make Predictions
y_pred = model.predict(X_test)

# STEP 9: Model Evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("\nAccuracy:", accuracy_score(y_test, y_pred))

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
sample_data = [[45000, 35, 12000, 5, 10]]
prediction = model.predict(sample_data)

print("\nNew Sample Prediction:")
if prediction[0] == 1:
    print("Result: Creditworthy")
else:
    print("Result: Not Creditworthy")
