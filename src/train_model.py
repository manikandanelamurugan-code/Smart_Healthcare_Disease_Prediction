# ==========================================================
# Smart Healthcare Disease Prediction
# Train and Compare Machine Learning Models
# ==========================================================

import os
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocess import load_data, preprocess_data

# ==========================================================
# Load Training Data
# ==========================================================

train_df = load_data("../dataset/Training.csv")

X_train, y_train, label_encoder = preprocess_data(train_df)

# ==========================================================
# Load Testing Data
# ==========================================================

test_df = load_data("../dataset/Testing.csv")

X_test = test_df.drop(columns=["prognosis"])

y_test = label_encoder.transform(test_df["prognosis"])

# ==========================================================
# Models
# ==========================================================

models = {

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

    "KNN":
        KNeighborsClassifier(
            n_neighbors=5
        )
}

results = []

print("="*80)
print("SMART HEALTHCARE DISEASE PREDICTION")
print("="*80)

for name, model in models.items():

    print("\nTraining :", name)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    error = 1 - accuracy

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append([
        name,
        accuracy,
        error,
        precision,
        recall,
        f1,
        model
    ])

    print(f"Accuracy   : {accuracy*100:.2f}%")
    print(f"Error Rate : {error*100:.2f}%")
    print(f"Precision  : {precision*100:.2f}%")
    print(f"Recall     : {recall*100:.2f}%")
    print(f"F1 Score   : {f1*100:.2f}%")

# ==========================================================
# Comparison
# ==========================================================

print("\n")
print("="*80)
print("MODEL COMPARISON")
print("="*80)

print("{:<18}{:<12}{:<12}{:<12}".format(
    "Algorithm",
    "Accuracy",
    "Error",
    "F1 Score"
))

print("-"*80)

for row in results:

    print("{:<18}{:<12}{:<12}{:<12}".format(
        row[0],
        f"{row[1]*100:.2f}%",
        f"{row[2]*100:.2f}%",
        f"{row[5]*100:.2f}%"
    ))

# ==========================================================
# Save Random Forest Model
# ==========================================================

best_model = None

for row in results:

    if row[0] == "Random Forest":
        best_model = row[6]
        break

os.makedirs("../models", exist_ok=True)

joblib.dump(
    best_model,
    "../models/disease_prediction_model.pkl"
)

joblib.dump(
    label_encoder,
    "../models/label_encoder.pkl"
)

joblib.dump(
    list(X_train.columns),
    "../models/feature_names.pkl"
)

print("\n")
print("="*80)
print("FILES SAVED")
print("="*80)

print("Model          : disease_prediction_model.pkl")
print("Label Encoder  : label_encoder.pkl")
print("Feature Names  : feature_names.pkl")

print("\nTraining Completed Successfully.")