# ==========================================================
# Smart Healthcare Disease Prediction
# Prediction Script
# ==========================================================

import joblib
import pandas as pd

# ==========================================================
# Load Model
# ==========================================================

model = joblib.load("../models/disease_prediction_model.pkl")
label_encoder = joblib.load("../models/label_encoder.pkl")
feature_names = joblib.load("../models/feature_names.pkl")

# ==========================================================
# Display Available Symptoms
# ==========================================================

print("=" * 80)
print("SMART HEALTHCARE DISEASE PREDICTION")
print("=" * 80)

print("\nAvailable Symptoms:\n")

for symptom in feature_names:
    print("-", symptom)

print("\nEnter symptoms one by one.")
print("Type 'done' when finished.\n")

# ==========================================================
# Take User Input
# ==========================================================

selected_symptoms = []

while True:

    symptom = input("Enter Symptom : ").strip()

    if symptom.lower() == "done":
        break

    if symptom in feature_names:

        if symptom not in selected_symptoms:
            selected_symptoms.append(symptom)

    else:
        print("Invalid Symptom!")

# ==========================================================
# Validation
# ==========================================================

if len(selected_symptoms) < 3:

    print("\nPlease enter at least 3 symptoms.")
    exit()

# ==========================================================
# Create Input Data
# ==========================================================

input_data = {symptom: 0 for symptom in feature_names}

for symptom in selected_symptoms:
    input_data[symptom] = 1

input_df = pd.DataFrame([input_data])

# ==========================================================
# Prediction
# ==========================================================

prediction = model.predict(input_df)

predicted_disease = label_encoder.inverse_transform(prediction)

probabilities = model.predict_proba(input_df)[0]

top3 = probabilities.argsort()[-3:][::-1]

# ==========================================================
# Output
# ==========================================================

print("\n" + "=" * 80)

print("Predicted Disease :", predicted_disease[0])

print("=" * 80)

print("\nTop 3 Predictions\n")

for index in top3:

    print(
        f"{label_encoder.classes_[index]} : {probabilities[index]*100:.2f}%"
    )

print("\nSelected Symptoms")

for symptom in selected_symptoms:
    print("-", symptom)

print("\nPrediction Completed Successfully.")