# ==========================================================
# Smart Healthcare Disease Prediction
# Data Preprocessing
# ==========================================================

import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(file_path):
    """
    Load CSV dataset.
    Remove unwanted empty columns.
    """

    df = pd.read_csv(file_path)

    # Remove empty column if present
    if "Unnamed: 133" in df.columns:
        df = df.drop(columns=["Unnamed: 133"])

    return df


def preprocess_data(df):
    """
    Split features and target.
    Encode disease labels.
    """

    if "prognosis" not in df.columns:
        raise ValueError("Dataset must contain 'prognosis' column.")

    # Features
    X = df.drop(columns=["prognosis"])

    # Target
    y = df["prognosis"]

    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    return X, y_encoded, label_encoder


def get_feature_names(df):
    """
    Return list of symptom names.
    """

    return list(df.drop(columns=["prognosis"]).columns)


def get_disease_names(label_encoder):
    """
    Return disease names.
    """

    return list(label_encoder.classes_)


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("SMART HEALTHCARE PREPROCESSING")
    print("=" * 60)

    dataset = load_data("../dataset/Training.csv")

    X, y, encoder = preprocess_data(dataset)

    print("Dataset Loaded Successfully")
    print()

    print("Feature Shape :", X.shape)
    print("Target Shape  :", y.shape)

    print()

    print("Total Symptoms :", len(X.columns))
    print("Total Diseases :", len(encoder.classes_))

    print()

    print("First 10 Symptoms")

    for symptom in X.columns[:10]:
        print("-", symptom)

    print()

    print("Diseases")

    for disease in encoder.classes_:
        print("-", disease)

    print()

    print("Preprocessing Completed Successfully")