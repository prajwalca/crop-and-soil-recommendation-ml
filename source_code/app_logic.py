import cv2
import numpy as np
import joblib
import pandas as pd
from source_code.soil_crop_mapper import soil_crop_map


# -----------------------------
# LOAD SAVED MODELS
# -----------------------------
soil_model = joblib.load("models/soil_knn.pkl")
soil_scaler = joblib.load("models/soil_scaler.pkl")
soil_pca = joblib.load("models/soil_pca.pkl")

crop_model = joblib.load("models/crop_model.pkl")


# -----------------------------
# SOIL PREDICTION
# -----------------------------
def predict_soil(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Soil image not found")

    img = cv2.resize(img, (128, 128))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_hsv = cv2.mean(hsv)[:3]
    std_hsv = np.std(hsv.reshape(-1, 3), axis=0)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    texture = cv2.Laplacian(gray, cv2.CV_64F).var()

    features = np.array(
        list(mean_hsv) + list(std_hsv) + [texture]
    ).reshape(1, -1)

    features = soil_scaler.transform(features)
    features = soil_pca.transform(features)

    return soil_model.predict(features)[0]


# -----------------------------
# CROP PREDICTION
# -----------------------------
def predict_crop(N, P, K, temperature, humidity, ph, rainfall,k=5):
    input_data = pd.DataFrame(
    [[N, P, K, temperature, humidity, ph, rainfall]],
    columns=["N","P","K","temperature","humidity","ph","rainfall"]
    )

    probs = crop_model.predict_proba(input_data)[0]
    classes = crop_model.classes_

    top_indices = np.argsort(probs)[::-1][:k]

    top_crops = [
        {"crop": classes[i], "probability": float(probs[i])}
        for i in top_indices if probs[i] > 0
    ]

    return top_crops


# -----------------------------
# FINAL DECISION LOGIC
# -----------------------------
def recommend_crop(image_path, N, P, K, temperature, humidity, ph, rainfall):
    soil_type = predict_soil(image_path)
    ml_crop = predict_crop(N, P, K, temperature, humidity, ph, rainfall,k=5)

    suitable_crops = soil_crop_map.get(soil_type, [])

    for item in ml_crop:
        if item["crop"] in suitable_crops:
            return {
                "soil_type": soil_type,
                "final_recommended_crop": item["crop"],
                "confidence": item["probability"],
                "reason": "Crop suitable for both soil and climate",
                "ml_top_predictions": ml_crop
            }

    return {
        "soil_type": soil_type,
        "final_recommended_crop": suitable_crops[0],
        "reason": "No ML crop matched soil, fallback used",
        "ml_top_predictions": ml_crop
    }


# -----------------------------
# TEST RUN
# -----------------------------
if __name__ == "__main__":
    result = recommend_crop(
        image_path="sample/soil4.jpg",
        N=90,
        P=42,
        K=43,
        temperature=20.8,
        humidity=82.0,
        ph=6.5,
        rainfall=202.9
    )

    print("\n--- FINAL RECOMMENDATION ---")
    for k, v in result.items():
        print(f"{k}: {v}")
