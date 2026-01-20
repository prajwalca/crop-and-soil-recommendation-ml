import os
import cv2
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

def load_images_from_folder(folder_path, img_size=(128, 128)):
    X = []
    y = []

    for soil_type in os.listdir(folder_path):
        soil_dir = os.path.join(folder_path, soil_type)
        if not os.path.isdir(soil_dir):
            continue

        for file in os.listdir(soil_dir):
            img_path = os.path.join(soil_dir, file)

            img = cv2.imread(img_path)
            if img is None:
                continue

            img = cv2.resize(img, img_size)
            X.append(img)
            y.append(soil_type)

    return np.array(X), np.array(y)

def extract_color_texture_features(images):
    features = []

    for img in images:
        # Convert to HSV
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Mean & Std of HSV
        mean_hsv = cv2.mean(hsv)[:3]
        std_hsv = np.std(hsv.reshape(-1, 3), axis=0)

        # Texture (Laplacian variance)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        texture = cv2.Laplacian(gray, cv2.CV_64F).var()

        feature_vector = list(mean_hsv) + list(std_hsv) + [texture]
        features.append(feature_vector)

    return np.array(features)

train_path = "/Users/arya/Desktop/crop_knn/data/Soil_Dataset/Train"
test_path = "/Users/arya/Desktop/crop_knn/data/Soil_Dataset/test"

X_train_img, y_train = load_images_from_folder(train_path)
X_test_img, y_test = load_images_from_folder(test_path)

X_train = extract_color_texture_features(X_train_img)
X_test = extract_color_texture_features(X_test_img)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


pca = PCA(n_components=5)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)


def predict_soil(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image not found")

    img = cv2.resize(img, (128, 128))

    # ---- Feature extraction (SAME AS TRAINING) ----
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_hsv = cv2.mean(hsv)[:3]
    std_hsv = np.std(hsv.reshape(-1, 3), axis=0)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    texture = cv2.Laplacian(gray, cv2.CV_64F).var()

    features = np.array(list(mean_hsv) + list(std_hsv) + [texture]).reshape(1, -1)

    # ---- Scaling + PCA (SAME objects) ----
    features = scaler.transform(features)
    features = pca.transform(features)

    prediction = knn.predict(features)
    return prediction[0]

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

# print("Accuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))

# test_image = "/Users/arya/Desktop/crop_knn/sample/soil4.jpg"
# predicted_soil = predict_soil(test_image)
# print("Predicted Soil Type:", predicted_soil)

joblib.dump(knn, "models/soil_knn.pkl")
joblib.dump(scaler, "models/soil_scaler.pkl")
joblib.dump(pca, "models/soil_pca.pkl")