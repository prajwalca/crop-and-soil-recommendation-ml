import pandas as pd 
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os

file_path = os.path.join(os.path.dirname(__file__), 'Crop_recommendation.csv')

crop=pd.read_csv('/Users/arya/Desktop/crop_knn/data/Crop_recommendation.csv')

X=crop.drop('label',axis=1)
y=crop['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

knn = KNeighborsClassifier(n_neighbors=15)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

joblib.dump(knn, "models/crop_model.pkl")
# print("Accuracy:", accuracy_score(y_test, y_pred))