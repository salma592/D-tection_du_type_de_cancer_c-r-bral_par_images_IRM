import os
import cv2
import numpy as np
import hashlib
from collections import Counter
import joblib
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

def is_duplicate(img, seen_hashes):
    img_hash = hashlib.md5(img.tobytes()).hexdigest()
    if img_hash in seen_hashes:
        return True
    seen_hashes.add(img_hash)
    return False

def load_images(data_dir, img_size=(128, 128)):
    data = []
    labels = []
    categories = ['glioma', 'meningioma', 'notumor', 'pituitary']
    seen_hashes = set()
    for i, category in enumerate(categories):
        path = os.path.join(data_dir, category)
        if not os.path.exists(path):
            continue
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img = cv2.imread(img_path)
                if img is None: continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(img, img_size)
                img = img / 255.0
                if is_duplicate(img, seen_hashes): continue
                data.append(img)
                labels.append(i)
            except: continue
    return np.array(data), np.array(labels)

def balance_data(X, y):
    counts = Counter(y)
    min_count = min(counts.values())
    X_bal, y_bal = [], []
    for cls in range(len(counts)):
        idx = np.where(y == cls)[0]
        if len(idx) > min_count:
            idx = np.random.choice(idx, min_count, replace=False)
        X_bal.extend(X[idx])
        y_bal.extend([cls] * len(idx))
    return np.array(X_bal), np.array(y_bal)

print("Chargement des images d'entraînement sur 100% du jeu de données...")
X, y = load_images("Training")
X, y = balance_data(X, y)

print("Entraînement de l'ACP (PCA)...")
X_flat = X.reshape(len(X), -1)
pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_flat)
joblib.dump(pca, "pca_transformer.pkl")

print("Entraînement du modèle PCA (SVM RBF, C=10)...")
svm_pca = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
svm_pca.fit(X_pca, y)
joblib.dump(svm_pca, "best_model_pca.pkl")

print("Préparation des données pour CNN...")
def prepare(X_input):
    X_input = X_input.astype("float32")
    if X_input.max() <= 1.0:
        X_input = X_input * 255.0
    return np.repeat(X_input[..., np.newaxis], 3, axis=-1)

X_cnn = prepare(X)
X_cnn = preprocess_input(X_cnn)

print("Extraction des features VGG16 (celà peut prendre quelques secondes/minutes)...")
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(128,128,3))

feature_extractor = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D()
])
X_features = feature_extractor.predict(X_cnn)

print("Entraînement du modèle CNN (SVM RBF, C=10)...")
svm_cnn = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
svm_cnn.fit(X_features, y)
joblib.dump(svm_cnn, "best_model_cnn.pkl")

print("Succès ! Modèles sauvegardés : pca_transformer.pkl, best_model_pca.pkl, best_model_cnn.pkl")
