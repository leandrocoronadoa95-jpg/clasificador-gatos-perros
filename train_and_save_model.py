# train_and_save_model.py
# Ejecutar UNA SOLA VEZ en Google Colab para generar model.pkl

from google.colab import drive
drive.mount('/content/drive')

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import pickle
from google.colab import files

# ==================== CAMBIA ESTA RUTA SI ES NECESARIO ====================
# Usa la que te funcionó antes (probá una por una hasta que no dé error)
DATASET_PATH = "/content/drive/MyDrive/T3/data1"          # Opción 1
# DATASET_PATH = "/content/drive/MyDrive/t3/data1"         # Opción 2 (más común)
# DATASET_PATH = "/content/drive/MyDrive/data1"            # Opción 3
# =========================================================================

CATEGORIES = ["gatos", "perros"]
IMG_SIZE = 100

print("Buscando dataset en:", DATASET_PATH)

def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    return hist.flatten()

def load_dataset():
    features = []
    labels = []
    for label, category in enumerate(CATEGORIES):
        folder = os.path.join(DATASET_PATH, category)
        print(f"Procesando carpeta: {folder}")
        if not os.path.exists(folder):
            print(f"❌ NO EXISTE la carpeta: {folder}")
            continue
        
        count = 0
        for filename in os.listdir(folder):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(folder, filename)
                feat = extract_features(path)
                if feat is not None:
                    features.append(feat)
                    labels.append(label)
                    count += 1
        print(f"  → {count} imágenes de {category} cargadas")
    
    return np.array(features), np.array(labels)

# ========================== ENTRENAMIENTO ==========================
print("\nCargando y procesando imágenes...")
X, y = load_dataset()

if len(X) == 0:
    raise Exception("No se cargó ninguna imagen. Revisa la ruta del dataset.")

print(f"\nTotal de imágenes cargadas: {len(X)}")
print("Entrenando el modelo SVM...")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SVC(kernel="linear", C=1.0)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"\nModelo entrenado!")
print(f"Precisión en test: {accuracy*100:.2f}%")

# ========================== GUARDAR MODELO ==========================
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n¡model.pkl generado correctamente!")

# ========================== DESCARGAR A TU PC ==========================
files.download("model.pkl")
print("Descarga iniciada... ¡Ya tienes el model.pkl!")