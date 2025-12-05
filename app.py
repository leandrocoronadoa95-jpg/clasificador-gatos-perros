# app.py
from flask import Flask, render_template, request, flash
import os
import cv2
import numpy as np
import pickle
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "supersecretkey"
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Cargar el modelo entrenado
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

IMG_SIZE = 100
CATEGORIES = ["Gato", "Perro"]

def extract_features(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    return hist.flatten()

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    img_path = None
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No se seleccionó ninguna imagen')
            return render_template('index.html')
        
        file = request.files['file']
        if file.filename == '':
            flash('No se seleccionó ninguna imagen')
            return render_template('index.html')
        
        if file and (file.filename.lower().endswith(('.png', '.jpg', '.jpeg'))):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            features = extract_features(filepath)
            pred = model.predict([features])[0]
            prediction = CATEGORIES[pred]
            img_path = filepath.replace('static/', '')  # para mostrar en HTML
            
    return render_template('index.html', prediction=prediction, img_path=img_path)

if __name__ == '__main__':
    app.run(debug=True)