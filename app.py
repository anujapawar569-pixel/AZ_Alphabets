from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import json

# -------------------------
# Config
# -------------------------
app = Flask(__name__)
CORS(app)  # allow frontend requests

MODEL_PATH = "model_store/alphabet_model.h5"
os.makedirs("model_store", exist_ok=True)


# -------------------------
# Train Endpoint
# -------------------------
@app.route('/train', methods=['POST'])
def train():
    if 'file' not in request.files:
        return jsonify({"error": "CSV file missing"}), 400

    f = request.files['file']
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({"error": f"Invalid CSV file: {str(e)}"}), 400

    if 'label' not in df.columns:
        return jsonify({"error": "CSV must have a 'label' column"}), 400

    # Features and labels
    y = df['label']
    X = df.drop('label', axis=1) / 255.0  # normalize pixel values

    # Convert labels (A-Z → 0-25)
    if y.dtype == object:
        try:
            y_num = np.array([ord(str(c).upper()) - 65 for c in y])
        except Exception as e:
            return jsonify({"error": f"Failed to convert labels: {str(e)}"}), 400
    else:
        y_num = y.values.astype(int)

    # One-hot encode
    y_cat = to_categorical(y_num, num_classes=26)

    # Train-test split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_num
    )

    # Build neural net
    model = Sequential([
        Dense(128, activation='relu', input_shape=(X.shape[1],)),
        Dense(64, activation='relu'),
        Dense(26, activation='softmax')
    ])

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Train
    model.fit(X_train, y_train, batch_size=64, epochs=10,
              validation_data=(X_val, y_val), verbose=1)

    # Save
    model.save(MODEL_PATH)

    # Return only success message, no accuracy
    return jsonify({
        "message": "Model trained and saved successfully!"
    })


# -------------------------
# Test Endpoint
# -------------------------
@app.route('/test', methods=['POST'])
def test():
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Train the model first"}), 400

    model = load_model(MODEL_PATH)

    if 'file' not in request.files:
        return jsonify({"error": "CSV file missing"}), 400

    f = request.files['file']
    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({"error": f"Invalid CSV file: {str(e)}"}), 400

    if 'label' not in df.columns:
        return jsonify({"error": "CSV must have a 'label' column"}), 400

    X = df.drop('label', axis=1).values / 255.0
    y_true = df['label'].values

    # Convert to numeric
    if y_true.dtype.type is np.str_ or y_true.dtype.type is np.object_:
        y_num = np.array([ord(str(c).upper()) - 65 for c in y_true])
    else:
        y_num = y_true.astype(int)

    y_cat = to_categorical(y_num, num_classes=26)

    loss, acc = model.evaluate(X, y_cat, verbose=0)

    preds = model.predict(X).argmax(axis=1)
    alpha = np.array([chr(i) for i in range(65, 91)])
    pred_letters = [alpha[p] for p in preds]

    return jsonify({
        "loss": float(loss),
        "accuracy": float(acc),
        "predictions": pred_letters
    })


# -------------------------
# Predict Endpoint
# -------------------------
@app.route('/predict', methods=['POST'])
def predict():
    if not os.path.exists(MODEL_PATH):
        return jsonify({"error": "Train the model first"}), 400

    model = load_model(MODEL_PATH)
    alpha = [chr(i) for i in range(65, 91)]  # A-Z

    # Accept JSON either as uploaded file or raw JSON
    if 'file' in request.files:
        f = request.files['file']
        try:
            data = json.load(f)
        except Exception as e:
            return jsonify({"error": f"Failed to read JSON file: {str(e)}"}), 400
    else:
        data = request.get_json()
        if data is None:
            return jsonify({"error": "Request must be JSON or contain a JSON file"}), 400

    if "pixels" not in data:
        return jsonify({"error": "JSON must contain 'pixels'"}), 400

    pixels = data["pixels"]

    try:
        X = np.array(pixels).reshape(1, -1) / 255.0
    except Exception:
        return jsonify({"error": "Pixels must be a flat list of 784 values"}), 400

    preds = model.predict(X)[0]  # get the 1D array
    pred_idx = preds.argmax()
    pred_letter = alpha[pred_idx]

    # Map letters to probabilities
    probabilities_dict = {letter: float(prob) for letter, prob in zip(alpha, preds)}

    return jsonify({
        "prediction": pred_letter,
        "probabilities": probabilities_dict
    })


# -------------------------
# Run Server
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
