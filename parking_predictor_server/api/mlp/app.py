from flask import Flask, request, jsonify
from flask_cors import CORS
from mlp import MLP
import torch
import numpy as np
import pandas as pd
import joblib
import os

app = Flask(__name__)
CORS(app)

current_dir = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(current_dir, "parking_model.pt")
PREPROCESS_PATH = os.path.join(current_dir, "parking_preprocess.pkl")

# Load preprocessors
preprocess = joblib.load(PREPROCESS_PATH)
scaler = preprocess["scaler"]
label_encoders = preprocess["label_encoders"]
categorical_features = preprocess["categorical_features"]
numerical_features = preprocess["numerical_features"]

# Load model
checkpoint = torch.load(MODEL_PATH, map_location="cpu")

model = MLP(
    num_numerical=checkpoint["num_numerical"],
    cat_cardinalities=checkpoint["cat_cardinalities"],
    embed_dim=checkpoint["embed_dim"]
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        df = pd.DataFrame([data])

        X_cat = torch.tensor(
            np.column_stack([
                label_encoders[col].transform(df[col].astype(str))
                for col in categorical_features
            ]),
            dtype=torch.long
        )

        X_num = torch.tensor(
            scaler.transform(df[numerical_features]),
            dtype=torch.float32
        )

        with torch.no_grad():
            pred_log = model(X_num, X_cat)
            prediction = torch.expm1(pred_log).item()

        return jsonify({"available_parking_spaces": prediction})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
