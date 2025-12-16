import sys
import json
import torch
import torch.nn as nn
import joblib
import numpy as np
import pandas as pd
import os

# Get the directory where predict.py is located
current_dir = os.path.dirname(os.path.abspath(__file__))

# MLP class definition (must match your training code)
class MLP(nn.Module):
    def __init__(self, num_numerical, cat_cardinalities, embed_dim=8):
        super(MLP, self).__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, embed_dim)
            for cardinality in cat_cardinalities
        ])
        mlp_input_dim = num_numerical + embed_dim * len(cat_cardinalities)
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(),
            nn.Linear(32, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x_num, x_cat):
        embedded = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        embedded = torch.cat(embedded, dim=1)
        x = torch.cat([x_num, embedded], dim=1)
        return self.mlp(x)

# Load model and preprocessors
MODEL_PATH = os.path.join(current_dir, 'parking_model.pt')
PREPROCESS_PATH = os.path.join(current_dir, 'parking_preprocess.pkl')

try:
    preprocess = joblib.load(PREPROCESS_PATH)
    scaler = preprocess["scaler"]
    label_encoders = preprocess["label_encoders"]
    categorical_features = preprocess["categorical_features"]
    numerical_features = preprocess["numerical_features"]

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = MLP(
        num_numerical=checkpoint["num_numerical"],
        cat_cardinalities=checkpoint["cat_cardinalities"],
        embed_dim=checkpoint["embed_dim"]
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
except Exception as e:
    print(json.dumps({"error": f"Failed to load model: {str(e)}"}))
    sys.exit(1)

# Get input from command line
try:
    input_data = json.loads(sys.argv[1])
    
    # Convert to DataFrame
    df = pd.DataFrame([input_data])

    # Encode categorical features
    X_cat = []
    for col in categorical_features:
        val = df[col].astype(str)
        X_cat.append(label_encoders[col].transform(val))
    X_cat = torch.tensor(np.column_stack(X_cat), dtype=torch.long)

    # Scale numerical features
    X_num = scaler.transform(df[numerical_features])
    X_num = torch.tensor(X_num, dtype=torch.float32)

    # Predict
    with torch.no_grad():
        pred_log = model(X_num, X_cat)
        prediction = torch.expm1(pred_log).item()

    # Output JSON result
    print(json.dumps({"available_parking_spaces": prediction}))
    
except Exception as e:
    print(json.dumps({"error": f"Prediction failed: {str(e)}"}))
    sys.exit(1)