# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app)

MODEL_PATH = "trained_ecg_model.pkl"

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found!")

model = joblib.load(MODEL_PATH)
EXPECTED_FEATURES = model.n_features_in_
print(f"Model loaded. Expected features = {EXPECTED_FEATURES}")


def make_window(df, window_size=140):
    """Take last 140 Kalman values and create a window."""
    kalman_values = df["kalman_output"].values

    if len(kalman_values) < window_size:
        raise ValueError("Not enough data: need at least 140 Kalman values")

    window = kalman_values[-window_size:]
    return np.array(window).reshape(1, -1)


# ============================
# HOME PAGE UI
# ============================
@app.route("/")
def home():
    return """
    <html>
    <head>
        <title>Portable Heartbeat Monitor</title>
        <style>
            body {
                font-family: 'Segoe UI', Arial;
                background: linear-gradient(to bottom right, #e8f5e9, #c8e6c9);
                text-align: center;
                padding-top: 100px;
            }
            .card {
                width: 450px;
                margin: auto;
                background: white;
                padding: 30px;
                border-radius: 20px;
                box-shadow: 0px 8px 25px rgba(0,0,0,0.15);
            }
            h1 {
                color: #2e7d32;
                font-size: 28px;
                margin-bottom: 10px;
            }
            p {
                color: #555;
                font-size: 18px;
            }
            button {
                padding: 12px 30px;
                background: #43a047;
                color: white;
                border: none;
                border-radius: 12px;
                font-size: 18px;
                cursor: pointer;
                transition: 0.3s;
            }
            button:hover {
                background: #2e7d32;
                transform: scale(1.05);
            }
            .heart-icon {
                font-size: 60px;
                color: #e53935;
                margin-bottom: 10px;
            }
        </style>
    </head>
    <body>
        <div class="card">
            <div class="heart-icon">❤️</div>
            <h1>Portable Heartbeat Detection</h1>
            <p>Analyze your latest heartbeat signal using Kalman-filtered ECG data.</p>
            <form action="/predict" method="post">
                <button>Check Heartbeat</button>
            </form>
        </div>
    </body>
    </html>
    """


# ============================
# PREDICTION PAGE UI
# ============================
@app.route("/predict", methods=["POST"])
def predict():
    csv_path = "kalman.csv"

    if not os.path.exists(csv_path):
        return """
        <h1 style='color:red; text-align:center;'>❌ kalman.csv not found!</h1>
        <p style='text-align:center;'>Start kalman.py first.</p>
        """

    try:
        df = pd.read_csv(csv_path)

        if "kalman_output" not in df.columns:
            return """
            <h1 style='color:red; text-align:center;'>❌ kalman_output column missing!</h1>
            """

        # Create window for model
        window = make_window(df, EXPECTED_FEATURES)

        # Predict
        pred = model.predict(window)[0]

        # Interpret
        if pred == 0:
            status = "NORMAL ❤️"
            color = "green"
        else:
            status = "ABNORMAL ⚠️"
            color = "red"

        return f"""
        <html>
        <head>
            <title>ECG Result</title>
            <style>
                body {{
                    font-family: 'Segoe UI', Arial;
                    background: #f2f2f2;
                    text-align: center;
                    padding-top: 100px;
                }}
                .result-card {{
                    width: 450px;
                    margin: auto;
                    background: white;
                    padding: 30px;
                    border-radius: 20px;
                    box-shadow: 0px 8px 25px rgba(0,0,0,0.15);
                }}
                .status {{
                    font-size: 32px;
                    color: {color};
                    font-weight: bold;
                }}
                a {{
                    font-size: 18px;
                    text-decoration: none;
                    color: #1565c0;
                }}
            </style>
        </head>
        <body>
            <div class="result-card">
                <h2>ECG Prediction Result</h2>
                <p class="status">{status}</p>
                <br>
                <a href="/">⬅ Back to Home</a>
            </div>
        </body>
        </html>
        """

    except Exception as e:
        return f"""
        <h1 style='color:red; text-align:center;'>❌ Error!</h1>
        <p style='text-align:center;'>{str(e)}</p>
        """


# ============================
# RUN SERVER
# ============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
