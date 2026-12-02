"""SentimentScope - Flask app (Vercel serverless entry point).
Two models score every text: logistic regression (scikit-learn object)
and an MLP neural network shipped as float32 weights with a NumPy
forward pass (identical outputs to the trained MLPClassifier -
see training_log.txt)."""
import os
import joblib
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLE = joblib.load(os.path.join(BASE, "model", "model.pkl"))
VEC = BUNDLE["vectorizer"]
LOGREG = BUNDLE["logreg"]
W = BUNDLE["mlp_weights"]["W"]
B = BUNDLE["mlp_weights"]["b"]

app = Flask(__name__)


def mlp_positive_prob(x_dense_f32):
    h = x_dense_f32
    for Wi, bi in zip(W[:-1], B[:-1]):
        h = np.maximum(h @ Wi + bi, 0.0)
    z = float((h @ W[-1] + B[-1]).ravel()[0])
    return 1.0 / (1.0 + np.exp(-z))


def describe(p_pos):
    label = "Positive" if p_pos >= 0.5 else "Negative"
    conf = p_pos if p_pos >= 0.5 else 1.0 - p_pos
    return {"label": label, "confidence": round(conf * 100, 1),
            "positive_probability": round(p_pos * 100, 1)}


@app.route("/")
def home():
    return send_from_directory(os.path.join(BASE, "public"), "index.html")


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "metrics": BUNDLE["metrics"]})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    text = (request.get_json(force=True) or {}).get("text", "").strip()
    if len(text) < 2:
        return jsonify({"error": "Please enter a review or sentence first."}), 400
    x = VEC.transform([text])
    p_lr = float(LOGREG.predict_proba(x)[0, 1])
    p_mlp = float(mlp_positive_prob(x.toarray().astype(np.float32)))
    lr, mlp = describe(p_lr), describe(p_mlp)
    avg = (p_lr + p_mlp) / 2.0
    return jsonify({
        "text": text,
        "logistic_regression": lr,
        "mlp_neural_network": mlp,
        "models_agree": lr["label"] == mlp["label"],
        "overall": describe(avg),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5004, debug=False)
