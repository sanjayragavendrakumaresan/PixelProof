"""PixelProof Flask App
Run: python app.py
Open: http://localhost:3000
"""

from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np
import os
import io
from PIL import Image

app = Flask(__name__, template_folder="templates", static_folder="static")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
}
CHART_FILES = [
    "metrics_comparison.png",
    "confusion_matrices.png",
    "radar_chart.png",
    "training_time.png",
    "pca_variance.png",
]

# The supplied source archive does not contain trained model or chart artifacts.
# When those original files are present, the existing prediction and metrics
# behavior below remains unchanged; otherwise the pages still render helpfully.
required_artifacts = [
    os.path.join(MODEL_DIR, "results.json"),
    os.path.join(MODEL_DIR, "scaler.pkl"),
    os.path.join(MODEL_DIR, "pca.pkl"),
    *[os.path.join(MODEL_DIR, filename) for filename in MODEL_FILES.values()],
]
artifacts_available = all(os.path.isfile(path) for path in required_artifacts)

if artifacts_available:
    with open(os.path.join(MODEL_DIR, "results.json"), encoding="utf-8") as f:
        results = json.load(f)

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "pca.pkl"), "rb") as f:
        pca = pickle.load(f)
    models = {
        name: pickle.load(open(os.path.join(MODEL_DIR, filename), "rb"))
        for name, filename in MODEL_FILES.items()
    }
    print("All PixelProof models loaded successfully.")
else:
    missing = [os.path.relpath(path, BASE_DIR) for path in required_artifacts if not os.path.isfile(path)]
    print("PixelProof is in preview mode; trained artifacts are missing: " + ", ".join(missing))
    results = {}
    scaler = None
    pca = None
    models = {}

chart_dir = os.path.join(BASE_DIR, "static", "charts")
charts_available = all(os.path.isfile(os.path.join(chart_dir, filename)) for filename in CHART_FILES)


# ─── ROUTES ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        results=results,
        artifacts_available=artifacts_available,
        charts_available=charts_available,
    )


@app.route("/predict")
def predict_page():
    return render_template("predict.html")


@app.route("/healthz")
def health_check():
    return jsonify({"status": "ok"})


@app.route("/manus-routes.json")
def manus_routes():
    return jsonify({"routes": [
        {"path": "/", "title": "Home"},
        {"path": "/dashboard", "title": "Dashboard"},
        {"path": "/predict", "title": "Predict"},
    ]})


# ─── API: Get results JSON ──────────────────────────────────────────────────
@app.route("/api/results")
def api_results():
    if not artifacts_available:
        return jsonify({"error": "Model metrics are unavailable because the trained artifacts were not included in the supplied archive."}), 503
    return jsonify(results)


# ─── API: Predict uploaded image ────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    if not artifacts_available:
        return jsonify({"error": "Image analysis is unavailable because the trained model files were not included in the supplied archive."}), 503

    file = request.files["image"]
    img = Image.open(io.BytesIO(file.read())).convert("RGB").resize((32, 32))
    arr = np.array(img).flatten() / 255.0
    arr_scaled = scaler.transform([arr])
    arr_pca = pca.transform(arr_scaled)

    # ─── Run all 3 models ───────────────────────────────────────────────────
    all_predictions = {}
    verdicts = []  # "REAL" / "FAKE" / "UNCERTAIN" per model
    real_probs = []
    fake_probs = []

    for name, model in models.items():
        p = model.predict_proba(arr_pca)[0]
        cls = list(model.classes_)
        r_prob = float(p[cls.index(0)]) * 100
        f_prob = float(p[cls.index(1)]) * 100
        pred = model.predict(arr_pca)[0]

        if r_prob >= 70:
            m_verdict = "REAL"
        elif f_prob >= 70:
            m_verdict = "FAKE"
        else:
            m_verdict = "UNCERTAIN"

        verdicts.append(m_verdict)
        real_probs.append(r_prob)
        fake_probs.append(f_prob)

        all_predictions[name] = {
            "verdict": m_verdict,
            "real_prob": round(r_prob, 2),
            "fake_prob": round(f_prob, 2),
            "confidence": round(max(r_prob, f_prob), 2),
            "label": "FAKE (AI-Generated)" if pred == 1 else "REAL"
        }

    # ─── Majority vote logic ────────────────────────────────────────────────
    real_count = verdicts.count("REAL")
    fake_count = verdicts.count("FAKE")
    uncertain_count = verdicts.count("UNCERTAIN")

    avg_real = round(sum(real_probs) / len(real_probs), 2)
    avg_fake = round(sum(fake_probs) / len(fake_probs), 2)

    # All three agree or 2 out of 3 majority
    if real_count >= 2 and fake_count == 0:
        verdict = "REAL"
        verdict_msg = "This image appears to be REAL."
        certainty = "high" if real_count == 3 else "medium"

    elif fake_count >= 2 and real_count == 0:
        verdict = "FAKE"
        verdict_msg = "This image appears to be AI-Generated."
        certainty = "high" if fake_count == 3 else "medium"

    elif real_count == 2 and fake_count == 1:
        verdict = "REAL"
        verdict_msg = "This image is likely REAL (2 of 3 models agree)."
        certainty = "medium"

    elif fake_count == 2 and real_count == 1:
        verdict = "FAKE"
        verdict_msg = "This image is likely AI-Generated (2 of 3 models agree)."
        certainty = "medium"

    else:
        # All three are split or uncertain — use average probabilities
        if avg_real >= 70:
            verdict = "REAL"
            verdict_msg = "Models are split — average probability leans REAL."
            certainty = "low"
        elif avg_fake >= 70:
            verdict = "FAKE"
            verdict_msg = "Models are split — average probability leans AI-Generated."
            certainty = "low"
        else:
            verdict = "UNCERTAIN"
            verdict_msg = "Models disagree and average confidence is too low to decide."
            certainty = "low"

    return jsonify({
        "verdict": verdict,
        "verdict_msg": verdict_msg,
        "certainty": certainty,
        "real_prob": avg_real,
        "fake_prob": avg_fake,
        "confidence": round(max(avg_real, avg_fake), 2),
        "votes": {"real": real_count, "fake": fake_count, "uncertain": uncertain_count},
        "model_used": "Majority Vote (3 Models)",
        "all_predictions": all_predictions
    })


# ─── RUN ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "3000")), debug=False)
