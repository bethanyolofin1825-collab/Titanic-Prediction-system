import joblib
import numpy as np
import gradio as gr
from pathlib import Path
import logging
import sys

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "titanic_survival_model.pkl"
SCALER_PATH = BASE_DIR / "model" / "scaler.pkl"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Load artifacts
def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Required files not found. Expected:\n  {MODEL_PATH}\n  {SCALER_PATH}\n\nRun `model/model_building.ipynb` first.")
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

# Prediction function
def make_predictor(model, scaler):
    def predict_survival(pclass, sex, age, fare, embarked):
        features = np.array([[pclass, sex, age, fare, embarked]], dtype=float)
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        conf = float(proba.max())
        return f"{'Survived' if pred == 1 else 'Did Not Survive'} (confidence: {conf:.2f})"
    return predict_survival

# Build Gradio interface
def build_interface(predict_fn):
    iface = gr.Interface(
        fn=predict_fn,
        inputs=[
            gr.Number(value=3, label="Pclass (1,2,3)"),
            gr.Number(value=1, label="Sex (Male=1, Female=0)"),
            gr.Number(value=30, label="Age"),
            gr.Number(value=32.2, label="Fare"),
            gr.Number(value=0, label="Embarked (C=0, Q=1, S=2)")
        ],
        outputs=gr.Textbox(label="Prediction"),
        title="Titanic Survival Prediction",
        description="Enter passenger details to predict Titanic survival.",
    )
    return iface

# Main
def main():
    try:
        model, scaler = load_artifacts()
    except FileNotFoundError as e:
        logging.error(e)
        sys.exit(1)

    predict_fn = make_predictor(model, scaler)
    iface = build_interface(predict_fn)
    iface.launch(server_name="0.0.0.0", server_port=7860, share=True)

if __name__ == "__main__":
    main()
