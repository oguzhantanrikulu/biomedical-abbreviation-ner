from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import gradio as gr
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.features import featurize_sentence
from biomed_ner.logging_utils import log_prediction_event

MODEL_PATH = ROOT / "results" / "models" / "crf_rich.joblib"
LOG_PATH = ROOT / "results" / "app_logs" / "predictions.jsonl"


def _load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


MODEL = _load_model()


def predict(text: str):
    start = time.perf_counter()
    tokens = text.strip().split()
    if not tokens:
        return [], "No input tokens."
    if MODEL is None:
        rows = [[token, "UNAVAILABLE"] for token in tokens]
        return rows, "Model not found. Run `python scripts/run_crf_experiment.py --save-models` first."
    pos_tags = ["X"] * len(tokens)
    features = featurize_sentence(tokens, pos_tags, "rich")
    predictions = MODEL.predict_single(features)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    log_prediction_event(
        LOG_PATH,
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "input": text,
            "tokens": tokens,
            "predictions": predictions,
            "latency_ms": latency_ms,
        },
    )
    return list(zip(tokens, predictions)), f"{latency_ms} ms"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=3, label="Biomedical text"),
    outputs=[gr.Dataframe(headers=["Token", "Prediction"]), gr.Textbox(label="Latency")],
    title="Biomedical Abbreviation and Long-Form Detection",
    description="Optional demo UI for a locally trained CRF model.",
)


if __name__ == "__main__":
    demo.launch()

