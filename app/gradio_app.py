from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import gradio as gr
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from biomed_ner.inference import demo_features
from biomed_ner.logging_utils import log_prediction_event

MODEL_PATH = Path(os.environ.get("BIOMED_NER_MODEL_PATH", ROOT / "runs/demo/results/models/crf_rich.joblib"))
LOG_PATH = ROOT / "runs" / "demo" / "app_logs" / "predictions.jsonl"


def _load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


MODEL = _load_model()


def predict(text: str, pos_tag_text: str):
    start = time.perf_counter()
    try:
        tokens, features = demo_features(text, pos_tag_text, "rich")
    except ValueError as exc:
        return [], str(exc)
    if MODEL is None:
        rows = [[token, "UNAVAILABLE"] for token in tokens]
        return rows, "Model not found. Train rich CRF with --save-models --output-root runs/demo first."
    predictions = MODEL.predict_single(features)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    log_prediction_event(
        LOG_PATH,
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "token_count": len(tokens),
            "predictions": predictions,
            "latency_ms": latency_ms,
        },
    )
    return list(zip(tokens, predictions)), f"{latency_ms} ms"


demo = gr.Interface(
    fn=predict,
    inputs=[gr.Textbox(lines=3, label="Whitespace-separated tokens"),
            gr.Textbox(label="One dataset-scheme POS tag per token")],
    outputs=[gr.Dataframe(headers=["Token", "Prediction"]), gr.Textbox(label="Latency")],
    title="Biomedical Abbreviation and Long-Form Detection",
    description="Inspection demo for a locally trained rich CRF. Supply tokenisation and POS tags consistent with the benchmark. Raw-text end-to-end quality has not been measured. Input text is not logged.",
)


if __name__ == "__main__":
    demo.launch()

