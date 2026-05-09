"""Load saved model once and predict a URL."""
import json

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import tokenizer_from_json

from config import ARTIFACTS_DIR, LABELS_NAME, MODEL_NAME, TOKENIZER_NAME
from preprocessing import preprocess_url, texts_to_padded

_model = None
_tokenizer = None
_labels = None


def _load():
    global _model, _tokenizer, _labels
    if _model is not None:
        return
    d = ARTIFACTS_DIR
    mp = d / MODEL_NAME
    if not mp.exists():
        raise FileNotFoundError(
            f"Missing model. Run all cells in train_model.ipynb first. Expected: {mp}"
        )
    _model = tf.keras.models.load_model(mp)
    with open(d / TOKENIZER_NAME, encoding="utf-8") as f:
        _tokenizer = tokenizer_from_json(f.read())
    with open(d / LABELS_NAME, encoding="utf-8") as f:
        _labels = json.load(f)


def predict_url(url: str):
    """Return (label, confidence). Label is e.g. 'good' or 'bad'."""
    _load()
    clean = preprocess_url(url)
    if not clean:
        raise ValueError("Empty URL.")
    x = texts_to_padded(_tokenizer, np.array([clean]))
    p = _model.predict(x, verbose=0)[0]
    i = int(np.argmax(p))
    return _labels[i], float(p[i])
