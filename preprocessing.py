
import re
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from config import MAX_LEN, MAX_WORDS, RANDOM_STATE, TEST_SIZE


def preprocess_url(url: str) -> str:
    if not isinstance(url, str):
        return ""
    url = url.lower().strip()
    url = re.sub(r"^https?://", "", url)
    url = re.sub(r"^www\.", "", url)
    url = re.sub(r"\s+", "", url)
    return url


def load_and_split_data(csv_path) -> Tuple:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["URL", "Label"]).copy()
    df = df.drop_duplicates(subset=["URL"])
    df["URL"] = df["URL"].astype(str).apply(preprocess_url)
    df = df[df["URL"].str.len() > 0]

    x_text = df["URL"].values
    y_text = df["Label"].values

    le = LabelEncoder()
    y = le.fit_transform(y_text)

    x_train, x_test, y_train, y_test = train_test_split(
        x_text,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return x_train, x_test, y_train, y_test, le


def fit_tokenizer(x_train) -> Tokenizer:
    tokenizer = Tokenizer(num_words=MAX_WORDS, char_level=True, oov_token="<UNK>")
    tokenizer.fit_on_texts(x_train)
    return tokenizer


def texts_to_padded(tokenizer: Tokenizer, texts: np.ndarray) -> np.ndarray:
    seq = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")
