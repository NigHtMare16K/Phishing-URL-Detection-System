
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "phishing_site_urls.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MAX_WORDS = 10000
MAX_LEN = 200
EMBED_DIM = 64
BATCH_SIZE = 128
EPOCHS = 15
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SPLIT = 0.1

DROPOUT_EMB = 0.2
DROPOUT_AFTER_POOL = 0.4
DROPOUT_BEFORE_OUT = 0.4
EARLY_STOP_PATIENCE = 3

MODEL_NAME = "phishing_cnn_model.keras"
TOKENIZER_NAME = "tokenizer.json"
LABELS_NAME = "label_classes.json"
