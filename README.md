# 🔐 Phishing URL Detection using Deep Learning

A deep learning project that detects phishing URLs using a Character-level CNN (Convolutional Neural Network) built with TensorFlow/Keras. The model analyzes the raw characters of a URL to classify it as **phishing** or **legitimate** — no hand-crafted features required.

---

## 📌 Project Overview

Phishing attacks trick users into visiting malicious websites that impersonate legitimate ones. This project trains a neural network directly on URL strings, learning suspicious character patterns automatically, without relying on external APIs or domain reputation services.

---

## 🧠 Model Architecture

```
Input URL (raw string)
        ↓
Character-level Tokenization + Padding (maxlen=200)
        ↓
Embedding Layer (vocab=10,000, dim=128)
        ↓
Conv1D Layer (128 filters, kernel=5, activation=ReLU)
        ↓
GlobalMaxPooling1D
        ↓
Dense Layer (64 units, activation=ReLU)
        ↓
Dropout (0.3)
        ↓
Output Layer (Softmax)
```

---

## 📂 Dataset

- **File:** `phishing_site_urls.csv`
- **Columns:** `URL`, `Label`
- **Labels:** `good` (legitimate) / `bad` (phishing)

> Dataset source: [Kaggle - Phishing Site URLs](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls)

---

## ⚙️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| TensorFlow / Keras | Model building & training |
| Scikit-learn | Label encoding, train-test split, evaluation |
| Pandas / NumPy | Data loading & processing |
| Matplotlib | Training loss visualization |
| Regex (`re`) | URL preprocessing |

---

## 🔄 Workflow

1. **Load & Explore Data** — Load CSV, check shape, nulls, duplicates
2. **Preprocess URLs** — Lowercase, strip `http://`, `www.`, and whitespace
3. **Encode Labels** — Convert `good`/`bad` to numeric using `LabelEncoder`
4. **Train-Test Split** — 80% train, 20% test
5. **Tokenize** — Character-level tokenization (vocab size: 10,000)
6. **Pad Sequences** — Fixed length of 200 characters
7. **Train Model** — 12 epochs, batch size 128, 10% validation split
8. **Evaluate** — Accuracy score on test set
9. **Visualize** — Plot training vs validation loss
10. **Predict** — Interactive URL input for real-time prediction

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/phishing-url-detection.git
cd phishing-url-detection
```

### 2. Install Dependencies
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
```

### 3. Add the Dataset
Place `phishing_site_urls.csv` in the project root directory.

### 4. Run the Notebook
```bash
jupyter notebook Phishing_Detection.ipynb
```

---

## 📊 Results

| Metric | Value |
|---|---|
| Model | Character-level CNN |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Epochs | 12 |
| Batch Size | 128 |

---

## 🔍 Real-time Prediction

The notebook includes a `predict_output()` function to classify any URL:

```python
user_input = input("Enter URL: ")
prediction = predict_output(user_input)
print("Predicted class:", prediction)  # 0 = Legitimate, 1 = Phishing
```

---

## 📁 Project Structure

```
phishing-url-detection/
│
├── Phishing_Detection.ipynb   # Main notebook
├── phishing_site_urls.csv     # Dataset (add manually)
└── README.md                  # Project documentation
```

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
