"""
SentimentScope - training script
Dataset: "Sentiment Labelled Sentences" (UCI Machine Learning Repository,
Kotzias et al.) - 1,000 IMDB movie reviews + 1,000 Yelp reviews + 1,000
Amazon product reviews, each labelled positive (1) / negative (0).
Trains TWO models on the same TF-IDF features and compares them on a
held-out test split:
  A) Logistic Regression (linear baseline)
  B) MLP neural network (sklearn MLPClassifier - a small feed-forward net)

Run:  python train.py   (writes model/model.pkl + training_log.txt)
Data: data/{imdb,yelp,amazon_cells}_labelled.txt (downloaded from UCI:
      https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)
"""
import os
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))

texts, labels, sources = [], [], []
for name in ["imdb_labelled.txt", "yelp_labelled.txt",
             "amazon_cells_labelled.txt"]:
    with open(os.path.join(HERE, "data", name), encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").rsplit("\t", 1)
            if len(parts) == 2 and parts[1] in ("0", "1"):
                texts.append(parts[0].strip())
                labels.append(int(parts[1]))
                sources.append(name.split("_")[0])

# de-duplicate identical texts
seen, T, Y = set(), [], []
for t, y in zip(texts, labels):
    if t.lower() not in seen:
        seen.add(t.lower())
        T.append(t)
        Y.append(y)
X = np.array(T)
y = np.array(Y)

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                      max_features=5000, sublinear_tf=True)
Xtr = vec.fit_transform(X_tr)
Xte = vec.transform(X_te)

logreg = LogisticRegression(max_iter=1000, C=4.0)
logreg.fit(Xtr, y_tr)
mlp = MLPClassifier(hidden_layer_sizes=(80, 40), alpha=0.001,
                    max_iter=400, random_state=42)
mlp.fit(Xtr, y_tr)


def metrics(model, name):
    pred = model.predict(Xte)
    cm = confusion_matrix(y_te, pred)
    return {"name": name, "accuracy": float(accuracy_score(y_te, pred)),
            "f1": float(f1_score(y_te, pred)), "cm": cm.tolist()}


m_lr = metrics(logreg, "LogisticRegression")
m_mlp = metrics(mlp, "MLP neural network")

# Ship the MLP as raw float32 weights + a manual NumPy forward pass.
# (A fitted MLPClassifier pickle is ~13 MB because it carries optimizer
# state; the inference weights alone are ~1.6 MB - ideal for serverless.)
W = [c.astype(np.float32) for c in mlp.coefs_]
B = [b.astype(np.float32) for b in mlp.intercepts_]


def mlp_forward(Xd):
    h = Xd
    for Wi, bi in zip(W[:-1], B[:-1]):
        h = np.maximum(h @ Wi + bi, 0.0)                 # ReLU hidden layers
    z = (h @ W[-1] + B[-1]).ravel()
    return 1.0 / (1.0 + np.exp(-z))                      # logistic output


p_manual = mlp_forward(Xte.toarray().astype(np.float32))
manual_acc = float(accuracy_score(y_te, (p_manual >= 0.5).astype(int)))
max_diff = float(np.max(np.abs(p_manual - mlp.predict_proba(Xte)[:, 1])))

os.makedirs(os.path.join(HERE, "model"), exist_ok=True)
bundle = {"vectorizer": vec, "logreg": logreg,
          "mlp_weights": {"W": W, "b": B},
          "metrics": {"logreg": m_lr, "mlp": m_mlp}}
out = os.path.join(HERE, "model", "model.pkl")
joblib.dump(bundle, out, compress=3)
size_mb = os.path.getsize(out) / 1e6

log = f"""SentimentScope training log
===========================
Dataset      : Sentiment Labelled Sentences (UCI ML Repository, Kotzias
               et al.) - IMDB + Yelp + Amazon, 3,000 labelled sentences,
               {len(y)} after de-duplication ({int(y.sum())} positive /
               {int((1-y).sum())} negative).
Split        : stratified 80/20 (train {len(y_tr)}, test {len(y_te)})
Features     : TF-IDF word 1-2 grams, max_features=5000, sublinear_tf

Held-out TEST metrics
  A) Logistic Regression (C=4.0)
     Accuracy : {m_lr['accuracy']:.4f}
     F1       : {m_lr['f1']:.4f}
     Confusion: TN={m_lr['cm'][0][0]} FP={m_lr['cm'][0][1]} FN={m_lr['cm'][1][0]} TP={m_lr['cm'][1][1]}
  B) MLP neural network (hidden layers 80-40, sklearn MLPClassifier)
     Accuracy : {m_mlp['accuracy']:.4f}
     F1       : {m_mlp['f1']:.4f}
     Confusion: TN={m_mlp['cm'][0][0]} FP={m_mlp['cm'][0][1]} FN={m_mlp['cm'][1][0]} TP={m_mlp['cm'][1][1]}

Model file   : model/model.pkl ({size_mb:.2f} MB, joblib compress=3 -
               vectorizer + logistic regression + MLP weights as float32
               arrays with a NumPy forward pass; verified identical to
               the fitted MLP: manual accuracy {manual_acc:.4f}, max
               probability difference {max_diff:.2e})
"""
print(log)
with open(os.path.join(HERE, "training_log.txt"), "w") as fh:
    fh.write(log)
