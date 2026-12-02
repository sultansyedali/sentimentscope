# 💬 SentimentScope — Review Sentiment Analyzer

Paste any review or sentence and two machine-learning models read its
sentiment side by side: a **logistic regression** baseline and a small
**MLP neural network**. Each model shows its verdict and confidence, and the
app flags whether the two agree — a neat way to see where NLP models find a
text easy or genuinely tricky.

**Live demo:** https://sentimentscope-ochre.vercel.app

## Models & measured performance

* **Dataset (real):** *Sentiment Labelled Sentences* (UCI Machine Learning
  Repository; Kotzias et al.) — 1,000 IMDB + 1,000 Yelp + 1,000 Amazon
  labelled reviews, 2,979 after de-duplication, balanced positive/negative.
* **Features:** TF-IDF word 1–2 grams, 5,000 features, sublinear TF.
* **Held-out test split (596 reviews, stratified):**

| Model                          | Accuracy | F1     |
|--------------------------------|----------|--------|
| Logistic Regression (C = 4.0)  | 0.8003   | 0.7973 |
| MLP neural network (80–40 hidden units) | 0.7617 | 0.7601 |

Full run output: [`training_log.txt`](training_log.txt).

**Serverless trick:** a fitted `MLPClassifier` pickle is ~13 MB (it carries
optimizer state). The trained network is therefore shipped as float32 weight
arrays (1.58 MB total bundle) with a small NumPy forward pass in the app —
verified to reproduce the fitted network exactly (same test accuracy, max
probability difference 2.16e-07).

## Tech stack

Python · Flask · scikit-learn · NumPy · joblib · vanilla HTML/CSS/JS.

## Run locally

```bash
pip install -r requirements.txt
python api/index.py          # http://localhost:5004
python train.py              # (optional) retrain both models
                             # (data/ holds the UCI sentences)
```

## Deploy to Vercel

```bash
npm i -g vercel   # once
vercel deploy     # from this folder; vercel.json routes all traffic
                  # to the Flask function in api/index.py
```

## API

`POST /api/analyze` — JSON body: `text`. Returns per-model `label` +
`confidence`, an `overall` verdict (mean probability) and `models_agree`.

---

**Author:** Ali Hassan Hashmi — BSAI student at Superior University,
Python/AI developer, Founder of Hashmi Digital.
