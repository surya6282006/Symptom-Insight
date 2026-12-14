"""
Symptom Insight - train the scikit-learn model used by the web app.

What it does
1. Reads conditions.json (symptoms and their weights for each condition).
2. Simulates patients: for each condition, every typical symptom appears with
   a probability based on its weight, and unrelated symptoms appear rarely.
3. Trains a Bernoulli Naive Bayes classifier (scikit-learn) and evaluates it.
4. Exports the learned parameters to model.json, which the web page loads to
   compute probabilities in the browser.

IMPORTANT: the training data is SIMULATED from the weights in conditions.json.
It is not clinical data, so accuracy here measures how separable the rules are,
not real-world diagnostic accuracy. Replace make_data() with a real, licensed
dataset before drawing any medical conclusion.

Run:  python train_model.py
"""
import json, numpy as np
from pathlib import Path
from sklearn.naive_bayes import BernoulliNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, top_k_accuracy_score

HERE = Path(__file__).parent
rng = np.random.default_rng(42)
data = json.load(open(HERE / "conditions.json"))
symptoms = list(data["S"].keys())
conds = data["D"]
idx = {k: i for i, k in enumerate(symptoms)}

def make_data(per_class=600, noise=0.03, scale=0.9):
    X, y = [], []
    for ci, c in enumerate(conds):
        for _ in range(per_class):
            row = (rng.random(len(symptoms)) < noise).astype(int)      # random unrelated symptoms
            for k, w in c["s"].items():
                row[idx[k]] = int(rng.random() < w * scale)            # typical symptoms
            if row.sum() == 0:                                         # at least one symptom
                k = rng.choice(list(c["s"].keys()), p=np.array(list(c["s"].values())) / sum(c["s"].values()))
                row[idx[k]] = 1
            X.append(row); y.append(ci)
    return np.array(X), np.array(y)

X, y = make_data()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=1)
model = BernoulliNB(alpha=1.0).fit(Xtr, ytr)
proba = model.predict_proba(Xte)
top1 = accuracy_score(yte, model.predict(Xte))
top3 = top_k_accuracy_score(yte, proba, k=3, labels=range(len(conds)))
print(f"conditions={len(conds)} symptoms={len(symptoms)} samples={len(X)}")
print(f"hold-out accuracy: top-1 {top1:.1%}, top-3 {top3:.1%}")

model = BernoulliNB(alpha=1.0).fit(X, y)       # final model on all simulated data
lp = model.feature_log_prob_                    # log P(symptom present | condition)
lnp = np.log1p(-np.exp(lp))                     # log P(symptom absent  | condition)
out = {
    "library": "scikit-learn " + __import__("sklearn").__version__,
    "model": "BernoulliNB(alpha=1.0)",
    "trained_on": "simulated patients generated from condition weights",
    "holdout_top1": round(float(top1), 4),
    "holdout_top3": round(float(top3), 4),
    "symptoms": symptoms,
    "classes": [c["n"] for c in conds],
    "prior": [round(float(v), 5) for v in model.class_log_prior_],
    "present": [[round(float(v), 4) for v in r] for r in lp],
    "absent": [[round(float(v), 4) for v in r] for r in lnp],
}
json.dump(out, open(HERE / "model.json", "w"), separators=(",", ":"))
print("wrote model.json", (HERE / "model.json").stat().st_size, "bytes")
