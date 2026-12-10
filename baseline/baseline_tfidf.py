"""
Classical baseline: TF-IDF (word + char n-grams) + Logistic Regression.

Predicts only the category (it cannot write a root cause or fix steps).
Reports accuracy / macro-F1 on the whole test set and separately on
"seen" vs "unseen" (held-out) templates.

Usage: python baseline_tfidf.py --data ../data/output --out ./results
"""
import argparse
import json
import os

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline


def load(path):
    return pd.read_json(path, lines=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/output")
    ap.add_argument("--out", default="./results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = load(os.path.join(args.data, "train.jsonl"))
    test = load(os.path.join(args.data, "test.jsonl"))

    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    model = make_pipeline(features, LogisticRegression(max_iter=2000, C=5.0))
    model.fit(train["log"], train["category"])
    test["pred"] = model.predict(test["log"])

    def scores(df):
        return {"n": int(len(df)),
                "accuracy": round(accuracy_score(df["category"], df["pred"]), 4),
                "macro_f1": round(f1_score(df["category"], df["pred"], average="macro"), 4)}

    results = {
        "model": "tfidf_word+char_logreg",
        "overall": scores(test),
        "seen_templates": scores(test[test["template_seen_in_train"]]),
        "unseen_templates": scores(test[~test["template_seen_in_train"]]),
    }
    print(json.dumps(results, indent=2))
    print(classification_report(test[~test["template_seen_in_train"]]["category"],
                                test[~test["template_seen_in_train"]]["pred"], digits=3))
    with open(os.path.join(args.out, "baseline_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
