"""Train and test the spam model on the SpamAssassin public corpus.

    pip install -r requirements-train.txt
    python train.py path/to/corpus

Download the archives from https://spamassassin.apache.org/old/publiccorpus/ and
unpack them into one folder. Folders with "spam" in the name are spam, and
folders with "ham" are legitimate mail.
"""
import argparse
import email
import email.policy
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

from app import classify_email
from classifier import MODEL_PATH, SpamModel, tokenize

MAX_FALSE_ALARMS = 0.005  # chosen on training data: at most 0.5% of real mail marked as spam


def body_text(message) -> str:
    parts = []
    for part in message.walk():
        if part.get_content_maintype() != "text":
            continue
        raw = part.get_payload(decode=True) or b""
        text = raw.decode("latin-1")
        if part.get_content_subtype() == "html":
            text = html.unescape(re.sub(r"(?s)<(script|style).*?</\1>|<[^>]+>", " ", text))
        parts.append(text)
    return "\n".join(parts)


def load(folder: Path):
    """Return (sender, subject, body) rows and labels, without duplicate messages."""
    rows, labels, seen = [], [], set()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.name[0].isdigit() and p.suffix != ".bz2"):
        label = int("spam" in path.parent.name)
        message = email.message_from_bytes(path.read_bytes(), policy=email.policy.compat32)
        body = body_text(message)
        key = hashlib.sha256(" ".join(tokenize(body)).encode()).hexdigest()
        if not tokenize(body) or key in seen:
            continue
        seen.add(key)
        rows.append((str(message.get("From", "")), str(message.get("Subject", "")), body))
        labels.append(label)
    return rows, np.array(labels)


def report(name: str, predicted, truth) -> dict:
    predicted = np.asarray(predicted, dtype=bool)
    spam = truth == 1
    result = {
        "precision": float((predicted & spam).sum() / max(1, predicted.sum())),
        "recall": float(predicted[spam].mean()),
        "false_alarm_rate": float(predicted[~spam].mean()),
    }
    print(f"{name:32} precision {result['precision']:.1%}   recall {result['recall']:.1%}   false alarms {result['false_alarm_rate']:.1%}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    rows, labels = load(parser.parse_args().corpus)
    train_rows, test_rows, y_train, y_test = train_test_split(rows, labels, test_size=0.2, stratify=labels, random_state=42)
    # The sender is left out: addresses in this corpus reveal which mailing list a message came from.
    text = lambda items: [f"{subject}\n{body}" for _, subject, body in items]
    x_train, x_test = text(train_rows), text(test_rows)
    print(f"{len(rows)} unique emails: {len(y_train)} for training, {len(y_test)} for testing ({int(y_test.sum())} spam)\n")

    features = lambda: TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, sublinear_tf=True,
                                       min_df=5, max_features=8000)
    pipeline = make_pipeline(features(), LogisticRegression(alpha=0.05, max_iter=1000))
    # Pick the cut-off from cross-validated training scores, so the test set stays untouched.
    scores = cross_val_predict(pipeline, x_train, y_train, cv=5, method="predict_proba")[:, 1]
    threshold = max(0.5, float(np.quantile(scores[y_train == 0], 1 - MAX_FALSE_ALARMS)))
    pipeline.fit(x_train, y_train)

    vectorizer, model = pipeline.steps[0][1], pipeline.steps[1][1]
    words = {w: [round(float(vectorizer.idf_[i]), 4), round(float(model.coef_[0][i]), 4)] for w, i in vectorizer.vocabulary_.items()}
    data = {"threshold": round(threshold, 4), "intercept": float(model.intercept_[0]), "words": dict(sorted(words.items()))}
    exported = SpamModel(data)
    probabilities = np.array([exported.predict(t)[0] for t in x_test])
    assert np.abs(probabilities - pipeline.predict_proba(x_test)[:, 1]).max() < 0.01, "exported model differs from scikit-learn"

    bayes = make_pipeline(features(), MultinomialNB()).fit(x_train, y_train)
    results = {
        "naive_bayes": report("Naive Bayes baseline", bayes.predict(x_test) == 1, y_test),
        "logistic_regression": report("Logistic regression", probabilities >= threshold, y_test),
    }
    MODEL_PATH.write_text(json.dumps(data, separators=(",", ":")))
    results["full_app"] = report("Full app (model + rules)", [classify_email(*r, model=exported)[0] != "Legitimate" for r in test_rows], y_test)
    summary = {"emails": len(rows), "test_emails": len(y_test), "threshold": data["threshold"], **results}
    Path(__file__).with_name("metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {MODEL_PATH.name} ({len(words)} words) and metrics.json")


if __name__ == "__main__":
    main()
