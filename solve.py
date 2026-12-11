"""Найти предложения покупателей и записать их в формате Stepik."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from context import ENCODER, encode
from features import make_features, price_history, signal
from prices import candidates, choose, complete_price

CONTEXT_CATEGORIES = {"Services", "Transport"}
VERTICALS = ("Goods", "Transport", "Realty", "Services")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def examples(rows, with_history=False):
    features, mentions, labels = [], [], []
    for row_index, row in enumerate(rows):
        messages = json.loads(row["payload"])
        options = [(i, a, b) for i, message in enumerate(messages) if not message["side"]
                   for a, b in candidates(message["text"])]
        counts = Counter(i for i, _, _ in options)
        history = price_history(messages) if with_history else {}
        for option in options:
            i, start, end = option
            price = messages[i]["text"][start:end]
            features.append(make_features(messages, row["vertical"], option, len(options), counts[i]))
            if with_history:
                features[-1].update(history[option])
            mentions.append((row_index, price, signal(messages[i]["text"], start, end)))
            labels.append(price == row.get("target"))
    return features, mentions, labels


def context_predictions(parts, encoder):
    rows = parts[0] + parts[1] + parts[2]
    features, mentions, labels = examples(rows, with_history=True)
    vectors = encode(rows, encoder)
    docs = np.array([i for i, _, _ in mentions])
    results = []
    ends = np.cumsum([len(part) for part in parts])
    for start, end in zip(ends, ends[1:]):
        scores = {}
        fit = np.flatnonzero(docs < start)
        test = np.flatnonzero((docs >= start) & (docs < end))
        if len(test) and len(set(labels[i] for i in fit)) == 2:
            words = DictVectorizer(dtype=np.float32)
            train_words = words.fit_transform([features[i] for i in fit])
            test_words = words.transform([features[i] for i in test])
            center = vectors[fit].mean(axis=0)
            train_x = hstack([train_words, csr_matrix(20 * (vectors[fit] - center))])
            test_x = hstack([test_words, csr_matrix(20 * (vectors[test] - center))])
            model = LogisticRegression(C=0.15, solver="liblinear", max_iter=160, random_state=41)
            model.fit(train_x, [labels[i] for i in fit])
            for i, score in zip(test, model.predict_proba(test_x)[:, 1]):
                doc, price, _ = mentions[i]
                key = (rows[doc]["chat_id"], price)
                scores[key] = max(score, scores.get(key, 0))
        results.append(scores)
    return results


def predict(model, rows, dataset, context_scores):
    features, mentions, _ = dataset
    offers = [[] for _ in rows]
    extra = [[] for _ in rows]
    if features:
        scores = model.predict_proba(features)[:, 1]
        for (row_index, price, clue), score, details in zip(mentions, scores, features):
            use_context = rows[row_index]["vertical"] in CONTEXT_CATEGORIES
            if use_context:
                if clue < 0:
                    continue
            elif details["явный размер"] and not details["есть денежная единица"]:
                continue
            service = rows[row_index]["vertical"] == "Services"
            confidence = context_scores.get((rows[row_index]["chat_id"], price), 0)
            if score >= 0.05 and confidence >= (0.30 if service else 0.65):
                extra[row_index].append((price, confidence, 0))
            if service:
                if confidence < 0.06 and score < 0.8 and clue <= 0:
                    continue
            else:
                score = (score + confidence) / 2
            if details["явный бюджет"] and not details["единица измерения"]:
                score = max(score, 0.38)
            if use_context and clue > 0:
                score = max(score, 0.84)
            threshold = 0.36 if use_context else 0.38
            if score >= threshold:
                offers[row_index].append((price, score, clue))
    answers = []
    for row, options, fallback in zip(rows, offers, extra):
        filter_by_score = not options or row["vertical"] == "Services"
        options = options or fallback
        if options and filter_by_score:
            best = max(score for _, score, _ in options)
            options = [opt for opt in options if opt[2] > 0 or opt[1] >= 0.90 * best]
        answer = choose([(price, score) for price, score, _ in options])
        answers.append(complete_price(answer, json.loads(row["payload"])))
    return answers


def evaluate(rows, answers):
    scores = []
    for vertical in VERTICALS:
        pairs = [(r["target"], a) for r, a in zip(rows, answers) if r["vertical"] == vertical]
        correct = sum(t == a and t != "NONE" for t, a in pairs)
        gold = sum(t != "NONE" for t, a in pairs)
        predicted = sum(a != "NONE" for t, a in pairs)
        score = 2 * correct / (gold + predicted) if gold + predicted else 0
        scores.append(score)
        print(f"{vertical:10s} {score:.4f}")
    print(f"macro-F1   {sum(scores) / len(scores):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--encoder", default=ENCODER, help="Название модели или локальная папка E5")
    args = parser.parse_args()
    train, val, test = [read_csv(args.data / name) for name in ("train.csv", "val.csv", "test.csv")]
    val_scores, test_scores = {}, {}
    for vertical in VERTICALS:
        print(f"Обработка категории {vertical}…", flush=True)
        parts = [[row for row in part if row["vertical"] == vertical] for part in (train, val, test)]
        val_part, test_part = context_predictions(parts, args.encoder)
        val_scores.update(val_part)
        test_scores.update(test_part)
    print("Обучение на train.csv…", flush=True)
    x_train, _, y_train = examples(train)
    model = make_pipeline(
        DictVectorizer(),
        LogisticRegression(C=0.2, solver="liblinear", max_iter=160, random_state=21),
    )
    model.fit(x_train, y_train)
    val_data = examples(val)
    evaluate(val, predict(model, val, val_data, val_scores))
    print("Обучение на train + val и прогноз для test.csv…", flush=True)
    model.fit(x_train + val_data[0], y_train + val_data[2])
    answers = predict(model, test, examples(test), test_scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows((row["chat_id"], answer) for row, answer in zip(test, answers))
    print(f"Готово: {args.output}, строк: {len(answers)}")


if __name__ == "__main__":
    main()
