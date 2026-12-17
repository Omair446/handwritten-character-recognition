import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import random_split

from hcr.data import load_emnist

MODELS = {
    "logreg": ("Logistic regression", "pixels"),
    "hog-svm": ("Linear SVM (SGD)", "hog"),
    "forest": ("Random forest", "pixels"),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train non-neural baselines on EMNIST for comparison with the CNN.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split", default="balanced")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="assets/baselines.json")
    return parser.parse_args()


def pixel_features(images):
    return images.reshape(len(images), -1).astype(np.float32) / 255


def hog_features(images):
    return np.stack(
        [hog(image, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2)) for image in images]
    ).astype(np.float32)


FEATURES = {"pixels": pixel_features, "hog": hog_features}


def build(name, seed):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    if name == "hog-svm":
        svm = SGDClassifier(loss="hinge", alpha=1e-4, early_stopping=True, max_iter=100, n_jobs=-1, random_state=seed)
        return make_pipeline(StandardScaler(), svm)
    return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=seed)


def scores(model, features):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)
    return model.decision_function(features)


def latency_ms(model, extract, image, repeats=100):
    times = []
    for _ in range(repeats + 5):
        start = time.perf_counter()
        model.predict(extract(image[None]))
        times.append(time.perf_counter() - start)
    return float(np.median(times[5:]) * 1000)


def main():
    args = parse_args()
    train_images, train_labels, classes = load_emnist(args.data_dir, args.split, train=True)
    test_images, test_labels, _ = load_emnist(args.data_dir, args.split, train=False)
    val_size = int(len(train_images) * args.val_fraction)
    train_subset, _ = random_split(
        range(len(train_images)),
        [len(train_images) - val_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_index = np.array(train_subset.indices)
    x_train, y_train = train_images.numpy()[train_index], train_labels.numpy()[train_index]
    x_test, y_test = test_images.numpy(), test_labels.numpy()
    print(f"train {len(x_train):,} | test {len(x_test):,} | classes {len(classes)}")

    cache = {}
    results = []
    for key in args.models:
        label, kind = MODELS[key]
        extract = FEATURES[kind]
        if kind not in cache:
            start = time.perf_counter()
            cache[kind] = (extract(x_train), extract(x_test))
            print(f"{kind} features {cache[kind][0].shape[1]} dims in {time.perf_counter() - start:.0f}s")
        f_train, f_test = cache[kind]

        model = build(key, args.seed)
        start = time.perf_counter()
        model.fit(f_train, y_train)
        train_seconds = time.perf_counter() - start

        ranked = np.argsort(scores(model, f_test), axis=1)[:, ::-1]
        predicted = model.classes_[ranked[:, 0]]
        top3 = model.classes_[ranked[:, :3]]
        result = {
            "model": label,
            "features": "HOG" if kind == "hog" else "raw pixels",
            "accuracy": round(float((predicted == y_test).mean()), 4),
            "top3_accuracy": round(float((top3 == y_test[:, None]).any(axis=1).mean()), 4),
            "macro_f1": round(float(f1_score(y_test, predicted, average="macro")), 4),
            "train_seconds": round(train_seconds, 1),
            "latency_ms": round(latency_ms(model, extract, x_test[0]), 3),
        }
        results.append(result)
        print(
            f"{label:20s} {result['features']:10s} acc {result['accuracy']:.2%}  top-3 {result['top3_accuracy']:.2%}  "
            f"F1 {result['macro_f1']:.3f}  train {train_seconds:.0f}s  latency {result['latency_ms']:.2f} ms"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    print(f"saved {output}")


if __name__ == "__main__":
    main()
