"""Score essays with a trained DistilBERT AI-text classifier.

Usage:
    python inference.py --weights classifier.weights.h5 --input essays.csv --output predictions.csv

The input CSV needs a `text` column and may include an `id` column.
Output: `p_ai` (probability the essay is AI-generated) and `label` (Human or AI, threshold 0.5).
"""
import argparse
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import pandas as pd
import keras_nlp

SEQ_LENGTH = 512
PRESET = "distil_bert_base_en_uncased"


def load_classifier(weights_path):
    preprocessor = keras_nlp.models.DistilBertPreprocessor.from_preset(
        PRESET, sequence_length=SEQ_LENGTH
    )
    classifier = keras_nlp.models.DistilBertClassifier.from_preset(
        PRESET, num_classes=2, activation=None, preprocessor=preprocessor
    )
    classifier.load_weights(weights_path)
    return classifier


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description="Score essays as human or AI-generated.")
    parser.add_argument("--weights", required=True, help="Weights saved from the trained classifier")
    parser.add_argument("--input", required=True, help="CSV with a 'text' column")
    parser.add_argument("--output", default="predictions.csv", help="Where to write the predictions")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "text" not in df.columns:
        raise SystemExit("The input CSV needs a 'text' column.")

    classifier = load_classifier(args.weights)
    logits = classifier.predict(df["text"].tolist(), batch_size=args.batch_size)
    df["p_ai"] = softmax(np.asarray(logits))[:, 1]
    df["label"] = np.where(df["p_ai"] >= 0.5, "AI", "Human")

    keep = [c for c in ["id"] if c in df.columns] + ["p_ai", "label"]
    df[keep].to_csv(args.output, index=False)
    print(f"Wrote {len(df)} predictions to {args.output}")


if __name__ == "__main__":
    main()
