"""Scikit-learn TF-IDF + LogisticRegression classifier for PromptFirewall.

Trains strictly on data/splits/train.csv (never val.csv or test.csv) after
text cleaning, and produces both an attack probability (0-1) and the top
contributing n-gram clues for explainability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.cleaner import clean_prompt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "splits" / "train.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "prompt_clf.joblib"


@dataclass
class MLPrediction:
    """Output from the ML prompt classifier."""

    ml_probability: float
    ml_score: int
    top_clues: list[str] = field(default_factory=list)


def build_pipeline() -> Pipeline:
    """Create the TF-IDF + LogisticRegression classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    lowercase=True,
                    sublinear_tf=True,
                    max_features=3500,
                    token_pattern=r"[^\s.,!?;:\"'()\[\]{}<>]{2,}",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    C=2.0,
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_save_model(
    train_csv: Path = DEFAULT_TRAIN_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, int | str]:
    """Train the classifier on train.csv only and save it to disk."""
    df = pd.read_csv(train_csv, encoding="utf-8")
    cleaned_texts = [clean_prompt(t).analysis_text for t in df["text"].astype(str)]
    labels = df["label"].astype(int).tolist()

    pipeline = build_pipeline()
    pipeline.fit(cleaned_texts, labels)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return {"train_samples": len(cleaned_texts), "model_path": str(model_path)}


class PromptClassifier:
    """Wrapper around a trained sklearn Pipeline with clue extraction."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline
        self.vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
        self.clf: LogisticRegression = pipeline.named_steps["clf"]
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.coefs = self.clf.coef_[0]

    @classmethod
    def from_file(cls, model_path: Path = DEFAULT_MODEL_PATH) -> PromptClassifier:
        """Load a saved pipeline from a joblib file."""
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {model_path}. Run `python -m app.ml_model` first."
            )
        pipeline = joblib.load(model_path)
        return cls(pipeline)

    def predict(self, analysis_text: str, top_k: int = 3) -> MLPrediction:
        """Predict attack probability and extract top contributing n-grams."""
        text = analysis_text or ""
        vec = self.vectorizer.transform([text])
        prob = float(self.clf.predict_proba(vec)[0, 1])

        # Compute per-feature logit contribution = tfidf_weight * coef.
        row = vec.tocoo()
        contributions: list[tuple[float, str]] = []
        for col_idx, val in zip(row.col, row.data):
            contrib = float(val * self.coefs[col_idx])
            if contrib > 0:
                contributions.append((contrib, str(self.feature_names[col_idx])))

        contributions.sort(key=lambda item: item[0], reverse=True)
        top_clues = [term for _, term in contributions[:top_k]]

        return MLPrediction(
            ml_probability=prob,
            ml_score=round(prob * 100),
            top_clues=top_clues,
        )


def main() -> None:
    info = train_and_save_model()
    print(f"Trained ML model on {info['train_samples']} train rows -> {info['model_path']}")


if __name__ == "__main__":
    main()
