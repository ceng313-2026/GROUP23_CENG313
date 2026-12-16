"""Cümle gömme modelini (query, misconception) çiftleriyle ince ayarlar."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .utils import (
    evaluate_predictions,
    make_group_kfold_splits,
    make_holdout_split,
    top_k_hit_rate,
)


def _set_seed(seed: int) -> None:
    """Tekrarlanabilir eğitim için rastgelelik tohumlarını sabitler."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FineTunedEmbeddingModel:
    """MultipleNegativesRankingLoss ile ince ayarlı cümle gömme modeli."""

    def __init__(
        self,
        base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        k: int = 25,
        epochs: int = 3,
        batch_size: int = 64,
        lr: float = 2e-5,
        warmup_ratio: float = 0.1,
        seed: int = 42,
        device: str | None = None,
        save_path: str | Path | None = None,
    ) -> None:
        self.base_model = base_model
        self.k = k
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.warmup_ratio = warmup_ratio
        self.seed = seed
        self.device = device
        self.save_path = Path(save_path) if save_path is not None else None
        self.encoder_ = None
        self.candidate_embeddings_: np.ndarray | None = None
        self.candidate_ids_: np.ndarray | None = None

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Metin listesini L2-normalize edilmiş gömme matrisine çevirir."""
        return self.encoder_.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    def _index_candidates(self, misconceptions: pd.DataFrame) -> None:
        """Tüm kavram yanılgısı adaylarını kodlayıp belleğe alır."""
        cand_texts = (
            misconceptions["MisconceptionName"].fillna("").astype(str).tolist()
        )
        self.candidate_embeddings_ = self._encode(cand_texts)
        self.candidate_ids_ = (
            misconceptions["MisconceptionId"].astype(int).to_numpy()
        )

    def fit(
        self,
        misconceptions: pd.DataFrame,
        train_df: pd.DataFrame,
    ) -> "FineTunedEmbeddingModel":
        """Modeli yalnızca verilen eğitim çiftleriyle ince ayarlar."""
        from datasets import Dataset
        from sentence_transformers import (
            SentenceTransformer,
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
        )
        from sentence_transformers.losses import MultipleNegativesRankingLoss

        _set_seed(self.seed)

        id_to_name = dict(
            zip(
                misconceptions["MisconceptionId"].astype(int),
                misconceptions["MisconceptionName"].fillna("").astype(str),
            )
        )
        labeled = train_df.dropna(subset=["MisconceptionId"])
        anchors = labeled["QueryText"].fillna("").astype(str).tolist()
        positives = [
            id_to_name[int(mid)] for mid in labeled["MisconceptionId"].astype(int)
        ]

        train_dataset = Dataset.from_dict({"anchor": anchors, "positive": positives})
        model = SentenceTransformer(self.base_model, device=self.device)
        loss = MultipleNegativesRankingLoss(model)

        output_dir = (
            str(self.save_path) if self.save_path is not None else "tmp_finetune"
        )
        args = SentenceTransformerTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            learning_rate=self.lr,
            warmup_ratio=self.warmup_ratio,
            fp16=torch.cuda.is_available(),
            save_strategy="no",
            logging_strategy="epoch",
            report_to="none",
            seed=self.seed,
        )

        trainer = SentenceTransformerTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            loss=loss,
        )
        trainer.train()

        self.encoder_ = model
        if self.save_path is not None:
            self.save_path.mkdir(parents=True, exist_ok=True)
            self.encoder_.save(str(self.save_path))

        self._index_candidates(misconceptions)
        return self

    def predict(
        self, df: pd.DataFrame, k: int | None = None
    ) -> list[list[int]]:
        """Her satır için en benzer k kavram yanılgısı kimliğini döndürür."""
        if (
            self.encoder_ is None
            or self.candidate_embeddings_ is None
            or self.candidate_ids_ is None
        ):
            raise RuntimeError("Önce fit() çağrılmalı.")

        top_k = self.k if k is None else k
        queries = df["QueryText"].fillna("").astype(str).tolist()
        scores = self._encode(queries) @ self.candidate_embeddings_.T
        top_indices = np.argsort(-scores, axis=1)[:, :top_k]
        return [self.candidate_ids_[row_idx].tolist() for row_idx in top_indices]


def evaluate_holdout_finetune(
    df: pd.DataFrame,
    misconceptions: pd.DataFrame,
    k: int = 25,
    **model_kwargs: Any,
) -> tuple[dict[str, float], FineTunedEmbeddingModel]:
    """Holdout ayrımında sızıntısız ince ayar eğitimi ve değerlendirmesi yapar."""
    train_df, val_df = make_holdout_split(df, test_size=0.2, random_state=42)
    model = FineTunedEmbeddingModel(k=k, **model_kwargs)
    model.fit(misconceptions, train_df)
    preds = model.predict(val_df, k=k)
    metrics = evaluate_predictions(train_df, val_df, preds, k=k)
    metrics[f"Hit@{k}"] = top_k_hit_rate(val_df["MisconceptionId"], preds)
    return metrics, model


def evaluate_kfold_finetune(
    df: pd.DataFrame,
    misconceptions: pd.DataFrame,
    n_splits: int = 5,
    k: int = 25,
    **model_kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """5 katlı GroupKFold üzerinde her katı kendi eğitim verisiyle ince ayarlar."""
    splits = make_group_kfold_splits(df, n_splits=n_splits)
    rows: list[dict[str, float]] = []

    for fold_idx, (train_df, val_df) in enumerate(splits, start=1):
        model = FineTunedEmbeddingModel(k=k, **model_kwargs)
        model.fit(misconceptions, train_df)
        preds = model.predict(val_df, k=k)
        metrics = evaluate_predictions(train_df, val_df, preds, k=k)
        metrics[f"Hit@{k}"] = top_k_hit_rate(val_df["MisconceptionId"], preds)
        metrics["fold"] = fold_idx
        rows.append(metrics)

    fold_df = pd.DataFrame(rows)
    metric_cols = [
        f"MAP@{k} (Overall)",
        f"MAP@{k} (Seen)",
        f"MAP@{k} (Unseen)",
        f"Hit@{k}",
    ]
    summary = pd.DataFrame(
        {
            "ortalama": fold_df[metric_cols].mean(),
            "std": fold_df[metric_cols].std(ddof=1),
        }
    )
    return fold_df, summary