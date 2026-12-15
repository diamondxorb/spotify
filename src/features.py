"""Engenharia de features, vetorização reprodutível (Áudio + Tags TF-IDF) e pesos temporais"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from src.audio_features import AUDIO_FEATURE_COLUMNS
from src.pipeline import DEFAULT_MASTER_PATH, save_parquet_atomic

logger = logging.getLogger(__name__)

DEFAULT_PIPELINE_PATH = Path("data/processed/feature_pipeline.joblib")
DEFAULT_VECTORS_PATH = Path("data/processed/track_vectors.parquet")


class ScaleBlock(BaseEstimator, TransformerMixin):
    """Multiplica uma matriz de features por um fator escalar constante"""

    def __init__(self, factor: float = 1.0) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> ScaleBlock:
        self.is_fitted_ = True
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=np.float64)
        return arr * float(self.factor)


class CommaTagTfidfVectorizer(BaseEstimator, TransformerMixin):
    """Vetoriza uma coluna de tags separadas por vírgula usando TF-IDF + normalização L2"""

    def __init__(self, max_features: int = 200, min_df: int = 2) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vectorizer_: TfidfVectorizer | None = None
        self.feature_names_: list[str] = []

    @staticmethod
    def _clean_series(X: Any) -> list[str]:
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            series = X
        else:
            arr = np.asarray(X)
            series = pd.Series(arr.ravel())
        cleaned: list[str] = []
        for val in series.tolist():
            if val is None or (isinstance(val, float) and np.isnan(val)):
                cleaned.append("")
            else:
                parts = [p.strip().lower() for p in str(val).split(",") if p.strip()]
                cleaned.append(",".join(parts))
        return cleaned

    def fit(self, X: Any, y: Any = None) -> CommaTagTfidfVectorizer:
        docs = self._clean_series(X)
        non_empty = sum(1 for d in docs if d)
        effective_min_df = min(self.min_df, max(1, non_empty))
        if non_empty == 0:
            self.vectorizer_ = None
            self.feature_names_ = []
            return self

        self.vectorizer_ = TfidfVectorizer(
            token_pattern=r"[^,]+",
            lowercase=True,
            max_features=self.max_features,
            min_df=effective_min_df,
            norm="l2",
        )
        try:
            self.vectorizer_.fit(docs)
            self.feature_names_ = [f"tag__{t}" for t in self.vectorizer_.get_feature_names_out()]
        except ValueError:
            self.vectorizer_ = None
            self.feature_names_ = []
        return self

    def transform(self, X: Any) -> np.ndarray:
        docs = self._clean_series(X)
        if self.vectorizer_ is None:
            return np.zeros((len(docs), 0), dtype=np.float64)
        return self.vectorizer_.transform(docs).toarray().astype(np.float64)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.feature_names_, dtype=object)


def compute_track_weights(
    df: pd.DataFrame,
    *,
    mp3_boost: float = 2.0,
    exportify_boost: float = 1.0,
    listenbrainz_boost: float = 0.75,
) -> np.ndarray:
    """Calcula pesos de preferência por faixa combinando decaimento temporal (`recency_score`) e curadoria ativa

    Evita que faixas ouvidas apenas anos atrás dominem o perfil atual do usuário
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.float64)

    if "recency_score" in df.columns and df["recency_score"].fillna(0.0).sum() > 0:
        base_signal = pd.to_numeric(df["recency_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    elif "playcount" in df.columns:
        base_signal = pd.to_numeric(df["playcount"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    else:
        base_signal = np.ones(n, dtype=np.float64)

    sources = df["source"].fillna("").astype(str).tolist() if "source" in df.columns else [""] * n
    curation_bonus = np.zeros(n, dtype=np.float64)
    for idx, src_str in enumerate(sources):
        parts = {p.strip() for p in src_str.split(",") if p.strip()}
        bonus = 0.0
        if "mp3" in parts:
            bonus += mp3_boost
        if "exportify" in parts:
            bonus += exportify_boost
        if "listenbrainz" in parts:
            bonus += listenbrainz_boost
        curation_bonus[idx] = bonus

    weights = np.log1p(np.maximum(0.0, base_signal)) + curation_bonus
    weights = np.maximum(weights, 0.25)
    # Normaliza para média 1.0 mantendo proporção relativa
    mean_w = float(np.mean(weights))
    if mean_w > 0:
        weights = weights / mean_w
    return weights


def build_feature_pipeline(
    *,
    audio_cols: list[str] | None = None,
    audio_weight: float = 0.65,
    max_tag_features: int = 200,
    min_tag_df: int = 2,
) -> Pipeline:
    """Constrói um `scikit-learn` `Pipeline` + `ColumnTransformer` reprodutível (Áudio + Tags TF-IDF)"""
    if not 0.0 < audio_weight <= 1.0:
        raise ValueError("audio_weight deve estar no intervalo (0, 1].")

    cols = list(audio_cols or AUDIO_FEATURE_COLUMNS)
    tag_weight = max(0.0, 1.0 - audio_weight)

    audio_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("l2_norm", Normalizer(norm="l2")),
            ("weight", ScaleBlock(factor=float(np.sqrt(audio_weight)))),
        ]
    )

    tag_pipeline = Pipeline(
        steps=[
            ("tfidf", CommaTagTfidfVectorizer(max_features=max_tag_features, min_df=min_tag_df)),
            ("weight", ScaleBlock(factor=float(np.sqrt(tag_weight)))),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("audio", audio_pipeline, cols),
            ("tags", tag_pipeline, ["tags"]),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    return Pipeline(
        steps=[
            ("features", preprocessor),
            ("final_norm", Normalizer(norm="l2")),
        ]
    )


def get_pipeline_feature_names(pipeline: Pipeline, audio_cols: list[str] | None = None) -> list[str]:
    """Retorna os nomes das colunas do vetor final gerado pelo pipeline"""
    cols = list(audio_cols or AUDIO_FEATURE_COLUMNS)
    audio_names = [f"audio__{c}" for c in cols]

    ct: ColumnTransformer = pipeline.named_steps["features"]
    tag_pipe: Pipeline = ct.named_transformers_["tags"]
    tag_vec: CommaTagTfidfVectorizer = tag_pipe.named_steps["tfidf"]
    tag_names = list(tag_vec.feature_names_)
    return audio_names + tag_names


def _prepare_input_df(df: pd.DataFrame, audio_cols: list[str]) -> pd.DataFrame:
    work = df.copy()
    for col in audio_cols:
        if col not in work.columns:
            work[col] = np.nan
    if "tags" not in work.columns:
        work["tags"] = ""
    return work


def fit_transform_library(
    df: pd.DataFrame,
    *,
    audio_weight: float = 0.65,
    max_tag_features: int = 200,
    min_tag_df: int = 2,
    pipeline_path: str | Path | None = DEFAULT_PIPELINE_PATH,
    vectors_path: str | Path | None = DEFAULT_VECTORS_PATH,
) -> tuple[Pipeline, pd.DataFrame]:
    """Ajusta o pipeline nas faixas com áudio extraído e salva pipeline (.joblib) e vetores (.parquet)"""
    audio_df = df[df["bpm"].notna()].copy().reset_index(drop=True)
    if audio_df.empty:
        raise ValueError("Nenhuma faixa com features acústicas (`bpm`) disponível para vetorização.")

    prepared = _prepare_input_df(audio_df, AUDIO_FEATURE_COLUMNS)
    pipeline = build_feature_pipeline(
        audio_cols=AUDIO_FEATURE_COLUMNS,
        audio_weight=audio_weight,
        max_tag_features=max_tag_features,
        min_tag_df=min_tag_df,
    )
    matrix = pipeline.fit_transform(prepared)
    feature_names = get_pipeline_feature_names(pipeline, AUDIO_FEATURE_COLUMNS)

    weights = compute_track_weights(audio_df)
    meta_cols = [
        c
        for c in ["track_id", "artist", "title", "album", "source", "playcount", "recent_playcount", "recency_score", "tags"]
        if c in audio_df.columns
    ]
    vec_df = pd.concat(
        [
            audio_df[meta_cols].reset_index(drop=True),
            pd.Series(np.round(weights, 4), name="preference_weight"),
            pd.DataFrame(matrix, columns=feature_names),
        ],
        axis=1,
    )

    if pipeline_path:
        p_out = Path(pipeline_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, p_out)
        logger.info("Pipeline salvo em %s (%d dimensões).", p_out, matrix.shape[1])

    if vectors_path:
        save_parquet_atomic(vec_df, vectors_path)
        logger.info("Vetores salvos em %s (%d faixas x %d features).", vectors_path, len(vec_df), matrix.shape[1])

    return pipeline, vec_df


def transform_candidates(
    candidates_df: pd.DataFrame,
    *,
    pipeline: Pipeline | None = None,
    pipeline_path: str | Path = DEFAULT_PIPELINE_PATH,
) -> np.ndarray:
    """Transforma novas músicas candidatas na mesma escala e espaço vetorial do pipeline salvo."""
    pipe = pipeline if pipeline is not None else joblib.load(pipeline_path)
    prepared = _prepare_input_df(candidates_df, AUDIO_FEATURE_COLUMNS)
    return pipe.transform(prepared)


def main() -> None:
    """CLI: `python -m src.features [--audio-weight 0.65]`"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Ajusta e salva o pipeline reprodutível de vetorização (Áudio + Tags TF-IDF)."
    )
    parser.add_argument("--input", type=str, default=str(DEFAULT_MASTER_PATH), help=f"Dataset master (padrão: {DEFAULT_MASTER_PATH}).")
    parser.add_argument("--pipeline-out", type=str, default=str(DEFAULT_PIPELINE_PATH), help=f"Saída .joblib (padrão: {DEFAULT_PIPELINE_PATH}).")
    parser.add_argument("--vectors-out", type=str, default=str(DEFAULT_VECTORS_PATH), help=f"Saída .parquet (padrão: {DEFAULT_VECTORS_PATH}).")
    parser.add_argument("--audio-weight", type=float, default=0.65, help="Peso das features acústicas vs. tags (padrão: 0.65).")
    parser.add_argument("--max-tags", type=int, default=200, help="Máximo de termos TF-IDF de tags (padrão: 200).")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        parser.error(f"Dataset não encontrado: {input_path}")

    df = pd.read_parquet(input_path)
    pipeline, vec_df = fit_transform_library(
        df,
        audio_weight=args.audio_weight,
        max_tag_features=args.max_tags,
        pipeline_path=args.pipeline_out,
        vectors_path=args.vectors_out,
    )
    feat_names = get_pipeline_feature_names(pipeline)
    n_audio = sum(1 for f in feat_names if f.startswith("audio__"))
    n_tags = sum(1 for f in feat_names if f.startswith("tag__"))

    print(f"\nPipeline de features salvo em {args.pipeline_out}")
    print(f"Vetores salvos em {args.vectors_out}: {len(vec_df)} faixas x {len(feat_names)} dimensões ({n_audio} áudio + {n_tags} tags TF-IDF)")
    print("\nTop 10 faixas por peso de preferência atual (recency_score + curadoria):")
    show_cols = [c for c in ["artist", "title", "playcount", "recent_playcount", "recency_score", "preference_weight", "source"] if c in vec_df.columns]
    print(vec_df.sort_values("preference_weight", ascending=False)[show_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
