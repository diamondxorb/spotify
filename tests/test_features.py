"""Testes unitários para Engenharia de Features e Vetorização reprodutível"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.audio_features import AUDIO_FEATURE_COLUMNS
from src.features import (
    compute_track_weights,
    fit_transform_library,
    get_pipeline_feature_names,
    transform_candidates,
)


def _make_sample_library(n: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    tag_pool = [
        "pop, electropop, dance-pop",
        "indie pop, dream pop, alternative",
        "rock, classic rock, british",
        "k-pop, pop, dance-pop",
    ]
    sources = ["mp3,scrobbles", "scrobbles,exportify", "scrobbles", "mp3"]
    for i in range(n):
        row = {
            "track_id": f"tid_{i}",
            "artist": f"Artist {i}",
            "title": f"Song {i}",
            "album": f"Album {i}",
            "source": sources[i % len(sources)],
            "playcount": 10 + i * 5,
            "recent_playcount": i * 3,
            "recency_score": float(i * 2.5),
            "tags": tag_pool[i % len(tag_pool)],
        }
        for col in AUDIO_FEATURE_COLUMNS:
            row[col] = float(rng.uniform(0.1, 150.0))
        rows.append(row)
    return pd.DataFrame(rows)


def test_fit_transform_library_saves_reproducible_pipeline_and_vectors(tmp_path: Path) -> None:
    lib_df = _make_sample_library(10)
    pipe_path = tmp_path / "feature_pipeline.joblib"
    vec_path = tmp_path / "track_vectors.parquet"

    pipeline, vec_df = fit_transform_library(
        lib_df,
        audio_weight=0.65,
        min_tag_df=1,
        pipeline_path=pipe_path,
        vectors_path=vec_path,
    )

    assert pipe_path.exists()
    assert vec_path.exists()
    assert len(vec_df) == 10

    feat_names = get_pipeline_feature_names(pipeline)
    assert len(feat_names) > len(AUDIO_FEATURE_COLUMNS)
    assert "preference_weight" in vec_df.columns

    # Cada vetor final deve estar L2-normalizado (norma ~ 1.0)
    mat = vec_df[feat_names].to_numpy(dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # Transformar candidatas inéditas carregando o .joblib do disco deve gerar a mesma dimensão e norma 1.0
    candidates = _make_sample_library(3)
    candidates.loc[1, "tags"] = "tag_inexistente_no_treino"
    candidates.loc[2, "bpm"] = np.nan  # testa imputação de mediana

    cand_mat = transform_candidates(candidates, pipeline_path=pipe_path)
    assert cand_mat.shape == (3, len(feat_names))
    assert np.all(np.isfinite(cand_mat))
    assert np.allclose(np.linalg.norm(cand_mat, axis=1), 1.0, atol=1e-5)


def test_compute_track_weights_prioritizes_recent_and_curated_mp3() -> None:
    df = pd.DataFrame(
        [
            {"source": "scrobbles", "playcount": 100, "recency_score": 0.2},
            {"source": "mp3,scrobbles", "playcount": 30, "recency_score": 25.0},
        ]
    )
    weights = compute_track_weights(df)
    assert len(weights) == 2
    assert weights[1] > weights[0] * 3
    assert np.isclose(np.mean(weights), 1.0, atol=1e-6)
