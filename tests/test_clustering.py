"""Testes unitários para clusterização de 'Vibes' (K-Means + HDBSCAN + PCA)"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.clustering import (
    compute_pca_projection,
    evaluate_kmeans_range,
    fit_hdbscan_vibes,
    fit_kmeans_vibes,
    run_vibe_clustering,
)


def _make_clustered_vectors(n_per_group: int = 12) -> pd.DataFrame:
    """Cria 3 grupos sintéticos bem separados para validar K-Means, HDBSCAN e resumos"""
    rng = np.random.default_rng(7)
    centers = [
        np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
    ]
    tags_by_group = [
        "pop, electropop, dance-pop",
        "indie pop, dream pop, shoegaze",
        "classic rock, british, rock",
    ]
    rows = []
    idx = 0
    for g_id, center in enumerate(centers):
        for j in range(n_per_group):
            vec = center + rng.normal(0, 0.08, size=center.shape)
            vec = vec / np.linalg.norm(vec)
            rows.append(
                {
                    "track_id": f"tid_{idx}",
                    "artist": f"Artist_{g_id}_{j}",
                    "title": f"Track_{g_id}_{j}",
                    "tags": tags_by_group[g_id],
                    "playcount": 10 + j,
                    "preference_weight": 1.0,
                    "audio__bpm": float(vec[0]),
                    "audio__rms_mean": float(vec[1]),
                    "audio__zcr_mean": float(vec[2]),
                    "tag__pop": float(vec[3]),
                    "tag__indie": float(vec[4]),
                    "tag__rock": float(vec[5]),
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_kmeans_hdbscan_and_pca_on_synthetic_vibes() -> None:
    df = _make_clustered_vectors(12)
    feat_cols = [c for c in df.columns if c.startswith("audio__") or c.startswith("tag__")]
    X = df[feat_cols].to_numpy(dtype=np.float64)

    k_eval = evaluate_kmeans_range(X, k_range=[2, 3, 4])
    assert list(k_eval["k"]) == [2, 3, 4]

    labels, centroids, sil, _ = fit_kmeans_vibes(X, k_range=[2, 3, 4])
    assert centroids.shape == (3, len(feat_cols))
    assert sil > 0.75
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-5)

    hdb_labels, hdb_sil, noise = fit_hdbscan_vibes(X, min_cluster_size=5, min_samples=3)
    assert len(hdb_labels) == len(df)
    assert hdb_sil is not None and hdb_sil > 0.7
    assert noise < 0.1

    coords, var = compute_pca_projection(X, n_components=2)
    assert coords.shape == (len(df), 2)
    assert sum(var) > 0.8


def test_run_vibe_clustering_persists_clusters_and_centroids(tmp_path: Path) -> None:
    vec_df = _make_clustered_vectors(10)
    vec_path = tmp_path / "track_vectors.parquet"
    vec_df.to_parquet(vec_path, index=False)

    clusters_out = tmp_path / "vibe_clusters.parquet"
    centroids_out = tmp_path / "vibe_centroids.joblib"

    out_df, artifacts = run_vibe_clustering(
        vectors_path=vec_path,
        master_path=None,
        k_range=[2, 3, 4],
        hdbscan_min_cluster_size=5,
        clusters_out_path=clusters_out,
        centroids_out_path=centroids_out,
    )

    assert clusters_out.exists()
    assert centroids_out.exists()
    assert len(out_df) == len(vec_df)
    assert {"cluster_id", "vibe_name", "centroid_similarity", "hdbscan_cluster", "pca_x", "pca_y"}.issubset(
        out_df.columns
    )

    loaded = joblib.load(centroids_out)
    assert loaded["n_clusters"] == 3
    assert len(loaded["vibe_summaries"]) == 3
    for summary in loaded["vibe_summaries"]:
        assert len(summary["central_tracks"]) == 5
