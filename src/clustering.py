"""Clusterização de 'Vibes' com K-Means, HDBSCAN e projeção PCA"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from src.features import DEFAULT_VECTORS_PATH
from src.pipeline import DEFAULT_MASTER_PATH, save_parquet_atomic

logger = logging.getLogger(__name__)

DEFAULT_CLUSTERS_PATH = Path("data/processed/vibe_clusters.parquet")
DEFAULT_CENTROIDS_PATH = Path("data/processed/vibe_centroids.joblib")


def extract_vector_columns(vec_df: pd.DataFrame) -> list[str]:
    """Retorna as colunas de features vetorizadas (`audio__*` e `tag__*`)"""
    return [c for c in vec_df.columns if c.startswith("audio__") or c.startswith("tag__")]


def evaluate_kmeans_range(
    X: np.ndarray,
    *,
    k_range: range | list[int] = range(3, 9),
    sample_weight: np.ndarray | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Avalia K-Means para vários valores de K usando Silhouette Score (cosseno) e inércia"""
    rows: list[dict[str, Any]] = []
    n_samples = X.shape[0]
    for k in k_range:
        if k < 2 or k >= n_samples:
            continue
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(X, sample_weight=sample_weight)
        sil = float(silhouette_score(X, labels, metric="cosine"))
        rows.append(
            {
                "k": int(k),
                "silhouette_cosine": round(sil, 4),
                "inertia": round(float(km.inertia_), 3),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans_vibes(
    X: np.ndarray,
    *,
    n_clusters: int | None = None,
    k_range: range | list[int] = range(3, 9),
    sample_weight: np.ndarray | None = None,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, pd.DataFrame]:
    """Ajusta K-Means (escolhendo o melhor K por Silhouette se `n_clusters=None`)

    Retorna `(labels, normalized_centroids, silhouette, k_eval_df)`
    """
    k_eval_df = evaluate_kmeans_range(
        X, k_range=k_range, sample_weight=sample_weight, random_state=random_state
    )
    if n_clusters is None:
        if k_eval_df.empty:
            best_k = min(3, max(2, X.shape[0] - 1))
        else:
            best_k = int(k_eval_df.sort_values("silhouette_cosine", ascending=False).iloc[0]["k"])
    else:
        best_k = int(n_clusters)

    km = KMeans(n_clusters=best_k, n_init=20, random_state=random_state)
    labels = km.fit_predict(X, sample_weight=sample_weight)
    centroids = normalize(km.cluster_centers_, norm="l2")
    sil = float(silhouette_score(X, labels, metric="cosine")) if len(set(labels)) > 1 else 0.0
    return labels, centroids, round(sil, 4), k_eval_df


def fit_hdbscan_vibes(
    X: np.ndarray,
    *,
    min_cluster_size: int = 12,
    min_samples: int | None = 5,
) -> tuple[np.ndarray, float | None, float]:
    """Aplica HDBSCAN sobre vetores L2-normalizados (euclidiana == cosseno monotônico)

    Retorna `(labels, silhouette_non_noise, noise_ratio)`
    """
    eff_min_cluster = min(min_cluster_size, max(2, X.shape[0] // 4))
    eff_min_samples = min(min_samples, eff_min_cluster) if min_samples is not None else None

    model = HDBSCAN(
        min_cluster_size=eff_min_cluster,
        min_samples=eff_min_samples,
        metric="euclidean",
        copy=True,
    )
    labels = model.fit_predict(X)
    noise_ratio = float(np.mean(labels == -1))

    valid_mask = labels >= 0
    unique_valid = set(labels[valid_mask].tolist())
    sil: float | None = None
    if len(unique_valid) >= 2 and int(valid_mask.sum()) > len(unique_valid):
        sil = round(float(silhouette_score(X[valid_mask], labels[valid_mask], metric="cosine")), 4)

    return labels, sil, round(noise_ratio, 4)


def compute_pca_projection(
    X: np.ndarray,
    *,
    n_components: int = 2,
    random_state: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Projeta os vetores de alta dimensão para 2D via PCA para visualização"""
    n_comp = min(n_components, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_comp, random_state=random_state)
    coords = pca.fit_transform(X)
    explained = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    return coords, explained


def summarize_vibe_clusters(
    tracks_df: pd.DataFrame,
    X: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    *,
    top_central: int = 5,
) -> list[dict[str, Any]]:
    """Gera resumo interpretável de cada cluster: nome da vibe, tags dominantes, BPM/RMS médios e faixas centrais"""
    summaries: list[dict[str, Any]] = []
    sims_to_centroids = cosine_similarity(X, centroids)

    for cid in sorted(set(int(c) for c in labels)):
        mask = labels == cid
        idxs = np.where(mask)[0]
        sub = tracks_df.iloc[idxs]
        weights = (
            sub["preference_weight"].fillna(1.0).to_numpy(dtype=np.float64)
            if "preference_weight" in sub.columns
            else np.ones(len(sub), dtype=np.float64)
        )

        # Tags dominantes ponderadas pelo peso de preferência atual
        tag_scores: Counter[str] = Counter()
        if "tags" in sub.columns:
            for raw_tags, w in zip(sub["tags"].fillna(""), weights):
                for tag in str(raw_tags).split(","):
                    clean = tag.strip().lower()
                    if clean:
                        tag_scores[clean] += float(w)

        top_tags = [t for t, _ in tag_scores.most_common(4)]
        label_suffix = " / ".join(t.title() for t in top_tags[:3]) if top_tags else "Perfil Acústico"
        vibe_name = f"Vibe {cid + 1}: {label_suffix}"

        # Faixas mais centrais (maior similaridade de cosseno ao centróide do cluster)
        cluster_sims = sims_to_centroids[idxs, cid]
        order = np.argsort(cluster_sims)[::-1][:top_central]
        central_tracks = [
            {
                "artist": str(sub.iloc[pos].get("artist") or "Desconhecido"),
                "title": str(sub.iloc[pos].get("title") or "Sem título"),
                "similarity": round(float(cluster_sims[pos]), 3),
            }
            for pos in order
        ]

        mean_bpm = round(float(sub["bpm"].mean()), 1) if "bpm" in sub.columns and sub["bpm"].notna().any() else None
        mean_rms = round(float(sub["rms_mean"].mean()), 3) if "rms_mean" in sub.columns and sub["rms_mean"].notna().any() else None

        summaries.append(
            {
                "cluster_id": cid,
                "vibe_name": vibe_name,
                "n_tracks": int(len(sub)),
                "top_tags": top_tags,
                "mean_bpm": mean_bpm,
                "mean_rms": mean_rms,
                "central_tracks": central_tracks,
            }
        )

    return summaries


def run_vibe_clustering(
    vectors_path: str | Path = DEFAULT_VECTORS_PATH,
    master_path: str | Path | None = DEFAULT_MASTER_PATH,
    *,
    n_clusters: int | None = None,
    k_range: range | list[int] = range(3, 9),
    hdbscan_min_cluster_size: int = 12,
    clusters_out_path: str | Path | None = DEFAULT_CLUSTERS_PATH,
    centroids_out_path: str | Path | None = DEFAULT_CENTROIDS_PATH,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Executa o pipeline completo de clusterização de vibes (K-Means + HDBSCAN + PCA) e persiste os artefatos"""
    vec_df = pd.read_parquet(vectors_path)
    feat_cols = extract_vector_columns(vec_df)
    if not feat_cols:
        raise ValueError(f"Nenhuma coluna vetorizada encontrada em {vectors_path}.")

    # Enriquecimento leve com BPM/RMS do master (se disponível) para interpretação dos clusters
    meta_df = vec_df.copy()
    if master_path and Path(master_path).exists() and "track_id" in meta_df.columns:
        master = pd.read_parquet(master_path)
        extra_cols = [
            c
            for c in ["bpm", "rms_mean", "spectral_centroid_mean"]
            if c in master.columns and c not in meta_df.columns
        ]
        if extra_cols:
            meta_df = meta_df.merge(
                master[["track_id", *extra_cols]].drop_duplicates("track_id"),
                on="track_id",
                how="left",
            )

    X = vec_df[feat_cols].to_numpy(dtype=np.float64)
    X = normalize(X, norm="l2")
    weights = (
        vec_df["preference_weight"].fillna(1.0).to_numpy(dtype=np.float64)
        if "preference_weight" in vec_df.columns
        else None
    )

    km_labels, centroids, km_sil, k_eval_df = fit_kmeans_vibes(
        X,
        n_clusters=n_clusters,
        k_range=k_range,
        sample_weight=weights,
        random_state=random_state,
    )
    hdb_labels, hdb_sil, hdb_noise = fit_hdbscan_vibes(
        X,
        min_cluster_size=hdbscan_min_cluster_size,
    )
    coords, pca_var = compute_pca_projection(X, n_components=2, random_state=random_state)
    summaries = summarize_vibe_clusters(meta_df, X, km_labels, centroids)
    name_map = {s["cluster_id"]: s["vibe_name"] for s in summaries}

    sims = cosine_similarity(X, centroids)
    sim_to_own = [round(float(sims[i, km_labels[i]]), 4) for i in range(len(km_labels))]

    keep_meta = [
        c
        for c in [
            "track_id",
            "artist",
            "title",
            "album",
            "source",
            "playcount",
            "recent_playcount",
            "recency_score",
            "preference_weight",
            "tags",
            "bpm",
            "rms_mean",
        ]
        if c in meta_df.columns
    ]
    out_df = meta_df[keep_meta].copy().reset_index(drop=True)
    out_df["cluster_id"] = km_labels.astype(int)
    out_df["vibe_name"] = [name_map[int(c)] for c in km_labels]
    out_df["centroid_similarity"] = sim_to_own
    out_df["hdbscan_cluster"] = hdb_labels.astype(int)
    out_df["pca_x"] = coords[:, 0]
    out_df["pca_y"] = coords[:, 1] if coords.shape[1] > 1 else 0.0

    artifacts: dict[str, Any] = {
        "n_clusters": int(centroids.shape[0]),
        "centroids": centroids,
        "feature_names": feat_cols,
        "vibe_summaries": summaries,
        "kmeans_silhouette": km_sil,
        "k_eval": k_eval_df.to_dict(orient="records"),
        "hdbscan_silhouette": hdb_sil,
        "hdbscan_noise_ratio": hdb_noise,
        "hdbscan_n_clusters": int(len({int(c) for c in hdb_labels if c >= 0})),
        "pca_explained_variance": pca_var,
    }

    if clusters_out_path:
        save_parquet_atomic(out_df, clusters_out_path)
        logger.info("Clusters salvos em %s (%d faixas, %d vibes).", clusters_out_path, len(out_df), centroids.shape[0])

    if centroids_out_path:
        c_out = Path(centroids_out_path)
        c_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifacts, c_out)
        logger.info("Centróides e métricas salvos em %s.", c_out)

    return out_df, artifacts


def main() -> None:
    """CLI: `python -m src.clustering [--k 5]`"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Clusterização de 'Vibes' (K-Means + HDBSCAN + PCA) a partir dos vetores da biblioteca."
    )
    parser.add_argument("--vectors", type=str, default=str(DEFAULT_VECTORS_PATH), help=f"Vetores Parquet (padrão: {DEFAULT_VECTORS_PATH}).")
    parser.add_argument("--k", type=int, default=None, help="Número fixo de clusters K-Means (padrão: automático via Silhouette Score).")
    parser.add_argument("--hdbscan-min-size", type=int, default=12, help="min_cluster_size do HDBSCAN (padrão: 12).")
    args = parser.parse_args()

    out_df, artifacts = run_vibe_clustering(
        vectors_path=args.vectors,
        n_clusters=args.k,
        hdbscan_min_cluster_size=args.hdbscan_min_size,
    )

    print(f"\n=== Avaliação K-Means (Silhouette Cosseno) ===")
    print(pd.DataFrame(artifacts["k_eval"]).to_string(index=False))
    print(
        f"\nModelo escolhido: K-Means (K={artifacts['n_clusters']}, Silhouette={artifacts['kmeans_silhouette']:.4f}) "
        f"| HDBSCAN ({artifacts['hdbscan_n_clusters']} clusters, Silhouette={artifacts['hdbscan_silhouette']}, ruído={artifacts['hdbscan_noise_ratio']*100:.1f}%)"
    )
    print(f"PCA 2D variância explicada: {sum(artifacts['pca_explained_variance'])*100:.1f}% ({artifacts['pca_explained_variance']})")

    print("\n=== Perfis das 'Vibes' Descobertas ===")
    for s in artifacts["vibe_summaries"]:
        central = ", ".join(f"{t['artist']} - {t['title']}" for t in s["central_tracks"][:3])
        print(f"\n[{s['vibe_name']}] ({s['n_tracks']} faixas | BPM médio: {s['mean_bpm']} | RMS médio: {s['mean_rms']})")
        print(f"  Faixas centrais: {central}")


if __name__ == "__main__":
    main()
