"""Pipeline incremental e persistência unificada da Camada 1"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from src.audio_features import (
    AUDIO_FEATURE_COLUMNS,
    DEFAULT_OUTPUT_PATH as DEFAULT_MP3_FEATURES_PATH,
    extract_track_audio_features,
)
from src.external_apis import (
    DEFAULT_ARTIST_TAGS_CACHE,
    enrich_dataframe_with_tags,
)
from src.ingestion import (
    DEFAULT_EXPORTIFY_DIR,
    DEFAULT_SCROBBLES_DIR,
    DEFAULT_UNIFIED_OUTPUT,
    UNIFIED_COLUMNS,
    _merge_sources,
    build_unified_library,
    generate_track_id,
)

logger = logging.getLogger(__name__)

DEFAULT_MASTER_PATH = Path("data/processed/library_master.parquet")

MASTER_EXTRA_COLUMNS = (
    ["file_hash", "tags", "tag_source", "artist_country_code", "artist_country", "artist_origin"]
    + AUDIO_FEATURE_COLUMNS
    + ["audio_source", "preview_url"]
)
MASTER_COLUMNS = UNIFIED_COLUMNS + [
    col for col in MASTER_EXTRA_COLUMNS if col not in UNIFIED_COLUMNS
]


def compute_file_hash(file_path: str | Path | None) -> str | None:
    """Calcula um hash SHA-256 (16 hex) do conteúdo de um arquivo local, se acessível"""
    if not file_path or (isinstance(file_path, float) and pd.isna(file_path)):
        return None
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]
    except OSError as exc:
        logger.warning("Não foi possível calcular hash de %s: %s", path, exc)
        return None


def save_parquet_atomic(df: pd.DataFrame, output_path: str | Path) -> None:
    """Salva DataFrame em Parquet de forma atômica para evitar corrupção em interrupções"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)


def _ensure_master_schema(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        empty = pd.DataFrame(columns=MASTER_COLUMNS)
        empty["year"] = empty["year"].astype("Int64")
        empty["playcount"] = empty["playcount"].astype("Int64")
        empty["recent_playcount"] = empty["recent_playcount"].astype("Int64")
        empty["duration"] = empty["duration"].astype("float64")
        empty["recency_score"] = empty["recency_score"].astype("float64")
        for col in AUDIO_FEATURE_COLUMNS:
            empty[col] = empty[col].astype("float64")
        return empty

    work = df.copy()
    for col in MASTER_COLUMNS:
        if col not in work.columns:
            work[col] = None

    work["year"] = pd.to_numeric(work["year"], errors="coerce").astype("Int64")
    work["playcount"] = pd.to_numeric(work["playcount"], errors="coerce").fillna(1).astype("Int64")
    work["recent_playcount"] = pd.to_numeric(work["recent_playcount"], errors="coerce").fillna(0).astype("Int64")
    work["duration"] = pd.to_numeric(work["duration"], errors="coerce").astype("float64")
    work["recency_score"] = pd.to_numeric(work["recency_score"], errors="coerce").fillna(0.0).astype("float64")
    for col in AUDIO_FEATURE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce").astype("float64")

    return work[MASTER_COLUMNS].reset_index(drop=True)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return bool(pd.isna(value))


def merge_incremental_library(
    existing_df: pd.DataFrame | None,
    incoming_df: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Mescla faixas novas em um dataset master existente usando `track_id`

    Faixas já existentes preservam features acústicas e tags já calculadas, atualizando
    apenas `source`, `playcount` (maior valor) e metadados eventualmente faltantes
    Retorna `(merged_df, num_new_tracks)`
    """
    base = _ensure_master_schema(existing_df)
    incoming = _ensure_master_schema(incoming_df)

    if base.empty:
        return incoming, len(incoming)
    if incoming.empty:
        return base, 0

    records_by_id: dict[str, dict[str, Any]] = {
        str(row["track_id"]): row
        for row in base.to_dict(orient="records")
        if not _is_missing(row.get("track_id"))
    }
    new_count = 0

    for row in incoming.to_dict(orient="records"):
        tid = str(row.get("track_id") or "")
        if not tid:
            continue

        if tid not in records_by_id:
            records_by_id[tid] = row
            new_count += 1
            continue

        existing = records_by_id[tid]
        existing["source"] = _merge_sources(existing.get("source", ""), row.get("source", ""))

        old_pc = int(existing["playcount"]) if not _is_missing(existing.get("playcount")) else 1
        new_pc = int(row["playcount"]) if not _is_missing(row.get("playcount")) else 1
        existing["playcount"] = max(old_pc, new_pc)

        old_rpc = int(existing["recent_playcount"]) if not _is_missing(existing.get("recent_playcount")) else 0
        new_rpc = int(row["recent_playcount"]) if not _is_missing(row.get("recent_playcount")) else 0
        existing["recent_playcount"] = max(old_rpc, new_rpc)

        old_rs = float(existing["recency_score"]) if not _is_missing(existing.get("recency_score")) else 0.0
        new_rs = float(row["recency_score"]) if not _is_missing(row.get("recency_score")) else 0.0
        existing["recency_score"] = max(old_rs, new_rs)

        old_lp = str(existing.get("last_played_at") or "")
        new_lp = str(row.get("last_played_at") or "")
        if new_lp > old_lp:
            existing["last_played_at"] = new_lp

        fill_fields = (
            [
                "artist",
                "album",
                "year",
                "genre",
                "duration",
                "file_path",
                "file_hash",
                "tags",
                "tag_source",
                "artist_country_code",
                "artist_country",
                "artist_origin",
            ]
            + AUDIO_FEATURE_COLUMNS
            + ["audio_source", "preview_url"]
        )
        for field in fill_fields:
            if _is_missing(existing.get(field)) and not _is_missing(row.get(field)):
                existing[field] = row[field]

    merged = _ensure_master_schema(pd.DataFrame(list(records_by_id.values())))
    return merged, new_count


def _bootstrap_from_existing_caches(
    master_df: pd.DataFrame,
    *,
    mp3_features_path: Path | None = DEFAULT_MP3_FEATURES_PATH,
    tagged_parquet_path: Path | None = DEFAULT_UNIFIED_OUTPUT,
) -> pd.DataFrame:
    """Importa features acústicas e tags já processadas em caches anteriores sem retrabalho"""
    if master_df.empty:
        return master_df

    work = master_df.copy()

    if mp3_features_path and mp3_features_path.exists():
        mp3_df = pd.read_parquet(mp3_features_path)
        if not mp3_df.empty and "bpm" in mp3_df.columns:
            if "track_id" not in mp3_df.columns:
                mp3_df["track_id"] = [
                    generate_track_id(a, t)
                    for a, t in zip(mp3_df.get("artist", []), mp3_df.get("title", []))
                ]
            audio_cols = [c for c in AUDIO_FEATURE_COLUMNS + ["audio_source", "preview_url"] if c in mp3_df.columns]
            by_tid = mp3_df.dropna(subset=["track_id"]).drop_duplicates("track_id").set_index("track_id")
            by_path = (
                mp3_df.dropna(subset=["file_path"]).drop_duplicates("file_path").set_index("file_path")
                if "file_path" in mp3_df.columns
                else pd.DataFrame()
            )

            restored = 0
            for idx, row in work.iterrows():
                if not _is_missing(row.get("bpm")):
                    continue
                match = None
                tid = row.get("track_id")
                fp = row.get("file_path")
                if tid in by_tid.index:
                    match = by_tid.loc[tid]
                elif not by_path.empty and fp in by_path.index:
                    match = by_path.loc[fp]

                if match is not None:
                    for col in audio_cols:
                        work.at[idx, col] = match[col]
                    restored += 1
            if restored:
                logger.info("Reaproveitadas features acústicas de %d faixas de %s.", restored, mp3_features_path)

    if tagged_parquet_path and tagged_parquet_path.exists():
        tagged_df = pd.read_parquet(tagged_parquet_path)
        if not tagged_df.empty and "tags" in tagged_df.columns and "track_id" in tagged_df.columns:
            by_tid = tagged_df.dropna(subset=["track_id"]).drop_duplicates("track_id").set_index("track_id")
            restored_tags = 0
            for idx, row in work.iterrows():
                if not _is_missing(row.get("tags")):
                    continue
                tid = row.get("track_id")
                if tid in by_tid.index and not _is_missing(by_tid.at[tid, "tags"]):
                    work.at[idx, "tags"] = by_tid.at[tid, "tags"]
                    if "tag_source" in by_tid.columns:
                        work.at[idx, "tag_source"] = by_tid.at[tid, "tag_source"]
                    restored_tags += 1
            if restored_tags:
                logger.info("Reaproveitadas tags semânticas de %d faixas de %s.", restored_tags, tagged_parquet_path)

    return _ensure_master_schema(work)


def _priority_sort_indices(df: pd.DataFrame) -> list[int]:
    """Ordena índices priorizando MP3 > Exportify > maior playcount"""
    def _rank(row: pd.Series) -> tuple[int, int]:
        src = str(row.get("source") or "")
        if "mp3" in src:
            tier = 0
        elif "exportify" in src:
            tier = 1
        else:
            tier = 2
        pc = int(row["playcount"]) if not _is_missing(row.get("playcount")) else 0
        return (tier, -pc)

    scored = [(_rank(row), idx) for idx, row in df.iterrows()]
    scored.sort(key=lambda item: item[0])
    return [idx for _, idx in scored]


def run_incremental_pipeline(
    *,
    master_path: str | Path = DEFAULT_MASTER_PATH,
    mp3_dir: str | Path | None = None,
    mp3_features_path: str | Path | None = DEFAULT_MP3_FEATURES_PATH,
    exportify_dir: str | Path | None = DEFAULT_EXPORTIFY_DIR,
    scrobbles_dir: str | Path | None = DEFAULT_SCROBBLES_DIR,
    min_scrobbles: int = 3,
    listenbrainz_username: str | None = None,
    artist_cache_path: str | Path | None = DEFAULT_ARTIST_TAGS_CACHE,
    enrich_tags: bool = True,
    max_artists: int | None = None,
    extract_audio: bool = True,
    use_deezer_fallback: bool = True,
    max_audio: int | None = None,
    checkpoint_every: int = 25,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Executa o pipeline completo da Camada 1 de forma incremental e salva `library_master.parquet`"""
    master_file = Path(master_path)
    existing_df = pd.read_parquet(master_file) if master_file.exists() else None
    existing_count = len(existing_df) if existing_df is not None else 0

    incoming_df = build_unified_library(
        mp3_dir=mp3_dir,
        mp3_parquet_path=mp3_features_path,
        exportify_dir=exportify_dir,
        scrobbles_dir=scrobbles_dir,
        min_scrobbles=min_scrobbles,
        listenbrainz_username=listenbrainz_username,
        output_path=None,
    )

    # Calcula file_hash para MP3s locais acessíveis
    if not incoming_df.empty and "file_path" in incoming_df.columns:
        incoming_df["file_hash"] = incoming_df["file_path"].map(compute_file_hash)

    master_df, new_tracks = merge_incremental_library(existing_df, incoming_df)
    master_df = _bootstrap_from_existing_caches(
        master_df,
        mp3_features_path=Path(mp3_features_path) if mp3_features_path else None,
        tagged_parquet_path=DEFAULT_UNIFIED_OUTPUT,
    )

    tags_added = 0
    if enrich_tags and not master_df.empty:
        missing_tag_mask = master_df["tags"].isna() | (master_df["tags"].astype(str).str.strip() == "")
        missing_tag_df = master_df[missing_tag_mask]
        if not missing_tag_df.empty:
            logger.info("Enriquecendo tags apenas para %d faixas inéditas/sem tags...", len(missing_tag_df))
            enriched_subset = enrich_dataframe_with_tags(
                missing_tag_df,
                artist_cache_path=artist_cache_path,
                max_artists=max_artists,
                output_path=None,
            )
            for idx, row in enriched_subset.iterrows():
                if not _is_missing(row.get("tags")):
                    master_df.at[idx, "tags"] = row["tags"]
                    master_df.at[idx, "tag_source"] = row["tag_source"]
                    tags_added += 1

    audio_added = 0
    if extract_audio and not master_df.empty:
        missing_audio_df = master_df[master_df["bpm"].isna()]
        if not missing_audio_df.empty:
            ordered_indices = _priority_sort_indices(missing_audio_df)
            if max_audio is not None and max_audio > 0:
                ordered_indices = ordered_indices[:max_audio]

            logger.info(
                "Extraindo features acústicas para %d faixas pendentes (de %d sem áudio)...",
                len(ordered_indices),
                len(missing_audio_df),
            )
            with requests.Session() as session:
                for step, idx in enumerate(ordered_indices, start=1):
                    row = master_df.loc[idx]
                    dur = None if _is_missing(row.get("duration")) else float(row["duration"])
                    features = extract_track_audio_features(
                        file_path=None if _is_missing(row.get("file_path")) else row["file_path"],
                        artist=None if _is_missing(row.get("artist")) else str(row["artist"]),
                        title=None if _is_missing(row.get("title")) else str(row["title"]),
                        duration=dur,
                        use_deezer_fallback=use_deezer_fallback,
                        session=session,
                    )
                    if features is not None:
                        for key, val in features.items():
                            master_df.at[idx, key] = val
                        audio_added += 1

                    if step % 10 == 0 or step == len(ordered_indices):
                        logger.info(
                            "Progresso incremental de áudio: %d/%d (%d extraídas).",
                            step,
                            len(ordered_indices),
                            audio_added,
                        )
                    if checkpoint_every > 0 and audio_added > 0 and audio_added % checkpoint_every == 0:
                        save_parquet_atomic(_ensure_master_schema(master_df), master_file)

    master_df = _ensure_master_schema(master_df)
    save_parquet_atomic(master_df, master_file)

    stats = {
        "existing_before": existing_count,
        "new_tracks": new_tracks,
        "total_tracks": len(master_df),
        "tags_added": tags_added,
        "total_with_tags": int((master_df["tags"].fillna("").astype(str).str.strip() != "").sum()),
        "audio_added": audio_added,
        "total_with_audio": int(master_df["bpm"].notna().sum()),
    }
    logger.info("Dataset master salvo em %s (%s).", master_file, stats)
    return master_df, stats


def main() -> None:
    """CLI: `python -m src.pipeline [--max-audio 200] [--max-artists 100]`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Pipeline incremental da Camada 1: unifica fontes, enriquece tags e extrai áudio apenas para faixas inéditas."
    )
    parser.add_argument("--master", type=str, default=str(DEFAULT_MASTER_PATH), help=f"Caminho do Parquet master (padrão: {DEFAULT_MASTER_PATH}).")
    parser.add_argument("--mp3-path", type=str, default=os.getenv("MP3_LIBRARY_PATH"), help="Pasta de MP3s locais (opcional se já houver cache).")
    parser.add_argument("--exportify-dir", type=str, default=str(DEFAULT_EXPORTIFY_DIR), help=f"Pasta Exportify CSV (padrão: {DEFAULT_EXPORTIFY_DIR}).")
    parser.add_argument("--scrobbles-dir", type=str, default=str(DEFAULT_SCROBBLES_DIR), help=f"Pasta Scrobbles CSV (padrão: {DEFAULT_SCROBBLES_DIR}).")
    parser.add_argument("--min-scrobbles", type=int, default=3, help="Mínimo de scrobbles por faixa (padrão: 3).")
    parser.add_argument("--listenbrainz-user", type=str, default=os.getenv("LISTENBRAINZ_USERNAME"), help="Usuário público do ListenBrainz.")
    parser.add_argument("--skip-tags", action="store_true", help="Pula enriquecimento de tags do MusicBrainz.")
    parser.add_argument("--max-artists", type=int, default=None, help="Limite de novos artistas para consultar tags nesta execução.")
    parser.add_argument("--skip-audio", action="store_true", help="Pula extração acústica de faixas pendentes.")
    parser.add_argument("--no-deezer", action="store_true", help="Desativa fallback de preview da Deezer.")
    parser.add_argument("--max-audio", type=int, default=None, help="Limite de faixas pendentes para extrair áudio nesta execução.")
    args = parser.parse_args()

    df, stats = run_incremental_pipeline(
        master_path=args.master,
        mp3_dir=args.mp3_path,
        exportify_dir=args.exportify_dir,
        scrobbles_dir=args.scrobbles_dir,
        min_scrobbles=args.min_scrobbles,
        listenbrainz_username=args.listenbrainz_user,
        enrich_tags=not args.skip_tags,
        max_artists=args.max_artists,
        extract_audio=not args.skip_audio,
        use_deezer_fallback=not args.no_deezer,
        max_audio=args.max_audio,
    )

    print(f"\n=== Resumo da Sincronização Incremental ({args.master}) ===")
    print(f"Faixas antes: {stats['existing_before']} | Novas adicionadas: {stats['new_tracks']} | Total: {stats['total_tracks']}")
    print(f"Com tags semânticas: {stats['total_with_tags']}/{stats['total_tracks']} (+{stats['tags_added']} nesta execução)")
    print(f"Com features acústicas: {stats['total_with_audio']}/{stats['total_tracks']} (+{stats['audio_added']} nesta execução)")
    if not df.empty:
        print("\nDistribuição por fonte:")
        print(df["source"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
