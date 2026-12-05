"""Pipeline de extração acústica com librosa + fallback para previews da Deezer"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.external_apis import download_deezer_preview, search_deezer_preview
from src.ingestion import scan_mp3_library

logger = logging.getLogger(__name__)

TARGET_SR = 22050
CLIP_DURATION = 30.0
N_MFCC = 13
N_CHROMA = 12
MIN_SIGNAL_SECONDS = 0.5

DEFAULT_OUTPUT_PATH = Path("data/processed/mp3_audio_features.parquet")

AUDIO_FEATURE_COLUMNS = (
    [
        "bpm",
        "rms_mean",
        "rms_std",
        "spectral_centroid_mean",
        "spectral_centroid_std",
        "zcr_mean",
        "zcr_std",
    ]
    + [f"mfcc_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"chroma_{i}_mean" for i in range(1, N_CHROMA + 1)]
)


def compute_central_clip_window(
    total_duration: float | None,
    clip_duration: float = CLIP_DURATION,
) -> tuple[float, float | None]:
    """Calcula `(offset, duration)` para recortar o trecho central de `clip_duration` segundos

    Garante comparabilidade direta entre MP3s locais completos e previews de 30s da Deezer
    """
    if total_duration is None or total_duration <= 0:
        return 0.0, clip_duration
    if total_duration <= clip_duration:
        return 0.0, None
    offset = round((total_duration - clip_duration) / 2.0, 3)
    return offset, clip_duration


def extract_features_from_signal(y: np.ndarray, sr: int = TARGET_SR) -> dict[str, float] | None:
    """Extrai descritores acústicos a partir de um sinal mono já carregado"""
    if y is None or y.size < int(sr * MIN_SIGNAL_SECONDS):
        return None
    if not np.any(y):
        return None

    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.asarray(tempo).reshape(-1)[0])

    rms = librosa.feature.rms(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    features: dict[str, float] = {
        "bpm": round(bpm, 2),
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_centroid_std": float(np.std(centroid)),
        "zcr_mean": float(np.mean(zcr)),
        "zcr_std": float(np.std(zcr)),
    }

    for idx in range(N_MFCC):
        features[f"mfcc_{idx + 1}_mean"] = float(np.mean(mfccs[idx]))

    for idx in range(N_CHROMA):
        features[f"chroma_{idx + 1}_mean"] = float(np.mean(chroma[idx]))

    return features


def extract_features_from_audio_file(
    audio_path: str | Path,
    *,
    sr: int = TARGET_SR,
    clip_duration: float = CLIP_DURATION,
    known_duration: float | None = None,
) -> dict[str, float] | None:
    """Carrega o trecho central de 30s de um arquivo de áudio na taxa `sr` e extrai features"""
    path = Path(audio_path)
    if not path.exists() or not path.is_file():
        logger.warning("Arquivo de áudio não encontrado: %s", path)
        return None

    try:
        total_duration = known_duration
        if total_duration is None or total_duration <= 0:
            total_duration = float(librosa.get_duration(path=str(path)))

        offset, duration = compute_central_clip_window(
            total_duration, clip_duration=clip_duration
        )
        y, loaded_sr = librosa.load(
            str(path),
            sr=sr,
            mono=True,
            offset=offset,
            duration=duration,
        )
        return extract_features_from_signal(y, sr=int(loaded_sr))
    except Exception as exc:
        logger.warning("Erro ao extrair features acústicas de %s: %s", path, exc)
        return None


def extract_track_audio_features(
    *,
    file_path: str | Path | None = None,
    artist: str | None = None,
    title: str | None = None,
    duration: float | None = None,
    use_deezer_fallback: bool = True,
    preview_cache_dir: str | Path | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any] | None:
    """Extrai features acústicas de uma faixa via MP3 local ou fallback de preview da Deezer"""
    local_path = Path(file_path) if file_path else None
    if local_path and local_path.exists() and local_path.is_file():
        features = extract_features_from_audio_file(
            local_path,
            known_duration=duration,
        )
        if features is not None:
            return {
                **features,
                "audio_source": "local_mp3",
                "preview_url": None,
            }

    if not use_deezer_fallback:
        return None

    preview_url = search_deezer_preview(artist=artist, title=title, session=session)
    if not preview_url:
        logger.info("Sem preview disponível na Deezer para '%s - %s'.", artist, title)
        return None

    preview_path = download_deezer_preview(
        preview_url,
        cache_dir=preview_cache_dir,
        session=session,
    )
    if preview_path is None:
        return None

    try:
        features = extract_features_from_audio_file(preview_path)
    finally:
        if preview_cache_dir is None and preview_path.exists():
            preview_path.unlink(missing_ok=True)

    if features is None:
        return None

    return {
        **features,
        "audio_source": "deezer_preview",
        "preview_url": preview_url,
    }


def extract_features_dataframe(
    tracks_df: pd.DataFrame,
    *,
    use_deezer_fallback: bool = True,
    preview_cache_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    checkpoint_every: int = 25,
) -> pd.DataFrame:
    """Extrai features acústicas para todas as faixas de um DataFrame de metadados

    Se `output_path` for informado:
    - Carrega faixas já processadas (por `file_path`) para evitar retrabalho
    - Salva checkpoints periódicos em `.parquet` para não perder progresso em bibliotecas grandes
    """
    out_file = Path(output_path) if output_path else None
    existing_df = pd.DataFrame()
    processed_paths: set[str] = set()
    processed_track_ids: set[str] = set()

    if out_file and out_file.exists():
        existing_df = pd.read_parquet(out_file)
        if "file_path" in existing_df.columns:
            processed_paths = set(existing_df["file_path"].dropna().astype(str))
        if "track_id" in existing_df.columns:
            processed_track_ids = set(existing_df["track_id"].dropna().astype(str))
        logger.info(
            "Cache existente carregado de %s (%d faixas já processadas).",
            out_file,
            len(existing_df),
        )

    new_rows: list[dict[str, Any]] = []
    total = len(tracks_df)
    failed = 0

    with requests.Session() as session:
        for idx, row in enumerate(tracks_df.to_dict(orient="records"), start=1):
            row_track_id = row.get("track_id")
            if pd.notna(row_track_id) and str(row_track_id) in processed_track_ids:
                continue

            row_file_path = row.get("file_path")
            if pd.notna(row_file_path) and str(row_file_path) in processed_paths:
                continue

            duration_val = row.get("duration")
            if pd.isna(duration_val):
                duration_val = None

            features = extract_track_audio_features(
                file_path=row_file_path if pd.notna(row_file_path) else None,
                artist=row.get("artist") if pd.notna(row.get("artist")) else None,
                title=row.get("title") if pd.notna(row.get("title")) else None,
                duration=float(duration_val) if duration_val is not None else None,
                use_deezer_fallback=use_deezer_fallback,
                preview_cache_dir=preview_cache_dir,
                session=session,
            )

            if features is None:
                failed += 1
                continue

            new_rows.append({**row, **features})

            if idx % 10 == 0 or idx == total:
                logger.info(
                    "Progresso acústico: %d/%d faixas avaliadas (%d novas extraídas, %d falhas).",
                    idx,
                    total,
                    len(new_rows),
                    failed,
                )

            if out_file and checkpoint_every > 0 and len(new_rows) % checkpoint_every == 0:
                _save_combined_parquet(existing_df, new_rows, out_file)

    combined_df = _combine_dataframes(existing_df, new_rows, tracks_df.columns)
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_parquet(out_file, index=False)
        logger.info("Dataset acústico salvo em %s (%d faixas).", out_file, len(combined_df))

    return combined_df


def _combine_dataframes(
    existing_df: pd.DataFrame,
    new_rows: list[dict[str, Any]],
    base_columns: pd.Index,
) -> pd.DataFrame:
    extra_cols = AUDIO_FEATURE_COLUMNS + ["audio_source", "preview_url"]
    all_cols = list(base_columns) + [c for c in extra_cols if c not in base_columns]

    if not new_rows and existing_df.empty:
        return pd.DataFrame(columns=all_cols)

    new_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame(columns=all_cols)
    if existing_df.empty:
        return new_df.reindex(columns=all_cols)
    if new_df.empty:
        return existing_df

    return pd.concat([existing_df, new_df], ignore_index=True)


def _save_combined_parquet(
    existing_df: pd.DataFrame,
    new_rows: list[dict[str, Any]],
    out_file: Path,
) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing_df, new_df], ignore_index=True) if not existing_df.empty else new_df
    combined.to_parquet(out_file, index=False)


def main() -> None:
    """CLI: `python -m src.audio_features [--path /pasta/mp3] [--output data/processed/mp3_audio_features.parquet]`"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Escaneia MP3s locais, extrai features acústicas (trecho central 30s) e salva em Parquet"
    )
    parser.add_argument(
        "--path",
        type=str,
        default=os.getenv("MP3_LIBRARY_PATH"),
        help="Pasta de MP3s (padrão: MP3_LIBRARY_PATH do .env).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Caminho do arquivo Parquet de saída (padrão: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--no-deezer",
        action="store_true",
        help="Desativa o fallback de preview na API da Deezer.",
    )
    args = parser.parse_args()

    if not args.path:
        parser.error("Informe --path ou defina MP3_LIBRARY_PATH no arquivo .env.")

    tracks_df = scan_mp3_library(args.path)
    if tracks_df.empty:
        print("Nenhum arquivo MP3 válido encontrado.")
        return

    result_df = extract_features_dataframe(
        tracks_df,
        use_deezer_fallback=not args.no_deezer,
        output_path=args.output,
    )
    print(f"\nExtração concluída! Total salvo em {args.output}: {len(result_df)} faixas.")
    if not result_df.empty:
        preview_cols = [c for c in ["artist", "title", "bpm", "rms_mean", "spectral_centroid_mean", "audio_source"] if c in result_df.columns]
        print(result_df[preview_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
