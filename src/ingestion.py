"""Scanner de biblioteca local de MP3 e extração de metadados"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv
from mutagen import MutagenError
from mutagen.easyid3 import EasyID3
from mutagen.mp3 import MP3
from rapidfuzz import fuzz

from src.external_apis import (
    fetch_listenbrainz_recent_listens,
    fetch_listenbrainz_top_recordings,
)

logger = logging.getLogger(__name__)

COLUMNS = [
    "file_path",
    "title",
    "artist",
    "album",
    "year",
    "genre",
    "duration",
    "source",
]

UNIFIED_COLUMNS = [
    "track_id",
    "artist",
    "title",
    "album",
    "year",
    "genre",
    "duration",
    "file_path",
    "source",
    "playcount",
    "recent_playcount",
    "last_played_at",
    "recency_score",
]

DEFAULT_EXPORTIFY_DIR = Path("data/raw/exportify")
DEFAULT_SCROBBLES_DIR = Path("data/raw/scrobbles")
DEFAULT_MP3_FEATURES_PARQUET = Path("data/processed/mp3_audio_features.parquet")
DEFAULT_UNIFIED_OUTPUT = Path("data/processed/unified_library.parquet")

_TRACK_PREFIX_RE = re.compile(r"^\d{1,3}\s*[-._)]\s*")
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
_NOISE_PARENS_RE = re.compile(
    r"[\(\[][^\)\]]*(remaster|feat\.?|ft\.?|featuring|deluxe|bonus|version|edit|mono|stereo|live|anniversary)[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_NOISE_SUFFIX_RE = re.compile(
    r"\s*[-–]\s*(\d{4}\s*)?(remaster(ed)?|deluxe|radio edit|single version|bonus track|feat\.?.*|ft\.?.*)$",
    re.IGNORECASE,
)
_FEAT_INLINE_RE = re.compile(r"\s+(feat\.?|ft\.?|featuring)\s+.*$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_SOURCE_PRIORITY = {"mp3": 0, "listenbrainz": 1, "scrobbles": 1, "exportify": 2}


def _first_tag(tags: Any, key: str) -> str | None:
    """Retorna o primeiro valor limpo de uma tag EasyID3, ou None"""
    if not tags:
        return None
    values = tags.get(key)
    if not values:
        return None
    if isinstance(values, (list, tuple)):
        for item in values:
            text = str(item).strip()
            if text:
                return text
        return None
    text = str(values).strip()
    return text or None


def _parse_year(raw_date: str | None) -> int | None:
    """Extrai um ano de 4 dígitos a partir da tag de data"""
    if not raw_date:
        return None
    match = _YEAR_RE.search(raw_date)
    if match:
        return int(match.group(1))
    return None


def parse_filename_fallback(file_path: Path) -> tuple[str | None, str | None]:
    """Infere (artist, title) a partir do nome do arquivo quando tags ID3 estiverem ausentes"""
    stem = file_path.stem.strip()
    if not stem:
        return None, None

    cleaned = _TRACK_PREFIX_RE.sub("", stem).strip()
    if not cleaned:
        cleaned = stem

    if " - " in cleaned:
        artist_part, title_part = cleaned.split(" - ", maxsplit=1)
        artist = artist_part.strip() or None
        title = title_part.strip() or None
        return artist, title

    return None, cleaned


def extract_mp3_metadata(file_path: Path) -> dict[str, Any] | None:
    """Extrai metadados de um único arquivo MP3

    Retorna None caso o arquivo esteja corrompido ou ilegível
    """
    try:
        audio = MP3(file_path, ID3=EasyID3)
    except (MutagenError, OSError, Exception) as exc:
        logger.warning("Arquivo ignorado (corrompido ou ilegível): %s (%s)", file_path, exc)
        return None

    tags = audio.tags
    title = _first_tag(tags, "title")
    artist = _first_tag(tags, "artist")
    album = _first_tag(tags, "album")
    year = _parse_year(_first_tag(tags, "date"))
    genre = _first_tag(tags, "genre")

    if not title or not artist:
        fallback_artist, fallback_title = parse_filename_fallback(file_path)
        if not artist:
            artist = fallback_artist
        if not title:
            title = fallback_title

    duration_raw = getattr(audio.info, "length", None)
    duration = round(float(duration_raw), 2) if duration_raw is not None else None

    return {
        "file_path": str(file_path.resolve()),
        "title": title,
        "artist": artist,
        "album": album,
        "year": year,
        "genre": genre,
        "duration": duration,
        "source": "mp3",
    }


def scan_mp3_library(root_dir: str | Path) -> pd.DataFrame:
    """Percorre recursivamente `root_dir` buscando arquivos .mp3 e retorna um DataFrame limpo"""
    root_path = Path(root_dir).expanduser()
    if not root_path.exists():
        raise FileNotFoundError(f"Pasta de MP3 não encontrada: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"O caminho informado não é um diretório: {root_path}")

    mp3_files = sorted(
        path for path in root_path.rglob("*")
        if path.is_file() and path.suffix.lower() == ".mp3"
    )

    records: list[dict[str, Any]] = []
    skipped = 0

    for mp3_path in mp3_files:
        metadata = extract_mp3_metadata(mp3_path)
        if metadata is None:
            skipped += 1
            continue
        records.append(metadata)

    logger.info(
        "Scan concluído em %s: %d arquivo(s) encontrado(s), %d lido(s), %d ignorado(s)",
        root_path,
        len(mp3_files),
        len(records),
        skipped,
    )

    if not records:
        df = pd.DataFrame(columns=COLUMNS)
    else:
        df = pd.DataFrame(records, columns=COLUMNS)

    df["year"] = df["year"].astype("Int64")
    df["duration"] = df["duration"].astype("float64")
    return df


_SPECIAL_CHAR_MAP = str.maketrans(
    {
        "ß": "ss",
        "æ": "ae",
        "œ": "oe",
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "þ": "th",
    }
)


def normalize_track_text(text: str | None) -> str:
    """Normaliza título ou artista para comparação e deduplicação fuzzy."""
    if not text or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = str(text).lower().translate(_SPECIAL_CHAR_MAP)
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = _NOISE_PARENS_RE.sub(" ", value)
    value = _NOISE_SUFFIX_RE.sub("", value)
    value = _FEAT_INLINE_RE.sub("", value)
    value = _NON_ALNUM_RE.sub(" ", value)
    return " ".join(value.split())


def generate_track_id(artist: str | None, title: str | None) -> str:
    """Gera um identificador determinístico de 16 caracteres baseado em artista + título normalizados"""
    key = f"{normalize_track_text(artist)}|{normalize_track_text(title)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {col.strip().lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def standardize_tracks_df(df: pd.DataFrame, default_source: str = "mp3") -> pd.DataFrame:
    """Padroniza qualquer DataFrame de faixas para o schema unificado (`UNIFIED_COLUMNS`)"""
    if df is None or df.empty:
        empty = pd.DataFrame(columns=UNIFIED_COLUMNS)
        empty["year"] = empty["year"].astype("Int64")
        empty["playcount"] = empty["playcount"].astype("Int64")
        empty["recent_playcount"] = empty["recent_playcount"].astype("Int64")
        empty["duration"] = empty["duration"].astype("float64")
        empty["recency_score"] = empty["recency_score"].astype("float64")
        return empty

    work = df.copy()
    for col in UNIFIED_COLUMNS:
        if col not in work.columns:
            work[col] = None

    work["source"] = work["source"].fillna(default_source).astype(str)
    work["playcount"] = pd.to_numeric(work["playcount"], errors="coerce").fillna(1).astype("Int64")
    work["recent_playcount"] = pd.to_numeric(work["recent_playcount"], errors="coerce").fillna(0).astype("Int64")
    work["year"] = pd.to_numeric(work["year"], errors="coerce").astype("Int64")
    work["duration"] = pd.to_numeric(work["duration"], errors="coerce").astype("float64")
    work["recency_score"] = pd.to_numeric(work["recency_score"], errors="coerce").fillna(0.0).astype("float64")
    work["last_played_at"] = work["last_played_at"].apply(
        lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else None
    )

    work["artist"] = work["artist"].apply(
        lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else None
    )
    work["title"] = work["title"].apply(
        lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else None
    )
    work["album"] = work["album"].apply(
        lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else None
    )
    work["genre"] = work["genre"].apply(
        lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else None
    )

    work = work[work["title"].notna()].copy()
    work["track_id"] = [
        generate_track_id(artist, title)
        for artist, title in zip(work["artist"], work["title"])
    ]

    return work[UNIFIED_COLUMNS].reset_index(drop=True)


def load_exportify_csv(csv_path: str | Path) -> pd.DataFrame:
    """Carrega um arquivo CSV exportado pelo Exportify para o schema unificado"""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {path}")

    try:
        raw_df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:
        logger.warning("Erro ao ler CSV do Exportify %s: %s", path, exc)
        return standardize_tracks_df(pd.DataFrame(), default_source="exportify")

    title_col = _pick_column(raw_df, ["Track Name", "Nome da faixa", "Title", "Song"])
    artist_col = _pick_column(
        raw_df, ["Artist Name(s)", "Nome(s) do artista", "Artist Name", "Nome do artista", "Artist"]
    )
    album_col = _pick_column(raw_df, ["Album Name", "Nome do álbum", "Album"])
    date_col = _pick_column(
        raw_df,
        [
            "Release Date",
            "Album Release Date",
            "Data de lançamento do álbum",
            "Data de lançamento",
            "Year",
        ],
    )
    dur_ms_col = _pick_column(
        raw_df, ["Duration (ms)", "Track Duration (ms)", "Duração da faixa (ms)", "Duração (ms)"]
    )
    dur_s_col = _pick_column(raw_df, ["Duration", "Duration (s)", "Duração", "Duração (s)"])
    genre_col = _pick_column(
        raw_df, ["Genres", "Artist Genres", "Genre", "Gêneros", "Gêneros do artista", "Gênero"]
    )

    if not title_col:
        logger.warning("CSV %s não possui coluna de título reconhecida.", path)
        return standardize_tracks_df(pd.DataFrame(), default_source="exportify")

    records: list[dict[str, Any]] = []
    for _, row in raw_df.iterrows():
        title = str(row[title_col]).strip() if pd.notna(row[title_col]) else ""
        if not title:
            continue

        raw_artist = str(row[artist_col]).strip() if artist_col and pd.notna(row[artist_col]) else ""
        artist = ", ".join(part.strip() for part in raw_artist.split(";") if part.strip()) or None

        album = str(row[album_col]).strip() if album_col and pd.notna(row[album_col]) else None
        year = _parse_year(str(row[date_col])) if date_col and pd.notna(row[date_col]) else None

        duration: float | None = None
        if dur_ms_col and pd.notna(row[dur_ms_col]):
            try:
                duration = round(float(row[dur_ms_col]) / 1000.0, 2)
            except (TypeError, ValueError):
                duration = None
        elif dur_s_col and pd.notna(row[dur_s_col]):
            try:
                duration = round(float(row[dur_s_col]), 2)
            except (TypeError, ValueError):
                duration = None

        genre = None
        if genre_col and pd.notna(row[genre_col]):
            genre_text = str(row[genre_col]).strip()
            if genre_text:
                genre = genre_text.split(",")[0].strip()

        records.append(
            {
                "artist": artist,
                "title": title,
                "album": album,
                "year": year,
                "genre": genre,
                "duration": duration,
                "file_path": None,
                "source": "exportify",
                "playcount": 1,
            }
        )

    logger.info("Exportify CSV lido (%s): %d faixas.", path.name, len(records))
    return standardize_tracks_df(pd.DataFrame(records), default_source="exportify")


def load_exportify_directory(dir_path: str | Path = DEFAULT_EXPORTIFY_DIR) -> pd.DataFrame:
    """Lê todos os arquivos `.csv` do Exportify em um diretório"""
    root = Path(dir_path)
    if not root.exists() or not root.is_dir():
        logger.info("Pasta Exportify não encontrada ou vazia: %s", root)
        return standardize_tracks_df(pd.DataFrame(), default_source="exportify")

    csv_files = sorted(p for p in root.rglob("*.csv") if p.is_file())
    if not csv_files:
        logger.info("Nenhum CSV encontrado em %s.", root)
        return standardize_tracks_df(pd.DataFrame(), default_source="exportify")

    frames = [load_exportify_csv(csv_file) for csv_file in csv_files]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return standardize_tracks_df(pd.DataFrame(), default_source="exportify")

    return pd.concat(non_empty, ignore_index=True)


def load_scrobbles_csv(
    csv_path: str | Path,
    *,
    min_playcount: int = 1,
    recent_window_days: int = 730,
    half_life_days: float = 365.0,
) -> pd.DataFrame:
    """Carrega um CSV de scrobbles (ex: export do Last.fm com colunas `uts, utc_time, artist, ..., track`).

    Agrega por faixa calculando:
    - `playcount`: total histórico de reproduções
    - `recent_playcount`: reproduções dentro dos últimos `recent_window_days` dias (padrão: 2 anos)
    - `last_played_at`: data da última reprodução (`YYYY-MM-DD`)
    - `recency_score`: soma ponderada por decaimento temporal exponencial (`2 ** (-idade / half_life_days)`)
    """
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Arquivo CSV de scrobbles não encontrado: {path}")

    try:
        raw_df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:
        logger.warning("Erro ao ler CSV de scrobbles %s: %s", path, exc)
        return standardize_tracks_df(pd.DataFrame(), default_source="scrobbles")

    track_col = _pick_column(raw_df, ["track", "track_name", "title", "Track Name"])
    artist_col = _pick_column(raw_df, ["artist", "artist_name", "Artist Name"])
    album_col = _pick_column(raw_df, ["album", "album_name", "Album Name"])
    uts_col = _pick_column(raw_df, ["uts", "timestamp", "listened_at"])

    if not track_col:
        logger.warning("CSV de scrobbles %s não possui coluna 'track' reconhecida.", path)
        return standardize_tracks_df(pd.DataFrame(), default_source="scrobbles")

    max_ts: float | None = None
    if uts_col:
        valid_ts = pd.to_numeric(raw_df[uts_col], errors="coerce").dropna()
        if not valid_ts.empty:
            max_ts = float(valid_ts.max())

    window_seconds = float(recent_window_days) * 86400.0
    half_life_seconds = max(1.0, float(half_life_days) * 86400.0)

    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    for _, row in raw_df.iterrows():
        title = str(row[track_col]).strip() if pd.notna(row[track_col]) else ""
        if not title:
            continue
        artist = (
            str(row[artist_col]).strip()
            if artist_col and pd.notna(row[artist_col])
            else ""
        )
        album = (
            str(row[album_col]).strip()
            if album_col and pd.notna(row[album_col])
            else None
        ) or None

        ts_val: float | None = None
        if uts_col and pd.notna(row[uts_col]):
            try:
                ts_val = float(row[uts_col])
            except (TypeError, ValueError):
                ts_val = None

        if max_ts is not None and ts_val is not None:
            age_s = max(0.0, max_ts - ts_val)
            is_recent = 1 if age_s <= window_seconds else 0
            decay_w = math.pow(2.0, -age_s / half_life_seconds)
        else:
            is_recent = 1
            decay_w = 1.0

        key = (artist.lower(), title.lower())
        if key not in aggregated:
            aggregated[key] = {
                "artist": artist or None,
                "title": title,
                "album": album,
                "year": None,
                "genre": None,
                "duration": None,
                "file_path": None,
                "source": "scrobbles",
                "playcount": 1,
                "recent_playcount": is_recent,
                "max_ts": ts_val,
                "recency_score": decay_w,
            }
        else:
            rec = aggregated[key]
            rec["playcount"] += 1
            rec["recent_playcount"] += is_recent
            rec["recency_score"] += decay_w
            if ts_val is not None and (rec["max_ts"] is None or ts_val > rec["max_ts"]):
                rec["max_ts"] = ts_val
            if not rec["album"] and album:
                rec["album"] = album

    records: list[dict[str, Any]] = []
    for rec in aggregated.values():
        if rec["playcount"] < max(1, min_playcount):
            continue
        ts_last = rec.pop("max_ts", None)
        rec["last_played_at"] = (
            datetime.fromtimestamp(ts_last, tz=timezone.utc).strftime("%Y-%m-%d")
            if ts_last is not None
            else None
        )
        rec["recency_score"] = round(float(rec["recency_score"]), 3)
        records.append(rec)

    logger.info(
        "Scrobbles CSV lido (%s): %d reproduções -> %d faixas únicas (min_playcount=%d, janela=%dd).",
        path.name,
        len(raw_df),
        len(records),
        min_playcount,
        recent_window_days,
    )
    return standardize_tracks_df(pd.DataFrame(records), default_source="scrobbles")


def load_scrobbles_directory(
    dir_path: str | Path = DEFAULT_SCROBBLES_DIR,
    *,
    min_playcount: int = 1,
) -> pd.DataFrame:
    """Lê todos os arquivos `.csv` de scrobbles em um diretório"""
    root = Path(dir_path)
    if not root.exists() or not root.is_dir():
        logger.info("Pasta de scrobbles não encontrada ou vazia: %s", root)
        return standardize_tracks_df(pd.DataFrame(), default_source="scrobbles")

    csv_files = sorted(p for p in root.rglob("*.csv") if p.is_file())
    if not csv_files:
        logger.info("Nenhum CSV de scrobbles encontrado em %s.", root)
        return standardize_tracks_df(pd.DataFrame(), default_source="scrobbles")

    frames = [load_scrobbles_csv(csv_file, min_playcount=min_playcount) for csv_file in csv_files]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return standardize_tracks_df(pd.DataFrame(), default_source="scrobbles")

    return pd.concat(non_empty, ignore_index=True)


def load_listenbrainz_tracks(
    username: str,
    *,
    top_limit: int = 200,
    recent_count: int = 200,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Carrega top recordings e listens recentes do ListenBrainz no schema unificado"""
    clean_user = (username or "").strip()
    if not clean_user:
        return standardize_tracks_df(pd.DataFrame(), default_source="listenbrainz")

    top_recs = fetch_listenbrainz_top_recordings(
        clean_user, limit=top_limit, session=session
    )
    recent_recs = fetch_listenbrainz_recent_listens(
        clean_user, count=recent_count, session=session
    )

    combined = top_recs + recent_recs
    if not combined:
        logger.info("Nenhuma faixa retornada do ListenBrainz para '%s'.", clean_user)
        return standardize_tracks_df(pd.DataFrame(), default_source="listenbrainz")

    df = standardize_tracks_df(pd.DataFrame(combined), default_source="listenbrainz")
    df = deduplicate_tracks(df, threshold=95.0)
    logger.info("ListenBrainz (%s): %d faixas únicas carregadas.", clean_user, len(df))
    return df


def _source_rank(source_str: str) -> int:
    parts = [p.strip() for p in str(source_str).split(",") if p.strip()]
    return min((_SOURCE_PRIORITY.get(p, 99) for p in parts), default=99)


def _merge_sources(source_a: str, source_b: str) -> str:
    parts = {
        p.strip()
        for src in (source_a, source_b)
        for p in str(src).split(",")
        if p.strip()
    }
    return ",".join(sorted(parts, key=lambda s: _SOURCE_PRIORITY.get(s, 99)))


def deduplicate_tracks(
    df: pd.DataFrame,
    *,
    threshold: float = 90.0,
    artist_threshold: float = 80.0,
) -> pd.DataFrame:
    """Remove faixas duplicadas entre fontes usando `rapidfuzz` em artista + título

    Prioriza metadados de `mp3` > `listenbrainz` > `exportify`, mescla as origens em `source`
    e preserva o maior `playcount` e campos complementares (`album`, `year`, `genre`, `duration`)
    """
    std_df = standardize_tracks_df(df)
    if len(std_df) <= 1:
        return std_df

    work = std_df.copy()
    work["_rank"] = work["source"].map(_source_rank)
    work = work.sort_values(by=["_rank", "playcount"], ascending=[True, False]).drop(columns=["_rank"])

    kept: list[dict[str, Any]] = []
    kept_keys: list[tuple[str, str, str]] = []  # (norm_artist, norm_title, combined)
    exact_index: dict[str, int] = {}

    for row in work.to_dict(orient="records"):
        norm_artist = normalize_track_text(row.get("artist"))
        norm_title = normalize_track_text(row.get("title"))
        combined = f"{norm_artist} {norm_title}".strip()
        exact_key = f"{norm_artist}|{norm_title}"

        match_idx: int | None = exact_index.get(exact_key)

        if match_idx is None:
            best_score = 0.0
            for idx, (k_artist, k_title, k_combined) in enumerate(kept_keys):
                if not norm_title or not k_title:
                    continue
                if norm_artist and k_artist:
                    if fuzz.token_sort_ratio(norm_artist, k_artist) < artist_threshold:
                        continue
                title_score = fuzz.token_sort_ratio(norm_title, k_title)
                combined_score = fuzz.token_sort_ratio(combined, k_combined)
                effective_threshold = (
                    80.0
                    if (
                        norm_artist
                        and norm_artist == k_artist
                        and min(len(norm_title), len(k_title)) >= 5
                    )
                    else threshold
                )
                score = min(title_score, combined_score) if (norm_artist and k_artist) else title_score
                if score >= effective_threshold and score > best_score:
                    best_score = score
                    match_idx = idx

        if match_idx is None:
            exact_index[exact_key] = len(kept)
            kept.append(row)
            kept_keys.append((norm_artist, norm_title, combined))
        else:
            existing = kept[match_idx]
            existing["source"] = _merge_sources(existing["source"], row["source"])

            existing_pc = int(existing["playcount"]) if pd.notna(existing["playcount"]) else 1
            new_pc = int(row["playcount"]) if pd.notna(row["playcount"]) else 1
            existing["playcount"] = max(existing_pc, new_pc)

            existing_rpc = int(existing["recent_playcount"]) if pd.notna(existing.get("recent_playcount")) else 0
            new_rpc = int(row["recent_playcount"]) if pd.notna(row.get("recent_playcount")) else 0
            existing["recent_playcount"] = max(existing_rpc, new_rpc)

            existing_rs = float(existing["recency_score"]) if pd.notna(existing.get("recency_score")) else 0.0
            new_rs = float(row["recency_score"]) if pd.notna(row.get("recency_score")) else 0.0
            existing["recency_score"] = max(existing_rs, new_rs)

            old_lp = str(existing.get("last_played_at") or "")
            new_lp = str(row.get("last_played_at") or "")
            if new_lp > old_lp:
                existing["last_played_at"] = new_lp

            for field in ("artist", "album", "year", "genre", "duration", "file_path"):
                if pd.isna(existing.get(field)) or existing.get(field) in (None, ""):
                    if pd.notna(row.get(field)) and row.get(field) not in (None, ""):
                        existing[field] = row[field]

    result = standardize_tracks_df(pd.DataFrame(kept))
    logger.info(
        "Deduplicação concluída: %d -> %d faixas únicas (%d duplicatas mescladas)",
        len(std_df),
        len(result),
        len(std_df) - len(result),
    )
    return result


def build_unified_library(
    *,
    mp3_dir: str | Path | None = None,
    mp3_parquet_path: str | Path | None = DEFAULT_MP3_FEATURES_PARQUET,
    exportify_dir: str | Path | None = DEFAULT_EXPORTIFY_DIR,
    scrobbles_dir: str | Path | None = DEFAULT_SCROBBLES_DIR,
    min_scrobbles: int = 1,
    listenbrainz_username: str | None = None,
    output_path: str | Path | None = DEFAULT_UNIFIED_OUTPUT,
    dedup_threshold: float = 90.0,
) -> pd.DataFrame:
    """Unifica MP3s locais, CSVs do Exportify, CSV de scrobbles e ListenBrainz em um dataset deduplicado"""
    frames: list[pd.DataFrame] = []

    mp3_parquet = Path(mp3_parquet_path) if mp3_parquet_path else None
    if mp3_parquet and mp3_parquet.exists():
        logger.info("Carregando metadados de MP3 a partir do cache %s.", mp3_parquet)
        mp3_df = pd.read_parquet(mp3_parquet)
        frames.append(standardize_tracks_df(mp3_df, default_source="mp3"))
    elif mp3_dir and Path(mp3_dir).exists():
        mp3_df = scan_mp3_library(mp3_dir)
        frames.append(standardize_tracks_df(mp3_df, default_source="mp3"))

    if exportify_dir:
        exp_df = load_exportify_directory(exportify_dir)
        if not exp_df.empty:
            frames.append(exp_df)

    if scrobbles_dir:
        scr_df = load_scrobbles_directory(scrobbles_dir, min_playcount=min_scrobbles)
        if not scr_df.empty:
            frames.append(scr_df)

    if listenbrainz_username:
        lb_df = load_listenbrainz_tracks(listenbrainz_username)
        if not lb_df.empty:
            frames.append(lb_df)

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        unified = standardize_tracks_df(pd.DataFrame())
    else:
        unified = deduplicate_tracks(
            pd.concat(non_empty, ignore_index=True),
            threshold=dedup_threshold,
        )

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        unified.to_parquet(out, index=False)
        logger.info("Biblioteca unificada salva em %s (%d faixas).", out, len(unified))

    return unified


def main() -> None:
    """Ponto de entrada CLI: `python -m src.ingestion [--unify] [--path /pasta/mp3]`"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Escaneia MP3s locais ou unifica múltiplas fontes (MP3, Exportify CSV e ListenBrainz)."
    )
    parser.add_argument(
        "--unify",
        action="store_true",
        help="Unifica MP3s (ou cache Parquet), CSVs do Exportify e ListenBrainz em um dataset deduplicado.",
    )
    parser.add_argument(
        "--path",
        type=str,
        default=os.getenv("MP3_LIBRARY_PATH"),
        help="Caminho da pasta de MP3s (padrão: MP3_LIBRARY_PATH do .env).",
    )
    parser.add_argument(
        "--exportify-dir",
        type=str,
        default=str(DEFAULT_EXPORTIFY_DIR),
        help=f"Pasta com CSVs do Exportify (padrão: {DEFAULT_EXPORTIFY_DIR}).",
    )
    parser.add_argument(
        "--scrobbles-dir",
        type=str,
        default=str(DEFAULT_SCROBBLES_DIR),
        help=f"Pasta com CSVs de scrobbles do Last.fm (padrão: {DEFAULT_SCROBBLES_DIR}).",
    )
    parser.add_argument(
        "--min-scrobbles",
        type=int,
        default=1,
        help="Número mínimo de scrobbles para incluir uma faixa do CSV de scrobbles (padrão: 1).",
    )
    parser.add_argument(
        "--listenbrainz-user",
        type=str,
        default=os.getenv("LISTENBRAINZ_USERNAME"),
        help="Usuário público do ListenBrainz (padrão: LISTENBRAINZ_USERNAME do .env).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_UNIFIED_OUTPUT),
        help=f"Saída Parquet para --unify (padrão: {DEFAULT_UNIFIED_OUTPUT}).",
    )
    args = parser.parse_args()

    if args.unify:
        df = build_unified_library(
            mp3_dir=args.path,
            exportify_dir=args.exportify_dir,
            scrobbles_dir=args.scrobbles_dir,
            min_scrobbles=args.min_scrobbles,
            listenbrainz_username=args.listenbrainz_user,
            output_path=args.output,
        )
        print(f"\nBiblioteca unificada pronta: {len(df)} faixas únicas salvas em {args.output}")
        if not df.empty:
            print("\nDistribuição por fonte:")
            print(df["source"].value_counts().to_string())
            print("\nAmostra:")
            print(
                df[["artist", "title", "album", "source", "playcount"]]
                .head(15)
                .to_string(index=False)
            )
        return

    if not args.path:
        parser.error("Informe --path ou defina MP3_LIBRARY_PATH no arquivo .env.")

    df = scan_mp3_library(args.path)
    print(f"\nTotal de faixas válidas encontradas: {len(df)}")
    if not df.empty:
        print(df[["artist", "title", "album", "year", "genre", "duration"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
