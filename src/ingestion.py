"""Scanner de biblioteca local de MP3 e extração de metadados"""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from mutagen import MutagenError
from mutagen.easyid3 import EasyID3
from mutagen.mp3 import MP3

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

_TRACK_PREFIX_RE = re.compile(r"^\d{1,3}\s*[-._)]\s*")
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")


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


def main() -> None:
    """Ponto de entrada CLI: `python -m src.ingestion [--path /pasta/mp3]`"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Escaneia uma pasta local de arquivos MP3 e extrai metadados"
    )
    parser.add_argument(
        "--path",
        type=str,
        default=os.getenv("MP3_LIBRARY_PATH"),
        help="Caminho da pasta de MP3s (padrão: variável MP3_LIBRARY_PATH do .env)",
    )
    args = parser.parse_args()

    if not args.path:
        parser.error(
            "Informe --path ou defina MP3_LIBRARY_PATH no arquivo .env"
        )

    df = scan_mp3_library(args.path)
    print(f"\nTotal de faixas válidas encontradas: {len(df)}")
    if not df.empty:
        print(df[["artist", "title", "album", "year", "genre", "duration"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
