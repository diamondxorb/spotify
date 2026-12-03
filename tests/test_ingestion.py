"""Testes unitários para o scanner de MP3 e extração de metadados"""

from pathlib import Path

import pandas as pd
import pytest
from mutagen.easyid3 import EasyID3

from src.ingestion import COLUMNS, parse_filename_fallback, scan_mp3_library


def _create_dummy_mp3(path: Path, tags: dict[str, str] | None = None, frames: int = 40) -> Path:
    """Cria um arquivo MP3 mínimo válido (MPEG1 Layer III, 128kbps, 44.1kHz)"""
    # Frame header: 0xFF 0xFB 0x90 0x00 -> MPEG1, Layer III, 128kbps, 44100Hz, padding=0 (417 bytes)
    frame = b"\xff\xfb\x90\x00" + (b"\x00" * 413)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(frame * frames)

    if tags:
        audio_tags = EasyID3()
        for key, value in tags.items():
            audio_tags[key] = value
        audio_tags.save(path)

    return path


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Radiohead - Creep.mp3", ("Radiohead", "Creep")),
        ("01 - Radiohead - Creep.mp3", ("Radiohead", "Creep")),
        ("02. Daft Punk - Digital Love.mp3", ("Daft Punk", "Digital Love")),
        ("03. Apenas Titulo.mp3", (None, "Apenas Titulo")),
        ("Sem Artista.mp3", (None, "Sem Artista")),
    ],
)
def test_parse_filename_fallback(filename: str, expected: tuple[str | None, str | None]) -> None:
    assert parse_filename_fallback(Path(filename)) == expected


def test_scan_extracts_id3_tags_recursively(tmp_path: Path) -> None:
    _create_dummy_mp3(
        tmp_path / "rock" / "track1.mp3",
        tags={
            "title": "Paranoid Android",
            "artist": "Radiohead",
            "album": "OK Computer",
            "date": "1997-05-21",
            "genre": "Alternative Rock",
        },
    )
    _create_dummy_mp3(
        tmp_path / "eletronica" / "subpasta" / "Daft Punk - Voyager.MP3",
        tags=None,  # sem tags ID3 -> deve usar fallback pelo nome
    )
    # Arquivo não-MP3 deve ser ignorado
    (tmp_path / "notas.txt").write_text("nao e musica", encoding="utf-8")

    df = scan_mp3_library(tmp_path)

    assert list(df.columns) == COLUMNS
    assert len(df) == 2

    row_tagged = df[df["title"] == "Paranoid Android"].iloc[0]
    assert row_tagged["artist"] == "Radiohead"
    assert row_tagged["album"] == "OK Computer"
    assert row_tagged["year"] == 1997
    assert row_tagged["genre"] == "Alternative Rock"
    assert row_tagged["duration"] > 0
    assert row_tagged["source"] == "mp3"

    row_fallback = df[df["title"] == "Voyager"].iloc[0]
    assert row_fallback["artist"] == "Daft Punk"
    assert pd.isna(row_fallback["album"])
    assert pd.isna(row_fallback["year"])
    assert row_fallback["duration"] > 0


def test_scan_skips_corrupted_mp3_without_failing(tmp_path: Path) -> None:
    _create_dummy_mp3(
        tmp_path / "valid.mp3",
        tags={"title": "Valid Song", "artist": "Valid Artist"},
    )
    (tmp_path / "corrupted.mp3").write_bytes(b"not a real mp3 file at all 123456")
    (tmp_path / "empty.mp3").write_bytes(b"")

    df = scan_mp3_library(tmp_path)

    assert len(df) == 1
    assert df.iloc[0]["title"] == "Valid Song"
    assert df.iloc[0]["artist"] == "Valid Artist"


def test_scan_empty_directory_returns_empty_dataframe(tmp_path: Path) -> None:
    df = scan_mp3_library(tmp_path)

    assert df.empty
    assert list(df.columns) == COLUMNS


def test_scan_nonexistent_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_mp3_library(tmp_path / "nao_existe")
