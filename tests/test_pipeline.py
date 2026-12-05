"""Testes unitários para persistência e cache incremental da Camada 1"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.audio_features import AUDIO_FEATURE_COLUMNS
from src.ingestion import generate_track_id
from src.pipeline import (
    MASTER_COLUMNS,
    compute_file_hash,
    merge_incremental_library,
    run_incremental_pipeline,
)


def _dummy_audio_features(bpm: float = 120.0) -> dict[str, Any]:
    feats = {col: 0.5 for col in AUDIO_FEATURE_COLUMNS}
    feats["bpm"] = bpm
    feats["audio_source"] = "deezer_preview"
    feats["preview_url"] = "https://cdn.deezer.com/preview/test.mp3"
    return feats


def test_compute_file_hash_deterministic_and_handles_missing(tmp_path: Path) -> None:
    sample = tmp_path / "song.mp3"
    sample.write_bytes(b"fake-audio-content-12345")

    h1 = compute_file_hash(sample)
    h2 = compute_file_hash(sample)
    assert h1 is not None
    assert len(h1) == 16
    assert h1 == h2
    assert compute_file_hash(tmp_path / "does_not_exist.mp3") is None


def test_merge_incremental_library_preserves_processed_and_updates_metadata() -> None:
    tid = generate_track_id("Charli xcx", "360")
    existing = pd.DataFrame(
        [
            {
                "track_id": tid,
                "artist": "Charli xcx",
                "title": "360",
                "album": "BRAT",
                "source": "mp3",
                "playcount": 1,
                "tags": "hyperpop, electropop",
                "tag_source": "musicbrainz_artist",
                **_dummy_audio_features(bpm=123.05),
            }
        ]
    )

    incoming = pd.DataFrame(
        [
            {
                "track_id": tid,
                "artist": "Charli xcx",
                "title": "360",
                "album": "BRAT",
                "source": "listenbrainz",
                "playcount": 88,
            },
            {
                "track_id": generate_track_id("Clairo", "Bags"),
                "artist": "Clairo",
                "title": "Bags",
                "album": "Immunity",
                "source": "listenbrainz",
                "playcount": 40,
            },
        ]
    )

    merged, new_tracks = merge_incremental_library(existing, incoming)

    assert new_tracks == 1
    assert len(merged) == 2
    assert list(merged.columns) == MASTER_COLUMNS

    row_360 = merged[merged["track_id"] == tid].iloc[0]
    assert row_360["source"] == "mp3,listenbrainz"
    assert row_360["playcount"] == 88
    assert row_360["bpm"] == 123.05
    assert row_360["tags"] == "hyperpop, electropop"

    row_bags = merged[merged["title"] == "Bags"].iloc[0]
    assert pd.isna(row_bags["bpm"])


def test_run_incremental_pipeline_processes_only_new_tracks(
    tmp_path: Path, monkeypatch
) -> None:
    exp_dir = tmp_path / "exportify"
    exp_dir.mkdir()
    csv_path = exp_dir / "playlist.csv"
    csv_path.write_text(
        "Track Name,Album Name,Artist Name(s),Release Date,Duration (ms)\n"
        "360,BRAT,Charli xcx,2024-06-07,133000\n"
        "Bags,Immunity,Clairo,2019-08-02,260000\n",
        encoding="utf-8",
    )

    audio_calls: list[str] = []
    tag_calls: list[str] = []

    def fake_extract_audio(**kwargs) -> dict[str, Any]:
        title = str(kwargs.get("title"))
        audio_calls.append(title)
        return _dummy_audio_features(bpm=125.0)

    def fake_enrich_tags(df: pd.DataFrame, **_kwargs) -> pd.DataFrame:
        out = df.copy()
        for t in out["title"]:
            tag_calls.append(str(t))
        out["tags"] = "indie pop, electropop"
        out["tag_source"] = "musicbrainz_artist"
        return out

    monkeypatch.setattr("src.pipeline.extract_track_audio_features", fake_extract_audio)
    monkeypatch.setattr("src.pipeline.enrich_dataframe_with_tags", fake_enrich_tags)
    monkeypatch.setattr("src.pipeline.DEFAULT_UNIFIED_OUTPUT", tmp_path / "no_unified.parquet")

    master_path = tmp_path / "library_master.parquet"

    # Execução 1: processa as 2 faixas iniciais
    df1, stats1 = run_incremental_pipeline(
        master_path=master_path,
        mp3_dir=None,
        mp3_features_path=tmp_path / "no_mp3.parquet",
        exportify_dir=exp_dir,
        scrobbles_dir=None,
        listenbrainz_username=None,
        artist_cache_path=tmp_path / "cache.json",
    )
    assert master_path.exists()
    assert len(df1) == 2
    assert stats1["new_tracks"] == 2
    assert stats1["audio_added"] == 2
    assert set(audio_calls) == {"360", "Bags"}

    # Adiciona 1 nova faixa no CSV e roda novamente
    csv_path.write_text(
        "Track Name,Album Name,Artist Name(s),Release Date,Duration (ms)\n"
        "360,BRAT,Charli xcx,2024-06-07,133000\n"
        "Bags,Immunity,Clairo,2019-08-02,260000\n"
        "Pink Pony Club,Midwest,Chappell Roan,2023-09-22,258000\n",
        encoding="utf-8",
    )
    audio_calls.clear()
    tag_calls.clear()

    # Execução 2: deve processar APENAS a faixa inédita!
    df2, stats2 = run_incremental_pipeline(
        master_path=master_path,
        mp3_dir=None,
        mp3_features_path=tmp_path / "no_mp3.parquet",
        exportify_dir=exp_dir,
        scrobbles_dir=None,
        listenbrainz_username=None,
        artist_cache_path=tmp_path / "cache.json",
    )
    assert len(df2) == 3
    assert stats2["existing_before"] == 2
    assert stats2["new_tracks"] == 1
    assert stats2["audio_added"] == 1
    assert audio_calls == ["Pink Pony Club"]
    assert tag_calls == ["Pink Pony Club"]
