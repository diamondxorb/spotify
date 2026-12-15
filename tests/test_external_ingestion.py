"""Testes unitários para Exportify CSV, ListenBrainz e deduplicação fuzzy"""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from src.external_apis import (
    fetch_listenbrainz_recent_listens,
    fetch_listenbrainz_top_recordings,
)
from src.ingestion import (
    UNIFIED_COLUMNS,
    build_unified_library,
    deduplicate_tracks,
    load_exportify_csv,
    load_exportify_directory,
    load_listenbrainz_tracks,
    load_scrobbles_csv,
    normalize_track_text,
)


def test_normalize_track_text_removes_remaster_and_feat() -> None:
    assert normalize_track_text("Dreams - 2004 Remaster") == "dreams"
    assert normalize_track_text("Girl, so confusing (feat. Lorde)") == "girl so confusing"
    assert normalize_track_text("Você Bem Sabe [Live]") == "voce bem sabe"


def test_load_exportify_csv_and_directory(tmp_path: Path) -> None:
    csv_dir = tmp_path / "exportify"
    csv_dir.mkdir()

    csv_content = (
        "Track URI,Track Name,Album Name,Artist Name(s),Release Date,Duration (ms),Genres\n"
        'spotify:track:1,360,BRAT,Charli xcx,2024-06-07,133000,"pop,electropop"\n'
        'spotify:track:2,"Girl, so confusing",BRAT,"Charli xcx;Lorde",2024-06-21,174000,"pop"\n'
    )
    csv_file = csv_dir / "playlist1.csv"
    csv_file.write_text(csv_content, encoding="utf-8")

    df_single = load_exportify_csv(csv_file)
    assert list(df_single.columns) == UNIFIED_COLUMNS
    assert len(df_single) == 2
    assert df_single.iloc[0]["artist"] == "Charli xcx"
    assert df_single.iloc[0]["year"] == 2024
    assert df_single.iloc[0]["duration"] == 133.0
    assert df_single.iloc[0]["genre"] == "pop"
    assert df_single.iloc[0]["source"] == "exportify"
    assert df_single.iloc[1]["artist"] == "Charli xcx, Lorde"

    df_dir = load_exportify_directory(csv_dir)
    assert len(df_dir) == 2


def test_listenbrainz_top_and_recent_mocked() -> None:
    mock_session = MagicMock()

    top_resp = MagicMock()
    top_resp.status_code = 200
    top_resp.json.return_value = {
        "payload": {
            "recordings": [
                {
                    "artist_name": "Radiohead",
                    "track_name": "Creep",
                    "release_name": "Pablo Honey",
                    "listen_count": 35,
                }
            ]
        }
    }

    recent_resp = MagicMock()
    recent_resp.status_code = 200
    recent_resp.json.return_value = {
        "payload": {
            "listens": [
                {
                    "listened_at": 1700000100,
                    "track_metadata": {
                        "artist_name": "Chappell Roan",
                        "track_name": "Pink Pony Club",
                        "release_name": "The Rise and Fall of a Midwest Princess",
                        "additional_info": {"duration_ms": 258000},
                    },
                },
                {
                    "listened_at": 1700000000,
                    "track_metadata": {
                        "artist_name": "Chappell Roan",
                        "track_name": "Pink Pony Club",
                        "release_name": "The Rise and Fall of a Midwest Princess",
                    },
                },
            ]
        }
    }

    mock_session.get.side_effect = [top_resp, recent_resp]

    top = fetch_listenbrainz_top_recordings("helen", limit=10, session=mock_session)
    assert len(top) == 1
    assert top[0]["playcount"] == 35

    recent = fetch_listenbrainz_recent_listens("helen", count=10, session=mock_session)
    assert len(recent) == 1
    assert recent[0]["title"] == "Pink Pony Club"
    assert recent[0]["playcount"] == 2
    assert recent[0]["duration"] == 258.0


def test_load_listenbrainz_handles_204_stats_gracefully() -> None:
    mock_session = MagicMock()

    resp_204 = MagicMock()
    resp_204.status_code = 204

    recent_resp = MagicMock()
    recent_resp.status_code = 200
    recent_resp.json.return_value = {
        "payload": {
            "listens": [
                {
                    "listened_at": 1700000000,
                    "track_metadata": {
                        "artist_name": "Daft Punk",
                        "track_name": "Voyager",
                        "release_name": "Discovery",
                    },
                }
            ]
        }
    }
    mock_session.get.side_effect = [resp_204, recent_resp]

    df = load_listenbrainz_tracks("novo_usuario", session=mock_session)
    assert len(df) == 1
    assert df.iloc[0]["artist"] == "Daft Punk"
    assert df.iloc[0]["source"] == "listenbrainz"


def test_deduplicate_tracks_merges_sources_and_keeps_distinct() -> None:
    raw = pd.DataFrame(
        [
            {
                "artist": "Charli xcx",
                "title": "360",
                "album": None,
                "year": None,
                "file_path": "/music/360.mp3",
                "source": "mp3",
                "playcount": 1,
            },
            {
                "artist": "Charli XCX",
                "title": "360 (Remastered 2024)",
                "album": "BRAT",
                "year": 2024,
                "file_path": None,
                "source": "exportify",
                "playcount": 1,
            },
            {
                "artist": "Charli xcx",
                "title": "360",
                "album": "BRAT",
                "year": None,
                "file_path": None,
                "source": "listenbrainz",
                "playcount": 42,
            },
            {
                "artist": "Charli xcx",
                "title": "365",
                "album": "BRAT",
                "year": 2024,
                "file_path": "/music/365.mp3",
                "source": "mp3",
                "playcount": 1,
            },
        ]
    )

    dedup = deduplicate_tracks(raw)

    assert len(dedup) == 2
    row_360 = dedup[dedup["title"] == "360"].iloc[0]
    assert row_360["file_path"] == "/music/360.mp3"
    assert row_360["album"] == "BRAT"
    assert row_360["year"] == 2024
    assert row_360["playcount"] == 42
    assert row_360["source"] == "mp3,listenbrainz,exportify"


def test_build_unified_library_from_mp3_parquet_and_exportify(tmp_path: Path) -> None:
    mp3_parquet = tmp_path / "mp3_audio_features.parquet"
    pd.DataFrame(
        [
            {
                "file_path": "/usb/Dreams.mp3",
                "artist": "Fleetwood Mac",
                "title": "Dreams",
                "album": "Rumours",
                "year": 1977,
                "genre": "Rock",
                "duration": 257.0,
                "source": "mp3",
            }
        ]
    ).to_parquet(mp3_parquet, index=False)

    exp_dir = tmp_path / "exportify"
    exp_dir.mkdir()
    (exp_dir / "liked.csv").write_text(
        "Track Name,Album Name,Artist Name(s),Release Date,Duration (ms)\n"
        "Dreams - 2004 Remaster,Rumours,Fleetwood Mac,1977-02-04,257000\n"
        "Good Luck Babe!,Good Luck Babe!,Chappell Roan,2024-04-05,218000\n",
        encoding="utf-8",
    )

    out_parquet = tmp_path / "unified_library.parquet"
    unified = build_unified_library(
        mp3_parquet_path=mp3_parquet,
        exportify_dir=exp_dir,
        scrobbles_dir=None,
        listenbrainz_username=None,
        output_path=out_parquet,
    )

    assert out_parquet.exists()
    assert len(unified) == 2
    assert list(unified.columns) == UNIFIED_COLUMNS

    dreams_row = unified[unified["title"] == "Dreams"].iloc[0]
    assert dreams_row["source"] == "mp3,exportify"
    assert dreams_row["file_path"] == "/usb/Dreams.mp3"


def test_load_scrobbles_csv_aggregates_playcount_and_filters(tmp_path: Path) -> None:
    scrobbles_csv = tmp_path / "recenttracks.csv"
    scrobbles_csv.write_text(
        "uts,utc_time,artist,artist_mbid,album,album_mbid,track,track_mbid\n"
        "1700000001,14 Nov 2023 22:13,Fleetwood Mac,a1,Rumours,al1,Dreams,t1\n"
        "1700000002,14 Nov 2023 22:17,Fleetwood Mac,a1,Rumours,al1,Dreams,t1\n"
        "1700000003,14 Nov 2023 22:20,Fleetwood Mac,a1,Rumours,al1,Dreams,t1\n"
        "1700000004,14 Nov 2023 22:25,Chappell Roan,a2,Midwest,al2,Pink Pony Club,t2\n",
        encoding="utf-8",
    )

    df_all = load_scrobbles_csv(scrobbles_csv, min_playcount=1)
    assert list(df_all.columns) == UNIFIED_COLUMNS
    assert len(df_all) == 2

    dreams = df_all[df_all["title"] == "Dreams"].iloc[0]
    assert dreams["playcount"] == 3
    assert dreams["source"] == "scrobbles"
    assert dreams["album"] == "Rumours"

    df_filtered = load_scrobbles_csv(scrobbles_csv, min_playcount=2)
    assert len(df_filtered) == 1
    assert df_filtered.iloc[0]["title"] == "Dreams"


def test_load_exportify_csv_portuguese_headers(tmp_path: Path) -> None:
    pt_csv = tmp_path / "playlist_pt.csv"
    pt_csv.write_text(
        '"URI da faixa","Nome da faixa","Nome(s) do artista","Nome do álbum","Data de lançamento do álbum","Duração da faixa (ms)"\n'
        '"spotify:track:1","Deeper and Deeper","Madonna","Erotica","1992-10-20","333466"\n',
        encoding="utf-8",
    )

    df = load_exportify_csv(pt_csv)
    assert len(df) == 1
    assert df.iloc[0]["title"] == "Deeper and Deeper"
    assert df.iloc[0]["artist"] == "Madonna"
    assert df.iloc[0]["album"] == "Erotica"
    assert df.iloc[0]["year"] == 1992
    assert df.iloc[0]["duration"] == 333.47
    assert df.iloc[0]["source"] == "exportify"


def test_deduplicate_tracks_merges_german_eszett_variants() -> None:
    raw = pd.DataFrame(
        [
            {
                "artist": "Lady Gaga",
                "title": "Scheiße",
                "album": "Born This Way",
                "source": "scrobbles",
                "playcount": 51,
            },
            {
                "artist": "Lady Gaga",
                "title": "ScheiBe",
                "album": "Born This Way",
                "year": 2011,
                "duration": 225.47,
                "source": "exportify",
                "playcount": 2,
            },
        ]
    )
    dedup = deduplicate_tracks(raw)
    assert len(dedup) == 1
    assert dedup.iloc[0]["playcount"] == 51
    assert dedup.iloc[0]["year"] == 2011
    assert "scrobbles" in dedup.iloc[0]["source"]
    assert "exportify" in dedup.iloc[0]["source"]


def test_load_scrobbles_csv_computes_time_decay_and_recent_window(tmp_path: Path) -> None:
    now_ts = 1_760_000_000
    four_years_ago = now_ts - (4 * 365 * 86400)
    ten_days_ago = now_ts - (10 * 86400)

    csv_path = tmp_path / "scrobbles_time.csv"
    csv_path.write_text(
        "uts,utc_time,artist,artist_mbid,album,album_mbid,track,track_mbid\n"
        f"{four_years_ago},old,Old Kpop,a1,Alb,al1,Old Hit,t1\n"
        f"{four_years_ago + 200},old,Old Kpop,a1,Alb,al1,Old Hit,t1\n"
        f"{four_years_ago + 400},old,Old Kpop,a1,Alb,al1,Old Hit,t1\n"
        f"{ten_days_ago},recent,Charli xcx,a2,BRAT,al2,360,t2\n"
        f"{now_ts},recent,Charli xcx,a2,BRAT,al2,360,t2\n",
        encoding="utf-8",
    )

    df = load_scrobbles_csv(csv_path, min_playcount=1, recent_window_days=730, half_life_days=365.0)
    old_row = df[df["title"] == "Old Hit"].iloc[0]
    new_row = df[df["title"] == "360"].iloc[0]

    assert old_row["playcount"] == 3
    assert old_row["recent_playcount"] == 0
    assert new_row["playcount"] == 2
    assert new_row["recent_playcount"] == 2
    # Mesmo com menos playcount total, a faixa recente tem recency_score muito maior!
    assert new_row["recency_score"] > old_row["recency_score"] * 5
    assert pd.notna(new_row["last_played_at"])
