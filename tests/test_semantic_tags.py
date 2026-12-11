"""Testes unitários para enriquecimento semântico via MusicBrainz e fallbacks"""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from src.external_apis import (
    clean_and_rank_tags,
    enrich_dataframe_with_countries,
    enrich_dataframe_with_tags,
    fetch_musicbrainz_artist_country,
    fetch_musicbrainz_artist_tags,
    fetch_musicbrainz_recording_tags,
    fetch_theaudiodb_artist_country,
    fetch_theaudiodb_artist_tags,
    get_track_semantic_tags,
)


def _noop_sleep(_: float) -> None:
    return None


def test_clean_and_rank_tags_filters_noise_and_limits_top_5() -> None:
    raw = [
        {"name": "seen live", "count": 999},
        {"name": "2024", "count": 50},
        {"name": "Hyperpop", "count": 120},
        {"name": "electropop", "count": 90},
        {"name": "dance-pop", "count": 70},
        {"name": "synth-pop", "count": 50},
        {"name": "club", "count": 40},
        {"name": "pop", "count": 10},
    ]
    assert clean_and_rank_tags(raw, top_n=5) == [
        "hyperpop",
        "electropop",
        "dance-pop",
        "synth-pop",
        "club",
    ]


def test_fetch_musicbrainz_artist_tags_uses_inc_when_search_has_no_tags() -> None:
    mock_session = MagicMock()

    search_resp = MagicMock()
    search_resp.status_code = 200
    search_resp.json.return_value = {
        "artists": [{"id": "mbid-artist-1", "name": "Charli xcx"}]
    }

    detail_resp = MagicMock()
    detail_resp.status_code = 200
    detail_resp.json.return_value = {
        "genres": [{"name": "hyperpop", "count": 15}, {"name": "pop", "count": 10}],
        "tags": [{"name": "electropop", "count": 12}, {"name": "seen live", "count": 50}],
    }
    mock_session.get.side_effect = [search_resp, detail_resp]

    tags = fetch_musicbrainz_artist_tags(
        "Charli xcx, Lorde",
        session=mock_session,
        rate_limit_seconds=0,
        sleep_fn=_noop_sleep,
    )

    assert tags == ["hyperpop", "electropop", "pop"]
    # Garante que User-Agent foi enviado e que inc=tags+genres foi usado no detalhe
    first_call_headers = mock_session.get.call_args_list[0].kwargs["headers"]
    assert "User-Agent" in first_call_headers
    second_call_params = mock_session.get.call_args_list[1].kwargs["params"]
    assert second_call_params["inc"] == "tags+genres"


def test_fetch_musicbrainz_recording_tags_mocked() -> None:
    mock_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "recordings": [
            {
                "id": "mbid-rec-1",
                "title": "Dreams",
                "tags": [
                    {"name": "soft rock", "count": 20},
                    {"name": "classic rock", "count": 15},
                ],
            }
        ]
    }
    mock_session.get.return_value = resp

    tags = fetch_musicbrainz_recording_tags(
        "Fleetwood Mac",
        "Dreams",
        session=mock_session,
        rate_limit_seconds=0,
        sleep_fn=_noop_sleep,
    )
    assert tags == ["soft rock", "classic rock"]


def test_fetch_theaudiodb_artist_tags_mocked() -> None:
    mock_session = MagicMock()
    resp = MagicMock()
    resp.json.return_value = {
        "artists": [
            {
                "strArtist": "Deftones",
                "strGenre": "Alternative Metal",
                "strStyle": "Shoegaze / Nu Metal",
                "strMood": "Atmospheric",
            }
        ]
    }
    mock_session.get.return_value = resp

    tags = fetch_theaudiodb_artist_tags("Deftones", session=mock_session)
    assert set(tags) == {"alternative metal", "shoegaze", "nu metal", "atmospheric"}


def test_get_track_semantic_tags_falls_back_to_local_genre() -> None:
    tags, source = get_track_semantic_tags(
        artist="Artista Desconhecido",
        title="Faixa Rara",
        local_genre="MPB / Bossa Nova",
        artist_cache={"artista desconhecido": []},
        use_theaudiodb_fallback=False,
    )
    assert tags == ["bossa nova", "mpb"]
    assert source == "local_genre"


def test_enrich_dataframe_with_tags_caches_unique_artists_and_saves_parquet(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[str] = []

    def fake_mb_artist(artist: str | None, **_kwargs) -> list[str]:
        calls.append(str(artist))
        if artist == "Charli xcx":
            return ["hyperpop", "electropop", "dance-pop"]
        return []

    def fake_audiodb(artist: str | None, **_kwargs) -> list[str]:
        if artist == "Artista Indie":
            return ["indie pop"]
        return []

    monkeypatch.setattr("src.external_apis.fetch_musicbrainz_artist_tags", fake_mb_artist)
    monkeypatch.setattr("src.external_apis.fetch_theaudiodb_artist_tags", fake_audiodb)

    df = pd.DataFrame(
        [
            {"artist": "Charli xcx", "title": "360", "genre": None},
            {"artist": "Charli xcx", "title": "365", "genre": None},
            {"artist": "Artista Indie", "title": "Track X", "genre": None},
            {"artist": "Sem API", "title": "Track Y", "genre": "Rock"},
        ]
    )

    cache_json = tmp_path / "artist_cache.json"
    out_parquet = tmp_path / "enriched.parquet"

    enriched = enrich_dataframe_with_tags(
        df,
        artist_cache_path=cache_json,
        output_path=out_parquet,
        rate_limit_seconds=0,
        sleep_fn=_noop_sleep,
    )

    # Charli xcx aparece 2 vezes no DataFrame, mas só deve ser consultada 1 vez!
    assert calls.count("Charli xcx") == 1
    assert cache_json.exists()
    assert out_parquet.exists()

    assert enriched.iloc[0]["tags"] == "hyperpop, electropop, dance-pop"
    assert enriched.iloc[1]["tags"] == "hyperpop, electropop, dance-pop"
    assert enriched.iloc[2]["tags"] == "indie pop"
    assert enriched.iloc[3]["tags"] == "rock"
    assert enriched.iloc[3]["tag_source"] == "local_genre"

    # Segunda execução deve reutilizar 100% do cache (zero novas chamadas)
    calls.clear()
    enrich_dataframe_with_tags(
        df,
        artist_cache_path=cache_json,
        output_path=out_parquet,
        rate_limit_seconds=0,
        sleep_fn=_noop_sleep,
    )
    assert calls == []


def test_fetch_musicbrainz_artist_country_picks_high_score_match() -> None:
    mock_session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "artists": [
            {
                "name": "Charli xcx",
                "score": 100,
                "country": "GB",
                "area": {"name": "United Kingdom"},
                "begin-area": {"name": "Cambridge"},
            }
        ]
    }
    mock_session.get.return_value = resp

    info = fetch_musicbrainz_artist_country(
        "Charli xcx",
        session=mock_session,
        rate_limit_seconds=0,
        sleep_fn=_noop_sleep,
    )
    assert info == {
        "country_code": "GB",
        "country_name": "United Kingdom",
        "origin_area": "Cambridge",
    }


def test_fetch_theaudiodb_artist_country_mocked() -> None:
    mock_session = MagicMock()
    resp = MagicMock()
    resp.json.return_value = {
        "artists": [{"strArtist": "Rita Lee", "strCountryCode": "BR", "strCountry": "Brazil"}]
    }
    mock_session.get.return_value = resp

    info = fetch_theaudiodb_artist_country("Rita Lee", session=mock_session)
    assert info["country_code"] == "BR"
    assert info["country_name"] == "Brazil"


def test_enrich_dataframe_with_countries_caches_and_saves_parquet(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[str] = []

    def fake_mb_country(artist: str | None, **_kwargs) -> dict[str, str | None]:
        calls.append(str(artist))
        if artist == "Charli xcx":
            return {"country_code": "GB", "country_name": "United Kingdom", "origin_area": "Cambridge"}
        return {"country_code": None, "country_name": None, "origin_area": None}

    def fake_adb_country(artist: str | None, **_kwargs) -> dict[str, str | None]:
        if artist == "Rita Lee":
            return {"country_code": "BR", "country_name": "Brazil", "origin_area": "São Paulo"}
        return {"country_code": None, "country_name": None, "origin_area": None}

    monkeypatch.setattr("src.external_apis.fetch_musicbrainz_artist_country", fake_mb_country)
    monkeypatch.setattr("src.external_apis.fetch_theaudiodb_artist_country", fake_adb_country)

    df = pd.DataFrame(
        [
            {"artist": "Charli xcx", "title": "360", "playcount": 70},
            {"artist": "Charli xcx", "title": "365", "playcount": 50},
            {"artist": "Rita Lee", "title": "Mania de Você", "playcount": 40},
        ]
    )

    cache_json = tmp_path / "country_cache.json"
    out_parquet = tmp_path / "master_countries.parquet"

    enriched = enrich_dataframe_with_countries(
        df,
        artist_cache_path=cache_json,
        output_path=out_parquet,
        rate_limit_seconds=0,
        sleep_fn=_noop_sleep,
    )

    assert calls.count("Charli xcx") == 1
    assert cache_json.exists()
    assert out_parquet.exists()
    assert list(enriched["artist_country_code"]) == ["GB", "GB", "BR"]
    assert list(enriched["artist_origin"]) == ["Cambridge", "Cambridge", "São Paulo"]

    # Segunda execução usa 100% do cache (0 novas chamadas)
    calls.clear()
    enrich_dataframe_with_countries(
        df,
        artist_cache_path=cache_json,
        output_path=out_parquet,
        rate_limit_seconds=0,
        sleep_fn=_noop_sleep,
    )
    assert calls == []
