"""Integrações com APIs externas gratuitas (Deezer, ListenBrainz e MusicBrainz)"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEEZER_SEARCH_URL = "https://api.deezer.com/search"
LISTENBRAINZ_BASE_URL = "https://api.listenbrainz.org/1"
MUSICBRAINZ_BASE_URL = "https://musicbrainz.org/ws/2"
THEAUDIODB_SEARCH_URL = "https://www.theaudiodb.com/api/v1/json/123/search.php"

DEFAULT_MB_USER_AGENT = (
    "HybridMusicRecSys/0.1 (https://github.com/hybrid-music-recsys)"
)
DEFAULT_ARTIST_TAGS_CACHE = Path("data/raw/musicbrainz_artist_tags_cache.json")
DEFAULT_ARTIST_COUNTRY_CACHE = Path("data/raw/musicbrainz_artist_country_cache.json")
DEFAULT_UNIFIED_INPUT = Path("data/processed/unified_library.parquet")
DEFAULT_MASTER_INPUT = Path("data/processed/library_master.parquet")

# Overrides manuais para artistas com homônimos no MusicBrainz
ARTIST_COUNTRY_OVERRIDES: dict[str, dict[str, str | None]] = {
    "marina": {
        "country_code": "GB",
        "country_name": "United Kingdom",
        "origin_area": "Wales",
    },
    "marina and the diamonds": {
        "country_code": "GB",
        "country_name": "United Kingdom",
        "origin_area": "Wales",
    },
}

_NOISY_TAGS = {
    "seen live",
    "favorite",
    "favorites",
    "favourite",
    "favourites",
    "my music",
    "under 2000 listeners",
    "awesome",
    "love",
    "loved",
    "beautiful",
    "best",
    "good",
    "cool",
    "check out",
    "spotify",
}
_PURE_DIGITS_RE = re.compile(r"^\d+$")
_LAST_MB_CALL_TS = 0.0


def _query_deezer(
    query: str,
    session: requests.Session | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Executa uma busca na API pública da Deezer e retorna a lista de resultados"""
    client = session or requests
    try:
        response = client.get(
            DEEZER_SEARCH_URL,
            params={"q": query, "limit": 5},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Falha ao consultar API da Deezer para '%s': %s", query, exc)
        return []

    data = payload.get("data", [])
    return data if isinstance(data, list) else []


def search_deezer_preview(
    artist: str | None,
    title: str | None,
    session: requests.Session | None = None,
    timeout: float = 10.0,
) -> str | None:
    """Busca a URL do preview MP3 de 30s na API pública da Deezer

    Primeiro tenta busca estruturada (`artist:"..." track:"..."`) e, se não encontrar,
    faz fallback para busca textual simples
    """
    clean_artist = (artist or "").strip()
    clean_title = (title or "").strip()

    if not clean_title and not clean_artist:
        return None

    queries: list[str] = []
    if clean_artist and clean_title:
        queries.append(f'artist:"{clean_artist}" track:"{clean_title}"')
        queries.append(f"{clean_artist} {clean_title}")
    elif clean_title:
        queries.append(f'track:"{clean_title}"')
        queries.append(clean_title)
    else:
        queries.append(clean_artist)

    for query in queries:
        results = _query_deezer(query, session=session, timeout=timeout)
        for item in results:
            preview_url = str(item.get("preview") or "").strip()
            if preview_url:
                return preview_url

    return None


def search_deezer_track_media(
    artist: str | None,
    title: str | None,
    session: requests.Session | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Busca capa de álbum em alta resolução, preview de 30s, duração e link na API pública da Deezer"""
    empty: dict[str, Any] = {
        "cover_url": None,
        "preview_url": None,
        "deezer_link": None,
        "duration": None,
        "album_title": None,
    }
    clean_artist = (artist or "").strip()
    clean_title = (title or "").strip()

    if not clean_title and not clean_artist:
        return empty

    queries: list[str] = []
    if clean_artist and clean_title:
        queries.append(f'artist:"{clean_artist}" track:"{clean_title}"')
        queries.append(f"{clean_artist} {clean_title}")
    elif clean_title:
        queries.append(f'track:"{clean_title}"')
        queries.append(clean_title)
    else:
        queries.append(clean_artist)

    fallback_item: dict[str, Any] | None = None

    for query in queries:
        results = _query_deezer(query, session=session, timeout=timeout)
        if not results:
            continue
        if fallback_item is None:
            fallback_item = results[0]

        chosen = next(
            (item for item in results if str(item.get("preview") or "").strip()),
            None,
        )
        if chosen is not None:
            fallback_item = chosen
            break

    if fallback_item is None:
        return empty

    album = fallback_item.get("album") or {}
    cover_url = (
        album.get("cover_xl")
        or album.get("cover_big")
        or album.get("cover_medium")
        or album.get("cover")
        or None
    )
    preview_url = str(fallback_item.get("preview") or "").strip() or None
    deezer_link = str(fallback_item.get("link") or "").strip() or None
    raw_duration = fallback_item.get("duration")
    duration = float(raw_duration) if raw_duration else None
    album_title = str(album.get("title") or "").strip() or None

    return {
        "cover_url": cover_url,
        "preview_url": preview_url,
        "deezer_link": deezer_link,
        "duration": duration,
        "album_title": album_title,
    }


def download_deezer_preview(
    preview_url: str,
    cache_dir: str | Path | None = None,
    session: requests.Session | None = None,
    timeout: float = 15.0,
) -> Path | None:
    """Baixa o preview MP3 de 30s da Deezer

    Se `cache_dir` for informado, salva com nome determinístico (hash da URL) para reutilização
    Caso contrário, cria um arquivo temporário (responsabilidade do chamador removê-lo)
    """
    if not preview_url:
        return None

    if cache_dir is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        url_hash = hashlib.sha256(preview_url.encode("utf-8")).hexdigest()[:16]
        dest_path = cache_path / f"deezer_{url_hash}.mp3"
        if dest_path.exists() and dest_path.stat().st_size > 0:
            return dest_path
    else:
        tmp = tempfile.NamedTemporaryFile(prefix="deezer_", suffix=".mp3", delete=False)
        dest_path = Path(tmp.name)
        tmp.close()

    client = session or requests
    try:
        response = client.get(preview_url, timeout=timeout)
        response.raise_for_status()
        if not response.content:
            logger.warning("Preview da Deezer retornou conteúdo vazio: %s", preview_url)
            if cache_dir is None and dest_path.exists():
                dest_path.unlink(missing_ok=True)
            return None
        dest_path.write_bytes(response.content)
        return dest_path
    except (requests.RequestException, OSError) as exc:
        logger.warning("Falha ao baixar preview da Deezer (%s): %s", preview_url, exc)
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        return None


def fetch_listenbrainz_top_recordings(
    username: str,
    *,
    time_range: str = "all_time",
    limit: int = 200,
    session: requests.Session | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Busca as faixas mais ouvidas de um usuário público no ListenBrainz

    Retorna uma lista de dicionários com `artist`, `title`, `album` e `playcount`
    """
    clean_user = username.strip()
    if not clean_user:
        return []

    client = session or requests
    url = f"{LISTENBRAINZ_BASE_URL}/stats/user/{clean_user}/recordings"
    results: list[dict[str, Any]] = []
    offset = 0

    while len(results) < limit:
        page_size = min(100, limit - len(results))
        try:
            response = client.get(
                url,
                params={"range": time_range, "count": page_size, "offset": offset},
                timeout=timeout,
            )
            if response.status_code == 204:
                logger.info(
                    "ListenBrainz sem estatísticas calculadas para '%s' (HTTP 204).",
                    clean_user,
                )
                break
            response.raise_for_status()
            payload = response.json().get("payload", {})
        except (requests.RequestException, ValueError) as exc:
            logger.warning(
                "Falha ao consultar top recordings do ListenBrainz para '%s': %s",
                clean_user,
                exc,
            )
            break

        recordings = payload.get("recordings", [])
        if not recordings:
            break

        for rec in recordings:
            title = str(rec.get("track_name") or "").strip()
            artist = str(rec.get("artist_name") or "").strip()
            if not title:
                continue
            album = str(rec.get("release_name") or "").strip() or None
            playcount = int(rec.get("listen_count") or 1)
            results.append(
                {
                    "artist": artist or None,
                    "title": title,
                    "album": album,
                    "playcount": playcount,
                    "duration": None,
                }
            )

        if len(recordings) < page_size:
            break
        offset += len(recordings)

    return results[:limit]


def fetch_listenbrainz_recent_listens(
    username: str,
    *,
    count: int = 200,
    session: requests.Session | None = None,
    timeout: float = 15.0,
) -> list[dict[str, Any]]:
    """Busca o histórico recente de reproduções (listens) de um usuário no ListenBrainz"""
    clean_user = username.strip()
    if not clean_user:
        return []

    client = session or requests
    url = f"{LISTENBRAINZ_BASE_URL}/user/{clean_user}/listens"
    raw_listens: list[dict[str, Any]] = []
    max_ts: int | None = None

    while len(raw_listens) < count:
        page_size = min(100, count - len(raw_listens))
        params: dict[str, Any] = {"count": page_size}
        if max_ts is not None:
            params["max_ts"] = max_ts

        try:
            response = client.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json().get("payload", {})
        except (requests.RequestException, ValueError) as exc:
            logger.warning(
                "Falha ao consultar listens recentes do ListenBrainz para '%s': %s",
                clean_user,
                exc,
            )
            break

        listens = payload.get("listens", [])
        if not listens:
            break

        raw_listens.extend(listens)
        timestamps = [
            int(item["listened_at"])
            for item in listens
            if item.get("listened_at") is not None
        ]
        if not timestamps or len(listens) < page_size:
            break
        max_ts = min(timestamps)

    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    for item in raw_listens[:count]:
        meta = item.get("track_metadata") or {}
        title = str(meta.get("track_name") or "").strip()
        artist = str(meta.get("artist_name") or "").strip()
        if not title:
            continue

        album = str(meta.get("release_name") or "").strip() or None
        additional = meta.get("additional_info") or {}
        duration_ms = additional.get("duration_ms")
        duration = round(float(duration_ms) / 1000.0, 2) if duration_ms else None

        key = (artist.lower(), title.lower())
        if key not in aggregated:
            aggregated[key] = {
                "artist": artist or None,
                "title": title,
                "album": album,
                "playcount": 1,
                "duration": duration,
            }
        else:
            aggregated[key]["playcount"] += 1
            if not aggregated[key]["album"] and album:
                aggregated[key]["album"] = album
            if aggregated[key]["duration"] is None and duration is not None:
                aggregated[key]["duration"] = duration

    return list(aggregated.values())


def _mb_headers(user_agent: str | None = None) -> dict[str, str]:
    ua = user_agent or os.getenv("MUSICBRAINZ_USER_AGENT") or DEFAULT_MB_USER_AGENT
    return {"User-Agent": ua, "Accept": "application/json"}


def _respect_musicbrainz_rate_limit(
    min_interval: float = 1.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Respeita o rate limit oficial do MusicBrainz (máx. 1 req/s)"""
    global _LAST_MB_CALL_TS
    if min_interval <= 0:
        return
    now = time.monotonic()
    elapsed = now - _LAST_MB_CALL_TS
    if _LAST_MB_CALL_TS > 0 and elapsed < min_interval:
        sleep_fn(min_interval - elapsed)
    _LAST_MB_CALL_TS = time.monotonic()


def clean_and_rank_tags(
    raw_items: list[dict[str, Any]] | list[str],
    *,
    top_n: int = 5,
) -> list[str]:
    """Normaliza, filtra ruído e retorna até `top_n` tags únicas ordenadas por relevância"""
    scored: dict[str, int] = {}

    for item in raw_items:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip().lower()
            try:
                count = int(item.get("count", 1))
            except (TypeError, ValueError):
                count = 1
        else:
            name = str(item or "").strip().lower()
            count = 1

        if not name or len(name) < 2:
            continue
        if name in _NOISY_TAGS or _PURE_DIGITS_RE.match(name):
            continue
        if count <= 0:
            continue

        scored[name] = max(scored.get(name, 0), count)

    ordered = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
    return [tag for tag, _ in ordered[:top_n]]


def _extract_primary_artist(artist: str | None) -> str:
    if not artist or (isinstance(artist, float) and pd.isna(artist)):
        return ""
    return str(artist).split(",")[0].split(";")[0].strip()


def _mb_get_json(
    url: str,
    params: dict[str, Any],
    *,
    session: requests.Session | None = None,
    user_agent: str | None = None,
    timeout: float = 12.0,
    rate_limit_seconds: float = 1.15,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any] | None:
    client = session or requests
    backoff_delays = (2.0, 5.0, 10.0)

    for attempt in range(len(backoff_delays) + 1):
        _respect_musicbrainz_rate_limit(min_interval=rate_limit_seconds, sleep_fn=sleep_fn)
        try:
            response = client.get(
                url,
                params={**params, "fmt": "json"},
                headers=_mb_headers(user_agent),
                timeout=timeout,
            )
            if response.status_code == 503 and attempt < len(backoff_delays):
                wait_s = backoff_delays[attempt]
                logger.warning(
                    "MusicBrainz rate limit (503). Aguardando %.0fs (tentativa %d/%d)...",
                    wait_s,
                    attempt + 1,
                    len(backoff_delays),
                )
                sleep_fn(wait_s)
                continue
            response.raise_for_status()
            payload = response.json()
            return payload if isinstance(payload, dict) else None
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Falha ao consultar MusicBrainz (%s): %s", url, exc)
            return None

    return None


def fetch_musicbrainz_artist_tags(
    artist: str | None,
    *,
    top_n: int = 5,
    session: requests.Session | None = None,
    user_agent: str | None = None,
    rate_limit_seconds: float = 1.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Busca as Top-N tags/gêneros de um artista na API aberta do MusicBrainz"""
    primary = _extract_primary_artist(artist)
    if not primary:
        return []

    search_payload = _mb_get_json(
        f"{MUSICBRAINZ_BASE_URL}/artist",
        {"query": f'artist:"{primary}"', "limit": 3},
        session=session,
        user_agent=user_agent,
        rate_limit_seconds=rate_limit_seconds,
        sleep_fn=sleep_fn,
    )
    if not search_payload:
        return []

    artists = search_payload.get("artists") or []
    if not artists:
        return []

    best = artists[0]
    raw_tags = list(best.get("genres") or []) + list(best.get("tags") or [])
    cleaned = clean_and_rank_tags(raw_tags, top_n=top_n)
    if cleaned:
        return cleaned

    mbid = best.get("id")
    if not mbid:
        return []

    detail_payload = _mb_get_json(
        f"{MUSICBRAINZ_BASE_URL}/artist/{mbid}",
        {"inc": "tags+genres"},
        session=session,
        user_agent=user_agent,
        rate_limit_seconds=rate_limit_seconds,
        sleep_fn=sleep_fn,
    )
    if not detail_payload:
        return []

    detail_tags = list(detail_payload.get("genres") or []) + list(detail_payload.get("tags") or [])
    return clean_and_rank_tags(detail_tags, top_n=top_n)


def fetch_musicbrainz_recording_tags(
    artist: str | None,
    title: str | None,
    *,
    top_n: int = 5,
    session: requests.Session | None = None,
    user_agent: str | None = None,
    rate_limit_seconds: float = 1.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Busca as Top-N tags/gêneros de uma gravação (faixa) na API aberta do MusicBrainz"""
    clean_title = (title or "").strip()
    primary_artist = _extract_primary_artist(artist)
    if not clean_title:
        return []

    query = (
        f'recording:"{clean_title}" AND artist:"{primary_artist}"'
        if primary_artist
        else f'recording:"{clean_title}"'
    )
    search_payload = _mb_get_json(
        f"{MUSICBRAINZ_BASE_URL}/recording",
        {"query": query, "limit": 3},
        session=session,
        user_agent=user_agent,
        rate_limit_seconds=rate_limit_seconds,
        sleep_fn=sleep_fn,
    )
    if not search_payload:
        return []

    recordings = search_payload.get("recordings") or []
    if not recordings:
        return []

    best = recordings[0]
    raw_tags = list(best.get("genres") or []) + list(best.get("tags") or [])
    cleaned = clean_and_rank_tags(raw_tags, top_n=top_n)
    if cleaned:
        return cleaned

    mbid = best.get("id")
    if not mbid:
        return []

    detail_payload = _mb_get_json(
        f"{MUSICBRAINZ_BASE_URL}/recording/{mbid}",
        {"inc": "tags+genres"},
        session=session,
        user_agent=user_agent,
        rate_limit_seconds=rate_limit_seconds,
        sleep_fn=sleep_fn,
    )
    if not detail_payload:
        return []

    detail_tags = list(detail_payload.get("genres") or []) + list(detail_payload.get("tags") or [])
    return clean_and_rank_tags(detail_tags, top_n=top_n)


def fetch_theaudiodb_artist_tags(
    artist: str | None,
    *,
    session: requests.Session | None = None,
    timeout: float = 10.0,
) -> list[str]:
    """Fallback gratuito via TheAudioDB para obter gênero, estilo e mood de um artista"""
    primary = _extract_primary_artist(artist)
    if not primary:
        return []

    client = session or requests
    try:
        response = client.get(
            THEAUDIODB_SEARCH_URL,
            params={"s": primary},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Falha ao consultar TheAudioDB para '%s': %s", primary, exc)
        return []

    artists = payload.get("artists") if isinstance(payload, dict) else None
    if not artists:
        return []

    first = artists[0]
    raw_values: list[str] = []
    for field in ("strGenre", "strStyle", "strMood"):
        val = first.get(field)
        if val and str(val).strip() and str(val).strip().lower() != "none":
            for part in re.split(r"[/,;]", str(val)):
                if part.strip():
                    raw_values.append(part.strip())

    return clean_and_rank_tags(raw_values, top_n=5)


def _split_local_genre_fallback(local_genre: str | None) -> list[str]:
    if not local_genre or (isinstance(local_genre, float) and pd.isna(local_genre)):
        return []
    parts = [p.strip() for p in re.split(r"[/,;]", str(local_genre)) if p.strip()]
    return clean_and_rank_tags(parts, top_n=5)


def get_track_semantic_tags(
    *,
    artist: str | None,
    title: str | None = None,
    local_genre: str | None = None,
    top_n: int = 5,
    include_recording: bool = False,
    use_theaudiodb_fallback: bool = True,
    artist_cache: dict[str, list[str]] | None = None,
    session: requests.Session | None = None,
    rate_limit_seconds: float = 1.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[str], str]:
    """Retorna `(top_tags, tag_source)` para uma faixa usando MusicBrainz + fallbacks

    Ordem de prioridade:
    1. MusicBrainz (`recording` se `include_recording=True` + `artist` com cache)
    2. TheAudioDB (gênero/estilo/mood do artista)
    3. Gênero local do MP3 / Exportify
    """
    tags: list[str] = []
    sources_used: list[str] = []

    if include_recording and title:
        rec_tags = fetch_musicbrainz_recording_tags(
            artist,
            title,
            top_n=top_n,
            session=session,
            rate_limit_seconds=rate_limit_seconds,
            sleep_fn=sleep_fn,
        )
        if rec_tags:
            tags.extend(rec_tags)
            sources_used.append("musicbrainz_recording")

    primary_artist = _extract_primary_artist(artist)
    cache_key = primary_artist.lower()
    artist_tags: list[str] = []

    if primary_artist:
        if artist_cache is not None and cache_key in artist_cache:
            artist_tags = list(artist_cache[cache_key])
        else:
            artist_tags = fetch_musicbrainz_artist_tags(
                primary_artist,
                top_n=top_n,
                session=session,
                rate_limit_seconds=rate_limit_seconds,
                sleep_fn=sleep_fn,
            )
            if not artist_tags and use_theaudiodb_fallback:
                artist_tags = fetch_theaudiodb_artist_tags(primary_artist, session=session)
                if artist_tags:
                    sources_used.append("theaudiodb")
            if artist_cache is not None:
                artist_cache[cache_key] = list(artist_tags)

        if artist_tags and "theaudiodb" not in sources_used:
            sources_used.append("musicbrainz_artist")

    for tag in artist_tags:
        if tag not in tags:
            tags.append(tag)

    if tags:
        return tags[:top_n], "+".join(dict.fromkeys(sources_used))

    local_tags = _split_local_genre_fallback(local_genre)
    if local_tags:
        return local_tags[:top_n], "local_genre"

    return [], "none"


def enrich_dataframe_with_tags(
    tracks_df: pd.DataFrame,
    *,
    top_n: int = 5,
    include_recording: bool = False,
    use_theaudiodb_fallback: bool = True,
    artist_cache_path: str | Path | None = DEFAULT_ARTIST_TAGS_CACHE,
    output_path: str | Path | None = None,
    checkpoint_every: int = 20,
    rate_limit_seconds: float = 1.15,
    max_artists: int | None = None,
    retry_empty: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Enriquece um DataFrame de faixas com colunas `tags` (Top-5 separadas por vírgula) e `tag_source`

    Mantém cache persistente por artista em JSON para acelerar reexecuções e respeitar 1 req/s
    """
    cache_file = Path(artist_cache_path) if artist_cache_path else None
    artist_cache: dict[str, list[str]] = {}
    if cache_file and cache_file.exists():
        try:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                artist_cache = {
                    str(k): list(v)
                    for k, v in loaded.items()
                    if not (retry_empty and len(v) == 0)
                }
            logger.info("Cache de tags carregado de %s (%d artistas).", cache_file, len(artist_cache))
        except (OSError, ValueError) as exc:
            logger.warning("Não foi possível ler cache %s: %s", cache_file, exc)

    work = tracks_df.copy()
    work["_primary_artist"] = work["artist"].map(_extract_primary_artist)
    if "playcount" in work.columns:
        artist_order = (
            work[work["_primary_artist"] != ""]
            .groupby("_primary_artist", sort=False)["playcount"]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
    else:
        artist_order = [a for a in work["_primary_artist"].unique().tolist() if a]

    work = work.drop(columns=["_primary_artist"])
    unique_artists = artist_order
    missing_artists = [a for a in unique_artists if a.lower() not in artist_cache]
    if max_artists is not None and max_artists > 0:
        missing_artists = missing_artists[:max_artists]
    logger.info(
        "Enriquecimento semântico: %d faixas, %d artistas únicos (%d novos para consultar)",
        len(work),
        len(unique_artists),
        len(missing_artists),
    )

    with requests.Session() as session:
        # Passo 1: preencher cache de artistas novos (com checkpoint periódico)
        for idx, artist_name in enumerate(missing_artists, start=1):
            key = artist_name.lower()
            tags = fetch_musicbrainz_artist_tags(
                artist_name,
                top_n=top_n,
                session=session,
                rate_limit_seconds=rate_limit_seconds,
                sleep_fn=sleep_fn,
            )
            if not tags and use_theaudiodb_fallback:
                tags = fetch_theaudiodb_artist_tags(artist_name, session=session)
            artist_cache[key] = tags

            if idx % 10 == 0 or idx == len(missing_artists):
                logger.info(
                    "Progresso MusicBrainz (artistas): %d/%d consultados.",
                    idx,
                    len(missing_artists),
                )
            if cache_file and checkpoint_every > 0 and idx % checkpoint_every == 0:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps(artist_cache, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(artist_cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        # Passo 2: aplicar Top-5 tags em cada faixa usando o cache já preenchido
        tags_col: list[str] = []
        source_col: list[str] = []
        lookup_cache = {
            **{a.lower(): [] for a in unique_artists if a.lower() not in artist_cache},
            **artist_cache,
        }
        for row in work.to_dict(orient="records"):
            row_tags, tag_source = get_track_semantic_tags(
                artist=row.get("artist"),
                title=row.get("title"),
                local_genre=row.get("genre"),
                top_n=top_n,
                include_recording=include_recording,
                use_theaudiodb_fallback=use_theaudiodb_fallback,
                artist_cache=lookup_cache,
                session=session,
                rate_limit_seconds=rate_limit_seconds,
                sleep_fn=sleep_fn,
            )
            tags_col.append(", ".join(row_tags))
            source_col.append(tag_source)

    work["tags"] = tags_col
    work["tag_source"] = source_col

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        work.to_parquet(out, index=False)
        logger.info("Dataset com tags semânticas salvo em %s (%d faixas).", out, len(work))

    return work


def fetch_musicbrainz_artist_country(
    artist: str | None,
    *,
    session: requests.Session | None = None,
    user_agent: str | None = None,
    rate_limit_seconds: float = 1.15,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, str | None]:
    """Busca o país (ISO-2) e área de origem de um artista via MusicBrainz"""
    empty: dict[str, str | None] = {
        "country_code": None,
        "country_name": None,
        "origin_area": None,
    }
    primary = _extract_primary_artist(artist)
    if not primary:
        return empty

    override = ARTIST_COUNTRY_OVERRIDES.get(primary.lower())
    if override is not None:
        return dict(override)

    payload = _mb_get_json(
        f"{MUSICBRAINZ_BASE_URL}/artist",
        {"query": f'artist:"{primary}"', "limit": 5},
        session=session,
        user_agent=user_agent,
        rate_limit_seconds=rate_limit_seconds,
        sleep_fn=sleep_fn,
    )
    if not payload:
        return empty

    artists = payload.get("artists") or []
    if not artists:
        return empty

    # Prioriza match com score alto (>= 85) que possua código de país
    chosen = None
    for cand in artists:
        try:
            score = int(cand.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        if score < 85:
            continue
        code = str(cand.get("country") or "").strip().upper()
        if len(code) == 2:
            chosen = cand
            break

    if chosen is None:
        first = artists[0]
        try:
            first_score = int(first.get("score", 0))
        except (TypeError, ValueError):
            first_score = 0
        if first_score >= 85:
            chosen = first

    if chosen is None:
        return empty

    country_code = str(chosen.get("country") or "").strip().upper()
    area = chosen.get("area") or {}
    if len(country_code) != 2:
        iso_codes = area.get("iso-3166-1-codes") or []
        if iso_codes and len(str(iso_codes[0]).strip()) == 2:
            country_code = str(iso_codes[0]).strip().upper()

    if len(country_code) != 2:
        return empty

    country_name = str(area.get("name") or "").strip() or None
    begin_area = chosen.get("begin-area") or {}
    origin_area = str(begin_area.get("name") or "").strip() or None

    return {
        "country_code": country_code,
        "country_name": country_name,
        "origin_area": origin_area,
    }


def fetch_theaudiodb_artist_country(
    artist: str | None,
    *,
    session: requests.Session | None = None,
    timeout: float = 10.0,
) -> dict[str, str | None]:
    """Fallback gratuito via TheAudioDB para país de origem de um artista"""
    empty: dict[str, str | None] = {
        "country_code": None,
        "country_name": None,
        "origin_area": None,
    }
    primary = _extract_primary_artist(artist)
    if not primary:
        return empty

    override = ARTIST_COUNTRY_OVERRIDES.get(primary.lower())
    if override is not None:
        return dict(override)

    client = session or requests
    try:
        response = client.get(
            THEAUDIODB_SEARCH_URL,
            params={"s": primary},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return empty

    artists = payload.get("artists") if isinstance(payload, dict) else None
    if not artists:
        return empty

    first = artists[0]
    code = str(first.get("strCountryCode") or "").strip().upper()
    raw_country = str(first.get("strCountry") or "").strip() or None
    if len(code) != 2:
        return empty

    return {
        "country_code": code,
        "country_name": raw_country,
        "origin_area": raw_country,
    }


def enrich_dataframe_with_countries(
    tracks_df: pd.DataFrame,
    *,
    use_theaudiodb_fallback: bool = True,
    artist_cache_path: str | Path | None = DEFAULT_ARTIST_COUNTRY_CACHE,
    output_path: str | Path | None = None,
    checkpoint_every: int = 20,
    rate_limit_seconds: float = 1.15,
    max_artists: int | None = None,
    retry_empty: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Enriquece um DataFrame com `artist_country_code` (ISO-2), `artist_country` e `artist_origin`

    Ordena os artistas por maior soma de `playcount` e mantém cache incremental em JSON
    """
    cache_file = Path(artist_cache_path) if artist_cache_path else None
    country_cache: dict[str, dict[str, str | None]] = {}

    if cache_file and cache_file.exists():
        try:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if isinstance(v, dict):
                        if retry_empty and not v.get("country_code"):
                            continue
                        country_cache[str(k)] = v
            logger.info("Cache de países carregado de %s (%d artistas).", cache_file, len(country_cache))
        except (OSError, ValueError) as exc:
            logger.warning("Não foi possível ler cache de países %s: %s", cache_file, exc)

    work = tracks_df.copy()
    work["_primary_artist"] = work["artist"].map(_extract_primary_artist)
    if "playcount" in work.columns:
        artist_order = (
            work[work["_primary_artist"] != ""]
            .groupby("_primary_artist", sort=False)["playcount"]
            .sum()
            .sort_values(ascending=False)
            .index.tolist()
        )
    else:
        artist_order = [a for a in work["_primary_artist"].unique().tolist() if a]

    missing_artists = [a for a in artist_order if a.lower() not in country_cache]
    if max_artists is not None and max_artists > 0:
        missing_artists = missing_artists[:max_artists]

    logger.info(
        "Enriquecimento de países: %d faixas, %d artistas únicos (%d novos para consultar).",
        len(work),
        len(artist_order),
        len(missing_artists),
    )

    with requests.Session() as session:
        for idx, artist_name in enumerate(missing_artists, start=1):
            key = artist_name.lower()
            info = fetch_musicbrainz_artist_country(
                artist_name,
                session=session,
                rate_limit_seconds=rate_limit_seconds,
                sleep_fn=sleep_fn,
            )
            if not info.get("country_code") and use_theaudiodb_fallback:
                info = fetch_theaudiodb_artist_country(artist_name, session=session)
            country_cache[key] = info

            if idx % 10 == 0 or idx == len(missing_artists):
                logger.info(
                    "Progresso países (artistas): %d/%d consultados.",
                    idx,
                    len(missing_artists),
                )
            if cache_file and checkpoint_every > 0 and idx % checkpoint_every == 0:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps(country_cache, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(country_cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    codes: list[str | None] = []
    names: list[str | None] = []
    origins: list[str | None] = []

    for primary in work["_primary_artist"].tolist():
        key = primary.lower() if primary else ""
        entry = ARTIST_COUNTRY_OVERRIDES.get(key) or (country_cache.get(key) if key else None)
        codes.append(entry.get("country_code") if entry else None)
        names.append(entry.get("country_name") if entry else None)
        origins.append(entry.get("origin_area") if entry else None)

    work = work.drop(columns=["_primary_artist"])
    work["artist_country_code"] = codes
    work["artist_country"] = names
    work["artist_origin"] = origins

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".parquet.tmp")
        work.to_parquet(tmp, index=False)
        os.replace(tmp, out)
        logger.info("Dataset com países salvo em %s (%d faixas).", out, len(work))

    return work


def main() -> None:
    """CLI: `python -m src.external_apis [--enrich-tags | --enrich-countries] [--max-artists 150]`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Enriquecimento semântico (tags e país de origem) via MusicBrainz + TheAudioDB."
    )
    parser.add_argument(
        "--enrich-tags",
        action="store_true",
        help="Enriquece o dataset Parquet com Top-5 tags semânticas por faixa.",
    )
    parser.add_argument(
        "--enrich-countries",
        action="store_true",
        help="Enriquece o dataset Parquet com país (ISO-2) e área de origem de cada artista.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Dataset Parquet de entrada (padrão: library_master.parquet para países, unified_library.parquet para tags).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Dataset Parquet de saída (padrão: mesmo caminho de --input).",
    )
    parser.add_argument(
        "--recording-tags",
        action="store_true",
        help="Também consulta tags por gravação individual no MusicBrainz (mais lento).",
    )
    parser.add_argument(
        "--max-artists",
        type=int,
        default=None,
        help="Limita quantos artistas novos consultar nesta execução (ordenados por maior playcount).",
    )
    parser.add_argument(
        "--retry-empty",
        action="store_true",
        help="Reconsulta artistas que ficaram sem retorno em execuções anteriores.",
    )
    args = parser.parse_args()

    if not args.enrich_tags and not args.enrich_countries:
        parser.print_help()
        return

    default_in = DEFAULT_MASTER_INPUT if args.enrich_countries else DEFAULT_UNIFIED_INPUT
    input_path = Path(args.input) if args.input else default_in
    output_path = Path(args.output) if args.output else input_path

    if not input_path.exists():
        parser.error(f"Arquivo de entrada não encontrado: {input_path}")

    df = pd.read_parquet(input_path)

    if args.enrich_tags:
        df = enrich_dataframe_with_tags(
            df,
            include_recording=args.recording_tags,
            max_artists=args.max_artists,
            retry_empty=args.retry_empty,
            output_path=output_path,
        )
        with_tags = int((df["tags"].astype(str).str.len() > 0).sum())
        print(f"\nTags concluídas! {with_tags}/{len(df)} faixas com tags salvas em {output_path}")

    if args.enrich_countries:
        df = enrich_dataframe_with_countries(
            df,
            max_artists=args.max_artists,
            retry_empty=args.retry_empty,
            output_path=output_path,
        )
        with_country = int(df["artist_country_code"].notna().sum())
        print(f"\nPaíses concluídos! {with_country}/{len(df)} faixas com país salvo em {output_path}")
        if with_country > 0:
            print("\nTop 10 países por playcount:")
            top_c = (
                df.dropna(subset=["artist_country_code"])
                .groupby("artist_country_code")["playcount"]
                .sum()
                .sort_values(ascending=False)
                .head(10)
            )
            print(top_c.to_string())


if __name__ == "__main__":
    main()
