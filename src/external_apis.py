"""Integrações com APIs externas gratuitas (Deezer, ListenBrainz e MusicBrainz)"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEEZER_SEARCH_URL = "https://api.deezer.com/search"
LISTENBRAINZ_BASE_URL = "https://api.listenbrainz.org/1"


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
