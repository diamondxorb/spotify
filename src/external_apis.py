"""Integrações com APIs externas (Deezer para previews de 30s e futuramente Last.fm)"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

DEEZER_SEARCH_URL = "https://api.deezer.com/search"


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
