"""Testes unitários para extração acústica (librosa) e fallback Deezer"""

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.audio_features import (
    AUDIO_FEATURE_COLUMNS,
    CLIP_DURATION,
    TARGET_SR,
    compute_central_clip_window,
    extract_features_dataframe,
    extract_features_from_audio_file,
    extract_track_audio_features,
)
from src.external_apis import download_deezer_preview, search_deezer_preview


def _write_synthetic_wav(
    path: Path,
    duration_sec: float = 3.0,
    sr: int = 44100,
    silent: bool = False,
) -> Path:
    """Cria um arquivo WAV sintético com pulso rítmico e harmônicos para testes com librosa"""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    if silent:
        signal = np.zeros_like(t, dtype=np.float32)
    else:
        # Pulso de 120 BPM (2 batidas por segundo) modulando acordes simples
        envelope = 0.5 * (1.0 + np.sin(2 * np.pi * 2.0 * t))
        signal = (
            0.4 * np.sin(2 * np.pi * 440.0 * t)
            + 0.25 * np.sin(2 * np.pi * 659.25 * t)
            + 0.15 * np.sin(2 * np.pi * 880.0 * t)
        ) * envelope
        signal = signal.astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, signal, sr)
    return path


@pytest.mark.parametrize(
    ("total_duration", "expected"),
    [
        (200.0, (85.0, 30.0)),
        (60.0, (15.0, 30.0)),
        (30.0, (0.0, None)),
        (12.5, (0.0, None)),
        (None, (0.0, 30.0)),
    ],
)
def test_compute_central_clip_window(
    total_duration: float | None,
    expected: tuple[float, float | None],
) -> None:
    assert compute_central_clip_window(total_duration, clip_duration=CLIP_DURATION) == expected


def test_extract_features_from_audio_file_returns_all_descriptors(tmp_path: Path) -> None:
    wav_path = _write_synthetic_wav(tmp_path / "sample.wav", duration_sec=3.0, sr=44100)

    features = extract_features_from_audio_file(wav_path, sr=TARGET_SR)

    assert features is not None
    assert set(features.keys()) == set(AUDIO_FEATURE_COLUMNS)
    for key, value in features.items():
        assert isinstance(value, float), f"{key} deveria ser float"
        assert np.isfinite(value), f"{key} deveria ser finito"
    assert features["rms_mean"] > 0
    assert features["spectral_centroid_mean"] > 0


def test_extract_features_handles_silent_and_corrupted_files(tmp_path: Path) -> None:
    silent_path = _write_synthetic_wav(tmp_path / "silent.wav", duration_sec=2.0, silent=True)
    corrupted_path = tmp_path / "corrupted.mp3"
    corrupted_path.write_bytes(b"lixo binario invalido")

    assert extract_features_from_audio_file(silent_path) is None
    assert extract_features_from_audio_file(corrupted_path) is None
    assert extract_features_from_audio_file(tmp_path / "nao_existe.mp3") is None


def test_search_and_download_deezer_preview_mocked(tmp_path: Path) -> None:
    mock_session = MagicMock()

    search_resp = MagicMock()
    search_resp.json.return_value = {
        "data": [
            {"title": "Creep", "preview": ""},
            {"title": "Creep", "preview": "https://cdn.deezer.com/preview/creep.mp3"},
        ]
    }
    download_resp = MagicMock()
    download_resp.content = b"fake-mp3-bytes"

    mock_session.get.side_effect = [search_resp, download_resp]

    url = search_deezer_preview("Radiohead", "Creep", session=mock_session)
    assert url == "https://cdn.deezer.com/preview/creep.mp3"

    downloaded = download_deezer_preview(url, cache_dir=tmp_path / "cache", session=mock_session)
    assert downloaded is not None
    assert downloaded.exists()
    assert downloaded.read_bytes() == b"fake-mp3-bytes"


def test_extract_track_uses_deezer_fallback_when_no_local_file(tmp_path: Path) -> None:
    wav_path = _write_synthetic_wav(tmp_path / "preview.wav", duration_sec=2.5, sr=22050)
    wav_bytes = wav_path.read_bytes()

    mock_session = MagicMock()
    search_resp = MagicMock()
    search_resp.json.return_value = {
        "data": [{"title": "Digital Love", "preview": "https://cdn.deezer.com/preview/dl.mp3"}]
    }
    download_resp = MagicMock()
    download_resp.content = wav_bytes
    mock_session.get.side_effect = [search_resp, download_resp]

    result = extract_track_audio_features(
        file_path=None,
        artist="Daft Punk",
        title="Digital Love",
        use_deezer_fallback=True,
        preview_cache_dir=None,
        session=mock_session,
    )

    assert result is not None
    assert result["audio_source"] == "deezer_preview"
    assert result["preview_url"] == "https://cdn.deezer.com/preview/dl.mp3"
    for col in AUDIO_FEATURE_COLUMNS:
        assert col in result


def test_extract_features_dataframe_persists_and_caches_parquet(tmp_path: Path) -> None:
    wav1 = _write_synthetic_wav(tmp_path / "track1.wav", duration_sec=2.0)
    wav2 = _write_synthetic_wav(tmp_path / "track2.wav", duration_sec=2.0)
    out_parquet = tmp_path / "processed" / "features.parquet"

    df_initial = pd.DataFrame(
        [
            {"file_path": str(wav1), "artist": "Artista A", "title": "Musica 1", "duration": 2.0, "source": "mp3"},
        ]
    )
    res1 = extract_features_dataframe(df_initial, use_deezer_fallback=False, output_path=out_parquet)
    assert len(res1) == 1
    assert out_parquet.exists()

    # Segunda execução com track1 (já em cache) + track2 (nova)
    df_updated = pd.DataFrame(
        [
            {"file_path": str(wav1), "artist": "Artista A", "title": "Musica 1", "duration": 2.0, "source": "mp3"},
            {"file_path": str(wav2), "artist": "Artista B", "title": "Musica 2", "duration": 2.0, "source": "mp3"},
        ]
    )
    res2 = extract_features_dataframe(df_updated, use_deezer_fallback=False, output_path=out_parquet)
    assert len(res2) == 2
    assert set(res2["title"]) == {"Musica 1", "Musica 2"}

    reloaded = pd.read_parquet(out_parquet)
    assert len(reloaded) == 2
    for col in AUDIO_FEATURE_COLUMNS:
        assert col in reloaded.columns
