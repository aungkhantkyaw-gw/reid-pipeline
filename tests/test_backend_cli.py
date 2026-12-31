from pathlib import Path
import runpy
import sys

import pytest

from reid_pipeline import api


@pytest.fixture
def launch(monkeypatch):
    for name in ("DATABASE_URL", "MEDIA_ROOT", "DETECTOR_MANIFEST", "MODEL_MANIFEST",
                 "API_PORT", "WEB_PORT", "CUDA_DEVICE", "STORE_RAW_DETECTIONS"):
        monkeypatch.delenv("REID_" + name, raising=False)
    calls = []
    monkeypatch.setattr(api, "build_service", lambda settings: settings)
    monkeypatch.setattr(api, "create_app", lambda settings: settings)
    monkeypatch.setattr(api.uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    return calls


def test_project_entrypoint_starts_both_with_one_dsn(monkeypatch, launch):
    dsn = "postgresql://semantic_va@127.0.0.1:5432/reid_pipeline"
    monkeypatch.setenv("REID_DATABASE_URL", "postgresql://unused")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setattr(sys, "argv", ["src.main", "--mode", "both", "--dsn", dsn])
    runpy.run_module("src.main", run_name="__main__")
    (settings, server), = launch
    assert settings.dsn == dsn
    assert settings.store_raw_detections is False
    assert settings.media_root == Path("data")
    assert settings.detector_manifest == Path("data/detector-manifest.json")
    assert settings.reid_manifest == Path("data/dlp02-models/reid-manifest.json")
    assert (settings.gpu, settings.web_port) == (0, 3000)
    assert (server["host"], server["port"], server["workers"]) == ("127.0.0.1", 8080, 1)


@pytest.mark.parametrize(("value", "enabled"), [("True", True), ("1", True), ("false", False), ("0", False)])
def test_raw_detection_setting(monkeypatch, launch, value, enabled):
    monkeypatch.setenv("REID_STORE_RAW_DETECTIONS", value)
    api.main(["--dsn", "postgresql://example"])
    assert launch[0][0].store_raw_detections is enabled


def test_invalid_raw_detection_setting(monkeypatch, launch, capsys):
    monkeypatch.setenv("REID_STORE_RAW_DETECTIONS", "maybe")
    with pytest.raises(SystemExit):
        api.main(["--dsn", "postgresql://example"])
    assert "REID_STORE_RAW_DETECTIONS" in capsys.readouterr().err
    assert not launch


def test_original_environment_launch(monkeypatch, launch):
    monkeypatch.setenv("REID_DATABASE_URL", "postgresql://custom")
    monkeypatch.setenv("REID_DETECTOR_MANIFEST", "custom/detector.json")
    monkeypatch.setenv("REID_MODEL_MANIFEST", "custom/reid.json")
    monkeypatch.setenv("REID_API_PORT", "8081")
    api.main([])
    (settings, server), = launch
    assert settings.dsn == "postgresql://custom"
    assert settings.detector_manifest == Path("custom/detector.json")
    assert settings.reid_manifest == Path("custom/reid.json")
    assert server["port"] == 8081


@pytest.mark.parametrize("args", [[], ["--dsn", " "], ["--mode", "index", "--dsn", "postgresql://example"]])
def test_invalid_invocations_stop_before_startup(launch, args):
    with pytest.raises(SystemExit) as error:
        api.main(args)
    assert error.value.code == 2
    assert not launch
