from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from backend.generation import transcript_csv
from backend.project import Draft, create_project
from backend.script import load_subtitle_script
from tests.integration import test_transcription_ipc as asr
from tests.integration.test_model_ipc import Client

client = asr.client
params = asr.params


# @verifies REQ-ASR-010
# @verifies REQ-GEN-015
def test_export_ipc(client: Client, params: dict[str, Any], tmp_path: Path) -> None:
    root = tmp_path / "Проект"
    saved = (root / "project.json").read_bytes()
    run = client.call("transcribe", **params)["result"]
    asr.progress(client, run)
    request = {
        "inputRevision": params["inputRevision"],
        "transcriptId": client.read()["transcriptId"],
    }
    method = "exportTranscript"
    assert "error" in client.call(method, **request, path="выбор.csv", text="чужой")
    assert not list(root.glob("*.csv"))
    first = client.call(method, **request)["result"]
    path = Path(first["path"])
    assert first["count"] == 2 and path.parent == root
    phrases = load_subtitle_script(path, Fraction(10))
    assert [(p.anchor_ms, p.text) for p in phrases] == [
        (400, "Я нашла ключ!"),
        (9000, "Я открыла дверь."),
    ]
    path.write_bytes(b"edited")
    other = Path(client.call(method, **request)["result"]["path"])
    assert other != path and path.read_bytes() == b"edited"
    assert load_subtitle_script(other, Fraction(10)) == phrases
    assert (root / "project.json").read_bytes() == saved
    assert "result" in client.call("clearCache", inputRevision=request["inputRevision"])
    assert "удалена" in client.call(method, **request)["error"]["message"]
    assert set(root.glob("*.csv")) == {path, other}
    another = tmp_path / "Другой"
    create_project(another, Draft("Другой", 5))
    opened = client.call("open", path=str(another))["result"]
    assert client.call(method, **request)["error"]["code"] == "projectError"
    request["inputRevision"] = opened["inputRevision"]
    assert "error" in client.call(method, **request)
    assert not list(another.glob("*.csv"))


# @verifies REQ-TEXT-005
# @verifies REQ-GEN-015
def test_round_trip(tmp_path: Path) -> None:
    selected = tmp_path / "transcript-org-model-001.csv"
    project = create_project(tmp_path, Draft("Серия", 5, csv=selected))
    text = ' «Да»; "точно"\r\nВторая строка! '
    result = {
        "bundleId": "org/model",
        "segments": [{"startMs": -50, "text": text}, {"startMs": 3723004, "text": "Я"}],
    }
    with patch.object(transcript_csv, "read_transcript_by_id", return_value=result):
        path, count = transcript_csv.export_transcript(project, "id")
        assert not selected.exists()
        selected.write_bytes(b"original")
        second, _ = transcript_csv.export_transcript(project, "id")
    assert selected.read_bytes() == b"original" and second != path
    assert count == 2 and path.parent == tmp_path
    assert path.read_bytes().startswith(b"\xef\xbb\xbfid;time;text\r\n")
    phrases = load_subtitle_script(path, Fraction(4000))
    assert [(p.phrase_id, p.anchor_ms, p.text) for p in phrases] == [
        ("001", 0, text),
        ("002", 3723004, "Я"),
    ]


# @verifies REQ-ASR-010
def test_no_partial_export(tmp_path: Path) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    before = set(tmp_path.iterdir())
    segments: list[dict[str, object]] = []
    result = {"bundleId": "model", "segments": segments}
    with patch.object(transcript_csv, "read_transcript_by_id", return_value=result):
        with pytest.raises(ValueError, match="Нет речи"):
            transcript_csv.export_transcript(project, "id")
        segments.extend(
            [{"startMs": 1, "text": "Да"}, {"startMs": 2, "text": "\ud800"}]
        )
        with pytest.raises(UnicodeEncodeError):
            transcript_csv.export_transcript(project, "id")
    assert set(tmp_path.iterdir()) == before
