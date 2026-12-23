"""Дочерний backend: настоящий загрузчик, вместо сети — байты имени файла."""

import os
import runpy
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import replace
from io import BytesIO
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend import models
from backend.contracts import ModelVersion
from backend.models.speech_catalog import SPEECH_BUNDLES
from tests.integration.test_model_ipc import HELLO, SELECT, Client, small

BUNDLES = tuple(
    replace(bundle, files=tuple(small(f, f.filename.encode()) for f in bundle.files))
    for bundle in SPEECH_BUNDLES
)


def peer(mode: str) -> None:
    def fetch(url: str, *, timeout: int) -> BytesIO:
        filename = url.rsplit("/", 1)[1]
        data = filename.encode()
        if mode == "corrupt" and filename == BUNDLES[0].files[-1].filename:
            data = b"x" * len(data)
        return BytesIO(data)

    opener = Mock()
    opener.open.side_effect = fetch
    storage = TemporaryDirectory()
    with (
        storage as root,
        patch.dict(os.environ, LOCALAPPDATA=root, XDG_DATA_HOME=root),
        patch.object(models, "SPEECH_BUNDLES", BUNDLES),
        patch.object(models, "build_opener", return_value=opener),
    ):
        if mode == "crash":

            def crash(
                model: ModelVersion, stop: Event, progress: models.Progress
            ) -> None:
                bundle = BUNDLES[0]
                assert model == bundle.model
                progress("download", 0, bundle.size_bytes, bundle.files[0].filename)
                storage.cleanup()  # os._exit не вызывает __exit__.
                os._exit(17)

            with patch.object(models, "download", crash):
                runpy.run_module("backend", run_name="__main__")
        elif mode == "stop":
            # Не завершаем попытку между двумя командами stop.
            twice = Event()

            class Stop(Event):
                def set(self) -> None:
                    if self.is_set():
                        twice.set()
                    super().set()

            def wait(
                model: ModelVersion, stop: Event, progress: models.Progress
            ) -> None:
                bundle = BUNDLES[0]
                assert model == bundle.model
                progress("download", 0, bundle.size_bytes, bundle.files[0].filename)
                assert twice.wait(10) and stop.is_set()
                raise models.Cancelled

            with (
                patch("backend.ipc.Event", Stop),
                patch.object(models, "download", wait),
            ):
                runpy.run_module("backend", run_name="__main__")
        else:
            runpy.run_module("backend", run_name="__main__")
        if mode in ("offline", "stop"):
            opener.open.assert_not_called()


@pytest.fixture
def client(request: pytest.FixtureRequest) -> Iterator[Client]:
    with subprocess.Popen(
        [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            "-m",
            "tests.integration.test_speech_model_ipc",
            request.param,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        ipc = Client(child)
        try:
            assert ipc.call("hello", **HELLO)["result"] == HELLO
            yield ipc
        finally:
            rest, _ = child.communicate(timeout=15)
            assert not rest and child.returncode == 0


# @verifies REQ-ASR-001
# @verifies REQ-ASR-002
@pytest.mark.parametrize("client", ["offline"], indirect=True)
def test_catalog_and_selection(client: Client) -> None:
    catalog = client.call("models")["result"]
    assert catalog["speechModels"] == [
        {
            "bundleId": b.model.bundle_id,
            "revision": b.model.revision,
            "title": b.title,
            "files": [
                {"filename": f.filename, "sizeBytes": f.size_bytes} for f in b.files
            ],
            "state": "available",
        }
        for b in BUNDLES
    ]
    first, second = catalog["speechModels"]
    valid = {"bundleId": first["bundleId"], "revision": first["revision"]}
    for change in (
        {"bundleId": "unknown"},
        {"revision": second["revision"]},
        {"bundleId": "https://example.org/model"},
        {"bundleId": "C:/model"},
        {"path": "local"},
        {"url": "remote"},
    ):
        assert (
            client.call("download", **(valid | change))["error"]["code"]
            == "invalidModel"
        )


# @verifies REQ-ASR-003
@pytest.mark.parametrize("client", ["stop"], indirect=True)
def test_stop_twice(client: Client) -> None:
    model = BUNDLES[0].model
    params = {"bundleId": model.bundle_id, "revision": model.revision}
    run = client.call("download", **params)["result"]
    progress = client.read()
    assert progress["event"] == "progress" and progress["runId"] == run["runId"]
    assert client.call("hello", **HELLO)["result"] == HELLO
    assert client.call("models")["result"]["activeDownload"] == params | run
    assert client.call("download", **SELECT)["error"]["code"] == "busy"
    assert client.call("build", inputRevision="v1")["error"]["code"] == "busy"
    for _ in range(2):
        assert client.call("stop", **run)["result"] == dict(**run, accepted=True)
    assert client.read() == dict(type="event", event="stopped", stage="download", **run)
    assert client.call("stop", **run)["error"]["code"] == "notRunning"
    catalog = client.call("models")["result"]
    assert "activeDownload" not in catalog
    assert catalog["speechModels"][0]["state"] == "available"


# @verifies REQ-ASR-003
# @verifies REQ-ASR-004
@pytest.mark.parametrize("client", ["corrupt"], indirect=True)
def test_last_file_failure(client: Client) -> None:
    model = BUNDLES[0].model
    run = client.call("download", bundleId=model.bundle_id, revision=model.revision)[
        "result"
    ]
    while (event := client.read())["event"] == "progress":
        assert event["runId"] == run["runId"]
    assert event["event"] == "failed" and event["runId"] == run["runId"]
    assert event["stage"] == "verify" and "SHA-256" in event["error"]["message"]
    catalog = client.call("models")["result"]
    assert "activeDownload" not in catalog
    assert catalog["speechModels"][0]["state"] == "available"


if __name__ == "__main__":
    peer(sys.argv[1])
