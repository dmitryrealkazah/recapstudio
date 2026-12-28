import hashlib
import multiprocessing
import os
from dataclasses import replace
from http.client import HTTPMessage
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError, URLError

import pytest

from backend import models
from backend.cache import clear_cache
from backend.contracts import ModelVersion, Weights
from backend.ipc import model_commands
from backend.models import _staging
from backend.models.catalog import QWEN_4B
from backend.models.speech_catalog import (
    ALIGNMENT,
    GIGAAM,
    WHISPER,
    SpeechBundle,
    speech_bundle,
)
from backend.project import Draft, create_project, open_project


def small(file: Weights) -> Weights:
    data = file.filename.encode()
    return replace(file, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


@pytest.fixture
def network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(
        models,
        "SPEECH_BUNDLES",
        tuple(
            replace(bundle, files=tuple(map(small, bundle.files)))
            for bundle in (WHISPER, GIGAAM)
        ),
    )
    qwen = replace(
        QWEN_4B, language=small(QWEN_4B.language), mmproj=small(QWEN_4B.mmproj)
    )
    monkeypatch.setattr(models, "CANDIDATES", (qwen,))

    def fetch(url: str, *, timeout: int) -> BytesIO:
        return BytesIO(url.rsplit("/", 1)[1].encode())

    opener = Mock()
    opener.open.side_effect = fetch
    monkeypatch.setattr(models, "build_opener", Mock(return_value=opener))
    result: Mock = opener.open
    return result


# @verifies REQ-ASR-001
# @verifies REQ-ASR-011
def test_alignment_install(
    network: Mock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bundle = replace(ALIGNMENT, files=tuple(map(small, ALIGNMENT.files)))
    monkeypatch.setattr(models, "ALIGNMENT", bundle)
    model = bundle.model
    catalog = model_commands.catalog(locations=True)
    (entry,) = catalog["alignmentModels"]
    assert entry["bundleId"] == model.bundle_id == "internalhell/wav2vec2-large-ru-5ep"
    assert entry["revision"] == "0595511b9ca3621f55f0fd5f8f4ef4c9edd0f07f"
    assert {file["filename"] for file in entry["files"]} == {
        "config.json",
        "model.safetensors",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.json",
    }
    assert [item["title"] for item in catalog["speechModels"]] == [
        WHISPER.title,
        GIGAAM.title,
    ]
    with pytest.raises(ValueError):
        speech_bundle(model)
    network.assert_not_called()
    destination = tmp_path / "свои веса"
    models.download(model, Event(), destination=destination)
    assert network.call_count == 6
    network.reset_mock()
    folder = destination / model.revision
    assert models.verified_alignment_directory(Event()) == folder
    models.download(model, Event(), existing=folder)
    assert (
        model_commands.catalog(locations=True)["alignmentModels"][0]["state"]
        == "downloaded"
    )
    network.assert_not_called()


# @verifies REQ-ASR-004
# @verifies REQ-GEN-002
def test_alignment_damage(network: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = replace(ALIGNMENT, files=tuple(map(small, ALIGNMENT.files)))
    monkeypatch.setattr(models, "ALIGNMENT", bundle)
    models.download(bundle.model, Event())
    network.reset_mock()
    folder = models.verified_alignment_directory(Event())
    extra = folder / "adapter_config.json"
    extra.touch()
    with pytest.raises(models.Damaged, match="Посторонние"):
        models.verified_alignment_directory(Event())
    extra.unlink()
    for file in bundle.files:
        path = folder / file.filename
        path.unlink()
        with pytest.raises(models.Damaged, match="Отсутствует"):
            models.verified_alignment_directory(Event())
        path.write_bytes(b"x" * file.size_bytes)
        with pytest.raises(models.Damaged, match="SHA-256"):
            models.verified_alignment_directory(Event())
        path.write_bytes(file.filename.encode())
    network.assert_not_called()


# @verifies REQ-ASR-002
# @verifies REQ-ASR-003
@pytest.mark.parametrize("index", [0, 1])
def test_explicit_download_and_recheck(network: Mock, index: int) -> None:
    bundle = models.list_speech_models()[index].bundle
    model = bundle.model
    with pytest.raises(models.ModelError, match=model.revision):
        models.verified_speech_paths(model)
    with pytest.raises(models.ModelError):
        models.verified_paths(model)
    with pytest.raises(models.ModelError):
        models.verified_speech_paths(QWEN_4B.model)
    for unknown in (
        ModelVersion("unknown", model.revision),
        ModelVersion(WHISPER.model.bundle_id, GIGAAM.model.revision),
    ):
        with pytest.raises(models.ModelError):
            models.download(unknown, Event())
    network.assert_not_called()
    updates: list[tuple[str, int, int, str]] = []

    def progress(stage: str, current: int, total: int, name: str) -> None:
        assert models.list_speech_models()[index].status == "available"
        updates.append((stage, current, total, name))

    entry = models.download(model, Event(), progress)
    assert entry == models.SpeechEntry(bundle, "downloaded")
    assert models.list_speech_models()[index] == entry
    assert models.list_speech_models()[1 - index].status == "available"
    expected = []
    for stage in ("download", "verify"):
        count = 0
        for file in bundle.files:
            expected.append((stage, count, bundle.size_bytes, file.filename))
            count += file.size_bytes
            expected.append((stage, count, bundle.size_bytes, file.filename))
    assert updates == expected
    assert models.download(model, Event()) == entry
    paths = models.verified_speech_paths(model)
    assert [path.name for path in paths] == [file.filename for file in bundle.files]
    assert all(path.read_bytes() == path.name.encode() for path in paths)
    assert network.call_args_list == [
        call(bundle.url(file), timeout=30) for file in bundle.files
    ]


# @verifies REQ-ASR-003
# @verifies REQ-ASR-004
@pytest.mark.parametrize("failure", ["download", "verify", "short", "sha256"])
def test_last_file_failure_and_retry(
    network: Mock, failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = models.list_speech_models()[1].bundle
    old = replace(bundle, model=replace(bundle.model, revision="a" * 40))
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (old,))
    models.download(old.model, Event())
    previous = models.verified_speech_paths(old.model)
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (bundle,))
    cancel = Event()
    fetch = network.side_effect

    class Interrupted(BytesIO):
        def read1(self, size: int | None = -1, /) -> bytes:
            cancel.set()
            return self.read(1)

    last = bundle.files[-1]
    data = last.filename.encode()
    streams = [BytesIO(file.filename.encode()) for file in bundle.files[:-1]]
    streams.append(
        {
            "download": Interrupted(data),
            "verify": BytesIO(data),
            "short": BytesIO(data[:-1]),
            "sha256": BytesIO(b"x" * len(data)),
        }[failure]
    )
    network.side_effect = streams

    def stop(stage: str, current: int, total: int, name: str) -> None:
        if failure == stage == "verify" and current == total:
            cancel.set()

    if failure in ("download", "verify"):
        with pytest.raises(models.Cancelled):
            models.download(bundle.model, cancel, stop)
    else:
        with pytest.raises(models.Damaged, match=last.filename):
            models.download(bundle.model, cancel, stop)
    assert models.list_speech_models()[0].status == "available"
    with pytest.raises(models.ModelError):
        models.verified_speech_paths(bundle.model)
    assert list((tmp_path / "RecapStudio/models").iterdir()) == [previous[0].parent]
    network.side_effect = fetch
    assert models.download(bundle.model, Event()).status == "downloaded"
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (old,))
    assert models.verified_speech_paths(old.model) == previous


# @verifies REQ-ASR-004
def test_same_size_substitution_and_repair(network: Mock) -> None:
    model = GIGAAM.model
    models.download(model, Event())
    paths = models.verified_speech_paths(model)
    for path in paths:
        info = path.stat()
        path.write_bytes(b"x" * info.st_size)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        network.reset_mock()
        with pytest.raises(models.Damaged, match="SHA-256"):
            models.verified_speech_paths(model)
        assert models.list_speech_models()[1].status == "damaged"
        network.assert_not_called()
        models.download(model, Event())
        assert models.verified_speech_paths(model) == paths
        assert network.call_count == len(paths)


def check_after_restart(bundle: SpeechBundle, paths: tuple[Path, ...]) -> None:
    with (
        patch.object(models, "SPEECH_BUNDLES", (bundle,)),
        patch.object(models, "build_opener", side_effect=AssertionError),
    ):
        assert models.list_speech_models()[0].status == "downloaded"
        assert models.verified_speech_paths(bundle.model) == paths


# @verifies REQ-ASR-005
# @verifies REQ-MDL-003
def test_shared_storage_and_lock(network: Mock, tmp_path: Path) -> None:
    qwen = models.download(QWEN_4B.model, Event())
    pair = models.verified_paths(QWEN_4B.model)
    marker = pair[0].parent / ".verified"
    snapshot = marker.read_bytes()
    model = WHISPER.model

    def compete(stage: str, current: int, total: int, name: str) -> None:
        if stage == "download" and current == 0:
            with pytest.raises(models.ModelError, match="другом процессе"):
                models.download(QWEN_4B.model, Event())

    entry = models.download(model, Event(), compete)
    paths = models.verified_speech_paths(model)
    network.reset_mock()
    for name in ("А", "Б"):
        directory = tmp_path / name
        create_project(directory, Draft(name, 2.5))
        clear_cache(open_project(directory))
        assert models.list_speech_models()[0] == entry
        assert models.verified_speech_paths(model) == paths
        assert models.list_models() == (qwen,)
        assert models.verified_paths(QWEN_4B.model) == pair
        assert marker.read_bytes() == snapshot
    network.assert_not_called()
    process = multiprocessing.get_context("spawn").Process(
        target=check_after_restart, args=(entry.bundle, paths)
    )
    process.start()
    process.join()
    assert process.exitcode == 0


def test_qwen_install_recovers_interrupted_speech_publish(network: Mock) -> None:
    bundle = models.list_speech_models()[0].bundle
    models.download(bundle.model, Event())
    directory = models.verified_speech_paths(bundle.model)[0].parent
    root = directory.parent
    with _staging.exclusive(root), _staging.attempt(root, bundle) as staging:
        hold = staging.parent / "hold"
        hold.touch()
        (staging / bundle.files[-1].filename).write_bytes(b"partial")
        directory.rename(staging.parent / "damaged")
    hold.unlink()
    models.download(QWEN_4B.model, Event())
    assert not staging.parent.exists()
    assert models.verified_speech_paths(bundle.model)[0].parent == directory
    assert network.call_count == len(bundle.files) + 2


# @verifies REQ-ASR-002
# @verifies REQ-ASR-003
@pytest.mark.parametrize("failure", ["open", "read", "reset"])
def test_retry_only_gigaam_vad(network: Mock, failure: str) -> None:
    bundle = models.list_speech_models()[1].bundle
    vad = next(file for file in bundle.files if file.filename == "vad.safetensors")
    index = bundle.files.index(vad)
    start = sum(file.size_bytes for file in bundle.files[:index])
    updates: list[int] = []
    cancel = Event()

    class Broken(BytesIO):
        def read1(self, size: int | None = -1, /) -> bytes:
            if not self.tell():
                return self.read(3)
            if failure == "reset":
                raise ConnectionResetError("private")
            raise TimeoutError("private")

    streams: list[BytesIO | Exception] = [
        BytesIO(file.filename.encode()) for file in bundle.files
    ]
    streams.insert(
        index, TimeoutError("private") if failure == "open" else Broken(b"bad")
    )
    network.side_effect = streams

    def progress(stage: str, current: int, total: int, name: str) -> None:
        assert total == bundle.size_bytes
        if stage == "download" and name == vad.filename:
            updates.append(current)

    with (
        patch.object(cancel, "wait", return_value=False) as wait,
        patch.object(models, "time", Mock(monotonic=Mock(side_effect=range(100)))),
    ):
        entry = models.download(bundle.model, cancel, progress)
    wait.assert_called_once_with(0.5)
    assert entry.status == "downloaded"
    expected = [start] if failure == "open" else [start, start + 3]
    assert updates == [*expected, start, start + vad.size_bytes]
    urls = [bundle.url(file) for file in bundle.files]
    urls.insert(index, bundle.url(vad))
    assert [request.args[0] for request in network.call_args_list] == urls
    paths = models.verified_speech_paths(bundle.model)
    assert paths[index].read_bytes() == vad.filename.encode()


# @verifies REQ-ASR-003
# @verifies REQ-ASR-004
@pytest.mark.parametrize(
    ("failure", "reason", "attempts"),
    [(503, "HTTP 503", 3), (403, "HTTP 403", 1), (0, "Истекло время", 3)],
)
def test_network_failure_is_bounded_and_safe(
    network: Mock, tmp_path: Path, failure: int, reason: str, attempts: int
) -> None:
    secret = "https://private.example/weights?token=secret"
    cancel = Event()
    network.side_effect = [
        HTTPError(secret, failure, secret, HTTPMessage(), BytesIO())
        if failure
        else URLError(TimeoutError(secret))
        for _ in range(attempts)
    ]
    with (
        patch.object(cancel, "wait", return_value=False) as wait,
        pytest.raises(models.ModelError) as error,
    ):
        models.download(GIGAAM.model, cancel)
    message = str(error.value)
    assert reason in message and GIGAAM.files[0].filename in message
    assert "private" not in message and "secret" not in message
    assert str(tmp_path) not in message
    assert network.call_count == attempts and wait.call_count == attempts - 1
    assert not list((tmp_path / "RecapStudio/models").iterdir())


# @verifies REQ-ASR-003
def test_cancel_during_retry_pause(network: Mock, tmp_path: Path) -> None:
    cancel = Event()
    network.side_effect = TimeoutError()

    def stop(timeout: float) -> bool:
        assert 0 < timeout <= 1
        with pytest.raises(models.ModelError, match="другом процессе"):
            models.download(QWEN_4B.model, Event())
        cancel.set()
        return True

    with patch.object(cancel, "wait", stop), pytest.raises(models.Cancelled):
        models.download(GIGAAM.model, cancel)
    network.assert_called_once()
    assert not list((tmp_path / "RecapStudio/models").iterdir())


@pytest.mark.parametrize("failure", ["write", "publish", "verify"])
def test_local_timeout_never_retries(network: Mock, failure: str) -> None:
    model = GIGAAM.model
    if failure == "verify":
        models.download(model, Event())
        network.reset_mock()
    error = TimeoutError("private-path")
    original = Path.open

    class FullDisk(BytesIO):
        def write(self, data: object, /) -> int:
            raise error

    def fail_file(path: Path, mode: str = "r") -> object:
        if path.name == GIGAAM.files[0].filename:
            if mode == "xb" and failure == "write":
                return FullDisk()
            if mode == "rb" and failure == "verify":
                raise error
        return original(path, mode)

    fault = (
        patch.object(models, "_publish", side_effect=error)
        if failure == "publish"
        else patch.object(Path, "open", fail_file)
    )
    with fault, pytest.raises(models.ModelError) as exc:
        models.download(model, Event())
    message = str(exc.value)
    assert "private-path" not in message and "сети" not in message
    if failure == "publish":
        assert "опубликовать" in message
        assert network.call_count == len(GIGAAM.files)
    else:
        assert GIGAAM.files[0].filename in message
        assert ("записать" if failure == "write" else "прочитать") in message
        assert network.call_count == (1 if failure == "write" else 0)
