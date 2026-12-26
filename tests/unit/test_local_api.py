from threading import Event

import pytest

from backend.inference.local_api import Target, connect, list_models, targets
from backend.inference.server import Server
from backend.models.profiles import default_settings

TARGET: Target = {
    "baseUrl": "http://localhost:1234/v1",
    "model": "орг/версия 2:Q4@баланс",
    "context": 12288,
    "reasoning": "default",
}


# @verifies REQ-GEN-002
# @verifies REQ-LLM-001
@pytest.mark.parametrize(
    "url",
    [
        "https://localhost:80/v1",
        "http://localhost:0/v1",
        "http://localhost:65536/v1",
        "http://localhost/v1",
        "http://127.1:80/v1",
        "http://[::1]:80/v1",
        "http://localhost.example:80/v1",
        "http://localhost:80@other:80/v1",
        "http://user@localhost:80/v1",
        "http://localhost:80/v1?redirect=x",
        "http://localhost:80/v1#x",
        "http://localhost:80/v1/",
        "http://localhost:80/v1\n",
        "http://localhost:８０/v1",
        "http://127.0.0.2:80/v1",
        None,
    ],
)
def test_only_loopback(url: object, monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_connection(*args: object) -> None:
        pytest.fail("Проверка адреса не должна открывать соединение")

    monkeypatch.setattr("socket.socket.connect", reject_connection)
    with pytest.raises(ValueError):
        targets({"events": {**TARGET, "baseUrl": url}}, {"events"})
    if isinstance(url, str):
        with pytest.raises(ValueError):
            list_models(url)


# @verifies REQ-LLM-002
@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {"draft": TARGET},
        {"events": None},
        {"events": {}},
        *(
            {"events": {**TARGET, **change}}
            for change in (
                {"model": " "},
                {"model": 42},
                {"reasoning": "medium"},
                {"context": 12288.0},
                {"context": True},
                {"context": 8192},
                {"context": 131073},
                {"extra": "x"},
            )
        ),
    ],
)
def test_strict_stage_assignments(value: object) -> None:
    with pytest.raises(ValueError):
        targets(value, {"events"})


# @verifies REQ-LLM-002
def test_builtin_uses_unchanged_factory_and_profile() -> None:
    class Builtin(Server):
        pass

    profile, stop = default_settings(), Event()
    models = targets({"events": TARGET}, {"events", "draft"})
    assert models == {"events": TARGET}
    assert targets({}, {"draft"}) == {}
    with connect(models.get("draft"), profile, stop, Builtin) as client:
        assert isinstance(client, Builtin)
        assert client._settings is profile and client._cancel is stop
