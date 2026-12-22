import argparse
import base64
import json
import os
import re
import secrets
import struct
import subprocess
import tempfile
import time
import zlib
from http.client import HTTPConnection
from pathlib import Path
from typing import Any

from backend.models import verified_paths
from backend.models.catalog import CANDIDATES, Bundle

HOST = "127.0.0.1"
CTX = 8192
PAIRS = dict(zip(("4b", "8b"), CANDIDATES, strict=True))
Json = dict[str, Any]


def report(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def png(rgb: bytes) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data))
        )

    image = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 288, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + rgb * 512) * 288))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


def chat(content: str | list[Json], properties: Json | None = None) -> Json:
    body: Json = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "stream": False,
        "max_tokens": 128,
        "cache_prompt": False,
    }
    if properties:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "probe",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        }
    return body


def vision(swapped: bool) -> tuple[Json, Json]:
    red, blue = png(b"\xff\0\0"), png(b"\0\0\xff")
    first, second = (blue, red) if swapped else (red, blue)
    body = chat(
        [
            {
                "type": "text",
                "text": "Return JSON with keys red and blue. For each color give the ID "
                "of the matching image. Each ID precedes its image.",
            },
            {"type": "text", "text": "\nID: K7\n"},
            {"type": "image_url", "image_url": {"url": first}},
            {"type": "text", "text": "\nID: M2\n"},
            {"type": "image_url", "image_url": {"url": second}},
        ],
        {"red": {"type": "string"}, "blue": {"type": "string"}},
    )
    expected = {"red": "M2", "blue": "K7"} if swapped else {"red": "K7", "blue": "M2"}
    return body, expected


def check_reply(status: int, reply: Json, expected: Json | str) -> None:
    if status != 200:
        raise ValueError(f"HTTP {status}: {reply}")
    (choice,) = reply["choices"]
    usage = reply["usage"]
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    if not (0 < prompt and 0 < output <= 128 and prompt + output <= CTX):
        raise ValueError(f"Неверный расход токенов: {usage}")
    text = choice["message"]["content"].strip()
    actual = text if isinstance(expected, str) else json.loads(text)
    if choice["finish_reason"] != "stop" or actual != expected:
        raise ValueError(f"Ожидалось {expected}, получено {choice}")


def check_overflow(status: int, reply: Json) -> None:
    error = reply.get("error", {})
    if not (
        status == 400
        and error.get("type") == "exceed_context_size_error"
        and error.get("n_ctx") == CTX
        and error.get("n_prompt_tokens", 0) > CTX
    ):
        raise ValueError(f"Нет подтверждённого отказа по контексту: {status}, {reply}")


def command(
    exe: Path, bundle: Bundle, language: Path, projector: Path, alias: str
) -> list[str]:
    if (
        language.name != bundle.language.filename
        or projector != language.parent / bundle.mmproj.filename
        or language.parent.name != bundle.model.revision
    ):
        raise ValueError("Несовместимая пара GGUF")
    return [
        str(exe),
        "-m",
        str(language),
        "--mmproj",
        str(projector),
        "--alias",
        alias,
        "--host",
        HOST,
        "--port",
        "0",
        "--offline",
        "--no-ui",
        "--log-colors",
        "off",
        "--log-verbosity",
        "4",
        "--device",
        "CUDA0",
        "--parallel",
        "1",
        "--ctx-size",
        str(CTX),
        "--no-context-shift",
        "--fit",
        "off",
        "--n-gpu-layers",
        "all",
        "--mmproj-offload",
    ]


def alive(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        raise RuntimeError(f"Сервер завершился: {process.returncode}")


def request(
    process: subprocess.Popen[bytes], port: int, path: str, body: Json | None = None
) -> tuple[int, Json]:
    alive(process)
    client = HTTPConnection(HOST, port, timeout=180 if body else 5)
    try:
        client.connect()
        alive(process)
        if body:
            client.request(
                "POST", path, json.dumps(body), {"Content-Type": "application/json"}
            )
        else:
            client.request("GET", path)
        response = client.getresponse()
        return response.status, json.loads(response.read())
    finally:
        client.close()


def ready(process: subprocess.Popen[bytes], log: Path, alias: str) -> int:
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        alive(process)
        match = re.search(
            rb"listening on http://(?:localhost|127\.0\.0\.1):(\d+)\s",
            log.read_bytes(),
        )
        if match and (port := int(match[1])):
            status, health = request(process, port, "/health")
            if status == 200 and health.get("status") == "ok":
                status, models = request(process, port, "/v1/models")
                if status != 200 or [m["id"] for m in models["data"]] != [alias]:
                    raise RuntimeError("Не подтверждён экземпляр сервера")
                return port
            if status != 503:
                raise RuntimeError(f"Ошибка готовности: {status} {health}")
        time.sleep(0.25)
    raise TimeoutError(f"Нет готового локального сервера, см. {log}")


def probe(process: subprocess.Popen[bytes], port: int, alias: str) -> None:
    def send(name: str, body: Json) -> tuple[int, Json]:
        start = time.monotonic()
        status, reply = request(
            process, port, "/v1/chat/completions", {"model": alias, **body}
        )
        report(name, seconds=time.monotonic() - start, status=status, reply=reply)
        return status, reply

    prompt = "Reply with exactly the word PLAIN and nothing else."
    check_reply(*send("plain", chat(prompt)), "PLAIN")
    schema = {"marker": {"type": "string", "const": "S06"}}
    check_reply(*send("schema", chat(prompt, schema)), {"marker": "S06"})
    for swapped in (False, True):
        body, expected = vision(swapped)
        check_reply(*send("swap" if swapped else "original", body), expected)
    check_overflow(*send("overflow", chat(" x" * (CTX + 1))))
    alive(process)


def run(args: list[str], log: Path, alias: str) -> None:
    start = time.monotonic()
    with log.open("xb") as stream:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith("LLAMA_ARG_")
        }
        process = subprocess.Popen(
            args, stdout=stream, stderr=subprocess.STDOUT, env=env
        )
        try:
            port = ready(process, log, alias)
            report(
                "ready", pid=process.pid, port=port, seconds=time.monotonic() - start
            )
            probe(process, port, alias)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
            report("exit", pid=process.pid, code=process.wait(timeout=10))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pair", choices=PAIRS)
    bundle = PAIRS[parser.parse_args().pair]
    exe = Path(os.environ["RECAP_LLAMA_SERVER"])
    if not exe.is_absolute() or not exe.is_file():
        raise ValueError("Нужен абсолютный путь к локальному llama-server")
    log = Path(tempfile.mkdtemp(prefix="recap-s06-")) / "server.log"
    report(
        "start",
        log=str(log),
        bundle=bundle.model.bundle_id,
        revision=bundle.model.revision,
    )
    language, projector = verified_paths(bundle.model)
    alias = "s06-" + secrets.token_hex(16)
    other = next(pair for pair in CANDIDATES if pair != bundle)
    try:
        command(
            exe, bundle, language, projector.with_name(other.mmproj.filename), alias
        )
    except ValueError:
        report("mismatch_rejected")
    else:
        raise RuntimeError("Принят чужой mmproj")
    run(command(exe, bundle, language, projector, alias), log, alias)
    report("protocol_ok")


if __name__ == "__main__":
    main()
