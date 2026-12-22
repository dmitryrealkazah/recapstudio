import argparse
import json
import os
import secrets
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import batched
from pathlib import Path
from time import monotonic
from typing import TextIO

from backend.models import verified_paths
from experiments.llama import probe
from experiments.llama.probe import Json
from experiments.qwen import protocol


class CaseError(Exception):
    """Сбой отдельной реплики, не отказ от выбора."""


def write(stream: TextIO, record: Json) -> None:
    print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)


@contextmanager
def server(
    pair: str, log: Path, stats: Json
) -> Iterator[tuple[subprocess.Popen[bytes], int, str]]:
    exe = Path(os.environ["RECAP_LLAMA_SERVER"])
    if not exe.is_absolute() or not exe.is_file():
        raise ValueError("Нужен абсолютный путь к локальному llama-server")
    bundle = probe.PAIRS[pair]
    alias = "s02-" + secrets.token_hex(16)
    args = probe.command(exe, bundle, *verified_paths(bundle.model), alias)
    args.extend(["--no-cache-prompt", "--cache-ram", "0"])
    stats.update(command=args, revision=bundle.model.revision)
    env = {
        k: v for k, v in os.environ.items() if not k.upper().startswith("LLAMA_ARG_")
    }
    with log.open("xb") as stream:
        start = monotonic()
        process = subprocess.Popen(
            args, stdout=stream, stderr=subprocess.STDOUT, env=env
        )
        try:
            probe.report("start", pid=process.pid, log=str(log))
            port = probe.ready(process, log, alias)
            stats["load_seconds"] = monotonic() - start
            probe.report(
                "ready", pid=process.pid, port=port, seconds=stats["load_seconds"]
            )
            yield process, port, alias
            probe.alive(process)
        finally:
            code = process.poll()
            if code is None:
                process.terminate()
                try:
                    code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    code = process.wait(timeout=10)
            probe.report("exit", pid=process.pid, code=code)


def answer(status: int, reply: Json, ids: list[str], stats: Json) -> list[Json]:
    if (
        status == 400
        and reply.get("error", {}).get("type") == "exceed_context_size_error"
    ):
        raise CaseError(f"Переполнение контекста {probe.CTX}")
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {reply}")
    usage = reply["usage"]
    prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
    stats["prompt_tokens"] += prompt
    stats["completion_tokens"] += output
    if prompt + protocol.LIMIT > probe.CTX or reply.get("truncated"):
        raise CaseError(f"Не помещается вход с резервом в контекст {probe.CTX}")
    if not (prompt > 0 and 0 < output <= protocol.LIMIT):
        raise RuntimeError(f"Неверный расход токенов: {usage}")
    if len(reply["choices"]) != 1:
        raise RuntimeError("Ожидался один ответ сервера")
    choice = reply["choices"][0]
    if choice["finish_reason"] == "length":
        raise CaseError(f"Ответ оборван по лимиту {protocol.LIMIT}")
    if choice["finish_reason"] != "stop":
        raise RuntimeError(f"Неожиданное завершение: {choice['finish_reason']}")
    text = choice["message"]["content"]
    if not isinstance(text, str):
        raise protocol.InvalidData("Ожидался текст JSON")
    return protocol.parse(text, ids)


def select(
    connection: tuple[subprocess.Popen[bytes], int, str],
    folder: Path,
    row: Json,
    trace: TextIO,
    stats: Json,
) -> list[Json]:
    process, port, alias = connection
    matches = []
    for group in batched(row["shots"], stats["batch"] // 3):
        ids = [s["id"] for s in group]
        feedback = ""
        for attempt in (1, 2):
            body, detail = protocol.packet(
                folder, row, list(group), stats["neighbors"], feedback
            )
            detail.update(id=row["id"], shots=ids, attempt=attempt)
            stats["requests"] += 1
            stats["retries"] += attempt - 1
            start = monotonic()
            try:
                status, reply = probe.request(
                    process, port, "/v1/chat/completions", {"model": alias, **body}
                )
                detail.update(status=status, reply=reply)
                try:
                    matches.extend(answer(status, reply, ids, stats))
                except protocol.InvalidData as exc:
                    feedback = detail["error"] = str(exc)
                    if attempt == 2:
                        raise CaseError(
                            f"Два неверных ответа для {ids}: {feedback}"
                        ) from exc
                else:
                    break
            except BaseException as exc:
                detail["error"] = repr(exc)
                raise
            finally:
                detail["seconds"] = monotonic() - start
                write(trace, detail)
    return matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pair", choices=probe.PAIRS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, choices=range(3, 13), default=12)
    parser.add_argument("--no-neighbors", action="store_true")
    args = parser.parse_args()
    start = monotonic()
    rows = protocol.cases(args.input / "input.json")
    out = args.output
    out.mkdir()
    stats: Json = {
        "pair": args.pair,
        "batch": args.batch,
        "neighbors": not args.no_neighbors,
        "ctx": probe.CTX,
        "max_tokens": protocol.LIMIT,
        "temperature": 0,
        "requests": 0,
        "retries": 0,
        "failures": 0,
        "completed": 0,
        "cases": len(rows),
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    try:
        with (
            (out / "results.jsonl").open("x", encoding="utf-8") as results,
            (out / "requests.jsonl").open(
                "x", encoding="utf-8", errors="backslashreplace"
            ) as trace,
            server(args.pair, out / "server.log", stats) as connection,
        ):
            for row in rows:
                then = monotonic()
                result = {"id": row["id"]}
                try:
                    result["matches"] = select(
                        connection, args.input, row, trace, stats
                    )
                except CaseError as exc:
                    stats["failures"] += 1
                    result["error"] = str(exc)
                result["seconds"] = monotonic() - then
                write(results, result)
                stats["completed"] += 1
    except BaseException as exc:
        stats["fatal"] = repr(exc)
        raise
    finally:
        stats["seconds"] = monotonic() - start
        with (out / "summary.json").open("x", encoding="utf-8") as stream:
            write(stream, stats)
        probe.report("summary", **stats)
    if stats["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
