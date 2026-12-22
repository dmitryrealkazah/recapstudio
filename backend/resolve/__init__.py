"""Передача готовой версии в открытый проект Resolve Studio."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


# @requirement REQ-OUT-008
# @requirement REQ-OUT-011
def transfer(folder: Path) -> Path:
    folder = folder.resolve(strict=True)
    name = f"RecapStudio-{folder.name[:8]}-{uuid4().hex}"
    target = folder / f"{name}.drt"
    # Нативная библиотека может писать напрямую в stdout или аварийно
    # завершить интерпретатор. Результат возвращаем отдельно от JSONL.
    with TemporaryDirectory() as temp:
        status = Path(temp) / "status"
        script = Path(__file__).with_name("bridge.py")
        process = subprocess.run(
            [sys.executable, "-I", str(script), str(target), str(status)],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        message = status.read_text(encoding="utf-8") if status.is_file() else ""
        if process.returncode == 0 and message == "ok" and target.is_file():
            return target
        if message and message != "ok":
            raise RuntimeError(message)
        raise RuntimeError(
            f"Процесс Resolve завершился неожиданно ({process.returncode}). "
            f"Возможна частичная передача: проверьте {name} и {target}"
        )
