import os
import sys

from backend.ipc import serve
from experiments.vertical import accepts, build

if __name__ == "__main__":
    with open(os.dup(1), "w", encoding="utf-8", newline="\n") as protocol:
        os.dup2(2, 1)
        print("RecapStudio backend", file=sys.stderr)
        # На Windows загрузка DLL NumPy через cp_model в рабочем потоке
        # зависала, пока главный поток читал stdin. Импортируем до чтения
        # команд, не запуская сборку и процессы моделей.
        from backend import pipeline  # noqa: F401

        serve(sys.stdin, protocol, build=build, accepts_build=accepts)
