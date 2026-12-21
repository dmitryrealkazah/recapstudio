import os
import sys

from backend.ipc import serve
from experiments.vertical import accepts, build

if __name__ == "__main__":
    with open(os.dup(1), "w", encoding="utf-8", newline="\n") as protocol:
        os.dup2(2, 1)
        print("RecapStudio backend", file=sys.stderr)
        serve(sys.stdin, protocol, build=build, accepts_build=accepts)
