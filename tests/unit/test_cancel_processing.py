from fractions import Fraction
from pathlib import Path
from threading import Event, Thread, current_thread
from unittest.mock import patch

import pytest
from ortools.sat.python import cp_model as cp

from backend.audio import prepare_voice
from backend.edit.allocation import allocate
from experiments.allocation import Part, Row, prepare
from tests.fixtures.vertical import describe


# @verifies REQ-RUN-005
def test_cancel_before_start(tmp_path: Path) -> None:
    stop = Event()
    stop.set()
    with patch("backend.audio.subprocess.Popen") as process:
        with pytest.raises(InterruptedError):
            prepare_voice(describe(tmp_path).phrases, tmp_path / "voice.wav", stop=stop)
        process.assert_not_called()
    assert not list(tmp_path.iterdir())
    with patch.object(cp.CpSolver, "solve") as solve:
        with pytest.raises(InterruptedError):
            allocate((), Fraction(25), stop=stop)
        solve.assert_not_called()


# @verifies REQ-RUN-005
def test_stop_racing_solver_start() -> None:
    rows = prepare(Row(5, 1, (Part("A", 0, 5), Part("B", 8, 13))))
    stop = Event()
    interrupted = Event()
    calls: list[Thread] = []

    def search(model: cp.CpModel) -> cp.CpSolverStatus:
        stop.set()
        assert interrupted.wait(3)
        return cp.FEASIBLE

    def interrupt() -> None:
        calls.append(current_thread())
        # Первый запрос пришёл до инициализации внутреннего SolveWrapper.
        if len(calls) > 1:
            interrupted.set()

    with (
        patch.object(cp.CpSolver, "solve", side_effect=search),
        patch.object(cp.CpSolver, "stop_search", side_effect=interrupt),
        pytest.raises(InterruptedError),
    ):
        allocate(rows, Fraction(25), stop=stop)
    assert not calls[0].is_alive()
    assert allocate(rows, Fraction(25), stop=Event()) == allocate(rows, Fraction(25))


def test_nonoptimal_without_stop_is_still_failure() -> None:
    rows = prepare(Row(5, 1, (Part("A", 0, 5),)))
    with (
        patch.object(cp.CpSolver, "solve", return_value=cp.FEASIBLE),
        pytest.raises(RuntimeError, match="оптимум не доказан"),
    ):
        allocate(rows, Fraction(25), stop=Event())
