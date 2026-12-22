import subprocess
from pathlib import Path
from threading import Event, Thread, current_thread
from unittest.mock import Mock, patch

import pytest
from ortools.sat.python import cp_model as cp

from backend import audio
from backend.pipeline import build
from backend.project import Draft, ProjectFile, create_project
from tests.fixtures.vertical import generate
from tests.integration.test_pipeline_flow import complete, match


def project(root: Path, mode: str) -> ProjectFile:
    p = generate(root).project
    return create_project(
        root,
        Draft(
            "Стоп",
            2,
            p.film,
            p.csv,
            p.voice_dir,
            mode=mode,
            allow_silent=mode == "subtitles",
        ),
    )


# @verifies REQ-RUN-005
def test_cancel_live_ffmpeg(tmp_path: Path) -> None:
    opened = project(tmp_path, "narration")
    stop = Event()
    run = audio._run
    running: list[subprocess.Popen[bytes]] = []

    class LiveFFmpeg(subprocess.Popen[bytes]):
        def communicate(
            self, input: bytes | None = None, timeout: float | None = None
        ) -> tuple[bytes, bytes]:
            try:
                return super().communicate(input, timeout)
            except subprocess.TimeoutExpired:
                if self.poll() is None:
                    running.append(self)
                    stop.set()
                raise

    def realtime(
        command: list[str], event: Event | None
    ) -> subprocess.CompletedProcess[bytes]:
        # Чтение в реальном времени удерживает FFmpeg внутри первой записи.
        command.insert(command.index("-i"), "-re")
        with patch.object(subprocess, "Popen", LiveFFmpeg):
            return run(command, event)

    commit = Mock()
    with patch.object(audio, "_run", realtime):
        result = build(opened, "a", stop, Mock(), commit)
    assert result["event"] == "stopped" and result["stage"] == "audio", result
    commit.assert_not_called()
    (child,) = running
    assert child.returncode not in (0, None)
    assert child.stdout and child.stdout.closed
    assert child.stderr and child.stderr.closed
    assert not list(tmp_path.glob(".voice-*"))
    assert not (tmp_path / "exports").exists()
    with patch("backend.pipeline.Server") as server:
        server.return_value.__enter__.return_value.chat.side_effect = match
        assert complete(opened, [])["duration_samples"] == 192384


# @verifies REQ-RUN-005
# @verifies REQ-CACHE-007
@pytest.mark.parametrize("mode", ["narration", "subtitles"])
def test_cancel_live_search(tmp_path: Path, mode: str) -> None:
    opened = project(tmp_path, mode)
    stop = Event()
    signal_sent = Event()
    watchers: list[Thread] = []
    solve = cp.CpSolver.solve
    interrupt = cp.CpSolver.stop_search

    class CancelAtSolution(cp.CpSolverSolutionCallback):
        def on_solution_callback(self) -> None:
            # Сигнал из настоящего поиска, не до запуска SolveWrapper.
            stop.set()
            assert signal_sent.wait(3)

    def search(solver: cp.CpSolver, model: cp.CpModel) -> cp.CpSolverStatus:
        return solve(solver, model, CancelAtSolution())

    def cancel(solver: cp.CpSolver) -> None:
        watchers.append(current_thread())
        interrupt(solver)
        signal_sent.set()

    commit = Mock()
    with (
        patch("backend.pipeline.Server") as server,
        patch.object(cp.CpSolver, "solve", search),
        patch.object(cp.CpSolver, "stop_search", cancel),
    ):
        server.return_value.__enter__.return_value.chat.side_effect = match
        result = build(opened, "b", stop, Mock(), commit)
    assert result["event"] == "stopped" and result["stage"] == "edit", result
    assert signal_sent.is_set() and not watchers[0].is_alive()
    commit.assert_not_called()
    assert not (tmp_path / "exports").exists()
    with patch("backend.pipeline.Server") as server:
        report = complete(opened, [])
        assert report["cached_phrases"] == 4 and report["clips"]
        server.assert_not_called()
