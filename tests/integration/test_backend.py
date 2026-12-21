import subprocess
import sys


def test_module_starts_without_writing_diagnostics_to_stdout() -> None:
    process = subprocess.run(
        [sys.executable, "-X", "utf8", "-u", "-m", "backend"],
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert process.stdout == b""
    assert b"RecapStudio backend" in process.stderr
