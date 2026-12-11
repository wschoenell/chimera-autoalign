# SPDX-FileCopyrightText: 2026-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later

import shlex
import sys
import time

import pytest

from chimera_autoalign.util.mkoptics import MkOptics, MkOpticsException

ARGS = ["-i", "frame.fits", "-p", "params.json", "-c", "cat.txt", "-o", "out.npy"]


def mkoptics(command="donut", threads=8, mpi=True, timeout=300.0):
    mk = MkOptics()
    mk.donut_command = command
    mk.set_mpi_threads(threads)
    mk.use_mpi(mpi)
    mk.donut_timeout = timeout
    return mk


@pytest.mark.parametrize(
    "command, threads, mpi, expected",
    [
        ("donut", 18, True, ["mpirun", "-np", "18", "donut"]),
        ("donut", 1, True, ["donut"]),
        ("donut", 0, True, ["donut"]),
        ("donut", 18, False, ["donut"]),
        (
            "/opt/donut/bin/donut --log-level DEBUG",
            4,
            True,
            ["mpirun", "-np", "4", "/opt/donut/bin/donut", "--log-level", "DEBUG"],
        ),
    ],
)
def test_donut_argv(command, threads, mpi, expected):
    mk = mkoptics(command, threads, mpi)
    assert mk.donut_argv("frame.fits", "params.json", "cat.txt", "out.npy") == [
        *expected,
        *ARGS,
    ]


def python(code):
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def test_run_donut_times_out():
    mk = mkoptics(python("import time; time.sleep(30)"), threads=0, timeout=0.5)

    t0 = time.monotonic()
    with pytest.raises(MkOpticsException, match="did not finish"):
        mk.run_donut("frame.fits", "params.json", "cat.txt", "out.npy")
    assert time.monotonic() - t0 < 10


def test_run_donut_reports_a_failure():
    code = "import sys; print('bad catalog', file=sys.stderr); sys.exit(3)"
    mk = mkoptics(python(code), threads=0)

    with pytest.raises(MkOpticsException, match="exit code 3.*bad catalog"):
        mk.run_donut("frame.fits", "params.json", "cat.txt", "out.npy")


def test_run_donut_without_a_shell(tmp_path, monkeypatch):
    # arguments reach donut as they are, never through a shell
    monkeypatch.chdir(tmp_path)
    record = tmp_path / "argv.txt"
    code = f"import sys; open({str(record)!r}, 'w').write(repr(sys.argv[1:]))"
    mk = mkoptics(python(code), threads=0)

    mk.run_donut("a frame; touch x.fits", "params.json", "cat.txt", "out.npy")

    assert record.read_text() == repr(["-i", "a frame; touch x.fits", *ARGS[2:]])
    assert not (tmp_path / "x.fits").exists()


def test_missing_donut_command():
    mk = mkoptics("/nonexistent/donut", threads=0)

    with pytest.raises(MkOpticsException, match="Could not run donut"):
        mk.run_donut("frame.fits", "params.json", "cat.txt", "out.npy")
