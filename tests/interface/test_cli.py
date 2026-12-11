"""Tests for the vecsearch CLI."""

from __future__ import annotations

from vecsearch.cli import main


def test_cli_no_args() -> None:
    code = main([])
    assert code == 1


def test_cli_help() -> None:
    import pytest

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0


def test_cli_data_verify_missing(tmp_path: object) -> None:
    code = main(["--data-dir", "/nonexistent", "data", "verify", "--dataset", "fashion-mnist"])
    assert code == 1
