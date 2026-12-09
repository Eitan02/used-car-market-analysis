"""Check entry-point shutdown handling without launching a browser."""
import subprocess
import sys

import pytest

import main as entrypoint


def test_prepare_only_does_not_launch(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, 'argv', ['main.py', '--prepare-only'])
    monkeypatch.setattr(entrypoint, 'run_pipeline', lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(entrypoint.subprocess, 'run', lambda *a, **k: pytest.fail('Unexpected dashboard launch'))
    entrypoint.main()
    assert calls == [{'adopt_existing': False}]


def test_dashboard_interrupt_is_normal_shutdown(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['main.py'])
    monkeypatch.setattr(entrypoint, 'run_pipeline', lambda **kwargs: None)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(entrypoint.subprocess, 'run', interrupted)
    entrypoint.main()
    assert 'Dashboard stopped by user.' in capsys.readouterr().out


def test_dashboard_nonzero_exit_is_not_suppressed(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['main.py'])
    monkeypatch.setattr(entrypoint, 'run_pipeline', lambda **kwargs: None)

    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(entrypoint.subprocess, 'run', failed)
    with pytest.raises(subprocess.CalledProcessError):
        entrypoint.main()
