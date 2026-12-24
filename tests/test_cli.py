import pytest

from forecast_misses import cli


def test_all_runs_the_steps_in_order(monkeypatch):
    ran = []
    monkeypatch.setattr(cli, "run", ran.append)
    cli.main(["all"])
    assert ran == ["download", "dataset", "models", "explain"]


def test_one_step_runs_only_that_step(monkeypatch):
    called = []
    monkeypatch.setattr("forecast_misses.dataset.main", lambda: called.append("dataset"))
    cli.main(["dataset"])
    assert called == ["dataset"]


def test_unknown_step_is_rejected():
    with pytest.raises(SystemExit):
        cli.main(["train"])
