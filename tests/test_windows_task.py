"""The script Windows Task Scheduler starts."""

import importlib.util

from trading_bot.config import ROOT

spec = importlib.util.spec_from_file_location("trading_task", ROOT / "scripts" / "windows" / "trading_task.py")
task = importlib.util.module_from_spec(spec)
spec.loader.exec_module(task)


def test_intraday_runs_the_learning_set_for_today_only(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(task, "days_reported", lambda *a: 3)
    assert task.intraday(lambda argv: calls.append(argv) or 0) == 0
    assert "--today" in calls[0] and calls[0][-1].endswith("forward_test_learning.yaml")
    from trading_bot.__main__ import build_parser
    assert build_parser().parse_args(calls[0]).today


def test_intraday_stops_after_sixty_sessions(monkeypatch, tmp_path):
    for i in range(1, 32):
        (tmp_path / f"2027-01-{i:02d}.md").write_text("x")
    (tmp_path / "scorecard.csv").write_text("x")
    assert task.days_reported(tmp_path, "2027-01-31") == 30          # today is still being run
    monkeypatch.setattr(task, "days_reported", lambda *a: 60)
    assert task.intraday(lambda argv: 1 / 0) == 0


def test_shares_tries_once_more_and_reports_failure():
    waits, results = [], iter([2, 0])
    assert task.shares(lambda argv: next(results), sleep=waits.append) == 0 and waits == [300]

    def broken(argv):
        waits.append("run")
        raise OSError("no network")

    waits.clear()
    assert task.shares(broken, sleep=lambda s: None) == 1 and waits == ["run", "run"]
