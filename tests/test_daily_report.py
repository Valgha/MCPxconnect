import subprocess
from datetime import date

from trading_bot.backtest.daily_report import publish, write_daily_report

from tests.test_forward import _seed_trades


def test_daily_report_today_and_scorecard(tmp_path):
    db = tmp_path / "bot.db"
    _seed_trades(db, "winner", [120.0, -40.0, 60.0, 80.0])   # 3 trades on 1 Dec, 1 on 2 Dec
    _seed_trades(db, "quiet", [50.0] * 3, label="g")
    files = write_daily_report(db, "g", date(2026, 12, 1), tmp_path / "reports")
    md = files[0].read_text(encoding="utf-8")
    assert files[0].name == "2026-12-01.md" and files[1].name == "scorecard.csv"
    assert "Forward test `g`: Tue 01 Dec 2026" in md
    assert "All strategies: 6 trades" in md                      # 3 winner + 3 quiet on 1 Dec
    assert "| winner | 3 | 2 |" in md
    assert "## Scorecard so far" in md and "collecting data" in md


def test_daily_report_no_trades(tmp_path):
    db = tmp_path / "bot.db"
    _seed_trades(db, "winner", [10.0])
    md = write_daily_report(db, "g", date(2026, 12, 9), tmp_path / "r")[0].read_text(encoding="utf-8")
    assert "No trades closed today" in md
    assert "| winner | 0 | 0 |" in md


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout


def test_publish_commits_only_report_and_pushes(tmp_path):
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "--bare", str(remote))
    _git(tmp_path, "init", str(repo))
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        _git(repo, "config", k, v)
    _git(repo, "remote", "add", "origin", str(remote))
    (repo / "code.py").write_text("x = 1\n")
    _git(repo, "add", "code.py")
    _git(repo, "commit", "-m", "init")
    (repo / "code.py").write_text("x = 2\n")                  # unrelated work in progress
    (repo / "wip.txt").write_text("staged\n")
    _git(repo, "add", "wip.txt")

    report = repo / "reports" / "g" / "2026-12-01.md"
    report.parent.mkdir(parents=True)
    report.write_text("# day 1\n")
    assert publish(repo, [report], "Forward test g: daily report 2026-12-01") == "committed and pushed"
    assert _git(repo, "show", "--name-only", "--format=", "HEAD").split() == ["reports/g/2026-12-01.md"]
    assert "Forward test g" in _git(remote, "log", "--format=%s", "-1")
    status = _git(repo, "status", "--short")
    assert "M code.py" in status and "A  wip.txt" in status   # left alone
    assert publish(repo, [report], "again") == "report unchanged; nothing to commit"
