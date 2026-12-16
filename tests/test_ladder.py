"""The ablation ladder's driver: which runs it trains, and how it handles a run whose loss became NaN."""

import types

import pytest

import demo.ladder as ladder

def fake_training(outcomes):
    """A stand-in for `subprocess.run` of `demo.main`: one outcome per call, "ok", "nan" or "crash"."""
    calls = iter(outcomes)
    def run(cmd, stdout, stderr, env):
        outcome = next(calls)
        if outcome == "ok":
            output_dir = ladder.pathlib.Path(cmd[cmd.index("--output-dir") + 1])
            (output_dir / "model").mkdir(parents=True)
            (output_dir / "model" / "final.pt").write_text("")
        stdout.write({"ok": "done\n",
                      "nan": "ValueError: Training loss became NaN at epoch 2, stopping.\n",
                      "crash": "RuntimeError: something else\n"}[outcome])
        return types.SimpleNamespace(returncode=0 if outcome == "ok" else 1)
    return run

@pytest.fixture
def ladder_in(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "output_root", tmp_path)
    return tmp_path

def test_runs_are_the_rungs_then_the_sweep():
    names = list(ladder.runs())
    assert names[:8] == ["A-2", "A-20", "B-2", "B-20", "C-2", "C-20", "full-2", "full-20"]
    assert names[8:] == [f"v{variant}-2" for variant in range(1, 11)]

def test_a_nan_run_is_retried(ladder_in, monkeypatch):
    monkeypatch.setattr(ladder.subprocess, "run", fake_training(["nan", "ok"]))
    ladder.main(["v5-2"])
    assert (ladder_in / "v5-2" / "model" / "final.pt").is_file()
    assert (ladder_in / "v5-2" / "train.log").read_text() == "done\n"
    assert "loss became NaN" in (ladder_in / "v5-2.attempt1.log").read_text()

def test_a_run_nan_every_time_stops_the_ladder(ladder_in, monkeypatch):
    monkeypatch.setattr(ladder.subprocess, "run", fake_training(["nan"] * ladder.max_attempts))
    with pytest.raises(SystemExit, match="in all 3 attempts"):
        ladder.main(["v5-2"])
    assert sorted(p.name for p in ladder_in.iterdir()) == [f"v5-2.attempt{k}.log" for k in (1, 2, 3)]

def test_another_failure_is_not_retried(ladder_in, monkeypatch):
    monkeypatch.setattr(ladder.subprocess, "run", fake_training(["crash", "ok"]))
    with pytest.raises(SystemExit, match="exit status 1"):
        ladder.main(["v5-2"])
    assert not (ladder_in / "v5-2").exists(), "a crash was retried as if it were a NaN"

def test_a_completed_run_is_skipped(ladder_in, monkeypatch, capsys):
    (ladder_in / "v5-2" / "model").mkdir(parents=True)
    (ladder_in / "v5-2" / "model" / "final.pt").write_text("")
    monkeypatch.setattr(ladder.subprocess, "run", fake_training([]))  # any call would raise StopIteration
    ladder.main(["v5-2"])
    assert "complete, skipping" in capsys.readouterr().out
