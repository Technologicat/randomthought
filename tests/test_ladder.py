"""The ablation ladder's driver: which runs it trains, and how it handles a run whose initialization was unlucky."""

import pytest

import demo.ladder as ladder

# Test ELBOs of epochs 1-10, from real runs (2026-12-16): variant 5 at 2D, stuck; and rung C at 20D, the healthy
# run whose test ELBO varied least over epochs 6-10, and so the one most easily mistaken for stuck.
STUCK = [784.5, 785.4, 785.6, 785.7, 785.7, 785.7, 785.7, 785.7, 785.7, 785.7]
CALMEST_HEALTHY = [1060.1, 1302.3, 1433.7, 1444.7, 1452.3, 1469.5, 1478.0, 1480.0, 1479.8, 1482.6]

def epoch_line(test_elbo):
    """A console line of `demo.main`, as `ladder.test_elbos` reads it."""
    return f"Epoch: 1 [best 1 @ ELBO 0], LR 0.1 ... 0.1, ELBO train 0.0, test {test_elbo}; GL 0, P5 0; opt. steps 1.\n"

def fake_training(outcomes):
    """A stand-in for `subprocess.Popen` of `demo.main`: one outcome per call, "ok", "nan", "stuck" or "crash"."""
    calls = iter(outcomes)
    class Process:
        def __init__(self, cmd, stdout, stderr, env):
            self.outcome = next(calls)
            self.returncode = None
            if self.outcome == "ok":
                output_dir = ladder.pathlib.Path(cmd[cmd.index("--output-dir") + 1])
                (output_dir / "model").mkdir(parents=True)
                (output_dir / "model" / "final.pt").write_text("")
            stdout.write({"ok": "".join(epoch_line(x) for x in CALMEST_HEALTHY),
                          "nan": "ValueError: Training loss became NaN at epoch 2, stopping.\n",
                          "stuck": "".join(epoch_line(x) for x in STUCK),
                          "crash": "RuntimeError: something else\n"}[self.outcome])
            stdout.flush()
        def poll(self):
            if self.outcome == "stuck":
                self.polls = getattr(self, "polls", 0) + 1
                if self.polls <= 50:
                    return None  # a stuck run trains on until stopped
                self.outcome = "crash"  # left unstopped: end as a failure, so that the test fails rather than hangs
            self.returncode = 0 if self.outcome == "ok" else 1
            return self.returncode
        def terminate(self):
            self.returncode = -15
        def wait(self):
            return self.returncode
    return Process

@pytest.fixture
def ladder_in(tmp_path, monkeypatch):
    monkeypatch.setattr(ladder, "output_root", tmp_path)
    monkeypatch.setattr(ladder, "poll_interval", 0)
    return tmp_path

def test_runs_are_the_rungs_then_the_sweep():
    names = list(ladder.runs())
    assert names[:8] == ["A-2", "A-20", "B-2", "B-20", "C-2", "C-20", "full-2", "full-20"]
    assert names[8:] == [f"v{variant}-2" for variant in range(1, 11)]

def test_test_elbos_reads_the_console_log():
    assert ladder.test_elbos(epoch_line(1305.51) + "noise\n" + epoch_line(-447.4)) == [1305.51, -447.4]

def test_is_stuck_on_real_runs():
    assert ladder.is_stuck(STUCK)
    assert not ladder.is_stuck(CALMEST_HEALTHY), "the calmest healthy run counts as stuck"
    assert not ladder.is_stuck(STUCK[:9]), "judged before the window was complete"

def test_a_nan_run_is_retried(ladder_in, monkeypatch):
    monkeypatch.setattr(ladder.subprocess, "Popen", fake_training(["nan", "ok"]))
    ladder.main(["v5-2"])
    assert (ladder_in / "v5-2" / "model" / "final.pt").is_file()
    assert ladder.test_elbos((ladder_in / "v5-2" / "train.log").read_text()) == CALMEST_HEALTHY
    assert "loss became NaN" in (ladder_in / "v5-2.attempt1.log").read_text()

def test_a_stuck_run_is_stopped_and_retried(ladder_in, monkeypatch):
    monkeypatch.setattr(ladder.subprocess, "Popen", fake_training(["stuck", "ok"]))
    ladder.main(["v5-2"])
    assert (ladder_in / "v5-2" / "model" / "final.pt").is_file()
    assert ladder.test_elbos((ladder_in / "v5-2.attempt1.log").read_text()) == STUCK

def test_a_run_unlucky_every_time_stops_the_ladder(ladder_in, monkeypatch):
    monkeypatch.setattr(ladder.subprocess, "Popen", fake_training(["nan", "stuck", "nan"]))
    with pytest.raises(SystemExit, match="unlucky in all 3 attempts"):
        ladder.main(["v5-2"])
    assert sorted(p.name for p in ladder_in.iterdir()) == [f"v5-2.attempt{k}.log" for k in (1, 2, 3)]

def test_another_failure_is_not_retried(ladder_in, monkeypatch):
    monkeypatch.setattr(ladder.subprocess, "Popen", fake_training(["crash", "ok"]))
    with pytest.raises(SystemExit, match="failed"):
        ladder.main(["v5-2"])
    assert not (ladder_in / "v5-2").exists(), "a crash was retried as if the initialization were unlucky"

def test_a_completed_run_is_skipped(ladder_in, monkeypatch, capsys):
    (ladder_in / "v5-2" / "model").mkdir(parents=True)
    (ladder_in / "v5-2" / "model" / "final.pt").write_text("")
    monkeypatch.setattr(ladder.subprocess, "Popen", fake_training([]))  # any call would raise StopIteration
    ladder.main(["v5-2"])
    assert "complete, skipping" in capsys.readouterr().out
