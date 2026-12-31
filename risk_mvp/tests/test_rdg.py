import numpy as np
import pytest

from risk_mvp.baselines.robustdexgrasp.protocol import summarize


def test_monitor():
    f = np.zeros((241, 6, 5))
    f[:, :, 4] = .1
    f[:3, 0, 4] = 2
    f[:2, 1, 3] = 2
    f[125, 2] = 0
    f[15:18, 3, 2] = 1
    gap = np.ones((121, 6))
    gap[0, 3] = 0
    support = np.zeros_like(gap, bool)
    support[-1, 4] = True
    rows = summarize(f, [1]*6, gap, support, np.arange(6) != 5)
    assert [r['safe'] for r in rows] == [False, True, False, False, False, False]
    assert rows[0]['held'] and rows[0]['damaged']
    assert rows[2]['lost_hold'] and not rows[3]['damaged']
    with pytest.raises(ValueError):
        summarize(f, [1]*6, gap[1:], support, np.ones(6, bool))


def test_replay_includes_end_of_lift(monkeypatch):
    from types import SimpleNamespace
    from risk_mvp.baselines.robustdexgrasp import replay as r
    hits = []
    class Dummy:
        def __init__(self, sc, lays):
            self.forces = self.gap = self.support = []
        def sample(self, check):
            self.forces.append([0])
            if check:
                hits.append(len(self.forces))
        def results(self, valid):
            return [{}]
    sc = SimpleNamespace(reset=lambda: None, step=lambda t: None)
    def run(plans, on_phase_end):
        sc.reset()
        for phase, steps in [('close', 10), ('lift', 120), ('hold', 120)]:
            for _ in range(steps):
                sc.step(None)
            on_phase_end('pinch', [0], phase)
    runner = SimpleNamespace(sc=sc, run=run)
    def evaluate(*args):
        runner.run({})
        return [dict(layout=0)]
    monkeypatch.setattr(r, 'Recorder', Dummy)
    monkeypatch.setattr(r.L.monitor.F, '_evaluate_object', evaluate)
    monkeypatch.setattr(r.np, 'savez_compressed', lambda *a, **kw: None)
    with r.monitor():
        r.L.monitor.F._evaluate_object('dummy', None, [{}], runner, 1)
    assert hits == list(range(130, 251))
