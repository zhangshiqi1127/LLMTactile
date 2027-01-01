import numpy as np
import pytest

from risk_mvp.baselines.robustdexgrasp.protocol import summarize


def test_monitor():
    f = np.zeros((241, 6, 5))
    f[:, :, 4] = 0.1
    f[:3, 0, 4] = 2
    f[:2, 1, 3] = 2
    f[125, 2] = 0
    f[15:18, 3, 2] = 1
    gap = np.ones((121, 6))
    gap[0, 3] = 0
    support = np.zeros_like(gap, bool)
    support[-1, 4] = True
    rows = summarize(f, [1] * 6, gap, support, np.arange(6) != 5)
    assert [r["safe"] for r in rows] == [False, True, False, False, False, False]
    assert rows[0]["held"] and rows[0]["damaged"]
    assert rows[2]["lost_hold"] and not rows[3]["damaged"]
    with pytest.raises(ValueError):
        summarize(f, [1] * 6, gap[1:], support, np.ones(6, bool))


def test_replay_includes_end_of_lift(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from risk_mvp.baselines.robustdexgrasp import replay as r

    hits = []

    class Dummy:
        def __init__(self, sc, lays):
            self.forces, self.gap, self.support = [], [], []

        def sample(self, check):
            self.forces.append(np.full((1, 5), len(self.forces) + 1))
            if check:
                hits.append(len(self.forces))
                self.gap.append([len(self.forces) / 1000])
                self.support.append([False])

        def results(self, valid):
            return [{}]

    sc = SimpleNamespace(reset=lambda: None, step=lambda t: None)

    def run(plans, on_phase_end):
        sc.reset()
        for phase, steps in [("close", 10), ("lift", 120), ("hold", 120)]:
            for _ in range(steps):
                sc.step(None)
            on_phase_end("pinch", [0], phase)

    runner = SimpleNamespace(sc=sc, run=run)

    def evaluate(*args):
        runner.run({})
        return [dict(layout=0)]

    monkeypatch.setattr(r, "Recorder", Dummy)
    monkeypatch.setattr(r.L.monitor.F, "_evaluate_object", evaluate)
    monkeypatch.setattr(r, "OUT", tmp_path)
    (tmp_path / "dummy").mkdir()
    with r.monitor():
        r.L.monitor.F._evaluate_object("dummy", None, [{}], runner, 1)
    assert hits == list(range(11, 251))
    dest = tmp_path / "dummy"
    with np.load(dest / "five.npz") as raw:
        np.testing.assert_allclose(raw["gap0"], np.arange(130, 251) / 1000)
        trace = r.lift_trace.timeline(dest, 0, raw["f0"], raw["gap0"], raw["support0"])
        np.testing.assert_allclose(trace["gap"], np.arange(11, 251) / 1000)
        np.testing.assert_array_equal(trace["forces"][:, 0], np.arange(11, 251))


def test_training_and_eval_isolation():
    from risk_mvp.baselines.robustdexgrasp.env import groups, L

    plain, support = map(set, groups())
    assert len(plain) == 56 and len(support) == 3
    assert not plain & support
    assert plain | support == set(L.data.split()["train"])
    assert not (plain | support) & set(L.data.split()["test"])


def test_gae_reset_and_student_privacy():
    import torch
    from risk_mvp.baselines.robustdexgrasp.policy import Policy, advantages
    from risk_mvp.baselines.robustdexgrasp.features import WIDTH, CONTACT

    done = torch.tensor([[True], [False]])
    result = advantages(torch.ones(2, 1), torch.zeros(2, 1), torch.ones(1), done)
    torch.testing.assert_close(result[:, 0], torch.tensor([1.0, 1.996]))
    student = Policy(True)
    public = torch.randn(4, WIDTH - CONTACT)

    def run(hidden):
        return student.act(public, hidden, None, True)[0]

    torch.testing.assert_close(run(None), run(torch.randn(4, WIDTH)))


def test_rewards_and_vectors():
    import torch
    from risk_mvp.baselines.robustdexgrasp.features import nearest, reward

    j = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]])
    p = torch.tensor([[[9.0, 0.0, 0.0], [0.25, 0.0, 0.0]]])
    torch.testing.assert_close(nearest(j, p), torch.tensor([[[0.25, 0.0, 0.0], [-1.0, 0.0, 0.0]]]))
    obj = np.zeros((3, 13, 3))
    table = np.zeros_like(obj)
    obj[1, 3, 0] = 0.01
    table[2, 3, 0] = 0.01
    r = reward(
        np.zeros((3, 18)),
        np.ones((3, 18)),
        np.ones((3, 6)),
        (obj, table, np.zeros((3, 6, 3)), np.zeros(3)),
        [np.zeros((3, 3))] * 5,
        np.zeros((3, 3)),
    )
    assert r[0] == 0 and r[1] > 0 and r[2] < 0


def test_training_updates_both_models():
    import torch
    from risk_mvp.baselines.robustdexgrasp.policy import Learning, HISTORY
    from risk_mvp.baselines.robustdexgrasp.features import WIDTH, PROPRIO, CONTACT

    torch.manual_seed(2)
    teacher = Learning(device="cpu")
    for i in range(2):
        learner = teacher if i == 0 else Learning(teacher.model, device="cpu")
        expert = torch.randn(4, 4, WIDTH)
        p = torch.randn(4, 4, WIDTH - CONTACT)
        h = torch.randn(4, 4, HISTORY, PROPRIO)
        mean = torch.stack([learner.model.act(a, b, c, True)[0] for a, b, c in zip(p, expert, h)])
        before = learner.model.actor[0].weight.detach().clone()
        samples = (
            p,
            expert,
            h,
            mean + torch.randn_like(mean),
            mean,
            torch.randn(4, 4),
            torch.ones(4, 4, dtype=torch.bool),
            torch.zeros(4, 4, dtype=torch.bool),
        )
        stats = learner.update(samples, expert[-1], 25)
        assert np.isfinite(stats["loss"]) and stats["valid_steps"] == 16
        assert not torch.equal(before, learner.model.actor[0].weight)


def test_schedule_and_object_paired_interval():
    from risk_mvp.baselines.robustdexgrasp.train import is_supported, DEV_SEED, BUDGET
    from risk_mvp.baselines.robustdexgrasp.report import interval

    assert sum(is_supported(i) for i in range(1, 60)) == 3
    for seed, limit in zip((42501, 142501), BUDGET.values()):
        assert DEV_SEED not in range(seed + 1, seed + limit + 1)
    np.testing.assert_allclose(interval(np.ones((39, 24))), [100] * 3)
    x = np.zeros((39, 24))
    x[:, :12] = 1
    np.testing.assert_allclose(interval(x), [50] * 3)


def test_two_batches_release_temporary_asset_hooks(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from risk_mvp.baselines.robustdexgrasp import env as e

    states = []

    @contextmanager
    def patch_assets(root, items):
        assert not states
        states.append(list(items))
        yield
        states.pop()

    plain, support = e.groups()
    monkeypatch.setattr(e.L.data, "scene_assets", patch_assets)
    monkeypatch.setattr(e.L.D.objects, "load", lambda o: {})
    monkeypatch.setattr(
        e.scene,
        "GraspScene",
        lambda *a, **kw: SimpleNamespace(scene=SimpleNamespace(destroy=lambda: None)),
    )
    monkeypatch.setattr(e.contact_b, "check_scene", lambda *a: None)
    monkeypatch.setattr(e, "Batch", lambda *args: args[1])
    monkeypatch.setattr(
        e.L.K,
        "read",
        lambda p: (
            {o: {"mesh": "mock"} for o in [plain[0], support[0]]} if p.name == "prepare.json" else {}
        ),
    )
    monkeypatch.setattr(e.L.K, "digest", lambda p: "mock")
    monkeypatch.setattr(e, "groups", lambda: [plain, support])
    monkeypatch.setattr(e.L.data, "catalog", lambda: {o: {"mu": 1.0} for o in [plain[0], support[0]]})
    with e.batch(plain[:1], 2) as a, e.batch(support[:1], 2) as b:
        assert a != b and not states
