"""Friction reserve changes the hard cone, independently of the soft margin."""
import numpy as np
import pytest

from risk_mvp.allocator import Allocator, Contacts, gravity_wrench


def test_reserve_cone():
    contacts = Contacts(np.array([[-.03, 0., 0.], [.03, 0., 0.]]),
                        np.array([[1., 0., 0.], [-1., 0., 0.]]),
                        np.arange(2), ['thumb', 'index'])
    for reserve in (0., .2, .3, .4):
        solver = Allocator(contacts, 2, mode='tactile', slip_weight=0.)
        result = solver.solve(gravity_wrench(.206, np.eye(3)), mu=.5, safety=2.,
                              fmax=None, slip_reserve=reserve)
        assert result['feasible']
        assert solver.mu_soft.value == pytest.approx(.25)
        utilization = np.linalg.norm(result['f'][:,1:], axis=1)/(.5*result['fn'])
        np.testing.assert_allclose(utilization, 1-reserve, atol=1e-5)


@pytest.mark.parametrize('value', ['-0.1', '1', '20', 'nan'])
def test_invalid_reserve(monkeypatch, value, capsys):
    from risk_mvp.frontend import real_ac
    monkeypatch.setattr('sys.argv', ['real_ac', 'obs.npz', '--risk', '--mass-kg', '.206',
                                    '--slip-reserve', value, '--policy-only'])
    with pytest.raises(SystemExit):
        real_ac.main()
    assert '--slip-reserve must be' in capsys.readouterr().err
