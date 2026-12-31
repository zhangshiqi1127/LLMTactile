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
