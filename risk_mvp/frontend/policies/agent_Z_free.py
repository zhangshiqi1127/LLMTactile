"""Task grasp-AA plumbing check: policies/agent_Z.py with the free-hand plan fields filled in explicitly with the
template's values (library.hand_template): hand_close and press always, hand_open when the plan has no aperture
(an aperture stays an aperture, see hand_template). It must run as agent_Z does."""
import importlib.util
from pathlib import Path

from risk_mvp.frontend.api import hand_template

_spec = importlib.util.spec_from_file_location('agent_Z_base', Path(__file__).with_name('agent_Z.py'))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def _explicit(p):
    if p is None:
        return None
    ap = float(p.get('aperture', 0.) or 0.)
    h = hand_template(p['finger_set'], ap)
    p = dict(p, hand_close=h['hand_close'], press=list(h['press']))
    if ap == 0.:
        p['hand_open'] = h['hand_open']
    return p


def plan(obs):
    return _explicit(_base.plan(obs))


def retry(obs, report):
    return _explicit(_base.retry(obs, report))
