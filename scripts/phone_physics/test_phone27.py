"""The extended catalog is available without enlarging the fixed benchmark."""

from types import SimpleNamespace

import numpy as np
import pytest

from risk_mvp.frontend import phone15

from .press import policy


def test_extension_preserves_split_and_legacy_catalog():
    original = phone15.phone_objects(phone15.PHONE19_MANIFEST)
    prior = phone15.phone_objects(phone15.PHONE19_MANIFEST, include_unsplit=True)
    current = phone15.phone_objects(include_unsplit=True)
    assert original == phone15.phone_objects()
    assert (len(original), len(prior), len(current)) == (15, 19, 27)
    assert all(current[k] == v for k, v in prior.items())
    assert phone15.deformable_ids(current) == set(phone15.PHONE27_SOFT_IDS)
    assert phone15.deformable_ids(original) == set(phone15.SOFT_IDS)
    assert current["ph_aluminum_beverage_can"]["dataset_id"] == "ext_007_empty_can"
    assert current["ph_aluminum_beverage_can"]["mass_g"] == pytest.approx(347.25)
    assert current["ph_stuffed_toy"]["dataset_id"] == "new_28"
    assert current["ph_spray_bottle"]["dataset_id"] == "phone_spray_bottle"
    fixed = phone15.asset_layouts(lambda *args: [{}], current, phone15.MANIFEST)
    assert fixed("ph_aluminum_beverage_can", 1, 0)[0]["mu"] == pytest.approx(
        0.326369, abs=1e-6
    )


def test_soft_policy_published_even_without_capture_metadata(monkeypatch, tmp_path):
    from . import press

    monkeypatch.setattr(press, "INBOX", tmp_path)
    for name in ["Stuffed_toy", "Cupcake", "thin_plastic_cup"]:
        assert policy(name) == {"split": "other", "body": "soft"}
    for name in ["Strawberry", "pear", "Spray_bottle"]:
        assert policy(name) == {"split": "other", "body": "rigid"}


def test_explicit_axes_win_for_round_glbs():
    mesh = SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0], [0.035, 0.029, 0.027]]))
    bbox = [35, 27, 29]
    assert phone15.choose_frame(mesh, bbox)[1] == "identity"
    _, axis, _, err, ok = phone15.choose_frame(mesh, bbox, y_up=True)
    assert axis == "rx+90" and ok and err < 1e-8
