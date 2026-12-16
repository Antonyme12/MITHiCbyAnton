# -*- coding: utf-8 -*-
"""
Morisot against HCIPy (Por et al. 2018), a code written independently: same grids, same masks.

Skipped when HCIPy, after 0.7.1, is not installed (see `morisot.hcipy_reference`).

    python -m pytest tests/test_hcipy_reference.py
"""
import numpy as np
import pytest

hcipy = pytest.importorskip('hcipy')
if not hasattr(hcipy, 'linearize_optical_system'):
    pytest.skip('needs HCIPy after 0.7.1 (linearize_optical_system)', allow_module_level=True)

from morisot import Bench, control, coronagraph, optics, zelda  # noqa: E402
from morisot import hcipy_reference as reference  # noqa: E402


def test_coronagraph_field_as_hcipy():
    """The coronagraphic field of Morisot is that of hcipy.LyotCoronagraph, to rounding."""
    phase = optics.phase_screen(30.0, seed=3)
    field = coronagraph.field(phase)
    assert np.max(np.abs(reference.coronagraph_field(phase) - field)) < 1e-12 * np.max(np.abs(field))


def test_zelda_image_as_hcipy():
    """The ZELDA image of Morisot is that of HCIPy with the same mask, to rounding."""
    phase = optics.phase_screen(30.0, seed=3)
    assert np.max(np.abs(reference.zelda_image(phase) - zelda.image(phase))) < 1e-12


def test_efc_jacobian_as_hcipy():
    """The finite-difference Jacobian of Morisot is the exact linearization of HCIPy, to 1e-3.

    The ±2 nm central difference leaves (k·2 nm)²/6 ≈ 6e-5 of relative error, more on
    the modes whose speckle falls just inside the focal mask.
    """
    state = control.initial_state(control.bench_command())
    zone = coronagraph.zone()
    modes = control.control_modes()[::40]
    exact = reference.efc_jacobian(state, modes, zone)
    finite = control.efc_jacobian(Bench(), state, modes, zone)
    assert np.linalg.norm(finite - exact) < 1e-3 * np.linalg.norm(exact)
