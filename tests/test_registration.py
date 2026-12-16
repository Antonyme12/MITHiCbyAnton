# -*- coding: utf-8 -*-
"""The registration, on a camera whose geometry is known: shifted, turned and mirrored."""
import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from morisot import config, coronagraph, registration


@pytest.mark.parametrize('mirrored', [False, True])
def test_sines_give_back_the_geometry(mirrored):
    center = np.array([700.0, 300.0])
    angle = np.deg2rad(-88.0)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    matrix = 11.03 * turn @ np.diag([1.0, -1.0 if mirrored else 1.0])

    def pair(fx, fy):
        return [center + matrix @ (fx, fy), center - matrix @ (fx, fy)]
    found = registration.from_sines(pair(10, 0), pair(0, -10), pair(-7, -7), frequency=10, diagonal=7)
    assert np.allclose(found.center, center)
    assert np.allclose(found.matrix, matrix) or np.allclose(found.matrix, -matrix)      # up to a half-turn
    assert found.mirrored == mirrored and abs(found.scale - 11.03) < 1e-9


def test_to_twin_grid_gives_back_the_image():
    """An image of Morisot put on a turned camera, then read back, is the same image."""
    u, v = coronagraph.focal_coordinates()
    img = np.exp(-((u - 4) ** 2 + (v + 2) ** 2)) + 0.5 * np.exp(-((u + 3) ** 2 + (v - 5) ** 2))
    window = (600, 100, 320, 320)
    reg = registration.Registration(center=(758.3, 261.8), matrix=np.array([[-0.17, 11.01], [-11.04, -0.16]]),
                                    scale=11.03, angle_deg=-90.9, mirrored=False)
    yy, xx = np.mgrid[:320, :320].astype(float)
    inverse = np.linalg.inv(reg.matrix)
    dx, dy = xx + window[0] - reg.center[0], yy + window[1] - reg.center[1]
    u_camera, v_camera = inverse[0, 0] * dx + inverse[0, 1] * dy, inverse[1, 0] * dx + inverse[1, 1] * dy
    middle = (config.N_FOCAL - 1) / 2.0
    camera = map_coordinates(img, [v_camera * config.Q + middle, u_camera * config.Q + middle], order=1)
    back = registration.to_twin_grid(camera, reg, window)
    inside = np.hypot(u, v) < 10
    assert np.max(np.abs(back - img)[inside]) < 0.01
