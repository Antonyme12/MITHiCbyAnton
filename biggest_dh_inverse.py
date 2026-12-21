# -*- coding: utf-8 -*-
"""
The inverse of the Jacobian of biggest_dh_efc.ipynb, computed on the Mac, then copied to the bench PC.

The model only sees the best flat minus the command, that is −60 nm: the best flat of the day
cancels out. The inverse depends only on the 60 nm map, the zone and the modes, so it can be
made before the session. About 5 minutes and 8 GB of memory.

    python biggest_dh_inverse.py

writes data/biggest_dh_inverse.npz (1 GB, git ignores it): the inverse (float32) and the zone.
"""
import os
from pathlib import Path

os.environ['MORISOT_CONFIG'] = str(Path(__file__).resolve().parent / 'config_biggest.ini')   # before morisot

from dataclasses import replace

import numpy as np

import morisot
from morisot import config, control, coronagraph, optics

# 1. the same 60 nm, zone and modes as biggest_dh_efc.ipynb
pattern = optics.phase_screen(60, exponent=0, f_min=20, f_max=100, seed=0)       # nm
twin = replace(control.flat_state(), command=pattern)            # what the model sees: −60 nm

u, v = coronagraph.focal_coordinates()                           # λ/D
r = np.hypot(u, v)
zone = (r >= 3) & (r < 50) & (v > 0)                             # the half annulus from 3 to 50 λ/D, side +v
modes = control.control_modes(r_in=3, r_out=50, in_memory=False)

# 2. the Jacobian, then its inverse
G = control.efc_jacobian(morisot.Bench(), twin, modes, zone)
inverse = control.reconstructor(G, alpha=1e-2)

# 3. saved for the bench PC
np.savez(config.DATA / 'biggest_dh_inverse.npz', inverse=inverse.astype(np.float32), zone=zone)
