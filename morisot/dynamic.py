# -*- coding: utf-8 -*-
"""
Dynamic NCPAs: the aberration that changes over a few frames, played by the SLM.

Physics: the example of Nousiainen et al. (2026, A&A 709 A267) is the water
vapour seeing, chromatic, which the wavefront sensor of the AO does not see.
It decorrelates in seconds and averages out in a long exposure, but adds
photon noise and speckle noise. These are not the residuals of the XAO (those
change in milliseconds): they are slow aberrations, corrected at ~10 Hz.

The screens come from the `Atmosphere` of OOPAO (Héritier et al.,
github.com/cheritier/OOPAO): one layer, von Kármán (L0 = `L0_D`·D), with two
time evolutions, alone or together (OOPAO applies both at each frame):

    frozen flow   the screen translates by `shift_px` pupil pixels per frame
                  in the direction `direction_deg` (Taylor; what Nousiainen et
                  al. simulate). Each Fourier component keeps its amplitude and
                  its phase turns: a speckle at k λ/D lives ~ N_PUP/(k·shift_px)
                  frames, so far speckles change faster. Predictable.
                  Whole pixels add new rows of turbulence (Assémat et al. 2006);
                  the sub-pixel part is interpolated, which smooths a little.
    boiling       φ(k + 1) = ρ·φ(k) + √(1 − ρ²)·φ_new,  ρ = exp(−1/τ),  τ in frames:
                  the screen renews in place, every spatial scale at the same
                  rate (the process of `serie_turbulence` in MITHICstart).

Everything is in frames: OOPAO runs with a sampling time of 1 "second" = one
frame, so its t_boiling is `tau_frames` and its wind speed is in metres per
frame. The SLM of the twin is perfect: it plays the screen as it is, piston and
tip/tilt removed (pointing, outside the loop on the bench).

OOPAO is imported inside `Dynamic` only, from its clone
(~/Documents/70_Logiciels/OOPAO, installed in editable mode): the rest of
Morisot does not depend on it.
"""
import contextlib
import io

import numpy as np

from . import config, optics

D_M = 8.0              # m: OOPAO wants metres; only D/r0, L0/D and the shift in pixels matter
R0_START = 0.15        # m at 500 nm: the r0 the calibration starts from, with no effect on the result


def _quiet():
    """A context in which what OOPAO prints does not come out."""
    return contextlib.redirect_stdout(io.StringIO())


class Dynamic:
    """Screens of `rms_nm` (piston and tip/tilt removed, on the zone) that move and/or boil.

    tau_frames: boiling time constant in frames, None for no boiling.
    shift_px: frozen-flow translation in pupil pixels per frame, 0 for no wind.
    direction_deg: direction of the translation, 0° = along the first axis of the maps.
    channel: 'common' (seen by ZELDA and the coronagraph) or 'science' (the
    coronagraph only).

    r0 is set once on the mean of `n_scale` independent screens: for a given
    seed the screen is r0^(−5/6) times a fixed draw, hence
    r0 = R0_START × (start_rms / rms_nm)^(6/5). Each screen then fluctuates
    around `rms_nm`.
    """

    def __init__(self, rms_nm, tau_frames=None, shift_px=0.0, direction_deg=0.0, channel='common',
                 L0_D=1.0, n_scale=10, scale_seed=10):
        if channel not in ('common', 'science'):
            raise ValueError("channel: 'common' or 'science'")
        with _quiet(), np.errstate(divide='ignore'):
            from OOPAO.Atmosphere import Atmosphere
            from OOPAO.Source import Source
            from OOPAO.Telescope import Telescope
            self.telescope = Telescope(resolution=config.N_PUP, diameter=D_M, samplingTime=1.0)
            star = Source('I', 0, display_properties=False)
            star * self.telescope
            # with no wind OOPAO divides r0 by the mean speed for its τ0, which is not used
            self.atmosphere = Atmosphere(self.telescope, r0=R0_START, L0=L0_D * D_M,
                                         windSpeed=[shift_px * D_M / config.N_PUP],
                                         fractionalR0=[1.0], windDirection=[direction_deg], altitude=[0.0],
                                         t_boiling=tau_frames)
            self.atmosphere.initializeAtmosphere(self.telescope)
            self.telescope + self.atmosphere
        raw_rms = [optics.rms(self._draw(scale_seed + k)) for k in range(n_scale)]
        start_rms = float(np.sqrt(np.mean(np.square(raw_rms))))
        with _quiet(), np.errstate(divide='ignore'):
            self.atmosphere.r0 = R0_START * (start_rms / rms_nm) ** (6.0 / 5.0)
        self.rms_nm = rms_nm
        self.tau_frames = tau_frames
        self.shift_px = shift_px
        self.direction_deg = direction_deg
        self.channel = channel

    def set_tau(self, tau_frames):
        """Another boiling time (None: none), without rebuilding the atmosphere (read at each frame)."""
        self.atmosphere.layer_1.t_boiling = tau_frames
        self.tau_frames = tau_frames

    def phase_screen(self):
        """The current screen, in nm, on the pupil, piston and tip/tilt removed."""
        return optics.remove_piston_tip_tilt(np.array(self.telescope.OPD_no_pupil) * 1e9)

    def _draw(self, seed):
        """A new screen of OOPAO drawn with this seed; boiling and wind start again from it."""
        with _quiet():
            self.atmosphere.generateNewPhaseScreen(seed=seed)
        return self.phase_screen()

    def new_screen(self, seed):
        """Frame 0 of a new sequence, drawn with this seed; boiling and wind start again from it."""
        return self._draw(seed)

    def next_screen(self):
        """The screen one frame later."""
        with _quiet():
            self.atmosphere.update()
        return self.phase_screen()
