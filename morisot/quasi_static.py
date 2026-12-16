# -*- coding: utf-8 -*-
"""
Quasi-static NCPAs: the aberration that drifts slowly once the bench is calibrated.

Physics: thermal drifts and flexures of the optics (Nousiainen et al. 2026,
A&A 709 A267, introduction). They evolve over minutes to hours, so they do not
average out in a long exposure: their speckles look like a planet.

Model: the same OOPAO screens as `dynamic` (one layer, von Kármán, L0 =
`L0_D`·D), with no wind and a long boiling time τ (in frames),

    φ(k + 1) = ρ·φ(k) + √(1 − ρ²)·φ_new,    ρ = exp(−1/τ).

The rms stays `rms_nm`, and the screen at k and at k + Δk correlate as
exp(−Δk/τ), at every spatial scale. The spatial spectrum is von Kármán
(that of OOPAO), not the f^−2 of polished optics.

`relative=True` (default) returns the drift since the calibration, φ(k) − φ(0):
it is zero at frame 0 (the bench was just calibrated on it), then grows as
rms·√(2(1 − exp(−k/τ))) ≈ rms·√(2k/τ) for k ≪ τ (random walk), up to rms·√2.

Everything is in frames. Needs OOPAO (imported when a `QuasiStatic` is built).
"""
from . import dynamic


class QuasiStatic(dynamic.Dynamic):
    """A slow drift of `rms_nm` (piston and tip/tilt removed) with boiling time `tau_frames`, no wind.

    channel: 'common' (seen by ZELDA and the coronagraph) or 'science' (the
    coronagraph only: ZELDA is blind to it, only a focal-plane loop sees it).
    """

    def __init__(self, rms_nm, tau_frames, channel='common', L0_D=1.0, relative=True, n_scale=10, scale_seed=10):
        super().__init__(rms_nm, tau_frames=tau_frames, shift_px=0.0, channel=channel, L0_D=L0_D,
                         n_scale=n_scale, scale_seed=scale_seed)
        self.relative = relative
        self._origin = None

    def _output(self, screen):
        return screen - self._origin if self.relative else screen

    def new_screen(self, seed):
        """Frame 0 of a new sequence, drawn with this seed (zero if `relative`)."""
        screen = self._draw(seed)
        self._origin = screen.copy()
        return self._output(screen)

    def next_screen(self):
        """The screen one frame later."""
        return self._output(super().next_screen())
