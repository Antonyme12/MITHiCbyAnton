# -*- coding: utf-8 -*-
"""
The two cameras: photon noise, read noise, digitisation, saturation.

A normalised image goes in, a normalised noisy image comes out: a camera can
be added or removed without changing anything else. The random generator is
always passed as an argument.

The levels and gains are those of the bench (session of 04/09, and the photon
transfer curve of the science camera), in config.ini. They are not yet tuned
to reproduce the repeatability of ZELDA measured on the bench.
"""
import numpy as np

from .config import (MAX_ADU, SCIENCE_GAIN, SCIENCE_PEAK_ADU, SCIENCE_READ_E,  # noqa: F401
                     ZELDA_GAIN, ZELDA_PUPIL_ADU, ZELDA_READ_E)


def exposure(image, level_adu, gain_e_adu, read_e, rng=None, max_adu=MAX_ADU, noise=True):
    """One exposure, in ADU: the normalised image is worth `level_adu` where it is 1.

    noise=False: neither photons nor read noise, only digitisation and saturation
    remain (rng is then unused).
    """
    electrons = np.clip(image, 0.0, None) * level_adu * gain_e_adu
    if noise:
        electrons = rng.poisson(electrons) + rng.normal(0.0, read_e, image.shape)
    return np.minimum(np.round(electrons / gain_e_adu), max_adu)


def zelda(image, rng=None, noise=True):
    """The normalised ZELDA image (clear pupil = 1), seen by the ZELDA camera."""
    return exposure(image, ZELDA_PUPIL_ADU, ZELDA_GAIN, ZELDA_READ_E, rng,
                    noise=noise) / ZELDA_PUPIL_ADU


def science(contrast_image, rng=None, relative_time=1.0, noise=True):
    """The science image in contrast, seen by the camera; `relative_time` lengthens the PSF exposure."""
    level = SCIENCE_PEAK_ADU * relative_time
    return exposure(contrast_image, level, SCIENCE_GAIN, SCIENCE_READ_E, rng,
                    max_adu=np.inf, noise=noise) / level
