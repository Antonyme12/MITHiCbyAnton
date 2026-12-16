# -*- coding: utf-8 -*-
"""
ZELDA: the image of a Zernike mask, and its reading.

The physics is that of pyzelda (N'Diaye et al. 2013), rewritten here so that
Manet can differentiate it: pyzelda is now only a reference in the tests.

    image        E = P·e^{iφ},  E_c = E − (1 − e^{iθ})·TF⁻¹[M·TF(E)],  I = |E_c|²
    reconstruct  the second-order expansion in φ, P = 1: the formula
                 of `pyzelda.ZernikeSensor.analyze`, identical

The mask can be shifted (`config.Offset`): the equivalent phase
(`optics.mask_phase_nm`) is put in front of the centred mask. The reading,
however, always assumes the mask at its place: that is what the bench does.
"""
from functools import lru_cache

import numpy as np

from . import config, optics


def silica_index(lambda_m):
    """The refractive index of fused silica (Malitson 1965), as `pyzelda.ztools.refractive_index`."""
    l2 = (lambda_m * 1e6) ** 2
    return np.sqrt(1 + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
                   + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
                   + 0.8974794 * l2 / (l2 - 9.896161 ** 2))


PHASE_SHIFT = 2 * np.pi * (silica_index(config.LAMBDA) - 1) * config.ZELDA_DEPTH_M / config.LAMBDA
DIAMETER_LD = config.ZELDA_DIAMETER_M / (config.LAMBDA * config.F_RATIO)     # 1.06 λ/D

# ---------------------------------------- what the camera sees, in ADU -------------------------------#


@lru_cache()
def _focal(n=config.N_PUP):
    """The MFT to the mask and the sampled mask: MASK_PX px across its diameter."""
    step = DIAMETER_LD / config.MASK_PX    # 1.06/128 = 0.0083 λ/D
    n_block = config.MASK_PX + 2   # size of the mask plus a margin of 2 px
    matrix = optics._freeze(optics.mft_matrix(n, n_block, step))  # the link ZELDA mask <-> pupil
    mask = optics._freeze(optics.disk(n_block, config.MASK_PX))  # the mask: 1 inside the phase-shifting dot
    return matrix, mask, step


def _filter(field, n):
    """TF⁻¹[M·TF(field)]: the part of the field that the mask phase-shifts."""
    matrix, mask, step = _focal(n)
    return optics.to_pupil(mask * optics.to_focal(field, matrix), matrix, step)


########### THE MAIN FUNCTION #######
def image(phase_nm, offset=config.Offset(), n=config.N_PUP):
    """The ZELDA image normalised by the clear pupil, I/|P|², zero outside the pupil."""
    pup = optics.pupil(n)
    field = pup * np.exp(1j * optics.phase_rad(phase_nm + optics.mask_phase_nm(offset, n)))
    out_field = field - (1 - np.exp(1j * PHASE_SHIFT)) * _filter(field, n)  ### this is Babinet
    return np.abs(out_field) ** 2 * pup


# ---------------------------- computing the OPD --------------------------------------------------#
@lru_cache()
def reference_wave(n=config.N_PUP):
    """b = TF⁻¹[M·TF(P)]: the reference wave of the centred mask, real part."""
    pup = optics.pupil(n)
    return optics._freeze(np.real(_filter(pup.astype(complex), n)) * pup)


def reference_wave_from_phase(phase_nm, n=config.N_PUP):
    """b = Re TF⁻¹[M·TF(P·e^{iφ})]: the reference wave computed with a phase, not on a flat."""
    pup = optics.pupil(n)
    return np.real(_filter(pup * np.exp(1j * optics.phase_rad(phase_nm)), n)) * pup


def reconstruct(normalized_image, n=config.N_PUP, b=None, iterations=0):
    """The measured OPD, in nm, zero mean on the pupil: the formula of pyzelda (P = 1).

        δ = sin²θ − 2(b − 1)(1 − cos θ)² − (1 − I)(1 − cos θ)/b
        φ = (−sin θ + √δ) / (1 − cos θ)

    Negative δ (outside the domain of the formula) are set to zero, as in pyzelda.
    b: the reference wave, `reference_wave` (flat, as on the bench) if None.
    iterations: readings again with b recomputed on the measured phase
    (`reference_wave_from_phase`); 0 gives the reading of the bench.
    """
    if b is None:
        b = reference_wave(n)
    measured = _formula(normalized_image, b, n)
    for _ in range(iterations):
        measured = _formula(normalized_image, reference_wave_from_phase(measured, n), n)
    return measured


def _formula(normalized_image, b, n):
    """The formula of pyzelda for a given reference wave b."""
    inside = optics.pupil(n) > 0
    b = b[inside]
    intensity = normalized_image[inside]
    c, s = np.cos(PHASE_SHIFT), np.sin(PHASE_SHIFT)
    delta = s ** 2 - 2 * (b - 1) * (1 - c) ** 2 - (1 - intensity) * (1 - c) / b
    phase = (-s + np.sqrt(np.clip(delta, 0.0, None))) / (1 - c)
    opd = phase * config.LAMBDA / (2 * np.pi) * 1e9
    out = np.zeros(normalized_image.shape)
    out[inside] = opd - opd.mean()
    return out


def read(phase_nm, offset=config.Offset(), n=config.N_PUP, b=None, iterations=0):
    """What ZELDA reads of a phase: the image, then its reconstruction.

    b: the reference wave, `reference_wave` (flat, as on the bench) if None;
    `reference_wave_from_phase(phase_nm)` gives the reading with the exact b (simulation only).
    """
    return reconstruct(image(phase_nm, offset, n), n, b=b, iterations=iterations)
