# -*- coding: utf-8 -*-
"""
The Lyot coronagraph of the bench: opaque focal mask of 5.38 λ/D, Lyot stop of 0.77 D.

    E_lyot = E − TF⁻¹[M·TF(E)]       (Babinet: remove what the mask blocks)
    E_image = TF[L · E_lyot]

The removed term lives only inside the mask, hence a small, very fine focal
grid for it. Shifted focal mask: the phase of `optics.mask_phase_nm` in
front, its opposite behind, which falls on the Lyot stop.

Contrast: |E|² over the peak of the PSF without focal mask, nominal Lyot stop
in place, without aberration. It is a constant: it does not depend on the phase.
"""
from functools import lru_cache

import numpy as np

from . import config, optics


@lru_cache()
def _matrices(n=config.N_PUP):
    """The MFTs to the focal mask (fine) and to the science image (Q px/λD)."""
    mask_step = config.FPM_DIAM_LD / config.MASK_PX
    n_block = config.MASK_PX + 2
    to_mask = optics._freeze(optics.mft_matrix(n, n_block, mask_step))
    mask = optics._freeze(optics.disk(n_block, config.MASK_PX))
    to_image = optics._freeze(optics.mft_matrix(n, config.N_FOCAL, 1.0 / config.Q))
    return to_mask, mask, mask_step, to_image


@lru_cache()
def lyot(offset=config.LyotOffset(), n=config.N_PUP):
    """The Lyot stop, possibly shifted, on the pupil grid."""
    return optics._freeze(optics.disk(n, config.LYOT_RATIO * n, offset.dx * n, offset.dy * n))


@lru_cache()
def peak(n=config.N_PUP):
    """The peak of the PSF without focal mask, nominal Lyot stop, without aberration."""
    *_, to_image = _matrices(n)
    field = optics.to_focal(optics.pupil(n) * lyot(n=n), to_image)
    return float(np.max(np.abs(field) ** 2))


def propagate(pupil_field, bench=config.Bench(), n=config.N_PUP):
    """The field in the science image, as the square root of contrast: linear in pupil_field."""
    to_mask, mask, mask_step, to_image = _matrices(n)
    upstream = np.exp(1j * optics.phase_rad(optics.mask_phase_nm(bench.fpm, n)))
    field = pupil_field * upstream
    lyot_field = field - optics.to_pupil(mask * optics.to_focal(field, to_mask),
                                         to_mask, mask_step)
    lyot_field = lyot_field * upstream.conj() * lyot(bench.lyot, n)
    return optics.to_focal(lyot_field, to_image) / np.sqrt(peak(n))


def field(phase_nm, bench=config.Bench(), n=config.N_PUP):
    """The coronagraphic field (N_FOCAL², complex) for a phase in nm."""
    return propagate(optics.pupil(n) * np.exp(1j * optics.phase_rad(phase_nm)), bench, n)


def _log10(contrast_image, floor=1e-12):
    """log10 of the image, pixels below `floor` brought up to the floor (no −inf)."""
    return np.log10(np.clip(contrast_image, floor, None))


def image(phase_nm, bench=config.Bench(), n=config.N_PUP, logscale=False):
    """The coronagraphic image, in contrast; logscale=True returns it in log10."""
    out = np.abs(field(phase_nm, bench, n)) ** 2
    return _log10(out) if logscale else out


def psf(phase_nm, bench=config.Bench(), n=config.N_PUP, logscale=False):
    """The image without focal mask, Lyot stop in place, in contrast (peak 1 without aberration);
    logscale=True returns it in log10."""
    *_, to_image = _matrices(n)
    lyot_field = optics.pupil(n) * np.exp(1j * optics.phase_rad(phase_nm)) * lyot(bench.lyot, n)
    out = np.abs(optics.to_focal(lyot_field, to_image)) ** 2 / peak(n)
    return _log10(out) if logscale else out


def focal_coordinates():
    """u, v in λ/D on the science image, (0, 0) on the central pixel."""
    middle = (config.N_FOCAL - 1) / 2.0
    v, u = (np.mgrid[:config.N_FOCAL, :config.N_FOCAL] - middle) / config.Q
    return u, v


def zone(r_in=config.R_IN, r_out=config.R_OUT, side=+1):
    """The half annulus r_in ≤ r < r_out λ/D, on the side u > 0 (side=+1), u < 0 (−1), or full (0).

    A phase-only corrector creates conjugate speckles: digging at (u, v)
    brightens (−u, −v). Hence a half annulus, unless amplitude aberrations are zero.
    """
    u, v = focal_coordinates()
    r = np.hypot(u, v)
    in_annulus = (r >= r_in) & (r < r_out)
    if side == 0:
        return in_annulus
    return in_annulus & ((u > 0) if side > 0 else (u < 0))


def contrast(contrast_image, zone_):
    """The mean contrast over the zone. A pixel without value (NaN: saturated on the real bench) is left out."""
    values = contrast_image[zone_]
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float('nan')                                     # no pixel with a value in this zone
    return float(np.mean(values))


def radial_contrast(contrast_image, r_in=0.0, r_out=config.HALF_FIELD_LD, step=0.25, side=0):
    """The contrast profile: the mean contrast of annuli `step` λ/D wide, from r_in to r_out.

    side as in `zone` (0: full annuli). Returns (radii, contrasts), two arrays
    (n_annuli,): the middle of each annulus in λ/D, and its mean contrast (nan if empty).
    Below 1/Q = 0.25 λ/D, the annuli have almost no pixels.
    """
    edges = np.arange(r_in, r_out, step)
    contrasts = []
    for r in edges:
        annulus = zone(r, r + step, side)
        contrasts.append(contrast(contrast_image, annulus) if annulus.any() else np.nan)
    return edges + step / 2, np.array(contrasts)


def gain(reference_image, contrast_image, zone_):
    """The contrast gain over the zone: contrast of the reference / contrast of the image.

    Larger than 1: the image is darker than the reference. For example the PSF
    (reference) against the coronagraphic image, or the image before against after EFC.
    """
    return contrast(reference_image, zone_) / contrast(contrast_image, zone_)


def radial_gain(reference_image, contrast_image, r_in=0.0, r_out=config.HALF_FIELD_LD, step=0.25, side=0):
    """The gain profile: `radial_contrast(reference) / radial_contrast(image)`, annulus by annulus.

    Same annuli as `radial_contrast`. Returns (radii, gains), two arrays (n_annuli,).
    """
    radii, reference = radial_contrast(reference_image, r_in, r_out, step, side)
    _, contrasts = radial_contrast(contrast_image, r_in, r_out, step, side)
    return radii, reference / contrasts
