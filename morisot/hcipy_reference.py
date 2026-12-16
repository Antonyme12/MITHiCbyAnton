# -*- coding: utf-8 -*-
"""
The same perfect MITHiC written with HCIPy (Por et al. 2018), as an independent reference.

HCIPy is the community library for high-contrast imaging. Here its own optical
elements carry the light: `LyotCoronagraph`, `FraunhoferPropagator`,
`ZernikeWavefrontSensorOptics`, `linearize_optical_system`. Only the masks may
come from Morisot, to separate two questions:

    masks='morisot'  the same sampled masks: do the two propagation codes agree?
    masks='hcipy'    the masks drawn by HCIPy: does the way a mask is sampled matter?

The grids are those of Morisot, pixel for pixel. HCIPy units: λ = 1, D = 1,
focal length = 1, so the focal coordinates are in λ/D.

Every output is in the convention of Morisot: phases in nm, field as the square
root of contrast, Jacobian [Re ; Im] per mode added to the command. HCIPy's
Fraunhofer propagator carries the 1/(iλf) of diffraction, which the continuous
Fourier transform of Morisot does not: with λ = f = 1, a global factor −i, removed here.

Needs HCIPy after 0.7.1 (`linearize_optical_system`, merged on 23/10/2026),
pinned to the commit that was compared:

    uv pip install "hcipy @ git+https://github.com/ehpor/hcipy@1634c3c915a7dc9705fb52ec0c969b0a730745bb"
"""
from functools import lru_cache

import hcipy
import numpy as np

from . import config, coronagraph, optics, zelda

HCIPY_FACTOR = -1j          # 1/(iλf) of hcipy.FraunhoferPropagator, λ = f = 1
WAVELENGTH_NM = config.LAMBDA * 1e9


def to_field(array, grid):
    """A Morisot map (n×n) as an HCIPy Field on `grid` (x varies fastest, as in Morisot)."""
    return hcipy.Field(np.array(array).ravel(), grid)        # a copy: the caches of Morisot are read-only


@lru_cache()
def grids(n=config.N_PUP):
    """The pupil, focal mask, ZELDA mask and science grids, identical to those of Morisot."""
    n_block = config.MASK_PX + 2
    pupil_grid = hcipy.make_pupil_grid(n, 1)
    fpm_grid = hcipy.make_uniform_grid([n_block] * 2, n_block * config.FPM_DIAM_LD / config.MASK_PX)
    zelda_grid = hcipy.make_uniform_grid([n_block] * 2, n_block * zelda.DIAMETER_LD / config.MASK_PX)
    science_grid = hcipy.make_uniform_grid([config.N_FOCAL] * 2, config.N_FOCAL / config.Q)
    return pupil_grid, fpm_grid, zelda_grid, science_grid


@lru_cache()
def _coronagraph(masks='morisot', n=config.N_PUP):
    """The Lyot coronagraph followed by the propagation to the science image, its pupil and its peak.

    masks='morisot': the pupil, the grey-edge focal mask and the Lyot stop of Morisot.
    masks='hcipy'  : `make_circular_aperture` for the three; the focal mask is sampled
                     at the pixel centres (sharp edge) on MASK_PX px, the Lyot stop
                     with `evaluate_supersampled` ×8, as the disks of Morisot.
    """
    pupil_grid, fpm_grid, _, science_grid = grids(n)
    if masks == 'morisot':
        to_mask, mask, *_ = coronagraph._matrices(n)
        pupil = to_field(optics.pupil(n), pupil_grid)
        lyot = to_field(coronagraph.lyot(n=n), pupil_grid)
        focal_mask = to_field(1 - mask, fpm_grid)
    elif masks == 'hcipy':
        pupil = hcipy.make_circular_aperture(1)(pupil_grid)
        lyot = hcipy.evaluate_supersampled(hcipy.make_circular_aperture(config.LYOT_RATIO), pupil_grid, 8)
        sharp_grid = hcipy.make_uniform_grid([config.MASK_PX] * 2, config.FPM_DIAM_LD)
        focal_mask = 1 - hcipy.make_circular_aperture(config.FPM_DIAM_LD)(sharp_grid)
    else:
        raise ValueError(f"masks must be 'morisot' or 'hcipy', not {masks!r}")
    to_science = hcipy.FraunhoferPropagator(pupil_grid, science_grid)
    system = hcipy.OpticalSystem([hcipy.LyotCoronagraph(pupil_grid, focal_mask, lyot), to_science])
    peak = float(np.max(to_science(hcipy.Apodizer(lyot)(hcipy.Wavefront(pupil))).intensity))
    return system, pupil, peak


def _entrance(pupil, phase_nm):
    """The entrance field P·e^{iφ} as an HCIPy Field."""
    return pupil * np.exp(1j * optics.phase_rad(np.asarray(phase_nm).ravel()))


def coronagraph_field(phase_nm, masks='morisot', n=config.N_PUP):
    """The coronagraphic field (N_FOCAL², complex), as `morisot.coronagraph.field`, computed by HCIPy."""
    system, pupil, peak = _coronagraph(masks, n)
    out = system(hcipy.Wavefront(_entrance(pupil, phase_nm))).electric_field
    return np.asarray(out.shaped) / (HCIPY_FACTOR * np.sqrt(peak))


def coronagraph_image(phase_nm, masks='morisot', n=config.N_PUP):
    """The coronagraphic image in contrast, as `morisot.coronagraph.image`, computed by HCIPy."""
    return np.abs(coronagraph_field(phase_nm, masks, n)) ** 2


@lru_cache()
def _zelda(masks='morisot', n=config.N_PUP):
    """ZELDA as an HCIPy optical element.

    masks='morisot': the grey-edge mask of Morisot, as a complex transmission
                     1 − (1 − e^{iθ})·M (each pixel shifted in proportion to its
                     covered area), between two `FraunhoferPropagator`.
    masks='hcipy'  : `hcipy.ZernikeWavefrontSensorOptics` as shipped: a dot sampled
                     at the pixel centres (sharp edge) on MASK_PX px.
    """
    pupil_grid, _, zelda_grid, _ = grids(n)
    if masks == 'morisot':
        _, mask, _ = zelda._focal(n)
        dot = hcipy.Apodizer(to_field(1 - (1 - np.exp(1j * zelda.PHASE_SHIFT)) * mask, zelda_grid))
        propagator = hcipy.FraunhoferPropagator(pupil_grid, zelda_grid)

        def optics_(wavefront):
            focal = propagator(wavefront)
            focal.electric_field -= dot(focal).electric_field
            out = wavefront.copy()
            out.electric_field = wavefront.electric_field - propagator.backward(focal).electric_field
            return out
        return optics_
    if masks == 'hcipy':
        return hcipy.ZernikeWavefrontSensorOptics(pupil_grid, phase_step=zelda.PHASE_SHIFT,
                                                  phase_dot_diameter=zelda.DIAMETER_LD,
                                                  num_pix=config.MASK_PX)
    raise ValueError(f"masks must be 'morisot' or 'hcipy', not {masks!r}")


def zelda_image(phase_nm, masks='morisot', n=config.N_PUP):
    """The ZELDA image normalised by the clear pupil, as `morisot.zelda.image`, computed by HCIPy."""
    pupil = to_field(optics.pupil(n), grids(n)[0])
    out = _zelda(masks, n)(hcipy.Wavefront(_entrance(pupil, phase_nm)))
    return np.asarray(out.intensity.shaped) * optics.pupil(n)


def efc_jacobian(state, modes, zone_, masks='morisot', n=config.N_PUP):
    """The Jacobian [Re ; Im] of `morisot.control.efc_jacobian`, by `hcipy.linearize_optical_system`.

    HCIPy linearizes exactly, one propagation per mode: G_j = i·k·F(A·m_j), with
    A the entrance field of the state. The modes are given in waves per nm, so
    G is per nm of OPD; the command enters with a minus sign (phase = static − command).
    """
    system, pupil, peak = _coronagraph(masks, n)
    pupil_grid = grids(n)[0]
    basis = hcipy.ModeBasis(np.reshape(modes, (len(modes), -1)).T / WAVELENGTH_NM, pupil_grid)
    linear = hcipy.linearize_optical_system(system, _entrance(pupil, state.science_phase()), basis,
                                            wavelength=1, mode_type='opd')
    response = -np.asarray(linear.field_response.transformation_matrix) / (HCIPY_FACTOR * np.sqrt(peak))
    inside = np.ravel(zone_)
    return np.concatenate([response[inside].real, response[inside].imag])
