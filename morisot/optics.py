# -*- coding: utf-8 -*-
"""
The common building blocks: the pupil, the MFT (Matrix Fourier Transform), the sampled masks,
the phases equivalent to a shifted mask, the low-pass filter of the bench, the modes.

Conventions, valid in all of Morisot:
    - a phase map is an OPD in nm, on the pupil grid (N_PUP²);
    - x, y are in units of D, centred between the pixels;
    - u, v are in λ/D; a mode at f c/p puts its speckles at f λ/D.
"""
from functools import lru_cache  # to keep results in memory; lru = least recently used
from math import factorial

import numpy as np
from scipy.ndimage import zoom

from . import config


# freezes the cached arrays so that they cannot be modified by accident
# (a source of bugs)
def _freeze(array):
    """Makes an array read-only: the caches must not be modified."""
    array.flags.writeable = False
    return array


# the normalised pupil coordinates
def coordinates(n=config.N_PUP):
    # returns two n×n arrays (N_PUP×N_PUP by default) holding the x and y coordinate of each pixel,
    # normalised!
    """x, y in units of D, centred between the pixels: x goes from −0.5 to 0.5."""
    center = (n - 1) / 2.0
    y, x = (np.mgrid[:n, :n] - center) / n
    return x, y


@lru_cache()
def pupil(n=config.N_PUP):
    """The pupil disk, n px across: the command disk of the bench."""
    # used only to model the SLM: a sharp edge. For a smooth edge (ZELDA, coronagraph) use disk()
    x, y = coordinates(n)
    return _freeze((np.hypot(x, y) < 0.5).astype(float))  # the boolean array converted to floats


@lru_cache()
def zone(n=config.N_PUP):
    # reproduces how the rms is measured on the bench:
    # on MITHiC the OPD is measured on a disk 5 pixels smaller than the pupil, to avoid edge effects
    # (as Raphaël told me and wrote in his paper)
    """The disk where the rms are read: 5 px inside the edge, at the scale of the bench."""
    x, y = coordinates(n)
    return _freeze(np.hypot(x, y) < 0.5 * config.ZONE_RADIUS)


def disk(n, diameter_px, center_x=0.0, center_y=0.0, oversample=8):
    """A disk on n×n px, each pixel weighted by the fraction of its area that is covered.

    The centre is shifted by (center_x, center_y) px from the centre of the
    grid. The grey-level edge keeps a mask from changing by jumps of one
    pixel.
    """
    middle = (n - 1) / 2.0
    positions = (np.arange(n * oversample) + 0.5) / oversample - 0.5 - middle
    yy, xx = np.meshgrid(positions - center_y, positions - center_x, indexing='ij')
    inside = np.hypot(xx, yy) < diameter_px / 2.0
    return inside.reshape(n, oversample, n, oversample).mean(axis=(1, 3))


def phase_rad(opd_nm):
    """The OPD in nm converted to a phase, in radians."""
    return 2 * np.pi * opd_nm * 1e-9 / config.LAMBDA


# ----------------------------------------------------------------- the MFT

# propagation between the focal plane and the pupil
# ZELDA and the coronagraph use Babinet's method (see coronagraph.py, zelda.py):
# faster and lighter on the CPU
def mft_matrix(n_pup, n_focal, step_ld):
    """The matrix A of the MFT, focus centred on the axis, step of `step_ld` λ/D.

    E_focal = A · E · Aᵀ / n_pup², the continuous Fourier transform of the
    pupil with dx = 1/n_pup; at zero phase, E_focal(0) is the area of the
    pupil in units of D².
    """
    x = (np.arange(n_pup) - (n_pup - 1) / 2.0) / n_pup  # the normalised pupil coordinates
    u = (np.arange(n_focal) - (n_focal - 1) / 2.0) * step_ld  # the focal plane coordinates
    # step_ld sets the sampling
    return np.exp(-2j * np.pi * np.outer(u, x))


def to_focal(field, matrix):
    # field: the pupil field (or a disk)
    """The pupil to the focus."""
    n = field.shape[-1]  # the number of pixels
    return matrix @ field @ matrix.T / n ** 2


def to_pupil(focal_field, matrix, step_ld):
    """The focus to the pupil: the continuous inverse, du = step_ld."""
    return step_ld ** 2 * (matrix.conj().T @ focal_field @ matrix.conj())  # 2D, so along both directions


# ---------------------------------------------- the shifted masks
def tilt_nm(dx_ld, dy_ld, n=config.N_PUP):
    """The OPD that moves the PSF by (dx, dy) λ/D."""
    # a phase map added on the pupil
    x, y = coordinates(n)
    return config.LAMBDA * 1e9 * (dx_ld * x + dy_ld * y)


def defocus_nm(dz_mm, n=config.N_PUP):
    """The OPD seen by a mask placed dz mm after the focus: −dz/(8N²)·ρ².

    It is the Fresnel propagation of the focal field over dz, written in the
    pupil. At F/90, 1 mm gives 15.4 nm PV, i.e. 4.45 nm rms of Z4.
    """
    # a phase map added on the pupil
    x, y = coordinates(n)
    w020_nm = dz_mm * 1e-3 / (8 * config.F_RATIO ** 2) * 1e9
    return -w020_nm * 4 * (x ** 2 + y ** 2)


@lru_cache()
def mask_phase_nm(offset, n=config.N_PUP):
    # models, as a phase in the pupil, the effect of moving the mask
    """The phase to put in front of the centred mask to model the shifted mask.

    A mask shifted by +s λ/D sees the PSF shifted by −s: a tilt of −s. Its
    move along z is the defocus of `defocus_nm`. Behind the mask, the opposite
    must be applied (the beam itself has not moved). For ZELDA this opposite
    falls in the pupil plane of the camera and does not change the intensity;
    for the coronagraph it falls on the Lyot stop and matters.
    """
    sx = offset.dx_um / config.LAMBDA_F_UM
    sy = offset.dy_um / config.LAMBDA_F_UM
    return _freeze(tilt_nm(-sx, -sy, n) + defocus_nm(offset.dz_mm, n))


# ----------------------------------------------------- the maps
def from_bench(bench_map):
    # bench_map: a map from the bench, 418×418, as written on the SLM;
    # converted to the grid of Morisot
    """A map of the bench (command disk of N_BENCH px) on the grid of Morisot.

    The square of the command disk is kept, centred, and resampled so that the
    disk is exactly N_PUP px across (cubic: the command stops at 75 c/p, well
    below the 128 c/p of the grid).
    """
    size = bench_map.shape[0]
    start = int(round((size - 1) / 2.0 - config.N_BENCH / 2.0 + 0.5))
    square = np.nan_to_num(np.asarray(bench_map, float))[start:start + config.N_BENCH,
                                                        start:start + config.N_BENCH]
    out = zoom(square, config.N_PUP / config.N_BENCH, order=3, grid_mode=True, mode='grid-constant')
    return out[:config.N_PUP, :config.N_PUP] * pupil()


def noll_to_nm(j):
    """The Noll index j (1 = piston) as (n, m): m > 0 for cos(mθ), m < 0 for sin."""
    n = int((-1 + np.sqrt(8 * (j - 1) + 1)) / 2)
    k = n % 2
    m = int((j - n * (n + 1) / 2 + k) / 2) * 2 - k
    if m != 0 and j % 2 == 1:
        m = -m
    return n, m


def zernike(j, n=config.N_PUP):
    """The Zernike of Noll index j on the pupil, normalised to 1 nm rms (Noll 1976), zero outside.

    1 piston, 2 tip (x), 3 tilt (y), 4 defocus, 5-6 astigmatisms, 7-8 comas,
    9-10 trefoils, 11 spherical.
    """
    order, m = noll_to_nm(j)
    x, y = coordinates(n)
    r, theta = 2 * np.hypot(x, y), np.arctan2(y, x)
    radial = sum((-1) ** k * factorial(order - k)
                 / (factorial(k) * factorial((order + abs(m)) // 2 - k) * factorial((order - abs(m)) // 2 - k))
                 * r ** (order - 2 * k) for k in range((order - abs(m)) // 2 + 1))
    if m == 0:
        opd_map = np.sqrt(order + 1) * radial
    elif m > 0:
        opd_map = np.sqrt(2 * (order + 1)) * radial * np.cos(m * theta)
    else:
        opd_map = np.sqrt(2 * (order + 1)) * radial * np.sin(-m * theta)
    return opd_map * pupil(n)


# finds the coefficients of the chosen modes in a map,
# solved by least squares
@lru_cache()
def _projector(modes, n=config.N_PUP):
    # modes is a tuple!
    """The pseudo-inverse of the Zernike `modes` (tuple of Noll indices) on the pupil."""
    inside = pupil(n) > 0
    base = np.stack([zernike(j, n)[inside] for j in modes], 1)
    return _freeze(np.linalg.pinv(base)), _freeze(base)


def project(opd_map, modes, n=config.N_PUP):
    """The coefficients (nm rms) of the Zernike `modes` in the map, by least squares."""
    projector, _ = _projector(tuple(modes), n)
    return projector @ opd_map[pupil(n) > 0]


def zernike_map(coefficients, modes, n=config.N_PUP):
    """The map Σ coefficients_k · Z_modes_k in nm, zero outside the pupil: the inverse of `project`."""
    return sum(c * zernike(j, n) for c, j in zip(coefficients, modes))


def remove_modes(opd_map, modes, n=config.N_PUP):
    """The map without the Zernike `modes` (least squares on the pupil), zero outside."""
    projector, base = _projector(tuple(modes), n)
    inside = pupil(n) > 0
    values = opd_map[inside]
    out = np.zeros_like(opd_map)
    out[inside] = values - base @ (projector @ values)
    return out


def _projector_ptt(n=config.N_PUP):
    """The pseudo-inverse of piston, tip, tilt on the pupil."""
    return _projector((1, 2, 3), n)


def remove_piston_tip_tilt(opd_map, n=config.N_PUP):
    """The map without piston or tip/tilt (least squares on the pupil), zero outside."""
    projector, base = _projector_ptt(n)
    inside = pupil(n) > 0
    values = opd_map[inside]
    out = np.zeros_like(opd_map)
    out[inside] = values - base @ (projector @ values)
    return out


def rms(opd_map, n=config.N_PUP):
    """The rms of the paper: piston and tip/tilt removed, read on the zone."""
    return float(np.std(remove_piston_tip_tilt(opd_map, n)[zone(n)]))


def low_pass(opd_map, cutoff, n=config.N_PUP):
    """The Hann low-pass filter of the bench, cutoff in c/p (MITHICstart, ncpa._filtre_passe_bas).

    Gain 0.5·(1 + cos(πf/fc)) up to fc, zero beyond. The map is put on a grid
    twice as large so that the FFT does not fold one edge of the pupil onto
    the other.
    """
    pup = pupil(n)
    padded = np.zeros((2 * n, 2 * n))
    padded[:n, :n] = opd_map * pup
    frequencies = np.fft.fftfreq(2 * n) * n                 # c/p
    f = np.hypot(*np.meshgrid(frequencies, frequencies, indexing='ij'))
    window = np.where(f <= cutoff, 0.5 * (1 + np.cos(np.pi * f / cutoff)), 0.0)
    return np.real(np.fft.ifft2(np.fft.fft2(padded) * window))[:n, :n] * pup


def fourier_modes(f_min, f_max, n=config.N_PUP):
    """The Fourier modes at integer frequencies f_min ≤ |f| ≤ f_max c/p.

    cos and sin(2π(fx·x + fy·y)) on the half plane fx > 0 or (fx = 0, fy > 0):
    (fx, fy) and (−fx, −fy) give the same mode. Each is 1 nm rms on the
    pupil, zero mean. Returns (modes (n_modes, n, n), frequencies (n_modes, 2)).
    """
    listed = fourier_frequencies(f_min, f_max)
    modes = [fourier_mode(fx, fy, kind, n) for fx, fy, kind in listed]
    frequencies = [(fx, fy) for fx, fy, kind in listed]
    return np.array(modes), np.array(frequencies, float)


def fourier_frequencies(f_min, f_max):
    """The modes of `fourier_modes`, in the same order, as a list of (fx, fy, 'cos' or 'sin')."""
    bound = int(np.ceil(f_max))
    listed = []
    for fx in range(0, bound + 1):
        for fy in range(-bound, bound + 1):
            if fx == 0 and fy <= 0:
                continue
            if not f_min <= np.hypot(fx, fy) <= f_max:
                continue
            listed.append((fx, fy, 'cos'))
            listed.append((fx, fy, 'sin'))
    return listed


def fourier_mode(fx, fy, kind, n=config.N_PUP):
    """One mode of `fourier_modes`: cos or sin(2π(fx·x + fy·y)), 1 nm rms on the pupil, zero mean."""
    x, y = coordinates(n)
    pup = pupil(n)
    inside = pup > 0
    argument = 2 * np.pi * (fx * x + fy * y)
    opd_map = np.cos(argument) if kind == 'cos' else np.sin(argument)
    opd_map = opd_map - opd_map[inside].mean()
    return opd_map / opd_map[inside].std() * pup


class FourierModes:
    """The modes of `fourier_modes`, computed one at a time when they are needed instead of kept in memory.

    For large dark holes: from 3 to 50 λ/D, 8 300 modes of 418 × 418 px would take 12 GB.
    It is used like the array: len(modes), modes[k], `for mode in modes`. `combine` replaces
    np.tensordot(coefficients, modes, axes=1).
    """

    def __init__(self, f_min, f_max, n=config.N_PUP):
        self.listed = fourier_frequencies(f_min, f_max)         # (fx, fy, 'cos' or 'sin') of each mode
        self.n = n

    def __len__(self):
        return len(self.listed)

    def __getitem__(self, k):
        fx, fy, kind = self.listed[k]
        return fourier_mode(fx, fy, kind, self.n)

    def __iter__(self):
        for k in range(len(self)):
            yield self[k]

    def combine(self, coefficients):
        """Σ coefficients_k · mode_k, a map in nm."""
        if len(coefficients) != len(self):
            raise ValueError(f'{len(coefficients)} coefficients for {len(self)} modes')
        total = np.zeros((self.n, self.n))
        for coefficient, mode in zip(coefficients, self):
            total = total + coefficient * mode
        return total


#################### THE BEST WOULD BE TO TAKE THE PSD OF THE BENCH DIRECTLY AT THE END OF THE LOOP ###########
def phase_screen(rms_nm, exponent=2.0, f_min=1.0, f_max=None, seed=0, n=config.N_PUP):
    """A random phase screen, PSD in f^−exponent between f_min and f_max c/p.

    Drawn on a grid twice as large (no visible periodicity), piston and
    tip/tilt removed, scaled to `rms_nm` on the zone.
    """
    rng = np.random.default_rng(seed)  # the random generator
    # its advantage: the same seed gives exactly the same random numbers
    # (a reproducible sequence)

    frequencies = np.fft.fftfreq(2 * n) * n  # the frequencies, in 1D
    f = np.hypot(*np.meshgrid(frequencies, frequencies, indexing='ij'))  # the frequencies, in 2D

    f_max = n / 2.0 if f_max is None else f_max  # default maximum frequency, 128 c/p: the most suitable
    in_band = (f >= f_min) & (f <= f_max)  # an array of booleans:
    # is the frequency between f_min and f_max?

    amplitude = np.where(in_band, np.where(f > 0, f, 1.0) ** (-exponent / 2.0), 0.0)

    #### PSD = amplitude**2
    noise = rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)
    opd_map = np.real(np.fft.ifft2(noise * amplitude))[:n, :n]
    opd_map = remove_piston_tip_tilt(opd_map, n)
    return opd_map * rms_nm / np.std(opd_map[zone(n)])
