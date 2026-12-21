# -*- coding: utf-8 -*-
"""
The registration: where the star falls on the science camera, its scale, and how the image is turned.

It is measured with sines on the SLM. A sine of f cycles across the pupil makes two spots,
at ±f λ/D on either side of the star:

    the middle of the two spots           ->  the star
    the vector between the two spots      ->  the scale and the orientation of the image
    a third sine, on the diagonal         ->  whether the image is mirrored

It works with the focal mask in place.

    spots, peaks = two_spots(image_with_the_sine - image_without)
    reg = from_sines(spots_x, spots_y, spots_diagonal, frequency=10, diagonal=7)
    on_grid = to_twin_grid(image, reg, window)       # the camera image on the grid of Morisot
    u, v = sensor_ld(reg, window)                    # or each pixel of the window, in λ/D from the star

The half-turn is not measured: two spots look the same after a rotation of 180°. It does not
change a dark hole, as long as the same registration is used for the matrix and for the loop.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from . import coronagraph


@dataclass(frozen=True)
class Registration:
    """Where the coordinates of Morisot fall on the sensor.

    center   : (x, y) of the star, in px of the whole sensor
    matrix   : (2, 2). A point at (u, v) λ/D of the star is at center + matrix @ (u, v), in px
    scale    : px per λ/D
    angle_deg: the angle of the u axis on the sensor
    mirrored : True if the image is flipped
    """
    center: tuple
    matrix: np.ndarray
    scale: float
    angle_deg: float
    mirrored: bool


def spot(image, x0, y0, box=12):
    """The barycentre (x, y) of the spot around (x0, y0), and its peak value.

    The window of half-width `box` is recentred three times on the barycentre. Only the
    pixels above 20 % of the maximum of the window are used.
    """
    n_y, n_x = image.shape
    x, y = float(x0), float(y0)
    peak = 0.0
    for i in range(3):
        left, right = max(int(round(x)) - box, 0), min(int(round(x)) + box + 1, n_x)    # the window around the spot
        bottom, top = max(int(round(y)) - box, 0), min(int(round(y)) + box + 1, n_y)
        window = image[bottom:top, left:right]
        peak = float(window.max())
        if peak <= 0:
            raise ValueError(f'No spot found around ({x:.0f}, {y:.0f}).')
        weight = np.clip(window - 0.2 * peak, 0, None)          # the pixels above 20 % of the peak
        yy, xx = np.mgrid[bottom:top, left:right]
        x = float((weight * xx).sum() / weight.sum())           # the barycentre
        y = float((weight * yy).sum() / weight.sum())
    return np.array([x, y]), peak


def two_spots(image, box=12):
    """The two brightest spots of an image: their barycentres [(x, y), (x, y)] and their peaks."""
    smooth = uniform_filter(image, 5)                           # a single hot pixel must not win
    n_y, n_x = image.shape
    yy, xx = np.mgrid[:n_y, :n_x]
    positions = []
    peaks = []
    for i in range(2):
        y0, x0 = np.unravel_index(np.argmax(smooth), smooth.shape)     # the brightest point left
        position, peak = spot(image, x0, y0, box)
        positions.append(position)
        peaks.append(peak)
        hidden = np.hypot(xx - position[0], yy - position[1]) < 3 * box
        smooth = np.where(hidden, -np.inf, smooth)              # hide this spot before looking for the other
    return positions, peaks


def from_sines(spots_x, spots_y, spots_diagonal, frequency, diagonal):
    """The registration given by three sines.

    spots_x       : the two spots of the sine (frequency, 0), in px of the whole sensor
    spots_y       : the two spots of the sine (0, frequency)
    spots_diagonal: the two spots of the sine (diagonal, diagonal)
    Returns a Registration.
    """
    # 1. the star is the middle of each pair: the three pairs must agree
    middles = np.array([(spots[0] + spots[1]) / 2 for spots in (spots_x, spots_y, spots_diagonal)])
    center = middles.mean(axis=0)
    spread = np.max(np.hypot(middles[:, 0] - center[0], middles[:, 1] - center[1]))
    if spread > 1.5:
        raise ValueError(f'The three sines do not agree on the star (they differ by {spread:.1f} px): '
                         'a spot was mistaken for something else, or the star is not in the camera window.')
    # 2. from the star to one spot of each pair, in px
    to_x = (spots_x[1] - spots_x[0]) / 2
    to_y = (spots_y[1] - spots_y[0]) / 2
    to_diagonal = (spots_diagonal[1] - spots_diagonal[0]) / 2
    # 3. a pair does not say which spot is +f: for the x sine we take the one on the right,
    #    or, if the pair is vertical, the one on the first rows (the convention of 20/11)
    if abs(to_x[0]) >= abs(to_x[1]):
        to_x = to_x * np.sign(to_x[0])
    else:
        to_x = -to_x * np.sign(to_x[1])
    # 4. the diagonal sine tells the side of the y sine: its spots are at ±(to_x + to_y)·diagonal/frequency
    same = (to_x + to_y) * diagonal / frequency                 # where the diagonal spot is if to_y has the right sign
    other = (to_x - to_y) * diagonal / frequency                # where it is if to_y must be turned around
    error_same = min(np.hypot(*(same - to_diagonal)), np.hypot(*(same + to_diagonal)))
    error_other = min(np.hypot(*(other - to_diagonal)), np.hypot(*(other + to_diagonal)))
    if error_other < error_same:
        to_y = -to_y
    if min(error_same, error_other) > 2.0:
        raise ValueError(f'The diagonal sine falls {min(error_same, error_other):.1f} px away from where the two '
                         'others predict: the registration is not reliable.')
    # 5. one λ/D along u and one λ/D along v, in px of the sensor: the two columns of the matrix
    matrix = np.stack([to_x / frequency, to_y / frequency], axis=1)
    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    return Registration(center=(float(center[0]), float(center[1])), matrix=matrix,
                        scale=float(np.sqrt(abs(determinant))),
                        angle_deg=float(np.degrees(np.arctan2(to_x[1], to_x[0]))),
                        mirrored=bool(determinant < 0))


def to_twin_grid(image, registration, window):
    """A camera image resampled on the science grid of Morisot (N_FOCAL x N_FOCAL, Q px per λ/D).

    image : what the camera read in its window
    window: (x, y, width, height), the window of the camera on the sensor
    The result has the orientation and the sampling of the simulated images: the same
    functions read both. Linear interpolation; outside the camera window the result is NaN.
    """
    u, v = coronagraph.focal_coordinates()                      # λ/D, for every pixel of the image of Morisot
    matrix = registration.matrix
    x = registration.center[0] + matrix[0, 0] * u + matrix[0, 1] * v     # the same points, in px of the sensor
    y = registration.center[1] + matrix[1, 0] * u + matrix[1, 1] * v
    x = x - window[0]                                           # in px of the window
    y = y - window[1]
    return map_coordinates(np.asarray(image, dtype=float), [y, x], order=1, mode='constant', cval=np.nan)


def sensor_ld(registration, window):
    """Where each pixel of a camera window is, seen from the star: (u, v) in λ/D, two arrays of the window's size.

    window: (x, y, width, height), the window of the camera on the sensor.
    The other way round from to_twin_grid: the matrix of the registration is inverted.
    """
    rows, columns = np.mgrid[window[1]:window[1] + window[3], window[0]:window[0] + window[2]]   # px of the sensor
    dx = columns - registration.center[0]                       # from the star, in px
    dy = rows - registration.center[1]
    inverse = np.linalg.inv(registration.matrix)                # from px to λ/D
    u = inverse[0, 0] * dx + inverse[0, 1] * dy
    v = inverse[1, 0] * dx + inverse[1, 1] * dy
    return u, v
