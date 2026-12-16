# -*- coding: utf-8 -*-
"""
The constants of the perfect MITHiC, and the offsets of its masks.

Every number that comes from the bench is in config.ini (at the root of
the repository), with its source; this module reads it once, at import,
and gives the values as constants. The other modules hold no number of
their own. To use another file, set the environment variable MORISOT_CONFIG
to its path before importing Morisot.
"""
import configparser
import os
from dataclasses import dataclass  # dataclasses: classes that store values with less code than a normal class
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]     # the root of the repository: config.ini, data/, results/
CONFIG_FILE = Path(os.environ.get('MORISOT_CONFIG', ROOT / 'config.ini'))


def read_config(path):
    """The config file as a ConfigParser; ';' starts a comment, also at the end of a line."""
    parser = configparser.ConfigParser(inline_comment_prefixes=(';',))
    with open(path, encoding='utf-8') as file:
        parser.read_file(file)
    return parser


def number(parser, section, key):
    """A value of the config file: an int if it is written as one, a float otherwise."""
    text = parser.get(section, key)
    try:
        return int(text)
    except ValueError:
        return float(text)


_ini = read_config(CONFIG_FILE)

DATA = ROOT / _ini.get('paths', 'data')          # the bench command, the only data imported
RESULTS = ROOT / _ini.get('paths', 'results')    # the figures of the scenarios

# --- the source and the focus of the masks -------------------------------------
LAMBDA = number(_ini, 'source', 'wavelength_m')                # m
F_RATIO = number(_ini, 'masks', 'f_ratio')                     # at ZELDA and at the coronagraph
# physical size of one lambda/D
LAMBDA_F_UM = LAMBDA * F_RATIO * 1e6     # 60.36 µm: one λ/D in the plane of the masks

# --- ZELDA ------------------------------------------------------------------------
ZELDA_DIAMETER_M = number(_ini, 'masks', 'zelda_diameter_m')   # 1.06 λ/D
ZELDA_DEPTH_M = number(_ini, 'masks', 'zelda_depth_m')         # fused silica

# --- the coronagraph --------------------------------------------------------------
FPM_DIAM_LD = number(_ini, 'masks', 'fpm_diameter_ld')         # λ/D, opaque focal mask
LYOT_RATIO = number(_ini, 'masks', 'lyot_ratio')               # diameter of the Lyot stop over the pupil

# --- the grids --------------------------------------------------------------------
N_PUP = number(_ini, 'grids', 'n_pupil')                       # px across the pupil
N_BENCH = number(_ini, 'grids', 'n_bench')                     # px, the command disk of the SLM
RMS_EDGE_MARGIN_PX = number(_ini, 'grids', 'rms_edge_margin_px')
ZONE_RADIUS = (N_BENCH / 2 - RMS_EDGE_MARGIN_PX) / (N_BENCH / 2)   # the rms are read inside the edge, as on the bench
Q = number(_ini, 'grids', 'q')                                 # px per λ/D in the science image
HALF_FIELD_LD = number(_ini, 'grids', 'half_field_ld')         # λ/D, half width of the science image
N_FOCAL = 2 * int(round(HALF_FIELD_LD * Q)) + 1                # size of the science image
MASK_PX = number(_ini, 'grids', 'mask_px')                     # px across each focal mask

# --- the NCPA loop of the bench, default values only --------------------------------
NCPA_N_ITER = number(_ini, 'ncpa', 'n_iter')
NCPA_GAIN = number(_ini, 'ncpa', 'gain')
NCPA_LOW_PASS = number(_ini, 'ncpa', 'low_pass_cpp')           # c/p

# --- the dark hole, default values only ----------------------------------------------
R_IN = number(_ini, 'dark_hole', 'r_in_ld')                    # λ/D, the half annulus
R_OUT = number(_ini, 'dark_hole', 'r_out_ld')
MODE_MARGIN = number(_ini, 'dark_hole', 'mode_margin_cpp')     # c/p on each side of the half annulus for the modes
EFC_GAIN = number(_ini, 'dark_hole', 'efc_gain')

# --- the cameras (bench levels, not yet tuned) ----------------------------------------
MAX_ADU = number(_ini, 'cameras', 'max_adu')
ZELDA_PUPIL_ADU = number(_ini, 'cameras', 'zelda_pupil_adu')
ZELDA_GAIN = number(_ini, 'cameras', 'zelda_gain_e_per_adu')   # e-/ADU
ZELDA_READ_E = number(_ini, 'cameras', 'zelda_read_noise_e')   # e- rms
SCIENCE_PEAK_ADU = number(_ini, 'cameras', 'science_peak_adu')
SCIENCE_GAIN = number(_ini, 'cameras', 'science_gain_e_per_adu')       # e-/ADU
SCIENCE_READ_NOISE_ADU = number(_ini, 'cameras', 'science_read_noise_adu')
SCIENCE_READ_E = SCIENCE_READ_NOISE_ADU * SCIENCE_GAIN         # e- rms

# --- the real bench (real_bench.py) -----------------------------------------------------
STAR_X = number(_ini, 'real_bench', 'star_x_px')               # px on the sensor
STAR_Y = number(_ini, 'real_bench', 'star_y_px')
CAMERA_SIZE = number(_ini, 'real_bench', 'camera_size_px')     # px, the window around the star
EXPOSURE_MS = number(_ini, 'real_bench', 'exposure_ms')
FRAMES_PER_IMAGE = number(_ini, 'real_bench', 'frames_per_image')
ZELDA_EXPOSURE_MS = number(_ini, 'real_bench', 'zelda_exposure_ms')
SLM_GAIN = number(_ini, 'real_bench', 'slm_gain')              # nm done per nm asked
SLM_SETTLE_S = number(_ini, 'real_bench', 'slm_settle_s')
SOURCE_SETTLE_S = number(_ini, 'real_bench', 'source_settle_s')
SESSIONS_FOLDER = Path(_ini.get('real_bench', 'sessions_folder')).expanduser()


# the offset of ZELDA and of the coronagraph focal mask
@dataclass(frozen=True)
class Offset:
    """The displacement of a focal mask from its nominal focus.

    dx_um, dy_um: in the plane of the mask, in µm (one λ/D is 60.36 µm).
    dz_mm: along the axis, in mm, positive when the mask moves away from the pupil.
    """
    dx_um: float = 0.0
    dy_um: float = 0.0
    dz_mm: float = 0.0


# the offset of the Lyot stop
@dataclass(frozen=True)
class LyotOffset:
    """The displacement of the Lyot stop, as a fraction of the pupil diameter.

    No dz: propagating over dz needs the beam diameter at the Lyot stop,
    which no document of the bench gives.
    """
    dx: float = 0.0
    dy: float = 0.0


@dataclass(frozen=True)
class Bench:
    """Where the three masks are. Bench(): all at their place."""
    zelda: Offset = Offset()
    fpm: Offset = Offset()
    lyot: LyotOffset = LyotOffset()
