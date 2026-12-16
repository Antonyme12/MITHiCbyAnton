# -*- coding: utf-8 -*-
"""
MORISOT: MITHiC Optical Replica In Software for Optimization and Testing

Everything is ideal: exact SLM, no misregistration, masks at their place unless
they are shifted. The only data imported from the bench is its closed-loop
command (data/bench_command.npy), which sets the static aberration. The numbers
of the bench are in config.ini.

    config        the constants of the bench (read from config.ini), Offset, LyotOffset, Bench
    optics        pupil, MFT, masks, low-pass filter, modes, screens
    zelda         the ZELDA image and its reading (formula of pyzelda)
    coronagraph   the Lyot coronagraph of the bench, the image in contrast, the half annulus
    cameras       photon and read noise of the two cameras
    control       the state, the image (simulated or real), the NCPA loop, EFC, iEFC
    registration  where the star is on the real camera, and how the image is turned
    real_bench    the real bench; to import separately (`from morisot.real_bench import RealBench`),
                  it runs on the bench PC only
    figures       images, convergence, the gifs and summaries of the loops (plot=True)
    quasi_static  NCPAs that drift slowly (OOPAO screens boiling over a long τ, no wind)
    dynamic       NCPAs that move/boil in a few frames (OOPAO screens)
                  both in frames; to import separately (`from morisot import
                  quasi_static, dynamic`), they need OOPAO
    control.long_exposure plays these sources frame by frame, with or without iEFC

Manet will be the same twin in PyTorch, differentiable, with the same functions.
MANET: MITHiC Autodifferentiable Numerical Emulator with Torch
"""
from . import config, optics, zelda, coronagraph, cameras, figures, control  # noqa: F401
from .config import Bench, Offset, LyotOffset  # noqa: F401
from .control import State  # noqa: F401
