# -*- coding: utf-8 -*-
"""
A ZELDA target that leads back to the dark hole.

The dark hole is dug once with EFC, with the science camera. What ZELDA reads at the
end is kept: it is the target. The ZELDA loop can then come back to the dark hole on
its own, without the science camera, if it is closed around this target instead of a
flat wavefront. It can be closed in two ways:

    loop_to_target    the direct loop of the bench, pixel by pixel:
                      command += gain · low-pass(reading − target)
    close_on_target   a modal loop, with an interaction matrix measured in push-pull

    state = control.initial_state(control.bench_command())
    state = control.add_residual(state, rms_nm=2, channel='science')   # NCPA that ZELDA does not see
    flat = control.ncpa_compensation(bench, state)                     # ZELDA loop, flat target
    dug, target = dark_hole_target(bench, flat)                        # EFC, then the reading of ZELDA
    modes = control.control_modes()
    back = loop_to_target(bench, flat, target)                         # ZELDA alone, the direct loop
    matrix = interaction_matrix(bench, flat, modes)                    # or: response of ZELDA to each mode,
    back = close_on_target(bench, flat, target, matrix, modes)         # and the loop with this matrix

`process()` runs these steps one after the other and returns the states and the contrasts.

The aberrations of the science path (channel 'science') are chosen at the start. ZELDA
does not see them, but EFC corrects them with the SLM: the target holds this correction.
"""
from dataclasses import replace

import numpy as np

from . import config, control, coronagraph, optics, zelda


def measurement_pixels(sampling_px=4, n=config.N_PUP):
    """The pixels of the pupil where the ZELDA reading is used: one out of `sampling_px` in x and in y.

    The modes stop below 10 c/p: reading one pixel out of four (more than 20 per cycle) loses
    nothing and keeps the interaction matrix small. The pixels closer than 5 px to the edge
    are left out, as for the rms (`optics.zone`).
    """
    lattice = np.zeros((n, n), dtype=bool)
    lattice[::sampling_px, ::sampling_px] = True
    return lattice & optics.zone(n)


def reading(bench, state, command=None, noise=None):
    """What ZELDA reads, in nm, with `command` on the SLM (the command of the state if None).

    noise: None, or a function image -> noisy image (for example
    `lambda img: cameras.zelda(img, rng)`).
    """
    command = state.command if command is None else command
    image = zelda.image(state.static - command, bench.zelda)
    if noise is not None:
        image = noise(image)
    return zelda.reconstruct(image)


def loop_to_target(bench, state, target, n_iter=10, gain=1.0, low_pass=20, remove_tip_tilt=False,
                   zone_=None, noise=None):
    """The ZELDA loop of the bench, towards a target instead of a flat wavefront. Returns the new state.

    At each iteration:   command += gain · low-pass(reading − target)

    It is the direct loop, pixel by pixel, without an interaction matrix: a target of zeros
    gives the usual loop, which flattens the wavefront. Only ZELDA is used.
    low_pass: cutoff of the Hann filter in c/p (20 on the bench; 0: no filter).
    remove_tip_tilt: True removes piston and tip/tilt from the error, as
    `control.ncpa_compensation` does; the loop of the bench does not.
    zone_: if given, the contrast in this zone is written in the history at each iteration.
    noise: None, or a function image -> noisy image for the ZELDA camera.
    The history gets n_iter + 1 entries: entry k is the state after k corrections.
    """
    command = state.command
    history = list(state.history)
    for iteration in range(n_iter + 1):
        error = reading(bench, state, command, noise) - target
        if remove_tip_tilt:
            error = optics.remove_modes(error, (1, 2, 3))
        entry = dict(stage='target', iteration=iteration, rms_error=optics.rms(error))
        if zone_ is not None:
            image = coronagraph.image(state.static - command + state.science, bench)
            entry['contrast'] = coronagraph.contrast(image, zone_)
        history.append(entry)
        if iteration == n_iter:
            break
        command = command + gain * (optics.low_pass(error, low_pass) if low_pass else error)
    return replace(state, command=command, history=tuple(history))


def dark_hole_target(bench, state, modes=None, zone_=None, probes_=None, matrix=None,
                     model_bench=config.Bench(), alpha=1e-2, gain=config.EFC_GAIN, n_iter=15,
                     science_noise=None, zelda_noise=None):
    """Digs the dark hole with EFC and returns (the state at the end, the ZELDA target).

    The loop is `control.real_efc`: the field is estimated by pair-wise probing on the
    science camera, the Jacobian comes from the model. The target is what ZELDA reads once
    the dark hole is dug, in nm: the final wavefront as ZELDA sees it.

    modes, zone_, probes_: None gives `control.control_modes()`, `coronagraph.zone()` and
    `control.probes()`. matrix: the Jacobian; None computes it on the model, a perfect beam
    with the masks at `model_bench`.
    science_noise, zelda_noise: None, or a function image -> noisy image for each camera.
    """
    modes = control.control_modes() if modes is None else modes
    zone_ = coronagraph.zone() if zone_ is None else zone_
    probes_ = control.probes() if probes_ is None else probes_
    if matrix is None:
        zero = np.zeros_like(state.static)
        matrix = control.efc_jacobian(model_bench, control.State(zero, zero, zero), modes, zone_)
    dug = control.real_efc(bench, state, matrix, modes, zone_, probes_, model_bench, alpha, gain, n_iter,
                           noise=science_noise)
    return dug, reading(bench, dug, noise=zelda_noise)


def interaction_matrix(bench, state, modes, step_nm=2.0, pixels=None, noise=None):
    """The response of the ZELDA reading to each mode added to the command: (n_pixels, n_modes).

    Push-pull around the command of the state: each mode is added, then subtracted, with
    `step_nm`; the column is the difference of the two readings over 2·step, on `pixels`
    (None: `measurement_pixels()`). A mode added to the command is removed from the phase
    (the SLM applies the opposite), so a column is close to minus the mode.
    """
    pixels = measurement_pixels() if pixels is None else pixels
    columns = []
    for mode in modes:
        plus = reading(bench, state, state.command + step_nm * mode, noise)
        minus = reading(bench, state, state.command - step_nm * mode, noise)
        columns.append((plus[pixels] - minus[pixels]) / (2 * step_nm))
    return np.stack(columns, axis=1)


def close_on_target(bench, state, target, matrix, modes, pixels=None, alpha=1e-2, gain=1.0, n_iter=10,
                    zone_=None, noise=None):
    """The ZELDA loop around a target, with the interaction matrix. Returns the new state.

    At each iteration:   error = reading − target, on the pixels
                         coefficients = −gain · R · error,   R = `control.reconstructor(matrix, alpha)`
                         command += Σ coefficients_k · mode_k

    Only ZELDA is used: the science camera is not in the loop. The loop corrects what the
    modes describe, so the state should already be close to a flat wavefront (for example
    after `control.ncpa_compensation`).
    zone_: if given, the contrast in this zone is written in the history at each iteration.
    The history gets n_iter + 1 entries: entry k is the state after k corrections.
    """
    pixels = measurement_pixels() if pixels is None else pixels
    inverse = control.reconstructor(matrix, alpha)
    command = state.command
    history = list(state.history)
    for iteration in range(n_iter + 1):
        error = reading(bench, state, command, noise) - target
        entry = dict(stage='target', iteration=iteration, rms_error=optics.rms(error))
        if zone_ is not None:
            image = coronagraph.image(state.static - command + state.science, bench)
            entry['contrast'] = coronagraph.contrast(image, zone_)
        history.append(entry)
        if iteration == n_iter:
            break
        coefficients = -gain * (inverse @ error[pixels])
        command = command + np.tensordot(coefficients, modes, axes=1)
    return replace(state, command=command, history=tuple(history))


def process(science_rms=2.0, science_seed=0, bench=config.Bench(), scale=1.0, n_efc=15, n_target=10,
            alpha_target=1e-2, gain_target=1.0, step_nm=2.0, sampling_px=4):
    """The whole process, from the aberrations of the science path to the loop around the target.

    1. the bench of 04/09, plus `science_rms` nm rms of aberration seen by the science path only;
    2. the ZELDA loop with a flat target (`control.ncpa_compensation`);
    3. EFC digs the dark hole; the ZELDA reading at the end is the target (`dark_hole_target`);
    4. the interaction matrix of ZELDA is measured on the state of step 2 (`interaction_matrix`);
    5. from the state of step 2, the ZELDA loop is closed around the target (`close_on_target`).

    Returns a dict: the states 'flat', 'dug' and 'back', the 'target' (nm), the 'modes', the
    'matrix', the 'zone', and 'contrast', a dict of the mean contrast in the zone for
    'flat', 'dug' and 'back'.
    """
    zone_ = coronagraph.zone()
    modes = control.control_modes()
    state = control.initial_state(control.bench_command(), scale)
    if science_rms:
        state = control.add_residual(state, rms_nm=science_rms, channel='science', seed=science_seed)
    flat = control.ncpa_compensation(bench, state)
    dug, target = dark_hole_target(bench, flat, modes, zone_, n_iter=n_efc)
    pixels = measurement_pixels(sampling_px)
    matrix = interaction_matrix(bench, flat, modes, step_nm, pixels)
    back = close_on_target(bench, flat, target, matrix, modes, pixels, alpha_target, gain_target, n_target, zone_)

    def contrast(any_state):
        return coronagraph.contrast(coronagraph.image(any_state.science_phase(), bench), zone_)

    return dict(flat=flat, dug=dug, back=back, target=target, modes=modes, matrix=matrix, zone=zone_,
                contrast=dict(flat=contrast(flat), dug=contrast(dug), back=contrast(back)))


if __name__ == '__main__':
    print('NCPA of the science path (nm rms) | ZELDA, flat target | EFC | ZELDA, target, interaction matrix')
    for rms in (0.0, 2.0, 4.0):
        result = process(science_rms=rms)
        print('{:33.1f} | {:18.2e} | {:.2e} | {:.2e}'.format(rms, result['contrast']['flat'],
                                                          result['contrast']['dug'], result['contrast']['back']))
