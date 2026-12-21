# -*- coding: utf-8 -*-
"""
The control: the state of the bench, the NCPA loop of ZELDA, EFC and iEFC.

Each step takes (bench, state) and returns a new state: the order is chosen
in the script.

    state = initial_state(bench_command)
    state = ncpa_compensation(bench, state)
    state = add_residual(state, rms_nm=4)
    G = efc_jacobian(bench, state, modes, zone)
    state = ideal_efc(bench, state, G, modes, zone)

The SLM applies the opposite of its command: the bench corrects with best_flat += opd
(MITHICstart, ncpa.py). The phase seen is therefore static − command.

The same functions run on the simulation and on the real bench: `bench` is then a
real_bench.RealBench instead of a Bench, and `image` asks its camera for the images.

    bench = RealBench()
    state = flat_state()
    state = ncpa_compensation(bench, state)
"""
from dataclasses import dataclass, replace  # to keep states and create new ones without overwriting
from pathlib import Path

import numpy as np

from morisot import config, coronagraph, figures, optics, zelda


@dataclass(frozen=True)
class State:
    """What the bench holds in a given state. Maps in nm, on the pupil grid.

    static   : the common aberration, seen by ZELDA and by the coronagraph
    command  : what the SLM writes; it applies the opposite
    science  : the aberration that only the coronagraph sees (zero by default)
    history  : one entry per measurement, from the first step to the last
    """
    static: np.ndarray
    command: np.ndarray
    science: np.ndarray
    history: tuple = ()

    def zelda_phase(self):
        return self.static - self.command

    def science_phase(self):
        return self.static - self.command + self.science

    def curve(self, key):
        """One value per iteration, from the history: 'rms_measured' (ZELDA, in nm) or 'contrast' (the dark hole)."""
        return np.array([line[key] for line in self.history if key in line])


def bench_command():
    """The command of the bench SLM in closed loop: command_final of loop_direct_02, 04/09."""
    return np.load(config.DATA / 'bench_command.npy')


def initial_state(bench_command, scale=1.0):
    """The SLM flat in front of the aberration that the bench command cancelled.

    bench_command: the command of the bench in closed loop, on its 418 px
    (data/bench_command.npy, command_final of 04/09). At convergence,
    static − command ≈ 0: the aberration equals the command. Its tip/tilt is
    pointing, so it is removed. `scale` = 0.8 if one believes in the gain of the real SLM.
    """
    static = optics.remove_piston_tip_tilt(optics.from_bench(bench_command)) * scale
    zero = np.zeros_like(static)
    return State(static=static, command=zero, science=zero.copy())


def flat_state():
    """A SLM at zero, and no aberration known. Two uses:

    on the real bench, the starting point: nobody knows its aberration, `static` is not used;
    in the simulation, the perfect bench on which the EFC matrix is computed.
    """
    zero = np.zeros((config.N_PUP, config.N_PUP))
    return State(static=zero, command=zero.copy(), science=zero.copy())


def add_residual(state, rms_nm=4.0, channel='common', exponent=2.0, f_min=1.0, f_max=None, seed=0):
    """Adds a screen of `rms_nm` (PSD in f^−exponent) to the common path or to the science path only."""
    opd_map = optics.phase_screen(rms_nm, exponent, f_min, f_max, seed)
    if channel == 'common':
        return replace(state, static=state.static + opd_map)
    if channel == 'science':
        return replace(state, science=state.science + opd_map)
    raise ValueError("channel: 'common' or 'science'")


# ------------------------------------------------- one image, simulated or real
def is_real(bench):
    """True for the real bench (real_bench.RealBench), False for the simulated one (config.Bench)."""
    return not isinstance(bench, config.Bench)


def image(bench, state, command=None, noise=None):
    """The coronagraphic image for a command of the SLM, in contrast (N_FOCAL x N_FOCAL).

    command: in nm, on the pupil grid; None means the command of the state
    noise  : None, or a function image → noisy image (for example
             `lambda img: cameras.science(img, rng)`)
    Every focal-plane loop asks for its images here, and nowhere else.

    On the real bench the SLM takes the command and the camera gives the image. The exposure and
    the number of frames are those of the bench (bench.set_exposure, bench.n_average), and
    noise is not used.
    """
    if command is None:
        command = state.command
    if is_real(bench):
        return bench.image(command)                                  # the real bench: its SLM, its camera
    phase = state.static - command + state.science                   # the phase in front of the coronagraph
    img = coronagraph.image(phase, bench)
    return img if noise is None else noise(img)


def _warn_saturation(img, zone_):
    """Says so when pixels of the dark hole have no value (NaN) in an image of the real bench: they saturate."""
    saturated = int(np.sum(~np.isfinite(img[zone_])))
    if saturated > 0:
        print(f'Warning: {saturated} pixels of the dark hole saturate: they are left out.')


def _drop_saturated(measurement):
    """A saturated pixel has no value (NaN): it measures nothing, so it counts for zero in the measurement."""
    return np.where(np.isfinite(measurement), measurement, 0.0)


def _simulation_only(bench, name):
    """Stops if a function that needs the true field or the true phase is given the real bench."""
    if is_real(bench):
        raise RuntimeError(f'{name} only runs on the simulation: give it morisot.Bench().')


# ------------------------------------------------------------ the NCPA loop
def ncpa_compensation(bench, state, n_iter=config.NCPA_N_ITER, gain=config.NCPA_GAIN,
                      low_pass=config.NCPA_LOW_PASS, remove_tip_tilt=True, remove_focus=False, noise=None,
                      b_iterations=0, plot=False):
    """The ZELDA loop of the bench, `n_iter` iterations (MITHICstart, direct procedure, step 3).

        measured opd → piston/tip/tilt removed → Hann low-pass → command += gain·opd

    remove_focus: True also removes the defocus (Z4) from the reading: the loop does not correct it.
    noise: None, or a function image → noisy image (for example
    `lambda img: cameras.zelda(img, rng)`). b_iterations: readings of each image
    again, with the reference wave recomputed on the measured phase (0: the bench).
    plot: True saves the loop closure as a gif in results/ncpa_compensation.gif,
    a path saves it there; one frame per iteration, with the parameters written in the figure.
    It also draws the before/after summary (phase, ZELDA camera, science camera, mask
    offsets) and the convergence, saved next to it as .png and _convergence.png, left open.
    The history gets n_iter + 1 entries: entry k is the state after k corrections.

    On the real bench, the loop of mithic runs (bench.zelda_loop) with n_iter, gain and low_pass.
    It keeps the tip/tilt; the other arguments are not used.
    """
    if is_real(bench):
        return _real_ncpa_compensation(bench, state, n_iter, gain, low_pass)
    # preparation
    command = state.command  # start from the current command of the SLM
    history = list(state.history)  # copy the history into a list
    frames = []  # for the plots, used only when plot=True
    # the loop
    for iteration in range(n_iter + 1):
        phase = state.static - command  # in practice we usually start from phase = the static aberration
        img = zelda.image(phase, bench.zelda)
        if noise is not None:  # add the noise
            img = noise(img)
        measured = zelda.reconstruct(img, iterations=b_iterations)
        removed = (1, 2, 3) * remove_tip_tilt + (4,) * remove_focus
        if removed:
            measured = optics.remove_modes(measured, removed)
        history.append(dict(stage='ncpa', iteration=iteration, rms_true=optics.rms(phase),
                            rms_measured=optics.rms(measured)))
        if plot:
            frames.append((phase, img, measured, command))
        if iteration == n_iter:
            break
        command = command + gain * optics.low_pass(measured, low_pass)  # the new command
    if plot:
        parameters = (f"n_iter = {n_iter}   gain = {gain}   low_pass = {low_pass} c/p   "
                      f"remove_tip_tilt = {remove_tip_tilt}   remove_focus = {remove_focus}   noise = {'yes' if noise else 'no'}   "
                      f"b_iterations = {b_iterations}\n"
                      f"ZELDA: {bench.zelda}   FPM: {bench.fpm}   Lyot: {bench.lyot}")
        path = config.RESULTS / 'ncpa_compensation.gif' if plot is True else Path(plot)
        figures.gif_ncpa(frames, history[-(n_iter + 1):], parameters, path)
        figures.ncpa_summary(bench, state, replace(state, command=command), frames, history[-(n_iter + 1):],
                             parameters, path.with_suffix('.png'))
    return replace(state, command=command, history=tuple(history))


def _real_ncpa_compensation(bench, state, n_iter, gain, low_pass):
    """The ZELDA loop of the real bench, with the same history as the simulated one."""
    commands, opd_maps = bench.zelda_loop(state.command, n_iter, gain, low_pass)
    history = list(state.history)
    for iteration, measured in enumerate(opd_maps):
        history.append(dict(stage='ncpa', iteration=iteration, rms_true=np.nan,      # nobody knows the true rms
                            rms_measured=optics.rms(measured)))
        print(f'ncpa iteration {iteration}: {history[-1]["rms_measured"]:.1f} nm rms read by ZELDA')
    return replace(state, command=commands[-1], history=tuple(history))


# --------------------------------------------------------------------- EFC
def control_modes(r_in=config.R_IN, r_out=config.R_OUT, margin=config.MODE_MARGIN, in_memory=True):
    """The Fourier modes that put their speckles in the annulus, widened by `margin` c/p.

    in_memory=False: an optics.FourierModes, the same modes computed when needed (large dark holes).
    """
    # IWA = 3 λ/D
    # OWA: none in practice
    # the margin is there because a speckle is spread out: a speckle close to r_out
    # would not be fully corrected without it
    if not in_memory:
        return optics.FourierModes(r_in - margin, r_out + margin)
    modes, _ = optics.fourier_modes(r_in - margin, r_out + margin)
    return modes  # an array of modes


def _add(command, coefficients, modes):
    # take the current command of the SLM (for example the best flat) and add the Fourier modes
    # with their coefficients
    """The command plus Σ coefficients_k · mode_k."""
    if isinstance(modes, optics.FourierModes):                  # not in memory: added one by one
        return command + modes.combine(coefficients)
    return command + np.tensordot(coefficients, modes, axes=1)


def _field_measurement(field, zone_):
    """Takes E, a complex array, and returns the vector [Re E ; Im E] on the zone: what EFC cancels."""
    return np.concatenate([field[zone_].real, field[zone_].imag])

############################################# THE IMPORTANT MATRIX #########################################


def efc_jacobian(bench, state, modes, zone_, step_nm=2.0):
    """The Jacobian [Re ; Im] of the field in the zone, per mode added to the command.

    Central difference of ±step_nm: (2·n_zone, n_modes). Manet computes it
    exactly, by automatic differentiation.

    A plain interaction matrix between the space of the DM and the electric
    field in the focal plane
    # columns: the modes
    # rows: Re then Im of the field in each pixel of the zone

    # new compared with GHOST: the Jacobian can be estimated while simulating NCPA that ZELDA does not see

    Always computed on the simulation. For the real bench: efc_jacobian(Bench(), flat_state(), ...).
    """
    _simulation_only(bench, 'efc_jacobian')
    phase = state.science_phase()

    columns = []
    for mode in modes:
        ################## CAREFUL: IT IS THE FIELD, NOT THE IMAGE ################
        plus = coronagraph.field(phase - step_nm * mode, bench)      # command + step
        minus = coronagraph.field(phase + step_nm * mode, bench)
        columns.append(_field_measurement((plus - minus) / (2 * step_nm), zone_))  # the interaction matrix
    return np.stack(columns, axis=1)


################################################################################################################

# A short reminder.
# Why do we use pair-wise probing to get the EFC matrix or the iEFC matrix?
# EFC matrix: the link between the Fourier modes and the field in the focal plane (provided the
# field made by the probes is known)
#     it is a derivative of the field with respect to the modes
# iEFC matrix: the link between the commands applied by the SLM and the measured intensity
#     it is a second derivative of the intensity with respect to the probes and the modes
#     the intensity tells what amount to cancel -> equivalent to knowing the amplitude of the field
#     the probes on top tell in which direction to cancel -> the phase and amplitude of the field
#     are reconstructed

# Both rely on a measurement of an intensity difference.
# If we did as in AO, with a plain interaction matrix where a mode is applied and its response
# is looked at in the pupil plane,
# we would have no way to recover the electric field we want to cancel.
# So we use interference, with two waves: the field E and the field made by the probe.
# Then I(p) = |E + Ep|**2 = |E|**2 + |Ep|**2 + 2 Re(E* Ep), but we want only the cross term,
# not the intensity terms.
# Taking the difference with the same probe, negative, gives:
# I(+p) - I(-p) = 4 Re(E* Ep)

def reconstructor(matrix, alpha):
    # inverts G
    """Tikhonov relative to the mean eigenvalue: (GᵀG + α·tr(GᵀG)/n·I)⁻¹Gᵀ."""
    gtg = matrix.T @ matrix
    reg = alpha * np.trace(gtg) / gtg.shape[0]
    return np.linalg.solve(gtg + reg * np.eye(gtg.shape[0]), matrix.T)


################################### the loop that digs the dark hole ###################################
def _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, stage, plot=False, parameters=''):
    """The focal-plane loop shared by EFC and iEFC: Δa = −R·m(command).
    Returns the new state."""

    command = state.command  # we start from the best flat of the SLM
    history = list(state.history)
    frames = []
    for iteration in range(n_iter + 1):
        img = image(bench, state, command)  # what the science camera sees
        if iteration == 0:
            _warn_saturation(img, zone_)  # the dark hole keeps its shape: saturated pixels are only reported
        history.append(dict(stage=stage, iteration=iteration, contrast=coronagraph.contrast(img, zone_)))  # and record it in the history
        if is_real(bench):
            print(f'{stage} iteration {iteration}: contrast {history[-1]["contrast"]:.2e}')  # one line per iteration
        if plot:  # keep what the GIF needs; the phase of the real bench is unknown: its command instead
            shown = command if is_real(bench) else state.static - command + state.science
            frames.append((img, shown, command - state.command))
        if iteration == n_iter:
            break
        ######################################## THE COMMAND #####################################################
        measurement = _drop_saturated(measure(command))
        command = _add(command, -gain * (inverse @ measurement), modes)  # reminder: _add turns the coefficients into a SLM command
        ##########################################################################################################
    if plot:
        if is_real(bench):
            setting = f"real bench   {bench.exposure_ms} ms x {bench.n_average} frames"
        else:
            setting = f"ZELDA: {bench.zelda}   FPM: {bench.fpm}   Lyot: {bench.lyot}"
        parameters = (f"{stage.upper()}   n_iter = {n_iter}   gain = {gain}   {parameters}   "
                      f"{len(modes)} modes\n{setting}")
        path = config.RESULTS / f'dig_{stage}.gif' if plot is True else plot
        figures.gif_dark_hole(frames, history[-(n_iter + 1):], zone_, parameters, path,
                              'command of the SLM' if is_real(bench) else 'phase seen by the coronagraph')
    return replace(state, command=command, history=tuple(history))


def ideal_efc(bench, state, matrix, modes, zone_, alpha=1e-2, gain=config.EFC_GAIN, n_iter=10, plot=False):
    """Ideal EFC: the true complex field in the zone, read in the simulation, and the Jacobian.

    No bench measures this field: it is the limit of EFC, without estimation error.
    `real_efc` estimates it by pair-wise probing, as on the bench.
    plot: True saves the iterations as a gif in results/dig_efc.gif, a path saves it there.
    """
    _simulation_only(bench, 'ideal_efc')
    inverse = reconstructor(matrix, alpha)

    def measure(command):
        return _field_measurement(coronagraph.field(state.static - command + state.science, bench), zone_)
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'efc',
                plot, f"alpha = {alpha}")


# -------------------------------------------------------------------- iEFC

def probes(r_in=config.R_IN, r_out=config.R_OUT, side=+1, rms_nm=2.0, axis='x'):
    """Two probes sinc·sinc·cos and sinc·sinc·sin that light up the half annulus.

    Axel Potier, in his thesis, uses probes that are simply push-pulls of central actuators:
    the Fourier transform of a Dirac, a constant.
    With a SLM there are many more actuators, so a sinc seems better suited to me: smoother.

    sinc(w·x) has a slit of w λ/D as its transform; the carrier puts it in the
    middle of the half annulus. Each probe is `rms_nm` on the pupil.
    axis: 'x', the carrier along x (the probes light up ±u), or 'y', the same two probes
    turned a quarter turn, x and y swapped (they light up ±v).
    """
    if axis not in ('x', 'y'):
        raise ValueError("axis: 'x' or 'y'")
    x, y = optics.coordinates()
    pup = optics.pupil()
    center = (r_in + r_out) / 2.0
    envelope = np.sinc((r_out - r_in + 2) * x) * np.sinc((2 * r_out + 2) * y)
    outputs = []
    for carrier in (np.cos, np.sin):
        opd_map = envelope * carrier(2 * np.pi * side * center * x) * pup
        outputs.append(opd_map * rms_nm / opd_map[pup > 0].std())
    outputs = np.array(outputs)
    return outputs if axis == 'x' else outputs.transpose(0, 2, 1)


def random_probes(r_in, r_out, rms_nm=10.0, seed=0, n=config.N_PUP):
    """Two probes that light up the whole annulus r_in ≤ r < r_out λ/D evenly, for large dark holes.

    A sinc probe of a large zone is a narrow peak at the centre of the pupil, tens of times its
    rms: far from linear. These are spread over the pupil: every frequency of the annulus with
    the same amplitude and a random phase φ, cos(2π f·x + φ) for the first probe and
    sin(2π f·x + φ) for the second, so that in each pixel the two are in quadrature, like the
    cos and sin carriers of `probes`. Each is rms_nm on the pupil, zero mean.
    """
    pup = optics.pupil(n)
    inside = pup > 0
    rng = np.random.default_rng(seed)
    # 1. the spectrum: 1 and a random phase at each integer frequency of the annulus, on the half plane fy > 0
    spectrum = np.zeros((n, n), complex)
    bound = int(np.ceil(r_out))
    for fx in range(-bound, bound + 1):
        for fy in range(0, bound + 1):
            if fy == 0 and fx <= 0:                             # (fx, fy) and (−fx, −fy) light up the same two points
                continue
            if not r_in <= np.hypot(fx, fy) < r_out:
                continue
            spectrum[fy % n, fx % n] = np.exp(2j * np.pi * rng.random())
    # 2. back in the pupil: the real part is the first probe, the imaginary part the second
    both = np.fft.ifft2(spectrum)
    outputs = []
    for opd_map in (both.real, both.imag):
        opd_map = opd_map - opd_map[inside].mean()
        outputs.append(opd_map / opd_map[inside].std() * rms_nm * pup)
    return np.array(outputs)


def full_probes(r_in=1.0, r_out=9.0, rms_nm=4.0):
    """The four probes of the bench session of 20/11/2026 (file probes_full_10ld_4nm.npy).

    The pair along x, then the same pair along y. With r_in = 1 the two rectangles of a pair
    touch on the axis: each pair lights up the square of ±(r_out + 1) λ/D, except the thin
    band where its sine probe vanishes (u = 0 for the pair along x, v = 0 for the other one);
    the other pair sees that band. Returns (4, N_PUP, N_PUP), in nm.
    """
    return np.concatenate([probes(r_in, r_out, +1, rms_nm, 'x'), probes(r_in, r_out, +1, rms_nm, 'y')])

############################### The subtle part ######################################################


def _iefc_measurement(bench, state, command, probes_, zone_):
    """[I(c + s_p) − I(c − s_p)] on the zone, for each probe: nothing but images."""
    differences = []
    for probe in probes_:
        plus = image(bench, state, command + probe)
        minus = image(bench, state, command - probe)
        differences.append(plus[zone_] - minus[zone_])  # what this probe sees, on the zone
    return np.concatenate(differences)


def iefc_matrix(bench, state, modes, zone_, probes_, step_nm=2.0):
    """The iEFC matrix, measured with images: four exposures per mode and per probe."""
    if is_real(bench):
        _warn_saturation(image(bench, state), zone_)
    columns = []
    for k, mode in enumerate(modes):
        if is_real(bench) and k % 10 == 0:
            print(f'iEFC matrix: mode {k} of {len(modes)}')  # on the bench the matrix takes minutes
        plus = _iefc_measurement(bench, state, state.command + step_nm * mode, probes_, zone_)
        minus = _iefc_measurement(bench, state, state.command - step_nm * mode, probes_, zone_)
        columns.append(_drop_saturated(plus - minus) / (2 * step_nm))
    return np.stack(columns, axis=1)

######################################################################################################


def dig_iefc(bench, state, matrix, modes, zone_, probes_, alpha=1e-2, gain=config.EFC_GAIN,
             n_iter=10, plot=False):
    """iEFC: the same loop, measured with probes instead of the field of the model.

    plot: True saves the iterations as a gif in results/dig_iefc.gif, a path saves it there.
    """
    inverse = reconstructor(matrix, alpha)

    def measure(command):
        return _iefc_measurement(bench, state, command, probes_, zone_)
    probe_rms = optics.rms(probes_[0])
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'iefc',
                plot, f"alpha = {alpha}   {len(probes_)} probes of {probe_rms:.1f} nm rms")


# ------------------------------------------------ realistic EFC: pair-wise probing
def central_probes(side_px=16, amplitude_nm=50.0, shift_px=12):
    """Three push-pull probes: a square of SLM pixels pushed by `amplitude_nm`, at the centre,
    then shifted by `shift_px` in x, then in y (grid of Morisot; 1 px = N_BENCH/N_PUP SLM px).

    A square of c px lights the focus up to N_PUP/c λ/D: 16 px cover the whole dark hole,
    with a contrast of about 1e-5 at 50 nm. A single pixel gives only 2e-10, invisible.
    Shifting the probe turns the phase of its field by 2π(u·dx + v·dy): with only two
    probes, one line of the dark hole has no diversity, hence the third one.
    """
    n = config.N_PUP
    start = n // 2 - side_px // 2
    outputs = []
    for dx, dy in ((0, 0), (shift_px, 0), (0, shift_px)):
        opd_map = np.zeros((n, n))
        opd_map[start + dy:start + dy + side_px, start + dx:start + dx + side_px] = amplitude_nm
        outputs.append(opd_map * optics.pupil())
    return np.array(outputs)


def estimate_field_pwp(bench, state, command, probes_, zone_, model_bench=config.Bench(), noise=None,
                       reg_pwp=1e-2, model_static=None):
    """The complex field in the zone, estimated by pair-wise probing (Give'on et al. 2011).

    For each probe s, two images with the command ± s: I(c + s) − I(c − s) = 4·Re(E*·ΔE_s),
    where ΔE_s, the field created by the probe, comes from the model. With at least two
    probes, each pixel gives Re E and Im E by least squares.

    The model is the one we would have on the bench: it does not know the aberrations and
    assumes a flat beam (the command compensates them), and its masks are at `model_bench`
    (nominal by default), not necessarily where they really are (`bench`).
    noise: None, or a function image → noisy image (for example
    `lambda img: cameras.science(img, rng)`), applied to each exposure.
    reg_pwp: the regularisation per pixel, relative to the median energy of the probes.
    model_static: without the ZELDA loop, the static aberration to give to the model, in nm
    (`initial_state(command found by ZELDA).static`). None: the model assumes a flat beam.
    probes_: `central_probes()` (push-pull at the centre of the SLM) or `probes()`.
    Returns (n_zone,) complex.
    """
    # the measurements: the image differences on the bench (the phase is not used)
    differences = []
    for s in probes_:
        plus = image(bench, state, command + s, noise)
        minus = image(bench, state, command - s, noise)
        differences.append(plus[zone_] - minus[zone_])
    differences = np.stack(differences, axis=1)                          # (n_zone, n_probes)
    # The fields of the probes, computed with coronagraph.field and not coronagraph.image!
    # This is the second use of this simulator: knowing the field of each probe,
    # in order to isolate the field E
    model = np.zeros_like(command)                                       # a flat beam: ZELDA has corrected it
    if model_static is not None:
        model = model_static - command                                   # the aberration that the model knows
    probe_fields = np.stack([(coronagraph.field(model - s, model_bench)
                              - coronagraph.field(model + s, model_bench))[zone_] / 2
                             for s in probes_], axis=1)                  # (n_zone, n_probes)
    a = np.stack([probe_fields.real, probe_fields.imag], axis=-1)       # (n_zone, n_probes, 2)
    ata = np.einsum('kpi,kpj->kij', a, a)
    atb = np.einsum('kpi,kp->ki', a, differences / 4)
    # where a probe vanishes (a zero of the sinc) the system is singular: it is regularised,
    # which brings the estimate back towards 0 in these pixels instead of letting it blow up
    reg = reg_pwp * np.median(np.trace(ata, axis1=1, axis2=2)) / 2
    re_im = np.linalg.solve(ata + reg * np.eye(2), atb[..., None])[..., 0]
    return re_im[:, 0] + 1j * re_im[:, 1]


def real_efc(bench, state, matrix, modes, zone_, probes_, model_bench=config.Bench(), alpha=1e-2,
             gain=config.EFC_GAIN, n_iter=10, noise=None, plot=False, model_static=None, inverse=None):
    """EFC as on the bench: the field estimated by pair-wise probing, the Jacobian of the model.

    matrix: the Jacobian, to compute on the model (for example `efc_jacobian(model_bench, model_state, ...)`).
    probes_: the pair-wise probing probes, for example `central_probes()`.
    model_bench: where the model believes the masks are (nominal by default); bench: where they are.
    Each iteration costs 2 exposures per probe. Compare with `ideal_efc` (the true field) and with
    `dig_iefc` (no model).
    model_static: see `estimate_field_pwp`; the Jacobian must then be computed around the same static.
    plot: True saves the iterations as a gif in results/dig_real_efc.gif, a path saves it there.
    inverse: `reconstructor(matrix, alpha)` already computed, for example on another computer;
    matrix and alpha are then not used (matrix can be None).
    """
    if inverse is None:
        inverse = reconstructor(matrix, alpha)

    def measure(command):
        field = estimate_field_pwp(bench, state, command, probes_, zone_, model_bench, noise, model_static=model_static)
        return np.concatenate([field.real, field.imag])
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'real_efc', plot,
                f"alpha = {alpha}   pair-wise probing: {len(probes_)} probes   "
                f"noise = {'yes' if noise else 'no'}")


# ------------------------------------ coherent and incoherent light, pixel by pixel
@dataclass(frozen=True)
class CoherentLight:
    """One image split pixel by pixel: maps on the grid of the images, NaN where nothing is estimated.

    E_real, E_imag: the coherent field, in √contrast
    coherent      : |E|², in contrast
    incoherent    : total − |E|², in contrast
    """
    E_real: np.ndarray
    E_imag: np.ndarray
    coherent: np.ndarray
    incoherent: np.ndarray


def coherent_light(bench, state, roi=(-10.0, 10.0, -10.0, 10.0), probes_=None, model_bench=config.Bench(),
                   noise=None, min_probe=0.1, model_static=None):
    """The image of the current state, split into coherent and incoherent light, pixel by pixel.

    Pair-wise probing (`estimate_field_pwp`) gives E in each pixel of the roi;
    then coherent = |E|² and incoherent = total − |E|².

    roi      : (u_min, u_max, v_min, v_max) in λ/D, or a boolean mask such as `coronagraph.zone()`
    probes_  : by default `full_probes(rms_nm=2)`, four probes: 9 images in all. They are small, because a
               strong probe adds a field of its own (its second order); smaller, they are lost in the noise
    min_probe: a pixel is kept if two probes light it in different directions, and by more than
               `min_probe` times the median probe. Elsewhere the four maps are NaN, as where the
               camera saturates
    model_static: see `estimate_field_pwp`

    "Incoherent" is what the probes do not explain: light that does not interfere with the star,
    but also speckles that move during the images, and the error of the estimate.
    Returns a CoherentLight.
    """
    # 1. the pixels where the light is split
    u, v = coronagraph.focal_coordinates()                    # λ/D, for every pixel of the image
    if np.ndim(roi) == 2:                                     # the roi is already a mask
        zone_ = np.asarray(roi, dtype=bool)
    else:                                                     # the roi is four numbers
        u_min, u_max, v_min, v_max = roi
        zone_ = (u >= u_min) & (u <= u_max) & (v >= v_min) & (v <= v_max)
    if probes_ is None:
        probes_ = full_probes(rms_nm=2)

    # 2. the image without probe
    total = image(bench, state, noise=noise)[zone_]

    # 3. the coherent field, by pair-wise probing
    field = estimate_field_pwp(bench, state, state.command, probes_, zone_, model_bench, noise, reg_pwp=1e-6,
                               model_static=model_static)

    # 4. the light that interferes with the probes, and the rest
    coherent = field.real ** 2 + field.imag ** 2              # |E|²
    incoherent = total - coherent

    # 5. the pixels we can trust: two probes at least must light them, in different directions
    model = np.zeros_like(state.command) if model_static is None else model_static - state.command
    probe_fields = []
    for s in probes_:                                         # the field of each probe, from the model
        probe_fields.append((coronagraph.field(model - s, model_bench) - coronagraph.field(model + s, model_bench))[zone_] / 2)
    best = np.zeros(len(total))                               # the best pair of probes found so far, in each pixel
    for i in range(len(probe_fields)):
        for j in range(i + 1, len(probe_fields)):
            first, second = probe_fields[i], probe_fields[j]
            area = np.abs(np.imag(np.conj(first) * second))   # |first| |second| sin(angle between them)
            stronger = np.maximum(np.abs(first), np.abs(second))
            best = np.maximum(best, area / np.maximum(stronger, 1e-30))      # the weaker one × sin(angle)
    keep = best >= min_probe * np.median(np.abs(probe_fields))

    # 6. the four maps
    def to_map(values):                                       # one value per pixel of the roi -> an image
        image_map = np.full(zone_.shape, np.nan)
        image_map[zone_] = np.where(keep, values, np.nan)
        return image_map
    return CoherentLight(to_map(field.real), to_map(field.imag), to_map(coherent), to_map(incoherent))


def long_exposure(bench, state, sources, n_frames, zone_, seed=0, iefc=None, gain=0.5, transient_frames=50):
    """Plays aberrations that evolve frame by frame and integrates the coronagraphic image.

    sources: a list of objects with `new_screen(seed)`, `next_screen()` and
    `channel` ('common' or 'science'): `quasi_static.QuasiStatic`,
    `dynamic.Dynamic`. Source i is drawn with the seed `seed + i`. They add to
    `state.static` (common) or to `state.science` (science).

    iefc: None to leave the dark hole frozen; otherwise (matrix, modes, probes,
    alpha): iEFC runs continuously, one image per frame. It applies the probes
    one by one (−s₁, +s₁, −s₂, +s₂, each on the current frame, so on
    aberrations that have moved), then corrects; the correction applies from
    the next frame. The matrix is the one measured without the sources.

    The contrast of each frame is that of the image without probe: what the
    dark hole is worth at that instant (on the bench it would cost one more
    frame). The long exposure averages these images after `transient_frames`.
    Returns a dictionary: frame, instantaneous contrasts, long-exposure
    contrast, mean image, rms of each source (over the frames) and of each
    source at each frame.
    """
    _simulation_only(bench, 'long_exposure')
    command = state.command
    if iefc is not None:
        matrix, modes, probes_, alpha = iefc
        inverse = reconstructor(matrix, alpha)
        exposures = []
    total, n_images, contrasts = None, 0, []
    rms_sources = np.zeros((len(sources), n_frames))
    for frame in range(n_frames):
        common, science = state.static, state.science
        for i, source in enumerate(sources):
            screen = source.new_screen(seed + i) if frame == 0 else source.next_screen()
            rms_sources[i, frame] = optics.rms(screen)
            if source.channel == 'common':
                common = common + screen
            else:
                science = science + screen
        phase = common - command + science
        image = coronagraph.image(phase, bench)
        contrasts.append(coronagraph.contrast(image, zone_))
        if frame >= transient_frames:
            total = image.copy() if total is None else total + image
            n_images += 1
        if iefc is not None:
            probe_index, sign = divmod(len(exposures), 2)
            probe = probes_[probe_index]
            exposures.append(coronagraph.image(phase - probe if sign == 0 else phase + probe, bench)[zone_])
            if len(exposures) == 2 * len(probes_):
                measurement = np.concatenate([exposures[2 * p] - exposures[2 * p + 1] for p in range(len(probes_))])
                command = command + gain * np.tensordot(-(inverse @ measurement), modes, axes=1)
                exposures = []
    if n_images == 0:
        raise ValueError('n_frames must be larger than transient_frames')
    mean_image = total / n_images
    return {'frame': np.arange(n_frames),
            'contrasts': np.array(contrasts),
            'long_exposure_contrast': coronagraph.contrast(mean_image, zone_),
            'mean_image': mean_image,
            'rms_sources': np.sqrt(np.mean(np.square(rms_sources), axis=1)),
            'rms_sources_per_frame': rms_sources}
