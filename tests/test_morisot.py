# -*- coding: utf-8 -*-
"""
Morisot's tests: each calculation redone a second, independent way.

    python -m pytest
"""
import numpy as np
import pytest

from morisot import config, control, coronagraph, optics, zelda


def _screen(rms_nm, **kw):
    return optics.phase_screen(rms_nm, **kw)


# ------------------------------------------------------------------- config.ini
def test_config_ini_gives_the_bench_values():
    """config.ini gives the numbers of the bench, integers as integers."""
    assert config.LAMBDA_F_UM == pytest.approx(60.363)
    assert (config.N_PUP, config.N_BENCH, config.N_FOCAL, config.MASK_PX) == (418, 418, 333, 128)
    assert isinstance(config.N_PUP, int) and isinstance(config.NCPA_GAIN, float)
    assert config.SCIENCE_READ_E == 4.93 * 0.792
    assert config.DATA.joinpath('bench_command.npy').exists()


def test_another_config_file_with_morisot_config(tmp_path):
    """MORISOT_CONFIG points Morisot to another file, read at import."""
    import os
    import subprocess
    import sys
    text = config.CONFIG_FILE.read_text(encoding='utf-8').replace('wavelength_m = 670.7e-9',
                                                                  'wavelength_m = 633e-9')
    other = tmp_path / 'other.ini'
    other.write_text(text, encoding='utf-8')
    out = subprocess.run([sys.executable, '-c', 'from morisot import config; print(config.LAMBDA)'],
                         env={**os.environ, 'MORISOT_CONFIG': str(other)},
                         capture_output=True, text=True, check=True)
    assert float(out.stdout) == 633e-9


# ------------------------------------------------------------------- optics
def test_mft_equals_fft():
    """The PSF from the MFT equals that of a zero-padded FFT, over the common window."""
    n, q, m = 64, 4, 41
    field = optics.pupil(n) * np.exp(1j * optics.phase_rad(optics.phase_screen(20.0, n=n)))
    by_mft = np.abs(optics.to_focal(field, optics.mft_matrix(n, m, 1.0 / q))) ** 2
    padded = np.zeros((n * q, n * q), complex)
    padded[:n, :n] = field
    by_fft = np.abs(np.fft.fftshift(np.fft.fft2(padded))) ** 2 / n ** 4
    center, half = n * q // 2, (m - 1) // 2
    by_fft = by_fft[center - half:center + half + 1, center - half:center + half + 1]
    assert np.max(np.abs(by_mft - by_fft)) < 1e-12 * by_mft.max()


def test_offset_conversions():
    """1 µm in x gives 2.78 nm rms of tip; 1 mm in z gives 4.45 nm rms of defocus (F/90)."""
    inside = optics.pupil() > 0
    tip = optics.tilt_nm(1.0 / config.LAMBDA_F_UM, 0.0)
    defocus = optics.defocus_nm(1.0)
    assert np.std(tip[inside]) == pytest.approx(2.778, rel=2e-3)
    assert np.std(defocus[inside]) == pytest.approx(4.454, rel=2e-3)


def test_zernike_equals_pyzelda_and_projects():
    """The Noll Zernikes are those of pyzelda; project recovers the coefficients put in."""
    from pyzelda.utils import zernike as zp
    inside = optics.pupil() > 0
    x, y = optics.coordinates()
    for j in range(1, 23):
        assert optics.noll_to_nm(j) == tuple(zp.noll_indices(j))
        reference = zp.zernike(*zp.noll_indices(j), rho=2 * np.hypot(x, y), theta=np.arctan2(y, x), outside=0.0)
        assert np.max(np.abs(optics.zernike(j)[inside] - reference[inside])) < 1e-9
    opd_map = 5 * optics.zernike(2) + 30 * optics.zernike(4) - 12 * optics.zernike(6) + optics.phase_screen(3.0)
    assert optics.project(opd_map, [2, 4, 6]) == pytest.approx([5, 30, -12], abs=1.0)
    assert optics.project(optics.remove_modes(opd_map, [4]), [4])[0] == pytest.approx(0, abs=1e-9)


def test_low_pass_has_hann_gain():
    """A cosine at 30 c/p comes out attenuated by 0.5·(1 + cos(π·30/75)) = 0.655."""
    x, _ = optics.coordinates()
    opd_map = np.cos(2 * np.pi * 30 * x) * optics.pupil()
    filtered_map = optics.low_pass(opd_map, 75)
    z = optics.zone()
    gain = np.sum(filtered_map[z] * opd_map[z]) / np.sum(opd_map[z] ** 2)
    assert gain == pytest.approx(0.5 * (1 + np.cos(np.pi * 30 / 75)), rel=0.02)


# -------------------------------------------------------------------- ZELDA
def test_phase_shift_equals_pyzelda():
    """The mask phase shift is the one pyzelda computes for MITHIC.ini."""
    from pyzelda.zelda import Sensor
    sensor = Sensor('MITHIC')
    assert zelda.PHASE_SHIFT == pytest.approx(sensor.mask_phase_shift(config.LAMBDA), rel=1e-10)


def test_zelda_image_close_to_pyzelda():
    """The same phase gives the same image as `pyzelda.ztools.propagate_opd_map`.

    pyzelda centres its forward FT between four pixels and its inverse on one pixel;
    Morisot centres both between four. Hence a deviation of about one part per thousand.
    """
    from pyzelda import ztools
    phase = _screen(10.0)
    pup = optics.pupil()
    reference = ztools.propagate_opd_map(phase * 1e-9, config.ZELDA_DIAMETER_M, config.ZELDA_DEPTH_M,
                                         'fused_silica', config.F_RATIO, config.N_PUP, pup, config.LAMBDA)
    deviation = np.abs(zelda.image(phase) - reference * pup)[optics.zone()]
    assert deviation.max() < 1e-2
    assert np.mean(deviation) < 2e-3


def test_zelda_reads_zero_on_flat():
    assert np.max(np.abs(zelda.read(np.zeros((config.N_PUP, config.N_PUP))))) < 1e-6


def test_zelda_recovers_small_phase():
    """At 2 nm rms above 4 c/p, the second-order formula returns the phase to within 5 %."""
    phase = _screen(2.0, f_min=4.0)
    measured = zelda.read(phase)
    z = optics.zone()
    assert np.std((measured - phase)[z]) < 0.05 * np.std(phase[z])


def test_offset_zelda_mask_equals_moved_mask():
    """Offsetting ZELDA through the equivalent phase is the same as moving the mask itself."""
    s_ld = 0.1
    phase = _screen(5.0)
    step = zelda.DIAMETER_LD / config.MASK_PX
    n_block = config.MASK_PX + 2 + 2 * int(np.ceil(s_ld / step)) + 2
    matrix = optics.mft_matrix(config.N_PUP, n_block, step)
    mask = optics.disk(n_block, config.MASK_PX, center_x=s_ld / step)
    pup = optics.pupil()
    field = pup * np.exp(1j * optics.phase_rad(phase))
    out = field - (1 - np.exp(1j * zelda.PHASE_SHIFT)) * optics.to_pupil(
        mask * optics.to_focal(field, matrix), matrix, step)
    moved = np.abs(out) ** 2 * pup
    shifted = zelda.image(phase, config.Offset(dx_um=s_ld * config.LAMBDA_F_UM))
    assert np.max(np.abs(shifted - moved)) < 1e-3


# -------------------------------------------------------------- coronagraph
def test_psf_is_one_at_center():
    assert coronagraph.psf(np.zeros((config.N_PUP, config.N_PUP))).max() == pytest.approx(1.0, rel=1e-12)


def test_offset_focal_mask_equals_moved_mask():
    """Same check for the focal plane mask: phase upstream and its opposite downstream."""
    s_ld = 0.2
    phase = _screen(5.0)
    step = config.FPM_DIAM_LD / config.MASK_PX
    n_block = config.MASK_PX + 2 + 2 * int(np.ceil(s_ld / step)) + 2
    matrix = optics.mft_matrix(config.N_PUP, n_block, step)
    mask = optics.disk(n_block, config.MASK_PX, center_x=s_ld / step)
    field = optics.pupil() * np.exp(1j * optics.phase_rad(phase))
    lyot_field = field - optics.to_pupil(mask * optics.to_focal(field, matrix), matrix, step)
    to_image = optics.mft_matrix(config.N_PUP, config.N_FOCAL, 1.0 / config.Q)
    moved = optics.to_focal(lyot_field * coronagraph.lyot(), to_image) / np.sqrt(coronagraph.peak())
    shifted = coronagraph.field(phase, config.Bench(fpm=config.Offset(dx_um=s_ld * config.LAMBDA_F_UM)))
    assert np.max(np.abs(shifted - moved)) < 1e-3 * np.max(np.abs(moved))


# ------------------------------------------------------------------ control
def test_modes_not_in_memory_are_the_same():
    """The modes computed when needed are those of the array, in the same order, and add up the same way."""
    stored = control.control_modes(r_in=3, r_out=5)
    computed = control.control_modes(r_in=3, r_out=5, in_memory=False)
    assert len(computed) == len(stored)
    assert all(np.array_equal(a, b) for a, b in zip(computed, stored))
    coefficients = np.random.default_rng(0).normal(size=len(stored))
    command = np.zeros((config.N_PUP,) * 2)
    assert np.allclose(control._add(command, coefficients, computed), control._add(command, coefficients, stored),
                       atol=1e-12)


def test_real_efc_with_an_inverse_made_before_is_the_same():
    """Giving real_efc the inverse computed before (on another computer) changes nothing."""
    bench, zone = config.Bench(), coronagraph.zone()
    state = control.State(static=_screen(4.0), command=np.zeros((config.N_PUP,) * 2), science=np.zeros((config.N_PUP,) * 2))
    modes = control.control_modes()
    probes_ = control.probes(rms_nm=5)
    matrix = control.efc_jacobian(bench, control.flat_state(), modes, zone)
    one = control.real_efc(bench, state, matrix, modes, zone, probes_, n_iter=2)
    other = control.real_efc(bench, state, None, modes, zone, probes_, n_iter=2, inverse=control.reconstructor(matrix, 1e-2))
    assert np.array_equal(one.command, other.command)


def test_random_probes_light_up_the_annulus_in_quadrature():
    """Each probe is rms_nm; its light falls in the annulus, not outside; in each pixel the two are nearly in quadrature."""
    probes_ = control.random_probes(3, 12, rms_nm=5)
    inside_pupil = optics.pupil() > 0
    assert np.allclose([probe[inside_pupil].std() for probe in probes_], 5)
    u, v = coronagraph.focal_coordinates()
    r = np.hypot(u, v)
    annulus, beyond = (r > 4) & (r < 11), r > 13.5
    fields = [coronagraph.field(probe) - coronagraph.field(-probe) for probe in probes_]     # twice the field of each probe
    for field in fields:
        assert np.mean(np.abs(field[annulus]) ** 2) > 30 * np.mean(np.abs(field[beyond]) ** 2)
    first, second = fields[0][annulus], fields[1][annulus]
    cosine = np.abs(np.real(first * np.conj(second))) / (np.abs(first) * np.abs(second))
    assert np.median(cosine) < 0.4


@pytest.mark.parametrize('step_nm, tolerance', [(2.0, 1e-3), (0.2, 1e-5)])
def test_jacobian_equals_exact_derivative(step_nm, tolerance):
    """The centred difference returns the exact derivative of the field, with an error in step².

    The field is linear in E = P·e^{iφ}: its derivative with respect to the
    coefficient of a mode added to the command is propagate(−i·k·mode·E).
    At ±2 nm the relative error is 6e-4; it is a hundred times smaller at ±0.2 nm.
    """
    bench = config.Bench()
    state = control.State(static=_screen(4.0), command=np.zeros((config.N_PUP,) * 2),
                         science=np.zeros((config.N_PUP,) * 2))
    z = coronagraph.zone()
    modes = control.control_modes()[::40]
    matrix = control.efc_jacobian(bench, state, modes, z, step_nm=step_nm)
    field = optics.pupil() * np.exp(1j * optics.phase_rad(state.science_phase()))
    k = 2 * np.pi * 1e-9 / config.LAMBDA
    for column, mode in enumerate(modes):
        exact = coronagraph.propagate(-1j * k * mode * field, bench)[z]
        exact = np.concatenate([exact.real, exact.imag])
        assert np.max(np.abs(matrix[:, column] - exact)) < tolerance * np.max(np.abs(exact))


def test_ncpa_flattens_low_frequency_aberration():
    """20 nm rms below 20 c/p: the bench loop brings it below 0.1 nm in 15 iterations."""
    zero = np.zeros((config.N_PUP,) * 2)
    state = control.State(static=_screen(20.0, f_max=20.0), command=zero, science=zero.copy())
    state = control.ncpa_compensation(config.Bench(), state)
    assert state.history[-1]['rms_true'] < 0.1


def test_coherent_light_of_the_twin():
    """The twin has only coherent light: |E|² is the image, and the rest is close to zero."""
    state = control.add_residual(control.flat_state(), 4, channel='science')
    zone = coronagraph.zone()
    light = control.coherent_light(config.Bench(), state)
    total = control.image(config.Bench(), state)
    assert np.mean(np.isfinite(light.coherent[zone])) > 0.95
    assert np.nanmean(light.coherent[zone]) == pytest.approx(total[zone].mean(), rel=0.02)
    assert abs(np.nanmean(light.incoherent[zone])) < 0.02 * total[zone].mean()


def test_efc_from_the_static_when_the_model_knows_it():
    """Without the ZELDA loop, EFC digs if its matrix and its probes are computed around the static."""
    bench, zone, modes = config.Bench(), coronagraph.zone(), control.control_modes()
    first = control.initial_state(control.bench_command())
    matrix = control.efc_jacobian(bench, first, modes, zone)
    dug = control.real_efc(bench, first, matrix, modes, zone, control.probes(rms_nm=2), gain=0.5, n_iter=5,
                           model_static=first.static)
    contrasts = [line['contrast'] for line in dug.history if 'contrast' in line]
    assert contrasts[-1] < 0.05 * contrasts[0]


def test_full_probes_see_the_whole_square():
    """The four probes of the bench are the pair along x and the same pair along y (x and y swapped).

    A pixel is seen by a pair when both probes are above 30 % of their median and not parallel
    (|sin| of their angle above 0.5). Each pair misses a band, where its sine probe vanishes;
    together they see almost all of the square of ±10 λ/D outside the focal mask.
    """
    four = control.full_probes()
    pair = control.probes(1, 9, rms_nm=4)
    assert np.array_equal(four[:2], pair) and np.array_equal(four[2:], pair.transpose(0, 2, 1))
    assert all(m[optics.pupil() > 0].std() == pytest.approx(4.0) for m in four)
    zero = np.zeros((config.N_PUP,) * 2)
    fields = [(coronagraph.field(zero - p) - coronagraph.field(zero + p)) / 2 for p in four]
    power = [np.abs(f) ** 2 for f in fields]
    u, v = coronagraph.focal_coordinates()
    square = (np.abs(u) < 10) & (np.abs(v) < 10) & (np.hypot(u, v) > 2.7)
    reference = np.median(power[0][square & (np.abs(u) > 2)])

    def seen(a, b):
        strong = (power[a] > 0.3 * reference) & (power[b] > 0.3 * reference)
        return strong & (np.abs(np.sin(np.angle(fields[a] / fields[b]))) > 0.5)
    pair_x, pair_y = seen(0, 1), seen(2, 3)
    assert pair_x[square].mean() < 0.98 and pair_y[square].mean() < 0.98
    assert (pair_x | pair_y)[square].mean() > 0.99


# --------------------------------------------------------------- quasi-static and dynamic NCPAs
def test_zelda_target_leads_back_to_the_dark_hole():
    """The ZELDA loop closed around the reading taken after EFC finds the command of EFC again.

    The science path has 2 nm rms that ZELDA does not see: EFC corrects them, the target keeps
    this correction, and the loop with the interaction matrix needs no science camera.
    """
    from morisot import zelda_target
    result = zelda_target.process(science_rms=2.0, n_efc=8, n_target=4)
    contrast = result['contrast']
    assert contrast['dug'] < contrast['flat'] / 8                           # EFC digs
    assert contrast['back'] == pytest.approx(contrast['dug'], rel=0.02)    # ZELDA alone comes back to it
    assert optics.rms(result['back'].command - result['dug'].command) < 0.05          # nm rms
    errors = [entry['rms_error'] for entry in result['back'].history if entry['stage'] == 'target']
    assert errors[0] == pytest.approx(optics.rms(result['target'] - zelda.read(result['flat'].zelda_phase())))
    assert errors[-1] < errors[0] / 100
    # a column of the interaction matrix is close to minus its mode: the SLM applies the opposite
    pixels = zelda_target.measurement_pixels()
    column, mode = result['matrix'][:, 0], result['modes'][0][pixels]
    assert np.corrcoef(column, -mode)[0, 1] > 0.95
    # the direct loop of the bench (no interaction matrix) reaches the same dark hole
    direct = zelda_target.loop_to_target(config.Bench(), result['flat'], result['target'], n_iter=6,
                                         zone_=result['zone'])
    contrasts = [entry['contrast'] for entry in direct.history if entry['stage'] == 'target']
    assert contrasts[0] == pytest.approx(contrast['flat']) and contrasts[-1] == pytest.approx(contrast['dug'], rel=0.1)
    # and a target of zeros is the usual loop: it flattens what ZELDA reads
    start = control.initial_state(control.bench_command())
    flat = zelda_target.loop_to_target(config.Bench(), start, np.zeros_like(start.static), n_iter=10)
    assert optics.rms(zelda.read(flat.zelda_phase())) < 5 < optics.rms(zelda.read(start.zelda_phase()))


def test_quasi_static_drift_starts_at_zero_grows_and_replays():
    """The drift is zero at frame 0, grows as rms·√(2(1 − e^(−k/τ))), and a seed replays the same sequence."""
    pytest.importorskip('OOPAO')
    from morisot import quasi_static
    drift = quasi_static.QuasiStatic(5.0, tau_frames=100.0)
    assert np.all(drift.new_screen(3) == 0)
    screens = [drift.next_screen() for _ in range(25)]
    expected = 5.0 * np.sqrt(2 * (1 - np.exp(-25 / 100.0)))
    assert optics.rms(screens[-1]) == pytest.approx(expected, rel=0.35)
    drift.new_screen(3)
    assert all(np.array_equal(drift.next_screen(), s) for s in screens[:3])
    absolute = quasi_static.QuasiStatic(5.0, tau_frames=10.0, relative=False, channel='science')
    rms = [optics.rms(absolute.new_screen(100 + k)) for k in range(10)]
    assert np.sqrt(np.mean(np.square(rms))) == pytest.approx(5.0, rel=0.15)
    with pytest.raises(ValueError):
        quasi_static.QuasiStatic(5.0, 10.0, channel='zelda')


def test_dynamic_has_right_rms_and_replays():
    """OOPAO's phase screens have the requested rms on average, and a seed replays the same sequence."""
    pytest.importorskip('OOPAO')
    from morisot import dynamic
    screens = dynamic.Dynamic(3.0, tau_frames=20.0)
    rms = [optics.rms(screens.new_screen(100 + k)) for k in range(10)]
    assert np.sqrt(np.mean(np.square(rms))) == pytest.approx(3.0, rel=0.15)
    screens.new_screen(7)
    rest = [screens.next_screen() for _ in range(3)]
    screens.new_screen(7)
    assert all(np.array_equal(screens.next_screen(), expected) for expected in rest)


def test_dynamic_frozen_flow_translates_by_shift_px():
    """Pure frozen flow (no boiling): after k frames the screen is the first one shifted by k·shift_px."""
    pytest.importorskip('OOPAO')
    from morisot import dynamic
    screens = dynamic.Dynamic(3.0, tau_frames=None, shift_px=2.0, direction_deg=0.0)
    first = screens.new_screen(5)
    for _ in range(5):
        later = screens.next_screen()
    inner = optics.zone() & np.roll(optics.zone(), 10, axis=0)
    # piston and tip/tilt are removed on the whole pupil: compare after removing the mean on the overlap
    a, b = np.roll(first, 10, axis=0)[inner], later[inner]
    assert np.corrcoef(a, b)[0, 1] > 0.99
