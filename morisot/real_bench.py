# -*- coding: utf-8 -*-
"""
The real MITHiC bench, seen from Morisot.

This is the only file that talks to the hardware and that knows its units (ADU, sensor
pixels, ms). The rest of Morisot keeps its own: nm, λ/D, contrast.

The hardware is driven by `mithic`, the code of the bench (R. Pourcelot, A. Vigan), installed
on the bench PC only. It is imported when a RealBench is created, never before: the rest of
Morisot runs on any computer.

    bench = RealBench()                             # opens the science camera, the SLM, the source
    state = control.ncpa_compensation(bench, state) # the ZELDA loop of mithic
    reg = bench.register(state.command)             # three sines: the star, the scale, the orientation
    bench.set_exposure(500)                         # ms
    bench.take_dark()                               # source off, one image, source on
    bench.set_peak(psf, psf_dark, exposure_ms=1)    # the PSF taken without the focal mask, if there is one
    zone = bench.clean_zone(coronagraph.zone())     # the dark hole, without the pixels that saturate
    img = control.image(bench, state)               # contrast, on the grid of Morisot
    far = bench.whole_sensor(state.command, 5000)   # the whole sensor in contrast, at 5 s: how far light is seen
    bench.save('image', image=img)                  # in the folder of the day
    bench.align()                                   # the live window, to align by eye, at any time
    bench.close()                                   # always, at the end

Only one program can hold the cameras: close the GUI before, and call `close()` before
opening it again. The focal mask of the coronagraph is moved by hand: its stage is never used
here (in mithic, the first call to control.corono takes the mask out of the beam).
"""
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
from scipy import ndimage, optimize

from . import config, coronagraph, optics, registration


def sine(fx, fy, amplitude_nm):
    """A sine of (fx, fy) cycles across the pupil, in nm; its spots fall at ±(fx, fy) λ/D."""
    x, y = optics.coordinates()                                 # in pupil diameters
    return amplitude_nm * np.sin(2 * np.pi * (fx * x + fy * y)) * optics.pupil()


@dataclass
class Sensor:
    """The whole sensor for one command (RealBench.whole_sensor). The arrays have the size of the sensor.

    image      : contrast, the mean of two images; NaN where a frame saturates
    difference : the first image minus the second, in contrast: their noise
    u, v       : where each pixel is, in λ/D from the star
    scale      : px per λ/D
    exposure_ms: the exposure of one frame
    """
    image: np.ndarray
    difference: np.ndarray
    u: np.ndarray
    v: np.ndarray
    scale: float
    exposure_ms: int


class RealBench:
    """The SLM, the source, the science camera and the ZELDA loop of the bench."""

    def __init__(self):
        # 1. never from another computer: the SLM answers to any computer of the network
        if sys.platform != 'win32':
            raise RuntimeError('A RealBench only runs on the bench PC. Elsewhere, use morisot.Bench().')
        # 2. the code of the bench
        try:
            import mithic
            import mithic.calibration as calibration
        except ImportError as error:
            raise ImportError('mithic is not installed in this Python: a RealBench needs it.') from error
        self.control = mithic.control
        self.calibration = calibration
        # 3. the devices: each one is connected here, nothing moves
        self.slm = self.control.slm
        self.source = self.control.source
        self.camera = self.control.science_cam
        # 4. the images: the window around the star, the exposure, the frames averaged in one image
        self.n_average = config.FRAMES_PER_IMAGE
        self.dark = None                                        # an image with the source off: see take_dark
        self.set_window((config.STAR_X, config.STAR_Y))
        self.set_exposure(config.EXPOSURE_MS)
        # 5. not measured yet
        self.registration = None                                # see register
        self.peak_per_ms = None                                 # the peak of the PSF, in ADU per ms: see register
        self.distortion = None                                  # see measure_distortion
        self.command = None                                     # the last command sent to the SLM

    # ------------------------------------------------------------- the science camera
    def set_window(self, center=None, size=config.CAMERA_SIZE):
        """Chooses the part of the sensor that the camera reads.

        center: None reads the whole sensor; (x, y) in sensor px reads `size` x `size` px around it.
        Returns the window: (x, y, width, height), in sensor px. The dark is forgotten.
        """
        if center is None:
            self.camera.roi = None                              # the whole sensor
        else:
            x = int(round(center[0] - size / 2))
            y = int(round(center[1] - size / 2))
            x = min(max(x, 0), self.camera.width - size)        # the window must stay on the sensor
            y = min(max(y, 0), self.camera.height - size)
            self.camera.roi = (x, y, size, size)
        self.window = tuple(self.camera.roi)                    # read back what the camera accepted
        self.dark = None                                        # a dark belongs to one window
        return self.window

    def set_exposure(self, exposure_ms):
        """Sets the exposure of one frame, in ms (an integer for this camera). The dark is forgotten."""
        self.exposure_ms = int(exposure_ms)
        self.camera.exptime = self.exposure_ms
        self.dark = None                                        # a dark belongs to one exposure

    def _acquire(self, n_average=None):
        """Takes n_average frames: their mean in ADU, and the map of the pixels that saturate in one of them."""
        self.camera.nframes = self.n_average if n_average is None else n_average
        data = self.camera.acquisition()
        if data is None or np.size(data) == 0:
            raise RuntimeError('The science camera returned no image: is another program (the GUI) using it?')
        data = np.asarray(data, dtype=float)
        if data.ndim == 2:
            data = data[np.newaxis]                             # a single frame: the same shape as several
        return data.mean(axis=0), data.max(axis=0) >= 0.98 * config.MAX_ADU

    def raw_image(self, n_average=None):
        """One image of the window, in ADU: the mean of n_average frames (None: self.n_average).

        Nothing is subtracted.
        """
        mean, _ = self._acquire(n_average)
        return mean

    def live_image(self, exposure_ms):
        """One frame of the window at another exposure, in ADU: to look at the camera while aligning (gui.py).

        The exposure of the bench comes back afterwards: its dark stays valid.
        """
        self.camera.exptime = int(exposure_ms)
        try:
            image, _ = self._acquire(1)
        finally:
            self.camera.exptime = self.exposure_ms              # back to the exposure of the bench
        return image

    def take_dark(self, n_average=None):
        """The dark of the present exposure and window: source off, one image, source on. Keeps it in self.dark."""
        self.source.off()
        try:
            dark = self.raw_image(n_average)
        finally:
            self.source.on()                                    # the source comes back, even after an error
        time.sleep(config.SOURCE_SETTLE_S)                      # its power settles
        self.dark = dark
        return dark

    def image(self, command_nm=None):
        """The image for a command of the SLM, in contrast, on the grid of Morisot.

        command_nm: (N_PUP, N_PUP), in nm; None leaves the SLM as it is.
        This is what `control.image` asks for, so that every loop of Morisot runs on the bench:
            contrast = (raw − dark) / (peak_per_ms × exposure)
        A saturated pixel has no value: it is NaN.
        """
        # 1. what must have been measured before
        if self.registration is None:
            raise RuntimeError('No registration: run bench.register(state.command) first.')
        if self.dark is None:
            raise RuntimeError('No dark for this exposure and this window: run bench.take_dark() first.')
        # 2. the command, then the image in ADU
        if command_nm is not None:
            self.send_command(command_nm)
        raw, saturated = self._acquire()
        # 3. from ADU to contrast
        contrast = (raw - self.dark) / (self.peak_per_ms * self.exposure_ms)
        contrast[saturated] = np.nan
        # 4. on the grid of Morisot
        return registration.to_twin_grid(contrast, self.registration, self.window)

    def whole_sensor(self, command_nm, exposure_ms, n_average=4):
        """The whole sensor for a command of the SLM, in contrast: how far from the star light is seen.

        Two images of n_average frames, then their dark (source off), all at exposure_ms. The core of
        the star saturates: those pixels are NaN. The window, the exposure and the dark of the bench
        come back afterwards. The SLM stays on the command.
        Returns a Sensor.
        """
        # 1. what must have been measured before, and what comes back afterwards
        if self.registration is None:
            raise RuntimeError('No registration: run bench.register(state.command) first.')
        window, exposure, dark = self.window, self.exposure_ms, self.dark
        # 2. the whole sensor, at the long exposure: two images, then the dark
        try:
            whole = self.set_window()
            self.set_exposure(exposure_ms)
            self.send_command(command_nm)
            first, saturated_first = self._acquire(n_average)
            second, saturated_second = self._acquire(n_average)
            dark_whole = self.take_dark(n_average)
        finally:
            self.set_window((window[0] + window[2] / 2, window[1] + window[3] / 2), size=window[2])
            self.set_exposure(exposure)
            self.dark = dark
        # 3. from ADU to contrast; the difference of the two images is their noise
        peak = self.peak_per_ms * exposure_ms                   # the peak of the PSF at this exposure, in ADU
        image = ((first + second) / 2 - dark_whole) / peak
        image[saturated_first | saturated_second] = np.nan
        u, v = registration.sensor_ld(self.registration, whole)
        return Sensor(image=image, difference=(first - second) / peak, u=u, v=v,
                      scale=self.registration.scale, exposure_ms=int(exposure_ms))

    def clean_zone(self, zone_, limit=0.5):
        """The dark hole without its pixels that are too bright for this exposure.

        zone_: the dark hole asked (coronagraph.zone()). limit: a pixel is taken out if it is above this
        part of the saturation, in an image taken now.
        On 20/11, at 500 ms, the bright spots at about 3.5 λ/D of the star saturated, and they bite
        into the 3-8 λ/D dark hole: a loop cannot run on these pixels.
        """
        if self.registration is None:
            raise RuntimeError('No registration: run bench.register(state.command) first.')
        dim = (self.raw_image() < limit * config.MAX_ADU).astype(float)                 # 1 where the pixel is usable
        dim = registration.to_twin_grid(dim, self.registration, self.window) > 0.999    # on the grid of Morisot
        return zone_ & dim

    # ------------------------------------------------------------------------ the SLM
    def send_command(self, command_nm):
        """Sends a command to the SLM, in nm of OPD (N_PUP, N_PUP), then waits for it."""
        command_nm = np.array(command_nm, dtype=float)          # a copy
        if command_nm.shape != (config.N_PUP, config.N_PUP):
            raise ValueError(f'The command must be {config.N_PUP} x {config.N_PUP}, not {command_nm.shape}.')
        if not np.all(np.isfinite(command_nm)):
            raise ValueError('The command holds NaN or infinite values: nothing was sent.')
        self.slm.apply_opd(command_nm)
        self.command = command_nm
        time.sleep(config.SLM_SETTLE_S)

    # ------------------------------------------------------------- to align by eye
    def align(self):
        """Opens the live window (align.py): the two cameras and the ZELDA mask. Waits until it is closed."""
        from . import align                                     # Qt is needed only here
        align.open_window(self)

    def zelda_image(self, exposure_ms=config.ZELDA_EXPOSURE_MS):
        """One frame of the ZELDA camera, in ADU: the pupil seen through the ZELDA mask."""
        camera = self.control.zelda_cam                         # connected the first time it is used
        camera.exptime = exposure_ms
        camera.nframes = 1
        data = camera.acquisition()
        if data is None or np.size(data) == 0:
            raise RuntimeError('The ZELDA camera returned no image: is another program (the GUI) using it?')
        data = np.asarray(data, dtype=float)
        if data.ndim == 3:
            data = data.mean(axis=0)
        return data

    def move_zelda(self, dx_mm=0.0, dy_mm=0.0):
        """Moves the ZELDA mask by (dx_mm, dy_mm). Returns its position (x, y, z), in mm."""
        stage = self.control.zelda                              # connected the first time it is used: nothing moves
        if dx_mm != 0:
            stage.xpos += dx_mm
        if dy_mm != 0:
            stage.ypos += dy_mm
        return tuple(stage.pos)

    # ----------------------------------------------------------------- the ZELDA loop
    def zelda_loop(self, command_nm, n_iter=config.NCPA_N_ITER, gain=config.NCPA_GAIN, low_pass=config.NCPA_LOW_PASS,
                   exposure_ms=config.ZELDA_EXPOSURE_MS):
        """The NCPA loop of the bench (mithic.calibration.ncpa_compensation_loop), from the command given.

        It corrects the geometrical distortion between the SLM and the ZELDA camera: without it
        the loop diverged on 18/11. The distortion is measured at the first call.
        ZELDA must be centred before.
        Returns (commands, opd_maps), n_iter + 1 of each: opd_maps[k], in nm, is what ZELDA reads
        with commands[k]. The SLM stays on the last command.
        """
        if self.distortion is None:
            self.measure_distortion(exposure_ms)
        opd_maps, commands = self.calibration.ncpa_compensation_loop(
            niter=n_iter + 1, exptime=exposure_ms, best_flat=np.array(command_nm, dtype=float), lowpass_freq=low_pass,
            gain=gain, correct_distortion=True, distortion_parameters=self.distortion, plot=False)
        shape = (n_iter + 1, config.N_PUP, config.N_PUP)
        opd_maps = np.asarray(opd_maps, dtype=float).reshape(shape)
        commands = np.asarray(commands, dtype=float).reshape(shape)
        self.command = commands[-1].copy()
        return commands, opd_maps

    def measure_distortion(self, exposure_ms=config.ZELDA_EXPOSURE_MS):
        """The distortion between the SLM and the ZELDA camera. Keeps it in self.distortion.

        1. a first loop of 10 iterations at 15 c/p from a flat SLM, without the distortion;
        2. mithic.calibration.distortion_calibration, on the best flat of this loop.
        `zelda_loop` then closes the loop again, at 75 c/p, with the matrix.
        """
        flat = np.zeros((config.N_PUP, config.N_PUP))
        _, commands = self.calibration.ncpa_compensation_loop(
            niter=10, exptime=exposure_ms, best_flat=flat, lowpass_freq=15, correct_distortion=False, plot=False)
        matrix, vector, _ = self.calibration.distortion_calibration(best_flat=commands[-1], exptime=exposure_ms,
                                                                    plot=False)
        self.distortion = (matrix, vector)
        return self.distortion

    # --------------------------------------------------------------- the registration
    def register(self, command_nm, frequency=10, diagonal=7, amplitude_nm=4.0, n_average=None):
        """Measures where the star falls on the camera, the scale, the orientation and the peak of the PSF.

        Three sines are added to the command in turn: (frequency, 0), (0, frequency) and
        (diagonal, diagonal) cycles across the pupil. Each one makes two spots (see registration.py).
        The focal mask stays in place: the spots fall outside of it.
        If the star has moved and the spots are not all in the window of the camera, the sines are
        sent again with the whole sensor. The window is then centred on the star.
        The dark is forgotten: take it afterwards. The SLM goes back to the command.

        The peak of the PSF without the focal mask saturates the camera even at 1 ms, so it is
        deduced from the spots: what Morisot predicts for a sine of SLM_GAIN × amplitude_nm.
        It is kept in self.peak_per_ms (ADU per ms).
        Returns the Registration, also kept in self.registration.
        """
        # 1. the three sines in this window; if the spots are not there, on the whole sensor
        try:
            found, peak = self._three_sines(command_nm, frequency, diagonal, amplitude_nm, n_average)
        except ValueError as error:
            print(f'{error}\nThe same sines again, with the whole sensor.')
            x, y, width, height = self.window
            self.set_window()
            try:
                found, peak = self._three_sines(command_nm, frequency, diagonal, amplitude_nm, n_average)
            except ValueError as second:
                self.set_window((x + width / 2, y + height / 2))            # not found either: the window it had
                raise ValueError('The spots of the sines were not found on the whole sensor either: is the '
                                 'source on, and the exposure long enough to see them?') from second
        # 2. the window of the camera centred on the star
        self.set_window(found.center)
        # 3. the peak of the PSF: the spots, over what Morisot predicts for the same sine
        pattern = sine(frequency, 0, config.SLM_GAIN * amplitude_nm)
        added = (coronagraph.image(pattern) + coronagraph.image(-pattern)) / 2 - coronagraph.image(0 * pattern)
        self.peak_per_ms = peak / added.max() / self.exposure_ms
        self.registration = found
        return found

    def _three_sines(self, command_nm, frequency, diagonal, amplitude_nm, n_average):
        """The Registration and the mean peak of the spots (ADU), in the window the camera has now.

        Raises ValueError if the spots are not found, or if one of them is cut by the edge of the window.
        """
        corner = np.array([self.window[0], self.window[1]])     # the corner of the window on the sensor, in px
        pairs = []
        peaks = []
        try:
            self.send_command(command_nm)
            without = self.raw_image(n_average)                 # 1. the image without any sine
            for fx, fy in ((frequency, 0), (0, frequency), (diagonal, diagonal)):
                pattern = sine(fx, fy, amplitude_nm)
                self.send_command(command_nm + pattern)         # 2. the sine, then its opposite
                plus, saturated_plus = self._acquire(n_average)
                self.send_command(command_nm - pattern)
                minus, saturated_minus = self._acquire(n_average)
                # 3. the mean of the two signs: the interference between the spots and the speckles
                #    changes sign with the sine and cancels; the spots alone are left
                spots, spot_peaks = registration.two_spots((plus + minus) / 2 - without)
                for position in spots:
                    x, y = int(round(position[0])), int(round(position[1]))
                    if min(x, y, plus.shape[1] - 1 - x, plus.shape[0] - 1 - y) < 12:
                        raise ValueError(f'A spot of the sine ({fx}, {fy}) is cut by the edge of the camera window.')
                    if (saturated_plus | saturated_minus)[y - 3:y + 4, x - 3:x + 4].any():
                        raise RuntimeError(f'A spot of the sine ({fx}, {fy}) saturates: shorten the exposure.')
                pairs.append([spots[0] + corner, spots[1] + corner])               # 4. in px of the whole sensor
                peaks.extend(spot_peaks)
        finally:
            self.send_command(command_nm)                       # back to the command, even after an error
        found = registration.from_sines(pairs[0], pairs[1], pairs[2], frequency, diagonal)
        return found, float(np.mean(peaks[:4]))                 # the peaks of the x and y sines: same frequency

    # ------------------------------------------------------------------ the PSF
    def set_peak(self, psf, dark, exposure_ms):
        """The peak of the PSF, from an image taken without the focal mask. Kept in self.peak_per_ms.

        psf, dark: two images in ADU, same window, same exposure, and the source at the power of the session.
        The center may saturate: the PSF of Morisot is fitted on the pixels around it.
        Call it after register(): its peak is replaced if the two agree within a factor 2, else it is an error.
        Returns the PSF in contrast, on the grid of Morisot (NaN where it saturates).
        """
        if self.registration is None:
            raise RuntimeError('No registration: run bench.register(state.command) first.')
        psf = np.asarray(psf, dtype=float)
        dark = np.asarray(dark, dtype=float)
        if psf.ndim != 2 or psf.shape != dark.shape:
            raise ValueError(f'The PSF {psf.shape} and its dark {dark.shape} must be two images of the same size.')
        # 1. the saturated pixels, and their neighbours, are not used
        saturated = psf >= 0.98 * config.MAX_ADU
        usable = ~ndimage.binary_dilation(saturated, iterations=2) if saturated.any() else ~saturated
        signal = psf - dark
        rows, columns = np.indices(signal.shape)
        # 2. a first position of the star: the middle of the bright pixels
        bright = ndimage.median_filter(signal, 3)               # without the hot pixels
        bright = bright > 0.5 * bright.max()
        start = [columns[bright].mean(), rows[bright].mean()]
        # 3. the PSF of Morisot without aberration: its profile from the center, every 1/Q λ/D
        flat = np.zeros((config.N_PUP, config.N_PUP))
        middle = config.N_FOCAL // 2
        profile = coronagraph.psf(flat)[middle, middle:]
        radii = np.arange(len(profile)) / config.Q

        def fit(center):
            """The peak (ADU) that fits the core best for this center, and the error left."""
            r = np.hypot(columns - center[0], rows - center[1]) / self.registration.scale      # in λ/D
            core = usable & (r < 1.5)                           # inside the first dark ring
            model = np.interp(r[core], radii, profile)
            peak = np.sum(signal[core] * model) / np.sum(model ** 2)
            return peak, np.sum((signal[core] - peak * model) ** 2) / np.sum(signal[core] ** 2)

        # 4. the center that leaves the smallest error, then the peak
        center = optimize.minimize(lambda c: fit(c)[1], start, method='Nelder-Mead').x
        peak, error = fit(center)
        if not error < 0.1:
            raise ValueError('This image does not look like the PSF: is the focal mask out, is the dark the right one?')
        per_ms = peak / exposure_ms
        if not 0.5 < per_ms / self.peak_per_ms < 2:
            raise ValueError(f'The PSF gives a peak of {per_ms:.3g} ADU per ms, the sines {self.peak_per_ms:.3g}: is the '
                             'exposure of the PSF right, was the focal mask out, is the source at the same power?')
        print(f'peak of the PSF: {per_ms:.3g} ADU per ms (the sines gave {self.peak_per_ms:.3g})')
        self.peak_per_ms = per_ms
        # 5. the PSF in contrast, on the grid of Morisot
        contrast = signal / peak
        contrast[saturated] = np.nan
        around = replace(self.registration, center=np.array(center))
        return registration.to_twin_grid(contrast, around, (0, 0, signal.shape[1], signal.shape[0]))

    # -------------------------------------------------------------- the files, the end
    def save(self, name, **arrays):
        """Saves arrays in the folder of the day, outside the repository. Returns the path of the file.

        The file is <sessions_folder>/<year-month-day>/<hour-minute-second>_<name>.npz (config.ini).
        A file that exists is never overwritten.
        """
        now = datetime.now()
        folder = config.SESSIONS_FOLDER / now.strftime('%Y-%m-%d')
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (now.strftime('%H%M%S') + '_' + name + '.npz')
        number = 2
        while path.exists():                                    # never overwrite: the same name in the same second gets _2, _3...
            path = folder / (now.strftime('%H%M%S') + '_' + name + '_' + str(number) + '.npz')
            number += 1
        np.savez(str(path), **arrays)
        return path

    def close(self):
        """Clears the SLM and releases the cameras, the ZELDA stage and the source: the GUI can then use them."""
        try:
            self.slm.clear()
        finally:
            self.control.cleanup_science_cam()
            self.control.cleanup_zelda_cam()
            self.control.cleanup_zelda()
            self.control.cleanup_source()
