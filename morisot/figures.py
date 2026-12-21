# -*- coding: utf-8 -*-
"""
The figures: images side by side, the convergence of the loops, the gif and the summary of the
NCPA loop, the gif of the dark hole.

Nothing physical here: each function receives what the loop recorded
(`frames`, `history`) and draws it. matplotlib is imported only when
drawing, so that the rest of Morisot does not depend on it.
"""
from pathlib import Path

import numpy as np

from morisot import config, coronagraph, optics


# ------------------------------------------------------------ images and convergence
def images(imgs, titles, zone_=None, limits=(-8, -3)):
    """Shows images in contrast side by side, each with its title.

    zone_: the dark hole to outline. limits: the colour scale, in log10 of the contrast.
    """
    import matplotlib.pyplot as plt

    u, v = coronagraph.focal_coordinates()
    figure, axes = plt.subplots(1, len(imgs), figsize=(5 * len(imgs), 4.3), squeeze=False)
    for axis, img, title in zip(axes[0], imgs, titles):
        shown = axis.imshow(np.log10(np.clip(img, 1e-12, None)), origin='lower', cmap='inferno',
                            extent=[u.min(), u.max(), v.min(), v.max()], vmin=limits[0], vmax=limits[1])
        if zone_ is not None:
            axis.contour(u, v, zone_.astype(float), levels=[0.5], colors='white', linewidths=0.8)
        axis.set(title=title, xlabel='u (λ/D)', ylabel='v (λ/D)')
    figure.colorbar(shown, ax=axes, label='log10 contrast')
    plt.show()


def convergence(states, names):
    """Plots the mean contrast in the dark hole at each iteration, one curve per loop (the history of its state)."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    for state, name in zip(states, names):
        contrasts = [line['contrast'] for line in state.history if 'contrast' in line]
        axis.semilogy(contrasts, 'o-', label=name)
    axis.set(xlabel='iteration', ylabel='mean contrast in the dark hole')
    axis.grid(alpha=0.3, which='both')
    axis.legend()
    plt.show()


def radial_contrast(imgs, names, zone_=None, side=0):
    """Plots the contrast (NI) against the distance to the star, one curve per image (coronagraph.radial_contrast).

    zone_: the dark hole, to shade its radii. side: 0 reads full annuli, +1 only the side of the dark hole (u > 0).
    A curve stops where a pixel saturates.
    """
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    _draw_profiles(axis, imgs, names, zone_, side)
    axis.legend(fontsize=8)
    plt.show()


def _draw_profiles(axis, imgs, names, zone_, side):
    """One radial profile per image on this axis, and the radii of the dark hole shaded."""
    for img, name in zip(imgs, names):
        radii, contrasts = coronagraph.radial_contrast(img, side=side)
        axis.semilogy(radii, contrasts, label=name)
    if zone_ is not None:
        u, v = coronagraph.focal_coordinates()
        r = np.hypot(u, v)[zone_]                                    # the radii of the pixels of the dark hole
        axis.axvspan(r.min(), r.max(), color='c', alpha=0.12)
    axis.set(xlabel='distance to the star (λ/D)', ylabel='mean NI', xlim=(0, config.HALF_FIELD_LD))
    axis.grid(alpha=0.3, which='both')


def whole_sensor(sensors, names, limits=(-8, -3), step_ld=2.0):
    """The whole sensor, one image per command (RealBench.whole_sensor), and how far from the star light is seen.

    Top: each image on the sensor, with circles at 25, 50, 75 and 100 λ/D from the star.
    Bottom: in rings of step_ld, the median contrast (solid) and the noise of one (λ/D)² (dashed),
    read on the difference of the two images (the noise of the dark is not in it). Light is seen
    where the solid line is above the dashed one.
    """
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(6 * len(sensors), 9))
    grid = figure.add_gridspec(2, len(sensors), height_ratios=[1.1, 1])
    profile_axis = figure.add_subplot(grid[1, :])
    image_axes = []
    for k, (sensor, name) in enumerate(zip(sensors, names)):
        r = np.hypot(sensor.u, sensor.v)                                 # λ/D from the star, for each pixel
        # 1. the image, with the circles
        axis = figure.add_subplot(grid[0, k])
        shown = axis.imshow(np.log10(np.clip(sensor.image, 10.0 ** limits[0], None)), origin='lower', cmap='inferno',
                            vmin=limits[0], vmax=limits[1])
        circles = axis.contour(r, levels=[25, 50, 75, 100], colors='white', linewidths=0.6)
        axis.clabel(circles, fmt='%d λ/D', fontsize=7)
        axis.set(title=f'{name}, {sensor.exposure_ms} ms', xlabel='sensor px', ylabel='sensor px')
        image_axes.append(axis)
        # 2. ring by ring: the median contrast, and the noise of one (λ/D)²
        radii, levels, noises = [], [], []
        edges = np.arange(0, r.max() + step_ld, step_ld)
        for inner, outer in zip(edges[:-1], edges[1:]):
            ring = (r >= inner) & (r < outer) & np.isfinite(sensor.image)
            if ring.sum() < 100:                                         # too few pixels of this ring on the sensor
                continue
            difference = sensor.difference[ring]
            spread = 1.4826 * np.median(np.abs(difference - np.median(difference)))     # its std, without the outliers
            radii.append((inner + outer) / 2)
            levels.append(np.median(sensor.image[ring]))
            noises.append(spread / 2 / sensor.scale)                     # the mean of the two images, over scale² px
        line, = profile_axis.semilogy(radii, levels, label=name)
        profile_axis.semilogy(radii, noises, '--', color=line.get_color())
    figure.colorbar(shown, ax=image_axes, label='log10 contrast')
    profile_axis.set(xlabel='distance to the star (λ/D)', ylabel='contrast',
                     title='solid: median contrast of the ring; dashed: noise of one (λ/D)²')
    profile_axis.grid(alpha=0.3, which='both')
    profile_axis.legend()
    plt.show()


def summary(imgs, states, names, zone_):
    """Every technique on one page. Same order and same colour in the two plots.

    Left : the NI against the distance to the star, on the side of the dark hole, one curve per image.
    Right: the mean NI in the dark hole at each iteration. states[k] is None if image k comes from no loop.
    """
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5))
    _draw_profiles(left, imgs, names, zone_, side=+1)
    for k, (state, name) in enumerate(zip(states, names)):
        if state is None:
            continue
        contrasts = [line['contrast'] for line in state.history if 'contrast' in line]
        right.semilogy(contrasts, 'o-', color=f'C{k}', label=name)
    left.set_title('on the side of the dark hole')
    right.set(title='in the dark hole', xlabel='iteration', ylabel='mean NI')
    right.grid(alpha=0.3, which='both')
    left.legend(fontsize=8)
    right.legend(fontsize=8)
    plt.show()


def dark_holes(holes):
    """Plots the mean contrast of many dark holes against their outer radius.

    holes: {(series, r_in, r_out): (contrast before EFC, contrast after, coherent light after)}.
    One plot per series, one colour per inner radius. Dashed: before EFC. Solid: after.
    Dotted: the coherent part of what is left after EFC.
    """
    import matplotlib.pyplot as plt

    # 1. the series, in the order they were dug
    series = []
    for name, r_in, r_out in holes:
        if name not in series:
            series.append(name)
    figure, axes = plt.subplots(1, len(series), figsize=(7 * len(series), 4.5), squeeze=False, sharey=True)
    for axis, name in zip(axes[0], series):
        # 2. one colour per inner radius
        inner_radii = sorted(set(r_in for s, r_in, r_out in holes if s == name))
        for k, inner in enumerate(inner_radii):
            outer_radii = sorted(r_out for s, r_in, r_out in holes if s == name and r_in == inner)
            before = [holes[(name, inner, outer)][0] for outer in outer_radii]
            after = [holes[(name, inner, outer)][1] for outer in outer_radii]
            coherent = [holes[(name, inner, outer)][2] for outer in outer_radii]
            axis.semilogy(outer_radii, before, '--', color=f'C{k}')
            axis.semilogy(outer_radii, after, 'o-', color=f'C{k}', label=f'from {inner} λ/D')
            axis.semilogy(outer_radii, coherent, ':', color=f'C{k}')
        axis.set(title=name, xlabel='outer radius of the dark hole (λ/D)', ylabel='mean contrast in the dark hole')
        axis.grid(alpha=0.3, which='both')
        axis.legend(fontsize=8, title='dashed: before EFC\ndotted: coherent light after')
    plt.show()


def loop_closure(states, names):
    """Plots the rms that ZELDA reads at each iteration of its loop, one curve per state."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    for state, name in zip(states, names):
        axis.semilogy([line['rms_measured'] for line in state.history if line['stage'] == 'ncpa'], 'o-', label=name)
    axis.set(xlabel='iteration', ylabel='rms read by ZELDA (nm)')
    axis.grid(alpha=0.3, which='both')
    axis.legend()
    plt.show()


# ------------------------------------------------------------ the NCPA loop
def ncpa_summary(bench, before, after, frames, history, parameters, path):
    """The before/after figure of the NCPA loop: one row per state, the convergence on the side."""
    import matplotlib.pyplot as plt

    Path(path).parent.mkdir(parents=True, exist_ok=True)     # results/ does not exist in a new clone
    inside = optics.pupil() > 0
    zone_ = coronagraph.zone()
    bound = np.percentile(np.abs(before.zelda_phase()[inside]), 99)
    field_ld = [-config.HALF_FIELD_LD, config.HALF_FIELD_LD] * 2
    z, f, l = bench.zelda, bench.fpm, bench.lyot
    zelda_offset = f"ZELDA: dx = {z.dx_um:g} µm, dy = {z.dy_um:g} µm, dz = {z.dz_mm:g} mm"
    science_offset = (f"FPM: dx = {f.dx_um:g} µm, dy = {f.dy_um:g} µm, dz = {f.dz_mm:g} mm\n"
                      f"Lyot: dx = {l.dx:g} D, dy = {l.dy:g} D")

    fig = plt.figure(figsize=(15, 9))
    grid = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.45)
    for line, (name, state, img) in enumerate([("BEFORE", before, frames[0][1]),
                                               ("AFTER", after, frames[-1][1])]):
        phase = state.zelda_phase()
        science = coronagraph.image(state.science_phase(), bench)
        axes = [fig.add_subplot(grid[line, k]) for k in range(3)]
        views = [axes[0].imshow(np.where(inside, phase, np.nan), cmap='RdBu_r', vmin=-bound, vmax=bound),
                 axes[1].imshow(np.where(inside, img, np.nan), vmin=0, vmax=2),
                 axes[2].imshow(np.log10(np.clip(science, 1e-12, None)), cmap='inferno', vmin=-9, vmax=-3,
                                extent=field_ld)]
        titles = [f"phase seen by ZELDA\n{optics.rms(phase):.2f} nm rms",
                  f"ZELDA camera\n{zelda_offset}",
                  f"science camera (log10), contrast 3–8 λ/D = "
                  f"{coronagraph.contrast(science, zone_):.1e}\n{science_offset}"]
        labels = ["nm", "I / clear pupil", "log10(contrast)"]
        for ax, view, title, label in zip(axes, views, titles, labels):
            ax.set_title(title, fontsize=9)
            fig.colorbar(view, ax=ax, fraction=0.046, label=label)
        for ax in axes[:2]:
            ax.axis('off')
        axes[2].set_xlabel('u (λ/D)', fontsize=8)
        axes[2].set_ylabel('v (λ/D)', fontsize=8)
        axes[0].text(-0.25, 0.5, name, transform=axes[0].transAxes, rotation=90, va='center',
                     fontsize=15, fontweight='bold')

    fig.suptitle("NCPA loop: before / after\n" + parameters.split('\n')[0], fontsize=10)
    fig.savefig(path, dpi=80, bbox_inches='tight')

    fig_c, curve = plt.subplots(figsize=(8, 5))
    iterations = [l['iteration'] for l in history]
    curve.semilogy(iterations, [l['rms_true'] for l in history], 'o-', color='tab:red', label='true rms')
    curve.semilogy(iterations, [l['rms_measured'] for l in history], 's--', color='tab:blue', label='rms read by ZELDA')
    curve.set_xlabel('iteration')
    curve.set_ylabel('nm rms')
    curve.grid(alpha=0.3, which='both')
    curve.legend()
    curve.set_title("Convergence of the NCPA loop\n" + parameters.replace('   ', '  '), fontsize=8)
    fig_c.savefig(path.with_name(path.stem + '_convergence.png'), dpi=80, bbox_inches='tight')
    return fig, fig_c


def gif_ncpa(frames, history, parameters, path, fps=2):
    """The gif of the NCPA loop: true phase, ZELDA image, measured phase, command, convergence."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    Path(path).parent.mkdir(parents=True, exist_ok=True)     # results/ does not exist in a new clone
    inside = optics.pupil() > 0
    iterations = [line['iteration'] for line in history]
    true_rms = [line['rms_true'] for line in history]
    measured_rms = [line['rms_measured'] for line in history]
    bound = np.percentile(np.abs(frames[0][0][inside]), 99)

    def mask_out(opd_map):
        return np.where(inside, opd_map, np.nan)

    fig = plt.figure(figsize=(16, 7.5))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 0.8], hspace=0.35)
    panels = [fig.add_subplot(grid[0, k]) for k in range(4)]
    curve = fig.add_subplot(grid[1, :])
    images = [panels[0].imshow(mask_out(frames[0][0]), cmap='RdBu_r', vmin=-bound, vmax=bound),
              panels[1].imshow(mask_out(frames[0][1]), vmin=0, vmax=2),
              panels[2].imshow(mask_out(frames[0][2]), cmap='RdBu_r', vmin=-bound, vmax=bound),
              panels[3].imshow(mask_out(frames[0][3]), cmap='RdBu_r', vmin=-bound, vmax=bound)]
    for ax, image in zip(panels, images):
        ax.axis('off')
        fig.colorbar(image, ax=ax, fraction=0.046)
    curve.semilogy(iterations, true_rms, color='0.8')
    curve.semilogy(iterations, measured_rms, color='0.8')
    true_line, = curve.semilogy([], [], 'o-', color='tab:red', label='true rms')
    measured_line, = curve.semilogy([], [], 's--', color='tab:blue', label='rms read by ZELDA')
    curve.set_xlabel('iteration')
    curve.set_ylabel('nm rms')
    curve.grid(alpha=0.3, which='both')
    curve.legend()
    fig.suptitle(parameters, fontsize=10)

    def draw_frame(k):
        phase, img, measured, command = frames[k]
        for image, opd_map in zip(images, (phase, img, measured, command)):
            image.set_data(mask_out(opd_map))
        panels[0].set_title(f'true phase: {true_rms[k]:.2f} nm rms')
        panels[1].set_title(f'ZELDA image, iteration {k}/{len(frames) - 1}')
        panels[2].set_title(f'measured phase: {measured_rms[k]:.2f} nm rms')
        panels[3].set_title(f'SLM command: {optics.rms(command):.1f} nm rms')
        true_line.set_data(iterations[:k + 1], true_rms[:k + 1])
        measured_line.set_data(iterations[:k + 1], measured_rms[:k + 1])
        return images + [true_line, measured_line]

    FuncAnimation(fig, draw_frame, frames=len(frames)).save(path, writer=PillowWriter(fps=fps), dpi=70)
    plt.close(fig)


# ------------------------------------------------------------- the dark hole
def gif_dark_hole(frames, history, zone_, parameters, path, map_name='phase seen by the coronagraph', fps=2):
    """The gif of a focal-plane loop: coronagraphic image, phase, what the loop added, contrast.

    map_name: what the second panel shows (on the real bench the phase is unknown: the command).
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    Path(path).parent.mkdir(parents=True, exist_ok=True)     # results/ does not exist in a new clone
    inside = optics.pupil() > 0
    iterations = [line['iteration'] for line in history]
    contrasts = [line['contrast'] for line in history]
    half = config.HALF_FIELD_LD
    phase_bound = np.percentile(np.abs(frames[0][1][inside]), 99)
    added_bound = max(np.percentile(np.abs(frames[-1][2][inside]), 99), 1e-3)

    def mask_out(opd_map):
        return np.where(inside, opd_map, np.nan)

    fig = plt.figure(figsize=(15, 7.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.8], hspace=0.35)
    panels = [fig.add_subplot(grid[0, k]) for k in range(3)]
    curve = fig.add_subplot(grid[1, :])
    images = [panels[0].imshow(np.log10(np.clip(frames[0][0], 1e-12, None)), cmap='inferno', vmin=-9, vmax=-3,
                               extent=[-half, half, half, -half]),
              panels[1].imshow(mask_out(frames[0][1]), cmap='RdBu_r', vmin=-phase_bound, vmax=phase_bound),
              panels[2].imshow(mask_out(frames[0][2]), cmap='RdBu_r', vmin=-added_bound, vmax=added_bound)]
    panels[0].contour(np.linspace(-half, half, zone_.shape[1]), np.linspace(-half, half, zone_.shape[0]),
                      zone_, levels=[0.5], colors='white', linewidths=0.8)
    panels[0].set_xlabel('λ/D')
    for ax in panels[1:]:
        ax.axis('off')
    for ax, image, name in zip(panels, images, ('log₁₀ contrast', 'nm', 'nm')):
        fig.colorbar(image, ax=ax, fraction=0.046, label=name)
    curve.semilogy(iterations, contrasts, color='0.8')
    line, = curve.semilogy([], [], 'o-', color='tab:purple', label='mean contrast in the zone')
    curve.set_xlabel('iteration')
    curve.set_ylabel('contrast')
    curve.grid(alpha=0.3, which='both')
    curve.legend()
    fig.suptitle(parameters, fontsize=10)

    def draw_frame(k):
        img, phase, added = frames[k]
        images[0].set_data(np.log10(np.clip(img, 1e-12, None)))
        images[1].set_data(mask_out(phase))
        images[2].set_data(mask_out(added))
        panels[0].set_title(f'image, iteration {k}/{len(frames) - 1}: {contrasts[k]:.2e}')
        panels[1].set_title(f'{map_name}: {optics.rms(phase):.2f} nm rms')
        panels[2].set_title(f'added by the loop: {optics.rms(added):.2f} nm rms')
        line.set_data(iterations[:k + 1], contrasts[:k + 1])
        return images + [line]

    FuncAnimation(fig, draw_frame, frames=len(frames)).save(path, writer=PillowWriter(fps=fps), dpi=70)
    plt.close(fig)
