"""A campaign of EFC dark holes on the real bench: one dark hole after the other, each from the same point."""
import numpy as np

from morisot import control, coronagraph, figures


class Campaign:
    """The dark holes of one notebook. `holes` keeps their contrasts for `figures.dark_holes`."""

    def __init__(self, simu, bench):
        self.simu = simu                                                 # the twin: it computes the Jacobian
        self.bench = bench                                               # the real bench, or the twin itself
        self.holes = {}                                                  # (series, r_in, r_out): the contrast before, after, and its coherent part

    def dark_hole(self, series, r_in, r_out, state, twin=None):
        """One EFC dark hole in the half annulus from r_in to r_out λ/D, dug from `state`. Split, saved, then shown.

        twin: what the twin has in front of its SLM. None: nothing, ZELDA has flattened the beam.
        """
        simu, bench = self.simu, self.bench

        # 1. the zone, its Fourier modes and its probes
        zone = coronagraph.zone(r_in=r_in, r_out=r_out)
        modes = control.control_modes(r_in=r_in, r_out=r_out)
        probes = control.probes(r_in=r_in, r_out=r_out, rms_nm=5)

        # 2. the Jacobian, computed by the twin
        if twin is None:
            G = control.efc_jacobian(simu, control.flat_state(), modes, zone)
            static = None
        else:
            G = control.efc_jacobian(simu, twin, modes, zone)               # around the static
            static = twin.static

        # 3. the EFC on the bench
        before = control.image(bench, state)
        efc = control.real_efc(bench, state, G, modes, zone, probes, gain=0.5, n_iter=10, model_static=static)
        after = control.image(bench, efc)

        # 4. what is left: coherent and incoherent light, by pair-wise probing over the whole image (9 images)
        half = max(15, r_out + 1)                                        # λ/D: ±15, or wider for a dark hole beyond 14 λ/D
        light = control.coherent_light(bench, efc, roi=(-half, half, -half, half), probes_=control.full_probes(r_out=half - 1, rms_nm=3),
                                       model_static=static)

        # 5. saved in its own file, then shown
        contrast_before = coronagraph.contrast(before, zone)
        contrast_after = coronagraph.contrast(after, zone)
        coherent = np.nanmean(light.coherent[zone])
        incoherent = np.nanmean(light.incoherent[zone])
        if control.is_real(bench):                                       # the twin saves nothing
            bench.save(f'efc_{series}_{r_in}-{r_out}', command=efc.command, before=before, image=after, zone=zone,
                       curve=efc.curve('contrast'), r_in=r_in, r_out=r_out,
                       E_real=light.E_real, E_imag=light.E_imag, coherent=light.coherent, incoherent=light.incoherent)
        self.holes[(series, r_in, r_out)] = (contrast_before, contrast_after, coherent)
        figures.images([before, after, light.coherent, light.incoherent],
                       [f'{series}, before: {contrast_before:.1e}', f'EFC {r_in}-{r_out} λ/D: {contrast_after:.1e}',
                        f'coherent: {coherent:.1e}', f'incoherent: {incoherent:.1e}'], zone, limits=(-6.5, -2.5))
