# MITHICbyAnton

The digital twin of the MITHiC bench (LAM) and the real bench, driven by the same functions.

The twin is Morisot, in numpy: an SLM corrects, a ZELDA measures the phase, a Lyot coronagraph
puts the star out. The real bench is driven by `mithic`, the code of Raphaël Pourcelot and
Arthur Vigan. It is not copied here: it must already be installed on the bench PC.

On both, one closes the ZELDA loop, then digs a dark hole with EFC or iEFC.

## Install

```bash
git clone https://github.com/Antonyme12/MITHICbyAnton.git
cd MITHICbyAnton
```

On a new computer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e . jupyter
```

On the bench PC, use the Python that already has `mithic`. Nothing to install: open the folder
in VS Code and run the notebooks from it.

## Start

- `tutorial_onlysimu.ipynb` runs on any computer.
- `tutorial.ipynb` runs on the bench PC: the twin and the real bench, side by side.
- `efc_campaign_1.ipynb` to `efc_campaign_4.ipynb` run on the bench PC: one EFC dark hole after the other, from 3-6 to 6-14 λ/D,
  split in four because the coronagraph drifts. 1 and 2: from the best flat; 3 and 4: from the best flat + the 40 nm of `mithic_efc_ncpa`.
- `efc_campaign_5.ipynb` runs on the bench PC: from the best flat + the same 40 nm, four dark holes from 5-14 to 5-25 λ/D,
  with `config_25.ini` (the image of the twin out to 28 λ/D, at 4 px per λ/D).
- `mithic_efc_ncpa.ipynb` runs on the bench PC: 40 nm rms added to the best flat (f^-2.5, no piston, tip or tilt),
  then four EFC dark holes from 3 λ/D, in the twin and on the bench.

## Simulation or bench

Every function takes the bench as its first argument.

```python
bench = morisot.Bench()                    # the simulation
bench = RealBench()                        # the real bench (morisot.real_bench)

image = control.image(bench, state)
```

A `RealBench` is refused on any computer but the bench PC, because the SLM answers to any
computer of the network. It never uses the stage of the coronagraph: the focal mask is moved by hand.

`bench.align()` opens a window with the ZELDA camera and the science camera live, their exposures,
and the motors of the ZELDA mask. The notebook waits until it is closed. The exposure of the bench,
its dark and its registration are left as they were. It needs PyQt5 and pyqtgraph.

On the bench, the contrast comes from a PSF taken without the focal mask (`bench.set_peak`). Its
center may saturate: the PSF of Morisot is fitted around it. Without this image, the peak is deduced
from the three sines of the registration, with an SLM that does what is asked (`slm_gain = 1` in
`config.ini`).

Units:

- Phase maps and SLM commands are in nm of OPD, 418 × 418 px. The phase is static − command.
- Images are in contrast, 333 × 333 px, 11.1 px per λ/D.
- Focal coordinates u, v are in λ/D.

## The code

| file | content |
|---|---|
| `config.ini` | every number of the bench, with its source |
| `morisot/config.py` | reads `config.ini`; `Bench`, `Offset`, `LyotOffset` |
| `morisot/optics.py` | pupil, Fourier transforms, masks, filter, modes, phase screens |
| `morisot/zelda.py` | the ZELDA image and its reading |
| `morisot/coronagraph.py` | the Lyot coronagraph, the image in contrast, the dark-hole zones |
| `morisot/cameras.py` | photon and read noise of the two cameras |
| `morisot/control.py` | the state, the image, the ZELDA loop, the probes, EFC, iEFC, pair-wise probing |
| `morisot/real_bench.py` | the real bench: SLM, source, science camera, ZELDA loop |
| `morisot/align.py` | the live window to align by eye: `bench.align()` |
| `morisot/registration.py` | where the star is on the camera and how the image is turned |
| `morisot/figures.py` | the figures |
| `morisot/quasi_static.py`, `dynamic.py` | NCPAs that evolve (need OOPAO) |
| `morisot/zelda_target.py` | the ZELDA target computed from a simulated dark hole |
| `morisot/hcipy_reference.py` | the same bench written with HCIPy, to compare |
| `data/bench_command.npy` | the closed-loop command of the SLM on 04/09/2026: the static aberration of the twin |

## Tests

```bash
python -m pytest
```

They need `pytest` and `pyzelda` (github.com/avigan/pyZELDA).
