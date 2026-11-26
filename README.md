# Interior structure of Mars with a molten basal layer



Three 1D, spherically symmetric interior models of Mars are built and fitted to the
observed mass and mean moment of inertia (MoI):

| Model | Physics | Free parameters fitted to M and MoI |
|---|---|---|
| M1 | homogeneous layers (crust, upper mantle, transition zone, molten layer, core) | core density, mantle density scale |
| M2 | stagnant lid + adiabats + thermal boundary layer, Murnaghan EoS with thermal expansion | core reference density, mantle density scale |
| M3 | BurnMan mineral-physics model (SLB2011 minerals, liquid iron, custom silicate melt) | core light-element deficit, mantle Mg# |

All models include the 150 km molten silicate layer above the core proposed by
Khan et al. (2023) and Samuel et al. (2023). Model 1 also contains a solid-mantle variant.

## Installation

Python 3.9 or newer. Tested with Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.10,
numba 0.68, burnman 2.1.

```bash
python -m pip install -r requirements.txt
python -m pip install burnman --no-deps
```

`burnman` is installed with `--no-deps` because its package metadata asks for
numba < 0.60, which does not exist for Python 3.13. BurnMan runs correctly with newer numba.
On Python 3.12 or older, `python -m pip install burnman` also works.

## Running

```bash
python mars_interior.py
```

| Part | Run time (laptop) |
|---|---|
| Verification, Model 1, Model 2, uncertainty runs | about 30 s |
| Model 3 (BurnMan, about 25 planet builds inside the fits) | about 40–45 min |

If BurnMan is not installed, Models 1 and 2 still run and the script says how to install it.

## Output

| File | Content |
|---|---|
| `figures/fig_*.png` | all figures of the report (300 dpi) |
| `literature/*.csv` | digitised literature profiles (optional, see below) |
| `figures/results.txt` | every number quoted in the report |
| `data/inputs.csv` | every observational and literature input, with unit and source |
| `data/model1_{min,mean,max}.csv` | radial profiles of the three Model 1 runs |
| `data/model2_{min,mean,max}.csv` | radial profiles of the three Model 2 thermal scenarios |
| `data/model2_uncertainty.csv` | Model 2 refitted with each input at the edge of its range |
| `data/model3_{a,b,c}.csv` | radial profiles of the three BurnMan runs |

All CSV files are comma-separated with a single header row; units are part of the
column names (e.g. `pressure_Pa`, `radius_km`).

Optional: digitised literature profiles are added to the comparison figure
automatically. Put raw WebPlotDigitizer exports (horizontal axis first) in
`literature/wpd/` as `<source>_<density|pressure|gravity|temperature>.csv` and run

```bash
python replot_comparison.py
```

It converts them to `literature/<source>_<quantity>.csv` (`radius_km,value`, sorted)
and redraws `figures/fig_comparison.png` from the saved model profiles in seconds,
without rerunning the models.

## Reuse for another body

All planet-specific values are in one constants block at the top of
`mars_interior.py` and in the layer table `LAYERS2`. To model another rocky body,
change the radius, GM, MoI, layer boundaries and layer properties there.
The propagator (`propagate`), the equation of state (`eos`) and the
fitting routines are planet-independent.

## Main sources of the input data

- Sohl, Schubert & Spohn (2005), JGR Planets 110, E12008 – radius, GM, mean MoI
- Rivoldini et al. (2011), Icarus 213, 451–472 – alternative MoI, CMB conditions
- Knapmeyer-Endrun et al. (2021), Science 373, 438–443 – crust
- Khan et al. (2021), Science 373, 434–438 – lithosphere, mantle temperature
- Stähler et al. (2021), Science 373, 443–448 – transition zone, CMB conditions
- Khan et al. (2023), Nature 622, 718–723 – molten layer, core
- Samuel et al. (2023), Nature 622, 712–717 – molten layer, core temperature
- Le Maistre et al. (2023), Nature 619, 733–737 – core from nutation

The full list with the exact values is in `data/inputs.csv` and in the report.

