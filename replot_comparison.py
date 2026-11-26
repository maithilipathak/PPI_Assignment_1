"""
Redraw only the comparison figure (Q8) with digitised literature profiles,
without rerunning the models (Model 3 takes ~45 min).

Usage
-----
1. Run mars_interior.py once, so data/model1_mean.csv, data/model2_mean.csv
   and data/model3_c.csv exist.
2. Export each digitised curve from WebPlotDigitizer as CSV and save it in
   literature/wpd/ with the name

       <source>_<quantity>.csv     quantity = density | pressure | gravity | temperature

   e.g. literature/wpd/samuel2023_temperature.csv
        literature/wpd/samuel2023_density.csv

   WebPlotDigitizer writes the horizontal axis first. In Samuel et al. (2023)
   Fig. 1i,j the horizontal axis is the value (temperature or density) and the
   vertical axis is the planet radius in km, so the export is "value,radius".
   This script swaps the columns, sorts by radius and writes
   literature/<source>_<quantity>.csv as "radius_km,value".
   If your figure has radius on the horizontal axis, put the file directly in
   literature/ instead (columns radius_km,value).
3. python replot_comparison.py   ->  figures/fig_comparison.png
"""
import glob
import os
import numpy as np

import mars_interior as mi

UNITS = {"density": "density_kg_m3", "pressure": "pressure_GPa",
         "gravity": "gravity_m_s2", "temperature": "temperature_K"}


def convert_wpd_exports():
    os.makedirs("literature", exist_ok=True)
    for f in sorted(glob.glob("literature/wpd/*.csv")):
        name = os.path.basename(f)
        quantity = name[:-4].split("_")[-1]
        if quantity not in UNITS:
            print(f"skipped {f}: name must end in _density/_pressure/_gravity/_temperature")
            continue
        d = np.genfromtxt(f, delimiter=",", comments="#", invalid_raise=False)
        d = d[~np.isnan(d).any(axis=1)]                  # drop header / empty lines
        value, radius = d[:, 0], d[:, 1]
        order = np.argsort(radius)
        out = os.path.join("literature", name)
        np.savetxt(out, np.column_stack([radius[order], value[order]]), delimiter=",",
                   fmt="%.4f", header=f"radius_km,{UNITS[quantity]}  "
                   f"(digitised, converted from {f})", comments="# ")
        print(f"{f} -> {out}  ({len(d)} points, radius {radius.min():.0f}-{radius.max():.0f} km)")


def load(path, keys):
    d = np.genfromtxt(path, delimiter=",", names=True)
    out = {"r": d["radius_km"] * 1e3}
    for k, col in keys.items():
        out[k] = d[col]
    return out


if __name__ == "__main__":
    convert_wpd_exports()
    m1 = load("data/model1_mean.csv", {"rho": "density_kg_m3", "gg": "gravity_m_s2",
                                       "p": "pressure_Pa"})
    m2 = load("data/model2_mean.csv", {"rho": "density_kg_m3", "g": "gravity_m_s2",
                                       "p": "pressure_Pa", "T": "temperature_K"})
    m3 = load("data/model3_c.csv", {"rho": "density_kg_m3", "gg": "gravity_m_s2",
                                    "p": "pressure_Pa", "T": "temperature_K"})
    mi.comparison(m1, m2, m3)
    print("saved figures/fig_comparison.png")
