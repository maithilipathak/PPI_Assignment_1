"""
Print the report values that are derived from the saved model output rather
than printed by mars_interior.py itself (profile values at given radii, MoI
+-1 sigma refits, derived percentages). Runs in a few seconds.

Usage:  python report_values.py        (after one full run of mars_interior.py)
Output: printed and saved to figures/report_values.txt
"""
import io
import contextlib
import numpy as np

import mars_interior as mi

lines = []


def out(text=""):
    print(text)
    lines.append(text)


def profile(name):
    return np.genfromtxt(f"data/{name}.csv", delimiter=",", names=True)


def at(d, col, r_km):
    return float(np.interp(r_km, d["radius_km"], d[col]))


m2 = profile("model2_mean")
m2max = profile("model2_max")
r2800 = mi.R_MARS / 1e3 - 2800.0

out("=" * 70)
out("Values used in the report that are derived from the saved output")
out("=" * 70)

out("\n[A] Model 2 (mean) at 2800 km depth (radius %.1f km)" % r2800)
out(f"  pressure    = {at(m2, 'pressure_Pa', r2800)/1e9:.1f} GPa")
out(f"  temperature = {at(m2, 'temperature_K', r2800):.0f} K")

out("\n[B] Model 2 (mean) profile values used in the comparison with digitised literature")
for r in (1300, 1600, 2500):
    out(f"  r = {r} km: density = {at(m2, 'density_kg_m3', r):.0f} kg/m^3, "
        f"temperature = {at(m2, 'temperature_K', r):.0f} K")
mask = (m2["radius_km"] >= 2000) & (m2["radius_km"] <= 3200)
out(f"  mantle density range 2000-3200 km = {m2['density_kg_m3'][mask].min():.0f}-"
    f"{m2['density_kg_m3'][mask].max():.0f} kg/m^3")
for name, d in (("mean", m2), ("max", m2max)):
    m = (d["radius_km"] >= 500) & (d["radius_km"] <= 1600)
    out(f"  core temperature 500-1600 km ({name}) = {d['temperature_K'][m].min():.0f}-"
        f"{d['temperature_K'][m].max():.0f} K")

out("\n[C] Model 1 core density for other MoI values (r_core = 1675 km)")
moi_ref = mi.MOI_OBS
res = {}
with contextlib.redirect_stdout(io.StringIO()):
    for label, moi in (("Sohl -1 sigma", moi_ref - mi.MOI_ERR), ("Sohl +1 sigma", moi_ref + mi.MOI_ERR),
                       ("Rivoldini 0.3645", 0.3645)):
        mi.MOI_OBS = moi
        res[label] = mi.m1_fit(1675e3)[0]
mi.MOI_OBS = moi_ref
for label, rho in res.items():
    out(f"  {label:18s}: rho_core = {rho:.0f} kg/m^3")
half = (res["Sohl -1 sigma"] - res["Sohl +1 sigma"]) / 2
out(f"  half range over +-1 sigma = +-{half:.0f} kg/m^3")

out("\n[D] Model 1 solid-mantle variant: mantle densities (scale 0.9988)")
with contextlib.redirect_stdout(io.StringIO()):
    rho_c, s = mi.m1_fit(1830e3, bml=False)
out(f"  upper mantle = {mi.RHO_UM*s:.0f} kg/m^3, transition zone = {mi.RHO_TZ*s:.0f} kg/m^3")
with contextlib.redirect_stdout(io.StringIO()):
    r, dr = mi.make_grid(mi.N)
    M, g, p, moi = mi.propagate(r, mi.m1_density(r, 1830e3, rho_c, s, bml=False), dr)
out(f"  mass = {M[-1]/1e23:.4f}e23 kg, MoI = {moi:.4f}  (fitted exactly)")

out("\n[E] Derived percentages and gradients")
m3a = profile("model3_a")
out("  M3a mass excess = (6.90413 / 6.41691 - 1) = "
    f"{(6.90413e23 / mi.M_OBS - 1)*100:.1f} %   (masses from results.txt, Model 3 M3a)")
out(f"  M2 vs M3c mean core density: |6805 - 6758| / 6805 = {abs(6805-6758)/6805*100:.1f} %")
out(f"  M2 vs M3c central pressure:  |39.33 - 39.21| / 39.33 = {abs(39.33-39.21)/39.33*100:.1f} %")
out(f"  lithosphere gradient = q / k = 11.1 mW/m^2 / 4 W/m/K = {11.1e-3/4*1e3:.1f} K/km")
out(f"  M1 vs M2 mean core density: 6917 / 6805 - 1 = {(6917/6805-1)*100:.1f} %")
unc = np.genfromtxt("data/model2_uncertainty.csv", delimiter=",", names=True, dtype=None, encoding=None)
bml = [row["rho_core_mean_kg_m3"] for row in unc if "molten" in str(row["case"])]
out(f"  molten-layer runs: max change of mean core density = "
    f"{max(abs(b-6805) for b in bml)/6805*100:.2f} %  (runs 'molten layer ...' in results.txt)")
for label, rho0 in (("min", 5752), ("mean", 5790), ("max", 5980)):
    out(f"  M2 {label}: rho0_core {rho0} is {(1-rho0/7019)*100:.1f} % below liquid Fe (7019 kg/m^3 at 1811 K)")

with open("figures/report_values.txt", "w") as fh:
    fh.write("\n".join(lines))
