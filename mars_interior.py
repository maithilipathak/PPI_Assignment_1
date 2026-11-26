"""
AE4893 Physics of Planetary Interiors - Assignment 1 (2026)



Run:   python mars_interior.py
Needs: numpy, scipy, matplotlib, burnman, numba
       On Python 3.13, "pip install burnman" fails because it pulls numba 0.59.
       Install in two steps instead (tested: Python 3.13, numba 0.68,
       numpy 2.5, burnman 2.1):
           python -m pip install numpy scipy matplotlib numba cvxpy sympy
           python -m pip install burnman --no-deps

All figures go to ./figures/, all numbers used in the report to
./figures/results.txt.


"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, brentq

import time
import csv

OUT = "figures"        # figures + results.txt
DATA = "data"          # machine-readable profiles and inputs (CSV)
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)


def save_profile(name, r, **cols):
    """Write a radial profile to data/<name>.csv (radius in km, SI otherwise)."""
    keys = list(cols)
    with open(f"{DATA}/{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["radius_km"] + keys)
        step = max(1, len(r) // 2000)                 # keep files small
        idx = list(range(0, len(r), step))
        if idx[-1] != len(r) - 1:
            idx.append(len(r) - 1)
        for i in idx:
            w.writerow([f"{r[i]/1e3:.4f}"] + [f"{cols[k][i]:.6g}" for k in keys])
RESULTS = []


def log(text=""):
    print(text)
    RESULTS.append(str(text))


plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


# Observations of Mars (Data, part C of the assignment)

G = 6.6743e-11
R_MARS = 3389.5e3            # mean radius (m), +-0.2 km (Sohl et al. 2005, Table 1)
GM = 42828.3719e9            # m^3/s^2 (Sohl et al. 2005, Table 1)
M_OBS = GM / G               # 6.4169e23 kg; uncertainty dominated by G (2.2e-5)
M_ERR = M_OBS * 2.2e-5
MOI_OBS = 0.3635             # mean MoI factor (Sohl et al. 2005); Rivoldini et al.
                             # 2011 use 0.3645 +- 0.0005
MOI_ERR = 0.0012
T_SURF = 210.0               # mean surface temperature (K)
G_SURF_OBS = GM / R_MARS ** 2


# Literature values used as inputs 

T_POT = 1650.0               # mantle potential temperature (K): 1600-1700 K,
                             #   Khan et al. 2021 (Science 373, 434)
R_LID = R_MARS - 500e3       # base of the stagnant lid: 400-600 km depth,
                             #   Khan et al. 2021
R_CRUST = R_MARS - 50e3      # crust: 39-72 km average for the thick-crust model,
                             #   Knapmeyer-Endrun et al. 2021 (Science 373, 438)
R_TZ = R_MARS - 1050e3       # olivine -> wadsleyite at ~1050 km depth,
                             #   Staehler et al. 2021 (Science 373, 443)
D_BML = 150e3                # molten basal layer: 150 +- 15 km thick,
RHO_BML = 4050.0             #   4.05 +- 0.05 g/cm^3, Khan et al. 2023 (Nature 622, 718)

# Least-known parameter: core radius. With a molten basal layer:
#   1675 +- 30 km (Khan et al. 2023), 1650 +- 20 km (Samuel et al. 2023)
R_CORE_CASES = {"min": 1645e3, "mean": 1675e3, "max": 1705e3}

# Core-mantle boundary temperatures (K) from the literature, min / mean / max.
# converted to centre (r = 0) temperatures with the core adiabat.
#   ~1900-2000 K  Staehler et al. 2021 (solid lower mantle)
#   2100 K        Khan et al. 2023 (CMB condition used for their AIMD runs)
#   ~2840 K       Samuel et al. 2023 (present-day core temperature with a BML)
T_CMB_CASES = {"min": 1950.0, "mean": 2100.0, "max": 2840.0}


# Euler propagator

def make_grid(n):
    r = np.linspace(0.0, R_MARS, n + 1)
    return r, r[1] - r[0]


def propagate(r, rho, dr):
    """Explicit Euler for the partials of the lecture slides.
       dM/dr = 4 pi r^2 rho        from the centre, M(0) = 0
       g     = G M / r^2
       dp/dr = -rho g              from the surface, p(R) = 0"""
    dM = 4 * np.pi * rho * r ** 2 * dr
    M = np.concatenate(([0.0], np.cumsum(dM[:-1])))          # M_{n+1} = M_n + dM_n
    g = np.zeros_like(r)
    g[1:] = G * M[1:] / r[1:] ** 2
    dp = rho * g * dr
    p = np.concatenate((np.cumsum(dp[::-1][:-1])[::-1], [0.0]))  # p_{n-1} = p_n + dp_n
    I = 8 * np.pi / 3 * np.sum(rho * r ** 4) * dr
    moi = I / (M[-1] * R_MARS ** 2)
    return M, g, p, moi


def verification():
    """Test 1: homogeneous sphere   M = 4/3 pi rho r^3, g = 4/3 pi G rho r,
                                    p = 2/3 pi G rho^2 (R^2 - r^2), MoI = 0.4
       Test 2: two-layer sphere (core + mantle) with a density jump, which
               tests the propagator across a layer boundary."""
    
    log(" CODE VERIFICATION - analytical solutions")
    
    rho0 = M_OBS / (4 / 3 * np.pi * R_MARS ** 3)
    log(f"Test 1: homogeneous sphere, mean density of Mars = {rho0:.1f} kg/m^3")
    ns = [30, 100, 300, 1000, 3000, 10000, 30000, 100000]
    steps_km, e1 = [], {"M": [], "g": [], "p": [], "I": []}
    for n in ns:
        r, dr = make_grid(n)
        M, g, p, moi = propagate(r, np.full_like(r, rho0), dr)
        Ma = 4 / 3 * np.pi * rho0 * r ** 3
        ga = 4 / 3 * np.pi * G * rho0 * r
        pa = 2 / 3 * np.pi * G * rho0 ** 2 * (R_MARS ** 2 - r ** 2)
        steps_km.append(dr / 1e3)
        e1["M"].append(abs(M[-1] - Ma[-1]) / Ma[-1])
        e1["g"].append(np.max(np.abs(g - ga)) / ga[-1])
        e1["p"].append(abs(p[0] - pa[0]) / pa[0])
        e1["I"].append(abs(moi - 0.4) / 0.4)
        log(f"  N={n:6d}  dr={dr/1e3:8.3f} km   rel.err M={e1['M'][-1]:.2e}  "
            f"g={e1['g'][-1]:.2e}  p_c={e1['p'][-1]:.2e}  MoI={e1['I'][-1]:.2e}")

    a_c, rho_c, rho_m = 1675e3, 6900.0, 3500.0
    log(f"\nTest 2: two-layer sphere, core {a_c/1e3:.0f} km / {rho_c:.0f} kg/m^3, "
        f"mantle {rho_m:.0f} kg/m^3")
    Ma2 = 4 / 3 * np.pi * (rho_c * a_c ** 3 + rho_m * (R_MARS ** 3 - a_c ** 3))
    Ia2 = 8 * np.pi / 15 * (rho_c * a_c ** 5 + rho_m * (R_MARS ** 5 - a_c ** 5))
    moi_a2 = Ia2 / (Ma2 * R_MARS ** 2)
    p_a = 4 / 3 * np.pi * G * rho_m * (rho_m * (R_MARS ** 2 - a_c ** 2) / 2
                                       + (rho_c - rho_m) * a_c ** 3 * (1 / a_c - 1 / R_MARS))
    p_c2 = p_a + 2 / 3 * np.pi * G * rho_c ** 2 * a_c ** 2
    log(f"  analytical: M = {Ma2:.5e} kg, MoI = {moi_a2:.5f}, p_CMB = {p_a/1e9:.3f} GPa, "
        f"p_c = {p_c2/1e9:.3f} GPa")
    e2 = {"M": [], "p": [], "I": [], "pcmb": []}
    for n in ns:
        r, dr = make_grid(n)
        rho = np.where(r <= a_c, rho_c, rho_m)
        M, g, p, moi = propagate(r, rho, dr)
        e2["M"].append(abs(M[-1] - Ma2) / Ma2)
        e2["I"].append(abs(moi - moi_a2) / moi_a2)
        e2["p"].append(abs(p[0] - p_c2) / p_c2)
        e2["pcmb"].append(abs(np.interp(a_c, r, p) - p_a) / p_a)
        log(f"  N={n:6d}  rel.err M={e2['M'][-1]:.2e}  p_CMB={e2['pcmb'][-1]:.2e}  "
            f"p_c={e2['p'][-1]:.2e}  MoI={e2['I'][-1]:.2e}")
    # observed order of convergence (slope of log error vs log step)
    order = np.polyfit(np.log(steps_km[2:]), np.log(e2["M"][2:]), 1)[0]
    order1 = np.polyfit(np.log(steps_km[2:]), np.log(e1["M"][2:]), 1)[0]
    log(f"\nobserved order of convergence: test 1 = {order1:.2f}, test 2 = {order:.2f} "
        f"(Euler: 1)")
    # run time of one structure integration at the chosen resolution
    r, dr = make_grid(10000)
    t0 = time.perf_counter()
    for _ in range(100):
        propagate(r, np.full_like(r, rho0), dr)
    log(f"run time of one propagation with N = 10 000: "
        f"{(time.perf_counter()-t0)/100*1e3:.2f} ms")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, lab in [("M", "mass"), ("g", "gravity"), ("p", "central pressure"), ("I", "MoI")]:
        ax[0].loglog(steps_km, e1[k], "o-", label=lab)
    for k, lab in [("M", "mass"), ("pcmb", "CMB pressure"), ("p", "central pressure"),
                   ("I", "MoI")]:
        ax[1].loglog(steps_km, e2[k], "o-", label=lab)
    for a_, t in zip(ax, ["Test 1: homogeneous sphere", "Test 2: two-layer sphere"]):
        a_.axhline(1e-4, color="k", ls=":", lw=1)
        a_.axvline(R_MARS / 1e3 / 10000, color="tab:red", ls="--", lw=1,
                   label="chosen step (N = 10 000)")
        a_.set_xlabel("Radial step $\\Delta r$ (km)")
        a_.set_ylabel("Relative error")
        a_.set_title(t, fontsize=10)
        a_.legend(fontsize=7)
    fig.suptitle(f"Euler propagator vs analytical solutions (observed order {order:.2f})")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_verification.png", dpi=300)
    plt.close(fig)


N = 10000   # chosen number of steps (dr = 0.34 km, relative error < 1e-4)


# MODEL 1 - homogeneous layers

# average densities from composition (kg/m^3); mantle layers are scaled by s
RHO_CRUST = 2900.0      # basaltic crust; <= 3100 kg/m^3 for the thick-crust model
                        #   (Knapmeyer-Endrun et al. 2021)
RHO_UM = 3450.0         # olivine + pyroxene, Mg# 0.75 (Dreibus & Waenke 1985)
RHO_TZ = 3750.0         # wadsleyite / ringwoodite + garnet


def m1_density(r, r_core, rho_core, s, bml=True):
    r_bml = r_core + D_BML if bml else r_core
    rho = np.where(r > R_CRUST, RHO_CRUST,
          np.where(r > R_TZ, RHO_UM * s,
          np.where(r > r_bml, RHO_TZ * s,
          np.where(r > r_core, RHO_BML, rho_core))))
    return rho.astype(float)


def m1_fit(r_core, bml=True, n=N):
    """Fit core density and mantle scale factor to mass and MoI exactly."""
    r, dr = make_grid(n)

    def eqs(x):
        M, g, p, moi = propagate(r, m1_density(r, r_core, x[0] * 1e3, x[1], bml), dr)
        return [(M[-1] - M_OBS) / M_OBS, (moi - MOI_OBS) / MOI_OBS]

    sol = fsolve(eqs, [6.5, 1.0], xtol=1e-12)
    return sol[0] * 1e3, sol[1]


def model1():
    
    log(" MODEL 1 - homogeneous layers incl. molten basal layer (BML)")
    log("    least-known parameter = core radius")
    
    r, dr = make_grid(N)
    out = {}
    fig, ax = plt.subplots(2, 2, figsize=(9, 7))
    cols = {"min": "tab:blue", "mean": "tab:green", "max": "tab:red"}
    for case, rc in R_CORE_CASES.items():
        rho_c, s = m1_fit(rc)
        rho = m1_density(r, rc, rho_c, s)
        M, g, p, moi = propagate(r, rho, dr)
        i_cmb = np.searchsorted(r, rc)
        i_bml = np.searchsorted(r, rc + D_BML)
        out[case] = dict(rc=rc, rho_c=rho_c, s=s, rho_um=RHO_UM * s, rho_tz=RHO_TZ * s,
                         M=M[-1], moi=moi, g=g[-1], pc=p[0], pcmb=p[i_cmb], pbml=p[i_bml],
                         r=r, rho=rho, gg=g, p=p)
        log(f"\n{case:4s}: r_core = {rc/1e3:.0f} km (BML top {(rc+D_BML)/1e3:.0f} km) -> "
            f"rho_core = {rho_c:.0f} kg/m^3, mantle scale = {s:.4f} "
            f"(UM {RHO_UM*s:.0f}, TZ {RHO_TZ*s:.0f} kg/m^3)")
        log(f"      M = {M[-1]/1e23:.5f}e23 kg, MoI = {moi:.5f}, g_s = {g[-1]:.4f} m/s^2, "
            f"P_top-BML = {p[i_bml]/1e9:.2f} GPa, P_CMB = {p[i_cmb]/1e9:.2f} GPa, "
            f"P_c = {p[0]/1e9:.2f} GPa, core mass fraction = "
            f"{4/3*np.pi*rc**3*rho_c/M[-1]:.3f}")
        save_profile(f"model1_{case}", r, density_kg_m3=rho, mass_kg=M,
                     gravity_m_s2=g, pressure_Pa=p)
        lab = f"{case}: $r_c$ = {rc/1e3:.0f} km"
        rk = r / 1e3
        ax[0, 0].plot(rk, rho, color=cols[case], label=lab)
        ax[0, 1].plot(rk, M, color=cols[case])
        ax[1, 0].plot(rk, g, color=cols[case])
        ax[1, 1].plot(rk, p / 1e9, color=cols[case])

    # solid-mantle variant (no BML) for comparison with the 2021 interpretation
    for rc in (1830e3,):
        rho_c, s = m1_fit(rc, bml=False)
        M, g, p, moi = propagate(r, m1_density(r, rc, rho_c, s, bml=False), dr)
        out["solid"] = dict(rc=rc, rho_c=rho_c, s=s, moi=moi, M=M[-1], pc=p[0],
                            pcmb=p[np.searchsorted(r, rc)])
        log(f"\nsolid mantle (no BML), r_core = {rc/1e3:.0f} km -> rho_core = {rho_c:.0f}, "
            f"mantle scale = {s:.4f}, P_CMB = {out['solid']['pcmb']/1e9:.2f} GPa, "
            f"P_c = {p[0]/1e9:.2f} GPa, core mass fraction = "
            f"{4/3*np.pi*rc**3*rho_c/M[-1]:.3f}")

    for t, i, j in [("Density (kg/m$^3$)", 0, 0), ("Enclosed mass (kg)", 0, 1),
                    ("Gravity (m/s$^2$)", 1, 0), ("Pressure (GPa)", 1, 1)]:
        ax[i, j].set_ylabel(t)
        ax[i, j].set_xlabel("Radius (km)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Model 1: three fitted models with a molten basal layer")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_model1_profiles.png", dpi=300)
    plt.close(fig)

    # ---- sensitivity study: vary core radius with densities of the mean model
    log("\nSensitivity (densities of the mean model fixed, core radius varied, "
        "BML moves with the core):")
    mean = out["mean"]
    rcs = np.linspace(1500e3, 1900e3, 41)
    Ms, Is = [], []
    for rc in rcs:
        M, g, p, moi = propagate(r, m1_density(r, rc, mean["rho_c"], mean["s"]), dr)
        Ms.append(M[-1]); Is.append(moi)
    Ms, Is = np.array(Ms), np.array(Is)
    dM = np.gradient(Ms, rcs / 1e3)
    dI = np.gradient(Is, rcs / 1e3)
    k = np.argmin(abs(rcs - mean["rc"]))
    log(f"  dM/dr_c   = {dM[k]:.3e} kg per km  ({dM[k]/M_OBS*100:.4f} % per km)")
    log(f"  dMoI/dr_c = {dI[k]:.3e} per km")
    log(f"  core radius change that moves the MoI by its 1-sigma error: "
        f"{MOI_ERR/abs(dI[k]):.1f} km")
    out["sens"] = dict(dM=dM[k], dI=dI[k])
    rho_fit_bml = [m1_fit(rc)[0] for rc in rcs]
    rho_fit_solid = [m1_fit(rc, bml=False)[0] for rc in rcs]

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
    ax[0].plot(rcs / 1e3, Ms / 1e23, "k")
    ax[0].axhspan((M_OBS - M_ERR) / 1e23, (M_OBS + M_ERR) / 1e23, color="tab:green", alpha=0.3)
    ax[0].axhline(M_OBS / 1e23, color="tab:green", label="observed")
    ax[0].set_ylabel("Mass ($10^{23}$ kg)")
    ax[1].plot(rcs / 1e3, Is, "k")
    ax[1].axhspan(MOI_OBS - MOI_ERR, MOI_OBS + MOI_ERR, color="tab:green", alpha=0.3,
                  label="observed $\\pm1\\sigma$")
    ax[1].set_ylabel("MoI factor")
    ax[2].plot(rcs / 1e3, rho_fit_bml, "k", label="M1 with molten layer")
    ax[2].plot(rcs / 1e3, rho_fit_solid, "k--", label="M1 solid mantle")
    lit = [("Khan+ 2023 (BML)", 1675, 30, 6650, 100, "s", "tab:red"),
           ("Samuel+ 2023 (BML)", 1650, 20, 6470, 60, "D", "tab:orange"),
           ("Samuel+ 2023 (no BML)", 1820, 10, 6130, 30, "D", "tab:blue"),
           ("Stähler+ 2021 (solid)", 1830, 40, 6000, 300, "o", "tab:cyan"),
           ("Le Maistre+ 2023 (solid)", 1835, 55, 6122, 168, "^", "tab:purple")]
    for name, rc, erc, rh, erh, mk, c in lit:
        ax[2].errorbar(rc, rh, xerr=erc, yerr=erh, fmt=mk, color=c, capsize=3, label=name)
    ax[2].set_ylabel("Core density (kg/m$^3$)")
    for a in ax:
        a.set_xlabel("Core radius (km)")
        for case, rc in R_CORE_CASES.items():
            a.axvline(rc / 1e3, color="grey", ls=":", lw=1)
    ax[1].legend(fontsize=8)
    ax[2].legend(fontsize=6, loc="upper right")
    ax[0].set_title("Fixed densities", fontsize=10)
    ax[1].set_title("Fixed densities", fontsize=10)
    ax[2].set_title("Refitted for every radius", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_model1_sensitivity.png", dpi=300)
    plt.close(fig)
    return out



# MODEL 2 - thermal model + equation of state

LAYERS2 = [
    dict(name="Crust", comp="basalt", k=3.0, cp=1000,
         alpha=3.0e-5, eta=1e25, K0=75, Kp=4.0, rho0=2900, T0=300, fit=None),
    dict(name="Lithosphere", comp="ol + px (Mg# 0.75)", k=4.0, cp=1200,
         alpha=3.0e-5, eta=1e24, K0=128, Kp=4.3, rho0=3400, T0=300, fit="mantle"),
    dict(name="Upper mantle", comp="ol + px (Mg# 0.75)", k=4.0, cp=1200,
         alpha=3.0e-5, eta=5e20, K0=128, Kp=4.3, rho0=3400, T0=300, fit="mantle"),
    dict(name="Transition zone", comp="wads/ring + gt", k=4.0, cp=1200,
         alpha=2.5e-5, eta=5e20, K0=170, Kp=4.3, rho0=3650, T0=300, fit="mantle"),
    dict(name="Molten layer", comp="FeO-rich silicate melt", k=2.0, cp=1500,
         alpha=5.0e-5, eta=1.0, K0=30, Kp=6.0, rho0=3200, T0=2000, fit="bml"),
    dict(name="Core", comp="liquid Fe-Ni-S alloy", k=25.0, cp=780,
         alpha=4.0e-5, eta=1e-2, K0=100, Kp=4.7, rho0=6000, T0=1811, fit="core"),
]
RA_CRIT = 1000.0


def layer_edges(r_core):
    rb = r_core + D_BML
    return [(R_CRUST, R_MARS), (R_LID, R_CRUST), (R_TZ, R_LID), (rb, R_TZ),
            (r_core, rb), (0.0, r_core)]


def layer_idx(r, r_core):
    idx = np.zeros(len(r), dtype=int)
    for i, (ri, ro) in enumerate(layer_edges(r_core)):
        idx[(r >= ri) & (r <= ro)] = i
    return idx


def rayleigh(r, rho, g, r_core, dT_guess):
    res = []
    for i, ((ri, ro), L) in enumerate(zip(layer_edges(r_core), LAYERS2)):
        m = (r >= ri) & (r <= ro)
        rho_m, g_m, D = rho[m].mean(), g[m].mean(), ro - ri
        kappa = L["k"] / (rho_m * L["cp"])
        Ra = L["alpha"] * g_m * rho_m * dT_guess[i] * D ** 3 / (kappa * L["eta"])
        res.append(dict(name=L["name"], g=g_m, rho=rho_m, D=D, kappa=kappa,
                        dT=dT_guess[i], Ra=Ra,
                        mode="convective" if Ra > RA_CRIT else "conductive"))
    return res


def temperature_model(r, g, r_core, T_cmb, delta_b):
    """Stagnant lid (two conductive layers, continuous heat flux) over an
    adiabatic mantle; a conductive thermal boundary layer (TBL) of thickness
    delta_b at the base of the solid mantle; an adiabatic, convecting molten
    layer and core. The core adiabat is integrated inward from T_cmb, which
    gives the centre temperature."""
    T = np.zeros_like(r)
    dr = r[1] - r[0]
    Lc, Ll = LAYERS2[0], LAYERS2[1]
    Dc, Dl = R_MARS - R_CRUST, R_CRUST - R_LID
    q = (T_POT - T_SURF) / (Dc / Lc["k"] + Dl / Ll["k"])        # lid heat flux
    T_cb = T_SURF + q * Dc / Lc["k"]
    lid_c = r >= R_CRUST
    lid_l = (r >= R_LID) & (r < R_CRUST)
    T[lid_c] = T_SURF + (T_cb - T_SURF) * (R_MARS - r[lid_c]) / Dc
    T[lid_l] = T_cb + (T_POT - T_cb) * (R_CRUST - r[lid_l]) / Dl
    r_b = r_core + D_BML
    i_lid = np.searchsorted(r, R_LID)
    i_cmb = np.searchsorted(r, r_core)
    i_b = np.searchsorted(r, r_b)
    i_tbl = np.searchsorted(r, r_b + delta_b)
    # mantle adiabat downward from the base of the lid
    T[i_lid] = T_POT
    for n in range(i_lid, i_tbl, -1):
        L = LAYERS2[2] if r[n] > R_TZ else LAYERS2[3]
        T[n - 1] = T[n] + L["alpha"] * g[n] * T[n] / L["cp"] * dr
    # core adiabat inward from the CMB
    Lk, Lb = LAYERS2[5], LAYERS2[4]
    T[i_cmb] = T_cmb
    for n in range(i_cmb, 0, -1):
        T[n - 1] = T[n] + Lk["alpha"] * g[n] * T[n] / Lk["cp"] * dr
    # molten-layer adiabat outward from the CMB (both liquids: no TBL between)
    for n in range(i_cmb, i_b):
        T[n + 1] = T[n] - Lb["alpha"] * g[n] * T[n] / Lb["cp"] * dr
    # TBL at the base of the solid mantle: linear between BML top and adiabat
    T_btop, T_mb = T[i_b], T[i_tbl]
    w = (r[i_b:i_tbl + 1] - r_b) / max(delta_b, dr)
    T[i_b:i_tbl + 1] = T_btop + (T_mb - T_btop) * w
    return T, q, T_btop, T_mb


def eos(p, T, L, rho0):
    """Murnaghan isothermal compression + thermal expansion"""
    return rho0 * (1 + L["Kp"] * p / (L["K0"] * 1e9)) ** (1 / L["Kp"]) * \
        np.exp(-L["alpha"] * (T - L["T0"]))


def m2_solve(r, dr, r_core, T_cmb, s, rho0_core, delta_b, max_iter=60, tol=1e-9):
    """self-consistent p-g-T-rho iteration for given parameters"""
    idx = layer_idx(r, r_core)
    rho = np.array([LAYERS2[i]["rho0"] for i in idx], dtype=float)
    rho[idx == 4] = RHO_BML
    w = r ** 2
    pc_old = None
    for it in range(max_iter):
        M, g, p, moi = propagate(r, rho, dr)
        T, q, Tbtop, Tmb = temperature_model(r, g, r_core, T_cmb, delta_b)
        rho_new = np.empty_like(rho)
        for i, L in enumerate(LAYERS2):
            m = idx == i
            r0 = L["rho0"]
            if L["fit"] == "mantle":
                r0 = L["rho0"] * s
            elif L["fit"] == "core":
                r0 = rho0_core
            rho_new[m] = eos(p[m], T[m], L, r0)
            if L["fit"] == "bml":      # shape from the EoS, mean from seismology
                rho_new[m] *= RHO_BML / (np.sum(rho_new[m] * w[m]) / np.sum(w[m]))
        rho = rho_new
        if pc_old is not None and abs(p[0] - pc_old) / pc_old < tol:
            break
        pc_old = p[0]
    M, g, p, moi = propagate(r, rho, dr)
    return dict(rho=rho, M=M, g=g, p=p, T=T, moi=moi, q=q, Tbtop=Tbtop, Tmb=Tmb,
                iters=it + 1)


def m2_fit_case(r, dr, r_core, Tcmb, rho_m, g_m, kappa_m):
    """Fit core reference density and mantle scale to M and MoI, iterating the
    thickness of the thermal boundary layer above the molten layer."""
    D_m = R_LID - (r_core + D_BML)
    delta_b = 100e3
    for _ in range(8):
        def eqs(x, delta_b=delta_b):
            sol = m2_solve(r, dr, r_core, Tcmb, x[1], x[0] * 1e3, delta_b)
            return [(sol["M"][-1] - M_OBS) / M_OBS, (sol["moi"] - MOI_OBS) / MOI_OBS]
        x = fsolve(eqs, [5.8, 1.0], xtol=1e-10)
        sol = m2_solve(r, dr, r_core, Tcmb, x[1], x[0] * 1e3, delta_b)
        dT_tbl = max(sol["Tbtop"] - sol["Tmb"], 1.0)
        L = LAYERS2[2]
        Ra_m = L["alpha"] * g_m * rho_m * dT_tbl * D_m ** 3 / (kappa_m * L["eta"])
        delta_new = min(D_m * (RA_CRIT / Ra_m) ** (1 / 3), 0.5 * D_m)
        converged = abs(delta_new - delta_b) < 1e3
        delta_b = delta_new
        if converged:
            break
    sol = m2_solve(r, dr, r_core, Tcmb, x[1], x[0] * 1e3, delta_b)
    return sol, x, delta_b


def m2_uncertainty(r_core, T_cmb):
    """One-at-a-time variation of the literature inputs of Model 2 within their
    published ranges; every run is refitted to M and MoI."""
    log("\n Model 2 parameter-uncertainty runs (mean T_CMB, refitted each time) ")
    g_ = globals()
    base = {k: g_[k] for k in ("T_POT", "R_LID", "D_BML", "RHO_BML", "R_CRUST")}
    cases = [("reference", {}),
             ("Tp 1600 K", {"T_POT": 1600.0}), ("Tp 1700 K", {"T_POT": 1700.0}),
             ("lid 400 km", {"R_LID": R_MARS - 400e3}), ("lid 600 km", {"R_LID": R_MARS - 600e3}),
             ("molten layer 135 km", {"D_BML": 135e3}), ("molten layer 165 km", {"D_BML": 165e3}),
             ("molten layer 4000 kg/m3", {"RHO_BML": 4000.0}),
             ("molten layer 4100 kg/m3", {"RHO_BML": 4100.0}),
             ("crust 40 km", {"R_CRUST": R_MARS - 40e3}), ("crust 70 km", {"R_CRUST": R_MARS - 70e3})]
    rows = []
    r, dr = make_grid(N)
    for name, change in cases:
        g_.update(base); g_.update(change)
        rho_c1, s1 = m1_fit(r_core)
        rho1 = m1_density(r, r_core, rho_c1, s1)
        _, g1, _, _ = propagate(r, rho1, dr)
        ra = rayleigh(r, rho1, g1, r_core, [1440, 1440, 200, 200, 50, 50])
        rho_m = np.mean([ra[2]["rho"], ra[3]["rho"]])
        g_m = np.mean([ra[2]["g"], ra[3]["g"]])
        kappa_m = np.mean([ra[2]["kappa"], ra[3]["kappa"]])
        sol, x, delta_b = m2_fit_case(r, dr, r_core, T_cmb, rho_m, g_m, kappa_m)
        i_c = np.searchsorted(r, r_core)
        rc_mean = np.sum(sol["rho"][:i_c] * r[:i_c] ** 2) / np.sum(r[:i_c] ** 2)
        row = dict(case=name, rho_core_mean=rc_mean, rho0_core=x[0] * 1e3, scale=x[1],
                   pc=sol["p"][0] / 1e9, pcmb=sol["p"][i_c] / 1e9, Tc=sol["T"][0],
                   moi=sol["moi"], M=sol["M"][-1])
        rows.append(row)
        log(f"  {name:24s} mean rho_core = {rc_mean:6.0f}  rho0_core = {x[0]*1e3:6.0f}  "
            f"mantle scale = {x[1]:.4f}  P_c = {row['pc']:.2f} GPa  P_CMB = {row['pcmb']:.2f} GPa  "
            f"T_c = {row['Tc']:.0f} K  (M err {abs(row['M']-M_OBS)/M_OBS:.1e}, "
            f"MoI {row['moi']:.5f})")
    g_.update(base)
    units = {"case": "case", "rho_core_mean": "rho_core_mean_kg_m3",
             "rho0_core": "rho0_core_kg_m3", "scale": "mantle_scale_factor",
             "pc": "p_centre_GPa", "pcmb": "p_cmb_GPa", "Tc": "T_centre_K",
             "moi": "moi_factor", "M": "mass_kg"}
    with open(f"{DATA}/model2_uncertainty.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([units[k] for k in rows[0]])
        for row in rows:
            w.writerow([row[k] for k in rows[0]])
    span = [x["rho_core_mean"] for x in rows]
    log(f"  range of mean core density: {min(span):.0f} - {max(span):.0f} kg/m^3")
    return rows


def model2(r_core):
    
    log(f"MODEL 2 - thermal structure + EoS (core radius {r_core/1e3:.0f} km, "
        f"molten layer {D_BML/1e3:.0f} km)")
    
    r, dr = make_grid(N)
    r_b = r_core + D_BML
    rho_c1, s1 = m1_fit(r_core)
    rho1 = m1_density(r, r_core, rho_c1, s1)
    M1, g1, p1, _ = propagate(r, rho1, dr)
    dT_guess = [T_POT - T_SURF, T_POT - T_SURF, 200.0, 200.0, 50.0, 50.0]
    ra = rayleigh(r, rho1, g1, r_core, dT_guess)
    log("\nRayleigh numbers (Ra_crit = 1000):")
    for x in ra:
        log(f"  {x['name']:16s} D={x['D']/1e3:7.1f} km  rho={x['rho']:6.0f}  g={x['g']:.2f}  "
            f"kappa={x['kappa']:.2e}  dT={x['dT']:6.0f} K  Ra={x['Ra']:.2e}  {x['mode']}")
    rho_m = np.mean([ra[2]["rho"], ra[3]["rho"]])
    g_m = np.mean([ra[2]["g"], ra[3]["g"]])
    kappa_m = np.mean([ra[2]["kappa"], ra[3]["kappa"]])
    log("\nThermal boundary layer at the base of the solid mantle: "
        "delta = D (Ra_c/Ra)^(1/3)")

    out = {}
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    cols = {"min": "tab:blue", "mean": "tab:green", "max": "tab:red"}
    for case, Tcmb in T_CMB_CASES.items():
        sol, x, delta_b = m2_fit_case(r, dr, r_core, Tcmb, rho_m, g_m, kappa_m)
        sol = m2_solve(r, dr, r_core, Tcmb, x[1], x[0] * 1e3, delta_b)
        i_cmb = np.searchsorted(r, r_core)
        i_b = np.searchsorted(r, r_b)
        m_b = (r >= r_core) & (r <= r_b)
        out[case] = dict(Tcmb=Tcmb, Tc=sol["T"][0], rho0_core=x[0] * 1e3, s=x[1],
                         delta=delta_b, dT_tbl=sol["Tbtop"] - sol["Tmb"], **sol,
                         pcmb=sol["p"][i_cmb], pb=sol["p"][i_b],
                         p_bml_mean=np.sum(sol["p"][m_b] * r[m_b] ** 2) / np.sum(r[m_b] ** 2),
                         r=r)
        rho_core_mean = np.sum(sol['rho'][:i_cmb] * r[:i_cmb] ** 2) / np.sum(r[:i_cmb] ** 2)
        out[case]["rho_core_mean"] = rho_core_mean
        log(f"\n{case:4s}: T_CMB = {Tcmb:.0f} K  ->  T_centre = {sol['T'][0]:.0f} K")
        log(f"  fitted: rho0_core = {x[0]*1e3:.0f} kg/m^3 (at 0 GPa, 1811 K), mantle scale = "
            f"{x[1]:.4f} (rho0 UM = {3400*x[1]:.0f}, TZ = {3650*x[1]:.0f})")
        log(f"  converged in {sol['iters']} iterations")
        log(f"  M = {sol['M'][-1]/1e23:.5f}e23 kg, MoI = {sol['moi']:.5f}, "
            f"g_s = {sol['g'][-1]:.4f}")
        log(f"  P_top-BML = {sol['p'][i_b]/1e9:.2f} GPa, P_CMB = {sol['p'][i_cmb]/1e9:.2f} GPa, "
            f"P_c = {sol['p'][0]/1e9:.2f} GPa")
        log(f"  T top of molten layer = {sol['Tbtop']:.0f} K, mantle above TBL = "
            f"{sol['Tmb']:.0f} K, TBL jump = {sol['Tbtop']-sol['Tmb']:.0f} K, "
            f"TBL thickness = {delta_b/1e3:.1f} km")
        log(f"  lid heat flux = {sol['q']*1e3:.1f} mW/m^2")
        log(f"  core density {sol['rho'][i_cmb-1]:.0f} (CMB) - {sol['rho'][0]:.0f} (centre), "
            f"mean {rho_core_mean:.0f} kg/m^3;  molten layer "
            f"{sol['rho'][m_b].min():.0f}-{sol['rho'][m_b].max():.0f} kg/m^3")
        save_profile(f"model2_{case}", r, density_kg_m3=sol["rho"], mass_kg=sol["M"],
                     gravity_m_s2=sol["g"], pressure_Pa=sol["p"], temperature_K=sol["T"])
        rk = r / 1e3
        lab = f"$T_{{CMB}}$ = {Tcmb:.0f} K"
        ax[0, 0].plot(rk, sol["rho"], color=cols[case], label=lab)
        ax[0, 1].plot(rk, sol["p"] / 1e9, color=cols[case])
        ax[0, 2].plot(rk, sol["g"], color=cols[case])
        ax[1, 0].plot(rk, sol["T"], color=cols[case], label=lab)
    for t, (i, j) in [("Density (kg/m$^3$)", (0, 0)), ("Pressure (GPa)", (0, 1)),
                      ("Gravity (m/s$^2$)", (0, 2)), ("Temperature (K)", (1, 0))]:
        ax[i, j].set_ylabel(t)
        ax[i, j].set_xlabel("Radius (km)")
    ax[0, 0].legend(fontsize=8)
    a = ax[1, 1]
    comp_cols = ["#c8a27a", "#8fbc8f", "#d9603b", "#a83c2a", "#f2b134", "#7a7a7a"]
    for (ri, ro), L, c in zip(layer_edges(r_core), LAYERS2, comp_cols):
        a.axvspan(ri / 1e3, ro / 1e3, color=c, alpha=0.85)
        if ro - ri > 200e3:
            a.text((ri + ro) / 2e3, 0.5, f"{L['name']}\n{L['comp']}", rotation=90,
                   ha="center", va="center", fontsize=7)
    a.annotate("Molten layer\nFeO-rich melt", xy=((r_core + r_b) / 2e3, 0.9),
               xytext=(150, 0.85), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8))
    a.set_yticks([]); a.set_xlim(0, R_MARS / 1e3); a.set_xlabel("Radius (km)")
    a.set_title("Composition", fontsize=10); a.grid(False)
    a = ax[1, 2]
    for case in T_CMB_CASES:
        a.plot(r / 1e3, out[case]["T"], color=cols[case])
    a.axvspan(r_core / 1e3, r_b / 1e3, color="#f2b134", alpha=0.3, label="molten layer")
    a.set_xlim((r_core - 300e3) / 1e3, (r_b + 400e3) / 1e3)
    a.set_ylim(1500, 3200)
    a.set_xlabel("Radius (km)"); a.set_ylabel("Temperature (K)")
    a.set_title("Zoom: molten layer and TBL", fontsize=9)
    a.legend(fontsize=7)
    fig.suptitle("Model 2: profiles for three CMB temperatures (fitted to M and MoI)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_model2_profiles.png", dpi=300)
    plt.close(fig)

    o = out["mean"]
    r2, dr2 = make_grid(2 * N)
    s2 = m2_solve(r2, dr2, r_core, o["Tcmb"], o["s"], o["rho0_core"], o["delta"])
    log(f"\nModel 2 step doubling: dM = {abs(s2['M'][-1]-o['M'][-1])/o['M'][-1]*100:.2e} %, "
        f"dP_c = {abs(s2['p'][0]-o['p'][0])/o['p'][0]*100:.2e} %, "
        f"dMoI = {abs(s2['moi']-o['moi'])/o['moi']*100:.2e} %")
    return out, ra



# MODEL 3 - BurnMan

N3 = 100   # points per BurnMan layer
MELT_K0, MELT_KP, MELT_MM = 30e9, 6.0, 0.1723   # FeO-rich silicate melt (assumed)


def melt_material(p_ref):
    """Silicate melt with a 3rd-order Birch-Murnaghan EoS. V_0 is set so that the
    density at the mean pressure of the layer equals 4050 kg/m^3 (Khan et al. 2023)."""
    from burnman import Mineral
    params = {"name": "FeO-rich silicate melt", "equation_of_state": "bm3",
              "V_0": 5.5e-5, "K_0": MELT_K0, "Kprime_0": MELT_KP,
              "molar_mass": MELT_MM, "n": 7, "formula": {"Mg": 1, "Fe": 1, "Si": 1, "O": 4}}
    m = Mineral(params=dict(params))
    m.set_state(p_ref, 2000.0)
    params["V_0"] *= m.density / RHO_BML          # density scales exactly with 1/V_0
    return Mineral(params=params)


def burnman_mars(r_core, T_cmb, T_btop, p_bml, f_light=0.0, x_fe=0.25, n=N3):
    """f_light: fractional density deficit of the core w.r.t. pure liquid Fe,
    used to mimic light elements (S, O, C, H) by lowering the molar mass.
    x_fe: iron fraction of the mantle minerals (Mg# = 1 - x_fe)."""
    from burnman import Layer, Planet, Composite, minerals
    slb = minerals.SLB_2011
    core_mat = minerals.other.liquid_iron()
    core_mat.params["molar_mass"] *= (1.0 - f_light)
    xm = 1.0 - x_fe
    upper = Composite([slb.forsterite(), slb.fayalite(), slb.enstatite(),
                       slb.ferrosilite(), slb.diopside()],
                      [0.60 * xm, 0.60 * x_fe, 0.27 * xm, 0.27 * x_fe, 0.13])
    tzm = Composite([slb.mg_wadsleyite(), slb.fe_wadsleyite(), slb.pyrope(),
                     slb.almandine(), slb.diopside()],
                    [0.60 * xm, 0.60 * x_fe, 0.27 * xm, 0.27 * x_fe, 0.13])
    basalt = Composite([slb.anorthite(), slb.diopside()], [0.5, 0.5])
    r_b = r_core + D_BML

    core = Layer("core", radii=np.linspace(0, r_core, n))
    core.set_material(core_mat)
    core.set_temperature_mode("adiabatic", temperature_top=T_cmb)
    rb_ = np.linspace(r_core, r_b, n)
    bml = Layer("molten layer", radii=rb_)
    bml.set_material(melt_material(p_bml))
    bml.set_temperature_mode("user-defined", temperatures=np.linspace(T_cmb, T_btop, n))
    tz = Layer("transition zone", radii=np.linspace(r_b, R_TZ, n))
    tz.set_material(tzm)
    tz.set_temperature_mode("adiabatic")
    um = Layer("upper mantle", radii=np.linspace(R_TZ, R_LID, n))
    um.set_material(upper)
    um.set_temperature_mode("adiabatic", temperature_top=T_POT)
    Lc, Ll = LAYERS2[0], LAYERS2[1]
    Dc, Dl = R_MARS - R_CRUST, R_CRUST - R_LID
    q = (T_POT - T_SURF) / (Dc / Lc["k"] + Dl / Ll["k"])
    T_cb = T_SURF + q * Dc / Lc["k"]
    rl = np.linspace(R_LID, R_CRUST, n)
    lith = Layer("lithosphere", radii=rl)
    lith.set_material(upper)
    lith.set_temperature_mode("user-defined",
                              temperatures=np.interp(rl, [R_LID, R_CRUST], [T_POT, T_cb]))
    rcr = np.linspace(R_CRUST, R_MARS, n)
    crust = Layer("crust", radii=rcr)
    crust.set_material(basalt)
    crust.set_temperature_mode("user-defined",
                               temperatures=np.interp(rcr, [R_CRUST, R_MARS], [T_cb, T_SURF]))
    mars = Planet("Mars", [core, bml, tz, um, lith, crust], verbose=False)
    mars.make()
    return mars, core, bml


def model3(m2_mean, r_core_m2):
    
    log("Q7  MODEL 3 - BurnMan (incl. molten basal layer)")
    
    T_cmb, T_btop, p_bml = m2_mean["Tcmb"], m2_mean["Tbtop"], m2_mean["p_bml_mean"]
    log(f"inputs from Model 2 (mean): T_CMB = {T_cmb:.0f} K, T top of molten layer = "
        f"{T_btop:.0f} K, mean pressure of molten layer = {p_bml/1e9:.2f} GPa")
    out = {}

    def report(tag, mars, core, bml, rc, f, x_fe=0.25):
        o = dict(rc=rc, f=f, x_fe=x_fe, M=mars.mass, moi=mars.moment_of_inertia_factor,
                 g=mars.gravity[-1], pc=mars.pressure[0], pcmb=core.pressure[-1],
                 Tc=mars.temperature[0], Tcmb=core.temperature[-1],
                 rho_core_mean=core.mass / (4 / 3 * np.pi * rc ** 3),
                 rho_bml_mean=bml.mass / (4 / 3 * np.pi * ((rc + D_BML) ** 3 - rc ** 3)),
                 r=mars.radii.copy(), rho=mars.density.copy(), p=mars.pressure.copy(),
                 gg=mars.gravity.copy(), T=mars.temperature.copy())
        log(f"\n{tag}: r_core = {rc/1e3:.1f} km, light-element density deficit = "
            f"{f*100:.1f} %, mantle Mg# = {1-x_fe:.3f}")
        log(f"  M = {o['M']/1e23:.5f}e23 kg, MoI = {o['moi']:.5f}, g_s = {o['g']:.4f}")
        log(f"  P_CMB = {o['pcmb']/1e9:.2f} GPa, P_c = {o['pc']/1e9:.2f} GPa, "
            f"T_CMB = {o['Tcmb']:.0f} K, T_c = {o['Tc']:.0f} K, mean core density = "
            f"{o['rho_core_mean']:.0f} kg/m^3, mean molten-layer density = "
            f"{o['rho_bml_mean']:.0f} kg/m^3")
        save_profile("model3_" + tag.split()[0][2:], mars.radii, density_kg_m3=mars.density,
                     gravity_m_s2=mars.gravity, pressure_Pa=mars.pressure,
                     temperature_K=mars.temperature)
        return o

    # (a) same inputs as Model 2, pure liquid-iron core
    mars, core, bml = burnman_mars(r_core_m2, T_cmb, T_btop, p_bml)
    out["a"] = report("M3a  pure liquid Fe, r_core of Model 2", mars, core, bml, r_core_m2, 0.0)

    # (b) adjust the parameter (core radius) to fit the mass, pure Fe core
    def f_mass(rc):
        m, _, _ = burnman_mars(rc, T_cmb, T_btop, p_bml)
        return (m.mass - M_OBS) / M_OBS
    rc_b = brentq(f_mass, 1000e3, r_core_m2, xtol=1e3)
    mars, core, bml = burnman_mars(rc_b, T_cmb, T_btop, p_bml)
    out["b"] = report("M3b  pure liquid Fe, core radius fitted to mass", mars, core, bml,
                      rc_b, 0.0)

    # (c) fit core light-element deficit f and mantle Mg at the Model 2 core
    # radius (Newton with finite differences, damped and bounded)
    def F(x):
        m, _, _ = burnman_mars(r_core_m2, T_cmb, T_btop, p_bml, x[0], x[1])
        return np.array([(m.mass - M_OBS) / M_OBS,
                         (m.moment_of_inertia_factor - MOI_OBS) / MOI_OBS])
    x = np.array([0.20, 0.20])
    steps = np.array([0.01, 0.02])
    for it in range(8):
        F0 = F(x)
        log(f"  Newton {it}: f = {x[0]:.4f}, Mg# = {1-x[1]:.4f}, "
            f"misfit M = {F0[0]:.2e}, MoI = {F0[1]:.2e}")
        if np.max(np.abs(F0)) < 3e-5:
            break
        J = np.column_stack([(F(x + np.eye(2)[k] * steps[k]) - F0) / steps[k]
                             for k in range(2)])
        dx = np.clip(-np.linalg.solve(J, F0), [-0.08, -0.1], [0.08, 0.1])
        x = np.clip(x + dx, [0.0, 0.0], [0.5, 0.4])
    mars, core, bml = burnman_mars(r_core_m2, T_cmb, T_btop, p_bml, x[0], x[1])
    out["c"] = report("M3c  light elements + mantle Mg# fitted to M and MoI", mars, core,
                      bml, r_core_m2, x[0], x[1])

    m2_, _, _ = burnman_mars(r_core_m2, T_cmb, T_btop, p_bml, x[0], x[1], n=2 * N3)
    log(f"\nModel 3 resolution doubling: dM = {abs(m2_.mass-mars.mass)/mars.mass*100:.2e} %, "
        f"dP_c = {abs(m2_.pressure[0]-mars.pressure[0])/mars.pressure[0]*100:.2e} %, "
        f"dMoI = {abs(m2_.moment_of_inertia_factor-mars.moment_of_inertia_factor)/mars.moment_of_inertia_factor*100:.2e} %")

    fig, ax = plt.subplots(2, 2, figsize=(9, 7))
    for key, c, lab in [("a", "tab:gray", "M3a: pure Fe, $r_c$ of M2"),
                        ("b", "tab:orange", "M3b: pure Fe, $r_c$ fitted to M"),
                        ("c", "tab:purple", "M3c: light elements + Mg# fitted")]:
        o = out[key]
        rk = o["r"] / 1e3
        ax[0, 0].plot(rk, o["rho"], color=c, label=lab)
        ax[0, 1].plot(rk, o["p"] / 1e9, color=c)
        ax[1, 0].plot(rk, o["gg"], color=c)
        ax[1, 1].plot(rk, o["T"], color=c)
    for t, i, j in [("Density (kg/m$^3$)", 0, 0), ("Pressure (GPa)", 0, 1),
                    ("Gravity (m/s$^2$)", 1, 0), ("Temperature (K)", 1, 1)]:
        ax[i, j].set_ylabel(t)
        ax[i, j].set_xlabel("Radius (km)")
    ax[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Model 3: BurnMan models of Mars with a molten basal layer")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_model3_profiles.png", dpi=300)
    plt.close(fig)
    return out



# Comparison with literature

def literature_steps(layers):
    rr, dd = [], []
    for ri, ro, d in sorted(layers):
        rr += [ri, ro]; dd += [d, d]
    return np.array(rr), np.array(dd)


def comparison(m1, m2, m3):
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for a, key1, key2, key3, scale in [(ax[0, 0], "rho", "rho", "rho", 1),
                                       (ax[0, 1], "p", "p", "p", 1e-9),
                                       (ax[1, 0], "gg", "g", "gg", 1)]:
        a.plot(m1["r"] / 1e3, m1[key1] * scale, color="tab:blue", label="M1 (mean)")
        a.plot(m2["r"] / 1e3, m2[key2] * scale, color="tab:green", label="M2 (mean)")
        a.plot(m3["r"] / 1e3, m3[key3] * scale, color="tab:purple", label="M3c (BurnMan)")
    ax[1, 1].plot(m2["r"] / 1e3, m2["T"], color="tab:green", label="M2 (mean)")
    ax[1, 1].plot(m3["r"] / 1e3, m3["T"], color="tab:purple", label="M3c (BurnMan)")
    for layers, ls, lab in [
        ([(0, 1830, 6000), (1830, 3339.5, 3500), (3339.5, 3389.5, 2900)], "--",
         "Stähler+ 2021, solid mantle (layer values)"),
        ([(0, 1675, 6650), (1675, 1825, 4050), (1825, 3339.5, 3500), (3339.5, 3389.5, 2900)],
         ":", "Khan+ 2023, molten layer (layer values)")]:
        rr, dd = literature_steps(layers)
        ax[0, 0].plot(rr, dd, "k" + ls, lw=1, label=lab)
    ax[0, 1].errorbar(1830, 18.5, yerr=0.5, fmt="ko", capsize=3,
                      label="Stähler+ 2021: 18-19 GPa")
    ax[0, 1].errorbar(3389.5 - 2800, 35, fmt="ks", capsize=3,
                      label="Khan+ 2023: 35 GPa at 2800 km depth")
    ax[0, 1].errorbar(1794, 19.25, xerr=65, yerr=0.95, fmt="kD", capsize=3,
                      label="Rivoldini+ 2011: $P_{CMB}$ 18.3-20.2 GPa")
    ax[1, 1].errorbar(R_LID / 1e3, 1650, yerr=50, fmt="ks", capsize=3,
                      label="$T_p$ Khan+ 2021")
    ax[1, 1].errorbar(1830, 1950, yerr=50, fmt="ko", capsize=3, label="Stähler+ 2021")
    ax[1, 1].errorbar(1830, 2100, fmt="k^", capsize=3,
                      label="Khan+ 2023 (19 GPa, 2100 K)")
    ax[1, 1].errorbar(3389.5 - 2800, 2400, yerr=200, fmt="kv", capsize=3,
                      label="Khan+ 2023 (35 GPa, 2400 K)")
    ax[1, 1].errorbar(1650, 2840, fmt="kD", capsize=3, label="Samuel+ 2023 (core)")
    ax[1, 1].errorbar(1794, 2015, xerr=65, yerr=135, fmt="kP", capsize=3,
                      label="Rivoldini+ 2011: $T_{CMB}$ 1880-2150 K")
    ax[1, 1].axvspan((R_MARS - 600e3) / 1e3, (R_MARS - 400e3) / 1e3, color="grey", alpha=0.2,
                     label="lithosphere base (Khan+ 2021)")
    for a in ax.flat:
        a.axvspan(1675 - 30, 1825, color="#f2b134", alpha=0.15)
    targets = {"density": ax[0, 0], "pressure": ax[0, 1], "gravity": ax[1, 0],
               "temperature": ax[1, 1]}
    for f in sorted(glob.glob("literature/*.csv")):
        name = os.path.basename(f)[:-4]
        for key, a in targets.items():
            if name.endswith(key):
                d = np.loadtxt(f, delimiter=",", comments="#")
                src = name.replace("_" + key, "")
                style = {"samuel2023": ("tab:orange", "-."), "khan2023": ("tab:red", "-."),
                         "staehler2021": ("tab:brown", "-.")}.get(src, ("tab:gray", "-."))
                label = {"samuel2023": "Samuel+ 2023, Fig. 1 (digitised)",
                         "khan2023": "Khan+ 2023, Fig. 2a (digitised)",
                         "staehler2021": "Stähler+ 2021 (digitised)"}.get(src, src + " (digitised)")
                a.plot(d[:, 0], d[:, 1], color=style[0], ls=style[1], lw=1.8, label=label)
    for t, i, j in [("Density (kg/m$^3$)", 0, 0), ("Pressure (GPa)", 0, 1),
                    ("Gravity (m/s$^2$)", 1, 0), ("Temperature (K)", 1, 1)]:
        ax[i, j].set_ylabel(t)
        ax[i, j].set_xlabel("Radius (km)")
        if ax[i, j].get_legend_handles_labels()[0]:
            ax[i, j].legend(fontsize=6.5)
    fig.suptitle("Comparison of M1, M2 and M3 with literature models of Mars "
                 "(yellow band: molten layer of Khan+ 2023)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_comparison.png", dpi=300)
    plt.close(fig)



def write_inputs():
    """All observational and literature inputs with their sources (data/inputs.csv)."""
    rows = [
        ("R_MARS", R_MARS, "m", "mean radius", "Sohl et al. 2005, Table 1"),
        ("GM", GM, "m3/s2", "gravitational parameter", "Sohl et al. 2005, Table 1"),
        ("G", G, "m3/kg/s2", "gravitational constant", "CODATA 2018"),
        ("MOI_OBS", MOI_OBS, "-", "mean moment of inertia factor", "Sohl et al. 2005"),
        ("MOI_ERR", MOI_ERR, "-", "1-sigma uncertainty of MoI", "Sohl et al. 2005"),
        ("T_SURF", T_SURF, "K", "mean surface temperature", "Plesa et al. 2018"),
        ("T_POT", T_POT, "K", "mantle potential temperature (1600-1700 K)", "Khan et al. 2021"),
        ("R_LID", R_LID, "m", "base of stagnant lid (400-600 km depth)", "Khan et al. 2021"),
        ("R_CRUST", R_CRUST, "m", "base of crust (39-72 km thick-crust model)",
         "Knapmeyer-Endrun et al. 2021"),
        ("R_TZ", R_TZ, "m", "olivine-wadsleyite transition (~1050 km depth)", "Staehler et al. 2021"),
        ("D_BML", D_BML, "m", "molten layer thickness (150 +- 15 km)", "Khan et al. 2023"),
        ("RHO_BML", RHO_BML, "kg/m3", "molten layer density (4050 +- 50)", "Khan et al. 2023"),
        ("R_CORE_min", R_CORE_CASES["min"], "m", "core radius 1675 - 30 km", "Khan et al. 2023"),
        ("R_CORE_mean", R_CORE_CASES["mean"], "m", "core radius", "Khan et al. 2023"),
        ("R_CORE_max", R_CORE_CASES["max"], "m", "core radius 1675 + 30 km", "Khan et al. 2023"),
        ("T_CMB_min", T_CMB_CASES["min"], "K", "CMB temperature 1900-2000 K", "Staehler et al. 2021"),
        ("T_CMB_mean", T_CMB_CASES["mean"], "K", "CMB condition 19 GPa, 2100 K", "Khan et al. 2023"),
        ("T_CMB_max", T_CMB_CASES["max"], "K", "present-day core temperature", "Samuel et al. 2023"),
    ]
    with open(f"{DATA}/inputs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "value", "unit", "description", "source"])
        w.writerows(rows)


if __name__ == "__main__":
    t_start = time.perf_counter()
    write_inputs()
    verification()
    t0 = time.perf_counter()
    m1 = model1()
    log(f"\nrun time Model 1 (3 fits + sensitivity sweep): {time.perf_counter()-t0:.1f} s")
    rc_mean = R_CORE_CASES["mean"]
    t0 = time.perf_counter()
    m2, ra = model2(rc_mean)
    log(f"run time Model 2 (3 fitted scenarios): {time.perf_counter()-t0:.1f} s")
    t0 = time.perf_counter()
    m2_uncertainty(rc_mean, T_CMB_CASES["mean"])
    log(f"run time Model 2 uncertainty runs: {time.perf_counter()-t0:.1f} s")
    try:
        t0 = time.perf_counter()
        m3 = model3(m2["mean"], rc_mean)
        log(f"\nrun time Model 3 (BurnMan, all fits): {time.perf_counter()-t0:.0f} s")
        comparison(m1["mean"], m2["mean"], m3["c"])
    except ImportError:
        log("\nBurnMan not installed. Run:\n"
            "  python -m pip install numba cvxpy sympy\n"
            "  python -m pip install burnman --no-deps")
    log(f"\ntotal run time: {time.perf_counter()-t_start:.0f} s")
    with open(f"{OUT}/results.txt", "w") as fh:
        fh.write("\n".join(RESULTS))
    #print(f"\nFigures and results.txt saved in ./{OUT}/")
