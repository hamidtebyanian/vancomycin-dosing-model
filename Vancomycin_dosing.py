
"""
Created on Thu Sep  4 15:46:59 2025

@author: Hamid
"""
import math
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.random.seed(21)
random.seed(21)

TARGET_LOW = 10.0
TARGET_HIGH = 15.0
AUC_LOW = 400.0
AUC_HIGH = 600.0
N = 5000

plt.rcParams.update({
    "figure.figsize": (9, 5.5),
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "#f7f8fb",
    "figure.facecolor": "#ffffff",
    "font.size": 11
})

def ibw_kg(height_cm, male):
    inches = height_cm / 2.54
    over_5ft = max(0.0, inches - 60.0)
    base = 50.0 if male else 45.5
    return base + 2.3 * over_5ft

def corrected_body_weight(abw, ibw):
    return ibw + 0.4 * (abw - ibw)

def choose_weight_for_crcl(abw, height_cm, male):
    ibw = ibw_kg(height_cm, male)
    if abw >= 1.2 * ibw:
        cbw = corrected_body_weight(abw, ibw)
        return cbw, ibw, True
    return abw, ibw, False

def cg_crcl(age, male, weight_for_cg, scr_umol_L):
    K = 1.23 if male else 1.04
    return max(1.0, (140.0 - age) * weight_for_cg * K / scr_umol_L)

def loading_dose_by_weight(abw):
    if abw < 60: return 1000
    if abw <= 90: return 1500
    return 2000

def min_infusion_time_by_band(abw):
    if abw < 60: return 100
    if abw <= 90: return 150
    return 200

def recommend_infusion_time_minutes(dose_mg, abw):
    return max(min_infusion_time_by_band(abw), math.ceil(dose_mg / 10.0))

def maintenance_regimen_from_crcl(crcl):
    if crcl > 110: return (1500, 12, "1.5g BD")
    if 90 <= crcl <= 110: return (1250, 12, "1.25g BD")
    if 75 <= crcl <= 89:  return (1000, 12, "1g BD")
    if 51 <= crcl <= 74:  return (750, 12, "750mg BD")
    if 40 <= crcl <= 50:  return (500, 12, "500mg BD")
    if 30 <= crcl <= 39:  return (750, 24, "750mg OD")
    if 20 <= crcl <= 29:  return (500, 24, "500mg OD")
    if 10 <= crcl < 20:   return (500, 48, "500mg q48h")
    return (0, 24, "Hold/Consult")

def pk_params_from_crcl_weight(crcl, weight_kg):
    Vd = 0.7 * weight_kg
    CL = max(0.5, 0.06 * max(1.0, crcl))
    return Vd, CL

def trough_ss_for_infusion(dose_mg, interval_h, infusion_min, Vd_L, CL_L_h):
    k = CL_L_h / Vd_L
    if k <= 0 or dose_mg <= 0: return 0.0
    tin_h = infusion_min / 60.0
    tau = interval_h
    R0 = dose_mg / tin_h
    accum = 1.0 / max(1e-6, (1.0 - math.exp(-k * tau)))
    c_trough = (R0 / CL_L_h) * (1.0 - math.exp(-k * tin_h)) * math.exp(-k * (tau - tin_h)) * accum
    return max(0.0, float(c_trough))

def auc24_at_steady_state(total_daily_mg, CL_L_h):
    return float(total_daily_mg / CL_L_h) if CL_L_h > 0 else float("nan")

def daily_total_from_regimen(mdose_mg, interval_h):
    if mdose_mg == 0: return 0
    if interval_h == 12: return mdose_mg * 2
    if interval_h == 24: return mdose_mg
    if interval_h == 48: return math.ceil(mdose_mg / 2)
    return 0

def sample_patient():
    male = bool(np.random.binomial(1, 0.52))
    age = int(np.clip(np.random.normal(62, 14), 18, 92))
    height_cm = float(np.clip(np.random.normal(170 if male else 162, 8), 145, 195))
    base_w = 0.9 * (height_cm - 100) + (8 if male else 2)
    weight = float(np.clip(np.random.normal(base_w, 12), 45, 140))
    scr = float(np.clip(np.random.normal(95 + (age - 60)*1.5 + (10 if male else 0), 25), 45, 350))
    return dict(male=male, age=age, height_cm=height_cm, weight_kg=weight, scr_umol_L=scr)

def simulate_patient_row(p):
    abw = p["weight_kg"]
    male = p["male"]
    age = p["age"]
    height_cm = p["height_cm"]
    scr = p["scr_umol_L"]
    wt_for_cg, ibw, obese_cg = choose_weight_for_crcl(abw, height_cm, male)
    crcl = cg_crcl(age, male, wt_for_cg, scr)
    ldose = loading_dose_by_weight(abw)
    tin_ld_min = recommend_infusion_time_minutes(ldose, abw)
    mdose, interval_h, label = maintenance_regimen_from_crcl(crcl)
    Vd, CL = pk_params_from_crcl_weight(crcl, abw)
    tin_md_min = recommend_infusion_time_minutes(mdose, abw) if mdose > 0 else 60
    trough = trough_ss_for_infusion(mdose, interval_h, tin_md_min, Vd, CL) if mdose > 0 else 0.0
    trough_meas = max(0.0, np.random.normal(trough, 0.6))
    daily_total = daily_total_from_regimen(mdose, interval_h)
    auc24 = auc24_at_steady_state(daily_total, CL)
    return {
        **p,
        "ibw_kg": ibw,
        "obese_for_cg": obese_cg,
        "wt_for_cg_kg": wt_for_cg,
        "crcl_ml_min": crcl,
        "ldose_mg": ldose,
        "ld_min_time": tin_ld_min,
        "ld_rate_mg_min": ldose / tin_ld_min,
        "mdose_mg": mdose,
        "interval_h": interval_h,
        "md_label": label,
        "md_infusion_min": tin_md_min,
        "Vd_L": Vd,
        "CL_L_h": CL,
        "trough_ss_mg_L": trough,
        "trough_meas_mg_L": trough_meas,
        "daily_total_mg": daily_total,
        "AUC24_mg_h_L": auc24,
        "in_target_10_15": (TARGET_LOW <= trough_meas <= TARGET_HIGH)
    }

def build_cohort(n):
    return pd.DataFrame([simulate_patient_row(sample_patient()) for _ in range(n)])

def crcl_band_labels():
    edges = [10,20,30,40,50,75,90,110,200]
    labels = ["10–20","20–30","30–40","40–50","50–75","75–90","90–110",">110"]
    return edges, labels

def plot_trough_hist(df):
    plt.figure()
    x = df["trough_meas_mg_L"].values
    bins = np.linspace(0, max(30, np.percentile(x, 99.7)), 50)
    plt.hist(x, bins=bins, color="#3776B6", alpha=0.9)
    plt.axvspan(TARGET_LOW, TARGET_HIGH, color="#6ACC64", alpha=0.25)
    plt.xlabel("Measured trough (mg/L)")
    plt.ylabel("Patients")
    plt.title("Measured trough distribution (target 10–15 mg/L)")
    plt.tight_layout(); plt.show()

def plot_target_by_crcl_band(df):
    plt.figure()
    edges, labels = crcl_band_labels()
    idx = np.digitize(df["crcl_ml_min"].values, edges) - 1
    rates, npts = [], []
    for i in range(len(labels)):
        mask = idx == i
        vals = df.loc[mask, "in_target_10_15"].values
        rates.append(float(np.mean(vals)) if vals.size else 0.0)
        npts.append(int(mask.sum()))
    xpos = np.arange(len(labels))
    plt.bar(xpos, rates, color="#6ACC64", alpha=0.9)
    for i, n in enumerate(npts):
        plt.text(i, min(1.02, rates[i] + 0.02), str(n), ha="center", va="bottom", fontsize=9)
    plt.ylim(0, 1.05); plt.xticks(xpos, labels)
    plt.ylabel("Proportion in 10–15 mg/L"); plt.xlabel("CrCl band (mL/min, Cockcroft–Gault)")
    plt.title("Target attainment by renal function band")
    plt.tight_layout(); plt.show()

def plot_auc_hist(df):
    plt.figure()
    vals = df["AUC24_mg_h_L"].values
    vals = vals[np.isfinite(vals)]
    bins = np.linspace(0, max(800, np.percentile(vals, 99.7)), 50)
    plt.hist(vals, bins=bins, color="#9558B2", alpha=0.9)
    plt.axvspan(AUC_LOW, AUC_HIGH, color="#F6C85F", alpha=0.25)
    plt.xlabel("AUC24 (mg·h/L)"); plt.ylabel("Patients")
    plt.title("AUC24 distribution (reference 400–600)")
    plt.tight_layout(); plt.show()

def plot_trough_vs_auc_hex(df):
    plt.figure()
    good = np.isfinite(df["AUC24_mg_h_L"].values)
    hb = plt.hexbin(df.loc[good, "AUC24_mg_h_L"], df.loc[good, "trough_meas_mg_L"],
                    gridsize=40, cmap="viridis", mincnt=1)
    plt.axhspan(TARGET_LOW, TARGET_HIGH, color="#6ACC64", alpha=0.2)
    plt.axvspan(AUC_LOW, AUC_HIGH, color="#F6C85F", alpha=0.15)
    cb = plt.colorbar(hb); cb.set_label("Patients")
    plt.xlabel("AUC24 (mg·h/L)"); plt.ylabel("Measured trough (mg/L)")
    plt.title("Exposure vs concentration (hexbin density)")
    plt.tight_layout(); plt.show()

def plot_loading_time_vs_weight(df):
    plt.figure()
    plt.scatter(df["weight_kg"], df["ld_min_time"], s=8, color="#FF7F0E", alpha=0.7)
    plt.xlabel("Weight (kg)"); plt.ylabel("Recommended loading infusion time (min)")
    plt.title("Loading infusion time vs actual body weight")
    plt.tight_layout(); plt.show()

def surface_trough(crcl_vals, daily_mg_vals, interval_h, weight_kg):
    X, Y = np.meshgrid(crcl_vals, daily_mg_vals)
    Z = np.zeros_like(X, dtype=float)
    for i in range(Y.shape[0]):
        for j in range(X.shape[1]):
            cr = X[0, j]
            dm = Y[i, 0]
            per_dose = dm/2 if interval_h==12 else dm if interval_h==24 else dm*2
            mdose = max(1, int(round(per_dose/50.0))*50)
            Vd, CL = pk_params_from_crcl_weight(cr, weight_kg)
            tin = recommend_infusion_time_minutes(mdose, weight_kg)
            Z[i, j] = trough_ss_for_infusion(mdose, interval_h, tin, Vd, CL)
    return X, Y, Z

def plot_trough_surface(interval_h, weight_for_demo):
    cr = np.linspace(10, 140, 261)
    daily = np.arange(250, 3500, 25)
    X, Y, Z = surface_trough(cr, daily, interval_h, weight_for_demo)
    plt.figure(figsize=(8.6, 6.0))
    m = plt.pcolormesh(X, Y, Z, shading="auto", cmap="viridis")
    cb = plt.colorbar(m); cb.set_label("Predicted trough (mg/L)")
    cs = plt.contour(X, Y, Z, levels=[TARGET_LOW, TARGET_HIGH], colors=["#ffffff","#ffffff"], linewidths=1.2)
    plt.clabel(cs, fmt={TARGET_LOW:"10", TARGET_HIGH:"15"}, inline=True, fontsize=9)
    plt.xlabel("CrCl (mL/min)"); plt.ylabel("Total daily dose (mg)")
    ttl = "Trough surface (q12h, weight=%.0f kg)" % weight_for_demo if interval_h==12 else "Trough surface (q24h, weight=%.0f kg)" % weight_for_demo
    plt.title(ttl); plt.tight_layout(); plt.show()

def plot_auc_surface(weight_for_demo):
    cr = np.linspace(10, 140, 261)
    daily = np.arange(250, 3500, 25)
    X, Y = np.meshgrid(cr, daily)
    Z = np.zeros_like(X, dtype=float)
    for i in range(Y.shape[0]):
        for j in range(X.shape[1]):
            Vd, CL = pk_params_from_crcl_weight(X[0, j], weight_for_demo)
            Z[i, j] = auc24_at_steady_state(Y[i, 0], CL)
    plt.figure(figsize=(8.6, 6.0))
    m = plt.pcolormesh(X, Y, Z, shading="auto", cmap="magma")
    cb = plt.colorbar(m); cb.set_label("AUC24 (mg·h/L)")
    cs = plt.contour(X, Y, Z, levels=[AUC_LOW, AUC_HIGH], colors=["#ffffff","#ffffff"], linewidths=1.2)
    plt.clabel(cs, fmt={AUC_LOW:"400", AUC_HIGH:"600"}, inline=True, fontsize=9)
    plt.xlabel("CrCl (mL/min)"); plt.ylabel("Total daily dose (mg)")
    plt.title("AUC24 surface (weight=%.0f kg)" % weight_for_demo); plt.tight_layout(); plt.show()

def evaluate_case_68y(weight_kg=82.0, height_cm=175.0, scr_umol_L=140.0):
    case = {"male": True, "age": 68, "height_cm": height_cm, "weight_kg": weight_kg, "scr_umol_L": scr_umol_L}
    abw = case["weight_kg"]
    wt_for_cg, ibw, obese = choose_weight_for_crcl(abw, case["height_cm"], case["male"])
    crcl = cg_crcl(case["age"], case["male"], wt_for_cg, case["scr_umol_L"])
    ld = loading_dose_by_weight(abw)
    ld_tmin = recommend_infusion_time_minutes(ld, abw)
    mdose, interval, label = maintenance_regimen_from_crcl(crcl)
    Vd, CL = pk_params_from_crcl_weight(crcl, abw)
    tin_md = recommend_infusion_time_minutes(mdose, abw) if mdose>0 else 60
    trough_pred = trough_ss_for_infusion(mdose, interval, tin_md, Vd, CL) if mdose>0 else 0.0
    daily_total = daily_total_from_regimen(mdose, interval)
    auc24 = auc24_at_steady_state(daily_total, CL)
    return dict(crcl=crcl, label=label, trough=trough_pred, auc24=auc24, ldose=ld, ld_tmin=ld_tmin,
                mdose=mdose, interval=interval, daily_total=daily_total, weight=abw)

def plot_validation_surface_with_point(case_dict):
    weight = case_dict["weight"]
    interval = case_dict["interval"]
    cr = np.linspace(10, 140, 361)
    daily = np.arange(250, 3500, 25)
    X, Y, Z = surface_trough(cr, daily, interval, weight)
    plt.figure(figsize=(9, 6.2))
    m = plt.pcolormesh(X, Y, Z, shading="auto", cmap="viridis")
    cb = plt.colorbar(m); cb.set_label("Predicted trough (mg/L)")
    cs = plt.contour(X, Y, Z, levels=[TARGET_LOW, TARGET_HIGH], colors=["#ffffff","#ffffff"], linewidths=1.2)
    plt.clabel(cs, fmt={TARGET_LOW:"10", TARGET_HIGH:"15"}, inline=True, fontsize=9)
    plt.scatter([case_dict["crcl"]], [case_dict["daily_total"]], s=90, color="#E45756", edgecolor="#222222", zorder=5)
    plt.annotate("68y case\nCrCl≈%.0f mL/min\nDaily≈%d mg\nPred trough≈%.1f mg/L" %
                 (case_dict["crcl"], case_dict["daily_total"], case_dict["trough"]),
                 (case_dict["crcl"], case_dict["daily_total"]), textcoords="offset points",
                 xytext=(12, 12), ha="left", fontsize=10, bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#888888"))
    plt.xlabel("CrCl (mL/min)"); plt.ylabel("Total daily dose (mg)")
    plt.title("Model surface with 68-year-old validation point (q%dh)" % interval)
    plt.tight_layout(); plt.show()

df = build_cohort(N)

plot_trough_hist(df)
plot_target_by_crcl_band(df)
plot_auc_hist(df)
plot_trough_vs_auc_hex(df)
plot_loading_time_vs_weight(df)
plot_trough_surface(12, 80.0)
plot_trough_surface(24, 80.0)
plot_auc_surface(80.0)

case_out = evaluate_case_68y(weight_kg=82.0, height_cm=175.0, scr_umol_L=140.0)
plot_validation_surface_with_point(case_out)

