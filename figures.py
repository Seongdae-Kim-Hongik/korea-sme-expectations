#!/usr/bin/env python3
"""Figures 1-4."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("OUT_DIR", os.path.join(HERE, "results"))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
})

NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#1F7A7A"
AMBER = "#C67D1A"
SLATE = "#5B6770"

ms = pd.read_csv(os.path.join(RES, "monthly_sector_trajectories.csv"))
es = pd.read_csv(os.path.join(RES, "event_study_2016_2025.csv"))
cg = pd.read_csv(os.path.join(RES, "table4_forecast_errors.csv"))
sz = pd.read_csv(os.path.join(RES, "size_regime_gradient.csv"))
ml = pd.read_csv(os.path.join(RES, "table5_multilevel_icc_mor.csv"))

ms['time_yr'] = ms['year'] + (ms['month'] - 1) / 12.0

def shade_122(ax):
    ax.axvspan(2020 + 2/12, 2022 + 4/12, color="#E8EEF5", alpha=0.80, zorder=0)
    ax.axvspan(2022 + 7/12, 2026 + 2/12, color="#FDEEE9", alpha=0.75, zorder=0)
    ax.axvline(2020 + 2/12, color=SLATE, ls="--", lw=0.9, alpha=0.7)
    ax.axvline(2022 + 7/12, color=CRIMSON, ls="--", lw=1.0, alpha=0.75)

# =====================================================================
# FIGURE 1: 122-Month High-Frequency Macro Dynamics (2016.01–2026.02)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
plt.subplots_adjust(left=0.075, right=0.965, top=0.90, bottom=0.09, wspace=0.25, hspace=0.36)

sec_styles = [
    ('HighContact', 'High-Contact Services', CRIMSON, 2.2, '-'),
    ('ConstRE', 'Construction & Real Estate', AMBER, 1.9, '-'),
    ('Manufacturing', 'Manufacturing', NAVY, 1.9, '-'),
    ('ICTProf', 'ICT & Prof. Services', TEAL, 1.8, '--'),
]

# Panel A: Realized SBHI (3-month moving avg for clean readability over 122 months)
ax = axes[0, 0]
shade_122(ax)
for sk, slbl, clr, lw, ls in sec_styles:
    g = ms[ms['sector'] == sk].sort_values('time_yr')
    ax.plot(g['time_yr'], g['sbhi_p'].rolling(3, min_periods=1).mean(), color=clr, lw=lw, ls=ls, label=slbl)
ax.set_ylabel("Realized Business Condition SBHI (0–200)")
ax.set_ylim(30, 103)
ax.set_xlim(2016, 2026.2)
ax.set_title("A. Realized Business Conditions (3-Mo MA, 122 Months)", loc='left', pad=8)
ax.text(2021.25, 99.0, "COVID\nDistancing", ha='center', va='top', fontsize=8.0, color=NAVY, fontweight='bold')
ax.text(2024.4, 99.0, "High-Rate\nPeriod", ha='center', va='top', fontsize=8.0, color=CRIMSON, fontweight='bold')
ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.95, edgecolor='#CCCCCC', ncol=2)

# Panel B: Within-Firm Optimism Wedge (Expected - Realized, 6-mo MA)
ax = axes[0, 1]
shade_122(ax)
ax.axhline(0, color="#333333", lw=0.8, ls=':')
for sk, slbl, clr, lw, ls in sec_styles:
    g = ms[ms['sector'] == sk].sort_values('time_yr')
    ax.plot(g['time_yr'], g['opt_wedge'].rolling(6, min_periods=1).mean(), color=clr, lw=lw, ls=ls, label=slbl)
ax.set_ylabel("Optimism Wedge (Expected - Realized SBHI)")
ax.set_ylim(-1.0, 9.2)
ax.set_xlim(2016, 2026.2)
ax.set_title("B. Optimism Wedge (6-Mo MA)", loc='left', pad=8)
ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.93, edgecolor='#CCCCCC', ncol=2)

# Panel C: High Interest Rate Distress Flag (%)
ax = axes[1, 0]
shade_122(ax)
for sk, slbl, clr, lw, ls in sec_styles:
    g = ms[ms['sector'] == sk].sort_values('time_yr')
    ax.plot(g['time_yr'], g['rate_d'].rolling(3, min_periods=1).mean(), color=clr, lw=lw, ls=ls, label=slbl)
ax.set_ylabel("Firms Citing High Interest Rates (%)")
ax.set_ylim(0, 36.5)
ax.set_xlim(2016, 2026.2)
ax.set_title("C. Firms Citing High Interest Rates", loc='left', pad=8)
ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.95, edgecolor='#CCCCCC')

# Panel D: Realized Cash-Flow / Funding SBHI (3-Mo MA)
ax = axes[1, 1]
shade_122(ax)
for sk, slbl, clr, lw, ls in sec_styles:
    g = ms[ms['sector'] == sk].sort_values('time_yr')
    ax.plot(g['time_yr'], g['fund_sbhi'].rolling(3, min_periods=1).mean(), color=clr, lw=lw, ls=ls, label=slbl)
ax.set_ylabel("Realized Cash-Flow / Funding SBHI (0–200)")
ax.set_ylim(32, 96)
ax.set_xlim(2016, 2026.2)
ax.set_title("D. Cash-Flow Conditions", loc='left', pad=8)
ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.93, edgecolor='#CCCCCC', ncol=2)

fig.savefig(os.path.join(FIG, "Figure_1.png"))
plt.close(fig)

# =====================================================================
# FIGURE 2: Annual Event-Study Dynamics (2016-2025, ref = 2019)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.4))
plt.subplots_adjust(left=0.075, right=0.96, top=0.90, bottom=0.09, wspace=0.25, hspace=0.36)

es_panels = [
    ('sbhi_p', 'A. Current Business Conditions', 'Pre-trend p = 0.953 | 2023–25 = +0.01', (-34, 13), NAVY, (0.02, 0.04)),
    ('opt_wedge', 'B. Optimism Wedge', 'Pre-trend p = 0.856 | 2020–21 = -2.19 | 2023–25 = -1.83', (-5.1, 2.3), CRIMSON, (0.02, 0.04)),
    ('fund_sbhi', 'C. Cash-Flow Conditions', 'Pre-trend p = 0.140 | 2023–25 = -1.03', (-32, 10), TEAL, (0.02, 0.04)),
    ('fund_d', 'D. Financing Difficulty (percentage points)', 'Pre-trend p = 0.014 | 2020–21 = +4.72 | 2023–25 = -0.82', (-8.5, 17.5), AMBER, (0.02, 0.88)),
]

for ax, (col, title, note, ylim, clr, npos) in zip(axes.flat, es_panels):
    sub = es[es['outcome'] == col].sort_values('year')
    ax.axvspan(2019.5, 2022.3, color="#E8EEF5", alpha=0.75, zorder=0)
    ax.axvspan(2022.3, 2025.4, color="#FDEEE9", alpha=0.75, zorder=0)
    ax.axhline(0, color="#333333", lw=1.0)
    ax.axvline(2019.5, color=SLATE, lw=0.9, ls='--')
    ax.axvline(2022.3, color=CRIMSON, lw=1.0, ls='--')
    ax.errorbar(sub['year'], sub['beta'], yerr=1.96*sub['se'], fmt='o-', color=clr,
                ecolor=clr, capsize=3.2, lw=2.1, ms=5.2, zorder=3)
    ax.set_title(title, loc='left', pad=8)
    ax.set_ylabel("Event-Study Estimate (ref = 2019)")
    ax.set_ylim(ylim)
    ax.set_xlim(2015.6, 2025.4)
    ax.set_xticks(range(2016, 2026))
    ax.text(npos[0], npos[1], note, transform=ax.transAxes, fontsize=8.0, color="#222222",
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#BBBBBB', alpha=0.94))
    if col == 'sbhi_p':
        ax.text(2020.9, 9.8, "COVID Distancing", ha='center', fontsize=8.0, color=NAVY, fontweight='bold')
        ax.text(2023.85, 9.8, "High-Rate Period", ha='center', fontsize=8.0, color=CRIMSON, fontweight='bold')

fig.savefig(os.path.join(FIG, "Figure_2.png"))
plt.close(fig)

# =====================================================================
# FIGURE 3: Behavioral Expectations Formation — Coibion-Gorodnichenko
#           Over-Extrapolation (beta_CG) & Systematic Optimism Error
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.8))
plt.subplots_adjust(left=0.20, right=0.97, top=0.86, bottom=0.13, wspace=0.36)

order = ['All 52 Industries (2016–2026)','Pre-COVID Regime (2016.01–2020.02)','COVID Distancing (2020.03–2022.04)','High-Rate Tightening (2022.08–2026.02)','High-Contact Services','Construction & Real Estate','Manufacturing','ICT & Professional Services','Micro (Size 1–2)','Large SME (Size 5–6)']
labels=['All industries','Pre-COVID','COVID distancing','High-rate period','High-contact services','Construction & real estate','Manufacturing','ICT & professional services','Size codes 1–2','Size codes 5–6']
sub=cg.set_index('sample').loc[order]; yp=np.arange(len(order))[::-1]
fig, ax = plt.subplots(figsize=(8.6,5.2)); plt.subplots_adjust(left=0.27,right=0.95,top=0.96,bottom=0.12)
ax.errorbar(sub['mean_opt_err'],yp,xerr=1.96*sub['opt_err_se'],fmt='s',color=NAVY,capsize=3,lw=1.8,ms=6)
for y,(m,se) in zip(yp,sub[['mean_opt_err','opt_err_se']].values): ax.text(m+1.96*se+0.12,y,f"+{m:.2f}",va='center',fontsize=8.4,color=NAVY)
ax.set_yticks(yp); ax.set_yticklabels(labels); ax.set_xlim(0,7)
for h in (5.5,1.5): ax.axhline(h,color='#CCCCCC',ls=':',lw=0.8)
ax.set_xlabel("Previous-month expectation minus current conditions (SBHI points)")
fig.savefig(os.path.join(FIG, "Figure_3.png"))
plt.close(fig)

# =====================================================================
# FIGURE 4: Firm-Size Optimism Compression (Micro vs Large SMEs) &
#           Multilevel 50-Industry Stratification (ICC & MOR)
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.5))
plt.subplots_adjust(left=0.075, right=0.965, top=0.85, bottom=0.17, wspace=0.28)

# Panel A: Firm-Size Optimism Gradient (Size 1..6: Pre-COVID vs COVID vs High-Rate)
sz_lbl = ['Size 1\n(Smallest)', 'Size 2', 'Size 3', 'Size 4', 'Size 5', 'Size 6\n(Largest)']
x_s = np.arange(1, 7)
for r_code, r_lbl, clr, mk, ls in [
    ('PreCOVID', 'Pre-COVID (2016–2020.02)', NAVY, 'o', '-'),
    ('COVIDDist', 'COVID Distancing (2020–22)', TEAL, '^', '--'),
    ('HighRate', 'High-Rate Regime (2022–26)', CRIMSON, 's', '-'),
]:
    sub = sz[sz['regime'] == r_code].sort_values('size')
    ax1.plot(sub['size'], sub['opt_wedge'], color=clr, marker=mk, ls=ls, lw=2.2, ms=6.2, label=r_lbl)

ax1.set_xticks(x_s)
ax1.set_xticklabels(sz_lbl, fontsize=8.5)
ax1.set_ylabel("Mean Within-Firm Optimism Wedge (SBHI pts)")
ax1.set_ylim(2.1, 6.7)
ax1.set_title("A. Optimism Wedge by Firm-Size Code", loc='left', pad=10)
ax1.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.94, edgecolor='#CCCCCC', fontsize=8.1)

# Panel B: Multilevel 50-Industry Stratification (ICC % across 3 regimes)
reg_raw = ['Pre-COVID (2016–2020.02)', 'COVID Distancing (2020.03–2022.04)', 'High-Rate Regime (2022.08–2026.02)']
reg_short = ['Pre-COVID\n(2016–2020.02)', 'COVID Distancing\n(2020.03–2022.04)', 'High-Rate\n(2022.08–2026.02)']
x2 = np.arange(3)
w2 = 0.25
for j, (oc_k, short_k, clr) in enumerate([
    ('Realized SBHI (Continuous)', 'Realized SBHI (Cont. ICC)', NAVY),
    ('Severe Contraction (Perf <= Bad)', 'Severe Contraction (Logit ICC)', CRIMSON),
    ('High Interest Rate Distress', 'High-Rate Distress (Logit ICC)', AMBER),
]):
    vals = [ml[(ml['regime']==rr) & (ml['outcome']==oc_k)]['icc_pct'].values[0] for rr in reg_raw]
    bars = ax2.bar(x2 + (j-1)*w2, vals, width=w2, color=clr, alpha=0.88, label=short_k)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.12, f"{v:.1f}%", ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=clr)

ax2.set_xticks(x2)
ax2.set_xticklabels(reg_short, fontsize=8.5)
ax2.set_ylabel("Intraclass Correlation Coefficient (%)")
ax2.set_ylim(0, 6.2)
ax2.set_title("B. Between-Industry Intraclass Correlation", loc='left', pad=10)
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8.1)

fig.savefig(os.path.join(FIG, "Figure_4.png"))
plt.close(fig)

print("ALL 4 FIGURES GENERATED:", sorted(os.listdir(FIG)))
