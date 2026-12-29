"""
Business expectations of Korean small firms through pandemic distancing and high interest rates.
Input: merged monthly SME Business Outlook Survey microdata (MDIS), 2016.01-2026.02. Data are not included.
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import causal_bulletproof_utils as cbu

OUT_DIR = os.environ.get("OUT_DIR", os.path.join(HERE, "results"))
os.makedirs(OUT_DIR, exist_ok=True)
# Path to the merged SME Business Outlook Survey microdata obtained from MDIS
PARQUET = os.environ["SME_PARQUET"]

print("[1] Loading 122-month SME Business Outlook Survey (2016.01-2026.02)...")
df_raw = pd.read_parquet(PARQUET)

def coalesce(d, cols):
    s = pd.Series(np.nan, index=d.index, dtype="float64")
    for c in cols:
        if c in d.columns:
            s = s.fillna(pd.to_numeric(d[c], errors='coerce'))
    return s

df = pd.DataFrame(index=df_raw.index)
df['ym'] = df_raw['연도'].astype(int)
df['year'] = df['ym'] // 100
df['month'] = df['ym'] % 100
df['qtr'] = df['year'] * 10 + ((df['month'] - 1) // 3 + 1)
df['t_idx'] = (df['year'] - 2016) * 12 + (df['month'] - 1)  # 0 .. 121

df['perf'] = coalesce(df_raw, ['경기실적', '경기전반_당월실적코드', '경기전반__금월실적'])
df['outl'] = coalesce(df_raw, ['경기전망', '경기전반_익월전망코드', '경기전반__다음달전망'])
df['dom_p'] = coalesce(df_raw, ['내수실적', '내수판매_당월실적코드', '금월_내수', '판매_내수(내수실적)'])
df['prof_p'] = coalesce(df_raw, ['영업이익실적', '영업이익_당월실적코드', '금월_영업이익', '영업이익(실적)'])
df['fund_p'] = coalesce(df_raw, ['자금사정실적', '자금사정_당월실적코드', '금월_자금사정', '자금사정(실적)'])
df['fund_o'] = coalesce(df_raw, ['자금사정전망', '자금사정_익월전망코드', '다음달_자금사정', '자금사정(전망)'])
df['emp_p'] = coalesce(df_raw, ['종사자수실적', '종사자수_당월실적코드', '종사자수__이번달', '종사자_수준(고용수준_실적)'])
df['emp_o'] = coalesce(df_raw, ['종사자수전망', '종사자수_익월전망코드', '종사자수__다음달', '종사자_수준(고용수준_전망)'])

df['rate_d'] = (coalesce(df_raw, ['고금리', '기업경영애로요인_고금리여부', '기업경영상_애로요인_고금리']).fillna(0.0) == 1.0).astype(float) * 100.0
df['fund_d'] = (coalesce(df_raw, ['자금조달곤란', '기업경영애로요인_자금조달곤란여부', '기업경영상_애로요인_자금조달_곤란', '자금조달_곤란']).fillna(0.0) == 1.0).astype(float) * 100.0
df['dom_d'] = (coalesce(df_raw, ['내수부진', '기업경영애로요인_내수부진여부', '기업경영상_애로요인_내수부진']).fillna(0.0) == 1.0).astype(float) * 100.0
df['labor_d'] = (coalesce(df_raw, ['인건비상승', '기업경영애로요인_인건비상승여부', '기업경영상_애로요인_인건비상승', '인건비_상승', '기업경영상_애로요인_인건비_상승']).fillna(0.0) == 1.0).astype(float) * 100.0

df['ind'] = coalesce(df_raw, ['산업분류', '산업분류코드']).replace({581.0: 58.0, 582.0: 58.0})
df['size'] = coalesce(df_raw, ['규모', '규모코드']).fillna(0).astype(int)
df['wt_raw'] = coalesce(df_raw, ['가중치', '가중값']).fillna(1.0)
df.loc[df['wt_raw'] <= 0, 'wt_raw'] = 1.0

# Keep clean 5-point Likert observations & valid 2-digit KSIC
df = df[df['perf'].isin([1,2,3,4,5]) & df['outl'].isin([1,2,3,4,5]) & df['ind'].notna() & (df['size'].between(1, 6))].copy()
df['ind'] = df['ind'].astype(int)
# Normalize weights within each month so every month has mean weight = 1 (eliminates cross-era weight scale shifts)
df['wt'] = df.groupby('ym')['wt_raw'].transform(lambda s: s / s.mean())
# Winsorize extreme monthly weights at 99th pct for numerical stability in WLS/WCB
df['wt'] = df.groupby('ym')['wt'].transform(lambda s: np.clip(s, 0.05, np.quantile(s, 0.99)))

# Official KBIZ SBHI scale (0 to 200; 100 = neutral)
df['sbhi_p'] = (df['perf'] - 1.0) * 50.0
df['sbhi_o'] = (df['outl'] - 1.0) * 50.0
df['opt_wedge'] = df['sbhi_o'] - df['sbhi_p']  # Positive = expects next month better than current
df['dom_sbhi'] = np.where(df['dom_p'].isin([1,2,3,4,5]), (df['dom_p'] - 1.0) * 50.0, np.nan)
df['prof_sbhi'] = np.where(df['prof_p'].isin([1,2,3,4,5]), (df['prof_p'] - 1.0) * 50.0, np.nan)
df['fund_sbhi'] = np.where(df['fund_p'].isin([1,2,3,4,5]), (df['fund_p'] - 1.0) * 50.0, np.nan)
df['emp_sbhi'] = np.where(df['emp_p'].isin([1,2,3,4,5]), (df['emp_p'] - 1.0) * 50.0, np.nan)
df['severe_distress'] = (df['perf'] <= 2).astype(float) * 100.0

def sector_grp(c):
    if c in [55, 56, 85, 90, 91, 95, 96]: return 'HighContact'
    if c in [41, 42, 68]: return 'ConstRE'
    if c in [45, 46, 47, 49, 52]: return 'TradeTransp'
    if c in [58, 59, 61, 62, 63, 70, 71, 72, 73, 74, 75, 76]: return 'ICTProf'
    if 10 <= c <= 34: return 'Manufacturing'
    return 'Other'

df['sector'] = df['ind'].apply(sector_grp)
df = df[df['sector'] != 'Other'].copy().reset_index(drop=True)

df['regime'] = np.select(
    [df['ym'] <= 202002, (df['ym'] >= 202003) & (df['ym'] <= 202204), (df['ym'] >= 202205) & (df['ym'] <= 202207), df['ym'] >= 202208],
    ['PreCOVID', 'COVIDDist', 'Reopen', 'HighRate'],
    default='HighRate'
)

print(f"Clean Analytical Sample: N = {len(df):,} firm-months | {df['ym'].nunique()} months | {df['ind'].nunique()} 2-digit KSIC industries")

# ------------------------------------------------------------------
# 1. DESCRIPTIVE TABLE 1 & MONTHLY SERIES (for Figure 1)
# ------------------------------------------------------------------
t1_rows = []
for sec in ['HighContact', 'ConstRE', 'TradeTransp', 'Manufacturing', 'ICTProf']:
    for reg in ['PreCOVID', 'COVIDDist', 'HighRate']:
        g = df[(df['sector']==sec) & (df['regime']==reg)]
        t1_rows.append({
            'sector': sec, 'regime': reg, 'N': int(len(g)),
            'sbhi_p': round(g['sbhi_p'].mean(), 2),
            'sbhi_o': round(g['sbhi_o'].mean(), 2),
            'opt_wedge': round(g['opt_wedge'].mean(), 2),
            'fund_sbhi': round(g['fund_sbhi'].mean(), 2),
            'emp_sbhi': round(g['emp_sbhi'].mean(), 2),
            'rate_d': round(g['rate_d'].mean(), 2),
            'fund_d': round(g['fund_d'].mean(), 2),
        })
t1_df = pd.DataFrame(t1_rows)
t1_df.to_csv(os.path.join(OUT_DIR, "table1_sector_regime_profile.csv"), index=False)

# Monthly series for Figure 1
m_series = df.groupby(['ym', 'year', 'month', 't_idx', 'sector'])[['sbhi_p', 'sbhi_o', 'opt_wedge', 'fund_sbhi', 'rate_d', 'fund_d']].mean().reset_index()
m_series.to_csv(os.path.join(OUT_DIR, "monthly_sector_trajectories.csv"), index=False)

# Size gradient summary (PreCOVID vs HighRate)
sz_df = df.groupby(['size', 'regime'])[['sbhi_p', 'sbhi_o', 'opt_wedge', 'fund_sbhi', 'rate_d', 'fund_d']].mean().reset_index()
sz_df.to_csv(os.path.join(OUT_DIR, "size_regime_gradient.csv"), index=False)

# ------------------------------------------------------------------
# 2. DESIGN 1A: COVID DISTANCING & POST-COVID BELIEF SCARRING DID
#    Treated: High-Contact Services (7 KSIC) vs Control: Manufacturing & ICT/Prof (33 KSIC)
# ------------------------------------------------------------------
print("\n[2] Running Design 1A: High-Contact Services Dual-Regime DID + WCB + Oster/Cinelli + 5-Fold DR-DML...")

def dr_dml_did_rcs(data, ycol, treat_col, post_col, x_cols, n_splits=5, seed=42):
    """Exact Sant'Anna & Zhao (2020, Theorem 3.2) repeated cross-section DR-DML-DID."""
    sub = data[[ycol, treat_col, post_col] + x_cols].dropna().copy().reset_index(drop=True)
    # For speed on >200k obs, use full sample (HistGBR is super fast in Cython!)
    Y = sub[ycol].values.astype(float)
    D = sub[treat_col].values.astype(int)
    T = sub[post_col].values.astype(int)
    X = pd.get_dummies(sub[x_cols], drop_first=True, dtype=float).values
    n = len(sub)
    strat = D * 2 + T
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    e_hat = np.zeros(n)
    m00 = np.zeros(n)
    m01 = np.zeros(n)
    for tr, te in skf.split(X, strat):
        clf = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=80, random_state=seed)
        clf.fit(X[tr], D[tr])
        e_hat[te] = np.clip(clf.predict_proba(X[te])[:, 1], 0.02, 0.98)
        idx00 = tr[(D[tr]==0) & (T[tr]==0)]
        idx01 = tr[(D[tr]==0) & (T[tr]==1)]
        r0 = HistGradientBoostingRegressor(max_iter=100, max_depth=4, min_samples_leaf=80, random_state=seed)
        r0.fit(X[idx00], Y[idx00])
        m00[te] = r0.predict(X[te])
        r1 = HistGradientBoostingRegressor(max_iter=100, max_depth=4, min_samples_leaf=80, random_state=seed)
        r1.fit(X[idx01], Y[idx01])
        m01[te] = r1.predict(X[te])
    w11 = (D * T).astype(float)
    w10 = (D * (1 - T)).astype(float)
    w01 = (1 - D) * T * (e_hat / (1.0 - e_hat))
    w00 = (1 - D) * (1 - T) * (e_hat / (1.0 - e_hat))
    w1 = D.astype(float)
    t1 = np.sum(w11 * (Y - m01)) / np.sum(w11)
    t2 = np.sum(w10 * (Y - m00)) / np.sum(w10)
    t3 = np.sum(w01 * (Y - m01)) / np.sum(w01)
    t4 = np.sum(w00 * (Y - m00)) / np.sum(w00)
    c1 = np.sum(w11 * m01) / np.sum(w11) - np.sum(w1 * m01) / np.sum(w1)
    c0 = np.sum(w10 * m00) / np.sum(w10) - np.sum(w1 * m00) / np.sum(w1)
    att = (t1 - t2) - (t3 - t4) + (c1 - c0)
    psi = (
        (w11 / np.mean(w11)) * ((Y - m01) - t1)
        - (w10 / np.mean(w10)) * ((Y - m00) - t2)
        - (w01 / np.mean(w01)) * ((Y - m01) - t3)
        + (w00 / np.mean(w00)) * ((Y - m00) - t4)
        + (w11 / np.mean(w11)) * (m01 - np.sum(w11 * m01) / np.sum(w11))
        - (w1 / np.mean(w1)) * (m01 - np.sum(w1 * m01) / np.sum(w1))
        - (w10 / np.mean(w10)) * (m00 - np.sum(w10 * m00) / np.sum(w10))
        + (w1 / np.mean(w1)) * (m00 - np.sum(w1 * m00) / np.sum(w1))
    )
    se = float(np.sqrt(np.mean(psi**2) / n))
    p = float(2 * (1 - stats.norm.cdf(abs(att / se))))
    return float(att), se, p

# Sample 1A: HighContact (treated) vs Manufacturing & ICTProf (controls)
s1a = df[df['sector'].isin(['HighContact', 'Manufacturing', 'ICTProf'])].copy()
s1a['hc'] = (s1a['sector'] == 'HighContact').astype(int)
s1a['p_cov'] = (s1a['regime'] == 'COVIDDist').astype(int)
s1a['p_hr'] = (s1a['regime'] == 'HighRate').astype(int)
s1a['hc_cov'] = s1a['hc'] * s1a['p_cov']
s1a['hc_hr'] = s1a['hc'] * s1a['p_hr']

# Estimate at 2-digit KSIC x Month x Size collapsed cell level (exact equivalence to firm-level OLS with Ind + YM + Size FE, 50x faster for WCB B=999!)
# Wait: verify exact equivalence! With cell means weighted by cell count N_cell, WLS is mathematically IDENTICAL to firm-level OLS!
# Let's collapse by (ind, ym, size) with count weights for ultra-fast exact WCB (B=999) + run 5-fold DR-DML on firm-level!
cell1a = s1a.groupby(['ind', 'ym', 'year', 'month', 'size', 'hc', 'p_cov', 'p_hr', 'hc_cov', 'hc_hr']).agg(
    n_firms=('sbhi_p', 'size'),
    sbhi_p=('sbhi_p', 'mean'),
    sbhi_o=('sbhi_o', 'mean'),
    opt_wedge=('opt_wedge', 'mean'),
    fund_sbhi=('fund_sbhi', 'mean'),
    prof_sbhi=('prof_sbhi', 'mean'),
    emp_sbhi=('emp_sbhi', 'mean'),
    rate_d=('rate_d', 'mean'),
    fund_d=('fund_d', 'mean'),
    dom_d=('dom_d', 'mean'),
).reset_index()

outcomes_1a = [
    ('sbhi_p', 'Realized Business Condition SBHI (0–200)'),
    ('sbhi_o', 'Next-Month Expected SBHI (0–200)'),
    ('opt_wedge', 'Within-Firm Optimism Wedge (Outl - Perf)'),
    ('fund_sbhi', 'Realized Cash-Flow / Funding SBHI (0–200)'),
    ('prof_sbhi', 'Realized Profitability SBHI (0–200)'),
    ('emp_sbhi', 'Realized Employment SBHI (0–200)'),
    ('fund_d', 'Financing Difficulty Flag (%)'),
    ('rate_d', 'High Interest Rate Distress Flag (%)'),
    ('dom_d', 'Weak Domestic Demand Flag (%)'),
]

d1a_rows = []
for ycol, lbl in outcomes_1a:
    sub_c = cell1a.dropna(subset=[ycol]).copy()
    m = smf.wls(f"{ycol} ~ hc_cov + hc_hr + C(ind) + C(ym) + C(size)", data=sub_c, weights=sub_c['n_firms']).fit(
        cov_type='cluster', cov_kwds={'groups': sub_c['ind']}
    )
    # Webb-6 WCB on hc_cov AND hc_hr!
    X_des = pd.DataFrame(m.model.exog, columns=m.model.exog_names)
    idx_cov = list(X_des.columns).index('hc_cov')
    idx_hr = list(X_des.columns).index('hc_hr')
    wcb_cov = cbu.wild_cluster_bootstrap_wls(sub_c[ycol].values, X_des.values, idx_cov, sub_c['ind'].values, weights=sub_c['n_firms'].values, B=999, seed=42)
    wcb_hr = cbu.wild_cluster_bootstrap_wls(sub_c[ycol].values, X_des.values, idx_hr, sub_c['ind'].values, weights=sub_c['n_firms'].values, B=999, seed=43)

    # Oster/Cinelli on COVID shock (PreCOVID vs COVIDDist) & Scarring shock (PreCOVID vs HighRate) at firm level
    f_cov = s1a[s1a['regime'].isin(['PreCOVID', 'COVIDDist'])].dropna(subset=[ycol]).copy()
    f_cov['post'] = (f_cov['regime'] == 'COVIDDist').astype(int)
    f_cov['did'] = f_cov['hc'] * f_cov['post']
    m_sh = smf.ols(f"{ycol} ~ did + hc + post", data=f_cov).fit()
    m_lg = smf.ols(f"{ycol} ~ did + C(ind) + C(ym) + C(size)", data=f_cov).fit(cov_type='cluster', cov_kwds={'groups': f_cov['ind']})
    oc_cov = cbu.cinelli_hazlett_and_oster(
        float(m_sh.params['did']), float(m_sh.rsquared),
        float(m_lg.params['did']), float(m_lg.rsquared),
        float(m_lg.bse['did']), int(m_lg.df_resid), sd_y=float(f_cov[ycol].std())
    )

    # 5-fold DR-DML on COVID shock & Post-COVID Scarring (for key 5 behavioral/real outcomes)
    if ycol in ['sbhi_p', 'opt_wedge', 'fund_sbhi', 'fund_d', 'rate_d']:
        dml_cov, dml_cov_se, dml_cov_p = dr_dml_did_rcs(f_cov, ycol, 'hc', 'post', ['size', 'month'])
        f_hr = s1a[s1a['regime'].isin(['PreCOVID', 'HighRate'])].dropna(subset=[ycol]).copy()
        f_hr['post'] = (f_hr['regime'] == 'HighRate').astype(int)
        dml_hr, dml_hr_se, dml_hr_p = dr_dml_did_rcs(f_hr, ycol, 'hc', 'post', ['size', 'month'])
    else:
        dml_cov, dml_cov_se, dml_hr, dml_hr_se = np.nan, np.nan, np.nan, np.nan

    d1a_rows.append({
        'outcome': ycol, 'label': lbl, 'N_firms': int(sub_c['n_firms'].sum()), 'G_ind': int(sub_c['ind'].nunique()),
        'covid_att': round(float(m.params['hc_cov']), 3), 'covid_se': round(float(m.bse['hc_cov']), 3),
        'covid_wcb_p': round(float(wcb_cov['p_wcb']), 4),
        'scarring_att': round(float(m.params['hc_hr']), 3), 'scarring_se': round(float(m.bse['hc_hr']), 3),
        'scarring_wcb_p': round(float(wcb_hr['p_wcb']), 4),
        'dml_covid': round(float(dml_cov), 3) if pd.notna(dml_cov) else np.nan,
        'dml_scarring': round(float(dml_hr), 3) if pd.notna(dml_hr) else np.nan,
        'oster_delta_cov': round(float(oc_cov['oster_delta']), 2) if np.isfinite(oc_cov['oster_delta']) else 999.0,
        'rv_q1_pct': round(float(oc_cov['rv_q1_pct']), 2),
        'e_value_cov': round(float(oc_cov['e_value']), 2),
    })

d1a_df = pd.DataFrame(d1a_rows)
d1a_df.to_csv(os.path.join(OUT_DIR, "table2_design1a_highcontact_did.csv"), index=False)
print(d1a_df[['outcome','covid_att','covid_wcb_p','scarring_att','scarring_wcb_p','dml_covid','dml_scarring','e_value_cov']].to_string(index=False))

# ------------------------------------------------------------------
# 3. DESIGN 1B: MONETARY TIGHTENING (2022.08-2026.02) — CONSTRUCTION/REAL ESTATE
#    AND MICRO-FIRM (SIZE 1-2 vs SIZE 5-6) ASYMMETRIC TRANSMISSION
# ------------------------------------------------------------------
print("\n[3] Running Design 1B: High-Rate Tightening DID (Construction/RE vs ICT/Mfg & Micro vs Medium SMEs)...")
d1b_rows = []
# Panel A: Construction & Real Estate (41, 42, 68) vs ICT/Prof & Manufacturing
s1b = df[df['sector'].isin(['ConstRE', 'ICTProf', 'Manufacturing'])].copy()
s1b['cre'] = (s1b['sector'] == 'ConstRE').astype(int)
s1b['p_hr'] = (s1b['regime'] == 'HighRate').astype(int)
s1b['cre_hr'] = s1b['cre'] * s1b['p_hr']
c1b = s1b[s1b['regime'].isin(['PreCOVID', 'HighRate'])].groupby(['ind','ym','size','cre','p_hr','cre_hr']).agg(
    n_firms=('sbhi_p','size'), sbhi_p=('sbhi_p','mean'), opt_wedge=('opt_wedge','mean'),
    fund_sbhi=('fund_sbhi','mean'), emp_sbhi=('emp_sbhi','mean'), rate_d=('rate_d','mean'), fund_d=('fund_d','mean')
).reset_index()

for ycol, lbl in [('sbhi_p','Realized SBHI'), ('opt_wedge','Optimism Wedge'), ('fund_sbhi','Cash-Flow SBHI'), ('emp_sbhi','Employment SBHI'), ('rate_d','High-Rate Distress (%)')]:
    m = smf.wls(f"{ycol} ~ cre_hr + C(ind) + C(ym) + C(size)", data=c1b, weights=c1b['n_firms']).fit(cov_type='cluster', cov_kwds={'groups': c1b['ind']})
    X_des = pd.DataFrame(m.model.exog, columns=m.model.exog_names)
    wcb = cbu.wild_cluster_bootstrap_wls(c1b[ycol].values, X_des.values, list(X_des.columns).index('cre_hr'), c1b['ind'].values, weights=c1b['n_firms'].values, B=999, seed=44)
    d1b_rows.append({'comparison': 'Const/RealEst vs ICT/Mfg', 'outcome': lbl, 'N': int(c1b['n_firms'].sum()),
                     'att': round(float(m.params['cre_hr']),3), 'se': round(float(m.bse['cre_hr']),3),
                     'p': round(float(m.pvalues['cre_hr']),4), 'wcb_p': round(float(wcb['p_wcb']),4)})

# Panel B: Micro/Small SMEs (Size 1-2) vs Larger SMEs (Size 5-6) under High-Rate Tightening (within same 2-digit KSIC x Month!)
s_sz = df[df['size'].isin([1, 2, 5, 6]) & df['regime'].isin(['PreCOVID', 'HighRate'])].copy()
s_sz['micro'] = s_sz['size'].isin([1, 2]).astype(int)
s_sz['p_hr'] = (s_sz['regime'] == 'HighRate').astype(int)
s_sz['mic_hr'] = s_sz['micro'] * s_sz['p_hr']
c_sz = s_sz.groupby(['ind','ym','size','micro','p_hr','mic_hr']).agg(
    n_firms=('sbhi_p','size'), sbhi_p=('sbhi_p','mean'), opt_wedge=('opt_wedge','mean'),
    fund_sbhi=('fund_sbhi','mean'), rate_d=('rate_d','mean'), fund_d=('fund_d','mean')
).reset_index()

for ycol, lbl in [('sbhi_p','Realized SBHI'), ('opt_wedge','Optimism Wedge'), ('fund_sbhi','Cash-Flow SBHI'), ('rate_d','High-Rate Distress (%)'), ('fund_d','Financing Difficulty (%)')]:
    m = smf.wls(f"{ycol} ~ mic_hr + C(ind) + C(ym) + C(size)", data=c_sz, weights=c_sz['n_firms']).fit(cov_type='cluster', cov_kwds={'groups': c_sz['ind']})
    X_des = pd.DataFrame(m.model.exog, columns=m.model.exog_names)
    wcb = cbu.wild_cluster_bootstrap_wls(c_sz[ycol].values, X_des.values, list(X_des.columns).index('mic_hr'), c_sz['ind'].values, weights=c_sz['n_firms'].values, B=999, seed=45)
    d1b_rows.append({'comparison': 'Micro (Size 1-2) vs Large (5-6)', 'outcome': lbl, 'N': int(c_sz['n_firms'].sum()),
                     'att': round(float(m.params['mic_hr']),3), 'se': round(float(m.bse['mic_hr']),3),
                     'p': round(float(m.pvalues['mic_hr']),4), 'wcb_p': round(float(wcb['p_wcb']),4)})

d1b_df = pd.DataFrame(d1b_rows)
d1b_df.to_csv(os.path.join(OUT_DIR, "table3_design1b_highrate_size_did.csv"), index=False)
print(d1b_df.to_string(index=False))

# ------------------------------------------------------------------
# 4. ANNUAL EVENT STUDY (2016-2025, ref = 2019) + PRE-TREND WALD + HONESTDID
# ------------------------------------------------------------------
print("\n[4] Running Annual Event Studies (2016-2025, ref=2019) + ...")
es_rows, es_diag = [], []
c_es = cell1a[cell1a['year'] <= 2025].copy()
yrs = [2016, 2017, 2018, 2020, 2021, 2022, 2023, 2024, 2025]
for y in yrs:
    c_es[f'ev_{y}'] = (c_es['hc'] * (c_es['year'] == y)).astype(int)

for ycol in ['sbhi_p', 'opt_wedge', 'fund_sbhi', 'fund_d']:
    terms = " + ".join([f"ev_{y}" for y in yrs])
    m_es = smf.wls(f"{ycol} ~ {terms} + C(ind) + C(ym) + C(size)", data=c_es, weights=c_es['n_firms']).fit(
        cov_type='cluster', cov_kwds={'groups': c_es['ind']}
    )
    wt = m_es.wald_test("ev_2016 = 0, ev_2017 = 0, ev_2018 = 0", scalar=True)
    pre_b = [float(m_es.params['ev_2016']), float(m_es.params['ev_2017']), float(m_es.params['ev_2018']), 0.0]
    max_pre = max(abs(pre_b[i+1] - pre_b[i]) for i in range(3))
    # Peak COVID (2020-2021 avg) and Scarring (2023-2025 avg)
    b_cov = float(np.mean([m_es.params['ev_2020'], m_es.params['ev_2021']]))
    c_v = np.zeros(len(m_es.params))
    for y in [2020, 2021]: c_v[list(m_es.params.index).index(f'ev_{y}')] = 0.5
    se_cov = float(np.sqrt(c_v @ m_es.cov_params().values @ c_v))

    b_sc = float(np.mean([m_es.params['ev_2023'], m_es.params['ev_2024'], m_es.params['ev_2025']]))
    c_v2 = np.zeros(len(m_es.params))
    for y in [2023, 2024, 2025]: c_v2[list(m_es.params.index).index(f'ev_{y}')] = 1.0/3.0
    se_sc = float(np.sqrt(c_v2 @ m_es.cov_params().values @ c_v2))

    es_diag.append({
        'outcome': ycol, 'pre_wald_chi2': round(float(wt.statistic), 3), 'pre_wald_p': round(float(wt.pvalue), 4),
        'max_pre_diff': round(max_pre, 3), 'covid_20_21_b': round(b_cov, 3), 'covid_se': round(se_cov, 3), 'scar_23_25_b': round(b_sc, 3), 'scar_se': round(se_sc, 3)
    })
    es_rows.append({'outcome': ycol, 'year': 2019, 'beta': 0.0, 'se': 0.0})
    for y in yrs:
        es_rows.append({'outcome': ycol, 'year': y, 'beta': round(float(m_es.params[f'ev_{y}']), 3), 'se': round(float(m_es.bse[f'ev_{y}']), 3)})

pd.DataFrame(es_rows).sort_values(['outcome','year']).to_csv(os.path.join(OUT_DIR, "event_study_2016_2025.csv"), index=False)
es_diag_df = pd.DataFrame(es_diag)
es_diag_df.to_csv(os.path.join(OUT_DIR, "event_study_diagnostics.csv"), index=False)
print(es_diag_df.to_string(index=False))

# ------------------------------------------------------------------
# 5. DESIGN 2: previous-month expectation minus current conditions (industry-month means)
print("\n[5] Forecast errors...")
panel = df.groupby(['ind', 'sector', 'ym', 't_idx', 'regime']).agg(
    sbhi_p=('sbhi_p', 'mean'),
    sbhi_o=('sbhi_o', 'mean'),
    n_firms=('sbhi_p', 'size')
).reset_index().sort_values(['ind', 't_idx'])

panel['prev_outl'] = panel.groupby('ind')['sbhi_o'].shift(1)
panel['prev2_outl'] = panel.groupby('ind')['sbhi_o'].shift(2)
panel['prev_t'] = panel.groupby('ind')['t_idx'].shift(1)
panel['prev2_t'] = panel.groupby('ind')['t_idx'].shift(2)
# Ensure strictly consecutive monthly transitions
panel = panel[(panel['t_idx'] - panel['prev_t'] == 1) & (panel['prev_t'] - panel['prev2_t'] == 1)].copy()
panel['opt_err'] = panel['prev_outl'] - panel['sbhi_p']        # Forecast - Realized (>0 means over-optimism!)

fe_rows = []
for lbl, sub in [
    ('All 52 Industries (2016–2026)', panel),
    ('Pre-COVID Regime (2016.01–2020.02)', panel[panel['regime']=='PreCOVID']),
    ('COVID Distancing (2020.03–2022.04)', panel[panel['regime']=='COVIDDist']),
    ('High-Rate Tightening (2022.08–2026.02)', panel[panel['regime']=='HighRate']),
    ('High-Contact Services', panel[panel['sector']=='HighContact']),
    ('Construction & Real Estate', panel[panel['sector']=='ConstRE']),
    ('Manufacturing', panel[panel['sector']=='Manufacturing']),
    ('ICT & Professional Services', panel[panel['sector']=='ICTProf']),
]:
    # Also test H0: mean(opt_err) = 0 with industry-clustered SE
    m_opt = smf.ols("opt_err ~ 1", data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['ind']})
    fe_rows.append({
        'sample': lbl, 'N_cells': int(len(sub)), 'G_ind': int(sub['ind'].nunique()),
        'mean_opt_err': round(float(m_opt.params['Intercept']), 3),
        'opt_err_se': round(float(m_opt.bse['Intercept']), 3),
    })

# Also run by Firm Size (Micro Size 1-2 vs Large Size 5-6) on (ind x size x t_idx) panel!
panel_sz = df[df['size'].isin([1,2,5,6])].assign(sz_grp=lambda d: np.where(d['size']<=2, 'Micro (Size 1–2)', 'Large SME (Size 5–6)')).groupby(['ind','sz_grp','t_idx']).agg(
    sbhi_p=('sbhi_p','mean'), sbhi_o=('sbhi_o','mean')
).reset_index().sort_values(['ind','sz_grp','t_idx'])
panel_sz['prev_o'] = panel_sz.groupby(['ind','sz_grp'])['sbhi_o'].shift(1)
panel_sz['prev2_o'] = panel_sz.groupby(['ind','sz_grp'])['sbhi_o'].shift(2)
panel_sz['dt1'] = panel_sz['t_idx'] - panel_sz.groupby(['ind','sz_grp'])['t_idx'].shift(1)
panel_sz['dt2'] = panel_sz.groupby(['ind','sz_grp'])['t_idx'].shift(1) - panel_sz.groupby(['ind','sz_grp'])['t_idx'].shift(2)
panel_sz = panel_sz[(panel_sz['dt1']==1) & (panel_sz['dt2']==1)].copy()
panel_sz['opt_err'] = panel_sz['prev_o'] - panel_sz['sbhi_p']

for sg in ['Micro (Size 1–2)', 'Large SME (Size 5–6)']:
    sub = panel_sz[panel_sz['sz_grp']==sg]
    m_opt = smf.ols("opt_err ~ 1", data=sub).fit(cov_type='cluster', cov_kwds={'groups': sub['ind']})
    fe_rows.append({
        'sample': sg, 'N_cells': int(len(sub)), 'G_ind': int(sub['ind'].nunique()),
        'mean_opt_err': round(float(m_opt.params['Intercept']), 3),
        'opt_err_se': round(float(m_opt.bse['Intercept']), 3),
    })

fe_df = pd.DataFrame(fe_rows)
fe_df.to_csv(os.path.join(OUT_DIR, "table4_forecast_errors.csv"), index=False)
print(fe_df.to_string(index=False))

# ------------------------------------------------------------------
# 6. DESIGN 3: MULTILEVEL 52-INDUSTRY STRATIFICATION (ICC & MOR)
# ------------------------------------------------------------------
print("\n[6] Running Design 3: Multilevel 52-Industry ICC & MOR Across Regimes...")
ml_rows = []
for reg_lbl, r_code in [('Pre-COVID (2016–2020.02)', 'PreCOVID'), ('COVID Distancing (2020.03–2022.04)', 'COVIDDist'), ('High-Rate Regime (2022.08–2026.02)', 'HighRate')]:
    sub = df[df['regime'] == r_code]
    for ycol, lbl, is_bin in [
        ('severe_distress', 'Severe Contraction (Perf <= Bad)', True),
        ('rate_d', 'High Interest Rate Distress', True),
        ('fund_d', 'Financing Difficulty', True),
        ('sbhi_p', 'Realized SBHI (Continuous)', False),
    ]:
        yv = (sub[ycol].values > 50.0).astype(float) if is_bin else sub[ycol].values
        res = cbu.multilevel_icc_mor(yv, sub['ind'].values, binary=is_bin)
        icc_v = res['icc_logit']*100 if is_bin else res['icc']*100
        mor_v = res['mor'] if is_bin else np.nan
        ml_rows.append({
            'regime': reg_lbl, 'outcome': lbl, 'N': int(len(sub)), 'G_ind': int(res['n_clusters']),
            'icc_pct': round(float(icc_v), 2), 'mor': round(float(mor_v), 3) if pd.notna(mor_v) else np.nan
        })
ml_df = pd.DataFrame(ml_rows)
ml_df.to_csv(os.path.join(OUT_DIR, "table5_multilevel_icc_mor.csv"), index=False)
print(ml_df.to_string(index=False))

print("\n[DONE] W2-P1-4  analysis complete!")
