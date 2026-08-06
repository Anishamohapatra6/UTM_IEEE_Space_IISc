"""
inspect_data_v2.py
──────────────────
Prints ONLY the structure, shape, and data-type of every key variable.
No solver called. No results printed.

Run from the same directory as:
  temporal.py
  flow_matrix_county_named.csv
  distance_matrix_county_named.csv
"""

import pandas as pd
import numpy as np
import sys, warnings, os
warnings.filterwarnings("ignore")
os.environ["GRB_LICENSE_FILE"] = ""

# ── Parameters (copied from temporal.py) ─────────────────────────────────────
PARAMS = {
    'β_cd': -0.0231, 'β_t': -0.0313, 'β_cf': -0.018, 'β_Df': 0.0125,
    'D_minf': 10, 'D_maxf': 70,
    'α': 0.8, 'χ': 0.9, 'δ': 0.9,
    'fuel_price_per_gallon': 3.30, 'fuel_efficiency_mpg': 24.6,
    'taxi_base_rate': 2.85, 'taxi_rate_per_mile': 2.70,
    'evtol_rate_per_mile': 5.73,
    'air_speed': 150.0,
}
_CAL_WD = 260/364; _CAL_WE = 104/364
TIME_PERIODS = {
    'WD_AM_Peak':         {'ground_speed_mph':22,'eta_t':0.50,'taxi_multiplier':1.50,'evtol_multiplier':1.25,'flow_fraction':_CAL_WD*0.70*(3/6)},
    'WD_Midday_OffPeak':  {'ground_speed_mph':38,'eta_t':0.40,'taxi_multiplier':1.00,'evtol_multiplier':1.00,'flow_fraction':_CAL_WD*0.30*(6/8)},
    'WD_PM_Peak':         {'ground_speed_mph':20,'eta_t':0.55,'taxi_multiplier':1.65,'evtol_multiplier':1.30,'flow_fraction':_CAL_WD*0.70*(3/6)},
    'WD_Evening_OffPeak': {'ground_speed_mph':48,'eta_t':0.38,'taxi_multiplier':1.15,'evtol_multiplier':1.10,'flow_fraction':_CAL_WD*0.30*(2/8)},
    'WE_Peak':            {'ground_speed_mph':32,'eta_t':0.45,'taxi_multiplier':1.80,'evtol_multiplier':1.35,'flow_fraction':_CAL_WE*0.70},
    'WE_OffPeak':         {'ground_speed_mph':42,'eta_t':0.38,'taxi_multiplier':1.00,'evtol_multiplier':1.00,'flow_fraction':_CAL_WE*0.30},
}

def sep(t): print(f"\n{'═'*65}\n  {t}\n{'═'*65}")
def blank(): print()

# ── Load data ─────────────────────────────────────────────────────────────────
try:
    flow_df     = pd.read_csv("flow_matrix_county_named.csv",     index_col=0)
    distance_df = pd.read_csv("distance_matrix_county_named.csv", index_col=0)
except FileNotFoundError as e:
    print(f"ERROR: {e}"); sys.exit(1)

common = sorted(set(flow_df.index) & set(distance_df.index))
flow_df     = flow_df.loc[common, common].fillna(0)
distance_df = distance_df.loc[common, common].fillna(0)
nodes = common; N = len(nodes)

# ─────────────────────────────────────────────────────────────────────────────
sep("1.  W^ann_ij  —  Annual OD demand matrix")
print(f"""
  Python type : pandas DataFrame
  Shape       : {flow_df.shape[0]} rows × {flow_df.shape[1]} cols
  Meaning     : W^ann_ij  =  annual trips from county i to county j
  Index       : county names (both rows and columns)
  Dtype       : {flow_df.dtypes.unique().tolist()}
  Non-zero    : {(flow_df.values>0).sum()} of {flow_df.size} entries
               ({100*(flow_df.values>0).sum()/flow_df.size:.1f}% populated)
  Min / Max   : {flow_df.values.min():.0f}  /  {flow_df.values.max():.0f}  trips/year
  Total sum   : {flow_df.values.sum():,.0f}  trips/year  (annual statewide)

  This is a FULL N×N MATRIX — one scalar value per (i,j) county pair.
  Diagonal entries (i=j) represent intra-county trips.
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("2.  d_ij  —  Distance matrix")
print(f"""
  Python type : pandas DataFrame
  Shape       : {distance_df.shape[0]} × {distance_df.shape[1]}
  Meaning     : straight-line distance between county centroids i and j (miles)
  Dtype       : {distance_df.dtypes.unique().tolist()}
  Min / Max   : {distance_df.values.min():.2f}  /  {distance_df.values.max():.2f}  miles
  Diagonal    : 0.0  (distance from a county to itself)

  SAME matrix used for both:
    road distance  d_ij  →  t^(t)_road via ground speed v^(t)_g
    air  distance  D^f_kl →  t_air     via air speed v_air
  (No separate road/air distance matrix — one matrix serves both.)

  This is a FULL N×N MATRIX — one scalar value per (i,j) pair.
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("3.  W^(t)_ij  —  Period-specific OD demand matrices")
period_flows = {pk: flow_df * cfg['flow_fraction'] for pk,cfg in TIME_PERIODS.items()}
total_check  = sum(cfg['flow_fraction'] for cfg in TIME_PERIODS.values())
print(f"""
  Python type : dict  with  {len(period_flows)}  keys
  Keys        : {list(period_flows.keys())}

  Each value  : pandas DataFrame  of shape  {list(period_flows.values())[0].shape}
                (identical shape to W^ann — one scaled copy per period)

  How created : W^(t)_ij  =  f_t  ×  W^ann_ij   (scalar × entire matrix)

  Flow fractions f_t:""")
for pk,cfg in TIME_PERIODS.items():
    wt = flow_df * cfg['flow_fraction']
    print(f"    {pk:<24}  f_t = {cfg['flow_fraction']:.4f}   "
          f"sum = {wt.values.sum():>12,.0f}  trips/year")
print(f"""
  Sum of all f_t : {total_check:.6f}  (must = 1.000000 ✓)

  SUMMARY: W^(t)_ij is a MATRIX (N×N DataFrame) for each of the 6 periods.
           It is NOT a single value — it is a full 88×88 demand table.
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("4.  t^(t)_road(i,j)  and  t_air(k,l)  —  Travel time matrices")
gs   = TIME_PERIODS['WD_AM_Peak']['ground_speed_mph']
t_road_am = distance_df / gs   * 60
t_air     = distance_df / PARAMS['air_speed'] * 60
print(f"""
  t^(t)_road(i,j):
    Python type : pandas DataFrame
    Shape       : {t_road_am.shape[0]} × {t_road_am.shape[1]}
    Formula     : t^(t)_road(i,j)  =  60 × d_ij / v^(t)_g   [minutes]
    Period-dep  : YES — changes every period because v^(t)_g changes
    Min / Max   : {t_road_am.values.min():.2f}  /  {t_road_am.values.max():.2f}  minutes
    Example     : WD_AM_Peak uses  v^(t)_g = {gs} mph  →  max = {t_road_am.values.max():.1f} min

  t_air(k,l):
    Python type : pandas DataFrame
    Shape       : {t_air.shape[0]} × {t_air.shape[1]}
    Formula     : t_air(k,l)  =  60 × d_kl / v_air           [minutes]
    Period-dep  : NO — same matrix for all 6 periods (v_air = {PARAMS['air_speed']} mph constant)
    Min / Max   : {t_air.values.min():.2f}  /  {t_air.values.max():.2f}  minutes

  Both are FULL N×N MATRICES of scalar float values.
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("5.  probs[(i,j)]  —  Mode choice result per OD pair")

# Run full mode choice on WD_AM_Peak (no solver, just logic)
from math import exp as mexp, inf
def run_mode_choice_full(W, d, t_road, t_air, cfg):
    P=PARAMS; eta=cfg['eta_t']; tm=cfg['taxi_multiplier']; em=cfg['evtol_multiplier']
    ns=W.index.tolist(); probs={}
    for i in ns:
        for j in ns:
            if W.loc[i,j]<=0: continue
            t_ij=t_road.loc[i,j]
            c_drv=(P['fuel_price_per_gallon']/P['fuel_efficiency_mpg'])*d.loc[i,j]
            U_drv=P['β_cd']*c_drv + P['β_t']*t_ij
            best_u=-inf; best_r=None; best_t=None
            for k in ns:
                for l in ns:
                    flt=d.loc[k,l]
                    if not(P['D_minf']<=flt<=P['D_maxf']): continue
                    t_ev=t_road.loc[i,k]+t_air.loc[k,l]+t_road.loc[l,j]
                    if t_ev>(1-eta)*t_ij: continue
                    c_ik=tm*(P['taxi_base_rate']+P['taxi_rate_per_mile']*max(0,d.loc[i,k]-1/9))
                    c_lj=tm*(P['taxi_base_rate']+P['taxi_rate_per_mile']*max(0,d.loc[l,j]-1/9))
                    c_kl=P['evtol_rate_per_mile']*em*flt
                    U_ev=P['β_cf']*(c_ik+c_kl+c_lj)+P['β_Df']*flt+P['β_t']*t_ev
                    if U_ev>best_u: best_u=U_ev; best_r=(k,l); best_t=t_ev
            if best_r:
                prob=1.0/(1.0+mexp(U_drv-best_u))
                probs[(i,j)]={'route':best_r,'prob':prob,
                              'time_saved_pct':100*(t_ij-best_t)/t_ij if t_ij>0 else 0}
            else:
                probs[(i,j)]={'route':None,'prob':0.0,'time_saved_pct':0.0}
    return probs

print("  Running mode choice on full 88×88 matrix (WD_AM_Peak)...")
print("  (This takes ~1–2 minutes — no solver, pure Python loops)")
print()
cfg_am = TIME_PERIODS['WD_AM_Peak']
t_road_full = distance_df / cfg_am['ground_speed_mph'] * 60
W_period    = flow_df * cfg_am['flow_fraction']
probs = run_mode_choice_full(W_period, distance_df, t_road_full, t_air, cfg_am)

# Analyse structure
total_od    = len(probs)
viable      = [(i,j) for (i,j),v in probs.items() if v['route'] is not None]
non_viable  = [(i,j) for (i,j),v in probs.items() if v['route'] is None]
probs_vals  = [v['prob'] for v in probs.values()]
ex_v  = probs[viable[0]]   if viable   else None
ex_nv = probs[non_viable[0]] if non_viable else None

print(f"""
  Python type : dict
  Key type    : tuple (i, j)  — a specific OD county-name pair
  # keys      : {total_od}  (one entry per OD pair where W^(t)_ij > 0)

  Each value is a dict with exactly 3 fields:

    Field            Type      Meaning
    ─────────────────────────────────────────────────────────────────
    'route'          tuple     (k*, l*)  — best hub pair selected by
                     or None             argmax of U^f_iklj
                                         None if no viable route exists
    'prob'           float     P_ij  ∈ [0,1] — eVTOL mode-choice prob
    'time_saved_pct' float     TS_ij (%) — % time saved vs driving

  VIABLE OD pairs   (route ≠ None) : {len(viable):>5}  of {total_od}  ({100*len(viable)/total_od:.1f}%)
  NON-VIABLE pairs  (route = None) : {len(non_viable):>5}  of {total_od}  ({100*len(non_viable)/total_od:.1f}%)""")

if ex_v:
    print(f"""
  Example VIABLE pair:
    Key          : {viable[0]}
    'route'      : {ex_v['route']}   ← (k*, l*) = best hub pair
    'prob'       : {ex_v['prob']:.6f}       ← P_ij scalar
    'time_saved' : {ex_v['time_saved_pct']:.2f}%""")
if ex_nv:
    print(f"""
  Example NON-VIABLE pair:
    Key          : {non_viable[0]}
    'route'      : None              ← no route passes both gates
    'prob'       : 0.0               ← contributes nothing to MILP""")

print(f"""
  Probability distribution across ALL OD pairs:
    min   : {min(probs_vals):.6f}
    max   : {max(probs_vals):.6f}
    mean  : {np.mean(probs_vals):.6f}
    median: {np.median(probs_vals):.6f}
    zero  : {sum(1 for p in probs_vals if p==0)}  pairs have P_ij = 0  (non-viable)

  KEY POINT: P_ij is a SCALAR per OD pair, NOT a matrix.
             probs is a SPARSE DICT — only pairs with W^(t)_ij > 0 appear.
             The full N×N grid would have {N*N} entries; dict has {total_od}.
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("6.  W^eff_ij(t)  —  Effective OD demand  =  W^(t)_ij × P_ij")
W_eff_vals = [W_period.loc[i,j]*probs[(i,j)]['prob'] for (i,j) in probs if probs[(i,j)]['route']]
print(f"""
  Python type : NOT stored as a separate variable in temporal.py
  Used as     : W_period.loc[i,j] × probs[(i,j)]['prob']  — computed inline

  Conceptually: N×N matrix   (same shape as W^ann and W^(t))
  In practice : sparse — only viable (i,j) pairs have non-zero values

  If materialised it would be:
    Shape     : {N} × {N}
    Non-zero  : {len(W_eff_vals)}  entries  (only viable OD pairs)
    Min / Max : {min(W_eff_vals):.4f}  /  {max(W_eff_vals):.4f}  trips/year
    Total sum : {sum(W_eff_vals):,.2f}  trips/year  (captured eVTOL demand this period)

  SUMMARY: W^eff_ij = W^(t)_ij × P_ij
           This is an element-wise product — each (i,j) cell of W^(t)
           multiplied by its scalar P_ij.  Result is still conceptually
           an N×N matrix but stored implicitly (inline computation).
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("7.  O_eff[i]  and  D_eff[j]  —  Effective origin / destination flow vectors")
O_eff = {nd: 0.0 for nd in nodes}
D_eff = {nd: 0.0 for nd in nodes}
for (i,j), data in probs.items():
    if data['route'] is not None:
        flow = W_period.loc[i,j] * data['prob']
        O_eff[i] += flow
        D_eff[j] += flow

O_vals = list(O_eff.values()); D_vals = list(D_eff.values())
O_nonzero = sum(1 for v in O_vals if v>0)
D_nonzero = sum(1 for v in D_vals if v>0)

print(f"""
  O_eff:
    Python type : dict   (str → float)
    Length      : {len(O_eff)}  entries  — one per county node
    Key         : county name (string)
    Value       : scalar float  (trips/year)
    Formula     : O_eff[i]  =  Σ_j  W^(t)_ij × P_ij
    Non-zero    : {O_nonzero} of {len(O_eff)} counties
    Min / Max   : {min(O_vals):.2f}  /  {max(O_vals):.2f}  trips/year
    Sum         : {sum(O_vals):,.2f}  trips/year

  D_eff:
    Python type : dict   (str → float)
    Length      : {len(D_eff)}  entries  — one per county node
    Key         : county name (string)
    Value       : scalar float  (trips/year)
    Formula     : D_eff[j]  =  Σ_i  W^(t)_ij × P_ij
    Non-zero    : {D_nonzero} of {len(D_eff)} counties
    Min / Max   : {min(D_vals):.2f}  /  {max(D_vals):.2f}  trips/year
    Sum         : {sum(D_vals):,.2f}  trips/year

  Note: sum(O_eff) = sum(D_eff) = {sum(O_vals):,.2f}  ✓  (same total flow)

  SUMMARY: O_eff and D_eff are VECTORS of length N=88.
           Each element is a SCALAR (one number per county).
           They are NOT matrices.
           O_eff[i] = how much effective eVTOL flow originates at county i.
           D_eff[j] = how much effective eVTOL flow terminates at county j.
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("8.  taxiUSD[i][k]  and  evtolUSD[k][l]  —  Pre-computed cost tables")
tm = cfg_am['taxi_multiplier']; em = cfg_am['evtol_multiplier']; P = PARAMS
# Sample 3×3 only for display speed
sample_n = nodes[:3]
taxi_sample  = {}; evtol_sample = {}
for i in sample_n:
    taxi_sample[i]  = {}; evtol_sample[i] = {}
    for k in sample_n:
        d_ik = distance_df.loc[i,k]
        taxi_sample[i][k]  = tm*(P['taxi_base_rate']+P['taxi_rate_per_mile']*max(0,d_ik-1/9))
        evtol_sample[i][k] = P['evtol_rate_per_mile']*em*d_ik

print(f"""
  taxiUSD[i][k]:
    Python type : nested dict  →  taxiUSD[county_i][county_k]  =  scalar float ($)
    Full shape  : {N} × {N}  entries  (all county pairs)
    Formula     : m^(t)_taxi × (c_0 + c_1 × max(0, d_ik − ε))
    Embeds      : period multiplier m^(t)_taxi = {tm}×  (WD_AM_Peak)
    Meaning     : taxi fare in $ from county i to hub k for this period

  evtolUSD[k][l]:
    Python type : nested dict  →  evtolUSD[county_k][county_l]  =  scalar float ($)
    Full shape  : {N} × {N}  entries  (all hub-pair combinations)
    Formula     : r × m^(t)_evtol × d_kl
    Embeds      : period multiplier m^(t)_evtol = {em}×  (WD_AM_Peak)
    Meaning     : eVTOL flight cost in $ from hub k to hub l for this period

  Both are conceptually N×N MATRICES of dollar costs.
  Both are period-specific because the multipliers change per period.

  Sample taxiUSD (first 3 counties, WD_AM_Peak, m_taxi={tm}×):""")
for i in sample_n:
    for k in sample_n:
        print(f"    taxiUSD[{i}][{k}]  =  ${taxi_sample[i][k]:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
sep("9.  GUROBI DECISION VARIABLES  —  shapes only, no solve")
print(f"""
  z[i, k]:
    Type        : Gurobi binary variable  ∈ {{0, 1}}
    Dimensions  : N × N  =  {N} × {N}  =  {N*N} variables total
    Index       : (county_name_i,  county_name_k)
    Meaning     : z[i,k] = 1  →  county i is allocated to hub k
                  z[k,k] = 1  →  node k is itself an open hub

  y[i, k, l]:
    Type        : Gurobi continuous variable  ≥ 0
    Dimensions  : N × N × N  =  {N} × {N} × {N}  =  {N**3:,} variables total
    Index       : (county_name_i,  county_name_k,  county_name_l)
    Meaning     : flow originating from county i, routed from hub k to hub l
                  This is the 3-INDEX origin-disaggregated form.
                  i = origin county  (demand source)
                  k = departure hub
                  l = arrival hub

  x_iklj:
    NOT a Gurobi variable in this code.
    Resolved analytically: for each (i,j), only (k*,l*) from argmax is kept.
    x_iklj = 1 only for (k*,l*), 0 for all other (k,l) combinations.
    This pre-selection happens in calculate_mode_choice_probs() before Gurobi.

  v^f_iklj:
    NOT a Gurobi variable in this code.
    Computed as  v^f_ij = W^(t)_ij × P_ij  (Python float, pre-computed).
    Embedded inside O_eff and D_eff before the solver is called.
""")

# ─────────────────────────────────────────────────────────────────────────────
sep("10.  COMPLETE SUMMARY TABLE")
print(f"""
  Variable             Python form          Shape          Element
  ─────────────────────────────────────────────────────────────────────────
  W^ann_ij             DataFrame            {N}×{N}         int  (trips/year)
  d_ij = D^f_kl        DataFrame            {N}×{N}         float (miles)
  W^(t)_ij             DataFrame            {N}×{N}         float (trips/year)
                       (one per period, stored in dict 'period_flows')
  t^(t)_road(i,j)      DataFrame            {N}×{N}         float (minutes)
                       (recomputed each period from d_ij / v^(t)_g × 60)
  t_air(k,l)           DataFrame            {N}×{N}         float (minutes)
                       (single matrix, period-invariant)
  probs[(i,j)]         dict  tuple→dict     {total_od} entries  dict per OD pair
    .route = (k*,l*)   tuple or None                    best hub pair
    .prob  = P_ij      float                            scalar ∈ [0,1]
  W^eff_ij(t)          implicit             {N}×{N}         = W^(t)_ij × P_ij
                       (NOT stored; computed inline as needed)
  O_eff[i]             dict  str→float      {len(O_eff)} entries  float (trips/year)
                       VECTOR — one scalar per county
  D_eff[j]             dict  str→float      {len(D_eff)} entries  float (trips/year)
                       VECTOR — one scalar per county
  taxiUSD[i][k]        nested dict          {N}×{N}         float ($, period-specific)
  evtolUSD[k][l]       nested dict          {N}×{N}         float ($, period-specific)
  z[i,k]               Gurobi binary        {N}×{N}={N*N} vars  {{0,1}}
  y[i,k,l]             Gurobi continuous    {N}³={N**3:,} vars  float ≥ 0
  x_iklj               NOT in Gurobi        pre-selected analytically
  v^f_iklj             NOT in Gurobi        pre-computed as W^(t)×P_ij
  ─────────────────────────────────────────────────────────────────────────

  KEY POINTS FOR METHODOLOGY WRITING:
  1. W^ann, W^(t), d, t_road, t_air  →  write as MATRICES  (N×N)
  2. O_eff, D_eff                     →  write as VECTORS   (length N)
  3. W^eff_ij                         →  element-wise product W^(t)×P_ij
                                         conceptually a matrix but implicit
  4. P_ij                             →  scalar per OD pair (not a matrix)
  5. y[i,k,l]                         →  3-index flow variable (N³ entries)
  6. x_iklj, v^f_iklj                 →  theoretically needed in full MILP
                                         but pre-resolved before Gurobi
""")
print("Done — no solver called, no results printed.")