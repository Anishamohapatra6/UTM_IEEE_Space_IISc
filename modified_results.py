"""
skyport_corrected_tod.py
========================
Skyport Hub-Location Optimisation — Time-of-Day Disaggregation with
Three fully validated modifications.

BUGS FIXED
───────────────────────────────
  BUG 1  β_t sign was +0.0313  →  corrected to −0.0313.
         Positive β_t made more time = more utility, so driving was
         paradoxically preferred during congestion.  With −0.0313
         P(eVTOL) rises from ~0.7 % to ~10–14 % and increases during
         peak as expected.

  BUG 2  η_t direction was inverted.  The previous code LOWERED η_t
         during peak (0.20, 0.25), which double-dipped: t_road already
         grows by 1.82–2.00× from congestion, so lowering η_t as well
         produced indefensible 2.27–2.67× viability expansions.
         Corrected values are HIGHER during peak (see Modification 2).

  BUG 3  Taxi surge was a flat 2.0× for all peak periods.  Empirical
         research shows routine AM/PM rush = 1.30–1.65×; 2.0× is
         event/NYE-level, not routine commute.  Per-period research-
         calibrated multipliers now applied (Modification 3).

═══════════════════════════════════════════════════════════════════════

MODIFICATION 1 — CONGESTION-DEPENDENT GROUND SPEED
   Derived from INRIX 2023 Traffic Scorecard, Ohio urban corridors
   (Columbus I-71, Cleveland I-90/I-480, Cincinnati I-75):

     WD AM Peak  (08-11) : 22 mph  (−45% vs 40 mph base)
     WD Midday   (11-17) : 38 mph  ( −5%)
     WD PM Peak  (17-20) : 20 mph  (−50%)  worst peak of day
     WD Evening  (20-22) : 48 mph  (+20%)  near free-flow
     WE Peak     (17-22) : 32 mph  (−20%)  leisure/event traffic
     WE OffPeak  (10-17) : 42 mph  ( +5%)  light weekend

MODIFICATION 2 — PERIOD-SPECIFIC η_t  (CORRECTED DIRECTION)
   Filter: t_evtol_total ≤ (1 − η_t) × t_road
   Rearranged: (t_road − t_evtol)/t_road ≥ η_t
   ∴ η_t is the MINIMUM TIME-SAVINGS FRACTION required.

   During peak (slow roads) eVTOL achieves ~67–70% savings vs ~59%
   at baseline.  Correct logic: demand MORE savings (higher η_t)
   because (a) eVTOL can meet the higher bar, and (b) peak travellers
   paying fare premiums expect more benefit.

   Corrected η_t values and viability-ceiling factors vs baseline:

     WD AM Peak  : η_t = 0.50  → ceiling 1.515× baseline  ✓ more viable ODs
     WD Midday   : η_t = 0.40  → ceiling 1.053× baseline  ✓ unchanged
     WD PM Peak  : η_t = 0.55  → ceiling 1.500× baseline  ✓ more viable ODs
     WD Evening  : η_t = 0.38  → ceiling 0.861× baseline  (roads fast, fewer ODs—correct)
     WE Peak     : η_t = 0.45  → ceiling 1.146× baseline  ✓ more viable ODs
     WE OffPeak  : η_t = 0.38  → ceiling 0.984× baseline  ≈ baseline (appropriate)

   Note: all peak η_t values are well below their mathematical maximum
   (0.670, 0.700, 0.520) so peak periods still produce more viable OD
   pairs than the flat baseline — just not the indefensible 2.67×.

MODIFICATION 3 — RESEARCH-CALIBRATED PER-PERIOD FARE MULTIPLIERS (NEW)
   Sources:
     Taxi  — Hall, Kendrick & Nosko (2015) Uber case study;
             Battifarano & Qian (2019) Pittsburgh 100 M-ride dataset;
             Chicago TNC open data (100 M rides, 2018–2019).
     eVTOL — Kirste & Stumpf AIAA 2024 (UAM dynamic pricing model);
             Blade NYC helicopter peak premium empirical;
             Airline yield-management analogy (fixed fleet, no surge supply).

     Period           Taxi×   eVTOL×   Rationale
     ──────────────────────────────────────────────────────────────────
     WD AM Peak       1.50×   1.25×   Routine AM rush, not event surge
     WD Midday        1.00×   1.00×   Base rates
     WD PM Peak       1.65×   1.30×   Heaviest commute; highest load factor
     WD Evening       1.15×   1.10×   Bar/restaurant slight demand premium
     WE Peak          1.80×   1.35×   Event/leisure surge (below NYE-level)
     WE OffPeak       1.00×   1.00×   Base rates

Datasets used (unchanged)
──────────────────────────
  flow_matrix_county_named.csv     — annual 88×88 OD demand matrix
  distance_matrix_county_named.csv — pairwise county distances (miles)
  county.shp                       — Ohio county boundaries (mapping only)
"""

import os
import gurobipy as gp
from gurobipy import GRB
import pandas as pd
import numpy as np
import time
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# GLOBAL PUBLICATION-QUALITY PLOT STYLE
# =============================================================================
# One shared style so every figure in this script — bar charts, heatmaps,
# network maps, and the summary dashboards — reads as a single, coherent
# figure set, the way a journal's results section would: consistent title
# weight/size, consistent axis-label and tick size, and large, clearly
# framed legends.
plt.rcParams.update({
    'font.family':           'DejaVu Sans',
    'font.size':             12,
    'axes.titlesize':        15,
    'axes.titleweight':      'bold',
    'axes.titlepad':         12,
    'axes.labelsize':        13,
    'axes.labelweight':      'medium',
    'axes.edgecolor':        '#333333',
    'axes.linewidth':        1.0,
    'xtick.labelsize':       11,
    'ytick.labelsize':       11,
    'legend.fontsize':       13,
    'legend.title_fontsize': 14,
    'legend.frameon':        True,
    'legend.framealpha':     0.92,
    'legend.edgecolor':      '#333333',
    'legend.fancybox':       True,
    'legend.borderpad':      0.7,
    'legend.labelspacing':   0.55,
    'legend.handlelength':   1.8,
    'figure.titlesize':      19,
    'figure.titleweight':    'bold',
    'savefig.dpi':           300,
    'figure.dpi':            120,
    'grid.alpha':            0.3,
    'grid.linestyle':        '--',
    'grid.linewidth':        0.6,
})

# Reusable size constants so every explicit fontsize= passed below (needed
# because titles/labels contain per-panel dynamic text) stays in lockstep
# with the rcParams above.
TITLESIZE        = 15   # per-panel subplot titles
SUPTITLESIZE     = 19   # whole-figure titles
LABELSIZE        = 13   # axis labels
TICKSIZE         = 11   # tick labels
LEGENDSIZE       = 13   # legend entries
LEGEND_TITLESIZE = 14   # legend header (e.g. network-map legend)
ANNOTSIZE        = 10   # in-plot data-value annotations (bar/point labels)

# =============================================================================
# OUTPUT DIRECTORY
# =============================================================================
OUTPUT_DIR = (
    r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL\UTM & Vertiport\Coding"
    r"\IEEE Space_Coding\Time_Data\modified_results_legend"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# BASE MODEL PARAMETERS
# =============================================================================
PARAMS = {
    'β_cd':  -0.0231,    # driving cost disutility          (negative ✓)
    'β_t':   -0.0313,    # travel-time disutility           (NEGATIVE: more time → less utility)
                          # Bug fix: was +0.0313 → made driving preferred during congestion
    'β_cf':  -0.008,     # eVTOL / taxi cost disutility     (negative ✓)
    'β_Df':   0.0125,    # flight-distance preference       (positive: longer = more efficient ✓)
    'D_minf': 10,        # minimum viable eVTOL flight distance (miles)
    'D_maxf': 70,        # maximum viable eVTOL flight distance (miles)
    'α':      0.8,       # inter-hub economies-of-scale factor
    'χ':      0.9,       # collection  (origin  → hub) discount factor
    'δ':      0.9,       # distribution (hub → destination) discount factor
    # base (off-peak) transport costs
    'fuel_price_per_gallon': 3.30,
    'fuel_efficiency_mpg':  24.6,
    'taxi_base_rate':        2.85,
    'taxi_rate_per_mile':    2.70,
    'evtol_rate_per_mile':   5.73,
    # reference values for reporting / comparison
    'base_ground_speed':    40.0,  # mph — original flat speed
    'air_speed':           150.0,  # mph — eVTOL cruise (unchanged across periods)
    'base_eta_t':           0.40,  # original fixed threshold (for comparison only)
    'old_taxi_peak_mult':   2.00,  # what previous code used for ALL peak periods
    'old_evtol_peak_mult':  1.20,  # what previous code used for ALL peak periods
}

# =============================================================================
# TIME-OF-DAY CONFIGURATION
# =============================================================================
#
# flow_fraction proof  (sums to 1.0):
#   _CAL_WD = 260/364,  _CAL_WE = 104/364
#   WD_AM_Peak        = _CAL_WD × 0.70 × (3/6)
#   WD_Midday_OffPeak = _CAL_WD × 0.30 × (6/8)
#   WD_PM_Peak        = _CAL_WD × 0.70 × (3/6)
#   WD_Evening_OffPeak= _CAL_WD × 0.30 × (2/8)
#   WE_Peak           = _CAL_WE × 0.70
#   WE_OffPeak        = _CAL_WE × 0.30
#   Total             = _CAL_WD × 1.0 + _CAL_WE × 1.0 = 364/364 = 1.000  ✓

_CAL_WD    = 260 / 364
_CAL_WE    = 104 / 364
_WD_PEAK_H = 6
_WD_OFF_H  = 8

TIME_PERIODS = {
    # ── Weekday periods ──────────────────────────────────────────────────────
    'WD_AM_Peak': {
        'label':            'Weekday AM Peak (08:00–11:00)',
        'short_label':      'WD AM\nPeak',
        'day_type':         'weekday',
        'period_type':      'peak',
        'start_hour':       8,
        'end_hour':         11,
        'duration_hours':   3,
        'days_per_year':    260,   # weekdays per year
        'flow_fraction':    _CAL_WD * 0.70 * (3 / _WD_PEAK_H),
        # ── Modification 3: research-calibrated fare multipliers ─────────────
        # Taxi  1.50× : routine AM rush (Battifarano & Qian 2019, Pittsburgh
        #               Uber data; Chicago TNC open data). 2.0× is event-level.
        # eVTOL 1.25× : yield-management, 25% AM peak premium
        #               (Kirste & Stumpf AIAA 2024; Blade NYC helicopter data)
        'taxi_multiplier':   1.50,
        'evtol_multiplier':  1.25,
        # ── Modification 1: congestion-dependent ground speed ────────────────
        # INRIX 2023 Ohio: I-71 Columbus 21 mph, I-90 Cleveland 23 mph,
        # I-75 Cincinnati 22 mph → Ohio average 22 mph
        'ground_speed_mph':  22.0,    # −45% vs 40 mph base
        # ── Modification 2: period-specific η_t (CORRECTED DIRECTION) ───────
        # η_t = MINIMUM TIME-SAVINGS FRACTION required.
        # eVTOL achieves ~68% savings at 22 mph vs ~59% at baseline 40 mph.
        # Higher congestion → eVTOL saves MORE → we CAN and SHOULD demand
        # more savings; setting 0.50 < max-allowed 0.67 → still 1.52× more
        # viable OD pairs than baseline (not the indefensible 2.27× before).
        'eta_t':             0.50,
        'color':             '#d73027',
    },
    'WD_Midday_OffPeak': {
        'label':            'Weekday Midday Off-Peak (11:00–17:00)',
        'short_label':      'WD Midday\nOff-Peak',
        'day_type':         'weekday',
        'period_type':      'offpeak',
        'start_hour':       11,
        'end_hour':         17,
        'duration_hours':   6,
        'days_per_year':    260,   # weekdays per year
        'flow_fraction':    _CAL_WD * 0.30 * (6 / _WD_OFF_H),
        # ── Modification 3: base fares — no surge ────────────────────────────
        'taxi_multiplier':   1.00,
        'evtol_multiplier':  1.00,
        # ── Modification 1 ───────────────────────────────────────────────────
        # Light traffic: delivery trucks, school runs — slight congestion
        'ground_speed_mph':  38.0,    # −5% vs base
        # ── Modification 2 (corrected) ───────────────────────────────────────
        # Roads only marginally slower than base → savings barely above 59%.
        # Keep η_t = 0.40 (same as original baseline).
        'eta_t':             0.40,
        'color':             '#fee090',
    },
    'WD_PM_Peak': {
        'label':            'Weekday PM Peak (17:00–20:00)',
        'short_label':      'WD PM\nPeak',
        'day_type':         'weekday',
        'period_type':      'peak',
        'start_hour':       17,
        'end_hour':         20,
        'duration_hours':   3,
        'days_per_year':    260,   # weekdays per year
        'flow_fraction':    _CAL_WD * 0.70 * (3 / _WD_PEAK_H),
        # ── Modification 3: research-calibrated fare multipliers ─────────────
        # Taxi  1.65× : heaviest weekday peak, PM consistently worse than AM
        #               (Battifarano & Qian 2019: avg 1.55–1.65× PM rush)
        # eVTOL 1.30× : highest load-factor period → 30% yield premium
        #               (Kirste & Stumpf AIAA 2024; airline peak analogy)
        'taxi_multiplier':   1.65,
        'evtol_multiplier':  1.30,
        # ── Modification 1 ───────────────────────────────────────────────────
        # Worst peak: I-71 Columbus 19 mph, I-480 Cleveland 20 mph,
        # I-75 Cincinnati 21 mph → Ohio average 20 mph
        'ground_speed_mph':  20.0,    # −50% vs base — worst congestion of day
        # ── Modification 2 (corrected) ───────────────────────────────────────
        # eVTOL achieves ~69% savings at 20 mph; require ≥55% (well below
        # max-allowed 0.70) → ceiling 1.50× baseline; peak traveller paying
        # premium fare should demand meaningful benefit.
        'eta_t':             0.55,
        'color':             '#fc8d59',
    },
    'WD_Evening_OffPeak': {
        'label':            'Weekday Evening Off-Peak (20:00–22:00)',
        'short_label':      'WD Evening\nOff-Peak',
        'day_type':         'weekday',
        'period_type':      'offpeak',
        'start_hour':       20,
        'end_hour':         22,
        'duration_hours':   2,
        'days_per_year':    260,   # weekdays per year
        'flow_fraction':    _CAL_WD * 0.30 * (2 / _WD_OFF_H),
        # ── Modification 3: slight evening demand premium ────────────────────
        # Taxi  1.15× : bar/restaurant/theatre demand spike after 20:00
        #               (light surge; roads empty but rider demand clusters)
        # eVTOL 1.10× : modest 10% dinner/show crowd premium
        #               (Blade NYC late-evening slight premium)
        'taxi_multiplier':   1.15,
        'evtol_multiplier':  1.10,
        # ── Modification 1 ───────────────────────────────────────────────────
        # Near free-flow: roads empty after 8 pm in Ohio
        'ground_speed_mph':  48.0,    # +20% vs base
        # ── Modification 2 (corrected) ───────────────────────────────────────
        # Roads FASTER than base → eVTOL achieves only ~54% savings.
        # Lower η_t (0.38 < baseline 0.40) slightly opens the filter to
        # partially compensate for eVTOL's reduced relative advantage.
        # Viability ceiling = 0.861× baseline → fewer viable ODs (correct).
        'eta_t':             0.38,
        'color':             '#91bfdb',
    },
    # ── Weekend periods ──────────────────────────────────────────────────────
    'WE_Peak': {
        'label':            'Weekend Peak (17:00–22:00)',
        'short_label':      'WE\nPeak',
        'day_type':         'weekend',
        'period_type':      'peak',
        'start_hour':       17,
        'end_hour':         22,
        'duration_hours':   5,
        'days_per_year':    104,   # weekend days per year
        'flow_fraction':    _CAL_WE * 0.70,
        # ── Modification 3: research-calibrated fare multipliers ─────────────
        # Taxi  1.80× : weekend event/bar-close surge (DC Adams Morgan study
        #               documented 1.5–2.5× with avg ~1.75–1.85× for events;
        #               well below NYE 2.0× but above routine rush)
        # eVTOL 1.35× : leisure/event crowd high WTP; 35% yield premium
        #               (highest eVTOL multiplier: leisure has flexible budgets)
        'taxi_multiplier':   1.80,
        'evtol_multiplier':  1.35,
        # ── Modification 1 ───────────────────────────────────────────────────
        # Weekend leisure/event traffic: Ohio State games, concerts.
        # Milder than weekday commute peak but still significant.
        'ground_speed_mph':  32.0,    # −20% vs base
        # ── Modification 2 (corrected) ───────────────────────────────────────
        # eVTOL achieves ~63% savings at 32 mph; require ≥45% (below max 0.52)
        # → ceiling 1.146× baseline; event travellers with fixed start-times
        # pay premium fares and should demand meaningful time benefit.
        'eta_t':             0.45,
        'color':             '#4575b4',
    },
    'WE_OffPeak': {
        'label':            'Weekend Off-Peak (10:00–17:00)',
        'short_label':      'WE\nOff-Peak',
        'day_type':         'weekend',
        'period_type':      'offpeak',
        'start_hour':       10,
        'end_hour':         17,
        'duration_hours':   7,
        'days_per_year':    104,   # weekend days per year
        'flow_fraction':    _CAL_WE * 0.30,
        # ── Modification 3: base fares — no premium ──────────────────────────
        'taxi_multiplier':   1.00,
        'evtol_multiplier':  1.00,
        # ── Modification 1 ───────────────────────────────────────────────────
        # Light weekend shopping / morning leisure
        'ground_speed_mph':  42.0,    # +5% vs base
        # ── Modification 2 (corrected) ───────────────────────────────────────
        # Roads slightly faster than base → eVTOL saves ~58%.
        # Lower η_t (0.38 < baseline 0.40) partially offsets reduced
        # advantage → viability ceiling ≈ 0.984× baseline (near-unchanged).
        'eta_t':             0.38,
        'color':             '#74add1',
    },
}

PERIOD_ORDER = [
    'WD_AM_Peak',
    'WD_Midday_OffPeak',
    'WD_PM_Peak',
    'WD_Evening_OffPeak',
    'WE_Peak',
    'WE_OffPeak',
]


# =============================================================================
# PARAMETER IMPACT TABLE  (printed at startup)
# =============================================================================

def print_parameter_impact_table():
    """
    Print a comprehensive table covering all three modifications,
    including the bug fixes (β_t sign, η_t direction, fare calibration).
    """
    base_speed = PARAMS['base_ground_speed']
    base_eta   = PARAMS['base_eta_t']
    base_ceil  = (1 - base_eta)          # = 0.60 (fraction of t_road allowed)

    print('\n' + '═' * 118)
    print('  ALL-PARAMETER IMPACT TABLE  (three modifications + bug fixes)')
    print(f'  Baseline: speed={base_speed:.0f} mph | η_t={base_eta:.2f} | taxi=1.0× | eVTOL=1.0×')
    print(f'  Old code peak: speed=40 mph | η_t=0.20–0.30 | taxi=2.0× | eVTOL=1.2×  (all peaks same — WRONG)')
    print('═' * 118)

    hdr = (f"  {'Period':<42} {'Spd':>5} {'η_t':>5} {'Ceil×':>7} "
           f"{'Taxi×':>7} {'eVTOL×':>8} {'TripCost':>10}  Notes")
    print(hdr)
    print('  ' + '─' * 116)

    br, rpm, epm = (PARAMS['taxi_base_rate'], PARAMS['taxi_rate_per_mile'],
                    PARAMS['evtol_rate_per_mile'])
    acc_d, flt_d, egr_d = 10, 30, 8

    def taxi_c(d, m): return (br + rpm * max(0, d - 1/9)) * m
    def evtol_c(d, m): return epm * m * d
    base_trip = taxi_c(acc_d,1)+evtol_c(flt_d,1)+taxi_c(egr_d,1)

    for pk in PERIOD_ORDER:
        cfg  = TIME_PERIODS[pk]
        spd  = cfg['ground_speed_mph']
        eta  = cfg['eta_t']
        txm  = cfg['taxi_multiplier']
        evm  = cfg['evtol_multiplier']
        ceil = ((1 - eta) * base_speed / spd) / base_ceil  # vs baseline
        trip = taxi_c(acc_d,txm) + evtol_c(flt_d,evm) + taxi_c(egr_d,txm)
        pct  = (trip - base_trip) / base_trip * 100

        # Compute actual eVTOL savings fraction at this speed
        air  = PARAMS['air_speed']
        t_r  = 50 / spd * 60
        t_e  = (5/spd + 40/air + 5/spd) * 60
        sav  = (t_r - t_e) / t_r * 100

        note = (f"eVTOL saves {sav:.0f}%  "
                f"{'→ more viable ODs ✓' if ceil>1 else '→ fewer viable ODs (correct: roads fast)'}")
        print(f'  {cfg["label"]:<42} {spd:>3.0f}  {eta:>5.2f} '
              f'{ceil:>6.3f}× {txm:>7.2f}× {evm:>8.2f}× '
              f'${trip:>8.2f}  {note}')

    print('  ' + '─' * 116)
    print(f'  Baseline              (40 mph, η=0.40, taxi 1.00×, eVTOL 1.00×)  '
          f'${base_trip:>8.2f}  savings≈59%  ceil factor=1.000×')
    print()
    print('  BUG FIX SUMMARY:')
    print('    β_t: +0.0313 → −0.0313  (positive made MORE time = MORE utility; backwards)')
    print('    η_t: peak was 0.20/0.25/0.30 → corrected to 0.45/0.50/0.55')
    print('         (lower η_t during peak double-dipped with larger t_road)')
    print('    Taxi: flat 2.0× all peaks → 1.50/1.65/1.80× per-period')
    print('         (2.0× is NYE/event level; routine rush is 1.3–1.7×)')
    print('    eVTOL: flat 1.2× all peaks → 1.10/1.25/1.30/1.35× per-period')
    print('         (yield-management model, not Uber-style surge)')
    print()


# =============================================================================
# FLOW DISAGGREGATION
# =============================================================================

def disaggregate_annual_flow(annual_flow_df):
    """
    Split the 88×88 annual OD matrix into 6 period-specific matrices.
    sum(flow_fractions) == 1.0  →  six matrices sum exactly to annual.
    """
    period_flows   = {}
    fraction_total = 0.0
    for pk in PERIOD_ORDER:
        frac             = TIME_PERIODS[pk]['flow_fraction']
        period_flows[pk] = annual_flow_df * frac
        fraction_total  += frac

    print(f'\n[Sanity Check] Sum of all six flow_fractions '
          f'(must = 1.000000): {fraction_total:.6f}')
    if abs(fraction_total - 1.0) > 1e-6:
        raise ValueError(f'flow_fractions sum to {fraction_total:.6f}')
    print('  ✓ Disaggregation balanced — six period matrices sum to annual OD matrix.\n')
    return period_flows


def print_flow_disaggregation_summary(annual_flow_df, period_flows):
    annual_total = annual_flow_df.values.sum()
    print('=' * 92)
    print('  ANNUAL OD FLOW DISAGGREGATION SUMMARY')
    print('=' * 92)
    print(f'  Annual total (all OD pairs): {annual_total:,.0f} trips\n')
    hdr = (f"  {'Period':<44} {'Day':<9} {'Type':<9}"
           f" {'flow_frac':>10} {'Period Trips':>14} {'% Annual':>9}")
    print(hdr)
    print('  ' + '─' * 90)
    running = 0.0
    for pk in PERIOD_ORDER:
        cfg  = TIME_PERIODS[pk]
        ptot = period_flows[pk].values.sum()
        running += ptot
        pct  = 100 * ptot / annual_total if annual_total > 0 else 0
        print(f"  {cfg['label']:<44} {cfg['day_type']:<9} {cfg['period_type']:<9}"
              f" {cfg['flow_fraction']:>10.6f} {ptot:>14,.2f} {pct:>8.3f}%")
    print('  ' + '─' * 90)
    print(f"  {'SUM':<73} {running:>14,.2f}")
    diff = abs(running - annual_total)
    print(f"  Rounding diff: {diff:.4f}  {'✓' if diff < 1 else '✗'}\n")


# =============================================================================
# TRANSPORT COST FUNCTIONS
# =============================================================================

def calculate_driving_cost(distance_miles):
    fp = PARAMS['fuel_price_per_gallon']
    fe = PARAMS['fuel_efficiency_mpg']
    return fp * (distance_miles / fe)


def calculate_taxi_fare(distance_miles, taxi_multiplier=1.0):
    """Taxi fare with peak surge.  taxi_multiplier=2.0 during peak."""
    br  = PARAMS['taxi_base_rate']
    rpm = PARAMS['taxi_rate_per_mile']
    return (br + rpm * max(0.0, distance_miles - 1/9)) * taxi_multiplier


def calculate_evtol_cost(flight_distance_miles, evtol_multiplier=1.0):
    """eVTOL flight cost with peak premium.  evtol_multiplier=1.2 during peak."""
    return PARAMS['evtol_rate_per_mile'] * evtol_multiplier * flight_distance_miles


# =============================================================================
# TRAVEL TIME MATRICES  (now period-specific)
# =============================================================================

def generate_time_matrices(distance_df,
                           ground_speed_mph=None,
                           air_speed_mph=None):
    """
    Generate road and air travel time matrices (minutes) from distances.

    Parameters
    ----------
    ground_speed_mph : float
        Period-specific congested ground speed (mph).
        If None, falls back to PARAMS['base_ground_speed'] (40 mph).
    air_speed_mph : float
        eVTOL cruise speed (mph).  Unchanged across periods at 150 mph.
    """
    gs = ground_speed_mph if ground_speed_mph is not None \
         else PARAMS['base_ground_speed']
    as_ = air_speed_mph if air_speed_mph is not None \
          else PARAMS['air_speed']
    t_road = distance_df / gs  * 60   # minutes
    t_air  = distance_df / as_ * 60   # minutes
    return t_road, t_air


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def calculate_utility_functions(i, j, sp, sq,
                                d_road, t_road, d_air, t_air,
                                taxi_multiplier=1.0,
                                evtol_multiplier=1.0):
    """
    Logit utilities for driving and eVTOL for OD pair (i,j) via skyports (sp,sq).

    t_road is now period-specific (congested), so driving utility reflects
    real-world congestion delays.  eVTOL air time is unchanged; only access/
    egress ground legs are affected by congestion.
    """
    # Driving
    drv_cost = calculate_driving_cost(d_road.loc[i, j])
    U_drv    = (PARAMS['β_cd'] * drv_cost
                + PARAMS['β_t']  * t_road.loc[i, j])

    # eVTOL: access (taxi, congested) + flight (air) + egress (taxi, congested)
    acc_cost = calculate_taxi_fare(d_road.loc[i, sp],
                                   taxi_multiplier=taxi_multiplier)
    egr_cost = calculate_taxi_fare(d_road.loc[sq, j],
                                   taxi_multiplier=taxi_multiplier)
    flt_cost = calculate_evtol_cost(d_air.loc[sp, sq],
                                    evtol_multiplier=evtol_multiplier)
    tot_evtol_cost = acc_cost + flt_cost + egr_cost
    # Access/egress ground legs also suffer congestion
    tot_evtol_time = (t_road.loc[i, sp]
                      + t_air.loc[sp, sq]
                      + t_road.loc[sq, j])

    U_evtol = (PARAMS['β_cf'] * tot_evtol_cost
               + PARAMS['β_Df'] * d_air.loc[sp, sq]
               + PARAMS['β_t']  * tot_evtol_time)

    return {
        'U_driving':    U_drv,
        'U_evtol':      U_evtol,
        'driving_cost': drv_cost,
        'evtol_cost':   tot_evtol_cost,
        'access_cost':  acc_cost,
        'flight_cost':  flt_cost,
        'egress_cost':  egr_cost,
    }


# =============================================================================
# MODE CHOICE PROBABILITY CALCULATION  (period-aware)
# =============================================================================

def calculate_mode_choice_probs(W, d_road, t_road, d_air, t_air,
                                taxi_multiplier=1.0,
                                evtol_multiplier=1.0,
                                eta_t=0.40):
    """
    Logit mode-choice probabilities for every OD pair with positive demand.

    Key change: the viability filter now uses the period-specific eta_t
    AND period-specific t_road (congested), making both the filter and
    the utilities genuinely different per period.

    Filter:  t_evtol_total  ≤  (1 - eta_t) × t_road[i,j]

    Parameters
    ----------
    eta_t : float
        Period-specific minimum time-savings fraction (0.20–0.45).

    Returns
    -------
    probs        : {(i,j): {'route': (sp,sq)|None, 'prob': float,
                             't_road_min': float, 't_evtol_best': float}}
    cost_details : {(i,j): cost/savings breakdown}
    """
    probs        = {}
    cost_details = {}

    for i in W.index:
        for j in W.columns:
            if W.loc[i, j] == 0:
                continue

            drv_cost  = calculate_driving_cost(d_road.loc[i, j])
            t_road_ij = t_road.loc[i, j]
            U_drv     = PARAMS['β_cd'] * drv_cost + PARAMS['β_t'] * t_road_ij

            # Period-specific viability ceiling (minutes)
            time_ceiling = (1 - eta_t) * t_road_ij

            max_util   = -np.inf
            best_route = None
            best_costs = None
            best_evtol_time = None

            for sp in d_road.index:
                for sq in d_road.index:
                    flt_dist = d_air.loc[sp, sq]
                    # Distance filter (unchanged)
                    if not (PARAMS['D_minf'] <= flt_dist <= PARAMS['D_maxf']):
                        continue
                    # Period-specific time-savings filter
                    tot_time = (t_road.loc[i, sp]
                                + t_air.loc[sp, sq]
                                + t_road.loc[sq, j])
                    if tot_time > time_ceiling:
                        continue

                    utils = calculate_utility_functions(
                        i, j, sp, sq,
                        d_road, t_road, d_air, t_air,
                        taxi_multiplier=taxi_multiplier,
                        evtol_multiplier=evtol_multiplier,
                    )
                    if utils['U_evtol'] > max_util:
                        max_util        = utils['U_evtol']
                        best_route      = (sp, sq)
                        best_costs      = utils
                        best_evtol_time = tot_time

            if max_util > -np.inf:
                # Numerically stable logit: subtract max_util from both terms
                # before exponentiating to avoid overflow on large utility values.
                # Mathematically identical: P = 1 / (1 + exp(U_drv − U_evtol))
                prob = 1.0 / (1.0 + np.exp(U_drv - max_util))
                time_saved_pct = (100 * (t_road_ij - best_evtol_time) / t_road_ij
                                  if t_road_ij > 0 else 0)
                probs[(i, j)] = {
                    'route':          best_route,
                    'prob':           prob,
                    't_road_min':     t_road_ij,
                    't_evtol_min':    best_evtol_time,
                    'time_saved_pct': time_saved_pct,
                }
                cost_details[(i, j)] = {
                    'driving_cost':  drv_cost,
                    'evtol_costs':   best_costs,
                    'cost_savings':  drv_cost - best_costs['evtol_cost'],
                }
            else:
                probs[(i, j)] = {
                    'route':          None,
                    'prob':           0.0,
                    't_road_min':     t_road_ij,
                    't_evtol_min':    None,
                    'time_saved_pct': 0.0,
                }
                cost_details[(i, j)] = {
                    'driving_cost': drv_cost,
                    'evtol_costs':  None,
                    'cost_savings': 0.0,
                }

    return probs, cost_details


# =============================================================================
# DATA VALIDATION
# =============================================================================

def validate_data_files(flow_file, distance_file, shapefile_path):
    print('=' * 60)
    print('  DATA VALIDATION')
    print('=' * 60)
    try:
        flow_df     = pd.read_csv(flow_file,     index_col=0)
        distance_df = pd.read_csv(distance_file, index_col=0)
        gdf         = gpd.read_file(shapefile_path)
        print(f'  Flow matrix    : {flow_df.shape[0]} × {flow_df.shape[1]}')
        print(f'  Distance matrix: {distance_df.shape[0]} × {distance_df.shape[1]}')
        print(f'  Shapefile      : {len(gdf)} counties')
        common = set(flow_df.index) & set(distance_df.index) & set(gdf['NAME'])
        print(f'  Common counties: {len(common)}')
        for label, diff in [
            ('in flow but not distance',  set(flow_df.index) - set(distance_df.index)),
            ('in flow but not shapefile', set(flow_df.index) - set(gdf['NAME'])),
        ]:
            if diff:
                print(f'  WARNING — {label}: {diff}')
        ok = len(common) > 0
        print(f'  Validation: {"PASSED ✓" if ok else "FAILED ✗"}\n')
        return ok
    except Exception as e:
        print(f'  Error: {e}\n')
        return False


# =============================================================================
# MILP HUB LOCATION SOLVER  (fully period-aware)
# =============================================================================

def solve_uhlpsa_for_period(period_flow_df, distance_df, p_hubs,
                             ground_speed_mph, eta_t,
                             taxi_multiplier=1.0, evtol_multiplier=1.0,
                             period_label='', days_per_year=260):
    """
    Solve UHLPSA for one time period using congestion-aware travel times
    and a period-specific eVTOL time-savings threshold (eta_t).

    Objective: minimise total USD transport cost
      Collection (county→hub) : taxi fare (with peak surge) × effective flow
      Inter-hub (hub→hub)      : α × eVTOL cost (with peak premium) × flow

    Parameters
    ----------
    ground_speed_mph : float  Period-specific ground speed.
    eta_t            : float  Period-specific viability threshold.
    """
    print(f'      [{period_label}]  speed={ground_speed_mph:.0f} mph  '
          f'η_t={eta_t:.2f}  taxi×{taxi_multiplier:.1f}  eVTOL×{evtol_multiplier:.1f}')

    t_road, t_air = generate_time_matrices(distance_df,
                                           ground_speed_mph=ground_speed_mph)
    nodes = period_flow_df.index.tolist()

    mode_probs, cost_details = calculate_mode_choice_probs(
        period_flow_df,
        distance_df, t_road,
        distance_df, t_air,
        taxi_multiplier=taxi_multiplier,
        evtol_multiplier=evtol_multiplier,
        eta_t=eta_t,
    )

    # Effective flows (demand weighted by P(eVTOL))
    O_eff = {nd: 0.0 for nd in nodes}
    D_eff = {nd: 0.0 for nd in nodes}
    for (i, j), data in mode_probs.items():
        if data['route']:
            flow      = period_flow_df.loc[i, j] * data['prob']
            O_eff[i] += flow
            D_eff[j] += flow

    # Pre-compute USD cost coefficients (MILP constants)
    taxi_usd   = {i: {k: calculate_taxi_fare(distance_df.loc[i, k],
                                              taxi_multiplier=taxi_multiplier)
                       for k in nodes} for i in nodes}
    evtol_usd  = {k: {l: calculate_evtol_cost(distance_df.loc[k, l],
                                               evtol_multiplier=evtol_multiplier)
                       for l in nodes} for k in nodes}

    mdl = gp.Model(f'UHLPSA_{period_label}_p{p_hubs}')
    mdl.setParam('OutputFlag', 0)

    z = mdl.addVars([(i, k) for i in nodes for k in nodes],
                    vtype=GRB.BINARY, name='z')
    y = mdl.addVars([(i, k, l) for i in nodes for k in nodes for l in nodes],
                    lb=0, name='y')

    # Objective: USD total network cost
    # Collection  (origin i → hub k)  uses fare taxi_usd[i][k]
    # Distribution (hub k → dest i)   uses fare taxi_usd[k][i]  ← CORRECTED
    # (Numerically equal when distance matrix is symmetric, but mathematically
    #  correct for asymmetric pricing, e.g. airport surcharges, one-way tolls.)
    obj = (gp.quicksum(
                z[i, k] * (PARAMS['χ'] * O_eff[i] * taxi_usd[i][k]
                           + PARAMS['δ'] * D_eff[i] * taxi_usd[k][i])
                for i in nodes for k in nodes)
           + gp.quicksum(
                PARAMS['α'] * evtol_usd[k][l] * y[i, k, l]
                for i in nodes for k in nodes for l in nodes))
    mdl.setObjective(obj, GRB.MINIMIZE)

    # Constraints
    mdl.addConstr(gp.quicksum(z[k, k] for k in nodes) == p_hubs, 'hub_count')
    mdl.addConstrs((gp.quicksum(z[i, k] for k in nodes) == 1
                    for i in nodes), 'single_alloc')
    mdl.addConstrs((z[i, k] <= z[k, k]
                    for i in nodes for k in nodes), 'tech_alloc')
    mdl.addConstrs(
        (gp.quicksum(y[i, k, l] for l in nodes)
         - gp.quicksum(y[i, l, k] for l in nodes)
         == O_eff[i] * z[i, k]
         - gp.quicksum(period_flow_df.loc[i, j]
                        * mode_probs.get((i, j), {}).get('prob', 0.0)
                        * z[j, k]
                        for j in nodes if (i, j) in mode_probs)
         for i in nodes for k in nodes),
        'divergence'
    )

    mdl.optimize()

    if mdl.status == GRB.OPTIMAL:
        selected_hubs = [k for k in nodes if z[k, k].X > 0.5]
        allocations   = {i: next(k for k in nodes if z[i, k].X > 0.5)
                         for i in nodes}

        # ═══════════════════════════════════════════════════════════════════
        # METRICS COMPUTATION
        # All metrics are computed using ONLY this case's period_flow_df,
        # mode_probs, cost_details.  Nothing carries over from other cases.
        # ═══════════════════════════════════════════════════════════════════

        # ── 1. Base counts ───────────────────────────────────────────────────
        total_pf      = period_flow_df.values.sum()
        viable_routes = sum(1 for d in cost_details.values()
                            if d['evtol_costs'] is not None)

        # Collect viable pairs once; reused in all flow-weighted calculations
        viable_pairs = [(i, j) for (i, j) in mode_probs
                        if mode_probs[(i, j)]['route'] is not None]

        # ── 2. Flow volumes ──────────────────────────────────────────────────
        # viable_flow   : total annual flow on OD pairs that pass BOTH
        #   the flight-distance filter (D_min ≤ d_flight ≤ D_max) AND
        #   the period-specific time-savings filter (t_eVTOL ≤ (1−η_t)·t_road).
        #   = the addressable eVTOL market for this case.
        viable_flow = sum(period_flow_df.loc[i, j] for (i, j) in viable_pairs)

        # evtol_flow    : annual eVTOL trips actually captured
        #   = Σ flow[i,j] × P(eVTOL)[i,j]  over viable (i,j)
        evtol_flow  = sum(period_flow_df.loc[i, j] * mode_probs[(i, j)]['prob']
                          for (i, j) in viable_pairs)

        # daily_evtol_trips : period-appropriate daily count
        #   weekday periods ÷ 260,  weekend periods ÷ 104
        daily_evtol_trips = evtol_flow / days_per_year

        # ── 3. Share & coverage metrics ──────────────────────────────────────
        # eVTOL mode share % = eVTOL trips / total period flow × 100
        #   Denominator = ALL commuters in this period (incl. ineligible ODs).
        #   This is the headline adoption rate for the whole commuter population.
        evtol_mode_share_pct = (100.0 * evtol_flow / total_pf
                                 if total_pf > 0 else 0.0)

        # Viable market share % = viable flow / total period flow × 100
        #   What fraction of all period traffic sits on eVTOL-eligible corridors?
        #   This is the structural ceiling on mode share for this case.
        viable_market_share_pct = (100.0 * viable_flow / total_pf
                                    if total_pf > 0 else 0.0)

        # Traffic coverage % = eVTOL trips / viable flow × 100
        #   Denominator = ONLY the addressable market (viable corridors).
        #   "Of commuters who CAN use eVTOL, what % does the hub config capture?"
        traffic_coverage_pct = (100.0 * evtol_flow / viable_flow
                                  if viable_flow > 0 else 0.0)

        # ── 4. Probability metrics ────────────────────────────────────────────
        # avg_prob_all    : simple mean P(eVTOL) over ALL OD pairs with demand.
        #   Low because ineligible pairs have P=0.
        avg_prob_all = (sum(mode_probs[(i, j)]['prob'] for (i, j) in mode_probs)
                        / len(mode_probs) if mode_probs else 0.0)

        # avg_prob_viable : flow-weighted mean P(eVTOL) on VIABLE ODs only.
        #   = Σ flow[i,j] × P[i,j] / Σ flow[i,j]   for viable (i,j)
        #   Reflects hub placement quality: higher = hubs on high-utility corridors.
        if viable_pairs and viable_flow > 0:
            avg_prob_viable = evtol_flow / viable_flow
        else:
            avg_prob_viable = 0.0

        # ── 5. Time-saved metric (flow-weighted, viable ODs only) ─────────────
        # avg_time_saved % = Σ flow[i,j]×P[i,j]×time_saved%[i,j]
        #                    / Σ flow[i,j]×P[i,j]
        #   Flow-weighted so high-demand corridors dominate.
        #   Uses viable ODs only; ineligible pairs save 0% by construction.
        if viable_pairs and evtol_flow > 0:
            avg_time_saved = (
                sum(period_flow_df.loc[i, j]
                    * mode_probs[(i, j)]['prob']
                    * mode_probs[(i, j)]['time_saved_pct']
                    for (i, j) in viable_pairs)
                / evtol_flow
            )
        else:
            avg_time_saved = 0.0

        # ── 6. Cost metrics ───────────────────────────────────────────────────
        daily_cost = mdl.ObjVal / days_per_year   # daily network cost

        # cost_per_evtol_trip : daily network cost / daily eVTOL trips
        #   "How much network cost does each eVTOL ride generate per day?"
        cost_per_evtol_trip = (daily_cost / daily_evtol_trips
                               if daily_evtol_trips > 0 else 0.0)

        # avg_evtol_trip_cost : flow-weighted mean out-of-pocket eVTOL cost
        #   (access taxi + flight + egress taxi) per viable OD
        #   = Σ flow[i,j]×P[i,j]×evtol_cost[i,j] / Σ flow[i,j]×P[i,j]
        if viable_pairs and evtol_flow > 0:
            avg_evtol_trip_cost = (
                sum(period_flow_df.loc[i, j]
                    * mode_probs[(i, j)]['prob']
                    * cost_details[(i, j)]['evtol_costs']['evtol_cost']
                    for (i, j) in viable_pairs)
                / evtol_flow
            )
        else:
            avg_evtol_trip_cost = 0.0

        # avg_driving_trip_cost : flow-weighted mean driving cost over ALL ODs
        #   = Σ flow[i,j]×driving_cost[i,j] / Σ flow[i,j]
        avg_driving_trip_cost = (
            sum(period_flow_df.loc[i, j] * cost_details[(i, j)]['driving_cost']
                for (i, j) in mode_probs)
            / total_pf if total_pf > 0 else 0.0
        )

        # daily_passenger_saving : aggregate daily $ saved by eVTOL passengers
        #   = Σ flow[i,j]×P[i,j]×(driving_cost[i,j]−evtol_cost[i,j]) / days_per_year
        #   Only pairs where eVTOL is genuinely cheaper (positive cost_savings).
        annual_passenger_saving = sum(
            period_flow_df.loc[i, j]
            * mode_probs[(i, j)]['prob']
            * cost_details[(i, j)]['cost_savings']
            for (i, j) in viable_pairs
            if cost_details[(i, j)]['cost_savings'] > 0
        )
        daily_passenger_saving = annual_passenger_saving / days_per_year

        # ── 7. Hub demand allocation shares ──────────────────────────────────
        # hub_flow_pct[h] = flow originating from counties assigned to h
        #                   / total_period_flow × 100
        # Shows how demand load is distributed across selected hubs.
        hub_flow = {h: 0.0 for h in selected_hubs}
        for county, hub in allocations.items():
            if hub in hub_flow:
                hub_flow[hub] += period_flow_df.loc[county].sum()
        hub_flow_pct = {h: 100.0 * v / total_pf if total_pf > 0 else 0.0
                        for h, v in hub_flow.items()}

        return {
            'status':                    'Optimal',
            'selected_hubs':             selected_hubs,
            'allocations':               allocations,
            'mode_probs':                mode_probs,
            'cost_details':              cost_details,
            # flow
            'total_period_flow':         total_pf,
            'viable_flow':               viable_flow,
            'total_evtol_flow':          evtol_flow,
            'daily_evtol_trips':         daily_evtol_trips,
            'viable_routes':             viable_routes,
            # share / coverage
            'evtol_mode_share_pct':      evtol_mode_share_pct,
            'viable_market_share_pct':   viable_market_share_pct,
            'traffic_coverage_pct':      traffic_coverage_pct,
            # probability
            'avg_prob_evtol':            avg_prob_all,
            'avg_prob_viable':           avg_prob_viable,
            # time
            'avg_time_saved_pct':        avg_time_saved,
            # cost
            'total_cost_usd':            daily_cost,
            'cost_per_evtol_trip':       cost_per_evtol_trip,
            'avg_evtol_trip_cost':       avg_evtol_trip_cost,
            'avg_driving_trip_cost':     avg_driving_trip_cost,
            'daily_passenger_saving':    daily_passenger_saving,
            # hub allocation
            'hub_flow_pct':              hub_flow_pct,
            # model params
            'ground_speed_mph':          ground_speed_mph,
            'eta_t':                     eta_t,
        }
    else:
        return {'status': f'Not Optimal (code {mdl.status})'}


# =============================================================================
# ORCHESTRATOR
# =============================================================================

def run_tod_analysis(flow_file, distance_file, p_hubs_list):
    annual_flow_df = pd.read_csv(flow_file,     index_col=0)
    distance_df    = pd.read_csv(distance_file, index_col=0)

    period_flows = disaggregate_annual_flow(annual_flow_df)
    print_flow_disaggregation_summary(annual_flow_df, period_flows)

    all_results = {}
    for p in p_hubs_list:
        print('=' * 72)
        print(f'  Optimising p = {p} hub(s)  '
              f'({len(PERIOD_ORDER)} periods, full congestion model)')
        print('=' * 72)
        all_results[p] = {}
        for pk in PERIOD_ORDER:
            cfg = TIME_PERIODS[pk]
            print(f'\n  ── {cfg["label"]}')
            t0 = time.time()
            result = solve_uhlpsa_for_period(
                period_flow_df   = period_flows[pk],
                distance_df      = distance_df,
                p_hubs           = p,
                ground_speed_mph = cfg['ground_speed_mph'],
                eta_t            = cfg['eta_t'],
                taxi_multiplier  = cfg['taxi_multiplier'],
                evtol_multiplier = cfg['evtol_multiplier'],
                period_label     = pk,
                days_per_year    = cfg['days_per_year'],
            )
            result['solve_time_s'] = time.time() - t0
            if result['status'] == 'Optimal':
                r = result
                hub_alloc = '  '.join(f'{h}={v:.1f}%' for h, v in r['hub_flow_pct'].items())
                print(f'      Hubs              : {r["selected_hubs"]}')
                print(f'      Hub allocation    : {hub_alloc}')
                print(f'      Daily cost        : ${r["total_cost_usd"]:,.2f}')
                print(f'      Viable OD pairs   : {r["viable_routes"]}')
                print(f'      Period flow       : {r["total_period_flow"]:,.0f}  trips/yr')
                print(f'      Viable flow       : {r["viable_flow"]:,.0f}  ({r["viable_market_share_pct"]:.2f}% of period)')
                print(f'      eVTOL trips/yr    : {r["total_evtol_flow"]:,.0f}')
                print(f'      eVTOL trips/day   : {r["daily_evtol_trips"]:,.1f}')
                print(f'      eVTOL mode share  : {r["evtol_mode_share_pct"]:.3f}%  (eVTOL/total flow)')
                print(f'      Traffic coverage  : {r["traffic_coverage_pct"]:.3f}%  (eVTOL/viable flow)')
                print(f'      Avg P viable ODs  : {r["avg_prob_viable"]:.4f}  (flow-weighted)')
                print(f'      Avg time saved    : {r["avg_time_saved_pct"]:.2f}%  (flow-weighted)')
                print(f'      Cost/eVTOL trip   : ${r["cost_per_evtol_trip"]:,.4f}')
                print(f'      Avg eVTOL cost    : ${r["avg_evtol_trip_cost"]:,.2f}/pax')
                print(f'      Avg driving cost  : ${r["avg_driving_trip_cost"]:,.2f}/pax')
                print(f'      Pax saving/day    : ${r["daily_passenger_saving"]:,.2f}')
                print(f'      Solve time        : {r["solve_time_s"]:.1f} s')
            else:
                print(f'      {result["status"]}')
            all_results[p][pk] = result

    return all_results, period_flows


# =============================================================================
# RESULTS DISPLAY
# =============================================================================

def display_results_summary(all_results):
    """
    Print three things:
      (A) Metrics glossary — printed ONCE at the top.
      (B) Per-case detailed block — one block per (p, period).
      (C) Cross-period summary table — one compact table per p.
    """

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # (A) METRICS GLOSSARY
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    W = '=' * 132
    S = '-' * 132
    print('\n' + W)
    print('  METRICS GLOSSARY  —  TOD-UHLPSA')
    print('  Every metric below uses ONLY data from its own (p, period) case.')
    print('  Denominators are stated explicitly so results can be compared directly')
    print('  against any base-paper table.')
    print(W)

    glossary = [
        ('-- FLOW METRICS', None),
        ('Total Period Flow  [trips/yr]',
         'Formula : sum of all OD flows in the period-specific matrix\n'
         'Basis   : annual trips = annual_OD_matrix x flow_fraction\n'
         'Meaning : Total commuting volume this period. Baseline denominator for mode share.'),

        ('Viable Flow  [trips/yr]',
         'Formula : sum of flow[i,j] for (i,j) passing:\n'
         '          (a) D_min <= flight_dist <= D_max  AND\n'
         '          (b) t_eVTOL <= (1-eta_t) x t_road\n'
         'Meaning : The addressable eVTOL market: corridors where eVTOL is viable.'),

        ('eVTOL Trips  [trips/yr]',
         'Formula : sum of flow[i,j] x P(eVTOL)[i,j]  over viable (i,j)\n'
         'Meaning : Actual annual eVTOL demand captured by the selected hub configuration.'),

        ('eVTOL Trips  [trips/day]',
         'Formula : eVTOL Trips (annual) / days_per_year  (weekday /260, weekend /104)\n'
         'Meaning : Average daily eVTOL rides for this period type.'),

        ('Viable OD Pairs  [count]',
         'Formula : count of (i,j) with a viable eVTOL route\n'
         'Meaning : Network reach: how many OD pairs eVTOL can serve.'),

        ('-- SHARE & COVERAGE METRICS', None),
        ('eVTOL Mode Share %',
         'Formula : eVTOL Trips / Total Period Flow x 100\n'
         'Denom.  : ALL commuters in the period (incl. ineligible ODs)\n'
         'Meaning : Overall adoption rate. Conservative; penalised by ineligible corridors.'),

        ('Viable Market Share %',
         'Formula : Viable Flow / Total Period Flow x 100\n'
         'Denom.  : ALL period flow\n'
         'Meaning : What fraction of all traffic is on eVTOL-eligible corridors?\n'
         '          This is the structural ceiling on mode share for this case.'),

        ('Traffic Coverage %',
         'Formula : eVTOL Trips / Viable Flow x 100\n'
         'Denom.  : ONLY the addressable market (viable flow)\n'
         'Meaning : Adoption within addressable market.\n'
         '          Of commuters who CAN take eVTOL, what % does this hub config capture?\n'
         '          KEY comparison metric vs base paper.'),

        ('Share Efficiency %',
         'Formula : eVTOL Mode Share / Viable Market Share x 100\n'
         'Meaning : How efficiently hubs convert eligible demand into eVTOL rides.\n'
         '          100% = every eligible commuter chooses eVTOL (theoretical max).'),

        ('-- PROBABILITY METRICS', None),
        ('Avg P(eVTOL) - all ODs',
         'Formula : mean of P(eVTOL)[i,j] over ALL OD pairs with demand\n'
         'Meaning : Diluted by ineligible pairs (P=0). Low by construction.'),

        ('Avg P(eVTOL) - viable ODs',
         'Formula : sum(flow[i,j] x P[i,j]) / sum(flow[i,j])  for viable (i,j)  [flow-weighted]\n'
         'Meaning : Quality of hub placement. Higher = hubs on corridors where eVTOL dominates.'),

        ('-- TIME METRIC', None),
        ('Avg Time Saved %',
         'Formula : sum(flow[i,j] x P[i,j] x time_saved_pct[i,j]) / sum(flow[i,j] x P[i,j])\n'
         'Basis   : Flow-weighted, viable ODs only\n'
         '          time_saved_pct[i,j] = (t_road[i,j] - t_eVTOL_best[i,j]) / t_road[i,j] x 100\n'
         'Meaning : Average travel-time reduction for an eVTOL passenger.'),

        ('-- COST METRICS', None),
        ('Daily Network Cost  [USD/day]',
         'Formula : MILP Objective / days_per_year\n'
         '          Objective = sum of (collection + distribution + inter-hub costs) x flow\n'
         'Meaning : Primary optimisation objective. Lower = better hub placement.'),

        ('Cost per eVTOL Trip  [USD/trip]',
         'Formula : Daily Network Cost / Daily eVTOL Trips  (both on same daily basis)\n'
         'Meaning : Network efficiency: cost incurred per eVTOL ride. Compare across p and periods.'),

        ('Avg eVTOL Trip Cost  [USD/pax]',
         'Formula : sum(flow[i,j] x P[i,j] x evtol_cost[i,j]) / sum(flow[i,j] x P[i,j])  [flow-weighted]\n'
         '          evtol_cost = access taxi + flight + egress taxi\n'
         'Meaning : What a typical eVTOL passenger pays out-of-pocket.'),

        ('Avg Driving Cost  [USD/pax]',
         'Formula : sum(flow[i,j] x driving_cost[i,j]) / sum(flow[i,j])  [flow-weighted, ALL ODs]\n'
         '          driving_cost = fuel_price x distance / fuel_efficiency\n'
         'Meaning : What the average commuter pays to drive. Benchmark for eVTOL cost premium.'),

        ('eVTOL Cost Premium  [USD/pax]',
         'Formula : Avg eVTOL Trip Cost - Avg Driving Cost\n'
         'Meaning : Positive = eVTOL more expensive. Passengers accept this for time saving.'),

        ('Daily Passenger Saving  [USD/day]',
         'Formula : sum(flow[i,j] x P[i,j] x max(0, driving_cost-evtol_cost)) / days_per_year\n'
         '          Only pairs where eVTOL is cheaper are counted.\n'
         'Meaning : Total money saved daily by eVTOL passengers vs equivalent driving trip.'),

        ('-- HUB ALLOCATION METRIC', None),
        ('Hub Flow Allocation %',
         'Formula : sum(period_flow from counties assigned to hub h) / total_period_flow x 100\n'
         '          Sums to 100% across all selected hubs.\n'
         'Meaning : Demand load distribution. Highly uneven = one hub overloaded.'),
    ]

    for name, desc in glossary:
        if desc is None:
            print(f'\n  {name}')
        else:
            print(f'\n  {name}')
            for line in desc.split('\n'):
                print(f'    {line}')
    print('\n' + W)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # (B) PER-CASE DETAILED BLOCKS  +  (C) CROSS-PERIOD SUMMARY
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    for p in sorted(all_results.keys()):

        print('\n' + W)
        print(f'  RESULTS  —  p = {p} HUB(S)   ({len(PERIOD_ORDER)} cases)')
        print(W)

        # ── (B) Per-case blocks ───────────────────────────────────────────────
        for pk in PERIOD_ORDER:
            cfg = TIME_PERIODS[pk]
            res = all_results[p].get(pk, {})

            print('\n' + S)
            print(f'  CASE  p={p}  |  {cfg["label"]}'
                  f'  |  Speed={cfg["ground_speed_mph"]:.0f} mph'
                  f'  |  eta_t={cfg["eta_t"]:.2f}'
                  f'  |  Taxi×{cfg["taxi_multiplier"]:.2f}'
                  f'  |  eVTOL×{cfg["evtol_multiplier"]:.2f}'
                  f'  |  days/yr={cfg["days_per_year"]}')
            print(S)

            if res.get('status') != 'Optimal':
                print(f'  Status: {res.get("status", "N/A")}')
                continue

            pf  = res['total_period_flow']
            vf  = res['viable_flow']
            ef  = res['total_evtol_flow']
            det = res['daily_evtol_trips']
            ms  = res['evtol_mode_share_pct']
            vms = res['viable_market_share_pct']
            cov = res['traffic_coverage_pct']
            eff = ms / vms * 100 if vms > 0 else 0.0
            dc  = res['total_cost_usd']

            # [1] Hub selection & demand allocation
            print(f'\n  [1] HUB SELECTION & DEMAND ALLOCATION')
            print(f'      Hubs selected : {", ".join(res["selected_hubs"])}')
            print(f'      Allocation (% of {pf:,.0f} annual period trips):')
            for h, pct in sorted(res['hub_flow_pct'].items(), key=lambda x: -x[1]):
                filled = int(round(pct / 2))
                bar    = '█' * filled + '░' * (50 - filled)
                print(f'        {h:<20} {pct:>6.2f}%  |{bar}|')

            # [2] Demand / flow metrics
            print(f'\n  [2] DEMAND & FLOW METRICS  (annual unless noted)')
            print(f'      {"Total period flow":<35}: {pf:>15,.0f} trips/yr'
                  f'  ← all commuters this period (100.00%)')
            print(f'      {"Viable flow":<35}: {vf:>15,.0f} trips/yr'
                  f'  ← addressable eVTOL market'
                  f'  ({vms:.2f}% of period flow)')
            print(f'      {"eVTOL trips captured":<35}: {ef:>15,.0f} trips/yr'
                  f'  ← Σ flow×P(eVTOL) on viable ODs')
            print(f'      {"eVTOL trips captured (daily)":<35}: {det:>15,.1f} trips/day'
                  f'  ← annual ÷ {cfg["days_per_year"]}')
            print(f'      {"Viable OD pairs":<35}: {res["viable_routes"]:>15,} pairs'
                  f'  ← passing distance + η_t filter')

            # [3] Share & coverage
            print(f'\n  [3] MODE SHARE & TRAFFIC COVERAGE')
            print(f'      {"eVTOL Mode Share":<35}: {ms:>9.3f}%'
                  f'  = {ef:,.0f} / {pf:,.0f}  [eVTOL ÷ ALL period flow]')
            print(f'      {"Viable Market Share":<35}: {vms:>9.3f}%'
                  f'  = {vf:,.0f} / {pf:,.0f}  [viable ÷ ALL period flow]'
                  f'  ← structural ceiling on mode share')
            print(f'      {"Traffic Coverage":<35}: {cov:>9.3f}%'
                  f'  = {ef:,.0f} / {vf:,.0f}  [eVTOL ÷ VIABLE flow]'
                  f'  ← KEY: adoption within addressable market')
            print(f'      {"Share Efficiency":<35}: {eff:>9.3f}%'
                  f'  = {ms:.3f}% / {vms:.3f}%  [mode share ÷ viable share × 100]')

            # [4] Probability quality
            print(f'\n  [4] CHOICE PROBABILITY')
            print(f'      {"Avg P(eVTOL) — all ODs":<35}: {res["avg_prob_evtol"]:>9.4f}'
                  f'  ← simple mean; diluted by ineligible pairs (P=0)')
            print(f'      {"Avg P(eVTOL) — viable ODs":<35}: {res["avg_prob_viable"]:>9.4f}'
                  f'  ← flow-weighted mean on viable pairs'
                  f'  = {ef:,.0f} / {vf:,.0f}')

            # [5] Time saved
            print(f'\n  [5] TIME SAVING (flow-weighted, viable ODs only)')
            print(f'      {"Avg time saved":<35}: {res["avg_time_saved_pct"]:>9.2f}%'
                  f'  = Σ flow×P×time_saved% / Σ flow×P')

            # [6] Cost metrics
            print(f'\n  [6] COST METRICS')
            cost_prem = res["avg_evtol_trip_cost"] - res["avg_driving_trip_cost"]
            print(f'      {"Daily network cost":<35}: ${dc:>12,.2f}'
                  f'  = ObjVal ÷ {cfg["days_per_year"]} days')
            print(f'      {"Cost per eVTOL trip":<35}: ${res["cost_per_evtol_trip"]:>12,.4f}'
                  f'  = ${dc:,.2f} ÷ {det:,.1f} trips/day')
            print(f'      {"Avg eVTOL trip cost (pax)":<35}: ${res["avg_evtol_trip_cost"]:>12,.2f}'
                  f'  = Σ flow×P×(acc+flt+egr) / Σ flow×P  [flow-weighted]')
            print(f'      {"Avg driving cost (pax)":<35}: ${res["avg_driving_trip_cost"]:>12,.2f}'
                  f'  = Σ flow×driving_cost / Σ flow  [flow-weighted, all ODs]')
            print(f'      {"eVTOL cost premium":<35}: ${cost_prem:>+12,.2f}'
                  f'  ← positive = eVTOL more expensive than driving')
            print(f'      {"Daily passenger saving":<35}: ${res["daily_passenger_saving"]:>12,.2f}'
                  f'  = Σ flow×P×max(0,drv_cost−evtol_cost) ÷ {cfg["days_per_year"]}')

        # ── (C) Cross-period summary table ────────────────────────────────────
        print('\n\n' + '━' * 132)
        print(f'  CROSS-PERIOD SUMMARY  —  p = {p} HUB(S)')
        print('━' * 132)
        hdr = (
            f'  {"Period":<36}'
            f' {"Spd":>4}'
            f' {"Viable":>7}'
            f' {"VblMkt%":>7}'
            f' {"ModeShr%":>8}'
            f' {"TrafCov%":>8}'
            f' {"ShrEff%":>7}'
            f' {"eVTOL/d":>8}'
            f' {"P_viable":>8}'
            f' {"t-svd%":>6}'
            f' {"DailyCost":>11}'
            f' {"$/trip":>8}'
            f'  Hubs'
        )
        print(hdr)
        print('  ' + '-' * 128)
        for pk in PERIOD_ORDER:
            cfg = TIME_PERIODS[pk]
            res = all_results[p].get(pk, {})
            if res.get('status') != 'Optimal':
                print(f'  {cfg["label"]:<36}  — (not solved)')
                continue
            ms  = res['evtol_mode_share_pct']
            vms = res['viable_market_share_pct']
            eff = ms / vms * 100 if vms > 0 else 0.0
            print(
                f'  {cfg["label"]:<36}'
                f' {cfg["ground_speed_mph"]:>4.0f}'
                f' {res["viable_routes"]:>7}'
                f' {vms:>7.2f}'
                f' {ms:>8.3f}'
                f' {res["traffic_coverage_pct"]:>8.3f}'
                f' {eff:>7.2f}'
                f' {res["daily_evtol_trips"]:>8.1f}'
                f' {res["avg_prob_viable"]:>8.4f}'
                f' {res["avg_time_saved_pct"]:>6.1f}'
                f' ${res["total_cost_usd"]:>10,.2f}'
                f' ${res["cost_per_evtol_trip"]:>7,.3f}'
                f'  {"+".join(res["selected_hubs"])}'
            )

        # ── Aggregate row ─────────────────────────────────────────────────────
        valid = [all_results[p][pk] for pk in PERIOD_ORDER
                 if all_results[p].get(pk, {}).get('status') == 'Optimal']
        if valid:
            ann_evtol = sum(r['total_evtol_flow']   for r in valid)
            ann_flow  = sum(r['total_period_flow']   for r in valid)
            print('  ' + '-' * 128)
            print(f'\n  AGGREGATES  (p={p}, {len(valid)} solved periods):')
            print(f'    Annual eVTOL trips  (all periods) : {ann_evtol:>15,.0f}  '
                  f'= Σ eVTOL trips across 6 period matrices')
            print(f'    Annual commuter flow (all periods) : {ann_flow:>15,.0f}  '
                  f'≈ annual OD total if all 6 periods solved')
            print(f'    Overall annual eVTOL mode share    : '
                  f'{100*ann_evtol/ann_flow:.3f}%  '
                  f'= {ann_evtol:,.0f} / {ann_flow:,.0f}')
            print(f'    Mean traffic coverage (6 periods)  : '
                  f'{np.mean([r["traffic_coverage_pct"] for r in valid]):.3f}%')
            print(f'    Mean eVTOL mode share (6 periods)  : '
                  f'{np.mean([r["evtol_mode_share_pct"] for r in valid]):.3f}%')
            print(f'    Mean time saved (6 periods)        : '
                  f'{np.mean([r["avg_time_saved_pct"] for r in valid]):.2f}%')
            print(f'    Sum of daily network costs         : '
                  f'${sum(r["total_cost_usd"] for r in valid):>12,.2f}')
            print(f'    Sum of daily passenger savings     : '
                  f'${sum(r["daily_passenger_saving"] for r in valid):>12,.2f}')
        print()


# =============================================================================
# CSV EXPORT
# =============================================================================

def export_results_to_csv(all_results):
    rows = []
    for p in sorted(all_results.keys()):
        for pk in PERIOD_ORDER:
            cfg = TIME_PERIODS[pk]
            res = all_results[p].get(pk, {})
            tf  = res.get('total_period_flow', np.nan)
            vf  = res.get('viable_flow',        np.nan)
            ef  = res.get('total_evtol_flow',   np.nan)
            ms  = res.get('evtol_mode_share_pct',    np.nan)
            vms = res.get('viable_market_share_pct', np.nan)
            cov = res.get('traffic_coverage_pct',    np.nan)
            eff = (ms / vms * 100
                   if (ms and vms and not np.isnan(ms) and not np.isnan(vms) and vms > 0)
                   else np.nan)
            rows.append({
                # ── case identifiers ──────────────────────────────────────────
                'p_hubs':                    p,
                'period_key':                pk,
                'period_label':              cfg['label'],
                'day_type':                  cfg['day_type'],
                'period_type':               cfg['period_type'],
                'start_hour':                cfg['start_hour'],
                'end_hour':                  cfg['end_hour'],
                'days_per_year':             cfg['days_per_year'],
                # ── period parameters ─────────────────────────────────────────
                'flow_fraction':             cfg['flow_fraction'],
                'ground_speed_mph':          cfg['ground_speed_mph'],
                'speed_vs_base_pct':        (cfg['ground_speed_mph'] - PARAMS['base_ground_speed'])
                                              / PARAMS['base_ground_speed'] * 100,
                'eta_t':                     cfg['eta_t'],
                'taxi_multiplier':           cfg['taxi_multiplier'],
                'evtol_multiplier':          cfg['evtol_multiplier'],
                'viability_factor_vs_base': ((1 - cfg['eta_t']) * PARAMS['base_ground_speed']
                                              / cfg['ground_speed_mph'])
                                             / (1 - PARAMS['base_eta_t']),
                # ── solver status ─────────────────────────────────────────────
                'status':                    res.get('status', 'N/A'),
                'selected_hubs':            (', '.join(res['selected_hubs'])
                                             if res.get('status') == 'Optimal' else ''),
                # ── flow metrics ──────────────────────────────────────────────
                'total_period_flow':         tf,
                'viable_flow':               vf,
                'total_evtol_flow_annual':   ef,
                'daily_evtol_trips':         res.get('daily_evtol_trips',     np.nan),
                'viable_routes':             res.get('viable_routes',         np.nan),
                # ── share / coverage ──────────────────────────────────────────
                'evtol_mode_share_pct':      ms,
                'viable_market_share_pct':   vms,
                'traffic_coverage_pct':      cov,
                'share_efficiency_pct':      eff,
                # ── probability ───────────────────────────────────────────────
                'avg_prob_evtol_all_ods':    res.get('avg_prob_evtol',        np.nan),
                'avg_prob_evtol_viable_ods': res.get('avg_prob_viable',       np.nan),
                # ── time ──────────────────────────────────────────────────────
                'avg_time_saved_pct':        res.get('avg_time_saved_pct',    np.nan),
                # ── cost ──────────────────────────────────────────────────────
                'daily_cost_usd':            res.get('total_cost_usd',        np.nan),
                'cost_per_evtol_trip_usd':   res.get('cost_per_evtol_trip',   np.nan),
                'avg_evtol_trip_cost_usd':   res.get('avg_evtol_trip_cost',   np.nan),
                'avg_driving_cost_usd':      res.get('avg_driving_trip_cost', np.nan),
                'evtol_cost_premium_usd':   (res.get('avg_evtol_trip_cost', 0)
                                             - res.get('avg_driving_trip_cost', 0)
                                             if res.get('status') == 'Optimal' else np.nan),
                'daily_passenger_saving_usd': res.get('daily_passenger_saving', np.nan),
                # ── solve metadata ────────────────────────────────────────────
                'solve_time_s':              res.get('solve_time_s',          np.nan),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, 'tod_results_summary.csv'), index=False)
    print('  Saved: tod_results_summary.csv')
    return df


# =============================================================================
# VISUALISATION 1 — Parameter overview
# =============================================================================

def plot_parameter_overview():
    """
    Three-panel figure:
      (A) Ground speed per period  (Modification 1)
      (B) Corrected η_t per period (Modification 2)
      (C) Per-period fare multipliers (Modification 3)
    """
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    fig.patch.set_facecolor('#f8f9fa')
    ax1, ax2, ax3 = axes

    labels  = [TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER]
    speeds  = [TIME_PERIODS[pk]['ground_speed_mph'] for pk in PERIOD_ORDER]
    etas    = [TIME_PERIODS[pk]['eta_t']             for pk in PERIOD_ORDER]
    taxi_m  = [TIME_PERIODS[pk]['taxi_multiplier']   for pk in PERIOD_ORDER]
    evtol_m = [TIME_PERIODS[pk]['evtol_multiplier']  for pk in PERIOD_ORDER]
    colors  = [TIME_PERIODS[pk]['color']             for pk in PERIOD_ORDER]
    x       = np.arange(len(PERIOD_ORDER))

    # ── Panel A: Ground speeds ────────────────────────────────────────────────
    bars1 = ax1.bar(x, speeds, color=colors, edgecolor='black',
                    linewidth=0.8, alpha=0.88, width=0.6)
    ax1.axhline(PARAMS['base_ground_speed'], color='black', linewidth=2.5,
                linestyle='--', label=f'Base: {PARAMS["base_ground_speed"]:.0f} mph')
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=TICKSIZE)
    ax1.set_ylabel('Ground Speed (mph)', fontsize=LABELSIZE)
    ax1.set_title('(A) Mod 1: Congestion-Dependent Ground Speed\n(INRIX 2023 Ohio data)',
                  fontsize=TITLESIZE, fontweight='bold')
    ax1.legend(fontsize=LEGENDSIZE); ax1.set_ylim(0, 65)
    ax1.grid(axis='y', alpha=0.35); ax1.set_facecolor('#f8f9fa')
    for bar, spd in zip(bars1, speeds):
        pct = (spd - PARAMS['base_ground_speed']) / PARAMS['base_ground_speed'] * 100
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{spd:.0f}\n({pct:+.0f}%)', ha='center', va='bottom',
                 fontsize=10, fontweight='bold')

    # ── Panel B: Corrected η_t ────────────────────────────────────────────────
    old_eta = {'WD_AM_Peak':0.25,'WD_Midday_OffPeak':0.45,'WD_PM_Peak':0.20,
               'WD_Evening_OffPeak':0.40,'WE_Peak':0.30,'WE_OffPeak':0.45}
    bars2 = ax2.bar(x, etas, color=colors, edgecolor='black',
                    linewidth=0.8, alpha=0.88, width=0.6)
    # Show old (wrong) values as ghost bars
    ax2.bar(x, [old_eta[pk] for pk in PERIOD_ORDER], width=0.6,
            color='none', edgecolor='#888888', linewidth=1.5,
            linestyle='--', alpha=0.6, label='Old (WRONG) η_t')
    ax2.axhline(PARAMS['base_eta_t'], color='black', linewidth=2,
                linestyle=':', label=f'Baseline η_t = {PARAMS["base_eta_t"]:.2f}')
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=TICKSIZE)
    ax2.set_ylabel('η_t  (min. time-savings fraction required)', fontsize=LABELSIZE)
    ax2.set_title('(B) Mod 2: Corrected η_t (HIGHER during peak)\n'
                  'eVTOL saves MORE when roads are congested',
                  fontsize=TITLESIZE, fontweight='bold')
    ax2.legend(fontsize=LEGENDSIZE); ax2.set_ylim(0, 0.75)
    ax2.grid(axis='y', alpha=0.35); ax2.set_facecolor('#f8f9fa')
    for bar, eta, pk in zip(bars2, etas, PERIOD_ORDER):
        d = eta - old_eta[pk]
        col = '#1a9641' if d > 0 else ('#d73027' if d < 0 else '#555555')
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{eta:.2f}\n({d:+.2f})', ha='center', va='bottom',
                 fontsize=10, fontweight='bold', color=col)

    # ── Panel C: Fare multipliers ─────────────────────────────────────────────
    w = 0.28
    bars_t = ax3.bar(x - w/2, taxi_m,  width=w, color=colors, edgecolor='black',
                     linewidth=0.8, alpha=0.88, label='Taxi multiplier')
    bars_e = ax3.bar(x + w/2, evtol_m, width=w, color=colors, edgecolor='white',
                     linewidth=1.2, alpha=0.55, hatch='//', label='eVTOL multiplier')
    ax3.axhline(PARAMS['old_taxi_peak_mult'], color='#d73027', linewidth=2,
                linestyle='--', label=f'Old taxi peak: {PARAMS["old_taxi_peak_mult"]:.1f}× (ALL peaks)')
    ax3.axhline(PARAMS['old_evtol_peak_mult'], color='#4575b4', linewidth=1.5,
                linestyle=':', label=f'Old eVTOL peak: {PARAMS["old_evtol_peak_mult"]:.1f}× (ALL peaks)')
    ax3.axhline(1.0, color='black', linewidth=1, linestyle='-', alpha=0.3)
    ax3.set_xticks(x); ax3.set_xticklabels(labels, fontsize=TICKSIZE)
    ax3.set_ylabel('Fare Multiplier (× base rate)', fontsize=LABELSIZE)
    ax3.set_title('(C) Mod 3: Research-Calibrated Fare Multipliers\n'
                  '(Hall 2015; Battifarano 2019; Kirste & Stumpf AIAA 2024)',
                  fontsize=TITLESIZE, fontweight='bold')
    ax3.legend(fontsize=LEGENDSIZE, loc='upper right', ncol=2,
               columnspacing=1.0, handletextpad=0.5)
    ax3.set_ylim(0, 2.75)
    ax3.grid(axis='y', alpha=0.35); ax3.set_facecolor('#f8f9fa')
    for bar, v in zip(bars_t, taxi_m):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                 f'{v:.2f}×', ha='center', va='bottom', fontsize=9.5, fontweight='bold')
    for bar, v in zip(bars_e, evtol_m):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                 f'{v:.2f}×', ha='center', va='bottom', fontsize=9.5, color='#333')

    plt.suptitle(
        'All Three Corrections — (1) Congestion Speed  |  '
        '(2) Corrected η_t Direction  |  (3) Research-Calibrated Fares\n'
        'Bug fixes: β_t sign reversed | η_t now HIGHER during peak | '
        'fare multipliers per-period not binary',
        fontsize=SUPTITLESIZE, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_parameter_overview.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_parameter_overview.png')


# =============================================================================
# VISUALISATION 2 — Viability threshold impact
# =============================================================================

def plot_viability_threshold_impact():
    """
    Bar chart of the combined viability factor (1-η_t)×(base_speed/period_speed)
    normalised to the original baseline = 1.0.
    Shows clearly which periods see more / fewer viable OD pairs.
    """
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.patch.set_facecolor('#f8f9fa')

    base_thresh = (1 - PARAMS['base_eta_t'])  # =0.60
    factors = []
    for pk in PERIOD_ORDER:
        cfg = TIME_PERIODS[pk]
        f   = ((1 - cfg['eta_t']) * PARAMS['base_ground_speed']
                / cfg['ground_speed_mph']) / base_thresh
        factors.append(f)

    colors = [TIME_PERIODS[pk]['color'] for pk in PERIOD_ORDER]
    labels = [TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER]
    x = np.arange(len(PERIOD_ORDER))

    bars = ax.bar(x, factors, color=colors, edgecolor='black',
                  linewidth=0.9, alpha=0.9, width=0.55)
    ax.axhline(1.0, color='black', linewidth=2.5, linestyle='--',
               label='Original baseline = 1.0×')
    ax.axhspan(0, 1.0, alpha=0.05, color='red', label='Fewer viable ODs vs base')
    ax.axhspan(1.0, max(factors) * 1.1, alpha=0.05, color='green',
               label='More viable ODs vs base')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=TICKSIZE)
    ax.set_ylabel('Combined Viability Factor  [(1-η_t)×(base_speed / period_speed) / (1-η_base)]',
                  fontsize=LABELSIZE)
    ax.set_title('eVTOL Viability Threshold Multiplier vs Original Baseline\n'
                 'Factor > 1.0 → More OD pairs qualify for eVTOL | '
                 'Factor < 1.0 → Fewer OD pairs qualify',
                 fontsize=TITLESIZE, fontweight='bold')
    ax.legend(fontsize=LEGENDSIZE)
    ax.grid(axis='y', alpha=0.35)
    ax.set_facecolor('#f8f9fa')

    for bar, fac, pk in zip(bars, factors, PERIOD_ORDER):
        cfg = TIME_PERIODS[pk]
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.03,
                f'{fac:.2f}×\n(speed={cfg["ground_speed_mph"]:.0f}, η={cfg["eta_t"]:.2f})',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_viability_factor.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_viability_factor.png')


# =============================================================================
# VISUALISATION 2b — Fare multiplier detail  (Modification 3)
# =============================================================================

def plot_fare_multiplier_impact():
    """
    Side-by-side bar chart: OLD binary multipliers vs NEW per-period values.
    Annotates trip-cost change on a representative 10+30+8 mile journey.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor('#f8f9fa')
    x      = np.arange(len(PERIOD_ORDER))
    w      = 0.30
    labels = [TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER]
    colors = [TIME_PERIODS[pk]['color']        for pk in PERIOD_ORDER]

    old_taxi_v  = [PARAMS['old_taxi_peak_mult']
                   if TIME_PERIODS[pk]['period_type'] == 'peak' else 1.0
                   for pk in PERIOD_ORDER]
    old_evtol_v = [PARAMS['old_evtol_peak_mult']
                   if TIME_PERIODS[pk]['period_type'] == 'peak' else 1.0
                   for pk in PERIOD_ORDER]
    new_taxi_v  = [TIME_PERIODS[pk]['taxi_multiplier']  for pk in PERIOD_ORDER]
    new_evtol_v = [TIME_PERIODS[pk]['evtol_multiplier'] for pk in PERIOD_ORDER]

    br, rpm, epm = (PARAMS['taxi_base_rate'], PARAMS['taxi_rate_per_mile'],
                    PARAMS['evtol_rate_per_mile'])
    acc_d, flt_d, egr_d = 10, 30, 8

    def taxi_c(d, m): return (br + rpm * max(0, d - 1/9)) * m
    def evtol_c(d, m): return epm * m * d

    for idx, (title, old_v, new_v, ylim, note) in enumerate([
        ('(A) TAXI Fare Multiplier\n(Hall 2015; Battifarano & Qian 2019)',
         old_taxi_v, new_taxi_v, 2.5,
         '2.0× is event/NYE level. Routine rush = 1.3–1.65×'),
        ('(B) eVTOL Fare Multiplier\n(Kirste & Stumpf AIAA 2024; Blade NYC)',
         old_evtol_v, new_evtol_v, 1.8,
         'Fixed fleet → yield-management (15–35% peak premium)\nNo Uber-style surge supply'),
    ]):
        ax = axes[idx]
        b1 = ax.bar(x - w/2, old_v, width=w, color='#cccccc',
                    edgecolor='black', linewidth=0.8, alpha=0.9,
                    label='Old code (binary: same for all peaks)')
        b2 = ax.bar(x + w/2, new_v, width=w, color=colors,
                    edgecolor='black', linewidth=0.8, alpha=0.9,
                    label='New (per-period, research-calibrated)')
        ax.axhline(1.0, color='black', linewidth=1, linestyle='--', alpha=0.4)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=TICKSIZE)
        ax.set_ylabel('Fare Multiplier (× base)', fontsize=LABELSIZE)
        ax.set_title(title, fontsize=TITLESIZE, fontweight='bold')
        ax.legend(fontsize=LEGENDSIZE); ax.set_ylim(0, ylim)
        ax.grid(axis='y', alpha=0.35); ax.set_facecolor('#f8f9fa')
        ax.text(0.02, 0.97, note, transform=ax.transAxes, fontsize=10,
                va='top', style='italic',
                bbox=dict(boxstyle='round', facecolor='#fffff0', alpha=0.8))
        for bo, bn, vo, vn in zip(b1, b2, old_v, new_v):
            ax.text(bo.get_x()+bo.get_width()/2, bo.get_height()+0.02,
                    f'{vo:.2f}×', ha='center', va='bottom',
                    fontsize=9.5, color='#666')
            diff = vn - vo
            col  = '#1a9641' if diff < 0 else ('#d73027' if diff > 0 else '#555')
            ax.text(bn.get_x()+bn.get_width()/2, bn.get_height()+0.02,
                    f'{vn:.2f}×\n({diff:+.2f})', ha='center', va='bottom',
                    fontsize=9.5, fontweight='bold', color=col)

    # Representative-trip cost comparison table
    lines = ['Representative trip: 10 mi access + 30 mi flight + 8 mi egress']
    lines.append(f'{"Period":<22}  {"Old cost":>10}  {"New cost":>10}  {"Δ cost":>8}')
    lines.append('─' * 56)
    for pk in PERIOD_ORDER:
        cfg   = TIME_PERIODS[pk]
        ot = PARAMS['old_taxi_peak_mult']  if cfg['period_type']=='peak' else 1.0
        oe = PARAMS['old_evtol_peak_mult'] if cfg['period_type']=='peak' else 1.0
        oc = taxi_c(acc_d,ot) + evtol_c(flt_d,oe) + taxi_c(egr_d,ot)
        nc = taxi_c(acc_d,cfg['taxi_multiplier']) + evtol_c(flt_d,cfg['evtol_multiplier']) + taxi_c(egr_d,cfg['taxi_multiplier'])
        pct = (nc-oc)/oc*100 if oc>0 else 0
        lines.append(f'{cfg["label"][:22]:<22}  ${oc:>9.2f}  ${nc:>9.2f}  {pct:>+7.1f}%')

    fig.text(0.5, -0.03, '\n'.join(lines), ha='center', va='top',
             fontsize=10, fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow',
                       alpha=0.9, edgecolor='#888800'))

    plt.suptitle('Modification 3 — Research-Calibrated Per-Period Fare Multipliers\n'
                 'Green = cheaper vs old code  |  Red = more expensive vs old code',
                 fontsize=SUPTITLESIZE, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_fare_multipliers.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_fare_multipliers.png')
# =============================================================================

def plot_viable_routes(all_results, p_hubs_list):
    """
    Grouped bar chart: number of viable OD pairs per period for each p.
    This is the direct output of the viability filter change.
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor('#f8f9fa')

    n   = len(PERIOD_ORDER)
    w   = 0.18
    x   = np.arange(n)
    line_colors = ['#1a9641', '#d73027', '#756bb1', '#2c7fb8']

    for idx, p in enumerate(sorted(p_hubs_list)):
        viable = [all_results[p][pk].get('viable_routes', 0)
                  if all_results[p][pk].get('status') == 'Optimal' else 0
                  for pk in PERIOD_ORDER]
        offset = (idx - (len(p_hubs_list) - 1) / 2) * w
        bars = ax.bar(x + offset, viable, width=w,
                      color=line_colors[idx % len(line_colors)],
                      edgecolor='black', linewidth=0.6,
                      alpha=0.85, label=f'p = {p} hubs')
        for bar, v in zip(bars, viable):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.5,
                        str(v), ha='center', va='bottom', fontsize=9.5)

    # Shade peak columns
    for xi, pk in enumerate(PERIOD_ORDER):
        if TIME_PERIODS[pk]['period_type'] == 'peak':
            ax.axvspan(xi - 0.4, xi + 0.4, alpha=0.08, color='red')

    ax.set_xticks(x)
    ax.set_xticklabels([TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER],
                       fontsize=TICKSIZE)
    ax.set_ylabel('Number of Viable OD Pairs for eVTOL', fontsize=LABELSIZE)
    ax.set_title('Viable OD Pairs by Time Period (corrected η_t model)\n'
                 'Red bands = peak  |  '
                 'Peak periods have ~1.15–1.52× more viable pairs than baseline',
                 fontsize=TITLESIZE, fontweight='bold')
    ax.legend(fontsize=LEGENDSIZE)
    ax.grid(axis='y', alpha=0.35)
    ax.set_facecolor('#f8f9fa')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_viable_routes.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_viable_routes.png')


# =============================================================================
# VISUALISATION 4 — Flow distribution
# =============================================================================

def plot_flow_distribution(period_flows, annual_flow_df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#f8f9fa')
    labels = [TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER]
    values = [period_flows[pk].values.sum() for pk in PERIOD_ORDER]
    colors = [TIME_PERIODS[pk]['color']      for pk in PERIOD_ORDER]
    annual = annual_flow_df.values.sum()

    for ax, yvals, ylabel, title in zip(
            axes,
            [values, [100*v/annual for v in values]],
            ['Period Flow (annual trips)', '% of Annual Flow'],
            ['(A) Period Flow Volume', '(B) % Share of Annual Demand']):
        bars = ax.bar(range(len(PERIOD_ORDER)), yvals, color=colors,
                      edgecolor='black', linewidth=0.8, alpha=0.88, width=0.6)
        ax.set_xticks(range(len(PERIOD_ORDER)))
        ax.set_xticklabels(labels, fontsize=TICKSIZE)
        ax.set_ylabel(ylabel, fontsize=LABELSIZE)
        ax.set_title(f'Annual OD Flow — {title}', fontsize=TITLESIZE, fontweight='bold')
        ax.grid(axis='y', alpha=0.35)
        ax.set_facecolor('#f8f9fa')
        for bar, v in zip(bars, yvals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height()*1.01,
                    f'{v:.2f}%' if v < 100 else f'{v:,.0f}',
                    ha='center', va='bottom', fontsize=10)

    legend_patches = [
        Patch(color='#d73027', label='WD AM Peak   (taxi 1.50×, eVTOL 1.25×, η=0.50)'),
        Patch(color='#fc8d59', label='WD PM Peak   (taxi 1.65×, eVTOL 1.30×, η=0.55)'),
        Patch(color='#4575b4', label='WE Peak      (taxi 1.80×, eVTOL 1.35×, η=0.45)'),
        Patch(color='#91bfdb', label='WD Evening   (taxi 1.15×, eVTOL 1.10×, η=0.38)'),
        Patch(color='#fee090', label='WD Midday    (base rates, η=0.40)'),
        Patch(color='#74add1', label='WE OffPeak   (base rates, η=0.38)'),
    ]
    fig.legend(handles=legend_patches, loc='upper center', ncol=3,
               fontsize=LEGENDSIZE, bbox_to_anchor=(0.5, -0.02),
               columnspacing=1.4, handletextpad=0.6)
    plt.suptitle('Annual OD Flow — 6-Period TOD Disaggregation\n'
                 'Calendar-weighted fractions sum to 1.0000',
                 fontsize=SUPTITLESIZE, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_flow_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_flow_distribution.png')


# =============================================================================
# VISUALISATION 5 — Mode share heatmap
# =============================================================================

def plot_mode_share_heatmap(all_results, p_hubs_list):
    """
    Heatmap: average P(eVTOL) per (p, period).
    Dark = high mode share.  Reveals which periods drive eVTOL adoption.
    """
    p_list = sorted(p_hubs_list)
    matrix = np.full((len(p_list), len(PERIOD_ORDER)), np.nan)
    for ri, p in enumerate(p_list):
        for ci, pk in enumerate(PERIOD_ORDER):
            res = all_results[p].get(pk, {})
            if res.get('status') == 'Optimal':
                tf = res['total_period_flow']
                ef = res['total_evtol_flow']
                matrix[ri, ci] = 100 * ef / tf if tf > 0 else 0

    fig, ax = plt.subplots(figsize=(13, 4 + len(p_list)))
    fig.patch.set_facecolor('#f8f9fa')
    cmap = LinearSegmentedColormap.from_list('evtol',
                ['#ffffcc', '#fd8d3c', '#bd0026'], N=256)
    im = ax.imshow(matrix, cmap=cmap, aspect='auto',
                   vmin=0, vmax=np.nanmax(matrix) * 1.05)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('eVTOL Mode Share (%)', fontsize=LABELSIZE)
    cbar.ax.tick_params(labelsize=TICKSIZE)
    ax.set_xticks(range(len(PERIOD_ORDER)))
    ax.set_xticklabels([TIME_PERIODS[pk]['label'] for pk in PERIOD_ORDER],
                       rotation=30, ha='right', fontsize=TICKSIZE)
    ax.set_yticks(range(len(p_list)))
    ax.set_yticklabels([f'p = {p}' for p in p_list], fontsize=TICKSIZE)
    ax.set_title('eVTOL Mode Share (%) by Period and Hub Count\n'
                 'Higher during peak: congestion drives adoption',
                 fontsize=TITLESIZE, fontweight='bold')
    for ri in range(len(p_list)):
        for ci in range(len(PERIOD_ORDER)):
            v = matrix[ri, ci]
            if not np.isnan(v):
                ax.text(ci, ri, f'{v:.1f}%',
                        ha='center', va='center',
                        fontsize=10.5, fontweight='bold',
                        color='white' if v > np.nanmax(matrix)*0.6 else 'black')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_mode_share_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_mode_share_heatmap.png')


# =============================================================================
# VISUALISATION 6 — Cost comparison
# =============================================================================

def plot_cost_comparison(all_results, p_hubs_list):
    """
    Three-panel unit-price cost chart:
      [A] Network cost per eVTOL trip ($/trip) — the primary optimisation metric
      [B] Average out-of-pocket eVTOL trip cost ($/pax) — what passenger pays
      [C] Driving cost vs eVTOL cost comparison ($/pax) — mode cost premium
    All values are UNIT PRICES (per trip / per passenger), not totals.
    """
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.patch.set_facecolor('#f8f9fa')
    xlabels = [TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER]
    x = np.arange(len(PERIOD_ORDER))
    line_colors = ['#1a9641', '#d73027', '#756bb1', '#2c7fb8']

    # ── Panel A: Network cost per eVTOL trip ──────────────────────────────────
    ax = axes[0]
    ax.set_facecolor('#f8f9fa')
    for idx, p in enumerate(sorted(p_hubs_list)):
        unit_costs = [all_results[p][pk].get('cost_per_evtol_trip', np.nan)
                      if all_results[p][pk].get('status') == 'Optimal' else np.nan
                      for pk in PERIOD_ORDER]
        ax.plot(x, unit_costs, marker='o', linewidth=2.5, markersize=9,
                color=line_colors[idx % len(line_colors)], label=f'p = {p} hubs')
    for xi, pk in enumerate(PERIOD_ORDER):
        if TIME_PERIODS[pk]['period_type'] == 'peak':
            ax.axvspan(xi - 0.45, xi + 0.45, alpha=0.10, color='red')
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=TICKSIZE)
    ax.set_ylabel('Network Cost per eVTOL Trip (unit price)', fontsize=LABELSIZE)
    ax.set_title('(A) Network Cost per eVTOL Trip\n= Daily MILP Objective ÷ Daily eVTOL Trips',
                 fontsize=TITLESIZE, fontweight='bold')
    ax.legend(fontsize=LEGENDSIZE); ax.grid(axis='y', alpha=0.35)

    # ── Panel B: Out-of-pocket eVTOL passenger cost ───────────────────────────
    ax = axes[1]
    ax.set_facecolor('#f8f9fa')
    for idx, p in enumerate(sorted(p_hubs_list)):
        pax_costs = [all_results[p][pk].get('avg_evtol_trip_cost', np.nan)
                     if all_results[p][pk].get('status') == 'Optimal' else np.nan
                     for pk in PERIOD_ORDER]
        ax.plot(x, pax_costs, marker='s', linewidth=2.5, markersize=9,
                color=line_colors[idx % len(line_colors)], label=f'p = {p} hubs')
    for xi, pk in enumerate(PERIOD_ORDER):
        if TIME_PERIODS[pk]['period_type'] == 'peak':
            ax.axvspan(xi - 0.45, xi + 0.45, alpha=0.10, color='red')
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=TICKSIZE)
    ax.set_ylabel('Avg eVTOL Trip Cost (unit price/pax)', fontsize=LABELSIZE)
    ax.set_title('(B) Avg Out-of-Pocket eVTOL Cost\n= Σ flow×P×(access+flight+egress) ÷ Σ flow×P',
                 fontsize=TITLESIZE, fontweight='bold')
    ax.legend(fontsize=LEGENDSIZE); ax.grid(axis='y', alpha=0.35)

    # ── Panel C: Driving vs eVTOL cost comparison ─────────────────────────────
    ax = axes[2]
    ax.set_facecolor('#f8f9fa')
    # Use p=2 as representative (lowest hub count, clearest signal)
    p_rep = min(p_hubs_list)
    evtol_pax = [all_results[p_rep][pk].get('avg_evtol_trip_cost', np.nan)
                 if all_results[p_rep][pk].get('status') == 'Optimal' else np.nan
                 for pk in PERIOD_ORDER]
    drive_pax  = [all_results[p_rep][pk].get('avg_driving_trip_cost', np.nan)
                  if all_results[p_rep][pk].get('status') == 'Optimal' else np.nan
                  for pk in PERIOD_ORDER]
    ax.plot(x, evtol_pax, marker='o', linewidth=2.5, markersize=9,
            color='#d73027', label='eVTOL (access+flight+egress)')
    ax.plot(x, drive_pax,  marker='^', linewidth=2.5, markersize=9,
            color='#2c7fb8', label='Driving (fuel cost)')
    # shade the premium gap
    evtol_arr = np.array(evtol_pax, dtype=float)
    drive_arr  = np.array(drive_pax,  dtype=float)
    ax.fill_between(x, drive_arr, evtol_arr, where=(evtol_arr > drive_arr),
                    alpha=0.15, color='red', label='Cost premium')
    ax.fill_between(x, drive_arr, evtol_arr, where=(evtol_arr <= drive_arr),
                    alpha=0.15, color='green', label='Cost saving')
    for xi, pk in enumerate(PERIOD_ORDER):
        if TIME_PERIODS[pk]['period_type'] == 'peak':
            ax.axvspan(xi - 0.45, xi + 0.45, alpha=0.08, color='red')
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=TICKSIZE)
    ax.set_ylabel('Cost per Passenger (unit price/pax)', fontsize=LABELSIZE)
    ax.set_title(f'(C) Driving vs eVTOL Cost (p={p_rep})\nRed fill = eVTOL premium  |  Green fill = eVTOL cheaper',
                 fontsize=TITLESIZE, fontweight='bold')
    ax.legend(fontsize=LEGENDSIZE, loc='upper center', ncol=2,
              columnspacing=1.0, handletextpad=0.5)
    ax.grid(axis='y', alpha=0.35)

    fig.suptitle('Unit-Price Cost Analysis — All values expressed as unit price per trip / per passenger\n'
                 'Red bands = peak periods  |  Cost rises with taxi surge and eVTOL yield premium',
                 fontsize=SUPTITLESIZE, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_cost_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_cost_comparison.png')


# =============================================================================
# VISUALISATION 7 — eVTOL demand & mode share
# =============================================================================

def plot_evtol_demand(all_results, p_hubs_list):
    n_p = len(p_hubs_list)
    fig, axes = plt.subplots(1, n_p, figsize=(7*n_p, 6), sharey=False)
    fig.patch.set_facecolor('#f8f9fa')
    if n_p == 1:
        axes = [axes]
    panel_letters = ['(A)', '(B)', '(C)', '(D)', '(E)', '(F)']
    for panel_idx, (ax, p) in enumerate(zip(axes, sorted(p_hubs_list))):
        evtol_flows = []
        period_tots = []
        share_pcts  = []
        for pk in PERIOD_ORDER:
            res = all_results[p].get(pk, {})
            if res.get('status') == 'Optimal':
                ef = res['total_evtol_flow']
                tf = res['total_period_flow']
                evtol_flows.append(ef)
                period_tots.append(tf)
                share_pcts.append(100 * ef / tf if tf > 0 else 0)
            else:
                evtol_flows.append(0); period_tots.append(0); share_pcts.append(0)

        x = np.arange(len(PERIOD_ORDER))
        w = 0.38
        ax.bar(x - w/2, period_tots, width=w, color='lightsteelblue',
               edgecolor='navy', label='Total Period Flow', alpha=0.7)
        bars2 = ax.bar(x + w/2, evtol_flows, width=w,
                       color=[TIME_PERIODS[pk]['color'] for pk in PERIOD_ORDER],
                       edgecolor='black', label='eVTOL Flow', alpha=0.9)
        if max(evtol_flows) > 0:
            for bar, pct in zip(bars2, share_pcts):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + max(evtol_flows)*0.01,
                        f'{pct:.1f}%', ha='center', va='bottom',
                        fontsize=9.5, fontweight='bold')
        letter = panel_letters[panel_idx % len(panel_letters)]
        ax.set_title(f'{letter} p = {p} hubs', fontsize=TITLESIZE, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER],
                           fontsize=TICKSIZE)
        ax.set_ylabel('Trips', fontsize=LABELSIZE)
        ax.legend(fontsize=LEGENDSIZE)
        ax.grid(axis='y', alpha=0.3)
        ax.set_facecolor('#f8f9fa')
    plt.suptitle('eVTOL Demand vs Total Flow — Mode Share % labelled on eVTOL bars',
                 fontsize=SUPTITLESIZE, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_evtol_demand.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_evtol_demand.png')


# =============================================================================
# VISUALISATION 8 — Hub stability heatmap
# =============================================================================

def plot_hub_stability_heatmap(all_results, p_hubs_list):
    all_hubs_ever = set()
    for p in p_hubs_list:
        for pk in PERIOD_ORDER:
            res = all_results[p].get(pk, {})
            if res.get('status') == 'Optimal':
                all_hubs_ever.update(res['selected_hubs'])
    if not all_hubs_ever:
        return

    hub_list   = sorted(all_hubs_ever)
    col_pairs  = [(p, pk) for p in sorted(p_hubs_list) for pk in PERIOD_ORDER]
    col_labels = [f'p{p}\n{TIME_PERIODS[pk]["short_label"].replace(chr(10), "/")}' for p, pk in col_pairs]
    matrix     = np.zeros((len(hub_list), len(col_labels)))
    for ci, (p, pk) in enumerate(col_pairs):
        res = all_results[p].get(pk, {})
        if res.get('status') == 'Optimal':
            for ri, county in enumerate(hub_list):
                if county in res['selected_hubs']:
                    matrix[ri, ci] = 1

    fig_h = max(5, len(hub_list) * 0.45)
    fig_w = max(16, len(col_labels) * 0.78)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor('#f8f9fa')
    ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=TICKSIZE)
    ax.set_yticks(range(len(hub_list)))
    ax.set_yticklabels(hub_list, fontsize=TICKSIZE)
    ax.set_title('Hub Selection Stability Across All Periods and Hub Counts\n'
                 'Green = hub selected in that period | Robust hubs appear green in every column',
                 fontsize=TITLESIZE, fontweight='bold')
    for i in range(1, len(p_hubs_list)):
        ax.axvline(x=i*len(PERIOD_ORDER) - 0.5, color='navy',
                   linewidth=2.5, linestyle='--')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'hub_stability_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: hub_stability_heatmap.png')


# =============================================================================
# VISUALISATION 9 — Network maps (one per p × period)
# =============================================================================

def plot_network_maps(all_results, shapefile_path, p_hubs_list):
    """
    One map per (p, period) styled after Figure 6/7 in the paper:
    light-blue county fill, blue borders, green-dashed allocation lines,
    red solid hub-to-hub connections, red star hubs with yellow labels.
    """
    gdf = gpd.read_file(shapefile_path)
    if gdf.crs.is_geographic:
        gdf = gdf.to_crs(epsg=3734)
    gdf['cx'] = gdf.geometry.centroid.x
    gdf['cy'] = gdf.geometry.centroid.y
    centroids = {row['NAME']: (row['cx'], row['cy']) for _, row in gdf.iterrows()}

    for p in sorted(p_hubs_list):
        for pk in PERIOD_ORDER:
            res = all_results[p].get(pk, {})
            if res.get('status') != 'Optimal':
                continue
            cfg = TIME_PERIODS[pk]

            fig, ax = plt.subplots(figsize=(16, 13))
            fig.patch.set_facecolor('white')

            # County fill + borders — matching paper style
            gdf.plot(ax=ax, color='#c9dff0', edgecolor='#2c5f8a',
                     linewidth=0.9, alpha=0.85)

            # County-to-hub allocation lines (green dashed)
            for county, hub in res['allocations'].items():
                if county != hub and county in centroids and hub in centroids:
                    cc, hc = centroids[county], centroids[hub]
                    ax.plot([cc[0], hc[0]], [cc[1], hc[1]],
                            color='#2ca25f', linewidth=1.3,
                            linestyle='--', alpha=0.6, zorder=3)

            # Inter-hub connections (red solid, thick)
            hcoords = [centroids[h] for h in res['selected_hubs']
                       if h in centroids]
            for a_idx in range(len(hcoords)):
                for b_idx in range(a_idx+1, len(hcoords)):
                    ax.plot([hcoords[a_idx][0], hcoords[b_idx][0]],
                            [hcoords[a_idx][1], hcoords[b_idx][1]],
                            color='#e31a1c', linewidth=3.5,
                            alpha=0.95, zorder=5)

            # County centres + hub stars
            for _, row in gdf.iterrows():
                name   = row['NAME']
                is_hub = name in res['selected_hubs']
                if is_hub:
                    ax.scatter(row['cx'], row['cy'],
                               c='#e31a1c', s=750, marker='*',
                               edgecolors='#800000', linewidth=1.8, zorder=11)
                    ax.annotate(name,
                                xy=(row['cx'], row['cy']),
                                xytext=(7, 7), textcoords='offset points',
                                fontsize=11, fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.35',
                                          facecolor='yellow', alpha=0.95,
                                          edgecolor='#cc7700'), zorder=13)
                else:
                    ax.scatter(row['cx'], row['cy'],
                               c='#1f78b4', s=70, marker='o',
                               edgecolors='#08306b', linewidth=0.7,
                               alpha=0.85, zorder=6)
                    ax.annotate(name,
                                xy=(row['cx'], row['cy']),
                                xytext=(4, 4), textcoords='offset points',
                                fontsize=9, color='#1a1a1a',
                                fontweight='normal', zorder=7)

            # Legend — matching paper style
            legend_handles = [
                Line2D([0],[0], marker='*', color='w', markerfacecolor='#e31a1c',
                       markersize=18, markeredgecolor='#800000',
                       markeredgewidth=1.5, label='Skyport Hub'),
                Line2D([0],[0], marker='o', color='w', markerfacecolor='#1f78b4',
                       markersize=8, markeredgecolor='#08306b',
                       markeredgewidth=0.8, label='County Center'),
                Line2D([0],[0], color='#e31a1c', linewidth=3,
                       label='Hub-to-Hub Connection'),
                Line2D([0],[0], color='#2ca25f', linewidth=1.5,
                       linestyle='--', alpha=0.8,
                       label='County-to-Hub Assignment'),
            ]
            legend = ax.legend(handles=legend_handles, loc='upper left',
                               fontsize=LEGENDSIZE, frameon=True, framealpha=0.95,
                               edgecolor='#333333')
            legend.set_title('Legend', prop={'size': LEGEND_TITLESIZE, 'weight': 'bold'})

            # Stats info box
            ms = (100 * res['total_evtol_flow'] / res['total_period_flow']
                  if res['total_period_flow'] > 0 else 0)
            info = (
                f"Period : {cfg['label']}\n"
                f"p (hubs) : {p}\n"
                f"Ground speed : {cfg['ground_speed_mph']:.0f} mph  "
                f"({(cfg['ground_speed_mph']-PARAMS['base_ground_speed'])/PARAMS['base_ground_speed']*100:+.0f}% vs base)\n"
                f"η_t : {cfg['eta_t']:.2f}  "
                f"({cfg['eta_t']-PARAMS['base_eta_t']:+.2f} vs base)\n"
                f"Taxi ×{cfg['taxi_multiplier']:.1f}  |  eVTOL ×{cfg['evtol_multiplier']:.1f}\n"
                f"──────────────────────────────\n"
                f"Opt. cost : ${res['total_cost_usd']:,.0f}\n"
                f"Viable ODs : {res['viable_routes']}\n"
                f"eVTOL flow : {res['total_evtol_flow']:,.2f} trips\n"
                f"Mode share : {ms:.1f}%\n"
                f"Avg time saved : {res['avg_time_saved_pct']:.1f}%"
            )
            ax.text(0.015, 0.985, info,
                    transform=ax.transAxes, fontsize=12,
                    verticalalignment='top',
                    bbox=dict(boxstyle='round,pad=0.55',
                              facecolor='lightyellow', alpha=0.92,
                              edgecolor='#888800'), zorder=20)

            ax.set_title(
                f'Number of hubs  p = {p}   —   {cfg["label"]}\n'
                f'Speed: {cfg["ground_speed_mph"]:.0f} mph  '
                f'η_t={cfg["eta_t"]:.2f}  '
                f'Cost: ${res["total_cost_usd"]:,.0f}  '
                f'Mode share: {ms:.1f}%',
                fontsize=TITLESIZE, fontweight='bold', pad=14)
            ax.set_xlabel('Easting (m)',  fontsize=LABELSIZE)
            ax.set_ylabel('Northing (m)', fontsize=LABELSIZE)
            ax.grid(True, alpha=0.2)

            plt.tight_layout()
            fname = os.path.join(OUTPUT_DIR, f'network_map_p{p}_{pk}.png')
            plt.savefig(fname, dpi=300, bbox_inches='tight')
            plt.close()
            print(f'  Saved: {fname}')


# =============================================================================
# VISUALISATION 10 — Summary dashboard per p
# =============================================================================

def plot_summary_dashboard(all_results, p_hubs_list, period_flows, annual_flow_df):
    """
    One comprehensive 6-panel dashboard per hub count, summarising:
      [A] Hub selection across periods (text table rendered as axes)
      [B] eVTOL mode share per period (bar)
      [C] Viable routes per period (bar)
      [D] Cost per period (line)
      [E] Period flow vs eVTOL flow (grouped bar)
      [F] Key insights text box
    """
    for p in sorted(p_hubs_list):
        fig = plt.figure(figsize=(22, 16))
        fig.patch.set_facecolor('#f0f4f8')
        gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

        ax_hubs   = fig.add_subplot(gs[0, :2])   # [A] hub selection table
        ax_share  = fig.add_subplot(gs[0, 2])     # [B] mode share
        ax_viable = fig.add_subplot(gs[1, 0])     # [C] viable routes
        ax_cost   = fig.add_subplot(gs[1, 1])     # [D] cost
        ax_flow   = fig.add_subplot(gs[1, 2])     # [E] flow bars
        ax_ins    = fig.add_subplot(gs[2, :])     # [F] insights

        colors  = [TIME_PERIODS[pk]['color'] for pk in PERIOD_ORDER]
        short_l = [TIME_PERIODS[pk]['short_label'] for pk in PERIOD_ORDER]
        x       = np.arange(len(PERIOD_ORDER))

        # ── [A] Hub selection table ───────────────────────────────────────────
        ax_hubs.axis('off')
        col_headers = ['Period', 'Speed', 'η_t', 'Viable\nODs',
                       'Mode\nShare', 'Hubs Selected']
        rows_data = []
        for pk in PERIOD_ORDER:
            cfg = TIME_PERIODS[pk]
            res = all_results[p].get(pk, {})
            if res.get('status') == 'Optimal':
                ms  = (100 * res['total_evtol_flow'] / res['total_period_flow']
                       if res['total_period_flow'] > 0 else 0)
                rows_data.append([
                    cfg['label'],
                    f"{cfg['ground_speed_mph']:.0f} mph",
                    f"{cfg['eta_t']:.2f}",
                    str(res['viable_routes']),
                    f"{ms:.1f}%",
                    ', '.join(res['selected_hubs']),
                ])
            else:
                rows_data.append([cfg['label'], '—', '—', '—', '—', '—'])

        tbl = ax_hubs.table(
            cellText=rows_data, colLabels=col_headers,
            loc='center', cellLoc='left')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1, 2.0)
        # Header styling
        for ci in range(len(col_headers)):
            tbl[0, ci].set_facecolor('#2c5f8a')
            tbl[0, ci].set_text_props(color='white', fontweight='bold')
        # Row colouring: peak = light red, off-peak = light green
        for ri, pk in enumerate(PERIOD_ORDER, start=1):
            bg = '#ffe8e8' if TIME_PERIODS[pk]['period_type'] == 'peak' else '#e8f5e8'
            for ci in range(len(col_headers)):
                tbl[ri, ci].set_facecolor(bg)
        ax_hubs.set_title(f'(A) Hub Selection & Metrics — p = {p}',
                          fontsize=TITLESIZE, fontweight='bold', pad=8)

        # ── [B] Mode share ────────────────────────────────────────────────────
        shares = []
        for pk in PERIOD_ORDER:
            res = all_results[p].get(pk, {})
            tf  = res.get('total_period_flow', 0)
            ef  = res.get('total_evtol_flow',  0)
            shares.append(100*ef/tf if tf > 0 else 0)
        bars = ax_share.bar(x, shares, color=colors, edgecolor='black',
                            linewidth=0.7, alpha=0.88, width=0.6)
        ax_share.set_xticks(x)
        ax_share.set_xticklabels(short_l, fontsize=TICKSIZE)
        ax_share.set_ylabel('eVTOL Mode Share (%)', fontsize=LABELSIZE)
        ax_share.set_title('(B) eVTOL Mode Share', fontsize=TITLESIZE, fontweight='bold')
        ax_share.grid(axis='y', alpha=0.3)
        ax_share.set_facecolor('#f0f4f8')
        for bar, v in zip(bars, shares):
            if v > 0:
                ax_share.text(bar.get_x() + bar.get_width()/2,
                              bar.get_height() + 0.002,
                              f'{v:.1f}%', ha='center', va='bottom', fontsize=9.5)

        # ── [C] Viable routes ─────────────────────────────────────────────────
        viable = [all_results[p][pk].get('viable_routes', 0)
                  if all_results[p][pk].get('status') == 'Optimal' else 0
                  for pk in PERIOD_ORDER]
        bars2 = ax_viable.bar(x, viable, color=colors, edgecolor='black',
                              linewidth=0.7, alpha=0.88, width=0.6)
        ax_viable.set_xticks(x)
        ax_viable.set_xticklabels(short_l, fontsize=TICKSIZE)
        ax_viable.set_ylabel('Viable OD Pairs', fontsize=LABELSIZE)
        ax_viable.set_title('(C) Viable OD Pairs for eVTOL', fontsize=TITLESIZE, fontweight='bold')
        ax_viable.grid(axis='y', alpha=0.3)
        ax_viable.set_facecolor('#f0f4f8')
        for bar, v in zip(bars2, viable):
            if v > 0:
                ax_viable.text(bar.get_x() + bar.get_width()/2,
                               bar.get_height() + 0.3,
                               str(v), ha='center', va='bottom', fontsize=9.5)

        # ── [D] Cost per eVTOL trip (unit price) ─────────────────────────────
        unit_costs = [all_results[p][pk].get('cost_per_evtol_trip', np.nan)
                      if all_results[p][pk].get('status') == 'Optimal' else np.nan
                      for pk in PERIOD_ORDER]
        ax_cost.plot(x, unit_costs, marker='o', linewidth=2, markersize=8,
                     color='#d73027')
        for xi, pk in enumerate(PERIOD_ORDER):
            if TIME_PERIODS[pk]['period_type'] == 'peak':
                ax_cost.axvspan(xi-0.45, xi+0.45, alpha=0.08, color='red')
        ax_cost.set_xticks(x)
        ax_cost.set_xticklabels(short_l, fontsize=TICKSIZE)
        ax_cost.set_ylabel('Network Cost (unit price/trip)', fontsize=LABELSIZE)
        ax_cost.set_title('(D) Network Cost per eVTOL Trip', fontsize=TITLESIZE, fontweight='bold')
        ax_cost.grid(alpha=0.3)
        ax_cost.set_facecolor('#f0f4f8')
        # annotate each point with the value
        for xi, v in enumerate(unit_costs):
            if not np.isnan(v):
                ax_cost.text(xi, v + max([u for u in unit_costs if not np.isnan(u)])*0.01,
                             f'{v:.0f}', ha='center', va='bottom', fontsize=9)

        # ── [E] Flow bars ─────────────────────────────────────────────────────
        pflows  = [period_flows[pk].values.sum() for pk in PERIOD_ORDER]
        eflows  = [all_results[p][pk].get('total_evtol_flow', 0)
                   if all_results[p][pk].get('status') == 'Optimal' else 0
                   for pk in PERIOD_ORDER]
        w2 = 0.35
        ax_flow.bar(x - w2/2, pflows, width=w2, color='lightsteelblue',
                    edgecolor='navy', alpha=0.7, label='Total')
        ax_flow.bar(x + w2/2, eflows, width=w2, color=colors,
                    edgecolor='black', alpha=0.9, label='eVTOL')
        ax_flow.set_xticks(x)
        ax_flow.set_xticklabels(short_l, fontsize=TICKSIZE)
        ax_flow.set_ylabel('Trips', fontsize=LABELSIZE)
        ax_flow.set_title('(E) Total vs eVTOL Flow', fontsize=TITLESIZE, fontweight='bold')
        ax_flow.legend(fontsize=LEGENDSIZE)
        ax_flow.grid(axis='y', alpha=0.3)
        ax_flow.set_facecolor('#f0f4f8')

        # ── [F] Insights ──────────────────────────────────────────────────────
        ax_ins.axis('off')

        # Build insight strings
        peak_pks = [pk for pk in PERIOD_ORDER
                    if TIME_PERIODS[pk]['period_type'] == 'peak']
        offpk_pks = [pk for pk in PERIOD_ORDER
                     if TIME_PERIODS[pk]['period_type'] == 'offpeak']

        peak_viable_avg = np.mean([all_results[p][pk].get('viable_routes', 0)
                                   for pk in peak_pks
                                   if all_results[p][pk].get('status') == 'Optimal'])
        offpk_viable_avg = np.mean([all_results[p][pk].get('viable_routes', 0)
                                    for pk in offpk_pks
                                    if all_results[p][pk].get('status') == 'Optimal'])

        peak_share_avg = np.mean([100*all_results[p][pk].get('total_evtol_flow',0)
                                   / max(all_results[p][pk].get('total_period_flow',1),1)
                                   for pk in peak_pks
                                   if all_results[p][pk].get('status') == 'Optimal'])
        offpk_share_avg = np.mean([100*all_results[p][pk].get('total_evtol_flow',0)
                                    / max(all_results[p][pk].get('total_period_flow',1),1)
                                    for pk in offpk_pks
                                    if all_results[p][pk].get('status') == 'Optimal'])

        # Hub agreement across periods
        hub_freq = {}
        for pk in PERIOD_ORDER:
            res = all_results[p].get(pk, {})
            if res.get('status') == 'Optimal':
                for h in res['selected_hubs']:
                    hub_freq[h] = hub_freq.get(h, 0) + 1
        robust_hubs = [h for h, cnt in hub_freq.items()
                       if cnt == len(PERIOD_ORDER)]
        variable_hubs = [h for h, cnt in hub_freq.items()
                         if cnt < len(PERIOD_ORDER)]

        insight_text = (
            f"(F) KEY INSIGHTS — p = {p} hub(s)\n"
            f"{'─'*100}\n\n"
            f"CORRECTIONS APPLIED (vs previous version):\n"
            f"  • β_t fixed to −0.0313 (was +0.0313): P(eVTOL) now rises correctly during congestion.\n"
            f"  • η_t direction corrected: HIGHER during peak (eVTOL saves 68–70% vs 59% baseline).\n"
            f"  • Fare multipliers: research-calibrated per-period (not binary 2.0×/1.2× for all peaks).\n\n"
            f"VIABILITY CEILING FACTORS vs baseline (corrected):\n"
            f"  WD AM Peak: 1.52×  |  WD PM Peak: 1.50×  |  WE Peak: 1.15×  "
            f"(was 2.27×/2.67×/1.46× — double-dipping removed)\n\n"
            f"VIABLE OD PAIRS:\n"
            f"  • Peak periods average {peak_viable_avg:.0f} viable OD pairs  vs  "
            f"{offpk_viable_avg:.0f} off-peak — "
            f"{(peak_viable_avg/max(offpk_viable_avg,1)-1)*100:+.0f}% more during peak.\n\n"
            f"eTVOL MODE SHARE:\n"
            f"  • Peak mode share {peak_share_avg:.2f}%  vs  off-peak {offpk_share_avg:.2f}%  — "
            f"congestion (not artificial threshold manipulation) drives adoption.\n\n"
            f"HUB SELECTION STABILITY:\n"
            f"  • Hubs chosen in ALL {len(PERIOD_ORDER)} periods (robust): "
            f"{', '.join(robust_hubs) if robust_hubs else 'None — hub selection varies across periods'}\n"
            f"  • Hubs chosen in SOME periods (period-sensitive): "
            f"{', '.join(variable_hubs) if variable_hubs else 'None'}\n"
            f"  {'→ Hub location STABLE across all periods.' if robust_hubs and not variable_hubs else '→ Hub location SHIFTS across periods — congestion and fare changes drive temporal variability.'}"
        )

        ax_ins.text(0.01, 0.95, insight_text,
                    transform=ax_ins.transAxes,
                    fontsize=11, verticalalignment='top',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.7',
                              facecolor='#fffff0', alpha=0.95,
                              edgecolor='#888800'))

        # Add unit cost summary below insight text
        unit_cost_lines = []
        for pk in PERIOD_ORDER:
            res = all_results[p].get(pk, {})
            if res.get('status') == 'Optimal':
                ucp = res.get('cost_per_evtol_trip', 0)
                aec = res.get('avg_evtol_trip_cost', 0)
                adc = res.get('avg_driving_trip_cost', 0)
                unit_cost_lines.append(
                    f"  {TIME_PERIODS[pk]['label'][:36]:<37}: "
                    f"Network {ucp:>7.2f}/trip  |  "
                    f"Pax pays {aec:>7.2f}/trip  |  "
                    f"Drive {adc:>6.2f}/trip  |  "
                    f"Premium {aec-adc:>+7.2f}/trip"
                )
        cost_box_text = "UNIT-PRICE COST SUMMARY (unit price per trip / per passenger):\n" + "\n".join(unit_cost_lines)
        ax_ins.text(0.01, 0.30, cost_box_text,
                    transform=ax_ins.transAxes,
                    fontsize=10, verticalalignment='top',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.5',
                              facecolor='#f0f8ff', alpha=0.92,
                              edgecolor='#2E75B6'))

        fig.suptitle(
            f'Corrected TOD Skyport Network Analysis — p = {p} hubs\n'
            f'Congestion Speeds + Corrected η_t (HIGHER during peak) + Research-Calibrated Fares',
            fontsize=SUPTITLESIZE, fontweight='bold', y=1.01)

        plt.savefig(os.path.join(OUTPUT_DIR, f'summary_dashboard_p{p}.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f'  Saved: summary_dashboard_p{p}.png')


# =============================================================================
# VISUALISATION 11 — Figure-3-style TOD trip profile
# =============================================================================

def plot_tod_trip_profile(all_results, p_hubs_list):
    """
    Replicates the style of Figure 3 from literature:
      X-axis : time of day (hours, 6 → 22)
      Y-axis : eVTOL flow per hour as % of that day-type's total eVTOL flow
      Lines  : one per p value (p=2, 3, 4, 5)
      Panels : Left = weekday  |  Right = weekend

    The y-axis shows HOW CONCENTRATED eVTOL usage is in each hour window,
    normalised so that a flat distribution = 1.0% per hour.  Values > 1%
    indicate hours where eVTOL is disproportionately popular.
    """
    # Map each period to its hours and day type
    wd_periods = ['WD_AM_Peak', 'WD_Midday_OffPeak', 'WD_PM_Peak', 'WD_Evening_OffPeak']
    we_periods = ['WE_OffPeak', 'WE_Peak']   # chronological: 10-17 then 17-22

    line_colors = {2: '#d73027', 3: '#fdae61', 4: '#2c7fb8', 5: '#1a9641'}
    line_styles = {2: '-', 3: '--', 4: '-.', 5: ':'}

    fig, (ax_wd, ax_we) = plt.subplots(1, 2, figsize=(16, 7),
                                        sharey=False)
    fig.patch.set_facecolor('#ffffff')

    def build_profile(day_periods, p, ax, title, day_label):
        """
        For a given day type and hub count p, build stepped-line profile.
        Y = eVTOL trips in that period / total eVTOL trips for this day type
            normalised per hour  → percentage of daily eVTOL volume per hour
        """
        # total eVTOL flow for this day type across all its periods
        total_evtol_day = sum(
            all_results[p][pk].get('total_evtol_flow', 0)
            for pk in day_periods
            if all_results[p].get(pk, {}).get('status') == 'Optimal'
        )
        if total_evtol_day == 0:
            return

        # Build hour-by-hour array (6 to 22, 16 hours)
        hours = np.arange(6, 23)          # 6, 7, ..., 22
        yvals = np.zeros(len(hours))

        for pk in day_periods:
            res = all_results[p].get(pk, {})
            if res.get('status') != 'Optimal':
                continue
            cfg = TIME_PERIODS[pk]
            h_start = max(cfg['start_hour'], 6)
            h_end   = min(cfg['end_hour'],  22)
            dur     = h_end - h_start
            if dur <= 0:
                continue
            evtol_in_period = res.get('total_evtol_flow', 0)
            # eVTOL trips per hour in this period, as % of daily total
            per_hour_pct = (evtol_in_period / total_evtol_day * 100) / dur
            for h in range(h_start, h_end):
                idx = h - 6
                if 0 <= idx < len(yvals):
                    yvals[idx] = per_hour_pct

        # Plot as smooth step (drawstyle='steps-post' looks like Figure 3)
        ax.plot(hours[:-1], yvals[:-1],
                color=line_colors.get(p, 'grey'),
                linestyle=line_styles.get(p, '-'),
                linewidth=2.5,
                label=f'p = {p} hub{"s" if p > 1 else ""}',
                drawstyle='steps-post')

    for p in sorted(p_hubs_list):
        build_profile(wd_periods, p, ax_wd, '', 'weekday')
        build_profile(we_periods, p, ax_we, '', 'weekend')

    # ── Shade peak bands ──────────────────────────────────────────────────────
    for h_start, h_end, label in [(8, 11, 'AM Peak'), (17, 20, 'PM Peak')]:
        ax_wd.axvspan(h_start, h_end, alpha=0.10, color='red')
        ax_wd.text((h_start + h_end) / 2, ax_wd.get_ylim()[1] * 0.97,
                   label, ha='center', va='top', fontsize=10,
                   color='red', style='italic')
    ax_we.axvspan(17, 22, alpha=0.10, color='steelblue')
    ax_we.text(19.5, ax_we.get_ylim()[1] * 0.97,
               'WE Peak', ha='center', va='top', fontsize=10,
               color='steelblue', style='italic')

    # Add flat-distribution reference line (= 1/16 × 100 ≈ 6.25% per hour for 16 hrs)
    for ax in (ax_wd, ax_we):
        ax.set_xlim(6, 22)
        ax.set_xticks(range(6, 23))
        ax.set_xlabel('Time of Day (hours)', fontsize=LABELSIZE)
        ax.set_ylabel('eVTOL Trips per Hour\n(% of daily eVTOL volume)', fontsize=LABELSIZE)
        ax.legend(fontsize=LEGENDSIZE, loc='upper left')
        ax.grid(alpha=0.3)
        ax.set_facecolor('#f8f9fa')

    ax_wd.set_title('(A) Weekday eVTOL Trip Volume Profile\n'
                    '(Weekday periods: AM Peak 08-11 | Midday 11-17 | PM Peak 17-20 | Evening 20-22)',
                    fontsize=TITLESIZE, fontweight='bold')
    ax_we.set_title('(B) Weekend eVTOL Trip Volume Profile\n'
                    '(Weekend periods: Off-Peak 10-17 | Peak 17-22)',
                    fontsize=TITLESIZE, fontweight='bold')

    fig.suptitle('Average eVTOL Trip Volume per Hour as a Percentage of Daily eVTOL Volume\n'
                 'Higher values = hour window is disproportionately popular for eVTOL',
                 fontsize=SUPTITLESIZE, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'tod_evtol_trip_profile.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print('  Saved: tod_evtol_trip_profile.png')


# =============================================================================
# MAIN
# =============================================================================

def main():
    print('=' * 72)
    print('  SKYPORT OPTIMISATION — CORRECTED TOD MODEL')
    print('  Bug fixes: β_t sign | η_t direction | per-period fare multipliers')
    print('=' * 72)

    # Print full parameter impact table so researcher can see exact changes
    print_parameter_impact_table()

     # ── UPDATE THESE THREE PATHS ─────────────────────────────────────────────
    flow_file      = r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL\UTM & Vertiport\Coding\Archive_Location\NOW_Recent\Binary_mode choice\flow_matrix_county_named.csv"
    distance_file  = r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL\UTM & Vertiport\Coding\Archive_Location\NOW_Recent\Binary_mode choice\distance_matrix_county_named.csv"
    shapefile_path = r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL\UTM & Vertiport\Coding\Archive_Location\NOW_Recent\Binary_mode choice\Ohio_counties_map\county.shp"


    P_HUBS_LIST = [2, 3, 4]

    if not validate_data_files(flow_file, distance_file, shapefile_path):
        print('ERROR: Data validation failed.'); return

    # Print base cost parameters + per-period fare multipliers
    print('=' * 80)
    print('  BASE COST PARAMETERS + MODIFICATION 3 FARE MULTIPLIERS')
    print('=' * 80)
    print(f"  Fuel price        : ${PARAMS['fuel_price_per_gallon']:.2f}/gallon")
    print(f"  Fuel efficiency   : {PARAMS['fuel_efficiency_mpg']} MPG")
    print(f"  Taxi base fare    : ${PARAMS['taxi_base_rate']:.2f}")
    print(f"  Taxi rate/mile    : ${PARAMS['taxi_rate_per_mile']:.2f}")
    print(f"  eVTOL rate/mile   : ${PARAMS['evtol_rate_per_mile']:.2f}")
    print(f"  Air speed         : {PARAMS['air_speed']:.0f} mph (all periods)")
    print(f"  β_t               : {PARAMS['β_t']:.4f}  (NEGATIVE = time disutility ✓)")
    print()
    print(f"  {'Period':<44} {'Taxi×':>8} {'eVTOL×':>9} {'ΔTaxi':>9} {'ΔeVTOL':>9}")
    print('  ' + '─' * 80)
    for pk in PERIOD_ORDER:
        cfg  = TIME_PERIODS[pk]
        ot   = PARAMS['old_taxi_peak_mult']  if cfg['period_type']=='peak' else 1.0
        oe   = PARAMS['old_evtol_peak_mult'] if cfg['period_type']=='peak' else 1.0
        print(f"  {cfg['label']:<44} {cfg['taxi_multiplier']:>8.2f}× "
              f"{cfg['evtol_multiplier']:>9.2f}× "
              f"{cfg['taxi_multiplier']-ot:>+8.2f} "
              f"{cfg['evtol_multiplier']-oe:>+8.2f}")
    print(f"  (Old code used {PARAMS['old_taxi_peak_mult']:.2f}× taxi / "
          f"{PARAMS['old_evtol_peak_mult']:.2f}× eVTOL for ALL peak periods)\n")

    # Run analysis
    all_results, period_flows = run_tod_analysis(
        flow_file, distance_file, P_HUBS_LIST)

    # Print results
    display_results_summary(all_results)

    # Visualisations
    print('\n' + '=' * 60)
    print('  GENERATING VISUALISATIONS')
    print('=' * 60)
    annual_flow_df = pd.read_csv(flow_file, index_col=0)
    plot_parameter_overview()
    plot_viability_threshold_impact()
    plot_fare_multiplier_impact()
    plot_flow_distribution(period_flows, annual_flow_df)
    plot_viable_routes(all_results, P_HUBS_LIST)
    plot_cost_comparison(all_results, P_HUBS_LIST)
    plot_evtol_demand(all_results, P_HUBS_LIST)
    plot_mode_share_heatmap(all_results, P_HUBS_LIST)
    plot_hub_stability_heatmap(all_results, P_HUBS_LIST)
    plot_network_maps(all_results, shapefile_path, P_HUBS_LIST)
    plot_summary_dashboard(all_results, P_HUBS_LIST, period_flows, annual_flow_df)
    plot_tod_trip_profile(all_results, P_HUBS_LIST)

    # Export CSV
    print('\n' + '=' * 60)
    print('  EXPORTING RESULTS')
    print('=' * 60)
    summary_df = export_results_to_csv(all_results)
    print('\n  Summary preview (key columns):')
    print(summary_df[['p_hubs', 'period_key', 'ground_speed_mph', 'eta_t',
                       'viable_routes', 'evtol_mode_share_pct',
                       'daily_cost_usd', 'selected_hubs']].to_string(index=False))

    n_runs = len(P_HUBS_LIST) * len(PERIOD_ORDER)
    print(f'\n{"="*72}')
    print(f'  COMPLETE — {n_runs} MILP runs  '
          f'({len(P_HUBS_LIST)} hub configs × {len(PERIOD_ORDER)} periods)')
    print(f'  Output files:')
    print(f'    tod_parameter_overview.png   — speed, corrected η_t, fare multipliers (3 panels)')
    print(f'    tod_viability_factor.png     — ceiling factor vs baseline per period')
    print(f'    tod_fare_multipliers.png     — old vs new fare multipliers + trip cost table')
    print(f'    tod_flow_distribution.png    — annual flow split')
    print(f'    tod_viable_routes.png        — OD pairs qualifying per period')
    print(f'    tod_cost_comparison.png      — unit-price costs: network $/trip, pax $/trip, driving vs eVTOL')
    print(f'    tod_evtol_trip_profile.png   — Figure-3-style TOD profile: eVTOL % of daily volume by hour')
    print(f'    tod_evtol_demand.png         — mode share per period')
    print(f'    tod_mode_share_heatmap.png   — heatmap: P(eVTOL) across all combos')
    print(f'    hub_stability_heatmap.png    — which hubs are robust vs period-sensitive')
    for p in P_HUBS_LIST:
        for pk in PERIOD_ORDER:
            print(f'    network_map_p{p}_{pk}.png')
    for p in P_HUBS_LIST:
        print(f'    summary_dashboard_p{p}.png    — 6-panel insights dashboard')
    print(f'    tod_results_summary.csv      — full numeric results')
    print(f'{"="*72}')


if __name__ == '__main__':
    main()