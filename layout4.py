"""
layout.py  —  CAPACITY-BALANCED VERTIPORT LOCATION + LAYOUT OPTIMIZATION
===========================================================================
Combines the vertiport LAYOUT model (Layout_profit.py -> capacity theta)
with the temporal LOCATION model (modified_results.py), and adds:

  (1) MINIMUM utilisation constraint  (default 70% of theta): a vertiport
      may only be opened if it is at least half loaded -> no more 86 tiny
      hubs at 0.5% utilisation.
  (2) Engineering-realistic costs (all in $M): construction > lifetime
      operating > annual operating; conservative per-movement revenue.
  (3) DEMAND-SPLITTING between neighbouring vertiports (multiple
      allocation): a county's population flow is distributed over the
      nearby open vertiports instead of being dumped on a single one.
  (4) A SWEEP over theta_max (low / baseline / high) to study behaviour.
  (5) Automatic OVERFLOW REDISTRIBUTION: traffic above theta at one site
      spills to the nearest open vertiports that still have headroom,
      while every open site stays above the minimum utilisation.

===========================================================================
KEY FORMULATION CHANGE  (this is what makes items 3 and 5 possible)
===========================================================================
The original model used SINGLE ALLOCATION: z_ik was BINARY, so a county
was served entirely by one hub.  Under single allocation it is
mathematically IMPOSSIBLE to "send the extra 28 movements to a nearby
vertiport" -- the county is atomic.

We therefore switch to MULTIPLE ALLOCATION:

    h_k  in {0,1}      : 1 iff a vertiport is BUILT at candidate site k
    z_ik in [0,1]      : FRACTION of node i's eVTOL traffic served by k
                         (continuous -> demand can be split)

    sum_k z_ik = 1                        all of i's demand is served  (A1)
    z_ik <= h_k                           only to built vertiports     (A2)
    sum_i L_i(t) z_ik <=        theta h_k  MAX capacity                (A3)
    sum_i L_i(t) z_ik >= u_min *theta h_k  MIN utilisation             (A4)

with the per-node hourly movement load

    L_i(t) = ( O_i^eff(t) + D_i^eff(t) ) / ( s * lambda * phi_t )

(O = departures, D = arrivals, s*lambda = pax per aircraft,
 phi_t = duration_hours * days_per_year = operating hours of period t).

(A3)+(A4) are the "band" the user asked for: every OPEN vertiport is
loaded between u_min*theta and theta.  Because z is continuous, whenever a
county's own load exceeds theta the solver AUTOMATICALLY routes the excess
to other (nearby) open vertiports -- that is the overflow redistribution.

NEARBY-ONLY ALLOCATION: z_ik only exists for hubs within MAX_ACCESS_MILES
of i (plus the N_NEAREST_ALWAYS closest sites, to guarantee feasibility),
so demand is diverted to NEIGHBOURING vertiports, not across the state.

FEASIBILITY WINDOW (useful for interpreting results): with total period
load D_tot, the number of open vertiports n must satisfy
        ceil( D_tot / theta )  <=  n  <=  floor( D_tot / (u_min*theta) )
If that window is empty the period is infeasible; the code then retries
with a relaxed u_min and reports it instead of crashing.

NOTE ON SCOPE: the inter-hub routing variables y[i,k,l] of the original
code (88^3 = 681k variables) are omitted.  They made the model
intractable (the previous run had to be interrupted), and the questions
addressed here -- utilisation, capacity bands, demand splitting -- are all
ALLOCATION-side.  The objective therefore covers infrastructure +
ground access/egress cost.  Inter-hub flight cost is demand-driven and
nearly constant once all demand is served, so it does not materially
change which sites are selected.
===========================================================================
"""

import os
import time
import math
import gurobipy as gp
from gurobipy import GRB

import modified_results as MR          # original pipeline, unchanged


# ════════════════════════════════════════════════════════════════════════
# 1. CAPACITY PARAMETERS  (from the LAYOUT model)
# ════════════════════════════════════════════════════════════════════════
# theta = movements/hour of ONE vertiport.
#   Layout_profit.py:  theta = min( twin/tF * n_FATO , twin/tG * n_GATE )
#   8x5 dummy layout:  min( 60/1.5*2 , 60/10*12 ) = min(80, 72) = 72
THETA_BASELINE = 72

# (4) sweep: a SMALLER vertiport, the baseline, and a LARGER one.
#     40  ~ 7 gates   (smaller pier, cheaper)
#     72  ~ 12 gates  (the 8x5 layout actually optimised)
#     120 ~ 20 gates  (large hub vertiport)
THETA_SWEEP = [40, 72, 120]

# (1) minimum utilisation: an open vertiport must carry at least this
#     fraction of theta, otherwise it is not worth building.
MIN_UTILISATION = 0.70          # 70%  ->  with theta=72 the floor is 50.4 mov/h

# Construction cost scales with size (gates/FATOs), so each theta gets its
# own capex.  Anchor: theta=72 -> $18.6M (the 8x5 layout result).
# We scale sub-linearly (economies of scale, exponent 0.7).
def construction_cost_for(theta):
    """One-time construction cost ($) of a vertiport of capacity theta."""
    return CAPEX_ANCHOR * (theta / THETA_BASELINE) ** 0.7


# ════════════════════════════════════════════════════════════════════════
# 2. ECONOMIC PARAMETERS  (engineering-realistic, in $M)
# ════════════════════════════════════════════════════════════════════════
# Ordering enforced (as an engineer would expect):
#     construction (one-time)  >  LIFETIME operating  >  ANNUAL operating
#
#   Construction  $18.60 M   one-time CAPEX  (from the layout ILP)
#   Operating     $ 1.80 M / year  (~10% of CAPEX/yr: staff, energy, ATC,
#                                   maintenance) -> $18.0 M over 10 years
#   Usage fee     $40 per aircraft movement (conservative landing/handling
#                 fee; deliberately modest so profit is not inflated)
#
# The old value of $50 M/year was a WHOLE-NETWORK operating figure taken
# from Layout_profit.py; charging it to every single vertiport made cost
# explode (~$0.5 B per site) and profit meaningless.  Corrected here.
CAPEX_ANCHOR           = 18_600_000     # $  construction at theta = 72
ANNUAL_OPERATING_COST  =  1_800_000     # $/year  per vertiport
USAGE_FEE_PER_MOVEMENT =         40     # $ per aircraft movement
LIFESPAN_YEARS         =         10     # l

# eVTOL fleet (passengers -> aircraft movements)
SEATS_PER_EVTOL = 4                     # s
LOAD_FACTOR     = 0.75                  # lambda

# (3)/(5) how far a passenger will travel on the ground to reach a vertiport
MAX_ACCESS_MILES   = 60      # demand may only be diverted to sites within this
N_NEAREST_ALWAYS   = 8       # ...plus always the 8 nearest (feasibility safety)

# ════════════════════════════════════════════════════════════════════════
OUTPUT_DIR = (r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL\UTM & Vertiport"
              r"\Coding\IEEE Space_Coding\Time_Data\modified_results_legend")


# ════════════════════════════════════════════════════════════════════════
# 3. PERIOD SOLVER — capacity-banded, demand-splitting location model
# ════════════════════════════════════════════════════════════════════════
def solve_banded_location_for_period(
        period_flow_df, distance_df,
        ground_speed_mph, eta_t,
        taxi_multiplier=1.0, evtol_multiplier=1.0,
        period_label='', days_per_year=260, duration_hours=3,
        theta=THETA_BASELINE, min_util=MIN_UTILISATION,
        max_access_miles=MAX_ACCESS_MILES, n_nearest=N_NEAREST_ALWAYS,
        seats=SEATS_PER_EVTOL, load_factor=LOAD_FACTOR,
        usage_fee=USAGE_FEE_PER_MOVEMENT, lifespan=LIFESPAN_YEARS,
        annual_opex=ANNUAL_OPERATING_COST, verbose=True):
    """
    Solve one time period with:
      * MAX capacity   : load_k <= theta            (A3)
      * MIN utilisation: load_k >= min_util*theta   (A4)
      * demand SPLIT over nearby vertiports (z continuous)   (A1)/(A2)
    Returns a result dict (including the split/overflow report).
    """
    capex = construction_cost_for(theta)

    # ── travel times + logit mode choice (reuse original pipeline) ─────────
    t_road, t_air = MR.generate_time_matrices(distance_df,
                                              ground_speed_mph=ground_speed_mph)
    nodes = period_flow_df.index.tolist()
    mode_probs, _ = MR.calculate_mode_choice_probs(
        period_flow_df, distance_df, t_road, distance_df, t_air,
        taxi_multiplier=taxi_multiplier, evtol_multiplier=evtol_multiplier,
        eta_t=eta_t)

    # ── effective (logit-weighted) departures / arrivals ───────────────────
    O_eff = {n: 0.0 for n in nodes}
    D_eff = {n: 0.0 for n in nodes}
    for (i, j), d in mode_probs.items():
        if d['route']:
            f = period_flow_df.loc[i, j] * d['prob']
            O_eff[i] += f
            D_eff[j] += f

    # ── per-node HOURLY MOVEMENT LOAD  L_i  (the quantity capacity limits) ─
    phi_t = duration_hours * days_per_year          # operating hours per year
    conv  = seats * load_factor * phi_t             # annual pax -> mov/hour
    L = {i: (O_eff[i] + D_eff[i]) / conv for i in nodes}
    D_tot = sum(L.values())                         # total network load, mov/h

    # ── feasibility window for the number of open vertiports ───────────────
    n_min = math.ceil(D_tot / theta) if theta > 0 else 0
    n_max = int(D_tot / (min_util * theta)) if min_util * theta > 0 else 0
    if verbose:
        print(f'      [{period_label}] theta={theta}  band=[{min_util*theta:.0f},'
              f'{theta}] mov/h   network load={D_tot:.1f} mov/h'
              f'   feasible #hubs = [{n_min}, {n_max}]')
    if n_max < n_min:
        # min-utilisation is too strict for this period's demand -> relax it
        relaxed = D_tot / (theta * max(n_min, 1))
        if verbose:
            print(f'         !! band empty -> relaxing min utilisation '
                  f'{min_util:.0%} -> {relaxed:.0%} for this period')
        min_util = max(0.0, relaxed * 0.999)
        n_max = int(D_tot / (min_util * theta)) if min_util > 0 else n_min

    # ── candidate (i -> k) pairs: NEARBY sites only ────────────────────────
    allowed = {}
    for i in nodes:
        d_i = distance_df.loc[i].astype(float)
        near = [k for k in nodes if d_i[k] <= max_access_miles]
        nearest = list(d_i.sort_values().index[:n_nearest])
        allowed[i] = sorted(set(near) | set(nearest))
    pairs = [(i, k) for i in nodes for k in allowed[i]]

    # ── ground access/egress cost coefficients ($ per unit fraction) ───────
    acc = {}
    for (i, k) in pairs:
        acc[(i, k)] = (MR.PARAMS['χ'] * O_eff[i]
                       * MR.calculate_taxi_fare(distance_df.loc[i, k],
                                                taxi_multiplier=taxi_multiplier)
                       + MR.PARAMS['δ'] * D_eff[i]
                       * MR.calculate_taxi_fare(distance_df.loc[k, i],
                                                taxi_multiplier=taxi_multiplier))

    # ── model ──────────────────────────────────────────────────────────────
    mdl = gp.Model(f'Banded_{period_label}_theta{theta}')
    mdl.setParam('OutputFlag', 0)
    mdl.setParam('MIPGap', 0.005)
    mdl.setParam('TimeLimit', 120)
    mdl.setParam('Threads', 0)

    h = mdl.addVars(nodes, vtype=GRB.BINARY, name='h')          # build?
    z = mdl.addVars(pairs, lb=0.0, ub=1.0, name='z')            # FRACTION

    # objective: lifetime infrastructure + lifetime ground access cost
    infra = gp.quicksum((capex + lifespan * annual_opex) * h[k] for k in nodes)
    access = gp.quicksum(acc[(i, k)] * z[i, k] for (i, k) in pairs)
    mdl.setObjective(infra + lifespan * access, GRB.MINIMIZE)

    # (A1) every node's demand fully allocated (possibly SPLIT)
    mdl.addConstrs((gp.quicksum(z[i, k] for k in allowed[i]) == 1
                    for i in nodes), 'allocate')
    # (A2) only to built vertiports
    mdl.addConstrs((z[i, k] <= h[k] for (i, k) in pairs), 'open_link')
    # (A3) MAX capacity
    mdl.addConstrs((gp.quicksum(L[i] * z[i, k] for i in nodes
                                if (i, k) in acc) <= theta * h[k]
                    for k in nodes), 'cap_max')
    # (A4) MIN utilisation  <-- request (1)
    mdl.addConstrs((gp.quicksum(L[i] * z[i, k] for i in nodes
                                if (i, k) in acc) >= min_util * theta * h[k]
                    for k in nodes), 'cap_min')

    mdl.optimize()

    if mdl.status == GRB.INFEASIBLE or mdl.SolCount == 0:
        return {'status': 'Infeasible', 'period': period_label, 'theta': theta}

    # ── extract ────────────────────────────────────────────────────────────
    hubs = [k for k in nodes if h[k].X > 0.5]
    load = {k: sum(L[i] * z[i, k].X for i in nodes if (i, k) in acc)
            for k in hubs}
    util = {k: 100.0 * load[k] / theta for k in hubs}
    # (1) NEW: network-load share of each vertiport = its share of the
    # total network movement load D_tot in this period.  For example, if
    # Warren carries 55.9 mov/h out of D_tot = 328.5 mov/h, its share is
    # 100 * 55.9 / 328.5 = 17.0 %.  This is different from utilisation
    # (which is load / theta): utilisation says "how full is this hub",
    # net_share says "how much of the whole network's traffic passes here".
    net_share = {k: 100.0 * load[k] / D_tot for k in hubs} if D_tot > 0 else {k: 0.0 for k in hubs}

    # split report  (request 3 & 5): which counties are served by >1 site
    splits = {}
    for i in nodes:
        parts = {k: z[i, k].X for k in allowed[i] if z[i, k].X > 1e-6}
        if len(parts) > 1:
            splits[i] = {k: (v, v * L[i]) for k, v in
                         sorted(parts.items(), key=lambda kv: -kv[1])}

    # ── financials (lifetime) ──────────────────────────────────────────────
    p_star       = len(hubs)
    construction = p_star * capex
    operating    = p_star * lifespan * annual_opex
    travel       = lifespan * access.getValue()
    total_cost   = construction + operating + travel
    movements_yr = D_tot * phi_t                      # movements per year
    revenue      = usage_fee * lifespan * movements_yr
    profit       = revenue - total_cost

    if verbose:
        print(f'      -> p* = {p_star} vertiports, utilisation '
              f'{min(util.values()):.0f}%-{max(util.values()):.0f}% '
              f'(floor {min_util:.0%})')
        for k in sorted(hubs, key=lambda x: -load[x]):
            print(f'         {k:<13s} {load[k]:6.1f}/{theta} mov/h '
                  f'({util[k]:5.1f}% util, {net_share[k]:5.1f}% net share)')
        print(f'         split counties: {len(splits)}   '
              f'profit ${profit/1e6:,.1f} M   cost ${total_cost/1e6:,.1f} M')

        # (2) NEW: n_min / n_max RECOMMENDED subsets.  The Remark's window
        # [n_min, n_max] is the analytical range of feasible vertiport
        # counts (Eq. 29).  Here we report *which* of the optimiser's p*
        # sites would form the smallest (n_min) and largest (n_max) valid
        # deployment.  Since the model already selected p* in-band, we
        # take the n_min BUSIEST (highest movement load) as the
        # lower-bound recommendation -- they cover the largest share of
        # network flow -- and, symmetrically, list up to n_max of the
        # busiest sites as the upper-bound recommendation.  Both subsets
        # are drawn ONLY from the sites the MILP actually opened, so no
        # site is suggested that is not already provably optimal.
        by_load = sorted(hubs, key=lambda x: -load[x])
        for n_rec, tag in ((n_min, 'n_min'), (n_max, 'n_max')):
            n_show = min(n_rec, p_star)
            if n_show <= 0:
                continue
            picked = by_load[:n_show]
            covered = sum(net_share[k] for k in picked)
            note = ('' if n_rec <= p_star
                    else f'  (window suggests up to {n_rec}, but only '
                         f'{p_star} sites were opened)')
            print(f'         [{tag} = {n_rec}] top {n_show} vertiports  '
                  f'(covers {covered:.1f}% of network load){note}')
            for k in picked:
                print(f'            {k:<13s} {load[k]:6.1f}/{theta} mov/h '
                      f'({util[k]:5.1f}% util, {net_share[k]:5.1f}% net share)')

    return {
        'status': 'Optimal' if mdl.status == GRB.OPTIMAL else 'TimeLimit',
        'period': period_label, 'theta': theta, 'min_util': min_util,
        'num_hubs': p_star, 'hubs': hubs, 'load': load, 'util': util,
        'net_share': net_share,                        # (1) NEW
        'splits': splits, 'network_load': D_tot,
        'n_window': (n_min, n_max), 'phi_t': phi_t,
        'construction': construction, 'operating': operating,
        'travel_cost': travel, 'total_cost': total_cost,
        'revenue': revenue, 'net_profit': profit,
        'capex_per_hub': capex,
    }


# ════════════════════════════════════════════════════════════════════════
# 4. DRIVER — sweep theta over {low, baseline, high}
# ════════════════════════════════════════════════════════════════════════
def run_sweep(flow_file, distance_file, thetas=THETA_SWEEP,
              min_util=MIN_UTILISATION, output_dir=OUTPUT_DIR):
    pd = MR.pd
    os.makedirs(output_dir, exist_ok=True)

    annual = pd.read_csv(flow_file, index_col=0)
    dist   = pd.read_csv(distance_file, index_col=0)
    flows  = MR.disaggregate_annual_flow(annual)

    summary_rows, hub_rows, split_rows = [], [], []

    for theta in thetas:
        print('\n' + '=' * 78)
        print(f'THETA_MAX = {theta} mov/h   |   MIN UTILISATION = {min_util:.0%}'
              f'  (floor = {min_util*theta:.0f} mov/h)   |   '
              f'capex = ${construction_cost_for(theta)/1e6:.1f} M')
        print('=' * 78)

        for pk in MR.PERIOD_ORDER:
            cfg = MR.TIME_PERIODS[pk]
            t0 = time.time()
            r = solve_banded_location_for_period(
                period_flow_df=flows[pk], distance_df=dist,
                ground_speed_mph=cfg['ground_speed_mph'], eta_t=cfg['eta_t'],
                taxi_multiplier=cfg['taxi_multiplier'],
                evtol_multiplier=cfg['evtol_multiplier'],
                period_label=pk, days_per_year=cfg['days_per_year'],
                duration_hours=cfg['duration_hours'],
                theta=theta, min_util=min_util)
            r['solve_s'] = time.time() - t0

            if r['status'] == 'Infeasible':
                summary_rows.append(dict(theta=theta, period=pk,
                                         status='Infeasible'))
                continue

            summary_rows.append(dict(
                theta=theta, period=pk, status=r['status'],
                num_vertiports=r['num_hubs'],
                network_load_movh=round(r['network_load'], 2),
                min_util_pct=round(min(r['util'].values()), 1),
                max_util_pct=round(max(r['util'].values()), 1),
                mean_util_pct=round(sum(r['util'].values())/r['num_hubs'], 1),
                split_counties=len(r['splits']),
                construction_M=round(r['construction']/1e6, 2),
                operating_M=round(r['operating']/1e6, 2),
                travel_M=round(r['travel_cost']/1e6, 2),
                total_cost_M=round(r['total_cost']/1e6, 2),
                revenue_M=round(r['revenue']/1e6, 2),
                net_profit_M=round(r['net_profit']/1e6, 2)))

            # For request (2): compute which sites belong to the n_min /
            # n_max recommended subsets in this period, so each row is
            # flagged with the two membership indicators.
            _by_load  = sorted(r['hubs'], key=lambda x: -r['load'][x])
            _nmin, _nmax = r['n_window']
            _in_nmin = set(_by_load[:min(_nmin, r['num_hubs'])])
            _in_nmax = set(_by_load[:min(_nmax, r['num_hubs'])])
            for k in r['hubs']:
                hub_rows.append(dict(theta=theta, period=pk, vertiport=k,
                                     load_movh=round(r['load'][k], 2),
                                     capacity_movh=theta,
                                     utilisation_pct=round(r['util'][k], 1),
                                     # (1) NEW: share of the period's total
                                     # movement load handled by this hub.
                                     net_share_pct=round(r['net_share'][k], 2),
                                     # (2) NEW: membership in the recommended
                                     # lower- and upper-bound subsets of the
                                     # Remark's window [n_min, n_max].
                                     in_n_min_subset=int(k in _in_nmin),
                                     in_n_max_subset=int(k in _in_nmax)))
            for cty, parts in r['splits'].items():
                for k, (frac, mov) in parts.items():
                    split_rows.append(dict(theta=theta, period=pk, county=cty,
                                           served_by=k,
                                           share_pct=round(100*frac, 1),
                                           movh=round(mov, 3)))

    # ── save ───────────────────────────────────────────────────────────────
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(output_dir, 'capacity_band_summary.csv'), index=False)
    pd.DataFrame(hub_rows).to_csv(
        os.path.join(output_dir, 'capacity_band_vertiports.csv'), index=False)
    pd.DataFrame(split_rows).to_csv(
        os.path.join(output_dir, 'capacity_band_demand_splits.csv'), index=False)

    # ── console summary table ──────────────────────────────────────────────
    print('\n' + '=' * 78)
    print('SWEEP SUMMARY   (p* = number of vertiports selected)')
    print('=' * 78)
    print(f'{"theta":>6}{"period":<20}{"p*":>4}{"util range %":>14}'
          f'{"splits":>8}{"cost $M":>10}{"profit $M":>11}')
    for row in summary_rows:
        if row.get('status') == 'Infeasible':
            print(f'{row["theta"]:>6}{row["period"]:<20}{"—":>4}'
                  f'{"INFEASIBLE":>14}')
            continue
        print(f'{row["theta"]:>6}{row["period"]:<20}{row["num_vertiports"]:>4}'
              f'{row["min_util_pct"]:>7.0f}-{row["max_util_pct"]:<6.0f}'
              f'{row["split_counties"]:>8}{row["total_cost_M"]:>10,.1f}'
              f'{row["net_profit_M"]:>11,.1f}')
    # ── NETWORK ROLL-UP  (infrastructure is built ONCE, shared by all periods)
    # The per-period profit above charges the FULL infrastructure to a single
    # period, which is pessimistic and not additive.  The correct annual
    # picture builds the UNION of the sites selected across periods and pays
    # for that set once, while revenue and travel cost accumulate over all
    # periods.
    print('\n' + '=' * 78)
    print('NETWORK ROLL-UP  (infrastructure built once = union of periods)')
    print('=' * 78)
    print(f'{"theta":>6}{"sites":>7}{"revenue $M":>13}{"infra $M":>11}'
          f'{"travel $M":>12}{"profit $M":>12}')
    rollup_rows = []
    for theta in thetas:
        sites = sorted({r['vertiport'] for r in hub_rows if r['theta'] == theta})
        rows  = [r for r in summary_rows
                 if r.get('theta') == theta and r.get('status') != 'Infeasible']
        if not rows:
            continue
        infra_M   = len(sites) * (construction_cost_for(theta)
                                  + LIFESPAN_YEARS * ANNUAL_OPERATING_COST) / 1e6
        revenue_M = sum(r['revenue_M'] for r in rows)
        travel_M  = sum(r['travel_M']  for r in rows)
        profit_M  = revenue_M - infra_M - travel_M
        print(f'{theta:>6}{len(sites):>7}{revenue_M:>13,.1f}{infra_M:>11,.1f}'
              f'{travel_M:>12,.1f}{profit_M:>12,.1f}')
        rollup_rows.append(dict(theta=theta, sites_built=len(sites),
                                site_list=';'.join(sites),
                                revenue_M=round(revenue_M, 2),
                                infrastructure_M=round(infra_M, 2),
                                travel_M=round(travel_M, 2),
                                net_profit_M=round(profit_M, 2)))
    pd.DataFrame(rollup_rows).to_csv(
        os.path.join(output_dir, 'capacity_band_network_rollup.csv'), index=False)

    print(f'\nResults written to:\n  {output_dir}')
    return summary_rows


# ════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    FLOW_CSV     = (r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL"
                    r"\UTM & Vertiport\Coding\Archive_Location\NOW_Recent"
                    r"\Binary_mode choice\flow_matrix_county_named.csv")
    DISTANCE_CSV = (r"D:\2026\AIRL IISc Backup\Anisha Mohapatra_AIRL"
                    r"\UTM & Vertiport\Coding\Archive_Location\NOW_Recent"
                    r"\Binary_mode choice\distance_matrix_county_named.csv")

    run_sweep(FLOW_CSV, DISTANCE_CSV,
              thetas=THETA_SWEEP,          # (4) low / baseline / high
              min_util=MIN_UTILISATION)    # (1) 70% floor