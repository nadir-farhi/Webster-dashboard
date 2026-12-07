"""
Webster method for a two-stage signalised junction (4 approaches: E, W, N, S) - v2.

Steps:
  1. stage definition (E, W -> stage 1 ; N, S -> stage 2)
  2. loads of the movements (lane groups), of the stages and of the junction; total lost time
  3. saturation test (Y >= 1), Webster cycle C0 = (1.5 T + 5) / (1 - Y), clipped to [Cmin, Cmax]
  4. useful and real green times
  5. traffic-light diagram
  6. pedestrian check and, if needed, the pedestrian correction of the plan
     (re-split at C max when the corrected cycle exceeds it and this is feasible)

Movements: a movement is a lane group, i.e. the turning flows that use the same lanes.
Without a dedicated left-turn lane, the left, straight and right flows of an approach share
its lanes and form one movement. With a dedicated left-turn lane, the approach has two
movements: the left turn (1 lane) and straight + right (the other entering lanes).

Notation: Q (flow), S (saturation flow), y (load), Y_s (stage load), Y (junction load),
TP_s (stage lost time), r_s (integral red), J_s (yellow), T (total lost time),
V'_s (useful green), V_s (real green), R_s (red shown to vehicles), theta.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

APPROACHES = ["E", "W", "N", "S"]
APPROACH_NAMES = {"E": "East", "W": "West", "N": "North", "S": "South"}
STAGE_OF = {"E": 1, "W": 1, "N": 2, "S": 2}
DIRECTIONS = ["left", "straight", "right"]
VEHICLE_TYPES = ["cars", "heavy", "buses", "bicycles"]


@dataclass
class Params:
    # saturation flows (pcu/h) by number of lanes of the approach
    sat_by_lanes: dict = field(default_factory=lambda: {1: 1800.0, 2: 3200.0, 3: 4800.0})
    bad_weather: bool = False
    weather_factor: float = 0.9
    # equivalence coefficients
    coef_type: dict = field(default_factory=lambda: {"cars": 1.0, "heavy": 2.0, "buses": 2.0, "bicycles": 0.3})
    coef_dir: dict = field(default_factory=lambda: {"left": 1.7, "straight": 1.0, "right": 1.1})
    # timings per stage (index 1 and 2)
    start_loss: dict = field(default_factory=lambda: {1: 2.0, 2: 2.0})   # lost at start of real green
    end_loss: dict = field(default_factory=lambda: {1: 2.0, 2: 2.0})     # lost at end of yellow
    yellow: dict = field(default_factory=lambda: {1: 3.0, 2: 3.0})       # J_s
    all_red: dict = field(default_factory=lambda: {1: 2.0, 2: 2.0})      # r_s (integral red after stage s)
    c_min: float = 40.0
    c_max: float = 90.0
    # pedestrians
    theta_min: float = 6.0
    ped_speed: float = 1.0       # m/s
    lane_width: float = 3.0      # m per lane


@dataclass
class Approach:
    name: str
    lanes: int = 1                       # entering lanes for straight + right (and left if shared)
    left_lane: bool = False              # dedicated left-turn lane (one extra entering lane)
    exit_lanes: int = 1                  # lanes leaving the junction on this arm
    # flows[direction][vehicle_type] in veh/h
    flows: dict = field(default_factory=dict)


def default_approaches() -> dict:
    """Illustrative data set."""
    def f(l, s, r):
        # l, s, r : (cars, heavy, buses, bicycles)
        return {
            "left": dict(zip(VEHICLE_TYPES, l)),
            "straight": dict(zip(VEHICLE_TYPES, s)),
            "right": dict(zip(VEHICLE_TYPES, r)),
        }
    return {
        "E": Approach("E", lanes=2, exit_lanes=2, flows=f((120, 5, 0, 10), (650, 40, 12, 40), (110, 5, 0, 15))),
        "W": Approach("W", lanes=2, exit_lanes=2, flows=f((100, 5, 0, 10), (580, 35, 12, 30), (130, 5, 0, 15))),
        "N": Approach("N", lanes=1, exit_lanes=1, flows=f((60, 2, 0, 5), (300, 15, 6, 20), (70, 3, 0, 10))),
        "S": Approach("S", lanes=1, exit_lanes=1, flows=f((80, 3, 0, 5), (330, 15, 6, 20), (60, 2, 0, 10))),
    }


# ----------------------------------------------------------------------------- step 2
def movement_groups(app: Approach) -> list:
    """Lane groups of an approach: [(movement id, label, directions, number of lanes)]."""
    k = app.name
    if app.left_lane:
        return [(f"{k}-L", "left (dedicated lane)", ["left"], 1),
                (f"{k}-SR", "straight + right", ["straight", "right"], int(app.lanes))]
    return [(k, "left + straight + right (shared lanes)", list(DIRECTIONS), int(app.lanes))]


def saturation_flow(n_lanes: int, p: Params) -> float:
    s = p.sat_by_lanes[int(n_lanes)]
    return s * (p.weather_factor if p.bad_weather else 1.0)


def loads(apps: dict, p: Params) -> dict:
    """Equivalent flows (vehicle type coefficient x turning coefficient, composed) and loads
    of every movement; stage loads Y_s = max of the movement loads; junction load Y."""
    mv = {}
    for k in APPROACHES:
        app = apps[k]
        for mid, label, dirs, n in movement_groups(app):
            by_dir = {d: (sum(app.flows.get(d, {}).get(t, 0.0) * p.coef_type[t] for t in VEHICLE_TYPES)
                          * p.coef_dir[d] if d in dirs else 0.0) for d in DIRECTIONS}
            raw = sum(app.flows.get(d, {}).get(t, 0.0) for d in dirs for t in VEHICLE_TYPES)
            q = sum(by_dir.values())
            S = saturation_flow(n, p)
            mv[mid] = {"approach": k, "label": label, "dirs": dirs, "lanes": n, "stage": STAGE_OF[k],
                       "Q": q, "Q_by_dir": by_dir, "raw_veh": raw, "S": S, "y": q / S if S > 0 else math.inf}
    Ys = {s: max(m["y"] for m in mv.values() if m["stage"] == s) for s in (1, 2)}
    crit = {s: max((mid for mid, m in mv.items() if m["stage"] == s), key=lambda mid: mv[mid]["y"]) for s in (1, 2)}
    return {"movements": mv, "Ys": Ys, "critical": crit, "Y": Ys[1] + Ys[2]}


def lost_times(p: Params) -> dict:
    TP = {s: p.start_loss[s] + p.end_loss[s] for s in (1, 2)}
    T = TP[1] + TP[2] + p.all_red[1] + p.all_red[2]
    return {"TP": TP, "T": T}


# ----------------------------------------------------------------------------- steps 4-5
def plan_from_useful_greens(Vu: dict, p: Params, TP: dict, T: float) -> dict:
    """Build a full plan from useful greens V'_s: C = V'_1 + V'_2 + T, V_s = V'_s + TP_s - J_s."""
    C = Vu[1] + Vu[2] + T
    V = {s: Vu[s] + TP[s] - p.yellow[s] for s in (1, 2)}
    return _complete_plan(C, V, Vu, p, TP)


def plan_from_real_greens(V: dict, p: Params, TP: dict) -> dict:
    """Fixed plan: the user gives real greens V_s; C = sum(V_s + J_s + r_s)."""
    C = sum(V[s] + p.yellow[s] + p.all_red[s] for s in (1, 2))
    Vu = {s: V[s] + p.yellow[s] - TP[s] for s in (1, 2)}
    return _complete_plan(C, V, Vu, p, TP)


def _complete_plan(C, V, Vu, p, TP):
    G_eff = {s: V[s] + p.yellow[s] for s in (1, 2)}          # effective green = real green + yellow
    R_real = {s: C - V[s] - p.yellow[s] for s in (1, 2)}     # red shown to vehicles (incl. integral reds)
    R_useful = {s: C - Vu[s] for s in (1, 2)}                # useful red = C - useful green
    # timeline (stage 1 starts at t=0)
    t = 0.0
    timeline = []
    for s in (1, 2):
        timeline.append({"stage": s, "phase": "green", "start": t, "end": t + V[s]}); t += V[s]
        timeline.append({"stage": s, "phase": "yellow", "start": t, "end": t + p.yellow[s]}); t += p.yellow[s]
        timeline.append({"stage": 0, "phase": "all-red", "start": t, "end": t + p.all_red[s], "after": s}); t += p.all_red[s]
    return {"C": C, "V": V, "Vu": Vu, "G_eff": G_eff, "R_real": R_real, "R_useful": R_useful,
            "timeline": timeline, "green_start": {1: 0.0, 2: V[1] + p.yellow[1] + p.all_red[1]}}


def indicators(plan: dict, ld: dict, p: Params, T: float) -> dict:
    C = plan["C"]
    out = {}
    for mid, m in ld["movements"].items():
        g = plan["Vu"][m["stage"]]                       # useful green
        cap = m["S"] * g / C if C > 0 else 0.0
        out[mid] = {"capacity": cap, "sat": m["Q"] / cap if cap > 0 else math.inf}
    Y = ld["Y"]
    junction_sat = Y * C / (C - T) if C > T else math.inf
    return {"movements": out, "Sat": junction_sat}


# ----------------------------------------------------------------------------- step 6
def pedestrian_times(apps: dict, p: Params) -> dict:
    th = {}
    for k in APPROACHES:
        a = apps[k]
        n = int(a.lanes) + (1 if a.left_lane else 0) + int(a.exit_lanes)   # whole road
        L = n * p.lane_width
        walk = L / p.ped_speed
        th[k] = {"lanes": n, "L": L, "walk": walk, "theta": max(p.theta_min, walk)}
    # pedestrians crossing arm e walk while the stage of e is red
    th_stage = {s: max(th[k]["theta"] for k in APPROACHES if STAGE_OF[k] == s) for s in (1, 2)}
    return {"arms": th, "stage": th_stage}


def pedestrian_check(plan: dict, th_stage: dict) -> dict:
    ok = {s: plan["R_real"][s] >= th_stage[s] - 1e-9 for s in (1, 2)}
    return {"ok": ok, "all_ok": all(ok.values())}


def pedestrian_correction(plan: dict, p: Params, TP: dict, T: float, th_stage: dict) -> dict:
    """Pedestrian correction: raise the red of a violating stage e1 to theta_e1, recompute the
    useful green of the other stage, rescale e1's useful green to keep the proportion, then do
    the same for e2 if still needed. Returns the new plan and a log of the sub-steps."""
    Vu0 = dict(plan["Vu"])
    Vu = dict(plan["Vu"])
    r_sum = p.all_red[1] + p.all_red[2]
    log = []

    def red(Vu_, s):  # real red of stage s from useful greens: R_s = C - V_s - J_s = V'_o + TP_o + r1 + r2
        o = 3 - s
        return Vu_[o] + TP[o] + r_sum

    first = 1 if red(Vu, 1) < th_stage[1] - 1e-9 else 2
    for e1 in (first, 3 - first):
        e2 = 3 - e1
        R = red(Vu, e1)
        if R < th_stage[e1] - 1e-9:
            Vu_e2 = th_stage[e1] - r_sum - TP[e2]
            Vu_e1 = (Vu_e2 / Vu0[e2]) * Vu0[e1]
            log.append({"stage": e1, "R_before": R, "theta": th_stage[e1],
                        "formula": f"V'*_{e2} = R*_{e1} - (r1 + r2) - TP_{e2} = {th_stage[e1]:.2f} - {r_sum:.2f} - {TP[e2]:.2f} = {Vu_e2:.2f} s ; "
                                   f"V'*_{e1} = (V'*_{e2} / V'_{e2}) V'_{e1} = ({Vu_e2:.2f} / {Vu0[e2]:.2f}) x {Vu0[e1]:.2f} = {Vu_e1:.2f} s"})
            Vu[e2], Vu[e1] = Vu_e2, Vu_e1
        else:
            log.append({"stage": e1, "R_before": R, "theta": th_stage[e1], "formula": "satisfied, no change"})
    new_plan = plan_from_useful_greens(Vu, p, TP, T)
    return {"plan": new_plan, "log": log}


def cap_corrected_plan(plan: dict, p: Params, TP: dict, T: float, th_stage: dict, ld: dict) -> dict:
    """C* = c_max while keeping R_s >= theta_s. Scaling the useful greens proportionally down
    to c_max always breaks the constraint that was tight in C*, so the split is changed:
    start from the Webster split at c_max (V'_s proportional to Y_s) and raise any stage
    whose opposite red is too short to the minimum needed, taking the time from the other.
    Feasible iff c_max >= theta_1 + theta_2 - (r1 + r2)."""
    r_sum = p.all_red[1] + p.all_red[2]
    C = p.c_max
    Vtot = C - T
    # minimum useful green of stage s so that the red of the other stage o is long enough:
    # R_o = V'_s + TP_s + r1 + r2 >= theta_o
    vmin = {s: max(0.0, th_stage[3 - s] - r_sum - TP[s]) for s in (1, 2)}
    c_needed = th_stage[1] + th_stage[2] - r_sum
    out = {"C_needed": c_needed, "vmin": vmin, "C": C}
    if vmin[1] + vmin[2] > Vtot + 1e-9:
        out["feasible"] = False
        return out
    Y = ld["Y"]
    Vu = {s: Vtot * ld["Ys"][s] / Y for s in (1, 2)}
    for s in (1, 2):
        if Vu[s] < vmin[s]:
            Vu[s] = vmin[s]
            Vu[3 - s] = Vtot - vmin[s]
    out["feasible"] = True
    out["plan"] = plan_from_useful_greens(Vu, p, TP, T)
    return out


# ----------------------------------------------------------------------------- full algorithm
def optimise(apps: dict, p: Params, apply_pedestrians: bool = True) -> dict:
    res = {"mode": "optimise"}
    ld = loads(apps, p)
    lt = lost_times(p)
    res.update(loads=ld, lost=lt)
    Y, T = ld["Y"], lt["T"]
    res["saturated"] = Y >= 1.0
    if res["saturated"]:
        return res
    C0 = (1.5 * T + 5.0) / (1.0 - Y)
    C = min(max(C0, p.c_min), p.c_max)
    Vtot = C - T
    Vu = {s: Vtot * ld["Ys"][s] / Y for s in (1, 2)}
    plan = plan_from_useful_greens(Vu, p, lt["TP"], T)
    res.update(C0=C0, C=C, V_avail=Vtot, plan=plan, ind=indicators(plan, ld, p, T))
    ped = pedestrian_times(apps, p)
    chk = pedestrian_check(plan, ped["stage"])
    res.update(ped=ped, ped_check=chk)
    # R_1 + R_2 = C + r1 + r2 for any plan, so both pedestrian constraints can hold only if
    # C >= theta_1 + theta_2 - (r1 + r2).
    res["C_ped_min"] = ped["stage"][1] + ped["stage"][2] - p.all_red[1] - p.all_red[2]
    if apply_pedestrians and not chk["all_ok"]:
        corr = pedestrian_correction(plan, p, lt["TP"], T, ped["stage"])
        newp = corr["plan"]
        res.update(ped_plan_prop=newp, ped_log=corr["log"])
        if newp["C"] > p.c_max + 1e-9:
            cap = cap_corrected_plan(plan, p, lt["TP"], T, ped["stage"], ld)
            res["cap"] = cap
            if cap["feasible"]:
                newp = cap["plan"]
        res.update(ped_plan=newp, ped_ind=indicators(newp, ld, p, T),
                   ped_check_after=pedestrian_check(newp, ped["stage"]))
    res["final_plan"] = res.get("ped_plan", plan)
    res["final_ind"] = res.get("ped_ind", res["ind"])
    return res


def evaluate_fixed(apps: dict, p: Params, V_real: dict) -> dict:
    ld = loads(apps, p)
    lt = lost_times(p)
    plan = plan_from_real_greens(V_real, p, lt["TP"])
    ped = pedestrian_times(apps, p)
    return {"mode": "fixed", "loads": ld, "lost": lt, "saturated": ld["Y"] >= 1.0, "plan": plan,
            "ind": indicators(plan, ld, p, lt["T"]), "ped": ped,
            "ped_check": pedestrian_check(plan, ped["stage"]),
            "final_plan": plan, "final_ind": indicators(plan, ld, p, lt["T"])}


# ----------------------------------------------------------------------------- extra indicator
def webster_delay(C: float, g_useful: float, q_pcu_h: float, s_pcu_h: float) -> float:
    """Webster's average delay per vehicle (s), classical 3-term formula. Extra indicator."""
    q = q_pcu_h / 3600.0
    s = s_pcu_h / 3600.0
    lam = g_useful / C
    x = q / (lam * s) if lam * s > 0 else math.inf
    if x >= 1 or q <= 0:
        return math.inf if q > 0 else 0.0
    d1 = C * (1 - lam) ** 2 / (2 * (1 - lam * x))
    d2 = x ** 2 / (2 * q * (1 - x))
    d3 = 0.65 * (C / q ** 2) ** (1 / 3) * x ** (2 + 5 * lam)
    return d1 + d2 - d3


def mean_delay_for_cycle(C: float, ld: dict, T: float) -> float:
    Y = ld["Y"]
    if C <= T:
        return math.inf
    tot = num = 0.0
    for m in ld["movements"].values():
        g = (C - T) * ld["Ys"][m["stage"]] / Y
        d = webster_delay(C, g, m["Q"], m["S"])
        tot += d * m["Q"]; num += m["Q"]
    return tot / num if num else 0.0
