"""
Pedestrian simulation of a signal plan (pure Python, no HighwayEnv needed).

Each arm has a crosswalk over the whole road (length L_e, crossing time L_e / v).
Pedestrians crossing arm e may walk while the stage of e is red for vehicles:

* the pedestrian signal shows "walk" from the start of that red for
  G_e = R_s - L_e / v seconds, so that anyone who starts during "walk" has left the
  road before the vehicles of stage s get their green;
* pedestrians arriving outside "walk" wait at the kerb and all start together at the
  start of the next red;
* if R_s < L_e / v (a plan that breaks the pedestrian constraint), there is no "walk"
  time left: waiting pedestrians still start at the start of the red, and they are
  counted as caught on the road when the vehicles get green.

Arrivals are Poisson, split evenly between the two kerbs of each crosswalk.
For random arrivals, the expected mean wait is (C - G_e)^2 / (2 C).
"""
from __future__ import annotations

import numpy as np

from webster import APPROACHES, STAGE_OF


def ped_windows(plan: dict, ped: dict) -> dict:
    """Signal windows per arm: start of the vehicle red in the cycle, red length R,
    crossing time and 'walk' time G."""
    C = plan["C"]
    J = {s: plan["G_eff"][s] - plan["V"][s] for s in (1, 2)}
    out = {}
    for k in APPROACHES:
        s = STAGE_OF[k]
        r0 = (plan["green_start"][s] + plan["V"][s] + J[s]) % C
        R = plan["R_real"][s]
        walk = ped["arms"][k]["walk"]
        out[k] = {"stage": s, "red_start": r0, "R": R, "walk": walk, "L": ped["arms"][k]["L"],
                  "G": max(0.0, R - walk), "C": C}
    return out


def _next_start(t: float, win: dict) -> float:
    """Earliest time >= t at which a pedestrian arriving at t starts crossing."""
    C, r0, G = win["C"], win["red_start"], win["G"]
    n = np.floor((t - r0) / C)
    start = r0 + n * C                    # start of the current (or last) red
    if t <= start + G:                    # inside "walk"
        return t
    return start + C                      # wait for the next red


def simulate_pedestrians(plan: dict, ped: dict, rates: dict, duration: float = 600.0, warmup: float = 60.0,
                         seed: int = 0) -> dict:
    """rates: pedestrians per hour on each crosswalk (both directions together).

    Returns {"peds": [...], "stats": {...}, "windows": {...}}. Each pedestrian is a dict
    with arm, side (0 / 1 = kerb where they start), t_arr, t_start, t_end."""
    rng = np.random.default_rng(seed)
    win = ped_windows(plan, ped)
    T = warmup + duration
    peds = []
    for k in APPROACHES:
        lam = rates.get(k, 0.0) / 3600.0
        if lam <= 0:
            continue
        t = rng.exponential(1 / lam)
        while t < T:
            t0 = _next_start(t, win[k])
            peds.append({"arm": k, "side": int(rng.integers(2)), "t_arr": t, "t_start": t0,
                         "t_end": t0 + win[k]["walk"]})
            t += rng.exponential(1 / lam)
    # statistics after the warm-up
    ts = np.arange(0.0, duration + 1e-9, 1.0)
    stats = {"t": ts.tolist(), "waiting": {}, "crossing": {}, "summary": {}}
    for k in APPROACHES:
        P = [p for p in peds if p["arm"] == k]
        arr = np.array([p["t_arr"] for p in P]) if P else np.zeros(0)
        st = np.array([p["t_start"] for p in P]) if P else np.zeros(0)
        en = np.array([p["t_end"] for p in P]) if P else np.zeros(0)
        tt = ts + warmup
        stats["waiting"][k] = [int(np.sum((arr <= x) & (st > x))) for x in tt]
        stats["crossing"][k] = [int(np.sum((st <= x) & (en > x))) for x in tt]
        m = (arr >= warmup) & (arr < T)
        waits = st[m] - arr[m]
        w = win[k]
        # caught: still on the road when the vehicles of the stage get green (end of the red)
        red_end = w["red_start"] + w["R"]
        caught = 0
        for a, b in zip(st[m], en[m]):
            n = np.floor((a - w["red_start"] + 1e-6) / w["C"])
            if b > red_end + n * w["C"] + 1e-6:
                caught += 1
        C = w["C"]
        stats["summary"][k] = {
            "pedestrians": int(m.sum()),
            "crossing length [m]": w["L"],
            "crossing time [s]": w["walk"],
            "red R [s]": w["R"],
            "walk time G [s]": w["G"],
            "mean wait [s]": float(waits.mean()) if len(waits) else 0.0,
            "max wait [s]": float(waits.max()) if len(waits) else 0.0,
            "expected mean wait [s]": (C - w["G"]) ** 2 / (2 * C),
            "max waiting together": int(max(stats["waiting"][k]) if stats["waiting"][k] else 0),
            "caught at green": caught,
        }
    return {"peds": peds, "stats": stats, "windows": win}


def ped_signal(win: dict, t: float) -> str:
    """'walk', 'clear' (red for vehicles but too late to start) or 'stop'."""
    x = (t - win["red_start"]) % win["C"]
    if x < win["G"]:
        return "walk"
    if x < win["R"]:
        return "clear"
    return "stop"
