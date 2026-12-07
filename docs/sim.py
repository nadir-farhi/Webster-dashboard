"""
Traffic simulation of a signal plan with HighwayEnv (gymnasium / highway-env).

Uses the 4-way junction geometry and the IDM vehicles of highway-env's
``intersection-v0`` (one lane per direction, right-hand traffic), without an ego
vehicle. Signal control is added on top of highway-env:

* a fixed-time controller built from the Webster (or a fixed) plan;
* a virtual stop line on every approach whose stage is red. Vehicles pass during the
  real green and the yellow (effective green = real green + yellow);
  a vehicle already within 3 m of the line when red starts is committed and clears;
* priorities inside a stage: right turns have priority over the other movements of the
  stage and never wait; a left-turner (permitted left turn) waits at the line while
  opposing straight or right-turning traffic is less than 3 s from the line or crossing;
  a left-turner still waiting at the line when red starts clears during the integral red;
* dedicated left-turn lanes: when an approach has one, left-turners queue in their own
  lane and do not block straight and right-turning vehicles (drawn side by side);
* the stop line is STOP_BACK metres before the junction, with a crosswalk in between;
  pedestrians simulated by ``peds.simulate_pedestrians`` (``peds=`` argument of ``simulate``)
  are drawn in the animation, and turning vehicles yield to them: a vehicle turning into an
  arm stops at the end of its path in the box while a pedestrian is on the exit-lane side of
  that arm's crosswalk.

highway-env's own priority rules (``RegulatedRoad``) are replaced by these rules
because they were designed for an unsignalised junction and they gridlock under
signal control. Vehicles follow their leader on their own route only; vehicles of
the same stage do not physically collide in the box.

Demand: each movement (lane group) gets Poisson arrivals on a representative lane, either
with the same load as in the Webster calculation (rate = y_e x simulated saturation flow,
default) or with rate Q_e / (number of lanes of the movement); turning shares come from
the equivalent flows of the movement's directions.

highway-env node codes: corner 0 = South, 1 = West, 2 = North, 3 = East.
"""
from __future__ import annotations

import math
import sys
import types
from collections import defaultdict

if sys.platform == "emscripten" and "_multiprocessing" not in sys.modules:
    # Pyodide (browser) has no _multiprocessing; gymnasium imports it for its vector envs,
    # which are not used here. A stub lets `import gymnasium` succeed.
    _mp = types.ModuleType("_multiprocessing")

    class _SemLock:
        SEM_VALUE_MAX = 2 ** 31 - 1

        def __init__(self, *args, **kwargs):
            raise OSError("semaphores are not available in the browser")

    _mp.SemLock = _SemLock
    _mp.sem_unlink = lambda name: None
    _mp.flags = {}
    sys.modules["_multiprocessing"] = _mp

import gymnasium as gym
import highway_env  # noqa: F401  (registers the environments)
import numpy as np
from highway_env.road.road import Road
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.objects import Obstacle

from webster import APPROACHES, STAGE_OF

CORNER = {"S": 0, "W": 1, "N": 2, "E": 3}
OPPOSITE = {"E": "W", "W": "E", "N": "S", "S": "N"}
TURN_OFFSET = {"right": -1, "left": 1, "straight": 2}
STOP_BACK = 5.0     # stop line this far before the end of the approach lane; the crosswalk lies in between
LAMP_COLORS = {"green": (40, 180, 70), "yellow": (240, 190, 20), "red": (220, 40, 40)}


class SignalVehicle(IDMVehicle):
    """highway-env IDM vehicle that never reverses (speed clipped at 0)."""
    DISTANCE_WANTED = 2.0 + IDMVehicle.LENGTH   # 2 m bumper-to-bumper at standstill
    TIME_WANTED = 1.0
    COMFORT_ACC_MAX = 3.0
    COMFORT_ACC_MIN = -4.0

    def step(self, dt: float) -> None:
        acc = self.action.get("acceleration", 0.0) if self.action else 0.0
        if self.speed + acc * dt < 0.0:
            self.action["acceleration"] = -self.speed / dt
        super().step(dt)
        if self.speed < 0.0:
            self.speed = 0.0


class SignalController:
    """Fixed-time controller: stage 1 real green from t = 0, yellow, integral red, stage 2, ..."""

    def __init__(self, plan: dict, offset: float = 0.0):
        self.C = plan["C"]
        self.timeline = plan["timeline"]
        self.offset = offset

    def state(self, t: float) -> dict:
        tc = (t + self.offset) % self.C
        st = {1: "red", 2: "red"}
        for seg in self.timeline:
            if seg["start"] <= tc < seg["end"] and seg["stage"] in (1, 2):
                st[seg["stage"]] = seg["phase"]
        return st


class SignalisedRoad(Road):
    """highway-env Road with route-based car following, stop lines and permitted left turns."""

    def setup_signals(self, in_lane_index: dict):
        self.in_lane_index = in_lane_index                      # approach -> lane index
        self.approach_of_lane = {li[:2]: k for k, li in in_lane_index.items()}
        self.red = {k: False for k in in_lane_index}
        self.left_blocked = {k: False for k in in_lane_index}
        self.dedicated = {k: False for k in in_lane_index}
        self.committed = set()
        self.ped_block = {}                                    # corner -> pedestrians on the exit side of its crosswalk
        self.yield_ob = {}                                     # box lane -> obstacle at its end (before the crosswalk)
        self.line = {}
        for k, li in in_lane_index.items():
            lane = self.network.get_lane(li)
            ob = Obstacle(self, lane.position(lane.length - STOP_BACK - 0.5, 0), heading=lane.heading_at(lane.length))
            ob.LENGTH, ob.WIDTH, ob.collidable = 1.0, 0.5, False
            self.line[k] = ob
        self._by_lane = defaultdict(list)

    def index_vehicles(self):
        self._by_lane = defaultdict(list)
        for v in self.vehicles:
            self._by_lane[v.lane_index[:2]].append(v)

    @staticmethod
    def next_edge(vehicle, li):
        for r in getattr(vehicle, "route", None) or []:
            if r[0] == li[1]:
                return r[:2]
        return None

    def act(self):
        self.index_vehicles()
        super().act()

    def neighbour_vehicles(self, vehicle, lane_index=None):
        li = lane_index or vehicle.lane_index
        if not li:
            return None, None
        lane = self.network.get_lane(li)
        s = lane.local_coordinates(vehicle.position)[0]
        best, bs = None, math.inf
        k = self.approach_of_lane.get(li[:2])
        own_lane_only = k is not None and self.dedicated[k]
        for v in self._by_lane.get(li[:2], ()):
            if v is vehicle or (own_lane_only and getattr(v, "mid", None) != getattr(vehicle, "mid", None)):
                continue
            sv = lane.local_coordinates(v.position)[0]
            if s <= sv < bs:
                best, bs = v, sv
        nxt = self.next_edge(vehicle, li)
        if nxt is not None and best is None:
            nlane = self.network.get_lane((nxt[0], nxt[1], 0))
            for v in self._by_lane.get(nxt, ()):
                sv = lane.length + nlane.local_coordinates(v.position)[0]
                if s <= sv < bs:
                    best, bs = v, sv
        if k is not None and vehicle not in self.committed and s < lane.length - STOP_BACK - 0.5:
            stop = self.red[k]
            if not stop and self.left_blocked[k] and nxt is not None:
                stop = int(nxt[1][2:]) == (CORNER[k] + 1) % 4      # this vehicle turns left
            if stop and lane.length - STOP_BACK - 0.5 < bs:
                best = self.line[k]
        if li[0].startswith("ir") and self.ped_block:
            # turning vehicle inside the box: yield to pedestrians crossing the arm it is turning into
            c, tgt = int(li[0][2:]), int(li[1][2:])
            if tgt != (c + 2) % 4 and self.ped_block.get(tgt):
                end = lane.length - 0.5
                committed = s > end - 2.0 and vehicle.speed > 3.0      # too close to stop safely
                if s < end and not committed and end < bs:
                    ob = self.yield_ob.get(li[:2])
                    if ob is None:
                        ob = Obstacle(self, lane.position(end, 0), heading=lane.heading_at(end))
                        ob.LENGTH, ob.WIDTH, ob.collidable = 1.0, 0.5, False
                        self.yield_ob[li[:2]] = ob
                    best = ob
        return best, None


def make_env(seed: int = 0):
    env = gym.make(
        "intersection-v0",
        config={
            "controlled_vehicles": 1,      # needed by gym's reset only; removed just after
            "initial_vehicle_count": 2,
            "spawn_probability": 0.0,
            "duration": 10 ** 6,
            "simulation_frequency": 10,
            "policy_frequency": 1,
        },
    )
    env.reset(seed=seed)
    u = env.unwrapped
    reg = u.road
    road = SignalisedRoad(network=reg.network, np_random=reg.np_random, record_history=False)
    u.road = road
    u.controlled_vehicles = []
    return env


def simulate(plan: dict, loads: dict, apps: dict, duration: float = 600.0, seed: int = 0,
             warmup: float = 60.0, record_every: float = 0.5, record_from: float = 0.0,
             record_seconds: float = 120.0, speed_limit: float = 13.0, sim_sat_flow: float | None = None,
             progress=None, peds=None):
    """Run the simulation. Returns (frames, stats).

    If ``sim_sat_flow`` (veh/h of green on the simulated lane) is given, each approach
    receives the arrival rate y_e x sim_sat_flow, so that its load y_e = Q_e / S_e is the
    same as in the Webster calculation (the simulated lane discharges at sim_sat_flow, not
    at S_e). Otherwise the rate is Q_e / (number of lanes of the movement)."""
    rng = np.random.default_rng(seed)
    env = make_env(seed)
    u = env.unwrapped
    road: SignalisedRoad = u.road
    for lane in road.network.lanes_list():
        lane.speed_limit = speed_limit
    vtype = SignalVehicle

    in_index = {k: (f"o{CORNER[k]}", f"ir{CORNER[k]}", 0) for k in APPROACHES}
    in_lane = {k: road.network.get_lane(li) for k, li in in_index.items()}
    road.setup_signals(in_index)

    # pedestrians (from peds.simulate_pedestrians): turning vehicles yield to those on the exit
    # side of the crosswalk they cross (exit lanes + one lane of margin)
    ped_arr = {}
    if peds:
        for k in APPROACHES:
            P = [p for p in peds["peds"] if p["arm"] == k]
            if not P:
                continue
            a = apps[k]
            n = int(a.lanes) + (1 if a.left_lane else 0) + int(a.exit_lanes)
            ped_arr[CORNER[k]] = (np.array([p["t_start"] for p in P]), np.array([p["t_end"] for p in P]),
                                  np.array([p["side"] for p in P]), min(1.0, (int(a.exit_lanes) + 1) / n))

    ctrl = SignalController(plan)
    dt = 1.0 / u.config["simulation_frequency"]
    steps = int(round((warmup + duration) / dt))

    mids = list(loads["movements"])
    lam, shares, app_of = {}, {}, {}
    for mid, m in loads["movements"].items():
        k = m.get("approach", mid.split("-")[0])
        app_of[mid] = k
        if len(m.get("dirs", [])) < 3:
            road.dedicated[k] = True
        if sim_sat_flow:
            lam[mid] = m["Q"] / m["S"] * sim_sat_flow / 3600.0
        else:
            lam[mid] = m["Q"] / max(1, m.get("lanes", 1)) / 3600.0
        by = m["Q_by_dir"]
        tot = sum(by.values()) or 1.0
        shares[mid] = [by["left"] / tot, by["straight"] / tot, by["right"] / tot]

    pending = {mid: 0 for mid in mids}             # arrivals not yet on the road (spill-back)
    info = {}                                       # vehicle -> (movement, t_arrival, counted, direction)
    arrival_times = {mid: [] for mid in mids}       # FIFO arrival times of pending vehicles
    stats = {"t": [], "queue": {mid: [] for mid in mids}, "state": {1: [], 2: []},
             "delays": {mid: [] for mid in mids}, "served": {mid: 0 for mid in mids},
             "arrived": {mid: 0 for mid in mids}, "duration": duration, "approach_of": app_of,
             "dedicated": dict(road.dedicated)}
    frames = []
    exit_len = 30.0
    free_time = {}
    next_rec = record_from
    prev_red = {k: False for k in APPROACHES}

    for i in range(steps):
        t = i * dt
        st = ctrl.state(t)
        for c, (ts, te, side, fe) in ped_arr.items():
            on = (ts <= t) & (te > t)
            if on.any():
                f = (t - ts[on]) / (te[on] - ts[on])
                pos = np.where(side[on] == 0, f, 1.0 - f)     # 0 = kerb on the exit-lane side
                road.ped_block[c] = bool((pos <= fe).any())
            else:
                road.ped_block[c] = False
        # --- signals
        for k in APPROACHES:
            red = st[STAGE_OF[k]] == "red"
            if red and not prev_red[k]:
                lane = in_lane[k]
                head = None
                for v in road.vehicles:
                    if v.lane_index[:2] != in_index[k][:2]:
                        continue
                    if road.dedicated[k] and not getattr(v, "mid", "").endswith("-L"):
                        sv = lane.local_coordinates(v.position)[0]
                        if sv > lane.length - STOP_BACK - 3.0:
                            road.committed.add(v)
                        continue
                    sv = lane.local_coordinates(v.position)[0]
                    if sv > lane.length - STOP_BACK - 3.0:
                        road.committed.add(v)            # too close to stop
                    elif sv > lane.length - STOP_BACK - 12.0 and (head is None or sv > head[0]):
                        head = (sv, v)
                if head is not None:                     # left-turner waiting at the line: "sneaker"
                    nxt = road.next_edge(head[1], in_index[k])
                    if nxt is not None and int(nxt[1][2:]) == (CORNER[k] + 1) % 4 and head[1].speed < 2.0:
                        road.committed.add(head[1])
            road.red[k] = red
            prev_red[k] = red
        # --- permitted left turns
        road.index_vehicles()
        for k in APPROACHES:
            o = OPPOSITE[k]
            co = CORNER[o]
            blocked = False
            lane_o = in_lane[o]
            if not road.red[o]:
                for v in road._by_lane.get(in_index[o][:2], ()):
                    s = lane_o.local_coordinates(v.position)[0]
                    nxt = road.next_edge(v, in_index[o])
                    turns_left = nxt is not None and int(nxt[1][2:]) == (co + 1) % 4
                    if not turns_left and v.speed > 1.0 and lane_o.length - s < max(8.0, 3.0 * v.speed):
                        blocked = True
                        break
            if not blocked:
                for (a, b), vs in road._by_lane.items():
                    if a == f"ir{co}" and int(b[2:]) != (co + 1) % 4 and vs:
                        blocked = True
                        break
            road.left_blocked[k] = blocked
        # --- arrivals (Poisson) and insertion at the upstream end
        for mid in mids:
            k = app_of[mid]
            n = rng.poisson(lam[mid] * dt)
            if n:
                pending[mid] += n
                arrival_times[mid].extend([t] * n)
                if t >= warmup:
                    stats["arrived"][mid] += n
            if pending[mid] > 0:
                lane = in_lane[k]
                ahead = [(lane.local_coordinates(v.position)[0], v.speed) for v in road._by_lane.get(in_index[k][:2], ())
                         if not road.dedicated[k] or v.mid == mid]
                lead = min(ahead) if ahead else (math.inf, speed_limit)
                gap = lead[0] - 2.0
                if gap > 7.5:
                    d = rng.choice(["left", "straight", "right"], p=shares[mid])
                    v0 = speed_limit * 0.9 if gap > 40.0 else min(speed_limit * 0.9, lead[1], max(0.0, (gap - 7.0) / 1.0))
                    veh = vtype.make_on_lane(road, in_index[k], longitudinal=2.0, speed=v0)
                    veh.plan_route_to(f"o{(CORNER[k] + TURN_OFFSET[d]) % 4}")
                    veh.randomize_behavior()
                    veh.target_speed = speed_limit
                    veh.collidable = False
                    veh.mid = mid
                    road.vehicles.append(veh)
                    road._by_lane[in_index[k][:2]].append(veh)
                    t_arr = arrival_times[mid].pop(0)
                    info[veh] = (mid, t_arr, t_arr >= warmup, d)
                    pending[mid] -= 1
        # --- dynamics
        road.act()
        road.step(dt)
        # --- vehicles leaving the junction
        keep = []
        for v in road.vehicles:
            li = v.lane_index
            if li[0].startswith("il") and li[1].startswith("o") and v.lane.local_coordinates(v.position)[0] >= exit_len:
                mid, t0, counted, d = info.pop(v, (None, 0.0, False, None))
                road.committed.discard(v)
                if mid and t >= warmup:
                    stats["served"][mid] += 1
                if mid and counted:
                    k = app_of[mid]
                    ft = free_time.setdefault((k, d), _free_time(road, k, d, speed_limit, exit_len))
                    stats["delays"][mid].append(max(0.0, t - t0 - ft))
                continue
            keep.append(v)
        road.vehicles = keep
        # --- statistics every second
        if i % int(round(1 / dt)) == 0 and t >= warmup:
            stats["t"].append(t - warmup)
            for mid in mids:
                k = app_of[mid]
                q = sum(1 for v in road._by_lane.get(in_index[k][:2], ()) if v.speed < 2.0 and v.mid == mid) + pending[mid]
                stats["queue"][mid].append(q)
            for s in (1, 2):
                stats["state"][s].append(st[s])
        if progress and i % 200 == 0:
            progress(min(1.0, (t + dt) / (warmup + duration)))
        # --- frames
        if record_seconds > 0 and t >= warmup + next_rec - 1e-9 and t < warmup + record_from + record_seconds:
            frames.append(_frame(env, st, in_lane, t - warmup, pending, info, peds, t))
            next_rec += record_every
    env.close()
    return frames, stats


def _free_time(road, k, d, v, exit_len):
    c = CORNER[k]
    L = road.network.get_lane((f"o{c}", f"ir{c}", 0)).length
    tgt = (c + TURN_OFFSET[d]) % 4
    J = road.network.get_lane((f"ir{c}", f"il{tgt}", 0)).length
    return (L - 2.0 + J + exit_len) / v


APPROACH_COLORS = {"E": (42, 111, 219), "W": (120, 170, 240), "N": (224, 123, 0), "S": (245, 180, 90)}
IMG, SCALE = 600, 3.6        # picture size [px] and scale [px/m]


def _pix(x, y):
    return (IMG / 2 + x * SCALE, IMG / 2 + y * SCALE)


def _sr_offset(road, v):
    """Lateral drawing offset of straight/right vehicles on an approach with a dedicated left lane.

    The dedicated left lane is drawn on the simulated lane; straight and right-turning
    vehicles are drawn one lane to their right, on a straight lane up to the junction,
    and they rejoin their path gradually inside the junction box."""
    mid = getattr(v, "mid", "")
    k = mid.split("-")[0] if mid else None
    if k not in road.dedicated or not road.dedicated[k] or mid.endswith("-L"):
        return 0.0
    li = v.lane_index
    w = v.lane.width_at(0)
    if li[0].startswith("o"):                                  # approach lane: full offset
        return w
    if li[0].startswith("ir"):                                 # inside the box: taper to 0
        s = v.lane.local_coordinates(v.position)[0]
        return w * max(0.0, 1.0 - s / v.lane.length)
    return 0.0


def _road_edges(road, k):
    """Lateral limits (w.r.t. the approach lane centre) of the whole road of arm k: exit lane on the
    left of the entering vehicles, the simulated lane, and the extra drawn lane if any."""
    w = road.network.get_lane(road.in_lane_index[k]).width_at(0)
    return -1.5 * w, 0.5 * w + (w if road.dedicated[k] else 0.0)


def _background(road):
    """Road surface drawn once with PIL (no pygame window needed, works in the browser too)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (IMG, IMG), (214, 222, 206))
    dr = ImageDraw.Draw(im)
    grey = (105, 105, 105)
    for lane in road.network.lanes_list():
        pts = [_pix(*lane.position(s, 0)) for s in np.linspace(0, lane.length, max(2, int(lane.length / 2)))]
        dr.line(pts, fill=grey, width=int(lane.width_at(0) * SCALE) + 2, joint="curve")
    box = []                                           # junction box: hull of the road edges of the 4 arms
    for k, li in road.in_lane_index.items():
        lane = road.network.get_lane(li)
        box += [lane.position(lane.length, y) for y in _road_edges(road, k)]
    cx, cy = np.mean([p[0] for p in box]), np.mean([p[1] for p in box])
    box.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    dr.polygon([_pix(*p) for p in box], fill=grey)
    for k, li in road.in_lane_index.items():          # extra lane of approaches with a left-turn lane
        if not road.dedicated[k]:
            continue
        lane = road.network.get_lane(li)
        w = lane.width_at(0)
        a, b = _pix(*lane.position(0, w)), _pix(*lane.position(lane.length, w))
        dr.line([a, b], fill=grey, width=int(w * SCALE) + 2)
        c = CORNER[k]
        for d in ("straight", "right"):                # straight / right paths through the box
            bl = road.network.get_lane((f"ir{c}", f"il{(c + TURN_OFFSET[d]) % 4}", 0))
            pts = [_pix(*bl.position(x, w * (1 - x / bl.length))) for x in np.linspace(0, bl.length, 30)]
            dr.line(pts, fill=grey, width=int(w * SCALE) + 2, joint="curve")
        # lane separation and "L" marking on the left-turn lane, up to the stop line
        dr.line([_pix(*lane.position(lane.length - 45, w / 2)), _pix(*lane.position(lane.length - STOP_BACK, w / 2))],
                fill=(235, 235, 235), width=1)
        dr.text(_pix(*lane.position(lane.length - 16, -1.0)), "L", fill=(255, 255, 255))
    for k, li in road.in_lane_index.items():          # crosswalks (zebra) between stop line and junction
        lane = road.network.get_lane(li)
        lo, hi = _road_edges(road, k)
        for y in np.arange(lo + 0.4, hi - 0.2, 1.0):
            p = [lane.position(lane.length - STOP_BACK + 1.0, y), lane.position(lane.length - 0.5, y),
                 lane.position(lane.length - 0.5, y + 0.5), lane.position(lane.length - STOP_BACK + 1.0, y + 0.5)]
            dr.polygon([_pix(*q) for q in p], fill=(235, 235, 235))
    for k, (x, y) in {"East": (95, -12), "West": (-108, 9), "North": (8, -100), "South": (-24, 96)}.items():
        dr.text(_pix(x, y), k, fill=(40, 40, 40))
    return im


PED_COLORS = {"walk": (40, 180, 70), "clear": (240, 190, 20), "stop": (220, 40, 40)}


def _draw_pedestrians(dr, road, peds, t_abs):
    """Pedestrians on the crosswalks (walking) and at the kerbs (waiting), and pedestrian signals.

    The crossing is drawn to time scale: a pedestrian who needs L/v seconds to cross the real
    road (whole width L) takes that long to cross the drawn road."""
    from peds import ped_signal
    if not peds:
        return
    win = peds["windows"]
    for k, li in road.in_lane_index.items():
        lane = road.network.get_lane(li)
        lo, hi = _road_edges(road, k)
        sig = ped_signal(win[k], t_abs)
        for j, y in enumerate((lo - 1.2, hi + 1.2)):          # pedestrian signals on both kerbs
            x, yy = _pix(*lane.position(lane.length - STOP_BACK - 0.8, y + (-1.0 if j == 0 else 1.0)))
            dr.rectangle([x - 3, yy - 3, x + 3, yy + 3], fill=PED_COLORS[sig], outline=(20, 20, 20))
    nwait = defaultdict(int)
    for p in peds["peds"]:
        if p["t_arr"] > t_abs or p["t_end"] <= t_abs:
            continue
        k = p["arm"]
        lane = road.network.get_lane(road.in_lane_index[k])
        lo, hi = _road_edges(road, k)
        y0, y1 = (lo - 0.8, hi + 0.8) if p["side"] == 0 else (hi + 0.8, lo - 0.8)
        if t_abs < p["t_start"]:                              # waiting at the kerb
            n = nwait[(k, p["side"])]
            nwait[(k, p["side"])] += 1
            col, row = n % 4, n // 4
            y = y0 + (-row * 0.9 if p["side"] == 0 else row * 0.9)
            xs = lane.length - STOP_BACK + 1.2 + col * 0.9
            fill = (150, 30, 150)
        else:                                                 # walking
            f = (t_abs - p["t_start"]) / max(1e-6, p["t_end"] - p["t_start"])
            y = y0 + f * (y1 - y0)
            xs = lane.length - STOP_BACK + 1.6 + (1.6 if p["side"] else 0.0)
            fill = (110, 20, 160)
        x, yy = _pix(*lane.position(xs, y))
        dr.ellipse([x - 2.5, yy - 2.5, x + 2.5, yy + 2.5], fill=fill, outline=(255, 255, 255))


def _frame(env, st, in_lane, t, pending, info=None, peds=None, t_abs=0.0):
    from PIL import ImageDraw
    u = env.unwrapped
    road = u.road
    if getattr(road, "_bg", None) is None:
        road._bg = _background(road)
    im = road._bg.copy()
    dr = ImageDraw.Draw(im)
    for k, lane in in_lane.items():                       # stop lines
        w = lane.width_at(0)
        s = lane.length - STOP_BACK
        a = _pix(*lane.position(s, -w / 2))
        b = _pix(*lane.position(s, w / 2 + (w if road.dedicated[k] else 0.0)))
        dr.line([a, b], fill=(255, 255, 255), width=2)
    for v in road.vehicles:
        c, sn = math.cos(v.heading), math.sin(v.heading)
        hl, hw = v.LENGTH / 2, v.WIDTH / 2
        off = _sr_offset(road, v)
        px, py = v.position[0] - off * sn, v.position[1] + off * c
        corners = [(px + dx * c - dy * sn, py + dx * sn + dy * c)
                   for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]
        k = getattr(v, "mid", "E").split("-")[0]
        dr.polygon([_pix(*p) for p in corners], fill=APPROACH_COLORS.get(k, (60, 60, 60)), outline=(30, 30, 30))
    _draw_pedestrians(dr, road, peds, t_abs)
    img = np.asarray(im).copy()
    for k, lane in in_lane.items():                       # vehicle signals, on the verge before the stop line
        w = lane.width_at(0)
        x, y = _pix(*lane.position(lane.length - STOP_BACK - 4.0, _road_edges(road, k)[1] + 3.5))
        _disc(img, int(x), int(y), 7, LAMP_COLORS[st[STAGE_OF[k]]])
    waiting = "  ".join(f"{k}+{n}" for k, n in pending.items() if n)
    _label(img, f"t = {t:6.1f} s   stage 1 (E-W): {st[1]:<6}  stage 2 (N-S): {st[2]:<6}"
                + (f"   upstream: {waiting}" if waiting else ""))
    return img


def _disc(img, cx, cy, r, col):
    h, w = img.shape[:2]
    y0, y1, x0, x1 = max(0, cy - r - 2), min(h, cy + r + 3), max(0, cx - r - 2), min(w, cx + r + 3)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    d = (xx - cx) ** 2 + (yy - cy) ** 2
    sub = img[y0:y1, x0:x1]
    sub[d <= (r + 2) ** 2] = (20, 20, 20)
    sub[d <= r ** 2] = col


def _label(img, text):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, img.shape[1], 18], fill=(255, 255, 255))
    dr.text((6, 3), text, fill=(0, 0, 0))
    img[:] = np.asarray(im)


def frames_to_gif(frames, fps: float = 8.0) -> bytes:
    """Encode frames as an animated GIF with Pillow (no ffmpeg needed)."""
    import io
    from PIL import Image
    ims = [Image.fromarray(f).convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    buf = io.BytesIO()
    ims[0].save(buf, format="GIF", save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
    return buf.getvalue()


def summarise(stats: dict) -> dict:
    duration = stats["duration"]
    out = {}
    for mid in stats["served"]:
        d = stats["delays"][mid]
        q = stats["queue"][mid]
        out[mid] = {"arrived (veh/h, per lane)": stats["arrived"][mid] * 3600.0 / duration,
                    "served (veh/h, per lane)": stats["served"][mid] * 3600.0 / duration,
                    "mean delay (s)": float(np.mean(d)) if d else math.nan,
                    "mean queue (veh)": float(np.mean(q)) if q else math.nan,
                    "max queue (veh)": int(np.max(q)) if q else 0}
    return out


def measure_saturation_flow(seed: int = 0, speed_limit: float = 13.0, cycles: int = 4, green: float = 40.0) -> float:
    """Saturation flow (veh/h of green) of a straight-ahead approach in the simulator:
    a permanently queued approach is released for `green` seconds every 2 x `green` seconds."""
    C = 2 * green
    plan = {"C": C, "timeline": [{"stage": 1, "phase": "green", "start": 0, "end": green}]}
    ld = {"movements": {k: {"approach": k, "dirs": ["left", "straight", "right"], "lanes": 1,
                            "Q": (3600.0 if k == "E" else 0.0), "S": 1800.0,
                            "Q_by_dir": {"left": 0, "straight": 1, "right": 0}} for k in APPROACHES}}

    class A:
        lanes = 1
    _, st = simulate(plan, ld, {k: A for k in APPROACHES}, duration=cycles * C, warmup=C,
                     record_seconds=0, speed_limit=speed_limit, seed=seed)
    return st["served"]["E"] * 3600.0 / (cycles * green)
