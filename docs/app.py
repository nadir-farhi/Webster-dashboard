"""
Dashboard - Traffic Signal Control by the Webster Method (two-stage junction), v2.

Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sys

import streamlit as st

import webster as w

IN_BROWSER = sys.platform == "emscripten"   # running with stlite / Pyodide (GitHub Pages)

st.set_page_config(page_title="Webster signal control", layout="wide")

GREEN, YELLOW, RED, GREY = "#2e9e4f", "#f0b400", "#d0342c", "#9aa0a6"
STAGE_COLORS = {1: "#2a6fdb", 2: "#e07b00"}


# ----------------------------------------------------------------------------- presets
def preset(name: str):
    apps = w.default_approaches()
    p = w.Params()
    if name == "Pedestrian-constrained example":
        # same traffic as the default example, wide roads and slow pedestrians
        apps["N"].exit_lanes = apps["S"].exit_lanes = 8
        apps["E"].exit_lanes = 5
        p.ped_speed = 0.6
    elif name == "Cycle above C max example":
        apps["E"].exit_lanes = 10
        p.c_max = 60.0
    elif name == "Dedicated left-turn lanes (E, W)":
        apps["E"].left_lane = apps["W"].left_lane = True
    elif name == "Saturated example":
        for a in apps.values():
            for d in a.flows:
                for t in a.flows[d]:
                    a.flows[d][t] = round(a.flows[d][t] * 1.5)
    return apps, p


def flows_df(apps):
    rows = []
    for k in w.APPROACHES:
        for d in w.DIRECTIONS:
            rows.append({"approach": k, "direction": d, **{t: apps[k].flows[d][t] for t in w.VEHICLE_TYPES}})
    return pd.DataFrame(rows)


def geometry_df(apps):
    return pd.DataFrame([{"approach": k, "stage": w.STAGE_OF[k], "entering lanes": apps[k].lanes,
                          "dedicated left-turn lane": apps[k].left_lane,
                          "exit lanes": apps[k].exit_lanes} for k in w.APPROACHES])


if "preset" not in st.session_state:
    st.session_state.preset = "Default example"


def load_preset():
    apps, p = preset(st.session_state.preset)
    st.session_state.flows = flows_df(apps)
    st.session_state.geom = geometry_df(apps)
    st.session_state.p0 = p
    st.session_state.pop("sim", None)


if "flows" not in st.session_state:
    load_preset()

# ----------------------------------------------------------------------------- sidebar
sb = st.sidebar
sb.title("Webster signal control")
sb.selectbox("Data set", ["Default example", "Dedicated left-turn lanes (E, W)", "Pedestrian-constrained example",
              "Cycle above C max example", "Saturated example"],
             key="preset", on_change=load_preset)
mode = sb.radio("Mode", key="mode", options=["Optimise the plan (Webster)", "Simulate a fixed plan"],
                help="Optimise: the 6 steps of the Webster method. Fixed: you give the real green times; "
                     "the same indicators are computed for that (not necessarily optimal) plan.")
p0: w.Params = st.session_state.p0
p = copy.deepcopy(p0)

with sb.expander("Saturation flows", expanded=False):
    for n in (1, 2, 3):
        p.sat_by_lanes[n] = st.number_input(f"{n} lane(s) [pcu/h]", 100.0, 10000.0, float(p0.sat_by_lanes[n]), 100.0, key=f"s{n}")
    p.bad_weather = st.checkbox("Bad weather", value=p0.bad_weather)
    p.weather_factor = st.number_input("Bad-weather factor", 0.5, 1.0, p0.weather_factor, 0.01)

with sb.expander("Equivalence coefficients", expanded=False):
    c1, c2 = st.columns(2)
    p.coef_type["heavy"] = c1.number_input("Heavy vehicle", 0.0, 5.0, p0.coef_type["heavy"], 0.1)
    p.coef_type["buses"] = c2.number_input("Bus", 0.0, 5.0, p0.coef_type["buses"], 0.1)
    p.coef_type["bicycles"] = c1.number_input("Bicycle", 0.0, 2.0, p0.coef_type["bicycles"], 0.05)
    p.coef_dir["right"] = c2.number_input("Right turn", 0.5, 3.0, p0.coef_dir["right"], 0.05)
    p.coef_dir["left"] = c1.number_input("Left turn", 0.5, 3.0, p0.coef_dir["left"], 0.05)

with sb.expander("Stage timings", expanded=False):
    for s in (1, 2):
        st.markdown(f"**Stage {s}** ({'E-W' if s == 1 else 'N-S'})")
        c1, c2 = st.columns(2)
        p.start_loss[s] = c1.number_input("Lost at start of green [s]", 0.0, 10.0, p0.start_loss[s], 0.5, key=f"ls{s}")
        p.end_loss[s] = c2.number_input("Lost at end of yellow [s]", 0.0, 10.0, p0.end_loss[s], 0.5, key=f"le{s}")
        p.yellow[s] = c1.number_input("Yellow J [s]", 0.0, 10.0, p0.yellow[s], 0.5, key=f"j{s}")
        p.all_red[s] = c2.number_input("Integral red r [s]", 0.0, 10.0, p0.all_red[s], 0.5, key=f"r{s}")

with sb.expander("Cycle bounds and capacity", expanded=False):
    p.c_min = st.number_input("C min [s]", 10.0, 200.0, p0.c_min, 5.0)
    p.c_max = st.number_input("C max [s]", 20.0, 300.0, p0.c_max, 5.0)
    st.caption("Capacity C_e = S_e · V'_e / C, with the useful green V'_e.")

with sb.expander("Pedestrians", expanded=False):
    p.theta_min = st.number_input("theta_min [s]", 0.0, 60.0, p0.theta_min, 1.0)
    p.ped_speed = st.number_input("Walking speed v [m/s]", 0.3, 2.0, p0.ped_speed, 0.1)
    p.lane_width = st.number_input("Width per lane [m]", 2.0, 5.0, p0.lane_width, 0.25)
    st.caption("θ_e = max(θ_min, L_e / v), L_e = whole road width of arm e.")
    apply_ped = st.checkbox("Apply the pedestrian correction to the plan", value=True)

# ----------------------------------------------------------------------------- inputs
st.title("Traffic Signal Control by the Webster Method")
st.caption("Two-stage junction: stage 1 = East and West approaches (with their turns), "
           "stage 2 = North and South approaches. Flows in vehicles per hour.")

tab_in, tab_steps, tab_charts, tab_sim, tab_rev = st.tabs(
    ["1 · Inputs", "2 · Webster steps", "3 · Charts", "4 · Simulation (HighwayEnv)", "5 · Algorithm"])

with tab_in:
    schema_slot = st.container()          # filled once the tables below have been read
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Measured entering flows [veh/h]")
        flows = st.data_editor(st.session_state.flows, hide_index=True, disabled=["approach", "direction"],
                               width="stretch", key=f"fl_{st.session_state.preset}",
                               column_config={t: st.column_config.NumberColumn(t, min_value=0, step=1)
                                              for t in w.VEHICLE_TYPES})
    with c2:
        st.subheader("Geometry")
        geom = st.data_editor(st.session_state.geom, hide_index=True, disabled=["approach", "stage"],
                              width="stretch", key=f"ge_{st.session_state.preset}",
                              column_config={"entering lanes": st.column_config.NumberColumn(min_value=1, max_value=3, step=1),
                                             "dedicated left-turn lane": st.column_config.CheckboxColumn(),
                                             "exit lanes": st.column_config.NumberColumn(min_value=1, max_value=12, step=1)})
        st.caption("Entering lanes: lanes for straight and right (and left when there is no dedicated lane); "
                   "they set the saturation flow (1, 2 or 3 lanes). A dedicated left-turn lane is one extra "
                   "entering lane with its own saturation flow (1 lane). Pedestrians cross the whole road: "
                   "entering lanes + left-turn lane + exit lanes.")

apps = {}
for k in w.APPROACHES:
    g = geom[geom["approach"] == k].iloc[0]
    fl = {d: {t: float(flows[(flows["approach"] == k) & (flows["direction"] == d)].iloc[0][t]) for t in w.VEHICLE_TYPES}
          for d in w.DIRECTIONS}
    apps[k] = w.Approach(k, lanes=int(g["entering lanes"]), left_lane=bool(g["dedicated left-turn lane"]),
                         exit_lanes=int(g["exit lanes"]), flows=fl)


def junction_schema(apps):
    """Plan view of the junction: lanes per arm, dedicated left-turn lanes, movements by stage."""
    fig = go.Figure()
    W = 1.0                                     # lane width in drawing units
    R = 9.0                                     # arm length
    # (direction of travel when entering, unit vector pointing from the centre to the arm)
    arms = {"E": (1, 0), "W": (-1, 0), "N": (0, 1), "S": (0, -1)}
    half = {}
    for k, (ux, uy) in arms.items():
        a = apps[k]
        nin = a.lanes + (1 if a.left_lane else 0)
        half[k] = (nin, a.exit_lanes)
    hw_v = max(max(half["N"]), max(half["S"])) * W + 0.6     # half-width of the box along x
    hw_h = max(max(half["E"]), max(half["W"])) * W + 0.6     # half-width of the box along y
    box = dict(x0=-hw_v, x1=hw_v, y0=-hw_h, y1=hw_h)
    shapes = [dict(type="rect", **box, fillcolor="#6b6b6b", line_width=0)]
    for k, (ux, uy) in arms.items():
        nin, nout = half[k]
        tot = (nin + nout) * W
        # right-hand traffic: entering lanes are on the right of a driver heading to the centre
        # driver heading = (-ux, -uy); right of it = (-uy, ux)... for E (ux=1): heading west, right = north (+y)
        rx, ry = -uy, ux
        start = hw_v if ux else hw_h
        # road rectangle
        if ux:
            x0, x1 = sorted([ux * start, ux * (start + R)])
            y0, y1 = -tot / 2, tot / 2
            # shift so that the centre line separates in / out lanes
            off = (nin - nout) * W / 2
            y0 += off * ry; y1 += off * ry
        else:
            y0, y1 = sorted([uy * start, uy * (start + R)])
            x0, x1 = -tot / 2, tot / 2
            off = (nin - nout) * W / 2
            x0 += off * rx; x1 += off * rx
        shapes.append(dict(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor="#6b6b6b", line_width=0))
        # lane markings and labels for entering lanes (lane 0 = closest to the centre line)
        col = STAGE_COLORS[w.STAGE_OF[k]]
        a = apps[k]
        for i in range(nin):
            c = (i + 0.5) * W                    # lateral distance from the centre line
            px, py = rx * c, ry * c              # lateral position
            ax0, ay0 = ux * (start + R - 1.2) + px, uy * (start + R - 1.2) + py
            ax1, ay1 = ux * (start + 0.6) + px, uy * (start + 0.6) + py
            is_left = a.left_lane and i == 0
            fig.add_annotation(x=ax1, y=ay1, ax=ax0, ay=ay0, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2,
                               arrowcolor="#ffd54f" if is_left else "white")
            if is_left:
                fig.add_annotation(x=ux * (start + R / 2) + px, y=uy * (start + R / 2) + py, text="L",
                                   showarrow=False, font=dict(color="#ffd54f", size=11))
        for i in range(nout):
            c = (i + 0.5) * W
            px, py = -rx * c, -ry * c
            fig.add_annotation(x=ux * (start + R - 0.6) + px, y=uy * (start + R - 0.6) + py,
                               ax=ux * (start + 1.2) + px, ay=uy * (start + 1.2) + py,
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2,
                               arrowsize=1, arrowwidth=1, arrowcolor="#bdbdbd")
        # arm label
        lab = (f"<b>{w.APPROACH_NAMES[k]}</b> · stage {w.STAGE_OF[k]}<br>{a.lanes} lane(s)"
               + (" + left lane" if a.left_lane else "") + f" in · {a.exit_lanes} out")
        if ux:   # East / West: label above the road, centred on the arm
            fig.add_annotation(x=ux * (start + R / 2), y=max(y0, y1) + 1.0, text=lab, yanchor="bottom",
                               showarrow=False, font=dict(size=11, color=col), align="center")
        else:    # North / South: label beyond the end of the arm
            fig.add_annotation(x=0, y=uy * (start + R + 1.0), text=lab, yanchor="bottom" if uy > 0 else "top",
                               showarrow=False, font=dict(size=11, color=col), align="center")
        # centre line
        if ux:
            shapes.append(dict(type="line", x0=ux * start, x1=ux * (start + R), y0=0, y1=0,
                               line=dict(color="white", width=1.5)))
        else:
            shapes.append(dict(type="line", y0=uy * start, y1=uy * (start + R), x0=0, x1=0,
                               line=dict(color="white", width=1.5)))
    # crosswalks
    for k, (ux, uy) in arms.items():
        nin, nout = half[k]
        start = hw_v if ux else hw_h
        tot = (nin + nout) * W
        off = (nin - nout) * W / 2
        rx, ry = -uy, ux
        for j in range(int(tot / 0.5)):
            c = -tot / 2 + off * (rx if not ux else ry) + j * 0.5
            if ux:
                shapes.append(dict(type="rect", x0=ux * (start + 0.15), x1=ux * (start + 0.55), y0=c + 0.08, y1=c + 0.38,
                                   fillcolor="white", line_width=0))
            else:
                shapes.append(dict(type="rect", y0=uy * (start + 0.15), y1=uy * (start + 0.55), x0=c + 0.08, x1=c + 0.38,
                                   fillcolor="white", line_width=0))
    lim = max(hw_v, hw_h) + R + 5
    fig.update_layout(shapes=shapes, height=430, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor="#e6ecdf",
                      title=dict(text="Junction geometry (stage 1 = blue, stage 2 = orange; yellow = left-turn lane)",
                                 font=dict(size=13)),
                      xaxis=dict(range=[-lim, lim], visible=False, scaleanchor="y"),
                      yaxis=dict(range=[-lim, lim], visible=False), showlegend=False)
    return fig


with schema_slot:
    st.plotly_chart(junction_schema(apps), width="stretch")

if mode.startswith("Optimise"):
    res = w.optimise(apps, p, apply_pedestrians=apply_ped)
else:
    ref = w.optimise(apps, p, apply_pedestrians=False)
    d1 = round(ref["plan"]["V"][1], 0) if not ref["saturated"] else 30.0
    d2 = round(ref["plan"]["V"][2], 0) if not ref["saturated"] else 30.0
    sb.markdown("### Fixed plan")
    V1 = sb.number_input("Real green stage 1 V_1 [s]", 1.0, 200.0, float(d1), 1.0)
    V2 = sb.number_input("Real green stage 2 V_2 [s]", 1.0, 200.0, float(d2), 1.0)
    res = w.evaluate_fixed(apps, p, {1: V1, 2: V2})

ld, lt = res["loads"], res["lost"]


def _sat_color(v):
    if not np.isfinite(v):
        return "background-color: #f4c7c3"
    if v >= 1.0:
        return "background-color: #f4c7c3"
    if v >= 0.9:
        return "background-color: #fce8b2"
    return "background-color: #d9ead3"


def fmt(x, n=2):
    return "∞" if x is None or (isinstance(x, float) and math.isinf(x)) else f"{x:.{n}f}"


def timing_figure(plan, title, th_stage=None):
    fig = go.Figure()
    C = plan["C"]
    for s in (1, 2):
        segs = []
        for seg in plan["timeline"]:
            if seg["stage"] == s:
                segs.append((seg["start"], seg["end"], seg["phase"]))
        green = [x for x in segs if x[2] == "green"][0]
        yel = [x for x in segs if x[2] == "yellow"][0]
        red_parts = [(0, green[0]), (yel[1], C)]
        y = f"Stage {s} ({'E-W' if s == 1 else 'N-S'})"
        for a, b, col, name in [(green[0], green[1], GREEN, "real green"), (yel[0], yel[1], YELLOW, "yellow")] + \
                               [(a, b, RED, "red") for a, b in red_parts if b - a > 1e-9]:
            fig.add_trace(go.Bar(y=[y], x=[b - a], base=[a], orientation="h", marker_color=col, name=name,
                                 showlegend=False, hovertemplate=f"{name}: %{{base:.1f}} → {b:.1f} s (%{{x:.1f}} s)<extra></extra>",
                                 text=f"{b - a:.1f}" if b - a > 2.5 else "", textposition="inside"))
        # lost times (start of green, end of yellow)
        fig.add_trace(go.Bar(y=[y], x=[p.start_loss[s]], base=[green[0]], orientation="h", width=0.25,
                             marker=dict(color="rgba(0,0,0,0.35)"), showlegend=False,
                             hovertemplate="lost time (start)<extra></extra>"))
        fig.add_trace(go.Bar(y=[y], x=[p.end_loss[s]], base=[yel[1] - p.end_loss[s]], orientation="h", width=0.25,
                             marker=dict(color="rgba(0,0,0,0.35)"), showlegend=False,
                             hovertemplate="lost time (end)<extra></extra>"))
    fig.update_layout(barmode="overlay", title=title, height=250, margin=dict(l=10, r=10, t=40, b=30),
                      xaxis=dict(title="time in cycle [s]", range=[0, C], dtick=10), yaxis=dict(autorange="reversed"))
    return fig


# ----------------------------------------------------------------------------- steps
def plan_signature(plan):
    """What the simulation depends on in a plan, rounded, to detect stale results."""
    J = {k: plan["G_eff"][k] - plan["V"][k] for k in (1, 2)}
    r = {seg["after"]: seg["end"] - seg["start"] for seg in plan["timeline"] if seg["stage"] == 0}
    return {"C": round(plan["C"], 2), "V1": round(plan["V"][1], 2), "V2": round(plan["V"][2], 2),
            "J1": round(J[1], 2), "J2": round(J[2], 2), "r1": round(r[1], 2), "r2": round(r[2], 2)}


def mname(mid):
    m = ld["movements"][mid]
    base = w.APPROACH_NAMES[m["approach"]]
    if len(m["dirs"]) == 3:
        return base
    return f"{base} · {'left' if m['dirs'] == ['left'] else 'straight + right'}"


MIDS = list(ld["movements"])

with tab_steps:
    st.subheader("Step 1 · Definition of the stages and movements")
    st.markdown("Stage 1: movements coming from **East** and **West** (straight, right, left).  \n"
                "Stage 2: movements coming from **North** and **South** (straight, right, left).  \n"
                "A movement is a group of turning flows that use the same lanes: without a dedicated left-turn lane, "
                "the left, straight and right flows of an approach form one movement; with a dedicated left-turn lane, "
                "the left turn is a movement of its own.")

    st.subheader("Step 2 · Loads and total lost time")
    rows = []
    for mid in MIDS:
        m = ld["movements"][mid]
        rows.append({"movement": mname(mid), "stage": m["stage"], "lanes": m["lanes"], "raw flow [veh/h]": m["raw_veh"],
                     "Q left [pcu/h]": m["Q_by_dir"]["left"], "Q straight": m["Q_by_dir"]["straight"],
                     "Q right": m["Q_by_dir"]["right"], "Q_e [pcu/h]": m["Q"], "S_e [pcu/h]": m["S"],
                     "load y_e = Q_e/S_e": m["y"],
                     "critical": "★" if ld["critical"][m["stage"]] == mid else ""})
    st.dataframe(pd.DataFrame(rows).style.format(precision=3, subset=["load y_e = Q_e/S_e"])
                 .format(precision=1, subset=["raw flow [veh/h]", "Q left [pcu/h]", "Q straight", "Q right", "Q_e [pcu/h]", "S_e [pcu/h]"]),
                 hide_index=True, width="stretch")
    c = st.columns(5)
    c[0].metric("Y₁ (stage 1)", fmt(ld["Ys"][1], 3))
    c[1].metric("Y₂ (stage 2)", fmt(ld["Ys"][2], 3))
    c[2].metric("Y = Y₁ + Y₂", fmt(ld["Y"], 3))
    c[3].metric("TP₁ / TP₂ [s]", f"{lt['TP'][1]:.1f} / {lt['TP'][2]:.1f}")
    c[4].metric("T = ΣTP + Σr [s]", fmt(lt["T"], 1))
    st.caption("Q_e = Σ over directions and vehicle types of flow × type coefficient × turning coefficient. "
               f"S_e from the number of lanes of the movement{' × ' + str(p.weather_factor) + ' (bad weather)' if p.bad_weather else ''}. "
               "Y_s = maximum load of the movements of stage s.")

    st.subheader("Step 3 · Saturation test and cycle")
    if res["saturated"]:
        st.error(f"Y = {ld['Y']:.3f} ≥ 1: the junction is saturated. STOP (no Webster cycle exists).")
        if mode.startswith("Optimise"):
            st.stop()
    if mode.startswith("Optimise"):
        st.success(f"Y = {ld['Y']:.3f} < 1: the junction is not saturated.")
        c = st.columns(3)
        c[0].metric("C₀ = (1.5T + 5)/(1 − Y)", f"{res['C0']:.1f} s")
        c[1].metric(f"C = clip(C₀, {p.c_min:.0f}, {p.c_max:.0f})", f"{res['C']:.1f} s")
        c[2].metric("V' = C − T (available useful green)", f"{res['V_avail']:.1f} s")
    else:
        st.info(f"Fixed plan: C = V₁ + J₁ + r₁ + V₂ + J₂ + r₂ = {res['plan']['C']:.1f} s")

    st.subheader("Step 4 · Green times")
    plan = res["plan"]
    gt = pd.DataFrame([{"stage": s, "Y_s": ld["Ys"][s], "useful green V'_s": plan["Vu"][s],
                        "lost time TP_s": lt["TP"][s], "yellow J_s": p.yellow[s], "real green V_s = V'_s + TP_s − J_s": plan["V"][s],
                        "effective green V_s + J_s": plan["G_eff"][s], "integral red r_s": p.all_red[s],
                        "red R_s = C − V_s − J_s": plan["R_real"][s]} for s in (1, 2)])
    st.dataframe(gt.style.format(precision=2), hide_index=True, width="stretch")

    st.subheader("Step 5 · Traffic-light diagram")
    st.plotly_chart(timing_figure(plan, f"Plan before pedestrian check · C = {plan['C']:.1f} s"), width="stretch")

    st.subheader("Step 6 · Pedestrians")
    ped = res["ped"]
    pr = pd.DataFrame([{"arm crossed": w.APPROACH_NAMES[k], "stage whose red is used": w.STAGE_OF[k],
                        "lanes (whole road)": ped["arms"][k]["lanes"], "L [m]": ped["arms"][k]["L"],
                        "L / v [s]": ped["arms"][k]["walk"], "θ_e = max(θ_min, L/v) [s]": ped["arms"][k]["theta"]}
                       for k in w.APPROACHES])
    st.dataframe(pr.style.format(precision=2), hide_index=True, width="stretch")
    chk = res["ped_check"]
    cc = st.columns(2)
    for s in (1, 2):
        ok = chk["ok"][s]
        cc[s - 1].metric(f"Stage {s}: R_{s} vs θ_{s}", f"{plan['R_real'][s]:.1f} s vs {ped['stage'][s]:.1f} s",
                         "OK" if ok else "too short", delta_color="normal" if ok else "inverse")
    if chk["all_ok"]:
        st.success("R_e ≥ θ_e for every stage: the plan is safe for pedestrians. STOP.")
    elif mode.startswith("Optimise") and apply_ped:
        st.warning("The plan is not safe for pedestrians: correction of the plan.")
        for l in res["ped_log"]:
            st.markdown(f"- stage {l['stage']}: R = {l['R_before']:.2f} s, θ = {l['theta']:.2f} s → {l['formula']}")
        dp = res["ped_plan_prop"]
        st.markdown(f"New cycle **C\\* = V'\\*₁ + V'\\*₂ + T = {dp['Vu'][1]:.2f} + {dp['Vu'][2]:.2f} + {lt['T']:.2f} = {dp['C']:.2f} s**; "
                    f"real greens V\\*₁ = {dp['V'][1]:.2f} s, V\\*₂ = {dp['V'][2]:.2f} s; "
                    f"reds R\\*₁ = {dp['R_real'][1]:.2f} s, R\\*₂ = {dp['R_real'][2]:.2f} s.")
        np_ = res["ped_plan"]
        if dp["C"] > p.c_max + 1e-9:
            cmin = res["C_ped_min"]
            cap = res["cap"]
            if cap["feasible"]:
                st.info(f"C* = {dp['C']:.1f} s exceeds C max = {p.c_max:.0f} s: the cycle is capped at C max and the useful "
                        f"greens are re-split so that both reds stay long enough. Minimum useful greens: "
                        f"V'₁ ≥ θ₂ − (r₁ + r₂) − TP₁ = {cap['vmin'][1]:.2f} s, V'₂ ≥ θ₁ − (r₁ + r₂) − TP₂ = {cap['vmin'][2]:.2f} s. "
                        f"Starting from the Webster split at C max, a stage below its minimum is raised to it and the other "
                        f"stage gets the remaining time: V'₁ = {np_['Vu'][1]:.2f} s, V'₂ = {np_['Vu'][2]:.2f} s.")
                st.caption("Check the movement saturations below: the re-split can overload a stage.")
            else:
                st.error(f"C* = {dp['C']:.1f} s exceeds C max = {p.c_max:.0f} s, but capping is impossible: both pedestrian "
                         f"constraints need C ≥ θ₁ + θ₂ − (r₁ + r₂) = {cmin:.1f} s > C max. C* = {dp['C']:.1f} s is kept.")
        st.plotly_chart(timing_figure(np_, f"Plan after pedestrian correction · C = {np_['C']:.1f} s"), width="stretch")
    else:
        st.error("The plan is not safe for pedestrians.")

    st.subheader("Capacity and saturation indicators (final plan)")
    fp, fi = res["final_plan"], res["final_ind"]
    ind = pd.DataFrame([{"movement": mname(mid), "stage": ld["movements"][mid]["stage"], "Q_e [pcu/h]": ld["movements"][mid]["Q"],
                         "S_e [pcu/h]": ld["movements"][mid]["S"], "V'_e [s]": fp["Vu"][ld["movements"][mid]["stage"]],
                         "capacity C_e = S_e·V'_e/C [pcu/h]": fi["movements"][mid]["capacity"],
                         "Sat_e = Q_e / C_e": fi["movements"][mid]["sat"]} for mid in MIDS])
    st.dataframe(ind.style.format(precision=2).map(_sat_color, subset=["Sat_e = Q_e / C_e"]),
                 hide_index=True, width="stretch")
    st.metric("Junction saturation rate Sat = Y·C / (C − T)", f"{fi['Sat']:.3f}",
              help="Computed with the final cycle C of the plan.")

# ----------------------------------------------------------------------------- charts
with tab_charts:
    c1, c2 = st.columns(2)
    names = [mname(mid) for mid in MIDS]
    with c1:
        fig = go.Figure()
        shown = set()
        for mid in MIDS:
            m = ld["movements"][mid]
            fig.add_trace(go.Bar(x=[mname(mid)], y=[m["y"]], marker_color=STAGE_COLORS[m["stage"]],
                                 name=f"stage {m['stage']}", showlegend=m["stage"] not in shown,
                                 text=[f"{m['y']:.3f}"], textposition="outside"))
            shown.add(m["stage"])
        fig.update_layout(title="Loads y_e = Q_e / S_e (colour = stage)", yaxis_title="load", height=380,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        fp, fi = res["final_plan"], res["final_ind"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=names, y=[ld["movements"][mid]["Q"] for mid in MIDS], name="demand Q_e", marker_color="#5b6770"))
        fig.add_trace(go.Bar(x=names, y=[fi["movements"][mid]["capacity"] for mid in MIDS], name="capacity C_e", marker_color="#2a6fdb"))
        fig.update_layout(title="Demand vs capacity (final plan) [pcu/h]", barmode="group", height=380,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

    if not res["saturated"]:
        T = lt["T"]
        Cs = np.linspace(max(T + 1, 20), 150, 260)
        D = [w.mean_delay_for_cycle(c, ld, T) for c in Cs]
        Sat = [ld["Y"] * c / (c - T) for c in Cs]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=Cs, y=D, name="mean delay (Webster formula)", line=dict(color="#2a6fdb", width=2)))
        fig.add_trace(go.Scatter(x=Cs, y=Sat, name="junction Sat = YC/(C−T)", yaxis="y2", line=dict(color="#d0342c", dash="dot")))
        fig.add_vrect(x0=p.c_min, x1=p.c_max, fillcolor="rgba(46,158,79,0.08)", line_width=0)
        if mode.startswith("Optimise"):
            marks = [("C₀", res["C0"], "#5b6770"), ("C", res["C"], "#2e9e4f")]
            if "ped_plan" in res:
                marks.append(("final C", res["ped_plan"]["C"], "#f0b400"))
        else:
            marks = [("fixed C", res["plan"]["C"], "#2e9e4f")]
        for lab, x, col in marks:
            fig.add_vline(x=x, line_color=col, line_dash="dash", annotation_text=f"{lab} = {x:.1f} s")
        finite = [d for d in D if np.isfinite(d)]
        fig.update_layout(title="Cycle length vs mean delay and vs junction saturation rate",
                          xaxis_title="cycle C [s]", yaxis=dict(title="mean delay [s/veh]", range=[0, min(200, max(finite) if finite else 100)]),
                          yaxis2=dict(title="Sat", overlaying="y", side="right", range=[0, 1.5]), height=420,
                          legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Shaded band: allowed cycles [C min, C max]. The delay is Webster's 3-term formula with the green split "
                   "proportional to Y_s, shown for information.")
    st.plotly_chart(timing_figure(res["final_plan"], f"Final traffic-light diagram · C = {res['final_plan']['C']:.1f} s"),
                    width="stretch")

# ----------------------------------------------------------------------------- simulation
with tab_sim:
    sim_top = st.container()              # results first, settings below
    st.divider()
    st.markdown("Microscopic simulation of the **final plan** with HighwayEnv (`highway-env`, gymnasium): "
                "IDM vehicles on the 4-way junction of `intersection-v0`, one representative lane per movement, "
                "fixed-time signals with stop lines. Right turns have priority over the other movements of their stage; "
                "left turns are permitted and wait for gaps in the opposing straight and right-turning traffic. "
                "Pedestrians cross each arm on a crosswalk while the vehicles of that arm have red, and turning "
                "vehicles yield to them.")
    c = st.columns(4)
    dur = c[0].number_input("Simulated time [s]", 60, 3600, 300 if IN_BROWSER else 600, 60)
    warm = c[1].number_input("Warm-up [s]", 0, 600, 60, 30)
    seed = c[2].number_input("Random seed", 0, 10_000, 0, 1)
    anim_all = c[3].checkbox("Animate the whole simulated time", True,
                             help="Otherwise only the first part of the simulated time is animated.")
    rec = float(dur) if anim_all else c[3].number_input("Animation length [s]", 0, int(dur), min(60, int(dur)), 10)
    if IN_BROWSER:
        st.caption("Running in your browser (Pyodide): a 5-minute simulation takes less than a minute.")
    c = st.columns(3)
    demand_mode = c[0].radio("Demand on the simulated lanes", ["same load y_e as Webster (calibrated)", "Q_e / lanes (raw)"],
                             help="A simulated lane discharges at about 1500 veh/h of green (highway-env IDM). "
                                  "'Same load' feeds each movement with y_e × that rate so the simulated degree of "
                                  "saturation matches the calculation.")
    sim_sat = c[1].number_input("Simulated saturation flow [veh/h green]", 500, 3000, 1500, 50,
                                help="Measured with sim.measure_saturation_flow() for the default vehicle settings.")
    speed = c[2].number_input("Speed limit [m/s]", 5.0, 20.0, 13.0, 0.5)
    st.markdown("**Pedestrians** (both directions together, per crosswalk)")
    c = st.columns(5)
    ped_on = c[0].checkbox("Simulate pedestrians", True)
    ped_rate = {k: c[i + 1].number_input(f"{w.APPROACH_NAMES[k]} arm [ped/h]", 0, 5000, 300, 50, disabled=not ped_on)
                for i, k in enumerate(w.APPROACHES)}

    run = st.button("▶ Run simulation", type="primary")
    if run:
        import peds as pedsim
        import sim
        Cp = res["final_plan"]["C"]
        warm_eff = math.ceil(float(warm) / Cp) * Cp      # whole cycles: t = 0 is the start of a cycle
        rec_every = 0.5 if rec <= 150 else rec / 300.0   # at most about 300 frames
        pp = (pedsim.simulate_pedestrians(res["final_plan"], res["ped"], ped_rate, duration=float(dur),
                                          warmup=warm_eff, seed=int(seed)) if ped_on else None)
        with sim_top:
            bar = st.progress(0.0, "simulating…")
        frames, stats = sim.simulate(res["final_plan"], ld, apps, duration=float(dur), warmup=warm_eff, seed=int(seed),
                                     record_seconds=float(rec), record_every=rec_every, speed_limit=float(speed),
                                     sim_sat_flow=float(sim_sat) if demand_mode.startswith("same") else None,
                                     progress=lambda f: bar.progress(min(1.0, f), "simulating…"), peds=pp)
        bar.progress(1.0, "encoding animation…")
        video = sim.frames_to_gif(frames) if frames else None
        bar.empty()
        st.session_state.sim = {"stats": stats, "video": video, "plan_C": res["final_plan"]["C"], "peds": pp,
                                "plan": plan_signature(res["final_plan"]), "rec": float(rec), "rec_every": rec_every,
                                "warm": warm_eff}

    with sim_top:
        if "sim" not in st.session_state:
            st.info("Set the simulation below and press **▶ Run simulation**. The animation and the results appear here.")
        else:
            import sim
            S = st.session_state.sim
            stats = S["stats"]
            sp = S["plan"]
            st.markdown(f"**Simulated plan:** C = {sp['C']:.1f} s · real greens V₁ = {sp['V1']:.1f} s, "
                        f"V₂ = {sp['V2']:.1f} s · yellows {sp['J1']:.0f} / {sp['J2']:.0f} s · "
                        f"integral reds {sp['r1']:.0f} / {sp['r2']:.0f} s")
            if sp != plan_signature(res["final_plan"]):
                st.warning("The signal plan has changed since this simulation was run: the results below are "
                           "for the plan above. Press **▶ Run simulation** to simulate the current plan.")
            c1, c2 = st.columns([1, 1])
            with c1:
                if S["video"]:
                    st.image(S["video"])
                    st.caption(f"Animation of the first {S['rec']:.0f} s after a warm-up of {S['warm']:.0f} s "
                               f"(a whole number of cycles, so t = 0 is the start of stage 1 green), at "
                               f"{S['rec_every'] * 8:.0f}× real time (one frame every {S['rec_every']:.1f} s). Big lamps: vehicle signals; small squares: "
                               "pedestrian signals (green = walk, amber = too late to start, red = wait). Purple dots: "
                               "pedestrians, drawn to time scale (crossing the drawn road takes the real crossing time L/v). "
                               "'upstream' counts vehicles waiting beyond the 100 m approach. Vehicles: East / West blue, "
                               "North / South orange.")
            with c2:
                summ = pd.DataFrame(sim.summarise(stats)).T
                summ.index = [mname(i) if i in ld["movements"] else i for i in summ.index]
                st.markdown("**Vehicles**")
                st.dataframe(summ.style.format(precision=1), width="stretch")
                if not res["saturated"]:
                    st.caption(f"Plan cycle C = {S['plan_C']:.1f} s. Webster's analytical mean delay for comparison: "
                               f"{w.mean_delay_for_cycle(S['plan_C'], ld, lt['T']):.1f} s/veh.")
                if S.get("peds"):
                    ps = pd.DataFrame(S["peds"]["stats"]["summary"]).T
                    ps.index = [f"{w.APPROACH_NAMES[k]} arm" for k in ps.index]
                    st.markdown("**Pedestrians**")
                    st.dataframe(ps.style.format(precision=1), width="stretch")
                    st.caption("Walk time G = R − L/v: a pedestrian who starts during 'walk' leaves the road before the "
                               "vehicles get green. Expected mean wait for random arrivals: (C − G)² / (2C). "
                               "'Caught at green': still on the road when the vehicles get green (only when R < L/v).")
            fig = go.Figure()
            for mid in stats["queue"]:
                m = ld["movements"].get(mid)
                stage = m["stage"] if m else w.STAGE_OF[mid.split("-")[0]]
                fig.add_trace(go.Scatter(x=stats["t"], y=stats["queue"][mid], name=mname(mid) if m else mid,
                                         line=dict(color=STAGE_COLORS[stage],
                                                   dash="solid" if mid[0] in ("E", "N") else "dot",
                                                   width=1 if mid.endswith("-L") else 2)))
            fig.update_layout(title="Queue length per movement (vehicles with speed < 2 m/s + upstream)",
                              xaxis_title="time [s]", yaxis_title="vehicles", height=360,
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
            if S.get("peds"):
                pst = S["peds"]["stats"]
                fig = go.Figure()
                for k in w.APPROACHES:
                    col = STAGE_COLORS[w.STAGE_OF[k]]
                    dash = "solid" if k in ("E", "N") else "dot"
                    fig.add_trace(go.Scatter(x=pst["t"], y=pst["waiting"][k], name=f"{w.APPROACH_NAMES[k]} arm · waiting",
                                             line=dict(color=col, dash=dash, width=2)))
                    fig.add_trace(go.Scatter(x=pst["t"], y=pst["crossing"][k], name=f"{w.APPROACH_NAMES[k]} arm · on the road",
                                             line=dict(color=col, dash=dash, width=1), opacity=0.6, visible="legendonly"))
                fig.update_layout(title="Pedestrians waiting at the kerbs (click the legend to show those on the road)",
                                  xaxis_title="time [s]", yaxis_title="pedestrians", height=360,
                                  margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, width="stretch")
            st.caption("Permitted left turns wait for gaps in the opposing flow. In a shared lane they also block the vehicles "
                       "behind them, so simulated delays are usually higher than Webster's formula; a dedicated left-turn "
                       "lane removes this blocking. Pedestrians have priority over turning vehicles: a vehicle turning "
                       "into an arm waits in the junction while pedestrians are on the exit-lane side of that arm's crosswalk.")

# ----------------------------------------------------------------------------- algorithm
with tab_rev:
    import pathlib
    st.markdown(pathlib.Path(__file__).with_name("ALGORITHM.md").read_text(encoding="utf-8"))
