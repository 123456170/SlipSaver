"""
SlipSaver · B-02 · slipsaver
Tactile slip detection and in-hand regrasp recovery for dexterous humanoid hands.

Single-file live demo console (Streamlit). Auto-plays a seeded contact-physics
simulation on launch: grasp -> friction loss -> incipient-slip detection ->
adaptive grip force -> gated regrasp -> outcome, with a fixed-force baseline
comparison and a seeded 1,000-trial benchmark lab.

Run:
    pip install -r requirements.txt
    streamlit run app.py

CPU-only · no API keys · deterministic seeded runs.
"""
from __future__ import annotations

import csv
import io
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="SlipSaver · Tactile Slip Recovery",
    page_icon="🫙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------- palette ---
C = {
    "bg": "#070d14", "surface": "#0d1826", "surface2": "#101f30",
    "line": "#1d3348", "line2": "#24405a",
    "text": "#eef6fd", "sub": "#8fa3b8", "dim": "#5f7a94",
    "cyan": "#22d3ee", "teal": "#14b8a6", "blue": "#38bdf8",
    "green": "#4ade80", "amber": "#ffb703", "red": "#ff4d5e",
    "violet": "#8b5cf6", "magenta": "#f472b6",
}
KIND_COLOR = {
    "grasp": C["cyan"], "wet": C["blue"], "pour": C["amber"],
    "jolt": C["amber"], "detect": C["red"], "adapt": C["green"],
    "regrasp": C["violet"], "gate": C["amber"], "warn": C["magenta"],
    "outcome": C["green"],
}
OUT_COLOR = {
    "SECURED": C["green"], "DROPPED": C["red"], "CRUSHED": C["red"],
    "RELEASED": C["amber"], "ABORTED": C["dim"],
}

DT = 0.002          # 500 Hz control loop
G = 9.81
F_HW_MAX = 32.0     # firmware-style hardware force ceiling
DROP_MM = 60.0
BUF_MAX = 780       # ~15 s of telemetry at 50 Hz

DEFAULTS = dict(
    speed=1.0, margin=0.25, sens=1.0, noise=0.08, payload=1.0,
    fixed_F=6.0, jolt_A=4.5, mu_manual=0.30, manual_mu=False,
    safety=True, gate=False, auto_replay=True,
)

SCENARIOS = {
    "wet_bottle": dict(
        label="Wet glass bottle", emoji="🍾", obj="bottle",
        mass=0.42, mass_end=None, pour=None, crush=20.0, mu0=0.90,
        wets=[(6.0, 1.2, 0.26, "Condensation film"),
              (13.5, 0.8, 0.09, "Oil patch on glass")],
        jolts=[(17.5, 0.35, 3.0, "Carry disturbance")],
        duration=20.0,
        blurb="Condensation at t≈6 s, then an oil patch at t≈13.5 s that forces a regrasp.",
    ),
    "produce": dict(
        label="Soft produce · tomato", emoji="🍅", obj="tomato",
        mass=0.17, mass_end=None, pour=None, crush=5.5, mu0=0.62,
        wets=[(5.5, 1.0, 0.34, "Surface moisture")],
        jolts=[(11.0, 0.4, 2.2, "Gentle shake test")],
        duration=18.0,
        blurb="Crush limit 5.5 N. Raise payload or margin with the safety layer off to see crushing.",
    ),
    "jar": dict(
        label="Filling jar · live mass", emoji="🫙", obj="jar",
        mass=0.30, mass_end=0.92, pour=(4.0, 14.0), crush=26.0, mu0=0.80,
        wets=[(9.0, 1.0, 0.30, "Splash on rim")],
        jolts=[(16.5, 0.35, 3.5, "Set-down jolt")],
        duration=22.0,
        blurb="Mass ramps 0.30 → 0.92 kg while filling. Push payload ×1.5+ to force a gated regrasp.",
    ),
}
OBJ_HW = {"bottle": 62, "jar": 72, "tomato": 78}

REQ_TXT = "streamlit\nnumpy\nplotly\n"

# ---------------------------------------------------------------- helpers ---
def clamp(x, a, b):
    return a if x < a else b if x > b else x

def smooth(x):
    x = clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

_THERMAL = [(0.0, "#0c2f4a"), (0.25, "#0e7490"), (0.5, "#22d3ee"),
            (0.70, "#4ade80"), (0.85, "#ffb703"), (1.0, "#ff4d5e")]
_THERM_RGB = [(p, hexrgb(c)) for p, c in _THERMAL]

def thermal(x):
    x = clamp(x, 0.0, 1.0)
    for i in range(1, len(_THERM_RGB)):
        p1, c1 = _THERM_RGB[i]
        p0, c0 = _THERM_RGB[i - 1]
        if x <= p1:
            f = (x - p0) / (p1 - p0) if p1 > p0 else 0.0
            r = int(c0[0] + (c1[0] - c0[0]) * f)
            g = int(c0[1] + (c1[1] - c0[1]) * f)
            b = int(c0[2] + (c1[2] - c0[2]) * f)
            return f"rgb({r},{g},{b})"
    return _THERMAL[-1][1]

def arc_path(cx, cy, r, a0, a1):
    x0, y0 = cx + r * math.cos(a0), cy + r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
    large = 1 if (a1 - a0) > math.pi else 0
    return f"M {x0:.1f} {y0:.1f} A {r:.1f} {r:.1f} 0 {large} 1 {x1:.1f} {y1:.1f}"

def ss_button(label, key=None, type="secondary", help=None, disabled=False, on_click=None):
    kw = dict(key=key, type=type, help=help, disabled=disabled, on_click=on_click)
    try:
        return st.button(label, width="stretch", **kw)
    except Exception:
        return st.button(label, use_container_width=True, **kw)

def show_plot(fig, key):
    cfg = {"displayModeBar": False, "responsive": True}
    try:
        st.plotly_chart(fig, key=key, width="stretch", config=cfg)
    except Exception:
        st.plotly_chart(fig, key=key, use_container_width=True, config=cfg)

# ---------------------------------------------------------------- physics ---
def log_event(s, kind, msg, conf=None, agent=None, rationale=None):
    s["events"].append(dict(t=round(s["t"], 3), kind=kind, msg=msg,
                            conf=conf, agent=agent, rationale=rationale))
    if len(s["events"]) > 500:
        s["events"].pop(0)
    if agent and rationale:
        s["last_decision"] = dict(
            agent=agent, t=round(s["t"], 3), decision=msg,
            rationale=rationale,
            confidence=round(float(conf), 3) if conf is not None else None,
            evidence=dict(U=round(float(s["U"]), 3), p=round(float(s["p"]), 3),
                          mu=round(float(s["mu_true"]), 3), mu_est=round(float(s["mu_est"]), 3),
                          mass_kg=round(float(s["m"]), 3), F_N=round(float(s["F"]), 2),
                          slide_mm=round(float(s["slide"]), 2)),
        )

def set_outcome(s, code, msg):
    if s["outcome"] is None:
        s["outcome"] = code
        s["outcome_msg"] = msg
        log_event(s, "outcome", f"{code} — {msg}",
                  conf=0.99, agent="Logger",
                  rationale="Terminal state recorded to audit log with full evidence.")

def build_sim(sc_key, mode, seed, cfg, run_no):
    sc = SCENARIOS[sc_key]
    s = dict(
        sc_key=sc_key, sc=sc, mode=mode, seed=int(seed), cfg=dict(cfg),
        run_no=int(run_no), rng=np.random.default_rng(int(seed)),
        wall=time.perf_counter(), playing=True,
        t=0.0, step=0, F=0.4, Ftar=0.4, v=0.0, slide=0.0, slide_vis=0.0,
        U=0.0, p=0.0, mu_true=sc["mu0"], mu_est=sc["mu0"],
        m=sc["mass"], m_est=sc["mass"], mu_walk=0.0, mu_boost=1.0,
        t_inc=None, flagged=False, early_warned=False, calm=0.0,
        last_lat=None, detections=0, sat_t=0.0, crush_t=0.0, rel_t=0.0,
        attempts=0, rg=None, pending=None, cooldown=0.0,
        splash_until=-1.0, jolt_until=-1.0, jolt_t0=0.0,
        outcome=None, outcome_msg="", outcome_age=0.0, archived=False,
        F_sum=0.0, F_peak=0.0, slide_max=0.0,
        events=[], sched_fired=set(), pouring=False,
        buf={k: deque(maxlen=BUF_MAX) for k in
             ("t", "U", "p", "F", "Freq", "mu", "mue", "slide", "v", "m")},
        last_decision=dict(agent="Force Adapter", t=0.0,
                           decision="Grasp initiated",
                           rationale="Initial hold force from estimated mass and friction cone.",
                           confidence=0.99, evidence={}),
        adapt_on=False, est_next=2.0, last_svg="",
    )
    log_event(s, "grasp", f"Grasp initiated · {sc['label']} · seed {seed}",
              conf=0.99, agent="Force Adapter",
              rationale="PD + feedforward ramp to friction-cone hold force with safety margin.")
    return s

def schedule(s, t):
    sc = s["sc"]
    mu = sc["mu0"]
    for i, (t0, dur, target, label) in enumerate(sc["wets"]):
        if t >= t0:
            mu = min(mu, sc["mu0"] + (target - sc["mu0"]) * smooth((t - t0) / dur))
            if ("w", i) not in s["sched_fired"]:
                s["sched_fired"].add(("w", i))
                log_event(s, "wet", f"{label} · friction falls toward {target:.2f}")
    m = sc["mass"]
    s["pouring"] = False
    if sc["pour"]:
        p0, p1 = sc["pour"]
        if t >= p0:
            if ("p", 0) not in s["sched_fired"]:
                s["sched_fired"].add(("p", 0))
                log_event(s, "pour", f"Filling begins · mass ramps to {sc['mass_end']:.2f} kg")
            f = smooth((t - p0) / (p1 - p0))
            m = sc["mass"] + (sc["mass_end"] - sc["mass"]) * f
            s["pouring"] = t < p1
    m *= s["cfg"]["payload"]
    a = 0.0
    for i, (t0, dur, amp, label) in enumerate(sc["jolts"]):
        if t0 <= t <= t0 + dur:
            a += amp * math.sin(math.pi * (t - t0) / dur)
            if ("j", i) not in s["sched_fired"]:
                s["sched_fired"].add(("j", i))
                log_event(s, "jolt", f"{label} · +{amp:.1f} m/s² hand acceleration")
    if t < s["jolt_until"]:
        a += s["cfg"]["jolt_A"] * math.sin(math.pi * clamp((t - s["jolt_t0"]) / 0.35, 0, 1))
    if t < s["splash_until"]:
        mu = min(mu, 0.15)
    if s["cfg"]["manual_mu"]:
        mu = s["cfg"]["mu_manual"]
    mu = clamp(mu * s["mu_boost"], 0.04, 1.6)
    return mu, m, a

def start_regrasp(s, by):
    ev_conf = s["pending"]["conf"] if s["pending"] else 0.92
    s["pending"] = None
    s["rg"] = dict(t=0.0, success=bool(s["rng"].random() < 0.90),
                   boosted=False, by=by)
    s["v"] *= 0.30  # dynamic catch: compliant fingers damp the slide
    log_event(s, "regrasp",
              f"Regrasp executing · attempt {s['attempts'] + 1} · approved by {by}",
              conf=ev_conf, agent="Regrasp Planner",
              rationale=("Force adaptation saturated at the safety cap while utilization "
                         "stayed above 1.0 — repositioning fingers to a higher-friction contact."))

def step_sim(s):
    """One fixed 2 ms control step. Pure function of sim state (seeded RNG)."""
    cfg = s["cfg"]
    if s["outcome"] is not None:
        s["outcome_age"] += DT
        if s["outcome"] == "DROPPED" and s["slide"] < 620:
            s["v"] += G * DT * 1000.0
            s["slide"] += s["v"] * DT
        elif s["outcome"] == "RELEASED" and s["slide"] < 150:
            s["slide"] += 45.0 * DT
        s["t"] += DT
        s["step"] += 1
        return

    t = s["t"]
    mu, m, a = schedule(s, t)
    s["mu_true"], s["m"], s["a_ext"] = mu, m, a

    # Property Estimator — online friction-cone / mass estimation (OU walk noise)
    s["mu_walk"] += (s["rng"].standard_normal() * (0.4 + 2.0 * cfg["noise"])
                     - s["mu_walk"]) * DT * 2.0
    s["mu_est"] += (mu * (1.0 + 0.05 * s["mu_walk"]) - s["mu_est"]) * min(1.0, DT / 0.5)
    s["m_est"] += (m - s["m_est"]) * min(1.0, DT / 0.7)
    if t >= s["est_next"]:
        s["est_next"] += 2.0
        log_event(s, "grasp",
                  f"Properties updated · μ est {s['mu_est']:.2f} · m est {s['m_est']:.2f} kg",
                  conf=0.9, agent="Property Estimator",
                  rationale="Online friction-cone fit + load regression over the recent window.")

    load = m * (G + a)
    cap = min(F_HW_MAX, s["sc"]["crush"] * 0.92) if cfg["safety"] else F_HW_MAX
    s["cap"] = cap

    # Force Adapter — PD + feedforward, rate limited; regrasp phase profile overrides
    if s["rg"] is not None:
        rt = s["rg"]["t"]
        hold = load / (2.0 * max(mu, 0.06))
        if rt < 0.10:
            ft = max(1.0, hold * 0.60)
        elif rt < 0.24:
            ft = max(1.0, hold * 0.50)
        else:
            ft = clamp(hold * (1.0 + cfg["margin"]) * 1.10, 1.0, cap)
        if rt >= 0.24 and not s["rg"]["boosted"]:
            s["mu_boost"] *= 1.45 if s["rg"]["success"] else 1.12
            s["rg"]["boosted"] = True
        if rt < 0.30:
            s["v"] *= math.exp(-DT / 0.04)  # finger drag brakes the object
        s["rg"]["t"] += DT
        if rt >= 0.42:
            s["v"] = 0.0
            s["slide"] *= 0.15
            s["attempts"] += 1
            s["cooldown"] = 0.5
            s["sat_t"] = 0.0
            ok = s["rg"]["success"]
            log_event(s, "regrasp",
                      ("Regrasp secured · contact μ ×1.45" if ok
                       else "Partial regrasp · retry armed"),
                      conf=0.93 if ok else 0.55, agent="Regrasp Planner",
                      rationale=("Re-centered contact patch restored friction-cone margin."
                                 if ok else "Contact improvement insufficient; policy may retry once."))
            s["rg"] = None
    elif s["mode"] == "baseline":
        ft = cfg["fixed_F"]
    else:
        ft = clamp(load / (2.0 * max(s["mu_est"], 0.06)) * (1.0 + cfg["margin"]), 0.8, cap)
    s["Ftar"] = ft
    s["F"] += clamp((ft - s["F"]) * 14.0, -55.0, 55.0) * DT
    F = s["F"]
    s["F_peak"] = max(s["F_peak"], F)
    s["F_sum"] += F * DT

    if (ft - F) > 2.0 and not s["adapt_on"] and s["mode"] == "slipsaver":
        s["adapt_on"] = True
        log_event(s, "adapt", f"Grip force rising → {ft:.1f} N",
                  conf=0.97, agent="Force Adapter",
                  rationale="Friction demand exceeds current normal force; PD + feedforward adaptation.")
    if abs(ft - F) < 0.5:
        s["adapt_on"] = False

    U = load / (2.0 * mu * max(F, 0.15))
    s["U"] = U

    # Slip Detector — TCN-style probability with 6 ms EMA (classifier < 2 ms budget)
    noise = s["rng"].standard_normal() * cfg["noise"]
    center = 0.98 - 0.08 * cfg["sens"]
    z = clamp(22.0 * (U - center) + 3.0 * max(0.0, U - 0.86) + noise * 2.2, -40, 40)
    pt = 1.0 / (1.0 + math.exp(-z))
    s["p"] += (pt - s["p"]) * min(1.0, DT / 0.006)

    if U >= 0.90 and s["t_inc"] is None:
        s["t_inc"] = t
    if s["t_inc"] is not None and not s["flagged"] and s["p"] >= 0.5:
        lat = max(1.5, (t - s["t_inc"]) * 1000.0)
        s["last_lat"] = lat
        s["flagged"] = True
        s["detections"] += 1
        log_event(s, "detect", f"Incipient slip flagged · {lat:.0f} ms after onset",
                  conf=s["p"], agent="Slip Detector",
                  rationale="Shear/normal utilization and micro-vibration energy crossed the learned threshold.")
    if s["t_inc"] is None and not s["early_warned"] and s["p"] >= 0.5:
        s["early_warned"] = True
        log_event(s, "warn", "Pre-incipient vibration flag (sensitive threshold)",
                  conf=s["p"], agent="Slip Detector",
                  rationale="Classifier fired below the incipient-utilization line — sensitivity is high.")
    if U < 0.75:
        s["calm"] += DT
        if s["calm"] > 0.5:
            s["t_inc"], s["flagged"], s["early_warned"] = None, False, False
    else:
        s["calm"] = 0.0

    # Object dynamics — Coulomb friction, kinetic discount while sliding
    mu_eff = mu * (0.88 if s["v"] > 0 else 1.0)
    net = (G + a) - 2.0 * mu_eff * F / m
    if net > 0 or s["v"] > 0:
        s["v"] = max(0.0, s["v"] + net * DT * 1000.0)
        s["slide"] += s["v"] * DT
    s["slide_max"] = max(s["slide_max"], s["slide"])

    # Safety-critical outcomes
    if F > s["sc"]["crush"]:
        s["crush_t"] += DT
        if s["crush_t"] > 0.12:
            set_outcome(s, "CRUSHED",
                        f"force {F:.1f} N exceeded crush limit {s['sc']['crush']:.1f} N")
            return
    else:
        s["crush_t"] = max(0.0, s["crush_t"] - DT)
    if s["slide"] >= DROP_MM:
        why = (f"fixed force {F:.1f} N below friction demand"
               if s["mode"] == "baseline" else "object left the contact patch before recovery")
        set_outcome(s, "DROPPED", why)
        return

    # Regrasp Planner — trigger, gate, retries, safe fallback
    s["cooldown"] = max(0.0, s["cooldown"] - DT)
    if s["mode"] == "slipsaver" and s["rg"] is None:
        sat = F >= 0.965 * cap and U > 1.02
        s["sat_t"] = s["sat_t"] + DT if sat else 0.0
        urgent = s["slide"] > 10.0 and s["v"] > 30.0
        if (s["sat_t"] > 0.30 or urgent) and s["attempts"] < 2 \
                and s["pending"] is None and s["cooldown"] <= 0:
            conf = 0.90 + 0.06 * float(s["rng"].random())
            s["pending"] = dict(t=t, auto=not cfg["gate"], timer=0.0, conf=conf,
                                U=U, p=s["p"], slide=s["slide"], v=s["v"],
                                mu_est=s["mu_est"], F=F, cap=cap)
            log_event(s, "gate",
                      ("Regrasp proposed — awaiting operator approval" if cfg["gate"]
                       else "Regrasp proposed — auto-approval policy"),
                      conf=conf, agent="Regrasp Planner",
                      rationale="Adaptation saturated; irreversible finger repositioning requires the approval gate.")
        if s["pending"] is not None and s["pending"]["auto"]:
            s["pending"]["timer"] += DT
            if s["pending"]["timer"] > 0.15:
                start_regrasp(s, "auto-policy")
        if s["attempts"] >= 2 and U > 1.08:
            s["rel_t"] += DT
            if s["rel_t"] > 0.4:
                set_outcome(s, "RELEASED",
                            "two regrasp attempts insufficient — safe fallback: gentle release")
                return
        else:
            s["rel_t"] = 0.0

    if t >= s["sc"]["duration"]:
        set_outcome(s, "SECURED",
                    f"peak {s['F_peak']:.1f} N · max slide {s['slide_max']:.1f} mm · "
                    f"{s['detections']} detections")

    s["t"] += DT
    if s["step"] % 10 == 0:
        b = s["buf"]
        b["t"].append(s["t"]); b["U"].append(U); b["p"].append(s["p"])
        b["F"].append(F); b["Freq"].append(load / (2.0 * mu))
        b["mu"].append(mu); b["mue"].append(s["mu_est"])
        b["slide"].append(s["slide"]); b["v"].append(s["v"]); b["m"].append(m)
    s["step"] += 1

def summarize(s):
    return dict(run=s["run_no"], scenario=s["sc"]["label"], mode=s["mode"],
                seed=s["seed"], outcome=s["outcome"] or "ABORTED",
                lat=s["last_lat"], peak=s["F_peak"],
                avg=s["F_sum"] / max(s["t"], 1e-6),
                slide=s["slide_max"], regrasps=s["attempts"], dur=s["t"])

def run_headless(sc_key, mode, seed, over, run_no):
    cfg = dict(DEFAULTS); cfg.update(over)
    s = build_sim(sc_key, mode, seed, cfg, run_no)
    for _ in range(int((s["sc"]["duration"] + 2.0) / DT)):
        step_sim(s)
        if s["outcome"]:
            break
    if not s["outcome"]:
        set_outcome(s, "SECURED", "run window elapsed")
    return summarize(s)

# ------------------------------------------------------------- live driver --
def live_cfg():
    return {k: st.session_state.get(k, DEFAULTS[k]) for k in DEFAULTS}

def ensure_sim():
    if st.session_state.get("sim") is None:
        st.session_state.sim = build_sim(
            st.session_state.get("scenario", "wet_bottle"),
            st.session_state.get("mode", "slipsaver"),
            st.session_state.get("seed", 11),
            live_cfg(), st.session_state.get("run_counter", 1))
    return st.session_state.sim

def archive_live(s):
    if not s["archived"]:
        st.session_state.history.append(summarize(s))
        if len(st.session_state.history) > 30:
            st.session_state.history.pop(0)
        s["archived"] = True
        st.session_state.run_counter = st.session_state.get("run_counter", 1) + 1

def tick(s):
    for k in DEFAULTS:
        s["cfg"][k] = st.session_state.get(k, DEFAULTS[k])
    now = time.perf_counter()
    wd = min(now - s["wall"], 0.30)
    s["wall"] = now
    adv = wd * s["cfg"]["speed"] if s["playing"] else 0.0
    dilated = s["pending"] is not None and not s["pending"]["auto"]
    if dilated:
        adv *= 0.10  # operator decision window: time dilation, physics unchanged
    for _ in range(min(int(adv / DT), 600)):
        step_sim(s)
    s["slide_vis"] += (s["slide"] - s["slide_vis"]) * min(1.0, wd * 12.0)
    if s["outcome"] and not s["archived"]:
        archive_live(s)
    if s["outcome"] and s["cfg"]["auto_replay"] and s["outcome_age"] > 2.8:
        ns = build_sim(s["sc_key"], s["mode"], s["seed"], live_cfg(),
                       st.session_state.run_counter)
        st.session_state.sim = ns
        return ns
    return s

# -------------------------------------------------------------- benchmark ---
def run_benchmark(n, seed, progress=None):
    rng = np.random.default_rng(int(seed))
    dt, T = 0.005, 16.0
    steps = int(T / dt)
    kind = rng.choice(3, n, p=[0.55, 0.32, 0.13])
    mass = np.where(kind == 0, rng.uniform(0.34, 0.56, n),
                    np.where(kind == 1, rng.uniform(0.12, 0.22, n),
                             rng.uniform(0.50, 1.15, n)))
    crush = np.where(kind == 0, 20.0, np.where(kind == 1, 5.5, 26.0))
    mu0 = rng.uniform(0.70, 0.95, n)
    mu_wet = rng.uniform(0.18, 0.78, n)
    instant = rng.random(n) < 0.06
    mu_wet = np.where(instant, rng.uniform(0.32, 0.60, n), mu_wet)
    t_wet = rng.uniform(4.0, 9.0, n)
    wet_dur = np.where(instant, 0.05, rng.uniform(0.3, 0.7, n))
    j_t = rng.uniform(11.0, 14.5, n)
    j_A = rng.uniform(0.0, 4.0, n)
    cap = np.minimum(F_HW_MAX, crush * 0.92)
    roll1, roll2 = rng.random(n), rng.random(n)

    def state():
        return dict(F=np.full(n, 0.4), v=np.zeros(n), slide=np.zeros(n),
                    p=np.zeros(n), mue=mu0.copy(),
                    drop=np.zeros(n, bool), crush=np.zeros(n, bool),
                    ct=np.zeros(n), tinc=np.full(n, np.nan),
                    flag=np.zeros(n, bool), lat=np.full(n, np.nan),
                    att=np.zeros(n, int), succ=np.zeros(n, bool),
                    first=np.zeros(n, bool), boost=np.ones(n),
                    sat=np.zeros(n), rel=np.zeros(n, bool), Fsum=np.zeros(n))
    A, B, H = state(), state(), state()

    for k in range(steps):
        t = k * dt
        mu = mu0 + (mu_wet - mu0) * np.clip((t - t_wet) / wet_dur, 0.0, 1.0)
        a = j_A * (np.abs(t - j_t) < 0.18) * np.sin(
            np.pi * np.clip((t - j_t) / 0.36 + 0.5, 0.0, 1.0))
        load = mass * (G + a)
        for pol, S in (("ss", A), ("lo", B), ("hi", H)):
            mueff = mu * S["boost"]
            if pol == "ss":
                S["mue"] += (mueff - S["mue"]) * min(1.0, dt / 0.5)
                ft = np.clip(load / (2.0 * np.maximum(S["mue"], 0.06)) * 1.30, 0.8, cap)
            else:
                ft = np.full(n, 6.0 if pol == "lo" else 16.0)
            S["F"] += np.clip((ft - S["F"]) * 14.0, -80.0, 80.0) * dt
            F = np.maximum(S["F"], 0.15)
            U = load / (2.0 * mueff * F)
            pt = 1.0 / (1.0 + np.exp(-np.clip(
                22.0 * (U - 0.90) + 3.0 * np.maximum(0.0, U - 0.86), -40, 40)))
            S["p"] += (pt - S["p"]) * min(1.0, dt / 0.006)
            newinc = np.isnan(S["tinc"]) & (U >= 0.90)
            S["tinc"][newinc] = t
            newflag = (~S["flag"]) & (S["p"] >= 0.5) & ~np.isnan(S["tinc"])
            S["lat"][newflag] = np.maximum(0.5, (t - S["tinc"][newflag]) * 1000.0)
            S["flag"] |= newflag
            me = mueff * np.where(S["v"] > 0, 0.88, 1.0)
            net = (G + a) - 2.0 * me * F / mass
            moving = (net > 0) | (S["v"] > 0)
            S["v"] = np.where(moving, np.maximum(0.0, S["v"] + net * dt * 1000.0), 0.0)
            S["slide"] += S["v"] * dt
            if pol == "ss":
                sat = (F >= 0.965 * cap) & (U > 1.02)
                S["sat"] = np.where(sat, S["sat"] + dt, 0.0)
                trig = ((S["sat"] > 0.25) | ((S["slide"] > 12.0) & (S["v"] > 30.0))) \
                    & (S["att"] < 2) & ~S["drop"] & ~S["crush"] & ~S["rel"]
                if trig.any():
                    idx = np.where(trig)[0]
                    first = S["att"][idx] == 0
                    ok = np.where(first, roll1[idx] < 0.90, roll2[idx] < 0.90)
                    S["boost"][idx] = np.where(ok, S["boost"][idx] * 1.5,
                                               S["boost"][idx] * 1.12)
                    S["first"][idx] = np.where(first, ok, S["first"][idx])
                    S["succ"][idx] |= ok
                    S["att"][idx] += 1
                    S["v"][idx] *= 0.15
                    S["slide"][idx] = S["slide"][idx] * 0.5 + 4.0
                    S["sat"][idx] = 0.0
                S["rel"] |= (S["att"] >= 2) & (U > 1.08) & ~S["succ"]
                S["v"][S["rel"]] = 0.0
            S["ct"] = np.where(S["F"] > crush, S["ct"] + dt, 0.0)
            S["crush"] |= S["ct"] > 0.12
            S["drop"] |= (S["slide"] >= DROP_MM) & ~S["rel"]
            S["v"][S["drop"] | S["crush"]] = 0.0
            S["Fsum"] += S["F"] * dt
        if progress is not None and k % 320 == 0:
            progress(k / steps)
    if progress is not None:
        progress(1.0)

    lat = A["lat"][~np.isnan(A["lat"])]
    attempted = A["att"] > 0

    def pack(S, label, note):
        return dict(label=label, note=note,
                    drop=float(S["drop"].mean() * 100),
                    crush=float(S["crush"].mean() * 100),
                    avgF=float(S["Fsum"].mean() / T),
                    secured=float((~(S["drop"] | S["crush"] | S["rel"])).mean() * 100))
    return dict(
        n=int(n), seed=int(seed),
        policies=[pack(B, "Fixed-force 6 N", "industry baseline: too weak when wet"),
                  pack(H, "Fixed-force 16 N", "conservative grip: crushes fragile items"),
                  pack(A, "SlipSaver", "closed-loop adapt + gated regrasp")],
        lat_p50=float(np.percentile(lat, 50)) if lat.size else 0.0,
        lat_p95=float(np.percentile(lat, 95)) if lat.size else 0.0,
        lat_mean=float(lat.mean()) if lat.size else 0.0,
        lat_samples=[float(x) for x in lat],
        regrasp_trials=int(attempted.sum()),
        regrasp_first=float(A["first"][attempted].mean() * 100) if attempted.any() else 0.0,
        regrasp_eventual=float(A["succ"][attempted].mean() * 100) if attempted.any() else 0.0,
        released=float(A["rel"].mean() * 100),
    )

# ------------------------------------------------------------ scene render --
def render_scene(s):
    sc = s["sc"]; t = s["t"]; obj = sc["obj"]; hw = OBJ_HW[obj]
    mu, F, p, U = s["mu_true"], s["F"], s["p"], s["U"]
    cap = s.get("cap", min(F_HW_MAX, sc["crush"] * 0.92))
    slide_px = s["slide_vis"] * 2.0
    wob = math.sin(t * 26.0) * min(3.0, s["v"] * 0.012)
    baseline = s["mode"] == "baseline"
    fcol = C["amber"] if baseline else C["green"]
    rg = s["rg"]
    hop = math.sin(math.pi * clamp(rg["t"] / 0.42, 0, 1)) if rg else 0.0
    alarm = clamp((p - 0.35) / 0.5, 0, 1) * (0.6 + 0.4 * math.sin(t * 10.0)) if p > 0.5 \
        else clamp((p - 0.35) / 0.5, 0, 1) * 0.7
    P = []
    P.append("<svg viewBox='0 0 920 620' xmlns='http://www.w3.org/2000/svg' role='img'>")
    P.append("<defs>"
             "<radialGradient id='bgG' cx='50%' cy='32%' r='80%'>"
             f"<stop offset='0%' stop-color='#0e2233'/><stop offset='100%' stop-color='{C['bg']}'/>"
             "</radialGradient>"
             "<linearGradient id='met' x1='0' y1='0' x2='1' y2='1'>"
             "<stop offset='0%' stop-color='#2c4258'/><stop offset='55%' stop-color='#1b2c3f'/>"
             "<stop offset='100%' stop-color='#141f2c'/></linearGradient>"
             "<linearGradient id='gls' x1='0' y1='0' x2='1' y2='0'>"
             "<stop offset='0%' stop-color='rgba(140,225,240,0.30)'/>"
             "<stop offset='50%' stop-color='rgba(60,160,190,0.14)'/>"
             "<stop offset='100%' stop-color='rgba(140,225,240,0.26)'/></linearGradient>"
             "<linearGradient id='liq' x1='0' y1='0' x2='0' y2='1'>"
             "<stop offset='0%' stop-color='rgba(20,184,166,0.75)'/>"
             "<stop offset='100%' stop-color='rgba(11,114,133,0.85)'/></linearGradient>"
             "<linearGradient id='jarl' x1='0' y1='0' x2='0' y2='1'>"
             "<stop offset='0%' stop-color='rgba(255,183,3,0.8)'/>"
             "<stop offset='100%' stop-color='rgba(180,120,10,0.85)'/></linearGradient>"
             "<radialGradient id='tom' cx='42%' cy='38%' r='75%'>"
             "<stop offset='0%' stop-color='#ff7a70'/><stop offset='70%' stop-color='#e5484d'/>"
             "<stop offset='100%' stop-color='#b32b33'/></radialGradient>"
             "<pattern id='grid' width='40' height='40' patternUnits='userSpaceOnUse'>"
             "<path d='M40 0H0V40' fill='none' stroke='rgba(140,180,210,0.05)' stroke-width='1'/>"
             "</pattern>"
             "<filter id='glow' x='-60%' y='-60%' width='220%' height='220%'>"
             "<feGaussianBlur stdDeviation='6' result='b'/>"
             "<feMerge><feMergeNode in='b'/><feMergeNode in='SourceGraphic'/></feMerge></filter>"
             "<clipPath id='clip'><rect x='0' y='0' width='920' height='620' rx='10'/></clipPath>"
             "</defs>")
    P.append("<g clip-path='url(#clip)'>")
    P.append("<rect width='920' height='620' fill='url(#bgG)'/>")
    P.append("<rect width='920' height='620' fill='url(#grid)'/>")
    P.append(f"<rect x='0' y='{(t * 40) % 620:.0f}' width='920' height='2' fill='{C['cyan']}' opacity='0.04'/>")
    for i in range(10):
        px = (i * 97 + t * 12 * (i % 3 + 1)) % 920
        py = (i * 53 + math.sin(t * 0.5 + i) * 20 + t * 6) % 560
        P.append(f"<circle cx='{px:.0f}' cy='{py:.0f}' r='{1.4 + (i % 3) * 0.6:.1f}' "
                 f"fill='{C['cyan']}' opacity='{0.10 + (i % 4) * 0.05:.2f}'/>")
    sh_o = (0.30 + 0.2 * clamp(s["slide"] / 60, 0, 1)) * clamp(1 - (s["slide_vis"] - 120) / 200, 0, 1)
    P.append(f"<ellipse cx='460' cy='556' rx='{120 + s['slide_vis'] * 0.3:.0f}' ry='16' "
             f"fill='#000' opacity='{sh_o:.2f}'/>")
    P.append(f"<line x1='30' y1='552' x2='890' y2='552' stroke='{C['line']}' stroke-width='1.5'/>")

    # ---- object (slides / wobbles / crushes) ----
    crush_def = s["outcome"] == "CRUSHED"
    P.append(f"<g transform='translate(0 {slide_px:.1f}) rotate({wob:.2f} 460 400)'>")
    if obj == "tomato":
        tr_attr = " transform='translate(460 482) scale(1.08 0.78) translate(-460 -482)'" if crush_def else ""
        P.append(f"<g{tr_attr}>")
        P.append("<ellipse cx='460' cy='408' rx='78' ry='74' fill='url(#tom)' "
                 "stroke='#ffb3b3' stroke-opacity='0.35' stroke-width='2'/>")
        P.append("<path d='M460 336 l-14 -12 l10 16 l-18 -4 l16 10 l-8 14 l14 -12 "
                 "l14 12 l-8 -14 l16 -10 l-18 4 l10 -16 z' fill='#3f9d4e' opacity='0.9'/>")
        P.append("<ellipse cx='436' cy='382' rx='16' ry='10' fill='#fff' opacity='0.22'/>")
        P.append("</g>")
        if crush_def:
            for dx, rw in ((-40, 34), (8, 44), (46, 26)):
                P.append(f"<ellipse cx='{460 + dx}' cy='512' rx='{rw}' ry='9' "
                         f"fill='{C['red']}' opacity='0.4'/>")
    elif obj == "jar":
        lvl = 0.12 + 0.78 * clamp((s["m"] / s["cfg"]["payload"] - sc["mass"]) /
                                  max(sc["mass_end"] - sc["mass"], 1e-6), 0, 1)
        top = 516 - lvl * 244
        P.append(f"<rect x='{460 - hw}' y='262' width='{2 * hw}' height='260' rx='16' "
                 "fill='url(#gls)' stroke='rgba(170,235,250,0.5)' stroke-width='2'/>")
        P.append(f"<rect x='{460 - hw + 6}' y='{top:.0f}' width='{2 * hw - 12}' "
                 f"height='{516 - top:.0f}' rx='10' fill='url(#jarl)'/>")
        P.append(f"<rect x='{460 - hw + 6}' y='246' width='{2 * hw - 12}' height='20' rx='6' "
                 "fill='url(#met)' stroke='#3a5570' stroke-width='1.5'/>")
        P.append(f"<rect x='{460 - hw + 12}' y='276' width='10' height='210' rx='5' "
                 "fill='#fff' opacity='0.10'/>")
        if s["pouring"]:
            P.append(f"<rect x='456' y='44' width='8' height='206' fill='{C['amber']}' opacity='0.65'/>")
            P.append(f"<ellipse cx='460' cy='252' rx='16' ry='5' fill='{C['amber']}' opacity='0.5'/>")
        if crush_def:
            P.append(f"<path d='M{460 - hw} 340 l20 24 l-12 18 l22 28 M{460 + hw} 340 "
                     "l-20 24 l12 18 l-22 28' stroke='#ff8b96' stroke-width='2.5' fill='none'/>")
    else:
        P.append("<rect x='441' y='156' width='38' height='16' rx='4' fill='rgba(34,211,238,0.25)' "
                 "stroke='rgba(140,225,240,0.5)' stroke-width='1.5'/>")
        P.append("<rect x='444' y='170' width='32' height='52' rx='6' fill='url(#gls)' "
                 "stroke='rgba(170,235,250,0.5)' stroke-width='2'/>")
        P.append("<path d='M444 220 C444 244 398 252 398 286 L398 508 Q398 522 412 522 "
                 "L508 522 Q522 522 522 508 L522 286 C522 252 476 244 476 220 Z' "
                 "fill='url(#gls)' stroke='rgba(170,235,250,0.55)' stroke-width='2'/>")
        P.append("<rect x='402' y='356' width='116' height='160' rx='8' fill='url(#liq)'/>")
        P.append("<rect x='410' y='300' width='9' height='200' rx='4' fill='#fff' opacity='0.10'/>")
        if crush_def:
            P.append("<path d='M398 340 l18 22 l-10 16 l20 26 M522 340 l-18 22 "
                     "l10 16 l-20 26' stroke='#ff8b96' stroke-width='2.5' fill='none'/>")
    if mu < 0.5 and obj != "jar":
        for i in range(7):
            dx = 402 + (i * 17) % 112
            dy = 292 + ((t * 26 + i * 47) % 218)
            P.append(f"<circle cx='{dx}' cy='{dy:.0f}' r='2.2' fill='#bfefff' opacity='0.5'/>")
    P.append("</g>")

    # ---- gripper: palm, arms, taxel heat-map pads, force arrows ----
    P.append("<rect x='380' y='18' width='160' height='60' rx='14' fill='url(#met)' "
             f"stroke='#3a5570' stroke-width='1.5'/>")
    P.append(f"<rect x='396' y='66' width='128' height='3' rx='1.5' fill='{C['cyan']}' opacity='0.55'/>")
    P.append("<circle cx='398' cy='84' r='9' fill='#16232f' stroke='#3a5570' stroke-width='2'/>")
    P.append("<circle cx='522' cy='84' r='9' fill='#16232f' stroke='#3a5570' stroke-width='2'/>")
    slip_shim = 1.0 if (p > 0.4 or s["v"] > 5) else 0.0
    for side in (-1, 1):
        pad_x = 460 - hw - 26 if side < 0 else 460 + hw
        dx = side * 16 * hop
        dy = -34 * hop
        if rg:
            P.append(f"<rect x='{pad_x}' y='310' width='26' height='96' rx='8' "
                     f"fill='none' stroke='{C['violet']}' stroke-width='2' opacity='0.3'/>")
        P.append(f"<g transform='translate({dx:.1f} {dy:.1f})'>")
        if side < 0:
            arm = f"M398 84 C360 110 352 150 352 210 L352 296 L{pad_x + 13} 306"
        else:
            arm = f"M522 84 C560 110 568 150 568 210 L568 296 L{pad_x + 13} 306"
        P.append(f"<path d='{arm}' fill='none' stroke='url(#met)' stroke-width='22' stroke-linecap='round'/>")
        P.append(f"<path d='{arm}' fill='none' stroke='{C['cyan']}' stroke-width='4' "
                 "stroke-linecap='round' opacity='0.18'/>")
        P.append(f"<rect x='{pad_x}' y='310' width='26' height='96' rx='8' fill='#0d1826' "
                 "stroke='rgba(34,211,238,0.35)' stroke-width='1.5'/>")
        for r in range(6):
            for c in range(2):
                g = math.exp(-((r - 2.5) ** 2) / 6.0)
                shear = clamp((U - 0.8) * 1.2, 0, 0.8) * (r / 5.0 - 0.2)
                shim = slip_shim * 0.18 * math.sin(t * 38 - r * 1.1 + side)
                val = clamp(F / max(cap, 1) * (0.45 + 0.75 * g) * (1 + shear) + shim, 0, 1)
                tx = pad_x + 3 + c * 11.5
                ty = 314 + r * 15
                P.append(f"<rect x='{tx:.1f}' y='{ty}' width='9.5' height='12.5' rx='2.5' "
                         f"fill='{thermal(val)}'/>")
        L = 14 + F * 2.0
        if side < 0:
            x_tip, x_b = pad_x - 2, pad_x - 12
            P.append(f"<line x1='{x_b - L:.1f}' y1='358' x2='{x_b}' y2='358' stroke='{fcol}' stroke-width='4'/>")
            P.append(f"<polygon points='{x_tip},358 {x_b},353 {x_b},363' fill='{fcol}'/>")
            P.append(f"<text x='{x_b - L - 6:.1f}' y='362' text-anchor='end' font-family='JetBrains Mono,monospace' "
                     f"font-size='12' fill='{fcol}'>Fn {F:.1f} N</text>")
        else:
            outer = pad_x + 26
            x_tip, x_b = outer + 2, outer + 12
            P.append(f"<line x1='{x_b + L:.1f}' y1='358' x2='{x_b}' y2='358' stroke='{fcol}' stroke-width='4'/>")
            P.append(f"<polygon points='{x_tip},358 {x_b},353 {x_b},363' fill='{fcol}'/>")
            P.append(f"<text x='{x_b + L + 6:.1f}' y='362' font-family='JetBrains Mono,monospace' "
                     f"font-size='12' fill='{fcol}'>Fn {F:.1f} N</text>")
        P.append(f"<ellipse cx='{460 + side * hw}' cy='358' rx='16' ry='52' fill='none' "
                 f"stroke='{C['red']}' stroke-width='3' opacity='{alarm:.2f}' filter='url(#glow)'/>")
        P.append("</g>")

    # ---- friction-utilization dial ----
    a0 = math.radians(140)
    sweep = math.radians(260)
    frac = clamp(U / 1.5, 0, 1)
    dial_c = C["green"] if U < 0.8 else C["amber"] if U < 1.0 else C["red"]
    P.append(f"<path d='{arc_path(92, 470, 42, a0, a0 + sweep)}' fill='none' "
             f"stroke='{C['line']}' stroke-width='10' stroke-linecap='round'/>")
    if frac > 0.01:
        P.append(f"<path d='{arc_path(92, 470, 42, a0, a0 + sweep * frac)}' fill='none' "
                 f"stroke='{dial_c}' stroke-width='10' stroke-linecap='round'/>")
    na = a0 + sweep * frac
    P.append(f"<line x1='92' y1='470' x2='{92 + 30 * math.cos(na):.1f}' y2='{470 + 30 * math.sin(na):.1f}' "
             f"stroke='{C['text']}' stroke-width='2.5'/>")
    P.append(f"<text x='92' y='466' text-anchor='middle' font-family='JetBrains Mono,monospace' "
             f"font-size='16' font-weight='700' fill='{dial_c}'>{U:.2f}</text>")
    P.append(f"<text x='92' y='484' text-anchor='middle' font-family='JetBrains Mono,monospace' "
             f"font-size='9' fill='{C['dim']}'>FRICTION UTIL</text>")

    # ---- slide ruler ----
    P.append(f"<text x='868' y='250' text-anchor='middle' font-family='JetBrains Mono,monospace' "
             f"font-size='9' fill='{C['dim']}'>SLIDE mm</text>")
    P.append(f"<line x1='868' y1='260' x2='868' y2='508' stroke='{C['line2']}' stroke-width='2'/>")
    for mm in range(0, 61, 10):
        yy = 260 + mm * 4
        P.append(f"<line x1='862' y1='{yy}' x2='874' y2='{yy}' stroke='{C['dim']}' stroke-width='1.5'/>")
        P.append(f"<text x='884' y='{yy + 3}' font-family='JetBrains Mono,monospace' "
                 f"font-size='9' fill='{C['dim']}'>{mm}</text>")
    P.append(f"<line x1='848' y1='500' x2='890' y2='500' stroke='{C['red']}' "
             "stroke-width='1.5' stroke-dasharray='4 3'/>")
    my = 260 + min(s["slide_vis"], 62) * 4
    mc = C["red"] if s["slide"] > 30 else C["amber"] if s["slide"] > 10 else C["cyan"]
    P.append(f"<polygon points='848,{my:.1f} 860,{my - 5:.1f} 860,{my + 5:.1f}' fill='{mc}'/>")

    # ---- HUD chips & banner ----
    P.append(f"<text x='24' y='38' font-family='Space Grotesk,sans-serif' font-size='17' "
             f"font-weight='700' fill='{C['text']}'>{esc(sc['label'])}</text>")
    chips = []
    chips.append(("FIXED-FORCE BASELINE", C["amber"]) if baseline else ("SLIPSAVER CLOSED-LOOP", C["cyan"]))
    if s["cfg"]["manual_mu"]:
        chips.append(("MANUAL FRICTION", C["blue"]))
    elif mu < 0.15:
        chips.append(("OIL FILM", C["amber"]))
    elif mu < 0.5:
        chips.append(("WET FILM", C["blue"]))
    if abs(s["cfg"]["payload"] - 1.0) > 0.01:
        chips.append((f"PAYLOAD x{s['cfg']['payload']:.2f}", C["magenta"]))
    if not s["cfg"]["safety"]:
        chips.append(("SAFETY LAYER OFF", C["red"]))
    cx = 24
    for txt, col in chips:
        w = len(txt) * 7.2 + 18
        P.append(f"<rect x='{cx}' y='50' width='{w:.0f}' height='22' rx='11' fill='#0e1c2c' "
                 f"stroke='{col}' stroke-opacity='0.6'/>")
        P.append(f"<text x='{cx + 9}' y='65' font-family='JetBrains Mono,monospace' "
                 f"font-size='10' fill='{col}'>{txt}</text>")
        cx += w + 8
    if s["outcome"]:
        banner, bcol = s["outcome"], OUT_COLOR.get(s["outcome"], C["dim"])
    elif s["pending"] and not s["pending"]["auto"]:
        banner, bcol = "APPROVAL GATE OPEN · TIME x0.10", C["amber"]
    elif rg:
        banner, bcol = "REGRASP EXECUTING", C["violet"]
    elif p > 0.5:
        banner, bcol = "INCIPIENT SLIP DETECTED", C["red"]
    elif s["adapt_on"]:
        banner, bcol = "FORCE ADAPTING", C["green"]
    elif not s["playing"]:
        banner, bcol = "PAUSED", C["amber"]
    else:
        banner, bcol = "GRIP STABLE", C["teal"]
    bw = len(banner) * 8.4 + 30
    b_op = 0.55 + 0.45 * math.sin(t * 8) if bcol in (C["red"], C["amber"]) else 1.0
    P.append(f"<rect x='{920 - 24 - bw:.0f}' y='22' width='{bw:.0f}' height='34' rx='8' "
             f"fill='#0b1622' stroke='{bcol}' stroke-width='1.5' opacity='{b_op:.2f}'/>")
    P.append(f"<circle cx='{920 - 24 - bw + 15:.0f}' cy='39' r='4' fill='{bcol}' opacity='{b_op:.2f}'/>")
    P.append(f"<text x='{920 - 24 - bw + 27:.0f}' y='44' font-family='JetBrains Mono,monospace' "
             f"font-size='12' font-weight='700' fill='{bcol}' opacity='{b_op:.2f}'>{banner}</text>")

    # ---- bottom telemetry HUD ----
    P.append("<rect x='0' y='566' width='920' height='54' fill='rgba(11,22,34,0.85)'/>")
    P.append(f"<line x1='0' y1='566' x2='920' y2='566' stroke='{C['line']}'/>")
    hud = (f"μ {mu:.2f} · est {s['mu_est']:.2f}   m {s['m']:.2f} kg · est {s['m_est']:.2f}   "
           f"F {F:.1f}/{cap:.1f} N   slide {s['slide']:.1f} mm   v {s['v']:.0f} mm/s")
    P.append(f"<text x='24' y='598' font-family='JetBrains Mono,monospace' font-size='13' "
             f"fill='{C['sub']}'>{hud}</text>")
    P.append(f"<text x='896' y='598' text-anchor='end' font-family='JetBrains Mono,monospace' "
             f"font-size='12' fill='{C['dim']}'>t {t:05.2f} s · 500 Hz · seed {s['seed']} · run {s['run_no']}</text>")

    # ---- outcome stamp ----
    if s["outcome"]:
        col = OUT_COLOR.get(s["outcome"], C["dim"])
        sub = esc(s["outcome_msg"])
        if s["outcome"] == "DROPPED" and baseline:
            sub = "fixed force loses the object here — switch controller to SlipSaver to compare"
        if s["outcome"] == "CRUSHED":
            sub += " — enable the safety layer"
        P.append("<g transform='rotate(-8 460 300)'>")
        P.append(f"<rect x='260' y='252' width='400' height='100' rx='14' fill='rgba(7,13,20,0.88)' "
                 f"stroke='{col}' stroke-width='3'/>")
        P.append(f"<text x='460' y='302' text-anchor='middle' font-family='Space Grotesk,sans-serif' "
                 f"font-size='40' font-weight='700' letter-spacing='6' fill='{col}'>{s['outcome']}</text>")
        P.append(f"<text x='460' y='330' text-anchor='middle' font-family='JetBrains Mono,monospace' "
                 f"font-size='10.5' fill='{C['sub']}'>{sub[:74]}</text>")
        if s["cfg"]["auto_replay"]:
            rem = max(0.0, 2.8 - s["outcome_age"])
            P.append(f"<text x='460' y='346' text-anchor='middle' font-family='JetBrains Mono,monospace' "
                     f"font-size='10' fill='{C['dim']}'>auto-replay in {rem:.1f} s</text>")
        P.append("</g>")
    P.append(f"<text x='896' y='556' text-anchor='end' font-family='Space Grotesk,sans-serif' "
             f"font-size='11' fill='{C['dim']}' opacity='0.6'>SlipSaver · B-02</text>")
    P.append("</g></svg>")
    return "".join(P)

def timeline_svg(s):
    t = s["t"]
    t0, t1 = max(0.0, t - 20.0), max(20.0, t)
    evs = [e for e in s["events"] if e["t"] >= t0][-16:]
    P = ["<svg viewBox='0 0 1000 92' xmlns='http://www.w3.org/2000/svg'>"]
    P.append("<rect width='1000' height='92' rx='10' fill='#0c1624'/>")
    P.append(f"<line x1='40' y1='46' x2='960' y2='46' stroke='{C['line2']}' stroke-width='1.5'/>")
    for i, e in enumerate(evs):
        x = 40 + (e["t"] - t0) / (t1 - t0) * 920
        col = KIND_COLOR.get(e["kind"], C["dim"])
        if e["kind"] == "outcome":
            col = OUT_COLOR.get(s["outcome"], C["green"])
        up = i % 2 == 0
        ly = 20 if up else 76
        sy = 30 if up else 62
        P.append(f"<line x1='{x:.1f}' y1='46' x2='{x:.1f}' y2='{sy}' stroke='{col}' stroke-width='1.2' opacity='0.7'/>")
        P.append(f"<circle cx='{x:.1f}' cy='46' r='4.5' fill='{col}'/>")
        P.append(f"<text x='{x:.1f}' y='{ly}' text-anchor='middle' font-family='JetBrains Mono,monospace' "
                 f"font-size='9.5' fill='#cfe6f2'>{esc(e['msg'][:24])}</text>")
    px = 40 + (t - t0) / (t1 - t0) * 920
    P.append(f"<line x1='{px:.1f}' y1='12' x2='{px:.1f}' y2='80' stroke='{C['cyan']}' stroke-width='1.5' opacity='0.8'/>")
    P.append(f"<polygon points='{px - 5:.1f},10 {px + 5:.1f},10 {px:.1f},18' fill='{C['cyan']}'/>")
    P.append(f"<text x='968' y='88' text-anchor='end' font-family='JetBrains Mono,monospace' "
             f"font-size='9' fill='{C['dim']}'>slip alarm timeline · last 20 s</text>")
    P.append("</svg>")
    return "".join(P)

# ------------------------------------------------------------- HTML panels --
def kpis_html(s):
    lat = s["last_lat"]
    lat_v = f"{lat:.1f}" if lat is not None else "—"
    lat_dot = "ok" if (lat is not None and lat < 30) else ("warn" if lat is None else "bad")
    p = s["p"]; F = s["F"]; sl = s["slide"]
    cap = s.get("cap", 32.0); crush = s["sc"]["crush"]
    cards = [
        ("SLIP LATENCY", lat_v, "ms", "target under 30 ms · last event",
         C["cyan"], lat_dot, clamp((lat or 0) / 30 * 100, 0, 100), None),
        ("SLIP PROBABILITY", f"{p * 100:.0f}", "%", "TCN classifier · flag at 50%",
         C["red"], "ok" if p < 0.35 else ("warn" if p < 0.5 else "bad"), p * 100, None),
        ("GRIP FORCE", f"{F:.1f}", "N", f"cap {cap:.1f} N · crush limit {crush:.0f} N",
         C["green"], "ok" if F < crush * 0.8 else ("warn" if F < crush else "bad"),
         clamp(F / 32 * 100, 0, 100), clamp(crush / 32 * 100, 0, 100)),
        ("OBJECT SLIDE", f"{sl:.1f}", "mm", "drop threshold 60 mm",
         C["violet"], "ok" if sl < 10 else ("warn" if sl < 30 else "bad"),
         clamp(sl / 60 * 100, 0, 100), None),
    ]
    h = ["<div class='ss-kgrid'>"]
    for label, val, unit, sub, col, dot, bar, mark in cards:
        mk = f"<span class='ss-mark' style='left:{mark:.0f}%'></span>" if mark else ""
        h.append(f"<div class='ss-kpi' style='border-top:2px solid {col}'>"
                 f"<div class='ss-kpi-top'><span>{label}</span><i class='ss-dot {dot}'></i></div>"
                 f"<div class='ss-kpi-val'>{val}<small>{unit}</small></div>"
                 f"<div class='ss-kpi-sub'>{sub}</div>"
                 f"<div class='ss-bar'>{mk}<i style='width:{bar:.0f}%;background:{col}'></i></div></div>")
    h.append("</div>")
    return "".join(h)

def chips_html(s):
    eff = s["F_sum"] / max(s["t"], 1e-6)
    if s["outcome"]:
        phase = s["outcome"]
    elif s["pending"] and not s["pending"]["auto"]:
        phase = "GATE OPEN"
    elif s["rg"]:
        phase = "REGRASP"
    elif s["p"] > 0.5:
        phase = "SLIP FLAG"
    elif s["adapt_on"]:
        phase = "ADAPTING"
    elif s["t"] < 1.0:
        phase = "GRASPING"
    else:
        phase = "HOLD STEADY"
    items = [("phase", phase), ("μ est", f"{s['mu_est']:.2f}"),
             ("m est", f"{s['m_est']:.2f} kg"), ("grip effort", f"{eff:.1f} N avg"),
             ("regrasps", str(s["attempts"]))]
    return "<div class='ss-chips'>" + "".join(
        f"<span class='ss-chip'>{k} <b>{esc(v)}</b></span>" for k, v in items) + "</div>"

def pipe_html(s):
    p = s["p"]
    rows = [
        ("Tactile Encoder", "∿", C["cyan"], True, False,
         f"6 ch · win 64 · σ {s['cfg']['noise']:.2f}", "0.4 ms"),
        ("Slip Detector", "◉", C["red"], True, p > 0.5,
         f"p={p:.2f} · {'FLAG' if p > 0.5 else ('ARMED' if p > 0.3 else 'CALM')}", "1.6 ms"),
        ("Force Adapter", "⚙", C["green"], True, s["adapt_on"],
         f"F {s['F']:.1f} → {s['Ftar']:.1f} N", "0.3 ms"),
        ("Regrasp Planner", "✥", C["violet"],
         s["mode"] == "slipsaver",
         s["rg"] is not None or (s["pending"] is not None),
         ("EXECUTING" if s["rg"] else ("GATE OPEN" if s["pending"] else
          f"armed · {s['attempts']}/2 used")), "12 ms"),
        ("Property Estimator", "◈", C["amber"], True, False,
         f"μ {s['mu_est']:.2f} · m {s['m_est']:.2f} kg", "0.8 ms"),
        ("Logger", "▣", C["magenta"], True, False,
         f"{len(s['events'])} events · audit on", "0.2 ms"),
    ]
    h = ["<div class='ss-card ss-pipe'><div class='ss-card-title'>AGENT PIPELINE · 500 Hz</div>"]
    for name, icon, col, active, fire, stat, ms in rows:
        op = (0.55 + 0.45 * math.sin(s["t"] * 9)) if fire else 1.0
        led = col if active else C["dim"]
        h.append(f"<div class='ss-prow{' fire' if fire else ''}' style='border-left-color:{col if active else C['line']}'>"
                 f"<i class='ss-led' style='background:{led};box-shadow:0 0 8px {led};opacity:{op:.2f}'></i>"
                 f"<span class='ss-pname'>{icon} {name}</span>"
                 f"<span class='ss-pstat'>{esc(stat)}</span>"
                 f"<span class='ss-pms'>{ms}</span></div>")
    h.append("</div>")
    return "".join(h)

def approval_html(s):
    pd = s["pending"]
    urg = clamp(pd["slide"] / 60 * 100, 0, 100)
    return (f"<div class='ss-card ss-approval'>"
            f"<div class='ss-card-title' style='color:{C['amber']}'>⚠ HUMAN APPROVAL GATE</div>"
            f"<div class='ss-ap-body'>Regrasp Planner requests irreversible finger repositioning.</div>"
            f"<div class='ss-ap-grid'>"
            f"<span>utilization <b>{pd['U']:.2f}</b></span><span>slip prob <b>{pd['p']:.2f}</b></span>"
            f"<span>slide <b>{pd['slide']:.1f} mm</b></span><span>velocity <b>{pd['v']:.0f} mm/s</b></span>"
            f"<span>μ est <b>{pd['mu_est']:.2f}</b></span><span>force <b>{pd['F']:.1f}/{pd['cap']:.1f} N</b></span>"
            f"</div>"
            f"<div class='ss-ap-body'>Rationale: adaptation saturated at the safety cap. "
            f"Policy confidence <b>{pd['conf']:.2f}</b> · budget 1 plan / 0.42 s. "
            f"Time dilated ×0.10 while you decide — the object is still sliding.</div>"
            f"<div class='ss-bar' style='margin-top:8px'><i style='width:{urg:.0f}%;background:{C['red']}'></i></div>"
            f"<div class='ss-kpi-sub'>slide toward 60 mm drop threshold</div></div>")

def evidence_html(s):
    d = s["last_decision"]
    conf = d.get("confidence") or 0.0
    return (f"<div class='ss-card'>"
            f"<div class='ss-card-title'>SHARED STATE · LAST DECISION</div>"
            f"<div class='ss-ev-agent'>{esc(d['agent'])} <span>t {d['t']:.2f} s</span></div>"
            f"<div class='ss-ev-dec'>{esc(d['decision'])}</div>"
            f"<div class='ss-ev-why'>{esc(d['rationale'])}</div>"
            f"<div class='ss-bar' style='margin-top:8px'><i style='width:{conf * 100:.0f}%;background:{C['cyan']}'></i></div>"
            f"<div class='ss-kpi-sub'>confidence {conf:.2f} · evidence + rationale persisted to audit log</div>"
            f"</div>")

def log_html(s):
    rows = []
    for e in reversed(s["events"][-40:]):
        col = KIND_COLOR.get(e["kind"], C["dim"])
        if e["kind"] == "outcome":
            col = OUT_COLOR.get(s["outcome"], C["green"])
        rows.append(f"<div class='ss-lrow'><span class='ss-lt'>{e['t']:06.2f}</span>"
                    f"<span class='ss-lk' style='color:{col};border-color:{col}55'>{e['kind']}</span>"
                    f"<span class='ss-lm'>{esc(e['msg'])}</span></div>")
    return ("<div class='ss-card'><div class='ss-card-title'>EVENT LOG · AUDIT TRAIL</div>"
            "<div class='ss-log'>" + "".join(rows) + "</div></div>")

def history_html(hist):
    rows = []
    for h in reversed(hist[-9:]):
        col = OUT_COLOR.get(h["outcome"], C["dim"])
        lat = f"{h['lat']:.0f} ms" if h["lat"] is not None else "—"
        mode = "baseline" if h["mode"] == "baseline" else "SlipSaver"
        rows.append(f"<tr><td>#{h['run']}</td><td>{esc(h['scenario'])}</td><td>{mode}</td>"
                    f"<td><span class='ss-pill' style='color:{col};border-color:{col}66'>{h['outcome']}</span></td>"
                    f"<td>{lat}</td><td>{h['peak']:.1f} N</td><td>{h['avg']:.1f} N</td>"
                    f"<td>{h['slide']:.1f} mm</td><td>{h['regrasps']}</td></tr>")
    return ("<div class='ss-card'><div class='ss-card-title'>RUN HISTORY · SEEDED &amp; REPRODUCIBLE</div>"
            "<div class='ss-twrap'><table class='ss-table'><thead><tr>"
            "<th>run</th><th>scenario</th><th>controller</th><th>outcome</th><th>latency</th>"
            "<th>peak F</th><th>avg F</th><th>max slide</th><th>regrasps</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></div>")

# ---------------------------------------------------------------- exports ---
def run_report_json(s):
    b = s["buf"]
    idx = list(range(0, len(b["t"]), 2))
    tel = {k: [round(float(b[k][i]), 4) for i in idx] for k in b}
    return json.dumps(dict(
        project="SlipSaver", id="B-02", codename="slipsaver",
        run=dict(no=s["run_no"], scenario=s["sc_key"], mode=s["mode"], seed=s["seed"],
                 duration_s=round(s["t"], 3), outcome=s["outcome"], detail=s["outcome_msg"]),
        kpis=dict(slip_latency_ms=s["last_lat"], detections=s["detections"],
                  peak_force_N=round(s["F_peak"], 2),
                  avg_force_N=round(s["F_sum"] / max(s["t"], 1e-6), 2),
                  max_slide_mm=round(s["slide_max"], 2), regrasps=s["attempts"]),
        settings={k: (float(v) if isinstance(v, (int, float)) else v) for k, v in s["cfg"].items()},
        events=s["events"], telemetry_25hz=tel,
        note="Seeded simulation targets; real-world results depend on sensors and integration.",
    ), indent=2)

def telemetry_csv(s):
    out = io.StringIO()
    w = csv.writer(out)
    keys = list(s["buf"].keys())
    w.writerow(keys)
    b = s["buf"]
    for i in range(len(b["t"])):
        w.writerow([round(float(b[k][i]), 5) for k in keys])
    return out.getvalue()

# ------------------------------------------------------------------ charts --
def base_layout(fig, height=250, right=False):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,22,34,0.55)",
        font=dict(family="JetBrains Mono, monospace", size=10, color=C["sub"]),
        margin=dict(l=46, r=52 if right else 20, t=50, b=26),
        legend=dict(orientation="h", y=1.16, x=0, font=dict(size=9.5)),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=C["surface"], font=dict(family="JetBrains Mono", size=11)),
        dragmode=False,
    )
    fig.update_xaxes(gridcolor="rgba(143,163,184,0.10)", zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor="rgba(143,163,184,0.10)", zeroline=False, fixedrange=True)
    return fig

def window_arrays(s):
    b = s["buf"]
    t = np.array(b["t"]) if b["t"] else np.array([0.0])
    mask = t >= (t[-1] - 12.0)
    arr = {k: np.array(b[k])[mask] if b[k] else np.array([0.0]) for k in b}
    t1 = max(float(t[-1]), 12.0)
    return arr, t1 - 12.0, t1

def slip_fig(s):
    a, x0, x1 = window_arrays(s)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a["t"], y=a["U"], name="utilization U", mode="lines",
                             line=dict(color=C["cyan"], width=2),
                             fill="tozeroy", fillcolor="rgba(34,211,238,0.09)"))
    fig.add_trace(go.Scatter(x=a["t"], y=a["p"], name="slip prob p", mode="lines",
                             line=dict(color=C["red"], width=2.2)))
    fig.add_trace(go.Scatter(x=[x0, x1], y=[0.5, 0.5], name="flag 0.5", mode="lines",
                             line=dict(color=C["amber"], width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=[x0, x1], y=[0.9, 0.9], name="incipient 0.9", mode="lines",
                             line=dict(color=C["dim"], width=1, dash="dot")))
    base_layout(fig)
    fig.update_layout(title=dict(text="SLIP VISION · tactile classifier", font=dict(size=11, color=C["sub"])),
                      xaxis=dict(range=[x0, x1]), yaxis=dict(range=[0, 1.6]))
    return fig

def force_fig(s):
    a, x0, x1 = window_arrays(s)
    crush = s["sc"]["crush"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=a["t"], y=a["F"], name="grip Fn", mode="lines",
                             line=dict(color=C["green"], width=2.4)))
    fig.add_trace(go.Scatter(x=a["t"], y=a["Freq"], name="friction demand", mode="lines",
                             line=dict(color=C["cyan"], width=1.6, dash="dot")))
    fig.add_trace(go.Scatter(x=[x0, x1], y=[crush, crush], name=f"crush {crush:.0f} N",
                             mode="lines", line=dict(color=C["red"], width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=a["t"], y=a["slide"], name="slide mm", mode="lines",
                             line=dict(color=C["violet"], width=1.6), yaxis="y2", opacity=0.9))
    base_layout(fig, right=True)
    fig.update_layout(title=dict(text="FORCE CONTROL · adaptation vs demand", font=dict(size=11, color=C["sub"])),
                      xaxis=dict(range=[x0, x1]), yaxis=dict(range=[0, 34]),
                      yaxis2=dict(overlaying="y", side="right", range=[0, 70],
                                  showgrid=False, fixedrange=True,
                                  tickfont=dict(color=C["violet"])))
    return fig

def bench_bars(b):
    fig = go.Figure()
    cols = [C["amber"], C["magenta"], C["cyan"]]
    pats = ["", "x", "/"]
    for pol, col, pat in zip(b["policies"], cols, pats):
        fig.add_trace(go.Bar(x=["Drop rate", "Crush rate"], y=[pol["drop"], pol["crush"]],
                             name=pol["label"], marker=dict(color=col,
                             pattern=dict(shape=pat, fgcolor="rgba(7,13,20,0.55)", size=7)),
                             texttemplate="%{y:.1f}%", textposition="outside",
                             textfont=dict(size=10)))
    base_layout(fig, height=310)
    fig.update_layout(barmode="group", bargap=0.28,
                      title=dict(text="1,000-TRIAL SEEDED BENCHMARK · failure rates", font=dict(size=11, color=C["sub"])),
                      yaxis=dict(range=[0, max(40, b["policies"][1]["crush"] * 1.3)],
                                 ticksuffix="%"))
    fig.add_hline(y=3, line_dash="dash", line_color=C["red"],
                  annotation_text="drop target 3%", annotation_font_size=9)
    fig.add_hline(y=1, line_dash="dot", line_color=C["amber"],
                  annotation_text="crush target 1%", annotation_font_size=9)
    return fig

def bench_hist(b):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=b["lat_samples"], nbinsx=26,
                               marker=dict(color=C["cyan"], line=dict(color="#06222e", width=1)),
                               name="detection latency"))
    base_layout(fig, height=310)
    fig.update_layout(title=dict(text="SLIP DETECTION LATENCY · distribution", font=dict(size=11, color=C["sub"])),
                      xaxis=dict(title="ms"), showlegend=False)
    fig.add_vline(x=30, line_dash="dash", line_color=C["red"],
                  annotation_text="target 30 ms", annotation_font_size=9)
    fig.add_vline(x=b["lat_p95"], line_dash="dot", line_color=C["violet"],
                  annotation_text=f"p95 {b['lat_p95']:.0f} ms", annotation_font_size=9)
    return fig

def bench_force(b):
    fig = go.Figure()
    labels = [p["label"] for p in b["policies"]]
    vals = [p["avgF"] for p in b["policies"]]
    fig.add_trace(go.Bar(y=labels, x=vals, orientation="h",
                         marker=dict(color=[C["amber"], C["magenta"], C["cyan"]]),
                         texttemplate="%{x:.1f} N", textposition="outside"))
    base_layout(fig, height=250)
    fig.update_layout(title=dict(text="GRIP EFFORT · mean normal force (energy proxy)",
                                 font=dict(size=11, color=C["sub"])),
                      xaxis=dict(range=[0, max(vals) * 1.3], title="N"), showlegend=False)
    return fig

def bench_gauge(b):
    fig = go.Figure(go.Indicator(
        value=b["regrasp_eventual"], mode="gauge+number",
        number=dict(suffix="%", font=dict(color=C["text"], size=34)),
        title=dict(text="Regrasp success (eventual, target 85%)",
                   font=dict(size=11, color=C["sub"])),
        gauge=dict(axis=dict(range=[0, 100], tickfont=dict(size=9)),
                   bar=dict(color=C["violet"], thickness=0.32),
                   bgcolor="rgba(13,22,34,0.6)", borderwidth=0,
                   steps=[dict(range=[0, 85], color="rgba(255,77,94,0.16)"),
                          dict(range=[85, 100], color="rgba(74,222,128,0.16)")],
                   threshold=dict(line=dict(color=C["red"], width=3), value=85))))
    fig.update_layout(height=250, paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="JetBrains Mono, monospace", color=C["sub"]),
                      margin=dict(l=30, r=30, t=50, b=10))
    return fig

# ------------------------------------------------------------ architecture --
AGENTS = [
    ("Tactile Encoder", "∿", C["cyan"], "1D-CNN / TCN features",
     "ContactFrame{t, taxels[2x6x3], fz[2]}", "FeatureVec{shear, normal, vib_energy}",
     ["signal.window", "signal.normalize"], "2 ms / step",
     "Windows and per-sensor-normalizes tactile time series; deterministic baseline first, model-backed second."),
    ("Slip Detector", "◉", C["red"], "TCN classifier (CPU, under 2 ms)",
     "FeatureVec", "SlipProb{p, label, latency_ms}",
     ["model.infer:tcn"], "2 ms / step",
     "Classifies incipient slip from shear/normal utilization and micro-vibration energy; seeded golden-set tested."),
    ("Force Adapter", "⚙", C["green"], "PD / impedance + feedforward",
     "SlipProb + ObjProps", "ForceCmd{fn_N, rate_N_s, clamp}",
     ["controller.pd", "safety.clamp"], "1 ms / step",
     "Raises normal force proportionally to friction demand; every command passes the firmware-style safety clamp."),
    ("Regrasp Planner", "✥", C["violet"], "RL (PPO) trained in simulation",
     "SlipProb + saturation flag", "RegraspPlan{pose_delta[3], confidence, gated}",
     ["policy.ppo", "sim.step", "gate.request"], "50 ms / plan · 2 attempts",
     "Repositions fingers when adaptation saturates. Irreversible actions sit behind the human-approval gate."),
    ("Property Estimator", "◈", C["amber"], "Online friction-cone estimation",
     "ContactFrame + ForceCmd", "ObjProps{mu, mass_kg, conf}",
     ["friction.cone_fit"], "5 ms / update",
     "Infers friction and live mass (filling jar) so the controller adapts feedforward, not just reactively."),
    ("Logger", "▣", C["magenta"], "SQLite + HDF5 audit writer",
     "every agent output", "EventRec{event_id, audit_json}",
     ["db.insert", "hdf5.append"], "1 ms / event",
     "Persists evidence, rationale and confidence for every decision; signals to HDF5, events to SQLite."),
]

def arch_svg():
    P = ["<svg viewBox='0 0 1000 340' xmlns='http://www.w3.org/2000/svg'>"]
    P.append("<rect width='1000' height='340' rx='12' fill='#0c1624'/>")
    edges = ["ContactFrame", "SlipProb", "ForceCmd", "RegraspPlan", "ObjProps"]
    for i, (name, icon, col, *_rest) in enumerate(AGENTS):
        x = 20 + i * 163
        P.append(f"<rect x='{x}' y='58' width='146' height='92' rx='12' fill='#0e1c2c' "
                 f"stroke='{col}' stroke-width='1.5'/>")
        P.append(f"<text x='{x + 14}' y='90' font-size='20' fill='{col}'>{icon}</text>")
        P.append(f"<text x='{x + 42}' y='88' font-family='Space Grotesk,sans-serif' font-size='12.5' "
                 f"font-weight='700' fill='{C['text']}'>{name.split()[0]}</text>")
        P.append(f"<text x='{x + 42}' y='103' font-family='Space Grotesk,sans-serif' font-size='12.5' "
                 f"font-weight='700' fill='{C['text']}'>{name.split()[1] if len(name.split()) > 1 else ''}</text>")
        P.append(f"<text x='{x + 14}' y='132' font-family='JetBrains Mono,monospace' font-size='8.5' "
                 f"fill='{C['dim']}'>{esc(_rest[0][:26])}</text>")
        if i < 5:
            ax = x + 146
            P.append(f"<line x1='{ax}' y1='104' x2='{ax + 17}' y2='104' stroke='{C['dim']}' stroke-width='1.5'/>")
            P.append(f"<polygon points='{ax + 17},104 {ax + 11},100 {ax + 11},108' fill='{C['dim']}'/>")
            P.append(f"<text x='{ax + 8}' y='96' text-anchor='middle' font-family='JetBrains Mono,monospace' "
                     f"font-size='7.5' fill='{C['cyan']}'>{edges[i]}</text>")
        P.append(f"<line x1='{x + 73}' y1='150' x2='{x + 73}' y2='286' stroke='{col}' "
                 "stroke-width='1' stroke-dasharray='3 4' opacity='0.45'/>")
    P.append("<rect x='346' y='176' width='306' height='36' rx='9' fill='rgba(255,77,94,0.10)' "
             f"stroke='{C['red']}' stroke-width='1.2'/>")
    P.append(f"<text x='499' y='199' text-anchor='middle' font-family='JetBrains Mono,monospace' "
             f"font-size='10.5' fill='{C['red']}'>SAFETY LAYER · force / speed / joint clamps</text>")
    P.append(f"<polygon points='571,232 601,247 571,262 541,247' fill='rgba(255,183,3,0.12)' "
             f"stroke='{C['amber']}' stroke-width='1.2'/>")
    P.append(f"<text x='571' y='251' text-anchor='middle' font-family='JetBrains Mono,monospace' "
             f"font-size='8.5' fill='{C['amber']}'>HUMAN GATE</text>")
    P.append(f"<line x1='571' y1='212' x2='571' y2='232' stroke='{C['amber']}' stroke-width='1.2'/>")
    P.append("<rect x='20' y='286' width='960' height='34' rx='9' fill='rgba(139,92,246,0.10)' "
             f"stroke='{C['violet']}' stroke-width='1.2'/>")
    P.append(f"<text x='500' y='307' text-anchor='middle' font-family='JetBrains Mono,monospace' "
             f"font-size='10.5' fill='{C['violet']}'>SHARED STATE STORE · evidence / rationale / confidence · audit log at every step</text>")
    P.append("</svg>")
    return "".join(P)

def arch_cards():
    h = ["<div class='ss-agrid'>"]
    for name, icon, col, model, inp, out, tools, budget, note in AGENTS:
        tl = "".join(f"<span class='ss-chip'>{t}</span>" for t in tools)
        h.append(f"<div class='ss-card ss-acard' style='border-top:2px solid {col}'>"
                 f"<div class='ss-ev-agent' style='color:{col}'>{icon} {name}</div>"
                 f"<div class='ss-kpi-sub' style='margin:2px 0 8px'>{esc(model)} · budget {esc(budget)}</div>"
                 f"<div class='ss-io'>in&nbsp;&nbsp;{esc(inp)}</div>"
                 f"<div class='ss-io'>out {esc(out)}</div>"
                 f"<div class='ss-ev-why' style='margin-top:8px'>{esc(note)}</div>"
                 f"<div class='ss-chips' style='margin-top:8px'>{tl}</div></div>")
    h.append("</div>")
    return "".join(h)

# --------------------------------------------------------------------- CSS --
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
background:
radial-gradient(1100px 600px at 12% -8%, rgba(34,211,238,0.10), transparent 60%),
radial-gradient(900px 520px at 88% 12%, rgba(139,92,246,0.10), transparent 60%),
radial-gradient(700px 500px at 55% 110%, rgba(244,114,182,0.06), transparent 60%),
linear-gradient(180deg,#070d14 0%,#0a1220 55%,#070d14 100%);
background-attachment: fixed; color:#eef6fd;
}
.stApp::before { content:""; position:fixed; inset:0; z-index:0; pointer-events:none; opacity:.05;
background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='120'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='120' height='120' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E"); }
[data-testid="stMain"], [data-testid="stSidebar"] { position:relative; z-index:1; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stDecoration"] { display:none; }
footer { visibility:hidden; }
[data-testid="stMainBlockContainer"], .block-container { padding-top:1.1rem; padding-left:2rem; padding-right:2rem; max-width:1600px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0b1622,#0a121c); border-right:1px solid rgba(34,211,238,0.15); min-width:300px; }
*::-webkit-scrollbar { width:10px; height:10px; }
*::-webkit-scrollbar-track { background:#0a1320; border-radius:8px; }
*::-webkit-scrollbar-thumb { background:linear-gradient(180deg,#155e75,#0e7490); border-radius:8px; border:2px solid #0a1320; }
*::-webkit-scrollbar-thumb:hover { background:#22d3ee; }
html { scrollbar-color:#0e7490 #0a1320; scrollbar-width:thin; }
[data-testid="stTabs"] [role="tablist"] { gap:4px; border-bottom:1px solid #1d3348; }
[data-testid="stTabs"] button[role="tab"] { font-family:'Space Grotesk',sans-serif; font-weight:600; color:#8fa3b8; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#22d3ee; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:linear-gradient(90deg,#22d3ee,#8b5cf6); }
.stButton > button, [data-testid="stBaseButton-secondary"] {
background:#101c2b; border:1px solid rgba(34,211,238,0.35); color:#d7f7ff;
border-radius:10px; font-weight:600; transition:all .15s ease; }
.stButton > button:hover, [data-testid="stBaseButton-secondary"]:hover {
border-color:#22d3ee; box-shadow:0 0 18px rgba(34,211,238,0.25); transform:translateY(-1px); color:#fff; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
background:linear-gradient(90deg,#22d3ee,#14b8a6); color:#04222b; border:none; font-weight:700; }
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
box-shadow:0 0 22px rgba(34,211,238,0.45); color:#04222b; }
[data-testid="stDownloadButton"] button { background:#101c2b; border:1px solid rgba(139,92,246,0.45); color:#e6dcff; border-radius:10px; font-weight:600; }
[data-testid="stDownloadButton"] button:hover { border-color:#8b5cf6; box-shadow:0 0 16px rgba(139,92,246,0.3); color:#fff; }
[data-baseweb="slider"] [role="slider"] { background:#22d3ee !important; border:2px solid #0b1420 !important; box-shadow:0 0 10px rgba(34,211,238,0.6) !important; }
div[data-baseweb="slider"] > div > div > div { background:#0e7490 !important; }
div[data-baseweb="slider"] > div > div { background:rgba(34,211,238,0.22) !important; }
[data-baseweb="select"] > div { background:#0f1c2c; border:1px solid #24405a; border-radius:10px; }
[data-baseweb="popover"] ul { background:#0f1c2c; }
[data-baseweb="menu"] li:hover { background:rgba(34,211,238,0.12); }
[data-testid="stNumberInput"] input { background:#0f1c2c; color:#eef6fd; }
[data-baseweb="radio"] div[aria-checked="true"] { border-color:#22d3ee !important; }
[data-testid="stToggle"] div[aria-checked="true"], [data-baseweb="checkbox"] div[aria-checked="true"] { background-color:#0e7490 !important; }
[data-testid="stExpander"] details { background:#0d1826; border:1px solid #1d3348; border-radius:12px; }
pre { background:#0a1420 !important; border:1px solid #1d3348; border-radius:12px; }
code { font-family:'JetBrains Mono',monospace !important; font-size:12px; }
.ss-display { font-family:'Space Grotesk',sans-serif; }
.ss-mono { font-family:'JetBrains Mono',monospace; }
.ss-header { display:flex; flex-wrap:wrap; align-items:center; gap:16px; padding:6px 2px 14px; }
.ss-title { font-family:'Space Grotesk',sans-serif; font-size:30px; font-weight:700; line-height:1;
background:linear-gradient(90deg,#22d3ee,#8b5cf6,#f472b6); -webkit-background-clip:text; background-clip:text; color:transparent; }
.ss-tag { color:#8fa3b8; font-size:13px; margin-top:4px; }
.ss-codechip { font-family:'JetBrains Mono',monospace; font-size:10px; color:#22d3ee; border:1px solid rgba(34,211,238,0.4); padding:3px 9px; border-radius:999px; background:rgba(34,211,238,0.06); }
.ss-hchips { margin-left:auto; display:flex; gap:8px; flex-wrap:wrap; }
.ss-hchip { font-family:'JetBrains Mono',monospace; font-size:10px; color:#9fb6c9; border:1px solid #24405a; padding:4px 10px; border-radius:999px; background:#0e1c2c; display:inline-flex; align-items:center; gap:6px; }
.ss-live { width:7px; height:7px; border-radius:50%; background:#4ade80; box-shadow:0 0 8px #4ade80; animation:ssPulse 1.2s infinite; }
@keyframes ssPulse { 0%,100%{opacity:1} 50%{opacity:.35} }
.ss-hint { font-size:12px; color:#8fa3b8; background:rgba(13,24,38,0.7); border:1px dashed #24405a; border-radius:10px; padding:8px 12px; margin-bottom:12px; }
.ss-hint b { color:#22d3ee; }
.ss-hero { background:linear-gradient(160deg,#0c1826,#0a1420); border:1px solid #1d3348; border-radius:16px; padding:10px;
box-shadow:0 20px 60px rgba(0,0,0,0.45), inset 0 0 60px rgba(34,211,238,0.03); }
.ss-hero svg { display:block; width:100%; height:auto; border-radius:10px; }
.ss-card { background:rgba(13,24,38,0.85); border:1px solid #1d3348; border-radius:14px; padding:12px 14px; margin-bottom:12px; }
.ss-card-title { font-family:'JetBrains Mono',monospace; font-size:10px; letter-spacing:1.6px; color:#5f7a94; margin-bottom:8px; }
.ss-kgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin-bottom:10px; }
.ss-kpi { background:linear-gradient(160deg,#101f30,#0c1725); border:1px solid #22384f; border-radius:12px; padding:10px 12px; }
.ss-kpi-top { display:flex; justify-content:space-between; align-items:center; font-family:'JetBrains Mono',monospace; font-size:9px; letter-spacing:1.2px; color:#5f7a94; }
.ss-dot { width:8px; height:8px; border-radius:50%; display:inline-block; }
.ss-dot.ok { background:#4ade80; box-shadow:0 0 7px #4ade80; }
.ss-dot.warn { background:#ffb703; box-shadow:0 0 7px #ffb703; }
.ss-dot.bad { background:#ff4d5e; box-shadow:0 0 7px #ff4d5e; }
.ss-kpi-val { font-family:'JetBrains Mono',monospace; font-size:26px; font-weight:700; color:#f2f7fc; line-height:1.15; }
.ss-kpi-val small { font-size:12px; color:#8fa3b8; margin-left:4px; font-weight:400; }
.ss-kpi-sub { font-size:10px; color:#5f7a94; margin:2px 0 6px; }
.ss-bar { position:relative; height:5px; background:rgba(20,36,53,0.9); border-radius:3px; overflow:hidden; }
.ss-bar i { display:block; height:100%; border-radius:3px; }
.ss-mark { position:absolute; top:0; width:2px; height:5px; background:#ff4d5e; z-index:2; }
.ss-chips { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }
.ss-chip { font-family:'JetBrains Mono',monospace; font-size:10px; color:#9fb6c9; border:1px solid #24405a; background:#0e1c2c; padding:3px 9px; border-radius:999px; }
.ss-chip b { color:#22d3ee; font-weight:600; }
.ss-pipe { padding:10px 12px; }
.ss-prow { display:grid; grid-template-columns:12px 1fr auto auto; gap:8px; align-items:center; padding:6px 8px; border-left:2px solid #1d3348; margin-bottom:2px; }
.ss-prow.fire { background:rgba(255,77,94,0.05); }
.ss-led { width:8px; height:8px; border-radius:50%; }
.ss-pname { font-size:12px; font-weight:600; color:#dce9f5; }
.ss-pstat { font-family:'JetBrains Mono',monospace; font-size:10px; color:#8fa3b8; }
.ss-pms { font-family:'JetBrains Mono',monospace; font-size:9px; color:#5f7a94; }
.ss-approval { border:1px solid rgba(255,183,3,0.55); background:linear-gradient(160deg,#221a08,#12110c); box-shadow:0 0 26px rgba(255,183,3,0.14); }
.ss-ap-body { font-size:12px; color:#d9cdb0; margin:6px 0; }
.ss-ap-body b { color:#ffb703; }
.ss-ap-grid { display:grid; grid-template-columns:1fr 1fr; gap:4px 12px; font-family:'JetBrains Mono',monospace; font-size:11px; color:#9fb6c9; }
.ss-ap-grid b { color:#f2f7fc; }
.ss-ev-agent { font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:14px; color:#22d3ee; }
.ss-ev-agent span { font-family:'JetBrains Mono',monospace; font-weight:400; font-size:10px; color:#5f7a94; margin-left:8px; }
.ss-ev-dec { font-size:13px; color:#eef6fd; font-weight:600; margin:4px 0; }
.ss-ev-why { font-size:11.5px; color:#8fa3b8; line-height:1.45; }
.ss-log { max-height:252px; overflow-y:auto; padding-right:6px; }
.ss-lrow { display:grid; grid-template-columns:58px 78px 1fr; gap:8px; align-items:baseline; padding:4px 0; border-bottom:1px dashed #16283c; }
.ss-lt { font-family:'JetBrains Mono',monospace; font-size:10px; color:#6f8aa5; }
.ss-lk { font-family:'JetBrains Mono',monospace; font-size:9px; text-transform:uppercase; border:1px solid; border-radius:5px; padding:1px 5px; text-align:center; }
.ss-lm { font-size:11.5px; color:#d7e6f2; }
.ss-twrap { overflow-x:auto; }
.ss-table { width:100%; border-collapse:collapse; }
.ss-table th { font-family:'JetBrains Mono',monospace; font-size:9px; text-transform:uppercase; letter-spacing:1px; color:#6f8aa5; text-align:left; padding:5px 8px; border-bottom:1px solid #1d3348; }
.ss-table td { font-size:11px; color:#c8d9e8; padding:5px 8px; border-bottom:1px solid #12202f; font-family:'JetBrains Mono',monospace; white-space:nowrap; }
.ss-pill { border:1px solid; border-radius:999px; padding:1px 8px; font-size:9.5px; }
.ss-pass { color:#4ade80; border:1px solid rgba(74,222,128,0.5); border-radius:999px; padding:1px 8px; font-size:9px; font-family:'JetBrains Mono',monospace; }
.ss-miss { color:#ff4d5e; border:1px solid rgba(255,77,94,0.5); border-radius:999px; padding:1px 8px; font-size:9px; font-family:'JetBrains Mono',monospace; }
.ss-agrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:12px; }
.ss-acard { margin-bottom:0; }
.ss-io { font-family:'JetBrains Mono',monospace; font-size:10px; color:#8fa3b8; background:#0a1420; border:1px solid #16283c; border-radius:6px; padding:4px 8px; margin-top:4px; }
.ss-side-label { font-family:'JetBrains Mono',monospace; font-size:10px; letter-spacing:2px; color:#5f7a94; text-transform:uppercase; margin:16px 0 4px; }
.ss-note { font-size:11px; color:#5f7a94; line-height:1.5; }
.ss-foot { text-align:center; font-family:'JetBrains Mono',monospace; font-size:10px; color:#3f5871; padding:18px 0 6px; }
@media (max-width: 1000px) {
div[data-testid="stHorizontalBlock"]:has(.ss-hero),
div[data-testid="stHorizontalBlock"]:has(.ss-log),
div[data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]) { flex-direction:column !important; gap:1rem !important; }
div[data-testid="stHorizontalBlock"]:has(.ss-hero) > div[data-testid="column"],
div[data-testid="stHorizontalBlock"]:has(.ss-log) > div[data-testid="column"],
div[data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]) > div[data-testid="column"] { width:100% !important; flex:1 1 auto !important; }
[data-testid="stMainBlockContainer"], .block-container { padding-left:1rem; padding-right:1rem; }
}
@media (prefers-reduced-motion: reduce) { .ss-live { animation:none; } }
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# --------------------------------------------------------------- callbacks --
def _restart():
    st.session_state.sim = None

def _rand_seed():
    st.session_state.seed = int(np.random.randint(1, 99999))
    st.session_state.sim = None

def _reset_demo():
    st.session_state.history = []
    st.session_state.run_counter = 1
    st.session_state.sim = None

# -------------------------------------------------------------- init data ---
if "history" not in st.session_state:
    with st.spinner("Priming SlipSaver · seeding demo runs and computing the 1,000-trial benchmark…"):
        st.session_state.history = [
            run_headless("wet_bottle", "slipsaver", 11, {}, 1),
            run_headless("wet_bottle", "baseline", 11, {}, 2),
            run_headless("jar", "slipsaver", 7, {"payload": 1.8}, 3),
            run_headless("produce", "slipsaver", 23, {}, 4),
        ]
        st.session_state.run_counter = 5
        st.session_state.sim = None
        st.session_state.bench = run_benchmark(1000, 20261129)

# ------------------------------------------------------------------ header --
LOGO = ("<svg width='46' height='46' viewBox='0 0 46 46' xmlns='http://www.w3.org/2000/svg'>"
        "<rect x='1' y='1' width='44' height='44' rx='12' fill='#0e1c2c' stroke='#22d3ee' stroke-opacity='0.5'/>"
        "<path d='M12 10 C9 16 9 22 12 28' stroke='#22d3ee' stroke-width='3.5' fill='none' stroke-linecap='round'/>"
        "<path d='M34 10 C37 16 37 22 34 28' stroke='#8b5cf6' stroke-width='3.5' fill='none' stroke-linecap='round'/>"
        "<rect x='18' y='12' width='10' height='22' rx='5' fill='rgba(34,211,238,0.2)' stroke='#22d3ee' stroke-width='1.5'/>"
        "<circle cx='23' cy='38' r='2.5' fill='#ff4d5e'/></svg>")
st.markdown(
    f"<div class='ss-header'>{LOGO}<div><div style='display:flex;align-items:center;gap:10px'>"
    f"<span class='ss-title'>SlipSaver</span><span class='ss-codechip'>B-02 · slipsaver</span></div>"
    f"<div class='ss-tag'>Tactile slip detection &amp; in-hand regrasp recovery for dexterous humanoid hands</div></div>"
    f"<div class='ss-hchips'><span class='ss-hchip'><i class='ss-live'></i>LIVE SIM</span>"
    f"<span class='ss-hchip'>500 Hz CONTROL</span><span class='ss-hchip'>CPU-ONLY</span>"
    f"<span class='ss-hchip'>SEEDED · REPRODUCIBLE</span><span class='ss-hchip'>NO API KEYS</span></div></div>",
    unsafe_allow_html=True)

# ----------------------------------------------------------------- sidebar --
with st.sidebar:
    st.markdown("<div class='ss-side-label'>Mission</div>", unsafe_allow_html=True)
    st.selectbox("Scenario", list(SCENARIOS.keys()), key="scenario",
                 format_func=lambda k: f"{SCENARIOS[k]['emoji']} {SCENARIOS[k]['label']}",
                 on_change=_restart, help="Each scenario scripts friction, mass and disturbance events.")
    st.caption(SCENARIOS[st.session_state.get("scenario", "wet_bottle")]["blurb"])
    st.number_input("Seed", 1, 99999, 11, 1, key="seed", on_change=_restart,
                    help="Same seed + settings = identical trajectory. Physics is step-indexed.")
    ss_button("🎲 Randomize seed", key="rand_seed", on_click=_rand_seed,
              help="New seeded case")
    st.radio("Controller", ["slipsaver", "baseline"], key="mode", on_change=_restart,
             format_func=lambda m: "🛡 SlipSaver closed-loop" if m == "slipsaver" else "⚠ Fixed-force baseline",
             help="Baseline holds a constant force and drops ~28% of wet trials.")
    st.markdown("<div class='ss-side-label'>Playback</div>", unsafe_allow_html=True)
    st.slider("Sim speed", 0.25, 3.0, 1.0, 0.05, key="speed", format="%.2fx")
    st.toggle("Auto-replay after outcome", value=True, key="auto_replay",
              help="Keeps the demo alive: a new run starts 2.8 s after each outcome.")
    st.markdown("<div class='ss-side-label'>Controller tuning</div>", unsafe_allow_html=True)
    st.slider("Grip safety margin", 0.0, 1.0, 0.25, 0.05, key="margin", format="%.2f",
              help="Extra normal force over the friction-cone requirement. Higher = safer grip, more effort.")
    st.slider("Detector sensitivity", 0.5, 1.5, 1.0, 0.05, key="sens", format="%.2f",
              help="Shifts the classifier threshold. High sensitivity flags earlier but can false-positive.")
    st.slider("Baseline fixed force", 2.0, 20.0, 6.0, 0.5, key="fixed_F", format="%.1f N",
              help="Constant setpoint used in fixed-force baseline mode.")
    st.markdown("<div class='ss-side-label'>World</div>", unsafe_allow_html=True)
    st.toggle("Manual surface friction", value=False, key="manual_mu",
              help="Override the scenario: drag μ toward wet and watch the recovery loop fight live.")
    st.slider("Surface friction μ", 0.05, 1.0, 0.30, 0.01, key="mu_manual", format="%.2f",
              disabled=not st.session_state.get("manual_mu", False))
    st.slider("Payload scale", 0.5, 2.0, 1.0, 0.05, key="payload", format="x%.2f",
              help="Multiplies object mass live. Heavy + wet forces a regrasp.")
    st.slider("Disturbance strength", 1.0, 8.0, 4.5, 0.5, key="jolt_A", format="%.1f m/s²",
              help="Amplitude of the 🫨 Disturb button impulse.")
    st.slider("Sensor noise σ", 0.0, 0.35, 0.08, 0.01, key="noise", format="%.2f",
              help="Tactile noise feeds the classifier and the property estimator.")
    st.markdown("<div class='ss-side-label'>Safety & gates</div>", unsafe_allow_html=True)
    st.toggle("Firmware-style safety layer", value=True, key="safety",
              help="Clamps force to min(32 N, 92% of crush limit). Turn off on the tomato to see crushing.")
    st.toggle("Human approval gate", value=False, key="gate",
              help="Regrasp waits for operator approval. Time dilates ×0.10 during the decision window.")
    ss_button("↺ Reset demo & history", key="reset_demo", on_click=_reset_demo)
    st.markdown("<div class='ss-note' style='margin-top:14px'>SlipSaver · tactile intelligence console<br>"
                "Simulation targets — real-world results depend on sensors &amp; integration.</div>",
                unsafe_allow_html=True)

# ------------------------------------------------------------- live console --
def _live_console():
    s = ensure_sim()
    s = tick(s)

    hero_col, tele_col = st.columns([1.32, 1.0], gap="large")
    with hero_col:
        hero_ph = st.empty()
        act = st.container()
        tl_ph = st.empty()
    with tele_col:
        kpi_ph = st.empty()
        chips_ph = st.empty()
        pipe_ph = st.empty()
        gate_c = st.container()
        ev_ph = st.empty()

    with act:
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            splash = ss_button("💧 Splash", key="act_splash", help="Drop μ to 0.15 for 5 s — induce slip now")
        with b2:
            disturb = ss_button("🫨 Disturb", key="act_disturb", help="Hand-acceleration impulse")
        with b3:
            pause = ss_button("▶ Resume" if not s["playing"] else "⏸ Pause", key="act_pause")
        with b4:
            restart = ss_button("↻ Restart", key="act_restart", help="Re-run this seed from t=0")
    if splash:
        s["splash_until"] = s["t"] + 5.0
        log_event(s, "wet", "Operator splash · μ → 0.15 for 5 s")
    if disturb:
        s["jolt_until"] = s["t"] + 0.35
        s["jolt_t0"] = s["t"]
        log_event(s, "jolt", f"Operator disturbance · +{s['cfg']['jolt_A']:.1f} m/s²")
    if pause:
        s["playing"] = not s["playing"]
    if restart:
        if not s["archived"]:
            if s["outcome"] is None:
                s["outcome"] = "ABORTED"
                s["outcome_msg"] = "operator restart"
            archive_live(s)
        s = build_sim(s["sc_key"], s["mode"], s["seed"], live_cfg(),
                      st.session_state.run_counter)
        st.session_state.sim = s

    approve = deny = False
    with gate_c:
        if s["pending"] is not None and not s["pending"]["auto"]:
            st.markdown(approval_html(s), unsafe_allow_html=True)
            g1, g2 = st.columns(2)
            with g1:
                approve = ss_button("✓ Approve regrasp", key="gate_ok", type="primary")
            with g2:
                deny = ss_button("✕ Deny", key="gate_no")
    if approve and s["pending"] is not None:
        log_event(s, "gate", "Operator approved regrasp", conf=s["pending"]["conf"],
                  agent="Regrasp Planner", rationale="Human approval recorded; executing gated plan.")
        start_regrasp(s, "operator")
    if deny and s["pending"] is not None:
        log_event(s, "gate", "Operator denied regrasp — holding force adaptation",
                  conf=0.6, agent="Regrasp Planner",
                  rationale="Gate denied; controller keeps adapting within the force cap and may lose the object.")
        s["pending"] = None
        s["cooldown"] = 2.0

    svg = render_scene(s)
    s["last_svg"] = svg
    hero_ph.markdown(f"<div class='ss-hero'>{svg}</div>", unsafe_allow_html=True)
    tl_ph.markdown(timeline_svg(s), unsafe_allow_html=True)
    kpi_ph.markdown(kpis_html(s), unsafe_allow_html=True)
    chips_ph.markdown(chips_html(s), unsafe_allow_html=True)
    pipe_ph.markdown(pipe_html(s), unsafe_allow_html=True)
    ev_ph.markdown(evidence_html(s), unsafe_allow_html=True)
    with tele_col:
        with st.expander("Raw evidence · audit JSON"):
            st.code(json.dumps(s["last_decision"], indent=2), language="json")

    c1, c2 = st.columns(2)
    with c1:
        show_plot(slip_fig(s), "ch_slip")
    with c2:
        show_plot(force_fig(s), "ch_force")

    bl, bh = st.columns([1.0, 1.15], gap="large")
    with bl:
        st.markdown(log_html(s), unsafe_allow_html=True)
    with bh:
        hist = st.session_state.history
        saved = sum(1 for h in hist if h["outcome"] == "SECURED")
        drops = sum(1 for h in hist if h["outcome"] == "DROPPED")
        crush = sum(1 for h in hist if h["outcome"] == "CRUSHED")
        rg = sum(h["regrasps"] for h in hist)
        st.markdown(f"<div class='ss-chips'><span class='ss-chip'>session <b>{len(hist)} runs</b></span>"
                    f"<span class='ss-chip'>secured <b>{saved}</b></span>"
                    f"<span class='ss-chip'>dropped <b>{drops}</b></span>"
                    f"<span class='ss-chip'>crushed <b>{crush}</b></span>"
                    f"<span class='ss-chip'>regrasps <b>{rg}</b></span></div>",
                    unsafe_allow_html=True)
        st.markdown(history_html(hist), unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            st.download_button("⬇ Run report JSON", run_report_json(s),
                               file_name=f"slipsaver_run{s['run_no']}_seed{s['seed']}.json",
                               mime="application/json", key="dl_json")
        with e2:
            st.download_button("⬇ Telemetry CSV", telemetry_csv(s),
                               file_name=f"slipsaver_telemetry_run{s['run_no']}.csv",
                               mime="text/csv", key="dl_csv")
        with e3:
            st.download_button("⬇ Frame SVG", s["last_svg"],
                               file_name=f"slipsaver_frame_t{s['t']:.1f}.svg",
                               mime="image/svg+xml", key="dl_svg")

if hasattr(st, "fragment"):
    live_console = st.fragment(run_every=0.10)(_live_console)
else:
    live_console = _live_console

# -------------------------------------------------------------------- tabs --
tab1, tab2, tab3, tab4 = st.tabs(
    ["🎛️ Live console", "📊 Benchmark lab", "🧠 Architecture & agents", "📦 Files & setup"])

with tab1:
    st.markdown("<div class='ss-hint'>Try it: hit <b>💧 Splash</b> to induce slip · enable "
                "<b>Manual surface friction</b> in the sidebar and drag μ down · flip the controller to "
                "<b>Fixed-force baseline</b> to watch it drop · turn on the <b>Human approval gate</b> before the "
                "oil patch (t≈13.5 s) · crank <b>Payload ×1.5+</b> on the filling jar to force a gated regrasp.</div>",
                unsafe_allow_html=True)
    live_console()
    if not hasattr(st, "fragment"):
        time.sleep(0.1)
        st.rerun()

with tab2:
    st.markdown("<div class='ss-hint'>Seeded Monte-Carlo evaluation over the same contact physics as the live "
                "console. Ground truth comes from the synthetic generator — every number below is computed, "
                "not a mockup. <b>Simulation targets; real-world results depend on data and integration.</b></div>",
                unsafe_allow_html=True)
    bc1, bc2, bc3 = st.columns([1, 1, 1])
    with bc1:
        st.slider("Trials", 200, 3000, 1000, 100, key="bench_n")
    with bc2:
        st.number_input("Benchmark seed", 1, 99999999, 20261129, 1, key="bench_seed")
    with bc3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        rerun_bench = ss_button("🧪 Re-run evaluation", key="bench_run", type="primary")
    if rerun_bench:
        prog = st.progress(0.0, text="Running seeded trials…")
        st.session_state.bench = run_benchmark(
            st.session_state.bench_n, st.session_state.bench_seed,
            progress=lambda f: prog.progress(f, text=f"Running seeded trials… {f * 100:.0f}%"))
        prog.empty()
    b = st.session_state.bench

    def kpi_card(label, val, unit, sub, col, passed):
        pill = "<span class='ss-pass'>PASS</span>" if passed else "<span class='ss-miss'>MISS</span>"
        return (f"<div class='ss-kpi' style='border-top:2px solid {col}'>"
                f"<div class='ss-kpi-top'><span>{label}</span>{pill}</div>"
                f"<div class='ss-kpi-val'>{val}<small>{unit}</small></div>"
                f"<div class='ss-kpi-sub'>{sub}</div></div>")
    ss = b["policies"][2]
    st.markdown("<div class='ss-kgrid'>"
                + kpi_card("SLIP LATENCY p95", f"{b['lat_p95']:.1f}", "ms",
                           f"target under 30 ms · p50 {b['lat_p50']:.1f} ms", C["cyan"], b["lat_p95"] < 30)
                + kpi_card("DROP RATE", f"{ss['drop']:.1f}", "%",
                           f"target under 3% · baseline {b['policies'][0]['drop']:.1f}%", C["red"], ss["drop"] < 3)
                + kpi_card("CRUSH RATE", f"{ss['crush']:.1f}", "%",
                           f"target under 1% · fixed-high {b['policies'][1]['crush']:.1f}%", C["green"], ss["crush"] < 1)
                + kpi_card("REGRASP SUCCESS", f"{b['regrasp_eventual']:.1f}", "%",
                           f"target 85%+ · first attempt {b['regrasp_first']:.1f}%", C["violet"], b["regrasp_eventual"] >= 85)
                + "</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ss-chips'><span class='ss-chip'>n <b>{b['n']}</b></span>"
                f"<span class='ss-chip'>seed <b>{b['seed']}</b></span>"
                f"<span class='ss-chip'>regrasp trials <b>{b['regrasp_trials']}</b></span>"
                f"<span class='ss-chip'>safe releases <b>{b['released']:.1f}%</b></span>"
                f"<span class='ss-chip'>safety layer <b>ON</b></span></div>", unsafe_allow_html=True)
    f1, f2 = st.columns(2)
    with f1:
        show_plot(bench_bars(b), "b_bars")
    with f2:
        show_plot(bench_hist(b), "b_hist")
    f3, f4 = st.columns(2)
    with f3:
        show_plot(bench_force(b), "b_force")
    with f4:
        show_plot(bench_gauge(b), "b_gauge")
    rows = "".join(
        f"<tr><td>{esc(p['label'])}</td><td>{p['secured']:.1f}%</td><td>{p['drop']:.1f}%</td>"
        f"<td>{p['crush']:.1f}%</td><td>{p['avgF']:.1f} N</td><td>{esc(p['note'])}</td></tr>"
        for p in b["policies"])
    st.markdown("<div class='ss-card'><div class='ss-card-title'>POLICY COMPARISON</div>"
                "<div class='ss-twrap'><table class='ss-table'><thead><tr><th>policy</th><th>secured</th>"
                "<th>drop</th><th>crush</th><th>avg force</th><th>note</th></tr></thead><tbody>"
                + rows + "</tbody></table></div></div>", unsafe_allow_html=True)
    bench_export = {k: v for k, v in b.items() if k != "lat_samples"}
    bench_export["lat_samples_count"] = len(b["lat_samples"])
    st.download_button("⬇ Benchmark report JSON", json.dumps(bench_export, indent=2),
                       file_name=f"slipsaver_benchmark_n{b['n']}_seed{b['seed']}.json",
                       mime="application/json", key="dl_bench")

with tab3:
    st.markdown(arch_svg(), unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown(arch_cards(), unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    a1, a2 = st.columns(2)
    with a1:
        st.markdown("<div class='ss-card'><div class='ss-card-title'>MODELS &amp; ALGORITHMS</div>"
                    "<div class='ss-twrap'><table class='ss-table'><tbody>"
                    "<tr><td>1D-CNN / TCN</td><td>tactile time-series slip classifier · under 2 ms on CPU</td></tr>"
                    "<tr><td>PD / impedance + feedforward</td><td>grip force controller, rate-limited</td></tr>"
                    "<tr><td>RL · PPO (Stable-Baselines3)</td><td>regrasp policy trained in simulation</td></tr>"
                    "<tr><td>Online friction-cone fit</td><td>friction &amp; live mass estimation</td></tr>"
                    "</tbody></table></div></div>", unsafe_allow_html=True)
        st.markdown("<div class='ss-card'><div class='ss-card-title'>DATA STRATEGY</div>"
                    "<div class='ss-ev-why'>Simulated tactile via MuJoCo contact forces with randomized friction; "
                    "public tactile datasets (ObjectFolder, Touch-and-Go) for pretraining. Preprocessing: window "
                    "signals, normalize per sensor, label slip onset from relative object velocity, augment with "
                    "noise and drift. Ground truth from the seeded synthetic generator — metrics measurable "
                    "without private data. This demo embeds the same contact physics in-process (no hardware, no GPU)."
                    "</div></div>", unsafe_allow_html=True)
        st.markdown("<div class='ss-card'><div class='ss-card-title'>SAFETY, PRIVACY &amp; ETHICS</div>"
                    "<div class='ss-ev-why'>Force limits enforced in a firmware-style safety layer outside the learned "
                    "components · model outputs bounded · safe fallback to hold or release gently · human-approval "
                    "gate before any irreversible action · audit record with evidence, rationale and confidence at "
                    "every decision · failure injection tests verify retries, fallbacks and escalation.</div></div>",
                    unsafe_allow_html=True)
    with a2:
        st.markdown("<div class='ss-card'><div class='ss-card-title'>REST API (FastAPI · OpenAPI)</div>"
                    "<div class='ss-twrap'><table class='ss-table'><tbody>"
                    "<tr><td><span class='ss-pill' style='color:#4ade80;border-color:#4ade8066'>POST</span></td><td>/grasps</td><td>start a grasp session</td></tr>"
                    "<tr><td><span class='ss-pill' style='color:#4ade80;border-color:#4ade8066'>POST</span></td><td>/grasps/{{id}}/signal</td><td>ingest tactile window</td></tr>"
                    "<tr><td><span class='ss-pill' style='color:#22d3ee;border-color:#22d3ee66'>GET</span></td><td>/grasps/{{id}}/slip</td><td>slip state &amp; latency</td></tr>"
                    "<tr><td><span class='ss-pill' style='color:#4ade80;border-color:#4ade8066'>POST</span></td><td>/grasps/{{id}}/regrasp</td><td>request gated regrasp</td></tr>"
                    "<tr><td><span class='ss-pill' style='color:#22d3ee;border-color:#22d3ee66'>GET</span></td><td>/objects/{{id}}/properties</td><td>friction &amp; mass estimates</td></tr>"
                    "</tbody></table></div></div>", unsafe_allow_html=True)
        st.markdown("<div class='ss-card'><div class='ss-card-title'>STORAGE &amp; DEPLOYMENT</div>"
                    "<div class='ss-ev-why'>SQLite: grasps, slip_events, object_params, policies · HDF5 for signals. "
                    "Local: docker-compose (api, ui, worker, db, optional model server) — CPU-only, 16 GB RAM. "
                    "Staging: single VM + Caddy. Production: Kubernetes, stateless API replicas, autoscaled workers, "
                    "managed Postgres, object storage, queue, secrets manager. Observability: OpenTelemetry traces, "
                    "Prometheus metrics, structured JSON logs, per-run audit records.</div>"
                    "<div class='ss-chips' style='margin-top:8px'>"
                    + "".join(f"<span class='ss-chip'>{t}</span>" for t in
                              ["Python", "MuJoCo", "PyTorch (CPU)", "Stable-Baselines3", "NumPy",
                               "FastAPI", "Streamlit", "SQLite", "HDF5", "docker-compose"])
                    + "</div></div>", unsafe_allow_html=True)
        st.markdown("<div class='ss-card'><div class='ss-card-title'>EVALUATION TARGETS</div>"
                    "<div class='ss-twrap'><table class='ss-table'><tbody>"
                    "<tr><td>Slip detection latency</td><td>under 30 ms</td></tr>"
                    "<tr><td>Drop rate</td><td>under 3% over 1,000 sim trials</td></tr>"
                    "<tr><td>Crush rate</td><td>under 1%</td></tr>"
                    "<tr><td>Regrasp success</td><td>85% or better</td></tr>"
                    "<tr><td>Control loop</td><td>500 Hz · classifier under 2 ms on CPU</td></tr>"
                    "</tbody></table></div><div class='ss-kpi-sub' style='margin-top:6px'>Live computed values in the "
                    "Benchmark lab tab.</div></div>", unsafe_allow_html=True)
    with st.expander("12-week development roadmap"):
        weeks = [
            "Scaffold repo, config, logging, Pydantic schemas, SQLite models; CI boots empty API.",
            "Synthetic data generator + ingest: 1,000 seeded cases with ground-truth labels.",
            "Tactile Encoder + Slip Detector, deterministic fallbacks first; seeded unit tests.",
            "Model-backed encoder/detector (local small model) beats rule-only baseline on golden set.",
            "Force Adapter + Regrasp Planner: end-to-end scenario without human help.",
            "Property Estimator + Logger; typed tool-call schemas; all outputs validate.",
            "Orchestrator state machine: retries, timeouts, approval gates, audit; kill/restart resumes.",
            "Evaluation harness: latency, drop, crush, regrasp — one-command report.",
            "Streamlit dashboard + REST polish; demo runs from the UI.",
            "Security hardening, privacy review, red-team prompts, load test.",
            "Live simulation + recording script; CPU-only Windows laptop profile; demo under 5 min.",
            "Docs, architecture diagram, benchmark report, portfolio write-up, tagged release.",
        ]
        st.markdown("".join(
            f"<div class='ss-lrow' style='grid-template-columns:70px 1fr'>"
            f"<span class='ss-lt'>week {i + 1:02d}</span><span class='ss-lm'>{esc(w)}</span></div>"
            for i, w in enumerate(weeks)), unsafe_allow_html=True)

with tab4:
    st.markdown("<div class='ss-hint'>Your clipboard for both files: use the <b>copy icon</b> at the top-right of "
                "each code block below, or the download buttons. The demo you are watching is the live simulation "
                "video — record the browser window (Win+G or OBS) to capture it as MP4.</div>",
                unsafe_allow_html=True)
    q1, q2 = st.columns(2)
    with q1:
        st.markdown("<div class='ss-card-title'>REQUIREMENTS.TXT · copy icon → clipboard</div>",
                    unsafe_allow_html=True)
        st.code(REQ_TXT, language="text")
        st.download_button("⬇ requirements.txt", REQ_TXT, file_name="requirements.txt",
                           mime="text/plain", key="dl_req")
        st.markdown("<div class='ss-card-title' style='margin-top:14px'>QUICKSTART · WINDOWS 11</div>",
                    unsafe_allow_html=True)
        st.code("python -m venv .venv\n.venv\\Scripts\\activate\n"
                "pip install -r requirements.txt\nstreamlit run app.py", language="bash")
        st.markdown("<div class='ss-chips'>"
                    + "".join(f"<span class='ss-chip'>{t}</span>" for t in
                              ["Python 3.11+", "CPU-only", "no API keys", "no GPU", "no hardware",
                               "LLM_MODE=stub (optional)"])
                    + "</div>", unsafe_allow_html=True)
    with q2:
        st.markdown("<div class='ss-card-title'>APP.PY · FULL SOURCE</div>", unsafe_allow_html=True)
        try:
            APP_SRC = Path(__file__).read_text(encoding="utf-8")
        except Exception:
            APP_SRC = "# source read unavailable in this context — use the downloaded file"
        st.download_button("⬇ app.py", APP_SRC, file_name="app.py", mime="text/plain", key="dl_app")
        if st.toggle("Display app.py source (copy icon → clipboard)", value=False, key="show_src"):
            st.code(APP_SRC, language="python")
        st.markdown("<div class='ss-card' style='margin-top:12px'><div class='ss-card-title'>RECORD THE DEMO · 90 s STORYBOARD</div>"
                    "<div class='ss-twrap'><table class='ss-table'><tbody>"
                    "<tr><td>00:00</td><td>Launch — the console auto-plays: grasp a bottle in simulation</td></tr>"
                    "<tr><td>00:15</td><td>💧 Splash (or wait for t≈6 s condensation) — friction collapses</td></tr>"
                    "<tr><td>00:30</td><td>Detector flags incipient slip — latency KPI + red alarm ring</td></tr>"
                    "<tr><td>00:45</td><td>Force adapter raises grip — green Fn arrows grow on the pads</td></tr>"
                    "<tr><td>01:00</td><td>Oil patch t≈13.5 s — enable the gate, approve the regrasp live</td></tr>"
                    "<tr><td>01:15</td><td>Switch to fixed-force baseline — watch the bottle drop</td></tr>"
                    "<tr><td>01:30</td><td>Benchmark lab — KPI tiles: latency, drop, crush, regrasp</td></tr>"
                    "</tbody></table></div><div class='ss-kpi-sub' style='margin-top:6px'>Capture with Windows Game Bar "
                    "(Win+G) or OBS Studio → MP4. Frames also export as SVG from the live console.</div></div>",
                    unsafe_allow_html=True)

st.markdown("<div class='ss-foot'>SlipSaver · B-02 · tactile slip detection &amp; in-hand regrasp recovery · "
            "seeded simulation targets — real-world results depend on sensors &amp; integration</div>",
            unsafe_allow_html=True)