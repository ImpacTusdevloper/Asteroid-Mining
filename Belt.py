"""Asteroid Belt Prospector - v3

pip install moderngl numpy imgui-bundle
python belt.py [N]            (default 200000)
python belt.py 300000 --seed 23 --belt-scale 1.2
python belt.py --preset dense

Mouse:  RMB-drag look | wheel speed (free) / zoom (orbit) | LMB select | double-click fly-to
Keys:   WASD/QE move | Shift fast, Ctrl slow | F fly to selected | Esc release/deselect | Space pause

Rendering LOD (all on the GPU, one draw call per layer):
  < 1 px   -> blurred dust haze (no individual dots, so no "snow")
  >= 1 px  -> stable instanced asteroid mesh with per-body shape and material variation
  selected -> high-density rock mesh with per-body archetypes and procedural craters
  X-Ray    -> ray-marched subsurface view
  planets  -> analytic ray-traced spheres with procedural surfaces (+ Saturn rings)
"""
import os
os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")

import sys
import math
import time
import argparse
import threading
import queue
import numpy as np
import moderngl
from imgui_bundle import imgui, hello_imgui


def parse_args():
    p = argparse.ArgumentParser(description="Asteroid Belt Prospector")
    p.add_argument("count", nargs="?", type=int, default=200_000, help="number of asteroids to generate (minimum 5)")
    p.add_argument("--seed", type=int, default=7, help="random seed for the belt")
    p.add_argument("--belt-scale", type=float, default=1.0, help="scale the full belt radius; 1.0 = stock belt")
    p.add_argument("--preset", choices=["balanced", "dense", "wide"], default="balanced",
                   help="tune the belt density / spacing and visual feel")
    args = p.parse_args()
    if args.count < 5:
        p.error("count must be at least 5")
    if not math.isfinite(args.belt_scale) or args.belt_scale <= 0:
        p.error("--belt-scale must be a finite number greater than 0")
    if args.preset == "dense":
        args.count = max(120_000, int(args.count * 1.35))
    elif args.preset == "wide":
        args.belt_scale = max(args.belt_scale, 1.2)
    return args


ARGS = argparse.Namespace(count=200_000, seed=7, belt_scale=1.0, preset="balanced")
N = ARGS.count
MSAA = 4
TAU = 2 * math.pi

# =====================================================================
#  DATA MODEL  (numbers follow Asteroid_belt_research.pdf; metal % = LOW confidence)
# =====================================================================
TYPE_NAMES = ["C-type (carbonaceous)", "S-type (silicaceous)", "M-type (metallic)"]
TYPE_SHORT = ["C", "S", "M"]
TYPE_COL = [(0.30, 0.55, 0.95), (0.95, 0.65, 0.25), (0.20, 1.00, 0.80)]
RHO_METAL, RHO_SILICATE, RHO_C = 7.5, 3.3, 2.4          # g/cc grain densities
PRICE = dict(fe=120.0, ni=16_000.0, co=30_000.0, pgm=32_000_000.0)   # rough $/tonne
BELT_INNER = 2.1
BELT_OUTER = 3.65
GAPS = [(2.06, .025), (2.50, .035), (2.82, .030), (2.95, .025), (3.27, .035), (3.52, .025)]  # Kirkwood gaps

# name, type(0=C,1=S,2=M), a(AU), e, incl(deg), diameter(km)  - Vesta (V) shown as S-class, Pallas (B) as C-class
NAMED = [
    ("1 Ceres", 0, 2.767, 0.079, 10.6, 939),
    ("4 Vesta", 1, 2.362, 0.089, 7.1, 525),
    ("2 Pallas", 0, 2.772, 0.231, 34.8, 512),
    ("10 Hygiea", 0, 3.142, 0.115, 3.8, 434),
    ("16 Psyche", 2, 2.924, 0.134, 3.1, 223),
]
# name, orbit radius (AU), start phase, EXAGGERATED render radius (AU)
PLANETS = [
    ("Mercury", 0.387, 0.5, 0.020),
    ("Venus", 0.723, 2.6, 0.034),
    ("Earth", 1.000, 1.0, 0.036),
    ("Mars", 1.524, 4.2, 0.026),
    ("Jupiter", 5.203, 2.0, 0.150),
    ("Saturn", 9.537, 5.0, 0.125),
]


def planet_positions(t):
    out = np.zeros((len(PLANETS), 3))
    for k, (_, a, ph, _) in enumerate(PLANETS):
        th = ph + TAU * t / a ** 1.5
        out[k] = (a * math.cos(th), 0.0, a * math.sin(th))
    return out


def delta_v(a, e, inc):
    """Rough Earth->asteroid dv (km/s): Hohmann in + out, plane change, eccentricity penalty."""
    ve = 29.78
    dv1 = ve * (np.sqrt(2 * a / (1 + a)) - 1)
    va = ve / np.sqrt(a)
    dv2 = va * (1 - np.sqrt(2 / (1 + a)))
    return dv1 + dv2 + 2 * va * np.sin(inc / 2) + 0.8 * va * e


class Belt:
    def __init__(self, n, seed=7, belt_scale=1.0):
        if n < len(NAMED):
            raise ValueError(f"n must be at least {len(NAMED)} to include the named asteroids")
        if not math.isfinite(float(belt_scale)) or belt_scale <= 0:
            raise ValueError("belt_scale must be a finite number greater than 0")
        self.belt_scale = float(belt_scale)
        inner = BELT_INNER * self.belt_scale
        outer = BELT_OUTER * self.belt_scale
        rng = np.random.default_rng(seed)
        k = len(NAMED)
        a = rng.uniform(inner, outer, int(n * 1.35))
        for c, w in [(c * self.belt_scale, w * self.belt_scale) for c, w in GAPS]:
            a = a[np.abs(a - c) > w]
        a = a[: n - k]
        m = len(a)
        e = np.clip(rng.rayleigh(0.08, m), 0, 0.32)
        inc = np.clip(rng.rayleigh(0.16, m), 0, math.radians(26))
        # type depends on distance: S inner, C outer, M ~8% everywhere (75/17/8 overall)
        x = (a - inner) / (outer - inner)
        u = rng.random(m)
        typ = np.where(u < 0.08, 2, np.where(u < 0.08 + 0.62 * (1 - x) ** 2.2, 1, 0))
        D = np.clip((1 - rng.random(m)) ** (-1 / 1.9), 1, 300)      # top-heavy power law, >=1 km

        a = np.r_[[q[2] * self.belt_scale for q in NAMED], a]
        e = np.r_[[q[3] for q in NAMED], e]
        inc = np.r_[[math.radians(q[4]) for q in NAMED], inc]
        typ = np.r_[[q[1] for q in NAMED], typ].astype(int)
        D = np.r_[[q[5] for q in NAMED], D].astype(float)
        n = len(a)
        node, w, phase = rng.uniform(0, TAU, (3, n))

        # --- composition -------------------------------------------------
        por = np.where(D < 150, rng.uniform(0.05, 0.40, n), rng.uniform(0.0, 0.10, n))
        vm = rng.uniform(0.30, 0.60, n)                              # Psyche-like metal volume fraction
        metal = np.select(
            [typ == 2, typ == 1],
            [vm * RHO_METAL / (vm * RHO_METAL + (1 - vm) * RHO_SILICATE), rng.uniform(0.03, 0.10, n)],
            rng.uniform(0.002, 0.02, n))                             # S ~10x less than M, C least
        grain = np.select([typ == 2, typ == 1], [vm * RHO_METAL + (1 - vm) * RHO_SILICATE, RHO_SILICATE], RHO_C)
        self.rho = grain * (1 - por) * 1000                          # kg/m3
        self.mass = self.rho * 4 / 3 * math.pi * (D * 500) ** 3      # kg
        f_ni = rng.uniform(0.08, 0.10, n)
        f_co = rng.uniform(0.004, 0.008, n)
        f_pgm = np.clip(np.exp(rng.normal(np.log(4e-4), 0.8, n)), 2e-5, 1e-2)
        f_fe = 1 - f_ni - f_co - f_pgm
        self.metal, self.f_fe, self.f_ni, self.f_co, self.f_pgm = metal, f_fe, f_ni, f_co, f_pgm
        self.ore_value = metal * (f_fe * PRICE["fe"] + f_ni * PRICE["ni"] + f_co * PRICE["co"] + f_pgm * PRICE["pgm"])
        self.dv = delta_v(a, e, inc)
        score = self.ore_value * (1 + np.log10(D)) * np.exp(-self.dv / 3.0)
        order = np.argsort(score)
        rank = np.empty(n)
        rank[order] = np.arange(n) / (n - 1)
        self.score, self.rank = score, rank
        self.typ, self.D, self.a, self.e, self.inc = typ, D, a, e, inc

        # --- orbit basis (perifocal axes), ecliptic = XZ plane --------------
        cO, sO, cw, sw, ci, si = np.cos(node), np.sin(node), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
        P = np.stack([cw * cO - sw * ci * sO, cw * sO + sw * ci * cO, sw * si], 1)[:, [0, 2, 1]]
        Q = np.stack([-sw * cO - cw * ci * sO, -sw * sO + cw * ci * cO, cw * si], 1)[:, [0, 2, 1]]
        key = (a - inner) / (outer - inner) + rng.normal(0, 0.02, n)                             # radial scan sweep order
        key = (key - key.min()) / (key.max() - key.min())
        self.key = key
        # columns: a e phase type | P(3) | Q(3) | D metal rank key
        self.g = np.column_stack([a, e, phase, typ, P, Q, D, metal, rank, key]).astype("f4")
        self.names = {i: q[0] for i, q in enumerate(NAMED)}

    def name(self, i):
        return self.names.get(i, f"AST-{i:06d}")


def kepler_pos(g, t, idx=None):
    s = g if idx is None else g[np.atleast_1d(idx)]
    a, e, ph = s[:, 0].astype("f8"), s[:, 1].astype("f8"), s[:, 2].astype("f8")
    n = t * a ** -1.5
    M = ph + TAU * (n - np.floor(n))
    E = M.copy()
    for _ in range(6):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    xp, yp = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)
    return s[:, 4:7] * xp[:, None] + s[:, 7:10] * yp[:, None]


def orbit_points(g, i, n=257):
    E = np.linspace(0, TAU, n)
    a, e = float(g[i, 0]), float(g[i, 1])
    xp, yp = a * (np.cos(E) - e), a * np.sqrt(1 - e * e) * np.sin(E)
    return (g[i, 4:7][None] * xp[:, None] + g[i, 7:10][None] * yp[:, None]).astype("f4")


def vis_radius(D):
    return 3.2e-4 * D ** 0.56          # base render radius in AU (x asteroid-size slider)


# =====================================================================
#  BACKGROUND WORKER THREAD (Asynchronous target ranking & fleet logic)
# =====================================================================
class BeltWorker(threading.Thread):
    def __init__(self, belt):
        super().__init__(daemon=True)
        self.belt = belt
        self.lock = threading.Lock()
        self.running = True

        # Input states
        self.scan = 0.0
        self.tflags = [True, True, True]
        self.cut_pct = 0.0
        self.sim_time = 0.0
        self.dirty = True

        # Output states
        self.top_indices = []
        self.top_orbits = []
        self.probes = []
        self.probe_counter = 0
        self._new_probes = queue.Queue()

    def request_probe(self, target_idx):
        self._new_probes.put(target_idx)

    def sync_inputs(self, scan, tflags, cut_pct, sim_time):
        with self.lock:
            if abs(self.scan - scan) > 0.003 or self.tflags != list(tflags) or abs(self.cut_pct - cut_pct) > 0.1:
                self.scan = scan
                self.tflags = list(tflags)
                self.cut_pct = cut_pct
                self.dirty = True
            self.sim_time = sim_time

    def get_results(self):
        with self.lock:
            return list(self.top_indices), list(self.top_orbits), [dict(p) for p in self.probes]

    def run(self):
        while self.running:
            # 1. Process new probe requests
            while not self._new_probes.empty():
                tgt = self._new_probes.get()
                self.probe_counter += 1
                val = float(self.belt.ore_value[tgt] * 10000.0)
                dist = float(self.belt.a[tgt])
                transit_yr = float(0.8 + 0.45 * dist)
                probe = {
                    "id": f"MINER-{self.probe_counter:03d}",
                    "target": tgt,
                    "name": self.belt.name(tgt),
                    "launch_t": self.sim_time,
                    "transit_yr": transit_yr,
                    "dv": float(self.belt.dv[tgt]),
                    "val": val,
                    "progress": 0.0,
                    "status": "EN ROUTE"
                }
                with self.lock:
                    self.probes.append(probe)

            # 2. Update existing probes
            with self.lock:
                for p in self.probes:
                    dt = self.sim_time - p["launch_t"]
                    prog = max(0.0, min(1.0, dt / max(0.1, p["transit_yr"])))
                    p["progress"] = prog
                    if prog >= 1.0:
                        p["status"] = "EXTRACTING ORE"

            # 3. Recompute top targets if scan or filter changed
            if self.dirty:
                with self.lock:
                    s = self.scan
                    tf = list(self.tflags)
                    cut = self.cut_pct
                    self.dirty = False

                mask = np.array([1.0 if f else 0.0 for f in tf])
                valid = (self.belt.g[:, 13] < s) & mask[self.belt.typ].astype(bool) & (self.belt.g[:, 12] >= cut / 100.0)
                k = min(10, int(valid.sum()))
                if k == 0:
                    top = []
                else:
                    sc = np.where(valid, self.belt.score, -1.0)
                    idx = np.argpartition(-sc, k - 1)[:k]
                    top = idx[np.argsort(-sc[idx])].tolist()

                orbits = [orbit_points(self.belt.g, i) for i in top]
                with self.lock:
                    self.top_indices = top
                    self.top_orbits = orbits

            time.sleep(0.016)


# =====================================================================
#  CAMERA MATH
# =====================================================================
class Cam:
    pass


def make_cam(eye, fwd, fov_deg, aspect, near=1e-5, far=400.0):
    c = Cam()
    f = 1 / math.tan(math.radians(fov_deg) / 2)
    proj = np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]], "f8")
    s = np.cross(fwd, [0, 1, 0])
    s /= np.linalg.norm(s)
    u = np.cross(s, fwd)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = s, u, -fwd
    vr = view.copy()
    view[:3, 3] = -view[:3, :3] @ eye
    c.mvp, c.vp_rot = proj @ view, proj @ vr
    c.eye, c.fwd, c.right, c.up = np.asarray(eye, "f8"), fwd, s, u
    c.tanf, c.aspect, c.f = 1 / f, aspect, f
    return c


def mat_bytes(m):
    return np.asarray(m, "f4").T.tobytes()


# =====================================================================
#  SHADERS
# =====================================================================
NOISE = """
float hash13(vec3 p3){ p3 = fract(p3 * .1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
vec3 hash33(vec3 p3){ p3 = fract(p3 * vec3(.1031, .1030, .0973)); p3 += dot(p3, p3.yxz + 33.33); return fract((p3.xxy + p3.yxx) * p3.zyx); }
float hash11(float p){ p = fract(p * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
float smin(float a, float b, float k){
  float h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h*h*k*(1.0/4.0);
}
float vnoise(vec3 p){
  vec3 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
  return mix(mix(mix(hash13(i),hash13(i+vec3(1,0,0)),f.x), mix(hash13(i+vec3(0,1,0)),hash13(i+vec3(1,1,0)),f.x), f.y),
             mix(mix(hash13(i+vec3(0,0,1)),hash13(i+vec3(1,0,1)),f.x), mix(hash13(i+vec3(0,1,1)),hash13(i+vec3(1,1,1)),f.x), f.y), f.z);
}
float fbmN(vec3 p, int oct){ float s = 0.0, a = 0.5; for (int i = 0; i < oct; i++) { s += a*vnoise(p); p = p*2.03 + vec3(17.1, 9.2, 5.3); a *= 0.5; } return s; }
float fbm(vec3 p){ return fbmN(p, 4); }
mat3 rotYm(float a){ float c = cos(a), s = sin(a); return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c); }
mat3 rotXm(float a){ float c = cos(a), s = sin(a); return mat3(1.0, 0.0, 0.0, 0.0, c, s, 0.0, -s, c); }
vec3 rotY(vec3 v, float a){ return rotYm(a) * v; }
"""

# ---- shared vertex stage: orbit -> position + colour logic (used by rocks and haze) ----
V_AST = """
#version 330
in vec4 orb;    // a, e, phase, type
in vec3 P;
in vec3 Q;
in vec4 props;  // D km, metal frac, rank, scan key
uniform float t; uniform int mode; uniform vec3 tmask; uniform float cut; uniform float scan;
uniform float gain; uniform int sel; uniform vec3 sel_pos; uniform vec3 origin;
out vec3 vPos; out vec4 vInfo; out float vHide; out vec3 vCol; out float vBr; out float vSel; out float vId; out float vTyp;
vec3 heat(float x){
  x = clamp(x, 0.0, 1.0);
  vec3 c0 = vec3(0.05,0.10,0.45), c1 = vec3(0.0,0.75,0.8), c2 = vec3(1.0,0.85,0.2), c3 = vec3(1.0,0.95,0.9);
  if (x < 0.33) return mix(c0, c1, x/0.33);
  if (x < 0.66) return mix(c1, c2, (x-0.33)/0.33);
  return mix(c2, c3, (x-0.66)/0.34);
}
void main(){
  int ty = int(orb.w + 0.5);
  float rank = props.z;
  vHide = (tmask[ty] < 0.5 || rank < cut) ? 1.0 : 0.0;
  vPos = vec3(0.0); vInfo = props; vCol = vec3(0.0); vBr = 0.0; vSel = 0.0; vId = float(gl_VertexID); vTyp = orb.w;
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
  if (vHide > 0.5) return;
  bool is_selected = (gl_VertexID == sel && sel >= 0);
  if (is_selected) {
    vPos = sel_pos;
    vSel = 1.0;
  } else {
    float a = orb.x, e = orb.y;
    float nn = t * pow(a, -1.5);
    float M = mod(orb.z + 6.2831853 * fract(nn), 6.2831853);
    float E = M;
    for (int i = 0; i < 6; i++) E -= (E - e*sin(E) - M) / (1.0 - e*cos(E));
    vPos = P * (a*(cos(E)-e)) + Q * (a*sqrt(1.0-e*e)*sin(E));
  }
  vPos -= origin;
  bool scanned = props.w < scan;
  float fresh = scanned ? 1.0 - clamp((scan - props.w)/0.02, 0.0, 1.0) : 0.0;
  vec3 base; float br = 1.0;
  if (!scanned) { base = vec3(0.30,0.30,0.38); br = 0.30; }
  else if (mode == 0) {
    base = vec3(1.0);
    br = (ty == 2) ? 1.35 : ((ty == 1) ? 1.05 : 0.85);
  }
  else if (mode == 1) {
    if (ty == 0) base = vec3(0.25, 0.55, 0.95);
    else if (ty == 1) base = vec3(0.95, 0.65, 0.22);
    else { base = vec3(0.15, 0.98, 0.82); br = 1.5; }
  }
  else if (mode == 2) { base = heat(sqrt(props.y/0.8)); br = 0.6 + 0.9*props.y; }
  else {
    base = heat(pow(rank, 3.0)); br = mix(0.35, 1.0, rank);
    if (rank > 0.99) br = 3.0;
  }
  if (gl_VertexID == sel) vSel = 1.0;
  vCol = mix(base, vec3(1.0), fresh);
  vBr = br * gain * (1.0 + 2.5*fresh);
}
"""

# ---- stable instanced asteroid surface mesh ----
V_MESH = """
#version 330
in vec3 unit_pos;
in vec3 unit_normal;
in vec4 orb;
in vec3 P;
in vec3 Q;
in vec4 props;
uniform mat4 mvp;
uniform float t;
uniform float clock;
uniform float focal;
uniform float H;
uniform float rscale;
uniform int mode;
uniform vec3 tmask;
uniform float cut;
uniform float scan;
uniform float gain;
uniform int sel;
uniform int base_instance;
uniform int skip_selected;
uniform vec3 eye;
uniform vec3 sel_pos;
out vec3 vNormal;
out vec3 vLocal;
out vec3 vWorldPos;
out vec3 vLight;
out vec3 vColor;
out float vBrightness;
out float vMetal;
out float vType;
out float vId;
out vec4 vSurface;
out float vSelected;
out float vVisible;
out float vAlpha;
out float vPixels;
""" + NOISE + """
vec3 heat(float x) {
  x = clamp(x, 0.0, 1.0);
  vec3 c0 = vec3(0.05,0.10,0.45), c1 = vec3(0.0,0.75,0.8);
  vec3 c2 = vec3(1.0,0.85,0.2), c3 = vec3(1.0,0.95,0.9);
  if (x < 0.33) return mix(c0, c1, x/0.33);
  if (x < 0.66) return mix(c1, c2, (x-0.33)/0.33);
  return mix(c2, c3, (x-0.66)/0.34);
}
float raySphereExit(vec3 direction, vec3 center, float radius) {
  float projection = dot(direction, center);
  float discriminant = projection * projection - dot(center, center) + radius * radius;
  return discriminant > 0.0 ? projection + sqrt(discriminant) : 0.0;
}
void main() {
  int id = gl_InstanceID + base_instance;
  int ty = int(orb.w + 0.5);
  vId = float(id);
  vType = orb.w;
  vMetal = props.y;
  vSelected = float(id == sel && sel >= 0);
  vVisible = (tmask[ty] > 0.5 && props.z >= cut) ? 1.0 : 0.0;
  if (skip_selected != 0 && id == sel) vVisible = 0.0;
  vAlpha = 1.0;
  vPixels = 0.0;
  vColor = vec3(0.0);
  vBrightness = 0.0;
  vNormal = unit_normal;
  vLocal = unit_pos;
  vLight = vec3(0.0, 1.0, 0.0);
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  if (vVisible < 0.5) return;

  float a = orb.x, e = orb.y;
  float nn = t * pow(a, -1.5);
  float M = mod(orb.z + 6.2831853 * fract(nn), 6.2831853);
  float E = M;
  for (int i = 0; i < 6; i++) E -= (E - e*sin(E) - M) / (1.0 - e*cos(E));
  vec3 center = P * (a*(cos(E)-e)) + Q * (a*sqrt(1.0-e*e)*sin(E));
  if (vSelected > 0.5) center = sel_pos;

  float h1 = hash11(float(id) + 1.0);
  float h2 = hash11(float(id) + 18.3);
  float h3 = hash11(float(id) + 52.7);
  float h4 = hash11(float(id) + 92.1);
  vSurface = vec4(h1, h2, h3, h4);
  float big = smoothstep(250.0, 700.0, props.x);
  float rotHours = max(2.2, 3.6 * pow(max(props.x, 1.0) / 100.0, 0.4));
  float spin = mod(clock * (6.2831853 / (rotHours * 3600.0)), 6.2831853) + h2 * 6.2831853;
  mat3 R = rotYm(spin) * rotXm((h3 - 0.5) * 2.4);
  int archetype = int(hash11(float(id) + 138.9) * 6.0);
  if (big > 0.5 && archetype == 0) archetype = 4;
  vec3 stretch;
  if (archetype == 0) stretch = vec3(1.02 + 0.12*h1, 0.90 + 0.10*h2, 0.88 + 0.12*h3);
  else if (archetype == 1) stretch = vec3(1.04 + 0.10*h1, 0.82 + 0.10*h2, 1.00 + 0.12*h3);
  else if (archetype == 2) stretch = vec3(1.16 + 0.12*h1, 0.94 + 0.10*h2, 0.82 + 0.12*h3);
  else if (archetype == 3) stretch = vec3(1.20 + 0.16*h1, 0.90 + 0.12*h2, 0.78 + 0.12*h3);
  else if (archetype == 4) stretch = vec3(1.36 + 0.16*h1, 0.76 + 0.12*h2, 0.86 + 0.12*h3);
  else stretch = vec3(1.10 + 0.10*h1, 0.50 + 0.08*h2, 1.02 + 0.12*h3);
  stretch = mix(stretch, vec3(1.0), big * 0.38);
  vec3 shaped = unit_pos;
  vec3 shapeNormal = unit_normal;
  float phase = h4 * 6.2831853;
  float deform = mix(1.0, 0.62, big);
  if (archetype == 0) {
    float offsetA = 0.44 + 0.08*h3;
    float offsetB = 0.40 + 0.10*h4;
    vec3 centerA = vec3(offsetA, 0.0, 0.0), centerB = vec3(-offsetB, 0.0, 0.0);
    float radiusA = 0.68 + 0.06*h1, radiusB = 0.60 + 0.06*h2;
    float lobeA = raySphereExit(unit_pos, centerA, radiusA);
    float lobeB = raySphereExit(unit_pos, centerB, radiusB);
    shaped *= max(lobeA, lobeB);
    shapeNormal = lobeA > lobeB
      ? normalize(unit_pos * lobeA - centerA) / radiusA
      : normalize(unit_pos * lobeB - centerB) / radiusB;
  } else if (archetype == 1) {
    float ridge = (0.34 + 0.18*h4) * exp(-abs(unit_pos.y) * 4.5);
    shaped *= 1.0 + ridge * deform;
  } else if (archetype == 2) {
    vec3 facetA = normalize(vec3(h1 - 0.5, h2 - 0.5, h3 - 0.5));
    vec3 facetB = normalize(vec3(h4 - 0.5, h1 - 0.5, h2 - 0.5));
    facetB = normalize(facetB - facetA * dot(facetA, facetB));
    float cutA = mix(0.66, 0.78, h3);
    float cutB = mix(0.70, 0.82, h4);
    float dotA = dot(unit_pos, facetA);
    float dotB = dot(unit_pos, facetB);
    float planeA = abs(dotA), planeB = abs(dotB);
    float radial = min(1.0, cutA / max(planeA, 1e-5));
    radial = min(radial, cutB / max(planeB, 1e-5));
    shaped *= mix(1.0, radial, deform);
    if (planeA / cutA > 1.0 && planeA / cutA >= planeB / cutB) shapeNormal = sign(dotA) * facetA;
    else if (planeB / cutB > 1.0) shapeNormal = sign(dotB) * facetB;
  } else if (archetype == 3) {
    shaped += vec3(sin(unit_pos.z * 1.6 + phase), cos(unit_pos.x * 1.4 + phase * 1.3),
                   sin(unit_pos.y * 1.5 + phase * 1.7)) * (0.17 * deform);
  } else if (archetype == 4) {
    shaped += vec3(sin(unit_pos.z * 2.2 + phase), cos(unit_pos.x * 2.0 + phase * 1.4),
                   sin(unit_pos.y * 2.4 + phase * 1.7)) * (0.12 * deform);
  } else {
    shaped.y *= mix(0.86, 0.96, h4);
    shaped.x += 0.10 * sin(unit_pos.z * 2.4 + phase) * deform;
  }
  float rough = (0.055 + 0.10 * h4) *
    sin(dot(unit_pos, vec3(2.1 + 0.8*h1, 2.5 + 0.9*h2, 3.0 + h3)) + phase)
    + 0.04 * sin(dot(unit_pos, vec3(3.1 + h3, 3.7 + h1, 2.8 + h2)) + phase * 1.7);
  shaped *= stretch * (1.0 + rough * deform);
  vec3 local = R * shaped;
  float radius = rscale * 3.2e-4 * pow(props.x, 0.56);
  vec4 centerClip = mvp * vec4(center, 1.0);
  if (centerClip.w <= 1e-5 || centerClip.z < -centerClip.w || centerClip.z > centerClip.w) return;
  float pixels = radius * focal / centerClip.w * H * 0.5;
  vPixels = pixels;
  if (pixels < 0.7 && vSelected < 0.5) return;
  vAlpha = (vSelected > 0.5) ? 1.0 : smoothstep(0.4, 0.85, pixels);
  if (vSelected > 0.5 && pixels < 1.5) {
    radius *= 1.5 / max(pixels, 1e-5);
  }
  vec3 world = center + local * radius;
  gl_Position = mvp * vec4(world, 1.0);
  vNormal = normalize(R * (shapeNormal / stretch));
  vLocal = local;
  vWorldPos = world;
  vLight = normalize(-center);

  bool scanned = props.w < scan;
  float fresh = scanned ? 1.0 - clamp((scan - props.w) / 0.02, 0.0, 1.0) : 0.0;
  if (!scanned) {
    vColor = vec3(0.30);
    vBrightness = 0.36 + 0.30 * h2;
  } else if (mode == 0) {
    vColor = vec3(1.0);
    vBrightness = (ty == 2) ? 1.35 : ((ty == 1) ? 1.05 : 0.85);
  } else if (mode == 1) {
    vColor = (ty == 0) ? vec3(0.25,0.55,0.95) :
             (ty == 1) ? vec3(0.95,0.65,0.22) : vec3(0.15,0.98,0.82);
    vBrightness = (ty == 2) ? 1.5 : 1.0;
  } else if (mode == 2) {
    vColor = heat(sqrt(props.y / 0.8));
    vBrightness = 0.6 + 0.9 * props.y;
  } else {
    vColor = heat(pow(props.z, 3.0));
    vBrightness = (props.z > 0.99) ? 3.0 : mix(0.35, 1.0, props.z);
  }
  vColor = mix(vColor, vec3(1.0), fresh);
  vBrightness *= gain * (1.0 + 2.5 * fresh);
}
"""

F_MESH = """
#version 330
in vec3 vNormal;
in vec3 vLocal;
in vec3 vWorldPos;
in vec3 vLight;
in vec3 vColor;
in float vBrightness;
in float vMetal;
in float vType;
in float vId;
in vec4 vSurface;
in float vSelected;
in float vVisible;
in float vAlpha;
in float vPixels;
uniform vec3 eye;
uniform int mode;
layout(location = 0) out vec4 f;
layout(location = 1) out uint fId;
""" + NOISE + """
float craterLayer(vec3 p, float scale, vec3 seedOffset, float radiusScale, float density) {
  vec3 g = p * scale + seedOffset;
  vec3 cell = floor(g), f = fract(g);
  float footprint = max(length(dFdx(g)), length(dFdy(g)));
  float height = 0.0;
  for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        vec3 offset = vec3(float(x), float(y), float(z));
        vec3 h = hash33(cell + offset);
        if (h.z < density) continue;
        vec3 delta = offset + vec3(0.2) + 0.6 * h - f;
        float radius = (0.18 + 0.28 * h.x) * radiusScale;
        float craterDistance = length(delta) / radius;
        float bowl = -0.85 * max(1.0 - craterDistance * craterDistance, 0.0)
          * (1.0 - smoothstep(0.94, 1.06, craterDistance));
        float rim = 0.22 * exp(-pow((craterDistance - 0.88) / 0.08, 2.0));
        float profile = bowl + rim;
        float detailFade = 1.0 - smoothstep(0.55, 1.25, footprint / radius);
        height += profile * detailFade * radius * 0.55 / scale;
      }
  return height;
}
void main() {
  if (vVisible < 0.5) discard;
  vec3 n = normalize(vNormal);
  vec3 l = normalize(vLight);
  vec3 viewDir = normalize(eye - vWorldPos);
  int ty = int(vType + 0.5);
  vec3 seedOffset = vSurface.xyz * 71.3 + vec3(vSurface.w * 29.7, vSurface.x * 13.1, vSurface.y * 47.9);
  float grainScale = mix(2.8, 6.2, vSurface.x);
  float grain = fbmN(vLocal * grainScale + seedOffset, 3);
  float height = 0.0;
  if (vPixels > 10.0) {
    float craterDensity = mix(0.34, 0.66, vSurface.w);
    float craterRadius = mix(0.78, 1.24, vSurface.z);
    height += smoothstep(10.0, 18.0, vPixels) *
      craterLayer(vLocal, 7.0, seedOffset, craterRadius, craterDensity);
    if (vPixels > 28.0)
      height += smoothstep(28.0, 45.0, vPixels) *
        craterLayer(vLocal, 16.0, seedOffset + vec3(19.1, 7.7, 31.3), craterRadius, min(craterDensity + 0.04, 0.80));
    if (vPixels > 48.0)
      height += smoothstep(48.0, 72.0, vPixels) *
        craterLayer(vLocal, 34.0, seedOffset + vec3(43.7, 23.9, 11.3), craterRadius, min(craterDensity + 0.08, 0.84));
    if (vPixels > 105.0)
      height += smoothstep(105.0, 145.0, vPixels) *
        craterLayer(vLocal, 68.0, seedOffset + vec3(17.3, 59.1, 37.7), craterRadius, min(craterDensity + 0.12, 0.88));
    if (vPixels > 145.0)
      height += smoothstep(145.0, 190.0, vPixels) *
        craterLayer(vLocal, 96.0, seedOffset + vec3(61.7, 13.9, 47.3), craterRadius, min(craterDensity + 0.16, 0.92));
    if (vPixels > 200.0)
      height += smoothstep(200.0, 260.0, vPixels) *
        craterLayer(vLocal, 128.0, seedOffset + vec3(37.1, 83.3, 19.7), craterRadius, min(craterDensity + 0.20, 0.95));
    if (vPixels > 280.0)
      height += smoothstep(280.0, 360.0, vPixels) *
        craterLayer(vLocal, 192.0, seedOffset + vec3(71.3, 29.7, 53.1), craterRadius, min(craterDensity + 0.24, 0.97));
    if (vPixels > 390.0)
      height += smoothstep(390.0, 500.0, vPixels) *
        craterLayer(vLocal, 256.0, seedOffset + vec3(23.7, 97.1, 41.9), craterRadius, min(craterDensity + 0.28, 0.98));
    vec3 dpdx = dFdx(vLocal), dpdy = dFdy(vLocal);
    float slopeX = dFdx(height) / max(length(dpdx), 1e-5);
    float slopeY = dFdy(height) / max(length(dpdy), 1e-5);
    vec3 tangentX = normalize(dpdx - n * dot(n, dpdx));
    vec3 tangentY = normalize(dpdy - n * dot(n, dpdy));
    n = normalize(n - 0.55 * (tangentX * slopeX + tangentY * slopeY));
  }
  vec3 natural;
  if (ty == 0) {
    vec3 charcoal = mix(vec3(0.055,0.060,0.065), vec3(0.20,0.16,0.13), grain);
    float flecks = smoothstep(0.68, 0.82, fbmN(vLocal * (10.0 + 8.0 * vSurface.y) + seedOffset, 2));
    natural = mix(charcoal, vec3(0.34,0.31,0.27), flecks * 0.35);
  } else if (ty == 1) {
    vec3 silicate = mix(vec3(0.30,0.27,0.23), vec3(0.66,0.43,0.25), grain);
    float veins = smoothstep(0.58, 0.77, fbmN(vLocal * (5.0 + 5.0 * vSurface.y) + seedOffset * 1.7, 3));
    natural = mix(silicate, vec3(0.70,0.34,0.17), veins * mix(0.25, 0.62, vSurface.z));
  } else {
    vec3 iron = mix(vec3(0.23,0.25,0.28), vec3(0.72,0.66,0.55), grain);
    natural = mix(iron, vec3(0.38,0.25,0.16),
      smoothstep(0.55,0.8,fbmN(vLocal * (7.0 + 6.0 * vSurface.y) + seedOffset, 2)) * 0.46);
  }
  vec3 bodyTint;
  if (ty == 0) bodyTint = mix(vec3(0.68, 0.78, 1.12), vec3(1.38, 1.06, 0.74), vSurface.x);
  else if (ty == 1) bodyTint = mix(vec3(0.78, 0.92, 1.08), vec3(1.40, 0.92, 0.62), vSurface.x);
  else bodyTint = mix(vec3(0.70, 0.82, 1.18), vec3(1.34, 1.06, 0.72), vSurface.x);
  natural *= bodyTint * mix(0.78, 1.24, vSurface.y);
  vec3 base = mode == 0 ? natural :
    (mode == 1 ? mix(natural * 0.35, vColor, 0.80) : vColor);
  base *= clamp(1.0 + height * 18.0, 0.58, 1.22) * (0.82 + 0.36 * grain);
  float ndl = max(dot(n, l), 0.0);
  float specPower = (ty == 2) ? mix(28.0, 72.0, vMetal) : 22.0;
  float specStrength = (ty == 2) ? mix(0.25, 0.9, vMetal) : 0.12;
  float spec = pow(max(dot(reflect(-l, n), viewDir), 0.0), specPower) * specStrength;
  float ao = clamp(0.82 + grain * 0.22 + height * 7.0, 0.55, 1.0);
  vec3 color = base * (0.11 + 0.95 * ndl) * ao + vec3(spec);
  color *= pow(max(vBrightness, 0.01), 0.7);
  f = vec4(color * vAlpha, vAlpha);
  fId = uint(vId + 1.0);
}
"""

# ---- rock pass: one screen-aligned quad per resolvable asteroid ----
G_ROCK = """
#version 330
layout(points) in;
layout(triangle_strip, max_vertices = 4) out;
in vec3 vPos[]; in vec4 vInfo[]; in float vHide[]; in vec3 vCol[]; in float vBr[]; in float vSel[]; in float vId[]; in float vTyp[];
uniform mat4 mvp; uniform float focal; uniform float aspect; uniform float H; uniform float rscale; uniform vec3 eye;
out vec2 uv; out vec3 gRo; out float gRw; out vec3 gL; out vec3 gCol; out float gBr; out float gSpx; out float gId;
out float gIll; out float gSel; out float gD; out float gMetal; out float gTyp;
void main(){
  if (vHide[0] > 0.5) return;
  vec3 pos = vPos[0];
  vec4 c = mvp * vec4(pos, 1.0);
  if (c.w < 1e-5 || c.z > c.w) return;
  float Rw = rscale * 3.2e-4 * pow(vInfo[0].x, 0.56);
  float s = Rw * focal / c.w;
  float spx = s * H * 0.5;
  bool selected = vSel[0] > 0.5;
  if (spx < 0.7 && !selected) return;                      // unresolved -> handled by the haze pass
  float m = max(1.75 * s, (selected ? 6.0 : 3.0) / H);
  vec2 n = c.xy / c.w;
  if (abs(n.x) > 1.0 + m / aspect || abs(n.y) > 1.0 + m) return;
  vec3 Lw = normalize(-pos);
  float ill = clamp(7.3 / dot(pos, pos), 0.4, 2.0);
  for (int i = 0; i < 4; i++) {
    vec2 k = vec2(float(i & 1), float(i >> 1)) * 2.0 - 1.0;
    uv = k; gRo = eye - pos; gRw = Rw; gL = Lw; gCol = vCol[0]; gBr = vBr[0]; gSpx = spx; gId = vId[0];
    gIll = ill; gSel = vSel[0]; gD = vInfo[0].x; gMetal = vInfo[0].y; gTyp = vTyp[0];
    gl_Position = vec4(c.xy + k * vec2(m / aspect, m) * c.w, c.z, c.w);
    EmitVertex();
  }
  EndPrimitive();
}
"""

F_ROCK = """
#version 330
in vec2 uv; in vec3 gRo; in float gRw; in vec3 gL; in vec3 gCol; in float gBr; in float gSpx; in float gId;
in float gIll; in float gSel; in float gD; in float gMetal; in float gTyp;
layout(location = 0) out vec4 f;
layout(location = 1) out uint fId;
uniform mat4 mvp; uniform vec3 eye; uniform vec2 res; uniform vec3 right; uniform vec3 up; uniform vec3 fwd;
uniform float tanf; uniform float aspect; uniform float clock; uniform int mode;
uniform float xray_slice; uniform float xray_gain;
""" + NOISE + """

int gArchetype;
vec3 gStretch; float gStretchMin;
vec3 gSeed; float gRough;
vec3 gLobeOff; float gLobeR2;
float gRidgeAmp;
vec3 gFacetN1, gFacetN2;
float gCraterDensity;
float gMajorBasin;
vec3 gBasinPos;

float map(vec3 p, int oct){
  float d;
  if (gArchetype == 0) {
    // Contact binary / peanut (Kleopatra / Toutatis)
    float d1 = (length((p - gLobeOff) / gStretch) - 0.72) * gStretchMin;
    float d2 = (length((p + gLobeOff) / (gStretch * gLobeR2)) - 0.58) * gStretchMin;
    d = smin(d1, d2, 0.40);
  } else if (gArchetype == 1) {
    // Top-shaped diamond with equatorial ridge (Bennu / Ryugu)
    float baseR = length(p / gStretch);
    float ridge = gRidgeAmp * exp(-abs(p.y) * 4.5);
    d = (baseR - (1.0 + ridge)) * gStretchMin;
  } else if (gArchetype == 2) {
    // Angular / chiseled fracture facets (Gaspra / Mathilde)
    float r = length(p / gStretch) - 0.96;
    float cut1 = dot(p, gFacetN1) - 0.76;
    float cut2 = dot(p, gFacetN2) - 0.76;
    d = max(r, max(cut1, cut2)) * gStretchMin;
  } else if (gArchetype == 3) {
    // Asymmetric irregular rubble pile
    vec3 pAsym = p + vec3(sin(p.z * 1.6), cos(p.x * 1.4), sin(p.y * 1.5)) * 0.16;
    d = (length(pAsym / gStretch) - 1.0) * gStretchMin;
  } else {
    // Classic oblong cratered potato
    d = (length(p / gStretch) - 1.0) * gStretchMin;
  }

  // Major impact basin
  if (gMajorBasin > 0.0) {
    float db = length(p - gBasinPos) - 0.62;
    d = max(d, -db * 0.52);
  }

  float h = fbmN(p * 1.30 + gSeed, oct);
  d -= gRough * (h - 0.47);
  return d * 0.62;
}

vec3 normalAt(vec3 p, int oct, float e){
  const vec2 k = vec2(1.0, -1.0);
  return normalize(k.xyy * map(p + k.xyy*e, oct) + k.yyx * map(p + k.yyx*e, oct) +
                   k.yxy * map(p + k.yxy*e, oct) + k.xxx * map(p + k.xxx*e, oct));
}

float craterLayer(vec3 p, float scale, vec3 seedOffset, float density) {
  vec3 g = p * scale + seedOffset;
  vec3 cell = floor(g), f = fract(g);
  float height = 0.0;
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec3 offset = vec3(float(x), float(y), float(z));
    vec3 h = hash33(cell + offset);
    if (h.z < density) continue;
    float radius = 0.18 + 0.28 * h.x;
    float craterDistance = length(offset + 0.1 + 0.8*h - f) / radius;
    float profile = craterDistance < 1.0
      ? -0.85 * (1.0 - craterDistance * craterDistance)
      : 0.42 * exp(-pow((craterDistance - 1.0) * 4.5, 2.0));
    height += profile * radius * 0.55 / scale;
  }
  return height;
}

float craterH(vec3 p, float spx) {
  float h = craterLayer(p, 2.2, gSeed * 0.37, gCraterDensity);
  h += smoothstep(12.0, 20.0, spx) *
    craterLayer(p, 5.5, gSeed * 0.37 + vec3(13.1, 7.7, 23.3), min(gCraterDensity + 0.04, 0.80));
  h += smoothstep(28.0, 44.0, spx) *
    craterLayer(p, 12.0, gSeed * 0.37 + vec3(43.7, 23.9, 11.3), min(gCraterDensity + 0.08, 0.84));
  h += smoothstep(62.0, 92.0, spx) *
    craterLayer(p, 26.0, gSeed * 0.37 + vec3(17.3, 59.1, 37.7), min(gCraterDensity + 0.12, 0.88));
  h += smoothstep(122.0, 174.0, spx) *
    craterLayer(p, 52.0, gSeed * 0.37 + vec3(61.7, 13.9, 47.3), min(gCraterDensity + 0.16, 0.92));
  h += smoothstep(230.0, 310.0, spx) *
    craterLayer(p, 96.0, gSeed * 0.37 + vec3(37.1, 83.3, 19.7), min(gCraterDensity + 0.20, 0.95));
  return h;
}

float softShadow(vec3 o, vec3 d, float spx){
  float res = 1.0, t = 0.03;
  int nsteps = 14;
  for (int i = 0; i < nsteps; i++) {
    float h = map(o + d*t, 2);
    res = min(res, 8.0 * h / t);
    t += clamp(h, 0.025, 0.30);
    if (res < 0.02 || t > 2.5) break;
  }
  return clamp(res, 0.0, 1.0);
}

float calcAO(vec3 p, vec3 n, float spx){
  float o = 0.0, sca = 1.0;
  int nsteps = 3;
  for (int i = 0; i < nsteps; i++) {
    float h = 0.04 + 0.14*float(i);
    o += (h - map(p + n*h, 2)) * sca;
    sca *= 0.65;
  }
  return clamp(1.0 - 1.5*o, 0.0, 1.0);
}

void main(){
  float spx = gSpx;
  if (gSel > 0.5 && spx < 1.5) {                       // selected but sub-pixel: bright marker dot
    f = vec4(vec3(6.0) * exp(-dot(uv, uv) * 4.0), 1.0); fId = uint(gId + 1.0); gl_FragDepth = 1.0; return;
  }

  float h1 = hash11(gId);
  float h2 = hash11(gId + 17.3);
  float h3 = hash11(gId + 51.7);
  float h4 = hash11(gId + 91.1);
  float h5 = hash11(gId + 137.9);
  float h6 = hash11(gId + 219.4);

  float rotHours = max(2.2, 3.6 * pow(max(gD, 1.0) / 100.0, 0.4));
  float spinRate = (mode == 4)
    ? ((gSel > 0.5) ? (6.2831853 / 600.0) : 0.0)
    : (6.2831853 / (rotHours * 3600.0));
  float spin = h2 * 6.2831853 + mod(clock * spinRate, 6.2831853);
  mat3 R = rotYm(spin) * rotXm((h3 - 0.5) * 2.4);
  mat3 Ri = transpose(R);

  float big = step(350.0, gD);
  gArchetype = (big > 0.5) ? 4 : int(h5 * 5.0);

  gStretch = mix(vec3(1.0, mix(0.55, 1.0, h2), mix(0.45, 0.9, h3)), vec3(1.0, 0.98, 0.96), big * 0.9);
  gStretchMin = min(gStretch.x, min(gStretch.y, gStretch.z));
  gSeed = vec3(h1 * 41.0, h2 * 57.0, h4 * 33.0);
  gRough = mix(0.38, 0.12, big);

  gLobeOff = vec3(0.40 + 0.25 * h3, 0.0, 0.0);
  gLobeR2 = 0.75 + 0.35 * h4;
  gRidgeAmp = 0.25 + 0.25 * h4;
  vec3 n1 = normalize(vec3(h1 - 0.5, h2 - 0.5, h3 - 0.5));
  vec3 n2 = normalize(vec3(h4 - 0.5, h5 - 0.5, h6 - 0.5));
  gFacetN1 = n1;
  gFacetN2 = normalize(n2 - n1 * dot(n1, n2));
  gCraterDensity = mix(0.35, 0.65, h6);
  gMajorBasin = (h3 > 0.65 && big < 0.5) ? 1.0 : 0.0;
  gBasinPos = normalize(vec3(h2 - 0.5, h4 - 0.5, h1 - 0.5)) * 0.85;

  vec2 ndc = gl_FragCoord.xy / res * 2.0 - 1.0;
  vec3 rdW = normalize(fwd + right * (ndc.x * tanf * aspect) + up * (ndc.y * tanf));
  vec3 ro = Ri * (gRo / gRw);
  vec3 rd = Ri * rdW;
  vec3 Lo = Ri * gL;

  float RB = 1.55;
  float tb = dot(ro, rd);
  float disc = tb*tb - (dot(ro, ro) - RB*RB);
  if (disc < 0.0) discard;
  float sq = sqrt(disc);
  float t_in = max(-tb - sq, 0.0), t_out = -tb + sq;

  // =========================================================================
  //  SCIENTIFIC X-RAY / SUBSURFACE TOMOGRAPHY (mode == 4)
  //  Zero surface ray-march overhead: volumetric absorption & isotope emission
  // =========================================================================
  if (mode == 4) {
    if (t_out <= t_in) discard;

    // Keep the cut plane fixed to the asteroid's local axes, not the camera.
    bool cut_face = false;
    if (xray_slice < 0.95) {
      vec3 sliceNormal = vec3(0.0, 0.0, 1.0);
      float sliceDenom = dot(rd, sliceNormal);
      float sliceOrigin = dot(ro, sliceNormal);
      if (abs(sliceDenom) > 1e-4) {
        float t_slice = (xray_slice - sliceOrigin) / sliceDenom;
        if (sliceDenom > 0.0) {
          t_in = max(t_in, t_slice);
        } else {
          t_out = min(t_out, t_slice);
        }
      } else if (sliceOrigin < xray_slice) {
        discard;
      }
      if (t_out <= t_in) discard;
      if (t_in > max(-tb - sq, 0.0) + 0.002) cut_face = true;
    }

    // Keep the selected body's integration rate fixed to avoid LOD popping while zooming.
    int nsteps = (gSel > 0.5) ? 96 : 12;
    float dt = (t_out - t_in) / float(nsteps);

    float coreR   = clamp(pow(max(gMetal, 0.001), 0.3333) * 0.68, 0.12, 0.62);
    float mantleR = min(coreR + 0.30, 0.98);

    int txr = int(gTyp + 0.5);
    vec3 coreColor, mantleColor, veinColor, volatileColor;
    float veinStrength;
    if (txr == 2) {
      coreColor = vec3(0.55, 0.39, 0.24);
      mantleColor = vec3(0.29, 0.29, 0.27);
      veinColor = vec3(0.30, 0.62, 0.74);
      volatileColor = vec3(0.3, 0.8, 1.0);
      veinStrength = 0.80;
    } else if (txr == 1) {
      coreColor = vec3(0.64, 0.29, 0.09);
      mantleColor = vec3(0.32, 0.32, 0.23);
      veinColor = vec3(0.30, 0.61, 0.42);
      volatileColor = vec3(0.4, 0.7, 0.9);
      veinStrength = 0.26;
    } else {
      coreColor = vec3(0.65, 0.29, 0.10);
      mantleColor = vec3(0.14, 0.21, 0.29);
      veinColor = vec3(0.18, 0.60, 0.75);
      volatileColor = vec3(0.12, 0.59, 0.74);
      veinStrength = 0.20;
    }

    vec3 accumCol = vec3(0.0);
    float accumA = 0.0;
    float surfaceT = t_in;
    bool foundSurface = false;

    for (int k = 0; k < nsteps; k++) {
      float curr_t = t_in + (float(k) + 0.5) * dt;
      vec3 pos = ro + rd * curr_t;
      float d_surf = map(pos, 2);
      float bodyMask = 1.0 - smoothstep(-0.025, 0.055, d_surf);
      if (bodyMask < 0.01) continue;
      if (!foundSurface && bodyMask > 0.5) {
        surfaceT = curr_t - 0.5 * dt;
        foundSurface = true;
      }

      float r_norm = length(pos / gStretch);

      float coreMask = 1.0 - smoothstep(coreR * 0.72, coreR * 1.08, r_norm);
      float mantleInner = smoothstep(coreR * 0.84, coreR * 1.10, r_norm);
      float mantleOuter = 1.0 - smoothstep(mantleR * 0.84, mantleR * 1.06, r_norm);
      float in_core = coreMask * bodyMask;
      float in_mantle = mantleInner * mantleOuter * (1.0 - 0.35 * coreMask) * bodyMask;

      float veinField = fbmN(pos * 5.5 + gSeed * 0.31, 2);
      float veinZone = smoothstep(coreR * 0.72, coreR * 1.02, r_norm)
                     * (1.0 - smoothstep(mantleR * 0.82, mantleR * 1.08, r_norm));
      float pgmVein = (1.0 - smoothstep(0.03, 0.11, abs(veinField - 0.5)))
                    * veinZone * bodyMask;

      float volField = fbmN(pos * 4.2 + gSeed * 0.53, 2);
      float volVein = (txr == 0) ? smoothstep(0.53, 0.68, volField) * in_mantle : 0.0;

      float coreDensity = in_core * 1.55;
      float mantleDensity = in_mantle * 0.25;
      float veinDensity = pgmVein * veinStrength * 1.20;
      float volatileDensity = volVein * 0.85;
      float density = coreDensity + mantleDensity + veinDensity + volatileDensity;
      if (density <= 1e-4) continue;

      vec3 coreMaterial = mix(coreColor * 0.82, coreColor * 1.18, veinField);
      vec3 materialColor = (coreMaterial * coreDensity + mantleColor * mantleDensity
                          + veinColor * veinDensity + volatileColor * volatileDensity) / density;
      float stepAlpha = 1.0 - exp(-density * xray_gain * dt * 0.42);
      accumCol += (1.0 - accumA) * materialColor * stepAlpha;
      accumA += (1.0 - accumA) * stepAlpha;
      if (accumA > 0.92) break;
    }

    // A restrained rim keeps the silhouette legible without obscuring the internal layers.
    float surfD = map(ro + rd * surfaceT, 2);
    float rimShell = (1.0 - smoothstep(0.0, 0.075, abs(surfD))) * 0.10;
    vec3 shellCol = (txr == 2) ? vec3(0.9, 0.7, 0.3) : (txr == 1) ? vec3(0.3, 0.9, 0.6) : vec3(0.2, 0.8, 1.0);
    accumCol += shellCol * rimShell;
    accumA = clamp(accumA + rimShell * 0.20, 0.0, 1.0);

    // The section plane reveals a material cross-section, not a decorative wire grid.
    if (cut_face) {
      vec3 cutP = ro + rd * t_in;
      float d_cutSurf = map(cutP, 2);
      float cutMask = 1.0 - smoothstep(0.015, 0.10, d_cutSurf);
      if (cutMask > 0.01) {
        float r_cut = length(cutP / gStretch);
        float cutCore = 1.0 - smoothstep(coreR * 0.92, coreR * 1.08, r_cut);
        float cutGrain = fbmN(cutP * 5.2 + gSeed * 0.29, 3);
        float cutVeinField = fbmN(cutP * 5.5 + gSeed * 0.31, 2);
        float cutVein = (1.0 - smoothstep(0.03, 0.085, abs(cutVeinField - 0.5)))
                      * (1.0 - cutCore) * veinStrength;
        float cutVolatile = (txr == 0) ? smoothstep(0.53, 0.68, cutGrain) * (1.0 - cutCore) : 0.0;
        vec3 cutCoreColor = mix(coreColor * 0.68, coreColor * 1.24, cutGrain);
        if (txr == 2) {
          cutCoreColor = mix(cutCoreColor, vec3(0.72, 0.67, 0.54),
                             smoothstep(0.60, 0.74, cutGrain) * 0.22);
        }
        vec3 cutBase = mix(mantleColor, cutCoreColor, cutCore);
        cutBase *= mix(0.82, 1.16, cutGrain);
        vec3 cutColor = mix(cutBase, veinColor, cutVein);
        cutColor = mix(cutColor, volatileColor, cutVolatile * 0.65);
        float coreBoundary = exp(-abs(r_cut - coreR) * 26.0);
        cutColor += coreColor * coreBoundary * 0.18;
        float cutAlpha = cutMask * 0.92;
        accumCol = cutColor * cutAlpha + accumCol * (1.0 - cutAlpha);
        accumA = cutAlpha + accumA * (1.0 - cutAlpha);
      }
    }

    float fade = smoothstep(0.7, 1.6, spx);
    float depthT = (cut_face || !foundSurface) ? t_in : surfaceT;
    vec4 cp_xr = mvp * vec4(eye + rdW * (depthT * gRw), 1.0);
    gl_FragDepth = clamp(cp_xr.z / cp_xr.w * 0.5 + 0.5, 0.0, 1.0);
    f = vec4(accumCol * fade, accumA * fade);
    fId = uint(gId + 1.0);
    return;
  }

  // =========================================================================
  //  NORMAL OPAQUE SURFACE RAY-MARCH (modes 0-3)
  // =========================================================================
  float t = t_in, tend = t_out;
  float pw = 1.0 / max(spx, 0.5);
  int octM  = 4;
  int octS  = 3;
  int steps = 64;
  float eps = max(0.35 * pw, 3e-4);
  float md = 1e9, tm = t; bool hit = false;
  for (int i = 0; i < steps; i++) {
    float d = map(ro + rd*t, octM);
    if (d < md) { md = d; tm = t; }
    if (d < eps) { hit = true; break; }
    t += max(d * 0.95, eps);
    if (t > tend) break;
  }
  float cover = 1.0;
  if (!hit) { cover = clamp(1.0 - md / pw, 0.0, 1.0); if (cover <= 0.0) discard; t = tm; }
  vec3 p = ro + rd * t;

  int octH = 4;
  vec3 n = normalAt(p, octH, max(0.6 * pw, 4e-4));
  float ch = 0.0;
  if (spx > 3.0) {
    float e2 = max(0.45 * pw, 3e-4);
    ch = craterH(p, spx);
    vec3 g = vec3(craterH(p + vec3(e2, 0.0, 0.0), spx) - ch,
                  craterH(p + vec3(0.0, e2, 0.0), spx) - ch,
                  craterH(p + vec3(0.0, 0.0, e2), spx) - ch) / e2;
    n = normalize(n - (g - n * dot(g, n)) * 0.9);
  }

  int ty = int(gTyp + 0.5);
  vec3 naturalCol;
  float specPower = 28.0;
  float specIntensity = 0.2;

  float micro1 = fbmN(p * 2.8 + gSeed * 1.5, octS);
  float micro2 = fbmN(p * 6.5 + vec3(h2, h3, h1) * 3.0, 2);
  float regolith = smoothstep(0.40, 0.65, micro1);

  if (ty == 0) {
    // C-type: Carbonaceous chondrite
    vec3 darkCharcoal = vec3(0.12, 0.125, 0.13);
    vec3 slateBrown = mix(vec3(0.10, 0.09, 0.095), vec3(0.18, 0.16, 0.15), h3);
    vec3 baseRock = mix(darkCharcoal, slateBrown, micro1);
    baseRock = mix(baseRock, vec3(0.08, 0.08, 0.09), smoothstep(0.0, -0.1, ch) * 0.6);
    float inclusions = step(0.85, hash13(floor(p * 24.0 + gSeed * 5.0)));
    baseRock = mix(baseRock, vec3(0.45, 0.48, 0.50), inclusions * (0.3 + 0.7 * h4));

    naturalCol = baseRock * clamp(1.0 + 3.0 * ch, 0.5, 1.3);
    specPower = 18.0;
    specIntensity = 0.12;
  }
  else if (ty == 1) {
    // S-type: Silicaceous / stony
    vec3 warmOchre = vec3(0.62, 0.48, 0.32);
    vec3 coolGreySilicate = vec3(0.50, 0.47, 0.42);
    vec3 rustPatina = vec3(0.68, 0.40, 0.20);
    
    vec3 stoneMix = mix(warmOchre, coolGreySilicate, h2);
    stoneMix = mix(stoneMix, rustPatina, micro1 * 0.7);
    vec3 dustCol = mix(vec3(0.68, 0.58, 0.44), vec3(0.55, 0.50, 0.42), h4);
    stoneMix = mix(stoneMix, dustCol, regolith * 0.5);
    float ridgeMask = clamp(dot(n, normalize(p)), 0.0, 1.0);
    stoneMix = mix(stoneMix, vec3(0.75, 0.68, 0.56), smoothstep(0.8, 1.0, ridgeMask) * 0.4);

    naturalCol = stoneMix * (0.7 + 0.6 * micro2) * clamp(1.0 + 4.5 * ch, 0.5, 1.3);
    specPower = 24.0;
    specIntensity = 0.28;
  }
  else {
    // M-type: Metallic nickel-iron
    vec3 rawIron = vec3(0.72, 0.73, 0.75);
    vec3 nickelBronze = mix(vec3(0.78, 0.74, 0.66), vec3(0.68, 0.70, 0.76), h3);
    vec3 oxidizedCrust = vec3(0.35, 0.34, 0.36);
    
    vec3 metalMix = mix(rawIron, nickelBronze, h1 * 0.8);
    float grain = sin(dot(p, normalize(vec3(h1, h2, h3))) * 42.0) * 0.5 + 0.5;
    metalMix *= 0.85 + 0.30 * grain;
    float exposureMask = clamp(micro1 * 1.2 + ch * 2.0, 0.0, 1.0);
    vec3 surfaceColor = mix(oxidizedCrust, metalMix, exposureMask);

    naturalCol = surfaceColor * (0.8 + 0.4 * micro2);
    specPower = mix(45.0, 95.0, gMetal);
    specIntensity = mix(0.8, 2.8, gMetal);
  }

  vec3 base;
  if (mode == 0) {
    base = naturalCol;
  } else if (mode == 1) {
    base = mix(naturalCol * 0.35, gCol, 0.80) * (0.7 + 0.5 * micro1);
  } else {
    base = gCol * (0.6 + 0.6 * micro1);
  }

  float ndl = dot(n, Lo);
  float sh = 1.0, ao = 1.0;
  if (spx > 3.0) {
    if (ndl > 0.01) {
      sh = softShadow(p + n * max(2.0 * pw, 2e-3), Lo, spx);
    } else {
      sh = 0.0;
    }
    ao = calcAO(p, n, spx);
  }
  vec3 V = -rd;
  
  float specAngle = max(dot(n, normalize(Lo + V)), 0.0);
  float spec = pow(specAngle, specPower) * specIntensity * step(0.0, ndl) * sh;

  vec3 fill = vec3(0.06, 0.08, 0.12) * (0.5 + 0.5 * max(-ndl, 0.0)) * ao;
  float rim = pow(clamp(1.0 - dot(n, V), 0.0, 1.0), 3.5) * max(dot(-Lo, V), 0.0) * 0.45;

  vec3 col = base * (max(ndl, 0.0) * sh * gIll * 1.15 + 0.04 * ao) + base * fill * 2.5 + vec3(spec) * gIll + base * rim * gIll;
  col *= pow(max(gBr, 0.01), 0.7);

  vec4 cp = mvp * vec4(eye + rdW * (t * gRw), 1.0);
  gl_FragDepth = clamp(cp.z / cp.w * 0.5 + 0.5, 0.0, 1.0);
  float fade = smoothstep(0.7, 1.6, spx) * cover;
  f = vec4(col * fade, fade);
  fId = uint(gId + 1.0);
}
"""

# ---- haze pass: unresolved asteroids -> additive soft glow into a half-res buffer, then blurred ----
G_HAZE = """
#version 330
layout(points) in;
layout(triangle_strip, max_vertices = 4) out;
in vec3 vPos[]; in vec4 vInfo[]; in float vHide[]; in vec3 vCol[]; in float vBr[]; in float vSel[];
uniform mat4 mvp; uniform float focal; uniform float aspect; uniform float H; uniform float rscale; uniform float hazew; uniform vec3 origin;
out vec2 uv; out vec3 hCol;
void main(){
  if (vHide[0] > 0.5 || vSel[0] > 0.5) return;
  vec3 pos = vPos[0];
  vec4 c = mvp * vec4(pos, 1.0);
  if (c.w < 1e-5 || c.z > c.w) return;
  float s = rscale * 3.2e-4 * pow(vInfo[0].x, 0.56) * focal / c.w;
  float spx = s * H * 0.5;
  if (spx > 0.85) return;                                 // resolved into real rock -> no haze
  float t = smoothstep(0.4, 0.85, spx);
  float m = 0.014;                                        // kernel radius ~5px at 720p, scales with resolution
  vec2 n = c.xy / c.w;
  if (abs(n.x) > 1.0 + m / aspect || abs(n.y) > 1.0 + m) return;
  float dd = c.w / 8.0;                                   // constant surface brightness: weight ~ depth^2
  vec3 worldPos = pos + origin;
  float w = (0.30 + 0.9 * clamp(log(vInfo[0].x) / 5.7, 0.0, 1.0)) * (1.0 - t) * sqrt(clamp(7.3 / dot(worldPos, worldPos), 0.4, 2.0)) * dd * dd * hazew;
  vec3 col = vCol[0] * vBr[0] * w;
  for (int i = 0; i < 4; i++) {
    vec2 k = vec2(float(i & 1), float(i >> 1)) * 2.0 - 1.0;
    uv = k; hCol = col;
    gl_Position = vec4(c.xy + k * vec2(m / aspect, m) * c.w, c.z, c.w);
    EmitVertex();
  }
  EndPrimitive();
}
"""
F_HAZE = """
#version 330
in vec2 uv; in vec3 hCol; out vec4 f;
void main(){ f = vec4(hCol * exp(-dot(uv, uv) * 4.0), 1.0); }
"""

# ---- sun billboard ----
V_SUN = """
#version 330
uniform mat4 mvp; uniform float f; uniform float R; uniform float aspect;
out vec2 uv;
void main(){
  vec2 c = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)) * 2.0 - 1.0;
  uv = c;
  vec4 p = mvp * vec4(0,0,0,1);
  if (p.w <= 0.0) { gl_Position = vec4(2.,2.,2.,1.); return; }
  float s = clamp(R * f / p.w, 0.012, 1.4);
  gl_Position = vec4(p.xy + c * vec2(s/aspect, s) * p.w, p.z, p.w);
}
"""
F_SUN = """
#version 330
in vec2 uv;
layout(location = 0) out vec4 f;
layout(location = 1) out uint fId;
void main(){
  float r = length(uv);
  if (r > 1.0) discard;
  float core = exp(-pow(r*7.0, 2.0)) * 8.0;
  float glow = exp(-r*6.0) * 1.8 + exp(-r*18.0) * 3.0;
  float streak = (exp(-abs(uv.y) * 70.0) * exp(-abs(uv.x) * 3.5) + exp(-abs(uv.x) * 70.0) * exp(-abs(uv.y) * 3.5)) * 0.9;
  vec3 c = vec3(1.0,0.78,0.45) * (glow + streak) + vec3(1.0,0.97,0.9) * core;
  f = vec4(c * (1.0 - smoothstep(0.75, 1.0, r)), 1.0);
  fId = 9999999u;
}
"""
V_STAR = """
#version 330
in vec3 dir; in float bri; in float temp;
uniform mat4 vp_rot;
out vec3 col;
void main(){
  gl_Position = vp_rot * vec4(dir * 100.0, 1.0);
  gl_PointSize = 1.0 + 1.6 * bri;
  col = mix(vec3(1.0,0.72,0.5), vec3(0.62,0.76,1.0), temp) * bri;
}
"""
F_STAR = """
#version 330
in vec3 col; layout(location = 0) out vec4 f; layout(location = 1) out uint fId;
void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; if (r > 1.0) discard; f = vec4(col, exp(-r*r*3.0)); fId = 0u; }
"""
V_LINE = "#version 330\nin vec3 pos; uniform mat4 mvp; void main(){ gl_Position = mvp * vec4(pos, 1.0); }"
F_LINE = "#version 330\nuniform vec4 color; layout(location = 0) out vec4 f; layout(location = 1) out uint fId; void main(){ f = color; fId = 0u; }"

# ---- planets: analytic ray/sphere with procedural surfaces; Saturn gets rings ----
V_PLANET = """
#version 330
uniform mat4 mvp; uniform vec3 pcen; uniform float prad; uniform int pidx;
uniform float focal; uniform float aspect; uniform float H;
void main(){
  vec2 k = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1)) * 2.0 - 1.0;
  vec4 c = mvp * vec4(pcen, 1.0);
  if (c.w <= 1e-5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float s = prad * focal / c.w;
  float m = max(((pidx == 5) ? 2.7 : 1.4) * s, 8.0 / H);
  gl_Position = vec4(c.xy + k * vec2(m / aspect, m) * c.w, c.z, c.w);
}
"""
F_PLANET = """
#version 330
uniform mat4 mvp; uniform vec3 pcen; uniform float prad; uniform int pidx;
uniform vec3 eye; uniform vec2 res; uniform vec3 right; uniform vec3 up; uniform vec3 fwd;
uniform float tanf; uniform float aspect; uniform float clock;
layout(location = 0) out vec4 f;
layout(location = 1) out uint fId;
""" + NOISE + """
float ringDens(float r){
  float d = (r < 1.52) ? 0.25 : (r < 1.95) ? 0.95 : (r < 2.02) ? 0.04 : 0.70;
  d *= 0.72 + 0.28 * sin(r * 95.0) * sin(r * 37.0 + 1.0);
  return clamp(d, 0.0, 1.0);
}
vec4 atmo(int id){            // rgb, strength
  if (id == 2) return vec4(0.25, 0.50, 1.00, 1.4);
  if (id == 1) return vec4(1.00, 0.85, 0.50, 1.0);
  if (id == 3) return vec4(0.85, 0.50, 0.35, 0.35);
  if (id >= 4) return vec4(0.90, 0.80, 0.60, 0.10);
  return vec4(0.0);
}
vec3 surface(int id, vec3 no, vec3 N, vec3 L, vec3 V, out float spec){
  spec = 0.0;
  vec3 base;
  float lat = no.y;
  if (id == 0) {                                           // Mercury
    float c = fbmN(no * 5.0 + 1.0, 5);
    base = vec3(0.42, 0.40, 0.38) * (0.55 + 0.9 * c);
    base *= 1.0 - 0.3 * smoothstep(0.62, 0.70, fbmN(no * 9.0, 3));
  } else if (id == 1) {                                    // Venus
    float sw = fbmN(vec3(no.x * 2.0 + 2.0 * fbmN(no * 3.0 + clock * 0.02, 3), no.y * 5.0, no.z * 2.0), 4);
    base = mix(vec3(0.85, 0.68, 0.40), vec3(0.97, 0.88, 0.65), sw * 1.4);
  } else if (id == 2) {                                    // Earth
    float land = smoothstep(0.50, 0.56, fbmN(no * 2.0 + vec3(3.1), 5));
    vec3 ocean = mix(vec3(0.01, 0.05, 0.22), vec3(0.03, 0.17, 0.45), fbmN(no * 6.0, 3));
    float dry = smoothstep(0.55, 0.75, fbmN(no * 5.0, 4)) * smoothstep(0.5, 0.1, abs(lat) - 0.2);
    vec3 landc = mix(vec3(0.10, 0.28, 0.08), vec3(0.50, 0.40, 0.22), dry);
    float ice = smoothstep(0.84, 0.90, abs(lat) + 0.05 * fbmN(no * 8.0, 3));
    float cl = smoothstep(0.50, 0.74, fbmN(no * 3.2 + vec3(clock * 0.012, 0.0, 0.0), 5));
    base = mix(ocean, landc, land);
    base = mix(base, vec3(0.95), ice);
    float seaMask = (1.0 - land) * (1.0 - ice) * (1.0 - cl);
    spec = pow(max(dot(reflect(-L, N), V), 0.0), 70.0) * seaMask * 1.3;
    base = mix(base, vec3(0.96), cl * 0.88);
  } else if (id == 3) {                                    // Mars
    float m = fbmN(no * 3.0 + 5.0, 5);
    base = mix(vec3(0.50, 0.22, 0.10), vec3(0.74, 0.42, 0.22), m);
    base = mix(base, vec3(0.24, 0.12, 0.08), smoothstep(0.55, 0.66, fbmN(no * 2.2 + 9.0, 4)) * 0.6);
    base = mix(base, vec3(0.95), smoothstep(0.92, 0.95, abs(lat)));
  } else if (id == 4) {                                    // Jupiter
    float turb = fbmN(vec3(no.x * 3.0, lat * 14.0, no.z * 3.0) + vec3(0.0, 0.0, clock * 0.02), 4);
    float band = sin(lat * 22.0 + turb * 3.5);
    base = mix(vec3(0.80, 0.64, 0.46), vec3(0.50, 0.26, 0.13), smoothstep(-0.4, 0.6, band));
    base = mix(base, vec3(0.88, 0.80, 0.68), smoothstep(0.7, 1.0, sin(lat * 9.0 + 1.0)) * 0.5);
    vec3 s0 = normalize(vec3(cos(1.2), -0.30, sin(1.2)));
    base = mix(base, vec3(0.72, 0.28, 0.18), smoothstep(0.975, 0.992, dot(no, s0)));
    base *= 0.6 + 0.4 * max(dot(N, V), 0.0);
  } else {                                                 // Saturn
    float turb = fbmN(vec3(no.x * 2.0, lat * 10.0, no.z * 2.0), 4);
    base = mix(vec3(0.86, 0.76, 0.55), vec3(0.68, 0.56, 0.38), smoothstep(-0.5, 0.5, sin(lat * 16.0 + turb * 2.0)));
    base *= 0.65 + 0.35 * max(dot(N, V), 0.0);
  }
  return base;
}
void main(){
  vec2 ndc = gl_FragCoord.xy / res * 2.0 - 1.0;
  vec3 rd = normalize(fwd + right * (ndc.x * tanf * aspect) + up * (ndc.y * tanf));
  vec3 ro = eye - pcen;
  float R = prad;
  vec3 L = normalize(-pcen);
  float b = dot(ro, rd), cc = dot(ro, ro) - R*R, disc = b*b - cc;
  bool sph = disc > 0.0 && (-b - sqrt(max(disc, 0.0))) > 0.0;
  float ts = sph ? (-b - sqrt(disc)) : 1e30;
  vec4 at = atmo(pidx);
  vec3 col = vec3(0.0); float alpha = 0.0, tFront = 1e30, tDepth = 1e30;
  vec3 Nr = normalize(vec3(0.0, 0.894, 0.448));

  if (sph) {
    vec3 P = ro + rd * ts; vec3 N = P / R; vec3 V = -rd;
    vec3 no = rotY(N, -clock * (0.05 + 0.02 * float(pidx)));
    float spec;
    vec3 base = surface(pidx, no, N, L, V, spec);
    float rs = 1.0;
    if (pidx == 5) {                                       // ring shadow on the planet
      float dn = dot(L, Nr);
      if (abs(dn) > 1e-4) {
        float tr = -dot(P, Nr) / dn;
        if (tr > 0.0) { float r = length(P + L * tr) / R; if (r > 1.24 && r < 2.30) rs = 1.0 - 0.8 * ringDens(r); }
      }
    }
    float diff = max(dot(N, L), 0.0);
    col = base * (diff * rs * 0.85 + 0.010) + vec3(spec) * diff * rs * 0.6;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    col += at.rgb * at.a * fres * (0.15 + 0.85 * smoothstep(-0.25, 0.5, dot(N, L)));
    alpha = 1.0; tFront = ts; tDepth = ts;
  } else if (at.a > 0.0 && b < 0.0) {                      // atmosphere glow just outside the limb
    float d = sqrt(max(dot(ro, ro) - b*b, 0.0));
    if (d < R * 1.18) {
      vec3 pc = normalize(ro + rd * (-b));
      float lit = smoothstep(-0.3, 0.4, dot(pc, L));
      col = at.rgb * exp(-(d / R - 1.0) * 22.0) * at.a * lit * 0.8;
    }
  }
  if (pidx == 5) {
    float den = dot(rd, Nr);
    if (abs(den) > 1e-4) {
      float tr = -dot(ro, Nr) / den;
      if (tr > 0.0) {
        vec3 hp = ro + rd * tr;
        float r = length(hp) / R;
        if (r > 1.24 && r < 2.30) {
          float dens = ringDens(r);
          float b2 = dot(hp, L);
          float shd = (b2 < 0.0 && b2*b2 - (dot(hp, hp) - R*R) > 0.0) ? 0.12 : 1.0;
          vec3 rc = mix(vec3(0.75, 0.65, 0.50), vec3(0.90, 0.82, 0.68), dens) * shd * (0.25 + 0.75 * abs(dot(Nr, L))) * 0.9;
          float ra = dens * 0.88;
          if (tr < tFront) {
            col = rc * ra + col * (1.0 - ra);
            alpha = ra + alpha * (1.0 - ra);
            if (ra > 0.3) tDepth = tr;
          }
        }
      }
    }
  }
  if (alpha <= 0.0 && dot(col, col) <= 0.0) discard;
  float dp = 1.0;
  if (tDepth < 1e29) { vec4 cp = mvp * vec4(eye + rd * tDepth, 1.0); dp = clamp(cp.z / cp.w * 0.5 + 0.5, 0.0, 1.0); }
  gl_FragDepth = dp;
  f = vec4(col, alpha);
  fId = uint(10000001 + pidx);   // pick() returns id-1 -> 10000000 + pidx
}
"""
V_FS = """
#version 330
out vec2 uv;
void main(){ vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); uv = p; gl_Position = vec4(p*2.0-1.0, 0.0, 1.0); }
"""
F_NEB = """
#version 330
in vec2 uv; layout(location = 0) out vec4 f; layout(location = 1) out uint fId;
uniform vec3 right; uniform vec3 up; uniform vec3 fwd; uniform float tanf; uniform float aspect;
""" + NOISE + """
void main(){
  vec2 ndc = uv * 2.0 - 1.0;
  vec3 d = normalize(fwd + right * ndc.x * tanf * aspect + up * ndc.y * tanf);
  float band = exp(-pow(dot(d, normalize(vec3(0.3,0.9,0.2))) * 3.2, 2.0));
  float n1 = fbm(d * 2.5), n2 = fbm(d * 6.0 + 7.0), n3 = fbm(d * 1.4 + 3.0);
  vec3 c = band * (vec3(0.040,0.026,0.065) * n1 * 1.8 + vec3(0.015,0.030,0.050) * n2) * 0.85
         + vec3(0.020,0.004,0.030) * pow(n3, 3.0) + vec3(0.0008,0.0010,0.0025);
  f = vec4(c, 0.0);
  fId = 0u;
}
"""
F_BRIGHT = """
#version 330
in vec2 uv; out vec4 f; uniform sampler2D tex; uniform float thr;
void main(){ vec3 c = texture(tex, uv).rgb; float l = max(c.r, max(c.g, c.b)); f = vec4(c * max(l - thr, 0.0) / max(l, 1e-4), 1.0); }
"""
F_BLIT = "#version 330\nin vec2 uv; out vec4 f; uniform sampler2D tex; void main(){ f = texture(tex, uv); }"
F_BLUR = """
#version 330
in vec2 uv; out vec4 f; uniform sampler2D tex; uniform vec2 dir;
const float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
void main(){
  vec3 r = texture(tex, uv).rgb * w[0];
  for (int i = 1; i < 5; i++) { r += texture(tex, uv + dir*float(i)).rgb * w[i]; r += texture(tex, uv - dir*float(i)).rgb * w[i]; }
  f = vec4(r, 1.0);
}
"""
F_COMP = """
#version 330
in vec2 uv; out vec4 f;
uniform sampler2D scene; uniform sampler2D b0; uniform sampler2D b1; uniform sampler2D b2; uniform sampler2D b3;
uniform sampler2D hz;
uniform float bloom; uniform float exposure; uniform float haze;
vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03)) / (x*(2.43*x+0.59)+0.14), 0.0, 1.0); }
void main(){
  vec4 sc = texture(scene, uv);
  float fg = clamp(sc.a, 0.0, 1.0);
  vec3 c = sc.rgb + texture(hz, uv).rgb * haze * (1.0 - fg);
  c += (texture(b0, uv).rgb*0.5 + texture(b1, uv).rgb*0.7 + texture(b2, uv).rgb*0.9 + texture(b3, uv).rgb*1.1) * bloom;
  c = aces(c * exposure);
  vec2 q = uv - 0.5;
  c *= 1.0 - 0.9 * dot(q, q);
  c = pow(c, vec3(1.0/2.2));
  f = vec4(c, 1.0);
}
"""
F_FXAA = """
#version 330
in vec2 uv; out vec4 f;
uniform sampler2D tex;
uniform vec2 inv_resolution;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
  vec3 rgbM = texture(tex, uv).rgb;
  float lumaM = luma(rgbM);
  float lumaNW = luma(texture(tex, uv + inv_resolution * vec2(-1.0, -1.0)).rgb);
  float lumaNE = luma(texture(tex, uv + inv_resolution * vec2(1.0, -1.0)).rgb);
  float lumaSW = luma(texture(tex, uv + inv_resolution * vec2(-1.0, 1.0)).rgb);
  float lumaSE = luma(texture(tex, uv + inv_resolution * vec2(1.0, 1.0)).rgb);
  float lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
  float lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
  vec3 color = rgbM;
  if (lumaMax - lumaMin >= max(0.0312, lumaMax * 0.125)) {
    vec2 dir = vec2(-((lumaNW + lumaNE) - (lumaSW + lumaSE)),
                     (lumaNW + lumaSW) - (lumaNE + lumaSE));
    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * inv_resolution;
    vec3 rgbA = 0.5 * (
      texture(tex, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
      texture(tex, uv + dir * (2.0 / 3.0 - 0.5)).rgb);
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
      texture(tex, uv + dir * -0.5).rgb +
      texture(tex, uv + dir * 0.5).rgb);
    float lumaB = luma(rgbB);
    color = (lumaB < lumaMin || lumaB > lumaMax) ? rgbA : rgbB;
  }
  color += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
  f = vec4(color, 1.0);
}
"""


def U(prog, **kw):
    for k, v in kw.items():
        if k in prog:
            prog[k].value = v


# =====================================================================
#  RENDERER
# =====================================================================
RING_N = 193
REF_RINGS = [(BELT_INNER, (0.5, 0.5, 0.6, 0.10)), (BELT_OUTER, (0.5, 0.5, 0.6, 0.10)),
             (0.387, (0.7, 0.7, 0.7, 0.25)), (0.723, (1.0, 0.85, 0.5, 0.25)),
             (1.0, (0.3, 0.6, 1.0, 0.35)), (1.524, (1.0, 0.45, 0.3, 0.35)),
             (5.203, (1.0, 0.7, 0.4, 0.30)), (9.537, (0.9, 0.8, 0.55, 0.25))]


def asteroid_mesh(subdivisions=0):
    """Return a smooth unit icosphere for the instanced asteroid field."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    points = np.array([
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ], dtype=np.float64)
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    triangles = [points[list(face)] for face in faces]
    for _ in range(subdivisions):
        refined = []
        for tri in triangles:
            a, b, c = tri
            ab = (a + b) * 0.5
            bc = (b + c) * 0.5
            ca = (c + a) * 0.5
            ab /= np.linalg.norm(ab)
            bc /= np.linalg.norm(bc)
            ca /= np.linalg.norm(ca)
            refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        triangles = refined
    vertices = []
    for tri in triangles:
        tri = np.asarray(tri)
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.dot(normal, tri.mean(axis=0)) < 0:
            tri[[1, 2]] = tri[[2, 1]]
            normal = -normal
        normal /= np.linalg.norm(normal)
        smooth_normals = tri / np.linalg.norm(tri, axis=1, keepdims=True)
        vertices.extend(np.column_stack((tri, smooth_normals)))
    return np.asarray(vertices, dtype="f4")


class Renderer:
    def __init__(self, ctx, g, msaa=MSAA, belt_scale=1.0):
        self.ctx = ctx
        self.g = g
        c = ctx
        self.msaa = msaa
        low_mesh = asteroid_mesh(subdivisions=1)
        detail_mesh = asteroid_mesh(subdivisions=7)
        self.asteroid_vertex_count = len(low_mesh)
        self.detail_vertex_count = len(detail_mesh)
        self.ref_rings = [
            (r * belt_scale if i < 2 else r, color)
            for i, (r, color) in enumerate(REF_RINGS)
        ]
        c.enable(moderngl.PROGRAM_POINT_SIZE)
        c.depth_func = '<='
        gp = lambda v, g_, f: c.program(vertex_shader=v, geometry_shader=g_, fragment_shader=f)
        mk = lambda v, f: c.program(vertex_shader=v, fragment_shader=f)
        self.p_rock, self.p_haze = gp(V_AST, G_ROCK, F_ROCK), gp(V_AST, G_HAZE, F_HAZE)
        self.p_mesh = mk(V_MESH, F_MESH)
        self.p_sun, self.p_star, self.p_line, self.p_planet = (
            mk(V_SUN, F_SUN), mk(V_STAR, F_STAR), mk(V_LINE, F_LINE), mk(V_PLANET, F_PLANET))
        self.p_neb, self.p_bright, self.p_blit, self.p_blur, self.p_comp = (
            mk(V_FS, F_NEB), mk(V_FS, F_BRIGHT), mk(V_FS, F_BLIT), mk(V_FS, F_BLUR), mk(V_FS, F_COMP))
        self.p_fxaa = mk(V_FS, F_FXAA)
        self.vbo = c.buffer(g.tobytes())
        fmt = [(self.vbo, "4f 3f 3f 4f", "orb", "P", "Q", "props")]
        self.vao_rock = c.vertex_array(self.p_rock, fmt)
        self.vao_haze = c.vertex_array(self.p_haze, fmt)
        self.vbo_mesh = c.buffer(low_mesh.tobytes())
        self.vao_mesh = c.vertex_array(self.p_mesh, [
            (self.vbo_mesh, "3f 3f", "unit_pos", "unit_normal"),
            (self.vbo, "4f 3f 3f 4f /i", "orb", "P", "Q", "props"),
        ])
        self.vbo_detail = c.buffer(detail_mesh.tobytes())
        self.vbo_detail_instance = c.buffer(g[:1].tobytes())
        self.vao_detail = c.vertex_array(self.p_mesh, [
            (self.vbo_detail, "3f 3f", "unit_pos", "unit_normal"),
            (self.vbo_detail_instance, "4f 3f 3f 4f /i", "orb", "P", "Q", "props"),
        ])
        self.detail_instance = -1
        self.vao_sun = c.vertex_array(self.p_sun, [])
        self.vao_planet = c.vertex_array(self.p_planet, [])
        self.fs = {p: c.vertex_array(p, []) for p in (
            self.p_neb, self.p_bright, self.p_blit, self.p_blur, self.p_comp, self.p_fxaa)}
        rng = np.random.default_rng(1)
        d = rng.normal(size=(12000, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        star = np.column_stack([d, rng.random(12000) ** 5 * 1.6 + 0.12, rng.random(12000)]).astype("f4")
        self.vao_star = c.vertex_array(self.p_star, [(c.buffer(star.tobytes()), "3f 1f 1f", "dir", "bri", "temp")])
        ang = np.linspace(0, TAU, RING_N)
        ring = lambda r: np.stack([r * np.cos(ang), np.zeros(RING_N), r * np.sin(ang)], 1)
        ref = np.concatenate([ring(r) for r, _ in self.ref_rings]).astype("f4")
        self.vao_ref = c.vertex_array(self.p_line, [(c.buffer(ref.tobytes()), "3f", "pos")])
        self.vbo_sel = c.buffer(reserve=257 * 12)
        self.vao_sel = c.vertex_array(self.p_line, [(self.vbo_sel, "3f", "pos")])
        self.vbo_top = c.buffer(reserve=10 * 257 * 12)
        self.vao_top = c.vertex_array(self.p_line, [(self.vbo_top, "3f", "pos")])
        self.n_sel = self.n_top = 0
        self.size = None
        self._rel = []
        self.ms = False

    def set_sel_orbit(self, pts):
        self.n_sel = 0 if pts is None else len(pts)
        if pts is not None:
            self.vbo_sel.write(pts.astype("f4").tobytes())

    def set_detail_instance(self, index):
        self.detail_instance = index
        if index >= 0:
            self.vbo_detail_instance.write(self.g[index].tobytes())

    def set_top_orbits(self, lst):
        self.n_top = len(lst)
        if lst:
            self.vbo_top.write(np.concatenate(lst).astype("f4").tobytes())

    def resize(self, w, h):
        if self.size == (w, h):
            return
        for o in self._rel:
            o.release()
        self._rel, c = [], self.ctx
        self.size = (w, h)

        def tex(sw, sh, comp=4, dtype="f2"):
            t = c.texture((sw, sh), comp, dtype=dtype)
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)   # LINEAR needed for bloom blurs
            t.repeat_x, t.repeat_y = False, False
            self._rel.append(t)
            return t

        # resolved colour + pick-ID textures (non-MSAA, used after blit)
        self.hdr    = tex(w, h, 4, "f2")                            # keeps LINEAR
        self.hdr_id = tex(w, h, 1, "u4")
        self.hdr_id.filter = (moderngl.NEAREST, moderngl.NEAREST)   # integer texture must be NEAREST
        self.fbo_res = c.framebuffer([self.hdr, self.hdr_id])
        self._rel.append(self.fbo_res)
        self.aa_color = tex(w, h, 4, "f2")
        self.fbo_aa = c.framebuffer([self.aa_color])
        self._rel.append(self.fbo_aa)

        self.ms = False
        if self.msaa > 1:
            try:
                rb    = c.renderbuffer((w, h), components=4, samples=self.msaa, dtype="f2")
                rb_id = c.renderbuffer((w, h), components=1, samples=self.msaa, dtype="u4")
                db    = c.depth_renderbuffer((w, h), samples=self.msaa)
                self.fbo = c.framebuffer([rb, rb_id], db)
                self._rel += [rb, rb_id, db, self.fbo]
                self.ms = True
            except Exception as e:
                print("MSAA unavailable, falling back:", e)
        if not self.ms:
            db = c.depth_renderbuffer((w, h))
            self.fbo = c.framebuffer([self.hdr, self.hdr_id], db)
            self._rel += [db, self.fbo]

        hw, hh = max(1, w // 2), max(1, h // 2)   # dust haze buffers
        self.hz, self.hz2 = tex(hw, hh), tex(hw, hh)
        self.hz_f, self.hz2_f = c.framebuffer([self.hz]), c.framebuffer([self.hz2])
        self._rel += [self.hz_f, self.hz2_f]
        self.hz_size = (hw, hh)
        self.lv = []
        for k in range(1, 5):
            sw, sh = max(1, w >> k), max(1, h >> k)
            ta, tb = tex(sw, sh), tex(sw, sh)
            fa, fb = c.framebuffer([ta]), c.framebuffer([tb])
            self._rel += [fa, fb]
            self.lv.append((ta, fa, tb, fb, sw, sh))

    def pick(self, mx, my, W, H):
        """GPU picking: read the 9×9 neighbourhood around (mx,my) from hdr_id.
        Returns asteroid index (0-based) or -1, or planet code (>=10000000) or sun (9999999)."""
        w, h = self.size
        # scale from logical pixels to physical pixels
        sx = w / max(W, 1)
        sy = h / max(H, 1)
        px = int(mx * sx)
        py = int((H - 1 - my) * sy)   # flip Y: OpenGL origin is bottom-left
        r  = int(math.ceil(4.5 * max(sx, sy)))
        x0, y0 = max(0, px - r), max(0, py - r)
        x1, y1 = min(w, px + r + 1), min(h, py + r + 1)
        if x1 <= x0 or y1 <= y0:
            return -1
        raw  = self.fbo_res.read(viewport=(x0, y0, x1 - x0, y1 - y0),
                                  attachment=1, dtype='u4')
        ids  = np.frombuffer(raw, dtype=np.uint32)
        ids  = ids[ids > 0]        # 0 = background
        if len(ids) == 0:
            return -1
        # most frequent non-zero ID wins (handles fat quads, anti-aliasing)
        vals, cnts = np.unique(ids, return_counts=True)
        best = int(vals[np.argmax(cnts)])
        return best - 1            # asteroid IDs are stored as (index+1)


    def _fs(self, prog):
        self.fs[prog].render(moderngl.TRIANGLES, vertices=3)

    def draw(self, out, cam, P):
        c = self.ctx
        w, h = self.size
        tv = lambda v: tuple(float(x) for x in v)
        mvpb = mat_bytes(cam.mvp)

        # ================= scene (MSAA) =================
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 1, depth=1.0)
        c.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        U(self.p_neb, right=tv(cam.right), up=tv(cam.up), fwd=tv(cam.fwd), tanf=cam.tanf, aspect=cam.aspect)
        self._fs(self.p_neb)

        c.enable(moderngl.BLEND)
        c.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        self.p_star["vp_rot"].write(mat_bytes(cam.vp_rot))
        self.vao_star.render(moderngl.POINTS)

        self.p_line["mvp"].write(mvpb)
        if P["orbits"]:
            for i, (_, col) in enumerate(self.ref_rings):
                U(self.p_line, color=col)
                self.vao_ref.render(moderngl.LINE_STRIP, vertices=RING_N, first=i * RING_N)
            U(self.p_line, color=(0.4, 1.0, 0.9, 0.18))
            for i in range(self.n_top):
                self.vao_top.render(moderngl.LINE_STRIP, vertices=257, first=i * 257)
        if self.n_sel:
            U(self.p_line, color=(1.0, 1.0, 1.0, 0.7))
            self.vao_sel.render(moderngl.LINE_STRIP, vertices=self.n_sel)

        common = dict(t=P["t"], mode=P["mode"], tmask=tv(P["tmask"]), cut=P["cut"], scan=P["scan"], gain=P["gain"],
                      sel=P["sel"], focal=cam.f, aspect=cam.aspect, H=float(h), rscale=P["rscale"],
                      right=tv(cam.right), up=tv(cam.up), fwd=tv(cam.fwd), eye=tv(cam.eye), res=(float(w), float(h)),
                      tanf=cam.tanf, clock=P["clock"], hazew=P["hazew"],
                      xray_slice=float(P.get("xray_slice", 1.0)), xray_gain=float(P.get("xray_gain", 1.2)),
                      sel_pos=tv(P.get("sel_pos", (0.0, 0.0, 0.0))), origin=(0.0, 0.0, 0.0))
        xray_origin = (np.asarray(P.get("sel_pos", (0.0, 0.0, 0.0)), dtype="f8")
                       if P["mode"] == 4 else np.zeros(3, dtype="f8"))
        xray_cam = (make_cam(
            cam.eye - xray_origin, cam.fwd, math.degrees(2.0 * math.atan(cam.tanf)), cam.aspect
        ) if P["mode"] == 4 else cam)
        xray_mvp = mat_bytes(xray_cam.mvp)

        # ---- stable field meshes, plus a dense mesh for the selected body ----
        c.enable(moderngl.DEPTH_TEST)
        if P["mode"] == 4:
            c.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            self.p_rock["mvp"].write(xray_mvp)
            U(self.p_rock, **{
                **common,
                "eye": tv(cam.eye - xray_origin),
                "origin": tv(xray_origin),
            })
            self.vao_rock.render(moderngl.POINTS)
        else:
            c.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            self.p_mesh["mvp"].write(mvpb)
            U(self.p_mesh, **{k: common[k] for k in (
                "t", "clock", "focal", "H", "rscale", "mode", "tmask", "cut", "scan", "gain", "sel", "eye", "sel_pos"
            )})
            U(self.p_mesh, base_instance=0, skip_selected=int(self.detail_instance >= 0))
            self.vao_mesh.render(
                moderngl.TRIANGLES, vertices=self.asteroid_vertex_count, instances=len(self.g)
            )
            if self.detail_instance >= 0:
                U(self.p_mesh, base_instance=self.detail_instance, skip_selected=0)
                self.vao_detail.render(moderngl.TRIANGLES, vertices=self.detail_vertex_count, instances=1)

        # ---- planets ----
        if P["planets"]:
            self.p_planet["mvp"].write(mvpb)
            for k, (pos, rad) in enumerate(P["planets"]):
                U(self.p_planet, pcen=tv(pos), prad=float(rad), pidx=k, **{kk: common[kk] for kk in
                  ("focal", "aspect", "H", "right", "up", "fwd", "eye", "res", "tanf", "clock")})
                self.vao_planet.render(moderngl.TRIANGLE_STRIP, vertices=4)
        c.disable(moderngl.DEPTH_TEST)

        # ---- sun ----
        c.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        self.p_sun["mvp"].write(mvpb)
        U(self.p_sun, f=cam.f, R=0.12, aspect=cam.aspect)
        self.vao_sun.render(moderngl.TRIANGLE_STRIP, vertices=4)

        if self.ms:
            c.copy_framebuffer(self.fbo_res, self.fbo)         # MSAA resolve -> self.hdr

        # ================= dust haze (half-res, additive, blurred) =================
        c.disable(moderngl.DEPTH_TEST)
        self.hz_f.use()
        self.hz_f.clear(0, 0, 0, 0)
        c.enable(moderngl.BLEND)
        c.blend_func = moderngl.ONE, moderngl.ONE
        self.p_haze["mvp"].write(xray_mvp if P["mode"] == 4 else mvpb)
        U(self.p_haze, **{**common, "origin": tv(xray_origin)})
        self.vao_haze.render(moderngl.POINTS)
        c.disable(moderngl.BLEND)
        hw, hh = self.hz_size
        for sp in (1.2, 1.2):
            self.hz2_f.use(); self.hz.use(0)
            U(self.p_blur, tex=0, dir=(sp / hw, 0.0)); self._fs(self.p_blur)
            self.hz_f.use(); self.hz2.use(0)
            U(self.p_blur, tex=0, dir=(0.0, sp / hh)); self._fs(self.p_blur)

        # ================= bloom =================
        src = self.hdr
        for k, (ta, fa, tb, fb, sw, sh) in enumerate(self.lv):
            fa.use()
            src.use(0)
            prog = self.p_bright if k == 0 else self.p_blit
            U(prog, tex=0, thr=0.65)
            self._fs(prog)
            fb.use()
            ta.use(0)
            U(self.p_blur, tex=0, dir=(1.0 / sw, 0.0))
            self._fs(self.p_blur)
            fa.use()
            tb.use(0)
            U(self.p_blur, tex=0, dir=(0.0, 1.0 / sh))
            self._fs(self.p_blur)
            src = ta

        # ================= composite =================
        self.fbo_aa.use()
        self.hdr.use(0)
        for k in range(4):
            self.lv[k][0].use(k + 1)
        self.hz.use(5)
        bloom = P["bloom"] * (0.18 if P["mode"] == 4 else 1.0)
        U(self.p_comp, scene=0, b0=1, b1=2, b2=3, b3=4, hz=5, bloom=bloom, exposure=P["exposure"], haze=P["dust"])
        self._fs(self.p_comp)
        out.use()
        self.aa_color.use(0)
        U(self.p_fxaa, tex=0, inv_resolution=(1.0 / w, 1.0 / h))
        self._fs(self.p_fxaa)


# =====================================================================
#  APP (state, input, UI)
# =====================================================================
def money(x):
    for u, s in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if x >= u:
            return f"${x / u:.2f}{s}"
    return f"${x:.0f}"


def col32(r, g, b, a=1.0):
    return imgui.get_color_u32(imgui.ImVec4(r, g, b, a))


def angles(d):
    d = np.asarray(d, "f8")
    return math.atan2(d[2], d[0]), math.asin(d[1] / np.linalg.norm(d))


class App:
    def __init__(self):
        self.ctx = moderngl.create_context()
        self._apply_ui_theme()
        print("GL:", self.ctx.info.get("GL_RENDERER"), "| MSAA", MSAA)
        self.belt_scale = float(getattr(ARGS, "belt_scale", 1.0))
        t0 = self.t0 = time.time()
        self.clock0 = time.perf_counter()
        self.b = Belt(N, seed=ARGS.seed, belt_scale=self.belt_scale)
        print(f"generated {len(self.b.g):,} asteroids (seed={ARGS.seed}, belt_scale={self.belt_scale:.2f}) in {time.time() - t0:.1f}s")
        self.g = self.b.g
        self.r = Renderer(self.ctx, self.g, belt_scale=self.belt_scale)
        # sim
        self.t, self.paused, self.rate_exp = 0.0, False, -0.8
        self.scan, self.scan_active, self.scan_dur = 0.0, True, 14.0
        # view
        self.color_mode, self.tflags = 0, [True, True, True]
        self.cut_pct, self.rscale, self.dust, self.gain, self.bloom, self.exposure = 0.0, 1.8, 0.85, 1.0, 0.6, 1.0
        self.pscale, self.show_planets = 1.0, True
        self.show_orbits = self.show_labels = self.show_targets = True
        # camera
        self.fov, self.speed_exp = 60.0, 0.0
        self.mode, self.sel, self.tgt = "free", -1, None
        self.dist = self.dist_t = 1.0
        self.pivot, self.offset = np.zeros(3), np.zeros(3)
        self.looking = False
        self.view((0, 6.0, 9.2))
        # targets + worker
        self.top = []
        self.cam = None
        self.sel_pos = np.zeros(3)
        self._census()
        # background worker
        self.worker = BeltWorker(self.b)
        self.worker.start()
        # UI state
        self.cinema_mode = False
        self.active_tab_right = 0   # 0=PROSPECTS 1=ASSAY 2=FLEET 3=SCIENCE
        self.quick_asteroid = 0
        self.quick_planet = 0
        self.xray_slice = 1.0       # Start with a full 3D volume; cut planes are optional.
        self.xray_gain = 1.2        # core radiometry contrast
        self.xray_frame_time = None

    def _apply_ui_theme(self):
        style = imgui.get_style()
        style.scale_all_sizes(1.08)
        style.font_scale_main = 1.05
        style.window_padding = imgui.ImVec2(12, 10)
        style.frame_padding = imgui.ImVec2(9, 6)
        style.item_spacing = imgui.ImVec2(8, 7)
        style.window_rounding = 8
        style.child_rounding = 6
        style.frame_rounding = 5
        style.grab_rounding = 5
        style.scrollbar_rounding = 8
        colors = {
            imgui.Col_.text: (0.87, 0.92, 0.97, 1.00),
            imgui.Col_.text_disabled: (0.48, 0.57, 0.66, 1.00),
            imgui.Col_.window_bg: (0.025, 0.040, 0.060, 0.97),
            imgui.Col_.child_bg: (0.035, 0.055, 0.080, 0.94),
            imgui.Col_.popup_bg: (0.045, 0.070, 0.100, 0.98),
            imgui.Col_.border: (0.16, 0.24, 0.31, 0.80),
            imgui.Col_.frame_bg: (0.08, 0.13, 0.18, 1.00),
            imgui.Col_.frame_bg_hovered: (0.11, 0.22, 0.28, 1.00),
            imgui.Col_.frame_bg_active: (0.10, 0.31, 0.36, 1.00),
            imgui.Col_.title_bg: (0.035, 0.055, 0.080, 1.00),
            imgui.Col_.title_bg_active: (0.055, 0.095, 0.130, 1.00),
            imgui.Col_.button: (0.08, 0.18, 0.23, 1.00),
            imgui.Col_.button_hovered: (0.10, 0.34, 0.39, 1.00),
            imgui.Col_.button_active: (0.08, 0.43, 0.46, 1.00),
            imgui.Col_.header: (0.08, 0.17, 0.22, 1.00),
            imgui.Col_.header_hovered: (0.10, 0.29, 0.34, 1.00),
            imgui.Col_.header_active: (0.09, 0.36, 0.40, 1.00),
            imgui.Col_.check_mark: (0.29, 0.88, 0.83, 1.00),
            imgui.Col_.slider_grab: (0.20, 0.64, 0.66, 1.00),
            imgui.Col_.slider_grab_active: (0.35, 0.91, 0.86, 1.00),
            imgui.Col_.separator: (0.17, 0.25, 0.32, 0.75),
        }
        for color_id, value in colors.items():
            style.set_color_(color_id, imgui.ImVec4(*value))


    # ---------------- helpers ----------------
    def _census(self):
        b = self.b
        tot = b.mass.sum()
        self.stats_n = [int((b.typ == k).sum()) for k in range(3)]
        self.stats_m = [float(b.mass[b.typ == k].sum() / tot) for k in range(3)]
        self.stats_top4 = float(np.sort(b.mass)[-4:].sum() / tot)
        m = b.mass * b.metal
        self.stats_metal = [float((m * x).sum() / 1000) for x in (b.f_fe, b.f_ni, b.f_co, b.f_pgm)]

    def view(self, eye, target=(0, 0, 0)):
        self.mode = "free"
        self.eye = np.array(eye, "f8")
        self.yaw, self.pitch = angles(np.array(target, "f8") - self.eye)
        self._yaw_target, self._pitch_target = self.yaw, self.pitch

    def fwd(self):
        cp = math.cos(self.pitch)
        return np.array([cp * math.cos(self.yaw), math.sin(self.pitch), cp * math.sin(self.yaw)])

    def tmask(self):
        return np.array([1.0 if f else 0.0 for f in self.tflags])

    def select(self, i):
        self.sel = i
        self.r.set_sel_orbit(None if i < 0 else orbit_points(self.g, i))
        self.r.set_detail_instance(i)
        self.sel_pos = kepler_pos(self.g, self._view_time(), i)[0] if i >= 0 else np.zeros(3)

    def _view_time(self):
        if self.color_mode == 4:
            if self.xray_frame_time is None:
                self.xray_frame_time = self.t
            return self.xray_frame_time
        self.xray_frame_time = None
        return self.t

    def planet_pos(self):
        return planet_positions(self._view_time())

    def target_pos(self):
        if self.tgt[0] == "a":
            if self.tgt[1] == self.sel:
                return self.sel_pos
            return kepler_pos(self.g, self._view_time(), self.tgt[1])[0]
        return self.planet_pos()[self.tgt[1]]

    def target_name(self):
        if not self.tgt:
            return ""
        return self.b.name(self.tgt[1]) if self.tgt[0] == "a" else PLANETS[self.tgt[1]][0]

    def _begin_orbit(self, tp, dist_t):
        if self.mode == "free":
            self.dist = float(np.linalg.norm(tp - self.eye))
            self.pivot = self.eye + self.fwd() * self.dist
        self.offset = self.pivot - tp
        self.dist_t = dist_t
        self.mode = "orbit"

    def fly_to(self, i):
        self.select(i)
        self.tgt = ("a", i)
        self._begin_orbit(kepler_pos(self.g, self._view_time(), i)[0], 5.0 * vis_radius(float(self.g[i, 10])) * self.rscale)

    def fly_to_planet(self, k):
        self.tgt = ("p", k)
        self._begin_orbit(self.planet_pos()[k], 4.0 * PLANETS[k][3] * self.pscale)

    def release(self):
        self.mode = "free"

    def to_screen(self, p, W, H):
        m = self.cam.mvp
        h = m[:3, :3] @ p + m[:3, 3]
        w = float(m[3, :3] @ p + m[3, 3])
        if w <= 1e-9:
            return None
        return (h[0] / w * 0.5 + 0.5) * W, (1 - (h[1] / w * 0.5 + 0.5)) * H


    # ---------------- per-frame update ----------------
    def update(self, io):
        dt = min(io.delta_time, 0.1)
        if self.color_mode == 4:
            view_t = self._view_time()
        else:
            self.xray_frame_time = None
            view_t = self.t
        if not self.paused:
            self.t += dt * 10 ** self.rate_exp
        if self.color_mode != 4:
            view_t = self.t
        if self.sel >= 0:
            self.sel_pos = kepler_pos(self.g, view_t, self.sel)[0]
        else:
            self.sel_pos = np.zeros(3)
        if self.scan_active:
            self.scan += dt / self.scan_dur
            if self.scan >= 1.03:
                self.scan, self.scan_active = 1.03, False

        # sync background worker
        self.worker.sync_inputs(self.scan, self.tflags, self.cut_pct, view_t)
        top_idx, top_orbits, self._probes = self.worker.get_results()
        if top_idx != self.top:
            self.top = top_idx
            self.r.set_top_orbits(top_orbits)

        k = lambda key: imgui.is_key_down(key)
        free_input = not io.want_capture_mouse
        if imgui.is_mouse_clicked(1) and free_input:
            self.looking = True
        if not imgui.is_mouse_down(1):
            self.looking = False
        if self.looking:
            self._yaw_target += io.mouse_delta.x * 0.0025
            self._pitch_target = float(np.clip(
                self._pitch_target - io.mouse_delta.y * 0.0025, -1.55, 1.55
            ))
        # Smooth one-frame mouse-delta spikes while preserving the final camera angle.
        angle_blend = 1.0 - math.exp(-dt * 24.0)
        self.yaw += (self._yaw_target - self.yaw) * angle_blend
        self.pitch += (self._pitch_target - self.pitch) * angle_blend
        if free_input and io.mouse_wheel != 0:
            if self.mode == "free":
                self.speed_exp = float(np.clip(self.speed_exp + io.mouse_wheel * 0.1, -4, 1.5))
            else:
                self.dist_t *= 0.85 ** io.mouse_wheel
        fwd = self.fwd()
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        v = (fwd * (k(imgui.Key.w) - k(imgui.Key.s)) + right * (k(imgui.Key.d) - k(imgui.Key.a))
             + np.array([0, 1.0, 0]) * (k(imgui.Key.e) - k(imgui.Key.q)))
        if self.mode == "orbit" and np.any(v):
            self.release()
        if self.mode == "free":
            sp = 10 ** self.speed_exp * (5.0 if k(imgui.Key.left_shift) else 1.0) * (0.2 if k(imgui.Key.left_ctrl) else 1.0)
            self.eye = self.eye + v * sp * dt
        else:
            tp = self.target_pos()
            self.offset *= math.exp(-dt * 3.0)
            self.pivot = tp + self.offset
            self.dist += (self.dist_t - self.dist) * (1 - math.exp(-dt * 3.0))
            self.eye = self.pivot - fwd * self.dist
        if imgui.is_key_pressed(imgui.Key.space, False):
            self.paused = not self.paused
        if imgui.is_key_pressed(imgui.Key.f, False) and self.sel >= 0:
            self.fly_to(self.sel)
        if imgui.is_key_pressed(imgui.Key.escape, False):
            if self.mode == "orbit":
                self.release()
            else:
                self.select(-1)
        if imgui.is_key_pressed(imgui.Key.tab, False):
            self.cinema_mode = not self.cinema_mode

        W, H = io.display_size.x, io.display_size.y
        self.cam = make_cam(self.eye, fwd, self.fov, W / max(H, 1))
        if imgui.is_mouse_clicked(0) and free_input and self.r.size:
            raw = self.r.pick(io.mouse_pos.x, io.mouse_pos.y, W, H)
            if raw >= 10000000:            # planet click
                if raw - 10000000 < len(PLANETS):
                    self.fly_to_planet(raw - 10000000)
            elif raw == 9999998:           # sun click (9999999-1)
                pass                       # could fly to origin
            elif 0 <= raw < len(self.g):
                self.select(raw)
                self.sel_pos = kepler_pos(self.g, self._view_time(), self.sel)[0]
        if imgui.is_mouse_double_clicked(0) and free_input and self.sel >= 0:
            self.fly_to(self.sel)


    # ------------------------------------------------------------------ #
    #  DOCKED UI                                                           #
    # ------------------------------------------------------------------ #
    PANEL_W  = 340        # left and right panel width
    TOP_H    = 40         # top bar height
    BOT_H    = 38         # bottom ribbon height

    def _dock(self, title, x, y, w, h, flags=0):
        """Lock a window to screen coords with no decorations."""
        imgui.set_next_window_pos(imgui.ImVec2(x, y), imgui.Cond_.always)
        imgui.set_next_window_size(imgui.ImVec2(w, h), imgui.Cond_.always)
        imgui.set_next_window_bg_alpha(0.94)
        base = (imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_resize |
                imgui.WindowFlags_.no_collapse | imgui.WindowFlags_.no_title_bar |
                imgui.WindowFlags_.no_saved_settings)
        return imgui.begin(title, True, base | flags)[0]

    # ---- TOP BAR ------------------------------------------------------ #
    def ui_top_bar(self, W, H):
        if self._dock("##topbar", 0, 0, W, self.TOP_H):
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.4, 0.9, 1.0, 1.0))
            imgui.text("ASTEROID PROSPECTOR")
            imgui.pop_style_color()
            imgui.same_line(spacing=12)
            imgui.text_colored(imgui.ImVec4(0.56, 0.65, 0.74, 1.0), "MISSION CONTROL")
            imgui.same_line(spacing=24)
            mode = f"FOLLOWING  {self.target_name()}" if self.mode == "orbit" else "FREE FLIGHT"
            imgui.text_colored(imgui.ImVec4(0.43, 0.88, 0.79, 1.0), mode)
            if self.paused:
                imgui.same_line(spacing=14)
                imgui.text_colored(imgui.ImVec4(1.0, 0.74, 0.32, 1.0), "PAUSED")
            imgui.set_cursor_pos_x(W - 150)
            label = "Exit cinema" if self.cinema_mode else "Cinema  [Tab]"
            if imgui.button(label):
                self.cinema_mode = not self.cinema_mode
        imgui.end()

    # ---- BOTTOM RIBBON ----------------------------------------------- #
    def ui_bottom_ribbon(self, W, H):
        if self._dock("##botribbon", 0, H - self.BOT_H, W, self.BOT_H):
            io = imgui.get_io()
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.6, 0.85, 1.0, 1.0))
            imgui.text(f"{len(self.g):,} bodies")
            imgui.pop_style_color()
            imgui.same_line(spacing=10)
            fps = io.framerate
            fp_col = imgui.ImVec4(0.3, 1.0, 0.4, 1.0) if fps >= 55 else imgui.ImVec4(1.0, 0.7, 0.2, 1.0)
            imgui.text_colored(fp_col, f"{fps:.0f} FPS")
            imgui.same_line(spacing=10)
            imgui.text_colored(imgui.ImVec4(0.7, 0.76, 0.85, 0.95), f"Year {self.t:.2f}")
            imgui.same_line(spacing=20)
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.55, 0.64, 0.73, 0.95))
            imgui.text("RMB look  ·  WASD move  ·  Wheel speed/zoom  ·  Double-click/F travel  ·  Space pause  ·  Esc release")
            imgui.pop_style_color()
            imgui.set_cursor_pos_x(W - 90)
            imgui.text_colored(imgui.ImVec4(0.38, 0.79, 0.72, 0.95), "SYSTEM OK")
        imgui.end()

    # ---- LEFT PANEL --------------------------------------------------- #
    def ui_left_panel(self, W, H):
        pw = min(self.PANEL_W, max(280, int(W * 0.27)))
        ph = H - self.TOP_H - self.BOT_H
        if not self._dock("##leftpanel", 0, self.TOP_H, pw, ph):
            imgui.end()
            return

        open_by_default = imgui.TreeNodeFlags_.default_open
        if imgui.collapsing_header("Navigate", open_by_default):
            e = self.eye
            imgui.text_colored(imgui.ImVec4(0.58, 0.68, 0.78, 1.0),
                               f"Position  {e[0]:+.3f}, {e[1]:+.3f}, {e[2]:+.3f} AU")
            imgui.text_colored(imgui.ImVec4(0.58, 0.68, 0.78, 1.0),
                               f"Sun range  {np.linalg.norm(e):.3f} AU")
            _, self.fov = imgui.slider_float("Field of view", self.fov, 30.0, 100.0, "%.0f deg")
            _, self.speed_exp = imgui.slider_float(
                "Free-flight speed", self.speed_exp, -4.0, 1.5, "10^%.1f AU/s")
            views = (("Home", (0, 6.0, 9.2)), ("Top", (0, 14.5, 0.3)),
                     ("Side", (0, 0.8, 10.5)))
            for idx, (label, pos) in enumerate(views):
                if imgui.button(label):
                    self.view(pos)
                if idx < len(views) - 1:
                    imgui.same_line()
            if imgui.button("Release follow", imgui.ImVec2(-1, 0)):
                self.release()

            imgui.text("Quick destination")
            imgui.set_next_item_width(-72)
            _, self.quick_asteroid = imgui.combo(
                "Asteroid", self.quick_asteroid, [q[0] for q in NAMED])
            imgui.same_line()
            if imgui.button("Fly##quick_asteroid"):
                self.fly_to(self.quick_asteroid)
            imgui.set_next_item_width(-72)
            _, self.quick_planet = imgui.combo(
                "Planet", self.quick_planet, [p[0] for p in PLANETS])
            imgui.same_line()
            if imgui.button("Fly##quick_planet"):
                self.fly_to_planet(self.quick_planet)
            if self.top and imgui.button("Fly to best prospect", imgui.ImVec2(-1, 0)):
                self.fly_to(self.top[0])

        if imgui.collapsing_header("Simulation", open_by_default):
            label = "Resume simulation" if self.paused else "Pause simulation"
            if imgui.button(label, imgui.ImVec2(-1, 30)):
                self.paused = not self.paused
            _, self.rate_exp = imgui.slider_float(
                "Time speed", self.rate_exp, -3.0, 1.0, "10^%.1f yr/s")
            imgui.text_colored(imgui.ImVec4(0.58, 0.68, 0.78, 1.0),
                               f"Mission elapsed  {self.t:.2f} yr")

        if imgui.collapsing_header("Display & filters", open_by_default):
            previous_mode = self.color_mode
            _, self.color_mode = imgui.combo(
                "Color mode", self.color_mode,
                ["Natural", "Asteroid type", "Metal content", "Prospect score", "X-Ray tomography"])
            if self.color_mode == 4 and previous_mode != 4:
                self.xray_slice = 1.0
            is_xr = self.color_mode == 4
            if imgui.button("Exit X-Ray" if is_xr else "Open X-Ray tomography",
                            imgui.ImVec2(-1, 28)):
                self.color_mode = 0 if is_xr else 4
                if not is_xr:
                    self.xray_slice = 1.0
                    self.active_tab_right = 1
            if is_xr:
                imgui.text("Full 3D volume by default; cuts stay fixed to the asteroid.")
                _, self.xray_slice = imgui.slider_float(
                    "Slice position", self.xray_slice, -1.0, 1.0, "%.2f")
                _, self.xray_gain = imgui.slider_float(
                    "Tomography gain", self.xray_gain, 0.4, 3.0, "%.1fx")
                for label, value in (("Full view", 1.0), ("Half cut", 0.0), ("Deep cut", -0.35)):
                    if imgui.button(label):
                        self.xray_slice = value
                    if label != "Deep cut":
                        imgui.same_line()

            imgui.text("Asteroid classes")
            for i, name in enumerate(("C-type", "S-type", "M-type")):
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(*TYPE_COL[i], 1.0))
                _, self.tflags[i] = imgui.checkbox(name, self.tflags[i])
                imgui.pop_style_color()
                if i < 2:
                    imgui.same_line()
            _, self.cut_pct = imgui.slider_float(
                "Minimum prospect rank", self.cut_pct, 0.0, 99.9, "%.1f%%")
            _, self.rscale = imgui.slider_float("Asteroid size", self.rscale, 0.5, 8.0)
            _, self.pscale = imgui.slider_float("Planet size", self.pscale, 0.3, 4.0)

        if imgui.collapsing_header("Lighting & map overlays"):
            _, self.dust = imgui.slider_float("Dust haze", self.dust, 0.0, 3.0)
            _, self.gain = imgui.slider_float("Scene brightness", self.gain, 0.2, 3.0)
            _, self.bloom = imgui.slider_float("Bloom", self.bloom, 0.0, 2.0)
            _, self.exposure = imgui.slider_float("Exposure", self.exposure, 0.4, 2.5)
            _, self.show_orbits = imgui.checkbox("Orbital paths", self.show_orbits)
            imgui.same_line()
            _, self.show_labels = imgui.checkbox("Labels", self.show_labels)
            _, self.show_planets = imgui.checkbox("Planets", self.show_planets)
            imgui.same_line()
            _, self.show_targets = imgui.checkbox("Target markers", self.show_targets)

        imgui.end()

    # ---- RIGHT PANEL -------------------------------------------------- #
    def ui_right_panel(self, W, H):
        pw = min(self.PANEL_W, max(280, int(W * 0.27)))
        ph = H - self.TOP_H - self.BOT_H
        if not self._dock("##rightpanel", W - pw, self.TOP_H, pw, ph):
            imgui.end()
            return

        imgui.text_colored(imgui.ImVec4(0.55, 0.68, 0.78, 1.0), "WORKSPACE")
        imgui.spacing()
        tab_labels = ["Prospects", "Assay", "Fleet", "Science"]
        tab_width = (pw - 38) * 0.5
        for ti, lbl in enumerate(tab_labels):
            active = (self.active_tab_right == ti)
            if active:
                imgui.push_style_color(imgui.Col_.button,         imgui.ImVec4(0.1, 0.4, 0.55, 1.0))
                imgui.push_style_color(imgui.Col_.button_hovered, imgui.ImVec4(0.15, 0.5, 0.65, 1.0))
            if imgui.button(lbl + f"##tab{ti}", imgui.ImVec2(tab_width, 28)):
                self.active_tab_right = ti
            if active:
                imgui.pop_style_color(2)
            if ti % 2 == 0:
                imgui.same_line()
        imgui.separator()

        # ---- TAB 0 : PROSPECTS ---- #
        if self.active_tab_right == 0:
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.4, 0.9, 1.0, 1.0))
            imgui.separator_text("  SCAN SWEEP")
            imgui.pop_style_color()
            lab = "⟳ Rescan" if self.scan > 0 else "▶ Start Scan"
            if imgui.button(lab):
                self.scan, self.scan_active = 0.0, True
            imgui.same_line()
            if imgui.button("★ Reveal All"):
                self.scan, self.scan_active = 1.03, False
            _, self.scan_dur = imgui.slider_float("Sweep (s)", self.scan_dur, 3.0, 60.0, "%.0f")
            f = min(self.scan, 1.0)
            imgui.push_style_color(imgui.Col_.plot_histogram, imgui.ImVec4(0.1, 0.8, 0.9, 0.9))
            imgui.progress_bar(f, imgui.ImVec2(-1, 0), f"  {f * 100:.0f}%  ({int(f * len(self.g)):,} bodies revealed)")
            imgui.pop_style_color()

            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.4, 0.9, 1.0, 1.0))
            imgui.separator_text("  TOP TARGETS")
            imgui.pop_style_color()
            imgui.text_colored(imgui.ImVec4(0.55, 0.55, 0.65, 0.85),
                               "Score = ore_value × log(D) × exp(−Δv/3)")
            if not self.top:
                imgui.text_colored(imgui.ImVec4(1, 0.7, 0.3, 0.9), "  Run a scan to reveal targets.")
            b = self.b
            if self.top:
                best_i = self.top[0]
                imgui.text_colored(imgui.ImVec4(0.45, 0.95, 0.85, 1.0),
                                   f"  Top scanned prospect: {b.name(best_i)}  •  {money(b.ore_value[best_i])}/t")
                if imgui.button("Route top scanned target"):
                    self.fly_to(best_i)
                imgui.separator()
            for k, i in enumerate(self.top):
                scanned = self.g[i, 13] < self.scan
                rank_str = f"top {(1-b.rank[i])*100:.1f}%"
                type_col = imgui.ImVec4(*TYPE_COL[b.typ[i]], 1.0)
                imgui.push_style_color(imgui.Col_.text, type_col)
                imgui.text(f"  #{k+1}  {b.name(i)}")
                imgui.pop_style_color()
                imgui.same_line()
                imgui.text_colored(imgui.ImVec4(0.5, 0.5, 0.6, 0.9),
                                   f"[{TYPE_SHORT[b.typ[i]]}]  {b.D[i]:.0f} km  {rank_str}")
                if scanned:
                    imgui.text_colored(imgui.ImVec4(0.3, 1.0, 0.6, 0.9),
                                       f"    {money(b.ore_value[i])}/t  Δv {b.dv[i]:.1f} km/s")
                else:
                    imgui.text_colored(imgui.ImVec4(0.8, 0.5, 0.2, 0.8), "    [UNSCANNED]")
                if imgui.selectable(f"  → Select / Fly-to##top{k}", i == self.sel,
                                    imgui.SelectableFlags_.allow_overlap)[0]:
                    self.select(i)
                if imgui.is_item_hovered() and imgui.is_mouse_double_clicked(0):
                    self.fly_to(i)
                imgui.separator()

            # ---- SELECTED BODY card ----
            if self.sel >= 0:
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.4, 0.9, 1.0, 1.0))
                imgui.separator_text("  SELECTED BODY")
                imgui.pop_style_color()
                i = self.sel
                # Header
                imgui.text_colored(imgui.ImVec4(*TYPE_COL[b.typ[i]], 1), f"  {b.name(i)}")
                imgui.same_line()
                imgui.text_colored(imgui.ImVec4(0.6, 0.6, 0.7, 0.9), f"  {TYPE_NAMES[b.typ[i]]}")

                # Physical section
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Physical ──────────────────")
                imgui.pop_style_color()
                r_m = b.D[i] * 500.0                        # radius in metres
                G = 6.674e-11
                g_surf = G * b.mass[i] / (r_m ** 2)        # m/s²
                v_esc  = math.sqrt(2 * G * b.mass[i] / r_m) # m/s
                # Rough rotation: Pravec & Harris 2000 — fast rotators are small
                rot_hr = max(2.2, 3.6 * (b.D[i] / 100.0) ** 0.4 + 0.7 * float(b.e[i]) * 5.0)
                # Simple albedo by type: M=0.17, S=0.20, C=0.06
                alb = [0.057, 0.197, 0.168][b.typ[i]]
                # Hill sphere (relative to Sun, simplified at 1 AU base)
                r_hill_km = b.a[i] * 1.496e8 * (b.mass[i] / (3 * 2e30)) ** (1/3)
                imgui.text(f"  Diameter       {b.D[i]:.1f} km")
                imgui.text(f"  Mass           {b.mass[i]:.3e} kg")
                imgui.text(f"  Bulk density   {b.rho[i]:.0f} kg/m³")
                imgui.text(f"  Surface grav   {g_surf*100:.2f} cm/s²")
                imgui.text(f"  Escape vel     {v_esc:.2f} m/s")
                imgui.text(f"  Rot. period    ~{rot_hr:.1f} h  (est.)")
                imgui.text(f"  Geometric alb  {alb:.3f}")
                imgui.text(f"  Hill sphere    {r_hill_km:.1f} km")

                # Orbital section
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Orbital ──────────────────")
                imgui.pop_style_color()
                per_yr = b.a[i] ** 1.5
                q_au   = b.a[i] * (1 - b.e[i])    # perihelion
                Q_au   = b.a[i] * (1 + b.e[i])    # aphelion
                imgui.text(f"  Semi-major a   {b.a[i]:.4f} AU")
                imgui.text(f"  Eccentricity e {b.e[i]:.4f}")
                imgui.text(f"  Inclination i  {math.degrees(b.inc[i]):.2f}°")
                imgui.text(f"  Perihelion q   {q_au:.4f} AU")
                imgui.text(f"  Aphelion Q     {Q_au:.4f} AU")
                imgui.text(f"  Period         {per_yr:.3f} yr  ({per_yr*365.25:.0f} d)")

                # Mission section
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Mission ──────────────────")
                imgui.pop_style_color()
                dist = float(np.linalg.norm(self.sel_pos - self.cam.eye)) if self.cam else 0.0
                transit_yr = 0.8 + 0.45 * b.a[i]
                imgui.text(f"  Δv (Earth→)    {b.dv[i]:.2f} km/s")
                imgui.text(f"  Transit time   ~{transit_yr:.1f} yr")
                imgui.text(f"  Mission score  top {(1-b.rank[i])*100:.2f}%")
                imgui.text(f"  Range now      {dist:.5f} AU")
                scanned_body = self.g[i, 13] < self.scan
                if scanned_body:
                    imgui.text(f"  Ore value      {money(b.ore_value[i])}/t")
                    haul_10kt = b.ore_value[i] * 1e4
                    imgui.text(f"  10 kt haul     {money(haul_10kt)}")
                else:
                    imgui.text_colored(imgui.ImVec4(1, 0.5, 0.2, 0.9), "  Ore data: UNSCANNED")

                imgui.spacing()
                if imgui.button("Fly to##selfly"):
                    self.fly_to(i)
                imgui.same_line()
                if imgui.button("Deselect"):
                    self.select(-1)
                imgui.same_line()
                if imgui.button("🚀 Dispatch Probe"):
                    self.worker.request_probe(i)
                    self.active_tab_right = 2

        # ---- TAB 1 : SPECTRAL ASSAY ---- #
        elif self.active_tab_right == 1:
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.4, 0.9, 1.0, 1.0))
            imgui.separator_text("  SPECTRAL ASSAY")
            imgui.pop_style_color()
            i = self.sel
            if i < 0:
                imgui.text_colored(imgui.ImVec4(0.7, 0.7, 0.5, 0.9),
                                   "Select an asteroid first,\nthen switch to this tab.")
            elif self.g[i, 13] >= self.scan:
                imgui.text_colored(imgui.ImVec4(1, 0.5, 0.2, 1.0), "⚠  REGION UNSCANNED")
                imgui.text("Scan this region of the belt\nto reveal spectral data.")
                f = min(self.scan, 1.0)
                imgui.text(f"Current sweep: {f*100:.0f}%")
            else:
                b = self.b
                imgui.text_colored(imgui.ImVec4(*TYPE_COL[b.typ[i]], 1), f"  {b.name(i)}")
                imgui.text_colored(imgui.ImVec4(0.6, 0.6, 0.7, 0.9), f"  {TYPE_NAMES[b.typ[i]]}")
                imgui.separator()

                # Metal fraction bar
                mt = float(b.metal[i])
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Bulk Composition ──────────")
                imgui.pop_style_color()
                imgui.push_style_color(imgui.Col_.plot_histogram, imgui.ImVec4(0.2, 0.9, 0.5, 0.9))
                imgui.progress_bar(mt, imgui.ImVec2(-1, 0), f"  Metal fraction  {mt*100:.1f}%")
                imgui.pop_style_color()
                imgui.push_style_color(imgui.Col_.plot_histogram, imgui.ImVec4(0.6, 0.45, 0.2, 0.8))
                imgui.progress_bar(1.0 - mt, imgui.ImVec2(-1, 0), f"  Silicate/C      {(1-mt)*100:.1f}%")
                imgui.pop_style_color()

                # Metal breakdown
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Metal Breakdown ───────────")
                imgui.pop_style_color()
                metal_mass = b.mass[i] * mt / 1000.0   # tonnes
                elements = [
                    ("Fe  Iron",       b.f_fe[i],  PRICE["fe"],  imgui.ImVec4(0.8, 0.5, 0.3, 0.9)),
                    ("Ni  Nickel",     b.f_ni[i],  PRICE["ni"],  imgui.ImVec4(0.6, 0.8, 0.5, 0.9)),
                    ("Co  Cobalt",     b.f_co[i],  PRICE["co"],  imgui.ImVec4(0.4, 0.6, 1.0, 0.9)),
                    ("PGM Platinum grp", b.f_pgm[i], PRICE["pgm"], imgui.ImVec4(1.0, 0.9, 0.3, 0.9)),
                ]
                for name, frac, price, col in elements:
                    imgui.push_style_color(imgui.Col_.plot_histogram, col)
                    imgui.progress_bar(frac, imgui.ImVec2(-1, 0),
                                       f"  {name:<18} {frac*100:5.2f}%")
                    imgui.pop_style_color()
                    em = metal_mass * frac
                    imgui.text_colored(imgui.ImVec4(0.6, 0.6, 0.7, 0.85),
                                       f"    mass {em:.2e} t  ·  {money(price)}/t")

                # Economics
                imgui.separator()
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Economics ─────────────────")
                imgui.pop_style_color()
                imgui.text(f"  Ore value         {money(b.ore_value[i])}/t")
                imgui.text(f"  Total metal mass  {metal_mass:.3e} t")
                imgui.text(f"  Gross inventory   {money(b.ore_value[i] * metal_mass)}")
                imgui.text(f"  10 kt sample haul {money(b.ore_value[i] * 1e4)}")
                imgui.text(f"  100 kt cargo      {money(b.ore_value[i] * 1e5)}")

                # Mining difficulty
                imgui.separator()
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Mining Difficulty ─────────")
                imgui.pop_style_color()
                r_m = b.D[i] * 500.0
                G = 6.674e-11
                g_s = G * b.mass[i] / (r_m ** 2)
                v_e = math.sqrt(2 * G * b.mass[i] / r_m)
                diff = min(1.0, b.dv[i] / 15.0)
                difficulty_lbl = ("LOW" if diff < 0.33 else "MEDIUM" if diff < 0.66 else "HIGH")
                diff_col = (imgui.ImVec4(0.3, 1.0, 0.4, 0.9) if diff < 0.33
                            else imgui.ImVec4(1.0, 0.8, 0.2, 0.9) if diff < 0.66
                            else imgui.ImVec4(1.0, 0.3, 0.3, 0.9))
                imgui.push_style_color(imgui.Col_.plot_histogram, diff_col)
                imgui.progress_bar(diff, imgui.ImVec2(-1, 0), f"  {difficulty_lbl}")
                imgui.pop_style_color()
                imgui.text(f"  Surface grav  {g_s*100:.3f} cm/s²")
                imgui.text(f"  Escape vel    {v_e:.2f} m/s")
                imgui.text(f"  Δv mission    {b.dv[i]:.2f} km/s")

                # Subsurface Radar & Tomography Section
                imgui.separator()
                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.2, 0.9, 1.0, 1.0))
                imgui.separator_text("  🔬 SUBSURFACE TOMOGRAPHY")
                imgui.pop_style_color()

                r_core_frac = min(0.82, max(0.12, (max(0.001, mt) ** 0.3333) * 0.90))
                r_core_km = (b.D[i] * 0.5) * r_core_frac
                vol_core_km3 = (4.0 / 3.0) * math.pi * (r_core_km ** 3)
                vol_tot_km3 = (4.0 / 3.0) * math.pi * ((b.D[i] * 0.5) ** 3)
                core_vol_pct = (vol_core_km3 / max(1e-9, vol_tot_km3)) * 100.0

                imgui.text(f"  Core Radius      {r_core_km:.1f} km  ({r_core_frac*100:.0f}% of R)")
                imgui.text(f"  Core Volume      {vol_core_km3:.2e} km³  ({core_vol_pct:.1f}% vol)")
                imgui.text(f"  Tomography Slice {self.xray_slice:+.2f}")

                imgui.spacing()
                is_xr2 = (self.color_mode == 4)
                btn_lbl = "🪐 Switch to Natural" if is_xr2 else "🔬 Enable X-Ray View"
                if imgui.button(btn_lbl, imgui.ImVec2(-1, 24)):
                    self.color_mode = 0 if is_xr2 else 4
                    if not is_xr2:
                        self.xray_slice = 1.0

                imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
                imgui.text("  ── Radiometric Legend ────────")
                imgui.pop_style_color()
                imgui.text_colored(imgui.ImVec4(1.0, 0.68, 0.24, 1.0), "  🟧 Dense Ni-Fe Core  (7.8 g/cm³)")
                imgui.text_colored(imgui.ImVec4(0.15, 0.95, 1.0, 1.0), "  🟦 PGM / Platinum Veins (21.4 g/cm³)")
                imgui.text_colored(imgui.ImVec4(0.35, 0.72, 0.38, 1.0), "  🟩 Silicate Mantle   (3.3 g/cm³)")
                imgui.text_colored(imgui.ImVec4(0.20, 0.92, 1.0, 1.0), "  🩵 Hydrated Volatiles/Ice")

        # ---- TAB 2 : FLEET / DRONES ---- #
        elif self.active_tab_right == 2:
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.4, 0.9, 1.0, 1.0))
            imgui.separator_text("  FLEET STATUS")
            imgui.pop_style_color()
            probes = getattr(self, "_probes", [])
            total_val = sum(p["val"] for p in probes if p["progress"] >= 1.0)
            en_route  = sum(1 for p in probes if p["progress"] < 1.0)
            extracting = sum(1 for p in probes if p["progress"] >= 1.0)
            imgui.text(f"  Probes en route:   {en_route}")
            imgui.text(f"  Extracting:        {extracting}")
            imgui.text(f"  Cargo banked:      {money(total_val)}")
            imgui.separator()
            if not probes:
                imgui.spacing()
                imgui.text_colored(imgui.ImVec4(0.7, 0.7, 0.5, 0.9),
                                   "  No probes dispatched yet.\n\n"
                                   "  Select an asteroid in the\n"
                                   "  Prospects tab and click\n"
                                   "  '🚀 Dispatch Probe'.")
            for p in probes:
                prog = p["progress"]
                is_extracting = prog >= 1.0
                status_col = (imgui.ImVec4(0.3, 1.0, 0.5, 1.0) if is_extracting
                              else imgui.ImVec4(0.4, 0.8, 1.0, 1.0))
                icon = "⛏" if is_extracting else "🚀"
                imgui.text_colored(status_col, f"  {icon} {p['id']}")
                imgui.text(f"     Target: {p['name']}")
                imgui.push_style_color(imgui.Col_.plot_histogram,
                    imgui.ImVec4(0.2, 1.0, 0.5, 0.9) if is_extracting
                    else imgui.ImVec4(0.2, 0.6, 1.0, 0.8))
                imgui.progress_bar(prog, imgui.ImVec2(-1, 0), f"  {p['status']}")
                imgui.pop_style_color()
                remaining = max(0.0, (1.0 - prog) * p["transit_yr"])
                imgui.text_colored(imgui.ImVec4(0.6, 0.6, 0.7, 0.85),
                    f"     Δv {p['dv']:.1f} km/s  ·  transit {p['transit_yr']:.1f} yr"
                    + (f"  ·  ETA {remaining:.2f} yr" if not is_extracting else "  ·  ARRIVED"))
                imgui.text(f"     Cargo value  {money(p['val'])}")
                imgui.separator()

        # ---- TAB 3 : BELT SCIENCE ---- #
        elif self.active_tab_right == 3:
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.4, 0.9, 1.0, 1.0))
            imgui.separator_text("  BELT CENSUS")
            imgui.pop_style_color()
            imgui.text(f"  Simulated:  {len(self.g):,} bodies")
            imgui.text("  Real belt:  ~1.2M bodies > 1 km")
            imgui.text("  Total mass: ~3.0 × 10²¹ kg (4% Moon)")
            imgui.separator()

            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
            imgui.text("  ── Type distribution ──────────")
            imgui.pop_style_color()
            type_desc = ["C-type (carbonaceous, outer belt, water/organics)",
                         "S-type (silicaceous, inner/mid belt, stony-iron)",
                         "M-type (metallic, rare, Ni-Fe cores, HIGH VALUE)"]
            for k in range(3):
                imgui.text_colored(imgui.ImVec4(*TYPE_COL[k], 1.0), f"  {TYPE_SHORT[k]}")
                imgui.same_line()
                n_pct = self.stats_n[k] / len(self.g) * 100
                m_pct = self.stats_m[k] * 100
                imgui.push_style_color(imgui.Col_.plot_histogram, imgui.ImVec4(*TYPE_COL[k], 0.7))
                imgui.progress_bar(self.stats_n[k] / len(self.g), imgui.ImVec2(-1, 0),
                                   f"  {n_pct:.1f}% cnt  {m_pct:.1f}% mass")
                imgui.pop_style_color()
                imgui.text_colored(imgui.ImVec4(0.55, 0.55, 0.65, 0.8), f"     {type_desc[k]}")
            imgui.separator()
            imgui.text(f"  Top-4 bodies: {self.stats_top4*100:.0f}% of sample mass")

            # Kirkwood gaps
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
            imgui.separator_text("  KIRKWOOD GAPS (Jupiter resonances)")
            imgui.pop_style_color()
            gap_res = ["4:1", "3:1", "5:2", "7:3", "2:1", "5:3"]
            for j, (gc, gw) in enumerate(GAPS):
                resonance = gap_res[j] if j < len(gap_res) else "resonance"
                scaled_gc, scaled_gw = gc * self.belt_scale, gw * self.belt_scale
                imgui.text_colored(imgui.ImVec4(0.9, 0.6, 0.2, 0.9),
                                   f"  ▸ {resonance} ({scaled_gc:.2f} AU)")
                imgui.same_line()
                imgui.text_colored(imgui.ImVec4(0.5, 0.5, 0.6, 0.8), f"  ±{scaled_gw*1000:.0f} mAU")

            # Metal inventory
            m = self.stats_metal
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.75, 0.85, 1.0, 0.85))
            imgui.separator_text("  BELT METAL INVENTORY (sample)")
            imgui.pop_style_color()
            prices = [PRICE["fe"], PRICE["ni"], PRICE["co"], PRICE["pgm"]]
            names_e = ["Fe (Iron)", "Ni (Nickel)", "Co (Cobalt)", "PGM"]
            for j, (n_e, qty, pr) in enumerate(zip(names_e, m, prices)):
                imgui.text(f"  {n_e:<14}  {qty:.2e} t  ·  {money(qty * pr)}")

            # Economic grand total
            imgui.separator()
            total_val_all = sum(q * p for q, p in zip(m, prices))
            imgui.push_style_color(imgui.Col_.text, imgui.ImVec4(0.3, 1.0, 0.6, 1.0))
            imgui.text(f"  TOTAL gross value  {money(total_val_all)}")
            imgui.pop_style_color()
            imgui.text_colored(imgui.ImVec4(0.5, 0.5, 0.65, 0.8),
                               "  (sample only, actual belt ~6,000× larger)")

        imgui.end()
    def overlay(self, io):
        W, H = io.display_size.x, io.display_size.y
        dl = imgui.get_foreground_draw_list()
        cam = self.cam

        def label(p, text, col, r=3.5, ring=False):
            s = self.to_screen(p, W, H)
            if s:
                if ring:
                    dl.add_circle(imgui.ImVec2(*s), r, col, 0, 1.2)
                else:
                    dl.add_circle_filled(imgui.ImVec2(*s), r, col)
                dl.add_text(imgui.ImVec2(s[0] + r + 5, s[1] - 7), col, text)

        if self.show_labels:
            label(np.zeros(3), "Sun", col32(1, 0.85, 0.5), 2.0)
            pcol = [(0.7, 0.7, 0.7), (1, 0.85, 0.5), (0.4, 0.7, 1),
                    (1, 0.5, 0.35), (1, 0.75, 0.45), (0.9, 0.8, 0.55)]
            for k, p in enumerate(self.planet_pos()):
                d = float(np.linalg.norm(p - cam.eye))
                rpx = PLANETS[k][3] * self.pscale * cam.f / max(1e-9, d) * H * 0.5
                label(p, PLANETS[k][0], col32(*pcol[k], 0.9), max(9.0, rpx + 5.0), ring=True)
            for i, q in enumerate(NAMED):
                if i != self.sel:
                    label(kepler_pos(self.g, self._view_time(), i)[0], q[0].split()[1],
                          col32(*TYPE_COL[q[1]], 0.8), 2.0)

        if self.show_targets and self.top:
            ps = kepler_pos(self.g, self._view_time(), self.top)
            for k, p in enumerate(ps):
                s = self.to_screen(p, W, H)
                if s and self.top[k] != self.sel:
                    c = col32(0.3, 1, 0.85, 0.9)
                    x, y = s
                    dl.add_quad(imgui.ImVec2(x, y - 8), imgui.ImVec2(x + 8, y),
                                imgui.ImVec2(x, y + 8), imgui.ImVec2(x - 8, y), c, 1.5)
                    dl.add_text(imgui.ImVec2(x + 10, y - 7), c, f"#{k+1}")

        if self.sel >= 0:
            s = self.to_screen(self.sel_pos, W, H)
            if s:
                x, y = s
                dist = float(np.linalg.norm(self.sel_pos - cam.eye))
                rpx = vis_radius(float(self.g[self.sel, 10])) * self.rscale * cam.f / max(1e-9, dist) * H * 0.5 * 1.4
                rpx = float(np.clip(rpx, 14.0, 300.0))
                c = col32(1, 1, 1, 0.95)
                L = rpx * 0.45
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    cx, cy = x + sx * rpx, y + sy * rpx
                    dl.add_line(imgui.ImVec2(cx, cy), imgui.ImVec2(cx - sx * L, cy), c, 2.0)
                    dl.add_line(imgui.ImVec2(cx, cy), imgui.ImVec2(cx, cy - sy * L), c, 2.0)
                dl.add_text(imgui.ImVec2(x + rpx + 8, y - rpx), c, self.b.name(self.sel))
                dl.add_text(imgui.ImVec2(x + rpx + 8, y - rpx + 15),
                            col32(0.6, 0.9, 1, 0.9), f"RNG {dist:.4f} AU")

    # ---- MASTER GUI --------------------------------------------------- #
    def frame_update(self):
        io = imgui.get_io()
        self.update(io)

    def gui(self):
        io = imgui.get_io()
        W, H = io.display_size.x, io.display_size.y
        self.ui_top_bar(W, H)
        self.ui_bottom_ribbon(W, H)
        if not self.cinema_mode:
            self.ui_left_panel(W, H)
            self.ui_right_panel(W, H)
        self.overlay(io)

    # ---- GPU DRAW ----------------------------------------------------- #
    def render(self):
        io = imgui.get_io()
        view_t = self._view_time()
        sc = io.display_framebuffer_scale
        W = max(1, int(io.display_size.x * sc.x))
        H = max(1, int(io.display_size.y * sc.y))
        self.r.resize(W, H)
        self.ctx.screen.viewport = (0, 0, W, H)
        pp = planet_positions(view_t)
        planets = [(pp[k], PLANETS[k][3] * self.pscale) for k in range(len(PLANETS))] if self.show_planets else []
        if self.sel >= 0:
            self.sel_pos = kepler_pos(self.g, view_t, self.sel)[0]
        P = dict(t=view_t, mode=self.color_mode, tmask=self.tmask(), cut=self.cut_pct / 100,
                 scan=self.scan, rscale=self.rscale, dust=self.dust, hazew=1700.0 / len(self.g),
                 clock=time.perf_counter() - self.clock0, gain=self.gain, sel=self.sel,
                 orbits=self.show_orbits, bloom=self.bloom, exposure=self.exposure, planets=planets,
                 xray_slice=self.xray_slice, xray_gain=self.xray_gain, sel_pos=self.sel_pos)
        self.r.draw(self.ctx.screen, self.cam, P)


app = None


def post_init():
    global app
    app = App()


def show_gui():
    if app:
        app.gui()


def custom_background():
    if app:
        app.frame_update()
        app.render()


def main():
    global ARGS, N
    ARGS = parse_args()
    N = ARGS.count
    rp = hello_imgui.RunnerParams()
    rp.app_window_params.window_title = "Asteroid Belt Prospector — Mission Control"
    rp.app_window_params.window_geometry.size = (1600, 900)
    rp.imgui_window_params.default_imgui_window_type = hello_imgui.DefaultImGuiWindowType.no_default_window
    rp.fps_idling.enable_idling = False
    rp.callbacks.post_init = post_init
    rp.callbacks.show_gui = show_gui
    rp.callbacks.custom_background = custom_background
    hello_imgui.run(rp)


if __name__ == "__main__":
    main()