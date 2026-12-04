# Asteroid Belt Prospector

Asteroid Belt Prospector is an interactive desktop visualization and lightweight
prospecting game about exploring a procedurally generated asteroid belt. It
combines an orbital-scene viewer with a fictional scan-and-assay loop: reveal
asteroids, compare their estimated composition and mission cost, select targets,
and dispatch mining probes.

The project is intentionally self-contained. The application, simulation,
interface, and GLSL shaders currently live in one Python file, `Belt.py`. The
asteroid population and most visual detail are generated locally at startup;
there is no remote service, downloaded ephemeris, external model library, or
asset bundle.

> **Scope and scientific status:** this is a visualization/game prototype, not
> an astronomy or mission-design tool. Asteroids are synthetic, orbital motion
> is an independent Kepler approximation, economics are fictional, and the
> X-ray view is a procedural material illustration rather than measured
> tomography.

## What it does

- Generates a reproducible population of small bodies in a belt-like region.
- Animates asteroid and planet positions using simple orbital models.
- Provides free-flight and target-following camera navigation.
- Renders a procedural star field, nebula, orbital guides, planets, and
  asteroids.
- Gives nearby and selected asteroids more surface detail than distant ones.
- Assigns asteroid types, compositions, ore values, and mission scores for a
  fictional scanning/prospecting workflow.
- Displays selected-body physical, orbital, material, and mission estimates.
- Simulates probe travel and extraction progress.
- Includes an experimental X-ray-style view of procedural internal materials.

## Requirements

- A Python installation compatible with the listed packages. The current
  workspace development environment uses Python 3.14; the project does not
  declare a supported-version range.
- A desktop session capable of opening a window.
- A GPU and driver that support OpenGL 3.3 or later.
- Python packages: NumPy, ModernGL, and `imgui-bundle`.

There is currently no `requirements.txt` or other dependency lock file, so
dependencies are not pinned to exact versions.

### Linux setup

From the project directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install numpy moderngl imgui-bundle
.venv/bin/python Belt.py
```

In the current workspace, `.venv` is already present. The application prints
the OpenGL renderer and generated body count when it starts. On Linux, the
source sets NVIDIA PRIME render-offload environment defaults if they have not
already been set.

### Windows setup

Open a terminal in the project directory and run:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install numpy moderngl imgui-bundle
.venv\Scripts\python Belt.py
```

If the window does not open, check that the active graphics driver exposes an
OpenGL 3.3-capable context and that the Python interpreter running `Belt.py`
has all three packages installed.

## Running and generation options

The population is generated once at launch. Close and restart the application
to change its size or seed; the in-app controls do not add or remove bodies.

```bash
.venv/bin/python Belt.py
.venv/bin/python Belt.py 50000
.venv/bin/python Belt.py 300000 --seed 23 --belt-scale 1.2
.venv/bin/python Belt.py 200000 --preset dense
.venv/bin/python Belt.py --preset wide
.venv/bin/python Belt.py --help
```

| Argument | Default | Meaning |
|---|---:|---|
| `count` | `200000` | Number of asteroids to generate; must be at least 5. |
| `--seed` | `7` | Random seed for the generated belt. Reusing the seed gives the same generated asteroid data. |
| `--belt-scale` | `1.0` | Scales the belt's inner/outer bounds, generated asteroid semi-major axes, named asteroid semi-major axes, gap locations, and the belt reference rings. It does not scale the planet orbits. Must be finite and greater than zero. |
| `--preset balanced` | `balanced` | Leaves the requested count and belt scale unchanged. |
| `--preset dense` | `balanced` | Changes count to `max(120000, int(requested_count * 1.35))`. It does not change belt scale. |
| `--preset wide` | `balanced` | Ensures belt scale is at least `1.2`. It does not change count. |

For example, `Belt.py 50000 --preset dense` generates 120,000 bodies because
the dense preset has a 120,000-body minimum. A larger count increases both
generation and rendering work; use a smaller count on slower systems.

## Controls

### Camera and selection

| Input | Action |
|---|---|
| Right mouse button + drag | Look around. |
| Mouse wheel in free flight | Change free-flight movement speed. |
| Mouse wheel while following a target | Zoom toward or away from the target. |
| Left click on an asteroid or planet | Select the asteroid or begin following the planet. |
| Double-click an asteroid | Fly to/follow the selected asteroid. |
| `W` / `S` | Move forward / backward. |
| `A` / `D` | Move left / right. |
| `Q` / `E` | Move down / up. |
| `Shift` | Move faster while held. |
| `Ctrl` | Move slower while held. |
| `F` | Fly to the selected asteroid. |
| `Escape` | Stop following; when already in free flight, deselect the asteroid. |
| `Tab` | Toggle cinema mode, which hides the side panels. |
| `Space` | Pause or resume orbital simulation time. |

The left-side **Navigate** section also has Home, Top, and Side views, a field
of view slider, free-flight speed, named asteroid and planet destinations,
and a **Release follow** button. Camera rotation filters mouse input slightly
to soften single-frame movement spikes.

### Interface and exploration workflow

The top bar reports whether the camera is in free flight or following a target.
The bottom ribbon shows body count, frame rate, simulation year, and a reminder
of the basic controls.

The left panel is divided into:

- **Navigate:** camera position, views, field of view, movement speed, and
  quick destinations.
- **Simulation:** pause/resume and the time-rate control.
- **Display & filters:** display mode, X-ray controls, asteroid classes,
  minimum prospect rank, asteroid/planet display sizes.
- **Lighting & map overlays:** dust haze, brightness, bloom, exposure, orbital
  paths, labels, planets, and target markers.

The right-side workspace has four tabs:

1. **Prospects:** start/restart a scan, reveal all, set sweep duration, view
   the highest-ranked scanned candidates, route to candidates, and dispatch
   probes from a selected-body card.
2. **Assay:** inspect a selected asteroid's generated type, metal fraction,
   estimated iron/nickel/cobalt/platinum-group-metal breakdown, ore value,
   mission delta-v, and illustrative core information. The assay is hidden
   until the scan reaches that body's generated scan key.
3. **Fleet:** monitor dispatched probe progress, estimated arrival, extraction
   status, and cargo value.
4. **Science:** view generated class counts and mass shares, top-body mass
   share, resonance-gap reference values, and an inventory/value estimate for
   the generated sample.

### Scan, filters, and targets

The scan is a one-way sweep through a generated, jittered radial key. Its
progress runs from 0 to approximately 1. The **Reveal All** button sets it to
1.03. Scanning reveals assay/prospect data; it does not fetch measurements from
real spacecraft.

Asteroid class checkboxes control which classes are rendered and considered by
the target-ranking worker. The minimum prospect-rank control filters out bodies
below the chosen rank. When its inputs change, a background worker recalculates
up to ten best eligible targets.

Selecting a target does not automatically start following it. Use **Fly to**,
double-click it, press `F`, or choose a route action in the Prospects panel.
Probe dispatch is a separate action from the selected-body card.

The simulation starts at year zero and advances at `10**rate_exp` simulation
years per real second. Its initial `rate_exp` is `-0.8`; the UI slider ranges
from `10^-3` to `10^1` years per second. The scan starts automatically and
takes 14 seconds by default; its duration can be adjusted from 3 to 60
seconds. Pausing stops orbital time and probe progress, but not camera
navigation, scanning, or rendering.

## How the simulation is built

### Generated belt data

`Belt` creates the population with NumPy's seeded random generator. Five named
asteroids are inserted first: Ceres, Vesta, Pallas, Hygiea, and Psyche. The
remaining objects are generated from distributions and constants in
`Belt.py`.

The five named entries appear first in the array and are selectable by name.
Other entries are labeled `AST-000005`, `AST-000006`, and so on, using their
array index.

The generated belt uses these simplified rules:

- Semi-major axes are sampled across a scaled belt interval from 2.1 to 3.65
  AU. Windows around six hard-coded resonance gaps are rejected.
- Eccentricity and inclination are sampled from clipped Rayleigh distributions.
- Diameters are drawn from a bounded power-law-like distribution between 1 km
  and 300 km.
- Type is selected with a radial trend: S-type probability is higher toward
  the inner belt, C-type toward the outer belt, and M-type has a roughly
  uniform 8% branch in the generator.
- Per-body orbital angles, porosity, metal fraction, and elemental fractions
  are generated from seeded distributions.

For the simplified composition model, grain densities are 7.5, 3.3, and
2.4 g/cm^3 for metal, silicate, and carbonaceous material. Bodies below
150 km receive 5-40% porosity; larger bodies receive 0-10%. M-types draw a
30-60% metal volume mixture, S-types 3-10% metal by mass fraction, and C-types
0.2-2%. Nickel is generated at 8-10% of the modeled metal, cobalt at
0.4-0.8%, platinum-group metals from a clipped log-normal distribution, and
iron fills the remainder. These are tunable gameplay assumptions, not
measurements for individual real asteroids.

The central GPU input table, `Belt.g`, stores 14 float32 values per asteroid:

| Columns | Contents |
|---|---|
| 0-3 | Semi-major axis `a` (AU), eccentricity `e`, orbital phase, type code. |
| 4-6 | First orbital basis vector `P`. |
| 7-9 | Second orbital basis vector `Q`. |
| 10-13 | Diameter (km), metal fraction, normalized prospect rank, scan key. |

Type codes are `0 = C-type`, `1 = S-type`, and `2 = M-type`. Additional
NumPy arrays hold density, mass, elemental fractions, ore value, delta-v,
score, and other values used by the interface.

### Orbits and time

Positions are calculated from each object's orbital elements. The code
computes the mean anomaly from elapsed simulation time, solves Kepler's
equation with six Newton iterations, then transforms the orbit-plane position
through its `P` and `Q` basis vectors into the scene's ecliptic coordinates.
The time unit is Earth years and distances are AU. The period is approximated
as `a ** 1.5` years.

The six displayed planets follow circular, coplanar orbits with fixed start
phases. Their paths and sizes are intentionally simplified; displayed planet
radii are exaggerated for visibility.

Asteroids do not gravitationally interact with each other or perturb the
planets. There are no collisions, spacecraft trajectories, solar-system
ephemerides, or integrations of N-body dynamics.

### Composition, value, and mission estimates

The model assigns a grain density by asteroid type, applies generated porosity
to estimate bulk density, and estimates mass from the spherical volume of the
generated diameter. Metal fraction and iron, nickel, cobalt, and platinum
group fractions are generated independently from simple ranges/distributions.
The price constants in the source produce a fictional gross ore value.

Mass is calculated as `bulk_density * (4/3) * pi * radius_m**3`, with
`radius_m = diameter_km * 500`. Ore value per tonne is based on the modeled
metal fraction and its generated elemental fractions, using the source's
fictional prices: iron $120/t, nickel $16,000/t, cobalt $30,000/t, and
platinum-group metals $32,000,000/t.

The approximate mission delta-v combines a Hohmann-like transfer estimate,
inclination penalty, and eccentricity penalty. A prospect score is formed as:

```text
ore_value * (1 + log10(diameter_km)) * exp(-delta_v_km_s / 3)
```

The code's transfer estimate uses an Earth circular speed of 29.78 km/s,
adds departure and arrival Hohmann-like terms based on semi-major axis, then
adds `2 * (29.78 / sqrt(a)) * sin(inclination / 2)` and
`0.8 * (29.78 / sqrt(a)) * eccentricity`. It is only a ranking heuristic.
Scores are converted into normalized ranks for filtering and display. These
values are useful for comparing generated targets inside the game; they are
not calibrated economic forecasts or flight-planning results.

Probe duration is also a gameplay approximation: transit time is calculated
from semi-major axis, and progress advances with simulation time. A dispatched
probe is recorded by the worker thread and shown as en route, then extracting
once its progress reaches one.

The worker checks for new probe requests, updates their progress/status, and
recalculates target rankings when scan progress changes by more than 0.003 or
the class/rank filters change. It sleeps for about 16 ms between iterations.
Ranking is performed with NumPy over the generated arrays; the UI reads a
locked snapshot of the worker's results.

## How rendering works

The Python application owns the simulation state and GPU resources. ModernGL
compiles and runs the GLSL shaders embedded as strings in `Belt.py`. The
shaders target GLSL 3.30 / OpenGL 3.3.

### Scene render path

At a high level, each frame:

1. Updates camera input, simulation time, selection, scanning, and worker
   results.
2. Draws a procedural nebula background and star points.
3. Draws orbital guides and visible asteroids.
4. Draws planets and the sun.
5. Draws blurred haze for bodies too small to resolve individually.
6. Builds bloom levels, composites the scene with tone mapping and exposure,
   then applies FXAA to the final image.

Four-sample MSAA is requested for the main scene when available; the renderer
falls back to a non-MSAA framebuffer if the multisampled target cannot be
created. The final FXAA pass is separate from MSAA.

The render targets include a half-float color texture and an integer ID
attachment for picking. The scene is rendered at framebuffer resolution, which
may differ from logical UI resolution on a high-DPI display.

The shader strings are grouped by render responsibility:

| Shader(s) | Responsibility |
|---|---|
| `V_AST` | Evaluate asteroid orbital positions and pass generated type, scan, and selection data to point-based passes. |
| `G_ROCK` / `F_ROCK` | Expand asteroid points into view-aligned quads; ray-march visible asteroid surfaces and the experimental X-ray volume. |
| `V_MESH` / `F_MESH` | Place and shade the instanced normal-view asteroid meshes, including shape profiles and size-dependent crater detail. |
| `G_HAZE` / `F_HAZE` | Turn unresolved asteroids into a soft additive half-resolution haze. |
| `V_PLANET` / `F_PLANET` | Draw analytic ray/sphere planets, procedural surfaces, atmospheres, and Saturn's rings. |
| `V_SUN` / `F_SUN` | Draw the sun and its procedural glow. |
| `V_STAR` / `F_STAR` | Draw point sprites for a fixed, seeded 12,000-star background catalogue. |
| `V_LINE` / `F_LINE` | Draw orbital reference rings, selected orbit, and prospect orbit lines. |
| `F_NEB` | Generate the procedural nebula background from the view direction. |
| `F_BRIGHT`, `F_BLUR`, `F_BLIT` | Extract bright regions and build/transfer the multi-resolution bloom images. |
| `F_COMP` | Combine scene, haze, and bloom; apply exposure, ACES-like tone mapping, gamma, and vignette. |
| `F_FXAA` | Smooth final high-contrast edges and add subtle output dithering. |

### Asteroid detail levels

The normal asteroid-field path uses instanced icosphere meshes. Most bodies
share a low-detail mesh; vertex shaders compute their orbital positions and
deterministic per-ID shape/material parameters. Distant unresolved bodies are
instead represented by soft haze. As a body becomes large enough on screen, it
transitions into the mesh path.

The selected asteroid is drawn separately with a much denser mesh and
procedural crater/material shading. Several shape archetypes (including
contact-binary, ridged, faceted, asymmetric, and rounded/flattened profiles)
are selected deterministically from the asteroid ID, so a body keeps its
identity as the camera moves.

The mesh generator starts with a 20-triangle icosphere and subdivides each
triangle into four per subdivision level. The field mesh uses subdivision 1
(80 triangles per instance); the selected detail mesh uses subdivision 7
(327,680 triangles for that one body). Triangles are submitted with smooth
vertex normals. The rendered radius is a visual scale,
`rscale * 3.2e-4 * diameter_km**0.56` AU, not a literal physical radius.

Crater layers are enabled by projected pixel size. This avoids spending detail
on subpixel craters, which can shimmer, and adds finer layers as a selected
body occupies more of the screen. The exact mesh subdivision and shader
thresholds are implementation details in `asteroid_mesh`, `V_MESH`, and
`F_MESH`; they are not user-facing settings.

In the X-ray quad path, non-selected bodies below 0.7 projected pixels are
skipped by the rock pass and can contribute to the haze pass; haze fades out as
the rock becomes resolvable. The field mesh path has its own projected-size
fade to soften the handoff. Surface rotations and colors are derived from
stable ID hashes, while the selected X-ray body rotates at one turn per 600
seconds of render clock.

### X-ray view

X-ray is a separate rendering path from the normal mesh renderer. A geometry
shader expands each asteroid point into a screen-aligned quad; the fragment
shader ray-marches through a procedural body shape and accumulates synthetic
core, mantle, vein, and volatile/ice material colors. A selected body uses more
integration steps than other bodies.

X-ray is not a scan of real internal structure. The colors and internal
regions are generated from the asteroid's type, metal fraction, and stable
procedural seeds. The cut plane is defined in asteroid-local coordinates, so
it remains attached to the body rather than turning to face the camera. The
X-ray render path also translates scene positions relative to the selected
body to reduce floating-point precision loss at solar-system distances.

The interface defaults to the full volume (`Slice position = 1.0`). Lower
values cut away more of the body; preset buttons set Full view (`1.0`), Half
cut (`0.0`), or Deep cut (`-0.35`). Tomography gain adjusts the integration
contrast. Selected-body spin is slow and visual; during X-ray, orbital view
time is pinned for inspection while the mission clock continues.

**Known limitation:** X-ray has been an area of ongoing iteration, and users
have reported camera-dependent instability/poor appearance in prior runs. It
should be considered experimental, not a fully validated tomography feature.
The headless render checks can compile shaders and compare controlled frames,
but cannot replace testing the interactive camera on the target machine.

### Picking and camera-relative rendering

The integer attachment stores stable IDs rather than relying on visible color.
The picker reads a small neighborhood around the cursor and selects the most
frequent nonzero ID. Asteroid IDs, planet IDs, and the sun use separate numeric
ranges; the input handler validates decoded planet and asteroid indices before
using them. ID zero is background; asteroid IDs are the zero-based asteroid
index plus one; planet IDs decode to `10000000 + planet_index`; and the sun's
pick result is `9999998`. A planet ID outside the six-entry planet list is
ignored rather than used as an array index.

The X-ray rock and haze passes use coordinates relative to the selected body's
position to preserve precision while rendering small objects far from the
origin. The regular scene continues to use solar-system/world coordinates.

## Code map

The project currently has one source file:

| Source area | Responsibility |
|---|---|
| Imports, constants, and `parse_args` | Runtime dependencies, generation options, physical/gameplay constants, named objects, planets, and resonance gaps. |
| `Belt`, `kepler_pos`, `orbit_points`, `vis_radius` | Synthetic population generation, orbital positions, orbit line data, and display-radius scaling. |
| `BeltWorker` | Background ranking of eligible prospects and simulation of dispatched probes. |
| `Cam`, `make_cam`, `mat_bytes` | View/projection matrix construction and GPU matrix conversion. |
| `NOISE`, `V_*`, `G_*`, `F_*` shader strings | GPU rendering for asteroid meshes, ray-marched rocks, planets, nebula, stars, haze, bloom, compositing, and FXAA. |
| `asteroid_mesh`, `Renderer` | Mesh construction, GPU buffers/framebuffers, render passes, and ID-based picking. |
| `App` | Runtime state, user input, navigation, UI panels, overlays, and per-frame render parameters. |
| `post_init`, `show_gui`, `custom_background`, `main` | Connects application setup, Dear ImGui/Hello ImGui callbacks, and the main loop. |

The UI configuration files beside `Belt.py` are generated layout/state files,
not simulation source:

- `imgui.ini`
- `Asteroid_Belt_Prospector.ini`
- `Asteroid_Belt_Prospector_____Mission_Control.ini`

## Making changes

- **Change generation rules or default population:** edit `parse_args`, the
  constants, or `Belt.__init__`.
- **Change orbital equations:** edit `kepler_pos` and keep the CPU and GLSL
  orbital-position calculations consistent (`V_AST` and `V_MESH`).
- **Change scan ranking or probe behavior:** edit `delta_v`, the score/rank
  calculation in `Belt`, or `BeltWorker`.
- **Change normal asteroid appearance:** edit `V_MESH` and `F_MESH`.
- **Change X-ray materials, slice, or integration:** edit `G_ROCK`/`F_ROCK`,
  then check full-view and cutaway angles. Keep X-ray coordinates and ray
  parameters in the same relative frame.
- **Change planets, stars, post-processing, or haze:** edit their shader
  strings and the corresponding draw setup in `Renderer.draw`.
- **Change input behavior:** edit `App.update`; keep UI capture checks in mind
  so camera input does not consume clicks intended for controls.
- **Change interface layout and actions:** edit `App.ui_left_panel`,
  `App.ui_right_panel`, `App.ui_top_bar`, `App.ui_bottom_ribbon`, and
  `App.overlay`.

## Validation and troubleshooting

There is no automated test suite in the current project directory. Useful
checks when changing the application include:

```bash
.venv/bin/python -m py_compile Belt.py
.venv/bin/python Belt.py --help
```

For rendering changes, also run the app with a working OpenGL display and test
each affected path. A standalone EGL test can verify shader compilation and
controlled offscreen frames where EGL is available, but it does not validate
interactive mouse input, the on-screen UI, or the user's display driver.

### Common problems

- **Missing Python module:** install `numpy`, `moderngl`, or `imgui-bundle` in
  the same virtual environment used to launch `Belt.py`.
- **No OpenGL context / blank window:** verify the active driver, desktop
  session, and OpenGL 3.3 support; check the startup `GL:` line.
- **Low frame rate:** try a smaller body count (for example `50000`), reduce
  window resolution, or reduce visual/post-processing settings.
- **No prospect results:** allow the scan to advance, press **Reveal All**, or
  adjust asteroid-class and minimum-rank filters.
- **Assay says unscanned:** the scan has not reached that asteroid's generated
  scan key yet.
- **Camera moves when using a panel:** UI mouse capture is intended to suppress
  world input; click the scene before using right-drag navigation.
- **Planet click crashes:** run the current `Belt.py`; click IDs are decoded
  and range-checked before indexing the planet list.
- **X-ray still looks unstable or unclear:** treat it as experimental. Check
  that the updated file is the one being run, start at full view, then test a
  cutaway at a stable selected-body zoom. The modeled interior is illustrative,
  not scientific data.

## Project history in brief

The project began as an asteroid mining/prospecting visualization. Development
then focused on asteroid color and shape variation, higher-resolution crater
detail, smoother edges, and a more usable interface. The normal asteroid field
was moved toward instanced mesh rendering to avoid unstable per-pixel rendering
at belt scale, while a separate high-detail path is used for selected bodies.

X-ray has remained the most difficult feature: camera movement exposed issues
that were not apparent in static previews. Iterations have included fixed
sampling, camera-relative rendering, and an asteroid-local cut plane. This
history is why the feature is explicitly described above as experimental
rather than presented as proven stable.
