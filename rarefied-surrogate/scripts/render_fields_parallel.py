"""Render the last averaged frame of a SPARTA stage (chunked .pvd from
grid2paraview_plus) as one PNG per field, full domain and near-body zoom.

Adapted from EXAMPLE_BEAM/generate_animation_parallel_25.py (trace defaults
dropped; same reader, colour-bar styling, white background, 2D camera, IceT
parallel rendering of pre-partitioned pieces). Launch:

    srun --mpi=pmi2 -n <ranks> pvbatch --symmetric render_fields_parallel.py render_<name>.json

render.json (written by rarefied.sparta.viz.write_render): pvd, out, title,
surf (wall points), freestream {n_inf, T_inf, U_inf, R, gamma}, zoom
[xlo, xhi, ylo, yhi], stations (closed polygons, drawn on the zoom view).

Fields (cell data; empty cells -- inside the body, or never visited -- are
thresholded away so log scales stay valid):
  n/n_inf (log), T [K], speed [m/s], Mach, lambda [m] (log), Kn_cell = lambda / sqrt(cell area) (log).
"""

import json
import os
import sys
import time

from paraview import servermanager
from paraview.simple import *  # noqa: F401,F403

paraview.simple._DisableFirstRenderCameraReset()

cfg = json.load(open(sys.argv[-1]))
fs = cfg["freestream"]
n_inf, T_inf, U_inf, R, g = fs["n_inf"], fs["T_inf"], fs["U_inf"], fs["R"], fs["gamma"]
M_inf = U_inf / (g * R * T_inf) ** 0.5
T0 = T_inf * (1 + 0.5 * (g - 1) * M_inf ** 2)
lam_inf = fs.get("lam_inf", 1.0)

# (array, expression, log, range, legend)
FIELDS = [
    ("n_ratio", '"f_AVG[5]"/%r' % n_inf, True, (1e-2, 1e2), "n / n_inf"),
    ("T", '"f_AVG[1]"', False, (0.0, 1.05 * T0), "T [K]"),
    ("speed", 'sqrt("f_AVG[3]"^2+"f_AVG[4]"^2)', False, (0.0, 1.05 * U_inf), "speed [m/s]"),
    ("Mach", 'sqrt("f_AVG[3]"^2+"f_AVG[4]"^2)/sqrt(%r*"f_AVG[1]")' % (g * R), False,
     (0.0, 1.05 * M_inf), "Mach"),
    ("lambda", '"c_LAM[1]"', True, (lam_inf / 100.0, lam_inf * 100.0), "lambda [m]"),
    ("Kn_cell", '"c_LAM[1]"/sqrt(Area)', True, (0.1, 100.0), "Kn_cell = lambda / h"),
]

is_root = servermanager.vtkProcessModule.GetProcessModule().GetPartitionId() == 0
out = cfg["out"]
if is_root:
    os.makedirs(out, exist_ok=True)

reader = PVDReader(registrationName="grid", FileName=cfg["pvd"])
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
tsteps = GetTimeKeeper().TimestepValues
try:                                                 # a property list, or a scalar for one step
    t_last = float(list(tsteps)[-1])
except TypeError:
    t_last = float(tsteps)
scene.AnimationTime = t_last

src = Threshold(Input=reader)
src.Scalars = ["CELLS", "f_AVG[5]"]
src.ThresholdMethod = "Above Upper Threshold"
src.UpperThreshold = 1e-6 * n_inf
src = CellSize(Input=src)
src.ComputeArea = 1
for name, expr, _, _, _ in FIELDS:
    src = Calculator(Input=src, AttributeType="Cell Data", ResultArrayName=name, Function=expr)

view = GetActiveViewOrCreate("RenderView")
view.OrientationAxesVisibility = 0
view.UseColorPaletteForBackground = 0
view.Background = [1.0, 1.0, 1.0]
view.InteractionMode = "2D"
view.ViewTime = t_last
disp = Show(src, view, "UnstructuredGridRepresentation")
disp.Representation = "Surface"


def polyline(pts, color, width):
    s = PolyLineSource(Points=[c for p in pts for c in (p[0], p[1], 0.0)], Closed=1)
    d = Show(s, view)
    d.AmbientColor = d.DiffuseColor = color
    d.LineWidth = width
    return d


body = polyline(cfg["surf"], [0.0, 0.0, 0.0], 2.0)
st_disp = [polyline(p, [1.0, 1.0, 1.0], 1.0) for p in cfg["stations"]]

info = reader.GetDataInformation().GetBounds()
full = [info[0], info[1], info[2], info[3]]
views = {"full": full, "zoom": cfg["zoom"]}

title = Text(registrationName="title")
tdisp = Show(title, view)
tdisp.WindowLocation = "Upper Center"
tdisp.Color = [0.0, 0.0, 0.0]
tdisp.FontFamily = "Times"
tdisp.FontSize = 28

PX, PY, PAD = 1400, 1400, 260
GetLayout().SetSize(PX, PY)
t0 = time.time()
for name, _, log, rng, legend in FIELDS:
    ColorBy(disp, ("CELLS", name))
    lut = GetColorTransferFunction(name)
    pwf = GetOpacityTransferFunction(name)
    lut.UseLogScale = 0
    lut.RescaleTransferFunction(*rng)
    pwf.RescaleTransferFunction(*rng)
    lut.AutomaticRescaleRangeMode = "Never"
    if log:
        lut.UseLogScale = 1
    disp.SetScalarBarVisibility(view, True)
    bar = GetScalarBar(lut, view)
    bar.Title = legend
    bar.ComponentTitle = ""
    bar.AutoOrient = 0
    bar.Orientation = "Horizontal"
    bar.WindowLocation = "Lower Center"
    bar.TitleColor = bar.LabelColor = [0.0, 0.0, 0.0]
    bar.TitleFontFamily = bar.LabelFontFamily = "Times"
    bar.TitleFontSize, bar.LabelFontSize = 28, 20
    bar.RangeLabelFormat = "%-#6.2g" if log else "%-#6.4g"
    for vname, (x0, x1, y0, y1) in views.items():
        for d in st_disp:
            d.Visibility = 1 if vname == "zoom" else 0
        title.Text = "%s  --  %s (%s)" % (cfg["title"], legend, vname)
        w, h = x1 - x0, y1 - y0
        xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        view.CameraPosition = [xc, yc, 10.0 * max(w, h)]
        view.CameraFocalPoint = [xc, yc, 0.0]
        view.CameraViewUp = [0.0, 1.0, 0.0]
        view.CameraParallelProjection = 1
        # one image size for every view (IceT compositing breaks if it changes
        # between renders); fit the box, leaving PAD px for title and colour bar
        view.CameraParallelScale = 0.5 * max(h * PY / (PY - PAD), w * PY / PX)
        SaveScreenshot(os.path.join(out, "%s_%s.png" % (name, vname)), view,
                       ImageResolution=[PX, PY], TransparentBackground=0)
    disp.SetScalarBarVisibility(view, False)
    if is_root:
        print("%-8s done (%.1f s)" % (name, time.time() - t0), flush=True)
if is_root:
    print("wrote %s/ (t = %s)" % (out, t_last), flush=True)
