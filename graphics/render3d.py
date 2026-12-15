"""VTK postprocessing of archived reference geometry and finite-element fields.
Refined for final CMAME graphics polishing without changing the underlying data.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import vtk
from vtk.util.numpy_support import numpy_to_vtk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgb, to_hex
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from PIL import Image

P = Path(__file__).resolve().parent
I = P / 'inputs/v3_stage4'
O = P / 'figures'
R = P / 'rendering'
R.mkdir(exist_ok=True)
O.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10.5,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'pdf.fonttype': 42,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': .8,
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'white',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})

BLUE = '#2b9df4'
GOLD = '#e5a11b'
RED = '#d62828'
GRAY = '#66737e'
DARK = '#1f2e3c'
VIEW = np.array([1.85, -2.55, 1.9])
VIEW = VIEW / np.linalg.norm(VIEW)

meta = {
    'VTK': vtk.vtkVersion.GetVTKVersion(),
    'camera': {
        'direction': VIEW.tolist(),
        'up': [0, 0, 1],
        'projection': 'orthographic',
        'render_resolution': [1800, 1300],
        'antialiasing': 'FXAA + depth peeling',
        'geometry_scale': .82, 'field_scale': .56, 'certificate_scale': .78,
        'field_render_resolution': [1850,1280],
        'scene_lights': [[4,-5.5,4.8,1.0],[-2.8,3.4,5.6,.72],[0,0,7.5,.40]],
    },
    'strain': {},
    'weights': {},
}


def load(n, d, g):
    return np.load(I / f'hex_{n}_{d}_{g}.npz')


def grid(z, mask=None, values=None):
    p = z['p']
    e = z['e']
    ids = np.arange(len(e)) if mask is None else np.flatnonzero(mask)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(p, deep=True))
    g = vtk.vtkUnstructuredGrid()
    g.SetPoints(points)
    for ii in ids:
        cell = vtk.vtkHexahedron()
        for j, k in enumerate(e[ii]):
            cell.GetPointIds().SetId(j, int(k))
        g.InsertNextCell(cell.GetCellType(), cell.GetPointIds())
    if values is not None:
        arr = numpy_to_vtk(np.asarray(values)[ids], deep=True)
        arr.SetName('strain')
        g.GetCellData().SetScalars(arr)
    return g


def lut(cm, lo, hi):
    t = vtk.vtkLookupTable()
    t.SetNumberOfTableValues(256)
    t.SetTableRange(lo, hi)
    t.Build()
    cmap = plt.get_cmap(cm)
    for i in range(256):
        t.SetTableValue(i, *cmap(i / 255))
    return t


def actor(data, c=BLUE, op=1.0, edge=False, cm=None, clim=None, edge_color='#3b6b8a'):
    mapper = vtk.vtkDataSetMapper()
    mapper.SetInputData(data)
    a = vtk.vtkActor()
    a.SetMapper(mapper)
    p = a.GetProperty()
    p.SetColor(*to_rgb(c))
    p.SetOpacity(op)
    p.SetInterpolationToPhong()
    p.SetAmbient(.24 if cm is None else .28)
    p.SetDiffuse(.72 if cm is None else .68)
    p.SetSpecular(.35 if cm is None else .10)
    p.SetSpecularPower(38 if cm is None else 18)
    if cm is not None:
        mapper.SetScalarModeToUseCellData()
        mapper.SetLookupTable(lut(cm, *clim))
        mapper.SetScalarRange(*clim)
        mapper.ScalarVisibilityOn()
        p.SetAmbient(.82)
        p.SetDiffuse(.17)
        p.SetSpecular(0)
        p.SetSpecularPower(18)
    else:
        mapper.ScalarVisibilityOff()
    if edge:
        p.EdgeVisibilityOn()
        p.SetEdgeColor(*to_rgb(edge_color))
        p.SetLineWidth(.65)
    return a


def box(bounds, c, op=1.0, wire=False, lw=1.0):
    s = vtk.vtkCubeSource()
    s.SetBounds(*bounds)
    s.Update()
    a = actor(s.GetOutput(), c, op)
    p = a.GetProperty()
    if wire:
        p.SetRepresentationToWireframe()
        p.SetLineWidth(lw)
        p.LightingOff()
    return a


def line(points, c='#273542', lw=2.0):
    pts = vtk.vtkPoints()
    for p in points:
        pts.InsertNextPoint(*p)
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(len(points))
    for i in range(len(points)):
        cells.InsertCellPoint(i)
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(cells)
    a = actor(pd, c)
    a.GetProperty().SetLineWidth(lw)
    a.GetProperty().LightingOff()
    return a


def exterior_edges(z):
    p = z['p']
    e = z['e']
    seen = set()
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (3, 2, 6, 7), (0, 3, 7, 4), (1, 2, 6, 5)]
    for cell in e:
        for f in faces:
            ids = cell[list(f)]
            q = p[ids]
            if not any(np.allclose(q[:, d], b) for d in range(3) for b in (0, 1)):
                continue
            for i, j in zip(ids, np.roll(ids, -1)):
                seen.add(tuple(sorted((int(i), int(j)))))
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(p, deep=True))
    cells = vtk.vtkCellArray()
    for i, j in seen:
        cells.InsertNextCell(2)
        cells.InsertCellPoint(i)
        cells.InsertCellPoint(j)
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(cells)
    a = actor(poly, '#3b79a7', .55)
    a.GetProperty().SetLineWidth(.85)
    a.GetProperty().LightingOff()
    return a


def arrow(origin, vec):
    v = np.array(vec, float)
    n = np.linalg.norm(v)
    x = v / n
    z = np.cross(x, [0, 0, 1.0])
    if np.linalg.norm(z) < 1e-9:
        z = np.array([0.0, 1.0, 0.0])
    else:
        z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    mat = vtk.vtkMatrix4x4()
    mat.Identity()
    for i in range(3):
        for j, val in enumerate([x[i], y[i], z[i]]):
            mat.SetElement(i, j, val * n)
        mat.SetElement(i, 3, origin[i])
    s = vtk.vtkArrowSource()
    s.SetTipResolution(40)
    s.SetShaftResolution(28)
    s.SetTipLength(.28)
    s.SetTipRadius(.12)
    s.SetShaftRadius(.042)
    s.Update()
    a = actor(s.GetOutput(), RED)
    a.SetUserMatrix(mat)
    return a


def sphere(center, r, c):
    s = vtk.vtkSphereSource()
    s.SetCenter(*center)
    s.SetRadius(r)
    s.SetThetaResolution(44)
    s.SetPhiResolution(36)
    s.Update()
    a = actor(s.GetOutput(), c, 1.0)
    p = a.GetProperty()
    p.SetAmbient(.18)
    p.SetDiffuse(.70)
    p.SetSpecular(.52)
    p.SetSpecularPower(50)
    return a


def _lights(renderer, focus):
    renderer.AutomaticLightCreationOff()
    for pos, intensity in [
        ((4.0, -5.5, 4.8), 1.00),
        ((-2.8, 3.4, 5.6), 0.72),
        ((0.0, 0.0, 7.5), 0.40),
    ]:
        light = vtk.vtkLight()
        light.SetLightTypeToSceneLight()
        light.SetPosition(*pos)
        light.SetFocalPoint(*focus)
        light.SetPositional(False)
        light.SetIntensity(intensity)
        renderer.AddLight(light)


def render(acts, name, focus=(.5, .5, .5), scale=.80, sz=(1800, 1300), axes=False):
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*sz)
    rw.SetMultiSamples(0)
    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    ren.SetUseFXAA(True)
    rw.AddRenderer(ren)
    ren.SetUseDepthPeeling(True)
    ren.SetMaximumNumberOfPeels(80)
    ren.SetOcclusionRatio(0.0)
    rw.SetAlphaBitPlanes(1)
    for a in acts:
        ren.AddActor(a)
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(*focus)
    cam.SetPosition(*(np.array(focus) + VIEW * 5.0))
    cam.SetViewUp(0, 0, 1)
    cam.ParallelProjectionOn()
    cam.SetParallelScale(scale)
    _lights(ren, focus)
    ren.ResetCameraClippingRange()
    if axes:
        a = vtk.vtkAxesActor()
        a.SetTotalLength(.22, .22, .22)
        a.SetPosition(-.165, -.085, -.05)
        a.SetShaftTypeToCylinder()
        a.SetCylinderRadius(.022)
        for cap in [a.GetXAxisCaptionActor2D(), a.GetYAxisCaptionActor2D(), a.GetZAxisCaptionActor2D()]:
            tp = cap.GetCaptionTextProperty()
            tp.SetColor(.16, .20, .24)
            tp.ShadowOff()
            tp.BoldOn()
            tp.ItalicOff()
            tp.SetFontSize(18)
            cap.SetWidth(.04)
            cap.SetHeight(.04)
        ren.AddActor(a)
    rw.Render()
    f = vtk.vtkWindowToImageFilter()
    f.SetInput(rw)
    f.SetInputBufferTypeToRGB()
    f.ReadFrontBufferOff()
    f.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(R / f'{name}.png'))
    writer.SetInputConnection(f.GetOutputPort())
    writer.Write()
    rw.Finalize()
    return np.asarray(Image.open(R / f'{name}.png'))


def panel(ax, img, title):
    q = np.any(img < 247, axis=2)
    yy, xx = np.where(q)
    pad = 28
    img = img[max(0, yy.min() - pad):min(img.shape[0], yy.max() + pad + 1),
              max(0, xx.min() - pad):min(img.shape[1], xx.max() + pad + 1)]
    ax.imshow(img)
    ax.set_title(title, loc='left', fontweight='semibold', pad=4)
    ax.axis('off')


def save(fig, name):
    fig.savefig(O / f'{name}.pdf', dpi=450, bbox_inches='tight', pad_inches=.03)
    fig.savefig(O / f'{name}.png', dpi=450, bbox_inches='tight', pad_inches=.03, facecolor='white')
    Image.open(O / f'{name}.png').save(O / f'{name}.tiff', compression='tiff_lzw', dpi=(450, 450))
    plt.close(fig)


def cb(fig, ax, cm, lo, hi, label):
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(lo, hi), cmap=cm), cax=ax, orientation='horizontal')
    cbar.set_label(label, labelpad=2)
    cbar.locator = MaxNLocator(nbins=4)
    cbar.update_ticks()
    cbar.ax.tick_params(length=3, labelsize=9.5)
    cbar.outline.set_linewidth(.6)


def geom():
    fig = plt.figure(figsize=(10.1, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.85, 1.0], left=.06, right=.985, bottom=.18, top=.95, wspace=.12, hspace=.24)
    for j, (n, d) in enumerate([(4, 0), (8, 1)]):
        z = load(n, d, 1200)
        p = z['p']
        e = z['e']
        inc = z['incl']
        assert np.allclose(p[e[inc]].min((0, 1)), .25) and np.allclose(p[e[inc]].max((0, 1)), .75)
        acts = [
            actor(grid(z, ~inc), BLUE, .17, False),
            exterior_edges(z),
            actor(grid(z, inc), GOLD, .88, True, edge_color='#8f6710'),
            box((0, 1, 0, 1, 0, 1), '#26689f', .98, True, 1.2),
            box((-.028, 0, 0, 1, 0, 1), '#77828a', .96),
        ]
        if d == 0:
            arr = [([1.02, y, zz], [.30, 0.0, 0.0]) for y in (.18, .50, .82) for zz in (.26, .74)]
        else:
            arr = [([1.01, y, zz], [0.0, .30, 0.0]) for y in (.16, .50, .84) for zz in (.26, .74)]
        for origin, vec in arr:
            acts.append(arrow(origin, vec))
        title = f'({"ab"[j]})  {"Tension" if d == 0 else "Shear"} · {n} × {n} × {n}'
        panel(fig.add_subplot(gs[j]), render(acts, f'geom_{n}_{d}', focus=(.53, .51, .49), scale=.82, axes=True), title)
    a = fig.add_subplot(gs[1, :])
    z = load(8, 1, 0)
    l = z['load']
    assert np.array_equal(l, load(4, 0, 0)['load'])
    a.plot(np.arange(len(l)) / (len(l) - 1), l, 'o-', c=BLUE, lw=2.35, ms=6.5)
    a.axhline(0, c=GRAY, lw=.85)
    a.set(xlabel='Normalized time $t/T$', ylabel='Prescribed displacement', title='(c)  Common loading history')
    a.grid(axis='y', alpha=.20)
    a.set_xlim(0, 1)
    a.title.set_fontweight('semibold')
    fig.text(.5, .055, 'Matrix (blue)  ·  Inclusion (orange)  ·  Fixed face (gray)  ·  Driven displacement (red)', ha='center', fontsize=9.6)
    fig.text(.5, .025, 'Unit cube; inclusion $[1/4, 3/4]^3$', ha='center', fontsize=9.6)
    save(fig, 'C_3D_geometry_loading')


def strain(z, k, d):
    p = z['p']
    e = z['e']
    xc = p[e]
    grads = np.where(xc > xc.mean(1)[:, None, :], 1.0, -1.0) / (4 * np.ptp(xc, axis=1)[:, None, :])
    u = z['U'][k].reshape(-1, 3)[e]
    grad = np.einsum('eic,eid->ecd', u, grads)
    return grad[:, 0, 0] if d == 0 else grad[:, 0, 1] + grad[:, 1, 0]


def fields(overlay=False):
    fig = plt.figure(figsize=(10.4, 7.9))
    gs = fig.add_gridspec(5, 3, height_ratios=[1.0, .065, .20, 1.0, .065], left=.025, right=.985, bottom=.12, top=.95, wspace=.06, hspace=.19)
    for d in [0, 1]:
        a = load(8, d, 0)
        b = load(8, d, 1200)
        assert np.array_equal(a['p'], b['p']) and np.array_equal(a['e'], b['e']) and np.array_equal(a['load'], b['load'])
        k = int(np.argmax(a['load']))
        s0, s1 = strain(a, k, d), strain(b, k, d)
        ds = np.abs(s1 - s0)
        lo = float(min(s0.min(), s1.min()))
        hi = float(max(s0.max(), s1.max()))
        if lo >= 0:
            cm_pair, pair_limits = 'turbo', (lo, hi)
        else:
            v = max(abs(lo), abs(hi))
            cm_pair, pair_limits = 'RdBu_r', (-v, v)
        v2 = float(ds.max())
        mask = a['p'][a['e']].mean(1)[:, 2] < .5
        meta['strain'][str(d)] = {
            'index': k,
            'normalized_time': k / 12,
            'displacement': float(a['load'][k]),
            'field': 'epsilon_xx' if d == 0 else 'gamma_xy',
            'shared_pair_limits': list(pair_limits),
            'pair_colormap': cm_pair,
            'difference_limits': [0, v2],
            'cutaway': 'cell centers z<0.5',
            'cell_centered': True,
        }
        items = [
            (s0, cm_pair, pair_limits, 'Linear hereditary'),
            (s1, cm_pair, pair_limits, 'Nonlinear inclusion'),
            (ds, 'turbo', (0, v2), 'Absolute difference'),
        ]
        for j, (s, cm, cl, title) in enumerate(items):
            acts = [
                actor(grid(a, mask, s), cm=cm, clim=cl, edge=overlay, edge_color='#5a6b76' if overlay else '#5a6b76'),
                box((0, 1, 0, 1, 0, .5), '#30434c', 1.0, True, .9),
                line([[.25, .25, .507], [.75, .25, .507], [.75, .75, .507], [.25, .75, .507], [.25, .25, .507]], '#2c2c2c', 2.1),
            ]
            title = f'({"abcdef"[3 * d + j]})  {title}'
            panel(fig.add_subplot(gs[d * 3, j]), render(acts, f'field_{d}_{j}_{int(overlay)}', focus=(.52, .49, .25), scale=.56, sz=(1850, 1280)), title)
        cb(fig, fig.add_subplot(gs[d * 3 + 1, :2]), cm_pair, *pair_limits, r'Axial strain $\varepsilon_{xx}$' if d == 0 else r'Engineering shear strain $\gamma_{xy}$')
        cb(fig, fig.add_subplot(gs[d * 3 + 1, 2]), 'turbo', 0, v2, r'$|\Delta\varepsilon_{xx}|$' if d == 0 else r'$|\Delta\gamma_{xy}|$')
    fig.text(.5, .022, 'Element-center strains; step 10/12; inclusion outlined. No nodal smoothing.', ha='center', fontsize=9.6)
    save(fig, 'new_3D_strain_fields' + ('_mesh' if overlay else ''))


def cert():
    rr = {x['name']: x['result'] for x in json.load(open(I / 'hex_results.json'))}
    summ = pd.read_csv(I / 'certificate_weight_summary.csv').set_index('name')
    data = []
    for n, d in [(4, 0), (4, 1), (8, 0), (8, 1)]:
        z = load(n, d, 1200)
        name = f'hex_{n}_{d}_1200'
        du = rr[name]['dual']
        w = np.zeros(len(z['y']))
        w[du['indices']] = np.asarray(du['w'], float) / float(du['den'])
        w = np.abs(w).reshape(len(z['load']) - 1, len(z['free']) + 1)
        nw = np.zeros(len(z['p']))
        np.add.at(nw, z['free'] // 3, w[:, :-1].sum(0) / w.sum())
        near = np.isin(np.arange(len(nw)), np.unique(z['e'][z['incl']]))
        fw = w[:, -1].sum() / w.sum()
        assert np.isclose(nw[near].sum(), summ.loc[name, 'near_weight'])
        assert np.isclose(fw, summ.loc[name, 'force_weight'])
        data.append((name, z, nw, near, fw, n, d))
    vmax = max(100 * x[2].max() for x in data)
    fig = plt.figure(figsize=(9.6, 8.3))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, .065], left=.03, right=.97, bottom=.13, top=.952, wspace=.045, hspace=.37)
    for i, (name, z, nw, near, fw, n, d) in enumerate(data):
        p = z['p']
        active = np.flatnonzero(nw > 0)
        meta['weights'][name] = {
            'active_nodes': len(active),
            'inclusion_fraction': float(nw[near].sum()),
            'reaction_fraction': float(fw),
            'common_color_limits_percent': [0, vmax],
            'normalization': 'sum absolute dual weights including reaction',
            'glyph_radius': '0.016 + 0.090 sqrt(weight/common maximum)',
        }
        acts = [
            actor(grid(z, ~z['incl']), BLUE, .12),
            actor(grid(z, z['incl']), GOLD, .20),
            box((0, 1, 0, 1, 0, 1), '#27679e', .98, True, 1.2),
            box((.25, .75, .25, .75, .25, .75), '#a17112', 1.0, True, 1.8),
        ]
        for ii in active:
            frac = 100 * nw[ii]
            radius = .016 + .090 * np.sqrt(frac / vmax)
            acts.append(sphere(p[ii], radius, to_hex(plt.get_cmap('turbo')(frac / vmax))))
        ax = fig.add_subplot(gs[i // 2, i % 2])
        title = f'({"abcd"[i]})  {n**3} elements · {"Tension" if d == 0 else "Shear"}'
        panel(ax, render(acts, f'cert_{name}', focus=(.53, .50, .50), scale=.78, sz=(1800, 1300)), title)
        ax.text(.5, -.02, f'{100 * nw[near].sum():.2f}% inclusion-associated | {100 * fw:.2f}% reaction\n{len(active)} active nodes', transform=ax.transAxes, ha='center', va='top', fontsize=10.2)
    cb(fig, fig.add_subplot(gs[2, :]), 'turbo', 0, vmax, 'Nodal fraction of total absolute dual weight (%)')
    fig.text(.5, .018, 'Only nonzero nodal weights shown. Prescribed phase geometry; not blind localization.', ha='center', fontsize=9.7)
    save(fig, 'D_spatial_dual_certificates')


if __name__ == '__main__':
    geom(); print('Geometry rendered', flush=True)
    fields(); print('Strain rendered', flush=True)
    fields(True)
    cert(); print('Certificates rendered', flush=True)
    (P / 'rendering_parameters.json').write_text(json.dumps(meta, indent=2))
