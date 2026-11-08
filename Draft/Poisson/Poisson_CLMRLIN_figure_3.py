#!/usr/bin/env python3
# %% Overview
"""
# ESS comparison for the Poisson–Gamma model

Reads `Poisson_CL.csv`, `Poisson_LIN.csv`, and `Poisson_MR.csv` from
`OUT_DIR`, produced by `Poisson_CLMRLIN.cpp`. Panels follow **Clarke, Morita, Lin**.
Edit `OUT_DIR` below to select the folder containing all three CSV files.

Clarke and Morita each supply one ESS estimate per prior-grid point. Lin uses
one observed dataset and multiple ESS replicates; its heatmap displays their
mean, omitting non-finite estimates. Cells with no finite estimates are gray.
The loader checks matching grids and complete Lin replication blocks.

Clarke searches every candidate size from 1 through the saved `ess_clarke_cap`,
with the saved multiset cap applied separately at each size. Lin generates
pseudo-data from the baseline observed-posterior predictive, averaging KL before minimizing. Its CSV
`baseline_shape` and `baseline_rate` describe the observed-data posterior.
Morita uses the likelihood at the target prior mean as the reference predictive;
its weak starting prior has the same mean and `morita_c` times the variance.

The signed palette uses a gentle blue ramp, linear normalization, white at zero, panel layout,
axis formatting, and blank titles are retained. Smaller beta0 values appear
at the top. The PDF embeds TrueType fonts.

Run: python3 Poisson_CLMRLIN_figure_3.py
Dependencies: NumPy and Matplotlib.
Sections marked # %% can be navigated as notebook-style cells in supporting editors.
"""

# %% 1. Imports and timer
from pathlib import Path
from time import perf_counter

plot_start = perf_counter()
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Save PDFs without a graphical display on Great Lakes.
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FormatStrFormatter, FixedLocator

# %% 2. Input folder and plot settings
# Defaults to output_dir beside this script; edit OUT_DIR to read another run.
BASE_DIR = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
OUT_DIR = BASE_DIR / 'output_dir'
TITLE_SIZE = 18
TEXT_SIZE = 15
TICK_SIZE = 10
PDF_DPI = 600
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

PANEL_ORDER = ('clarke_1996', 'morita_2008', 'lin2007_predictive')
PANEL_TITLES = {name: '' for name in PANEL_ORDER}
FIGURE_TITLE = ''

# %% 3. Load CSVs, validate grids, and average Lin replicates
def load_surfaces():
    specifications = {
        'clarke_1996': ('Poisson_CL.csv', 'clarke_ess',
                       ('ess_clarke_cap', 'clarke_y_max', 'clarke_max_combinations_per_m', 'grid_size')),
        'lin2007_predictive': ('Poisson_LIN.csv', 'lin_ess',
                             ('n', 'lambda_true', 'obs_replications', 'ess_replications',
                              'sampling_replications', 'ess_max', 'baseline_shape',
                              'baseline_rate', 'data_seed', 'predictive_seed', 'workers_used')),
        'morita_2008': ('Poisson_MR.csv', 'morita_ess',
                       ('ess_max', 'morita_c', 'morita_use_closed_form', 'grid_size')),
    }
    tables, settings = {}, {}
    for name, (filename, value_field, fields) in specifications.items():
        path = OUT_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f'{path} not found. Run Poisson_CLMRLIN.cpp or update OUT_DIR.')
        table = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True, dtype=float))
        required = {'alpha0', 'beta0', value_field, *fields}
        if name == 'lin2007_predictive':
            required.update(('obs_replicate', 'ess_replicate', 'observed_sum'))
        missing = required.difference(table.dtype.names or ())
        if missing or not table.size:
            raise ValueError(f'{filename}: empty data or missing columns {sorted(missing)}')
        settings[name] = {}
        for field in fields:
            unique = np.unique(table[field])
            if len(unique) != 1 or not np.isfinite(unique[0]):
                raise ValueError(f'{filename}: expected one finite setting for {field}')
            settings[name][field] = float(unique[0])
        tables[name] = table

    cl = tables['clarke_1996']
    alpha_grid, beta_grid = np.unique(cl['alpha0']), np.unique(cl['beta0'])
    for grid in (alpha_grid, beta_grid):
        if len(grid) < 2 or not np.all(np.isfinite(grid)):
            raise ValueError('Prior grids must contain at least two finite values')
    expected_alpha = np.tile(alpha_grid, len(beta_grid))
    expected_beta = np.repeat(beta_grid, len(alpha_grid))
    shape = (len(beta_grid), len(alpha_grid))

    def grid_values(block, field, label):
        order = np.lexsort((block['alpha0'], block['beta0']))
        if (len(block) != len(expected_alpha)
                or not np.array_equal(block['alpha0'][order], expected_alpha)
                or not np.array_equal(block['beta0'][order], expected_beta)):
            raise ValueError(f'{label}: incomplete, duplicate, or mismatched prior grid')
        return block[field][order].reshape(shape)

    surfaces, valid_counts = {}, {}
    for name in ('clarke_1996', 'morita_2008'):
        if any(len(g) != settings[name]['grid_size'] for g in (alpha_grid, beta_grid)):
            raise ValueError(f'{name}: grid_size does not match coordinates')
        values = grid_values(tables[name], specifications[name][1], name)
        valid_counts[name] = np.isfinite(values).astype(int)
        surfaces[name] = np.where(np.isfinite(values), values, np.nan)

    lin = tables['lin2007_predictive']
    meta = settings['lin2007_predictive'].copy()
    if meta['obs_replications'] != 1 or not np.array_equal(np.unique(lin['obs_replicate']), [0]):
        raise ValueError('Lin must contain exactly one observed dataset (obs_replicate=0)')
    reps = int(meta['ess_replications'])
    if reps < 1 or reps != meta['ess_replications'] or not np.array_equal(np.unique(lin['ess_replicate']), np.arange(reps)):
        raise ValueError('Lin ESS replicate IDs do not match ess_replications')
    sums = np.unique(lin['observed_sum'])
    if len(sums) != 1 or not np.isfinite(sums[0]):
        raise ValueError('Lin contains inconsistent observed-data sums')
    totals, counts = np.zeros(shape), np.zeros(shape, dtype=int)
    for rep in range(reps):
        values = grid_values(lin[lin['ess_replicate'] == rep], 'lin_ess', f'Lin replicate {rep}')
        valid = np.isfinite(values)
        totals += np.where(valid, values, 0.0)
        counts += valid
    surfaces['lin2007_predictive'] = np.divide(
        totals, counts, out=np.full(shape, np.nan), where=counts > 0)
    valid_counts['lin2007_predictive'] = counts
    if meta['ess_max'] != settings['morita_2008']['ess_max']:
        raise ValueError('Lin and Morita ESS bounds differ')
    meta.update(settings['clarke_1996'])
    meta.update(settings['morita_2008'])
    meta['observed_sums'] = {0: float(sums[0])}
    return alpha_grid, beta_grid, surfaces, meta, valid_counts

# %% 4. Read the saved simulation results
SEPARATOR = '=' * 47
print(SEPARATOR, flush=True)
print('Poisson-Gamma parametric model plot', flush=True)
print(SEPARATOR, flush=True)
print(f'Reading output from: {OUT_DIR.resolve()}', flush=True)

alpha0_grid, beta0_grid, surfaces, metadata, valid_counts = load_surfaces()

# %% 5. Signed ESS palette
# Palette sampled from the reference figure: white at zero, blue above, orange to dark red below.
# Blue over ESS 0..10, then increasingly intense bluish violet to 20.
POS_VALUES = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                       12.5, 15, 17.5, 20], dtype=float)
POS_COLORS = ['#ffffff', '#e6eef5', '#b6cde4', '#89aed3', '#5c8ec2', '#2b6db0',
              '#1d61a8', '#185aa3', '#13539e', '#0e4c99', '#05326c',
              '#4c61b5', '#6052b3', '#6b40a8', '#702b98']
NEG_COLORS = ['#ffffff', '#fcece6', '#fadcd0', '#f8cdbc', '#f6bea8', '#f4ae93', '#f29f7e',
              '#f08f69', '#e77f5a', '#d96c4d', '#cc5a40', '#bf4833', '#b13525', '#a52419',
              '#97110c', '#8c0500']


def signed_ess_colormap(vmin, vmax):
    norm = Normalize(vmin=vmin, vmax=vmax)
    # Build stops in ESS units so the blue transition always occurs at 10.
    negative_values = np.linspace(min(vmin, -1.0), 0.0, len(NEG_COLORS))
    anchor_values = np.r_[negative_values[:-1], POS_VALUES]
    anchor_colors = list(reversed(NEG_COLORS))[:-1] + POS_COLORS
    from matplotlib.colors import to_rgb
    rgb = np.array([to_rgb(color) for color in anchor_colors])
    values = np.r_[vmin, anchor_values[(anchor_values > vmin) &
                                     (anchor_values < vmax)], vmax]
    colors = np.column_stack([np.interp(values, anchor_values, rgb[:, channel])
                              for channel in range(3)])
    positions = (values - vmin) / (vmax - vmin)
    positions[0], positions[-1] = 0.0, 1.0
    cmap = LinearSegmentedColormap.from_list(
        'ess_observed_range', list(zip(positions, colors)), N=65536)
    cmap.set_bad('#bdbdbd')
    return cmap, norm


# %% 6. Shared color scale
n, ess_max = metadata['n'], metadata['ess_max']
# Use the extrema of the actual plotted surfaces, including Lin's replicate mean.
finite_values = np.concatenate([s[np.isfinite(s)] for s in surfaces.values()])
if not finite_values.size:
    raise ValueError('All ESS estimates are missing; no color scale can be determined.')
vmin = int(np.floor(finite_values.min()))
vmax = int(np.ceil(finite_values.max()))
if vmin == vmax:
    # A constant integer surface needs a nonzero normalization interval.
    vmax = vmin + 1
cmap, norm = signed_ess_colormap(vmin, vmax)
colorbar_ticks = [tick for tick in (-19, -15, -10, -5, 0, 5, 10, 15, 19)
                  if vmin <= tick <= vmax]

# %% 7. Draw the three heatmaps and shared colorbar
# Layout in points, matching the reference figure (1270 x 362 pt).
FIG_W, FIG_H, PANEL, GAP = 1270, 362, 312, 89
fig = plt.figure(figsize=(FIG_W / 72, FIG_H / 72))
axes = [fig.add_axes([(56 + k * (PANEL + GAP)) / FIG_W, (FIG_H - 319) / FIG_H,
                      PANEL / FIG_W, PANEL / FIG_H]) for k in range(3)]
def grid_edges(centers):
    midpoints = (centers[:-1] + centers[1:]) / 2
    return np.concatenate(([centers[0] - (centers[1] - centers[0]) / 2],
                           midpoints,
                           [centers[-1] + (centers[-1] - centers[-2]) / 2]))

alpha_edges, beta_edges = grid_edges(alpha0_grid), grid_edges(beta0_grid)
meshes = []
for k, (ax, name) in enumerate(zip(axes, PANEL_ORDER)):
    mesh = ax.pcolormesh(alpha_edges, beta_edges, np.ma.masked_invalid(surfaces[name]),
                         cmap=cmap, norm=norm, shading='flat', edgecolors='none')
    meshes.append(mesh)
    ax.set_ylim(beta_edges[-1], beta_edges[0])
    ax.set_xlabel(r'prior shape $\alpha_0$', fontsize=TEXT_SIZE)
    ax.set_ylabel(r'prior rate $\beta_0$', fontsize=TEXT_SIZE)
    ax.tick_params(axis='both', labelsize=TICK_SIZE, labelleft=True)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    if PANEL_TITLES[name]:
        ax.set_title(PANEL_TITLES[name], fontsize=TEXT_SIZE)
if FIGURE_TITLE:
    fig.suptitle(FIGURE_TITLE, fontsize=TITLE_SIZE)
cax = fig.add_axes([1207 / FIG_W, (FIG_H - 303) / FIG_H, 14 / FIG_W, 280 / FIG_H])
colorbar = fig.colorbar(mesh, cax=cax, ticks=FixedLocator(colorbar_ticks))
colorbar.set_label('Estimated ESS', fontsize=TEXT_SIZE)
colorbar.ax.tick_params(labelsize=TICK_SIZE)
colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))

# %% 8. Save the red-blue plot
OUT_DIR.mkdir(parents=True, exist_ok=True)

def alternative_colormap(name):
    # Place the diverging palette's neutral midpoint at ESS zero, while
    # retaining linear normalization and the same integer colorbar limits.
    base = plt.get_cmap(name)
    values = np.linspace(vmin, vmax, 65536)
    positions = np.full_like(values, 0.5)
    negative = values < 0
    positive = values > 0
    if vmin < 0:
        positions[negative] = 0.5 + 0.5 * values[negative] / abs(vmin)
    if vmax > 0:
        positions[positive] = 0.5 + 0.5 * values[positive] / vmax
    result = LinearSegmentedColormap.from_list(
        'ess_' + name, base(positions), N=65536)
    result.set_bad('#bdbdbd')
    return result

palette_variants = [('red_blue', alternative_colormap('RdBu'))]
pdf_metadata = {
    'Title': 'Poisson–Gamma prior ESS comparison: Clarke, Morita, Lin',
    'Subject': (f'N={n:g}; lambda_true={metadata["lambda_true"]:g}; ESS_max={ess_max:g}; '
                f'Morita matched prior means, variance inflation={metadata["morita_c"]:g}; '
                f'data_seed={metadata["data_seed"]:.0f}; predictive_seed={metadata["predictive_seed"]:.0f}'),
}
for palette_name, variant in palette_variants:
    for panel_mesh in meshes:
        panel_mesh.set_cmap(variant)
    colorbar.update_normal(meshes[-1])
    colorbar.set_ticks(colorbar_ticks)
    colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
    plot_path = OUT_DIR / 'Poisson_CLMRLIN_ESS_heatmaps.pdf'
    with PdfPages(plot_path, metadata=pdf_metadata) as pdf:
        pdf.savefig(fig, dpi=PDF_DPI, bbox_inches='tight')
    print(f'Saved {plot_path}', flush=True)
plt.close(fig)
print('Plot is complete.', flush=True)
print(SEPARATOR, flush=True)
print(f'\nTotal time elapsed: {(perf_counter() - plot_start) / 60:.2f} mins', flush=True)
