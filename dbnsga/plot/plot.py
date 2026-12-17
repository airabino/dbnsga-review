import os
import sys
import time
import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from itertools import cycle

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection
from matplotlib.collections import PolyCollection
from matplotlib.transforms import Affine2DBase


default_colors = matplotlib.rcParamsDefault['axes.prop_cycle'].by_key()['color'].copy()

class Colormap():

    color_schemes = {
        'day_night': ["#e6df44", "#f0810f", "#063852", "#011a27"],
        'beach_house': ["#d5c9b1", "#e05858", "#bfdccf", "#5f968e"],
        'autumn': ["#db9501", "#c05805", "#6e6702", "#2e2300"],
        'ocean': ["#003b46", "#07575b", "#66a5ad", "#c4dfe6"],
        'forest': ["#7d4427", "#a2c523", "#486b00", "#2e4600"],
        'aqua': ["#004d47", "#128277", "#52958b", "#b9c4c9"],
        'field': ["#5a5f37", "#fffae1", "#524a3a", "#919636"],
        'misty': ["#04202c", "#304040", "#5b7065", "#c9d1c8"],
        'greens': ["#265c00", "#68a225", "#b3de81", "#fdffff"],
        'citroen': ["#b38540", "#563e20", "#7e7b15", "#ebdf00"],
        'blues': ["#1e1f26", "#283655",  "#4d648d", "#d0e1f9"],
        'dusk': ["#363237", "#2d4262", "#73605b", "#d09683"],
        'ice': ["#1995ad", "#a1d6e2", "#bcbabe", "#f1f1f2"],
        'csu': ["#1e4d2b", "#c8c372"],
        'ucd': ['#022851', '#ffbf00'],
        'grayscale': ['#ffffff', '#000000'],
        'incose': ["#f2606b", "#ffdf79", "#c6e2b1", "#509bcf"],
        'sae': ["#01a0e9", "#005195", "#cacac8", "#9a9b9d", "#616265"],
        'trb': ["#82212a", "#999999", "#181818"],
        'ibm': ['#648fff', '#785ef0', '#dc267f', '#fe6100', '#ffb000'],
        'default_colors': default_colors,
    }

    def __init__(self, colors = 'viridis', **kwargs):

        self.build(colors, **kwargs)
        
    def __call__(self, values):

        return self.colors(values)

    def build(self, colors, **kwargs):

        self.vmin = kwargs.get('vmin', None)
        self.vmax = kwargs.get('vmax', None)
        self.flip = kwargs.get('flip', False)

        self.norm = matplotlib.colors.Normalize(self.vmin, self.vmax)

        if type(colors) == str:

            if colors in self.color_schemes.keys():

                colors_list = self.color_schemes[colors]

                if self.flip:

                    colors_list = np.flip(colors_list)

                self.cmap = LinearSegmentedColormap.from_list(
                    'custom', colors_list, N = 256)

            else:

                if self.flip:

                    colors += '_r'

                self.cmap = plt.colormaps.get_cmap(colors)

        else:

            if self.flip:

                colors = np.flip(colors)

            self.cmap = LinearSegmentedColormap.from_list(
                'custom', colors, N = 256)

    def categorical(self, values, **kwargs):

        u = np.unique(values)
        n = len(u)

        mapping = {ui: self.cmap(i / n) for i, ui in enumerate(u)}

        return np.array([mapping[v] for v in values])

    def colors(self, values, **kwargs):

        values = np.asarray(values).astype(float)
        # print(values)

        if isinstance(np.atleast_1d(values)[0], str):

            return self.categorical(values, **kwargs)

        values[values == np.inf] = np.nan
        values[values == -np.inf] = np.nan

        vmin = np.nanmin(values) if self.vmin is None else self.vmin
        vmax = np.nanmax(values) if self.vmax is None else self.vmax

        if vmin == vmax:

            values_norm = values

        else:

            values_norm = (
                (values - vmin) / (vmax - vmin)
                )

        self.norm = matplotlib.colors.Normalize(vmin, vmax)

        return self.cmap(values_norm)

class AxesHeightScale(Affine2DBase):
    '''
    Scales by the height of the axes in display units, so 1 is the axes height
    in both directions. Kept up to date when the figure or axes change size.
    '''
    def __init__(self, ax):

        super().__init__()
        self._bbox = ax.bbox
        self.set_children(self._bbox)
        self._mtx = None

    def get_matrix(self):

        if self._invalid or self._mtx is None:

            h = self._bbox.height
            self._mtx = np.array([[h, 0., 0.], [0., h, 0.], [0., 0., 1.]])
            self._inverted = None
            self._invalid = 0

        return self._mtx

def _wedge(t0, t1, radius, resolution):
    '''
    Wedge vertices around (0, 0), angles in radians
    '''
    n = max(int(np.ceil(resolution * (t1 - t0) / (2 * np.pi))), 2)
    t = np.linspace(t0, t1, n)
    arc = radius * np.column_stack((np.cos(t), np.sin(t)))

    # A whole pie is a circle, a center point would draw a radial edge
    if t1 - t0 >= 2 * np.pi - 1e-9:

        return arc

    return np.vstack(([0., 0.], arc))

def scatter_pie(ax, x, y, p, s, **kwargs):
    '''
    Scatter plot with a pie chart at each point.

    Pies are placed at (x, y) in data coordinates and drawn in display
    coordinates, as scatter markers are, so they stay circular for any limits,
    scales, or aspect ratio. Radius s is a fraction of the axes height, so pies
    grow and shrink with the axes but not with zooming.

    Parameters
    ----------
    ax : matplotlib Axes
    x, y : array-like (n,)
        Pie centers in data coordinates
    p : array-like (n, k)
        Pie data, each row is normalized to sum to one
    s : array-like (n,)
        Pie radii as fractions of the axes height
    colors : list
        Slice colors, cycled over the k slices
    labels : list
        Slice labels for the legend, cycled over the k slices
    patch : dict
        Keyword arguments for the PolyCollection (edgecolor, linewidth, ...)
    resolution : int
        Vertices for a whole circle

    Returns
    -------
    PolyCollection of all slices
    '''
    colors = kwargs.get('colors', default_colors)
    labels = kwargs.get('labels', [None])
    patch_kw = kwargs.get('patch', {})
    resolution = kwargs.get('resolution', 100)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    p = [np.asarray(row, dtype=float) for row in p]

    colors = [color for color, _ in zip(cycle(colors), range(max(map(len, p))))]
    labels = [label for label, _ in zip(cycle(labels), colors)]

    vertices = []
    offsets = []
    facecolors = []

    # Pies are drawn whole, one after another, so where pies overlap one is on
    # top of the other as with scatter markers
    for idx, row in enumerate(p):

        total = row.sum()

        if total <= 0:

            continue

        bounds = 2 * np.pi * np.cumsum(np.concatenate(([0.], row))) / total

        for jdx, value in enumerate(row):

            if value > 0:

                vertices.append(_wedge(bounds[jdx], bounds[jdx + 1], s[idx], resolution))
                offsets.append((x[idx], y[idx]))
                facecolors.append(colors[jdx])

    collection = PolyCollection(
        vertices, offsets=offsets, offset_transform=ax.transData,
        transform=AxesHeightScale(ax), **{**patch_kw, 'facecolors': facecolors},
        )

    ax.add_collection(collection)

    # Legend entries, empty collections that are not drawn
    for color, label in zip(colors, labels):

        if label is not None:

            ax.add_collection(
                PolyCollection([], **{**patch_kw, 'facecolor': color, 'label': label}),
                autolim=False,
                )

    # Limits are fit to the centers, pies near the edge may extend past them
    ax.autoscale_view()

    return collection

def plot_edges(graph, ax, **kwargs):
    # print('s')

    _node = graph._node
    _adj = graph._adj

    cmap = kwargs.get('cmap', Colormap('viridis'))
    field = kwargs.get('field', None)
    scale = kwargs.get('scale', None)
    selection = kwargs.get('selection', None)
    colorbar = kwargs.get('colorbar', None)
    kw = kwargs.get('plot', {})

    if selection is None:

        selection = [(s, t) for s, adj in graph._adj.items() for t in adj.keys()]

    lines = []
    values = []
    widths = []

    for edge in selection:

        source, target = edge

        lines.append(np.array([
            [_node[source]['x'], _node[source]['y']],
            [_node[target]['x'], _node[target]['y']]
            ]))

        values.append(_adj[source][target].get(field, np.nan))
        widths.append(_adj[source][target].get(scale, None))

    lines = np.array(lines)
    values = np.array(values)
    widths = np.array(widths)

    indices = np.argsort(values)

    values = values[indices]
    lines = lines[indices]
    widths = widths[indices]

    # print(widths)

    if field is not None:

        kw['color'] = cmap(values)

    if scale is not None:
    
        kw['lw'] = widths

    edges_plot = LineCollection(lines, **kw)

    ax.add_collection(edges_plot)

    if colorbar is not None:

        plot_colorbar(cmap, ax, **colorbar)

    return edges_plot

def plot_nodes(graph, ax, **kwargs):

    cmap = kwargs.get('cmap', Colormap('viridis'))
    field = kwargs.get('field', None)
    scale = kwargs.get('scale', None)
    selection = kwargs.get('selection', None)
    colorbar = kwargs.get('colorbar', None)
    kw = kwargs.get('plot', {})

    if selection == []:

        return None

    if selection is None:

        selection = [s for s in graph.nodes]

    nodes = [graph._node[s] for s in selection]

    coords = np.array([[node['x'], node['y']] for node in nodes])

    sizes = np.array([v.get(scale, None) for v in nodes])

    colors = np.array([v.get(field, np.nan) for v in nodes])
    
    try:

        indices = np.argsort(colors)

    except TypeError as e:

        indices = list(range(len(colors)))

    colors = colors[indices]
    coords = coords[indices]
    sizes = sizes[indices]


    if field is not None:

        kw['c'] = cmap(colors)

    if scale is not None:

        kw['s'] = sizes

    # print(kw)

    nodes_plot = ax.scatter(
        coords[:, 0], coords[:, 1], **kw
        )

    if colorbar is not None:

        # plot_colorbar(nodes_plot, ax, **colorbar)
        plt.colorbar(nodes_plot, ax = ax, **colorbar)
    
    return nodes_plot

def plot_labels(graph, ax, **kwargs):

    field = kwargs.get('field', None)
    selection = kwargs.get('selection', None)
    kw = kwargs.get('plot', {})

    if selection == []:

        return None

    if selection is None:

        selection = [s for s in graph.nodes]

    nodes = [graph._node[s] for s in selection]

    x = np.array([node['x'] for node in nodes])
    y = np.array([node['y'] for node in nodes])

    # print(x)

    values = np.array([v.get(field, '') for v in nodes])

    indices = np.argsort(values)

    # values = values[indices]
    # x = x[indices]
    # y = y[indices]

    # print(y)

    for idx in indices:
        _ = ax.text(
            x[idx], y[idx], values[idx], **kw
            )

    return None

def plot_colorbar(cmap, ax, **kwargs):

    sm = matplotlib.cm.ScalarMappable(cmap = cmap.cmap, norm = cmap.norm)    
    sm.set_array([])

    colorbar = plt.colorbar(sm, ax = ax, **kwargs)

    return colorbar

def plot_graph(graph, ax, **kwargs):

    edges = kwargs.get('edges', None)
    nodes = kwargs.get('nodes', None)

    if edges is not None:

        edges_plot = plot_edges(graph, ax, **edges)

    else:

        edges_plot = None

    if nodes is not None:
       
        nodes_plot = plot_nodes(graph, ax, **nodes)

    else:

        nodes_plot = None


    return nodes_plot, edges_plot