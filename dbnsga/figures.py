import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from collections import defaultdict

from matplotlib.legend_handler import HandlerTuple
from matplotlib.transforms import Bbox

from .plot import Colormap
from .plot import scatter_pie
from .optimization import n_highest_spread

style = {
    'rcparams': {
        'font.size': 11,
        'font.family': 'serif'
    },
    'save': {
        'bbox_inches': 'tight',
        'dpi': 300,
    },
}

def generations_plot(ax, generations, xkey, ykey, **kwargs):

    show = kwargs.get('show', None)
    interval = kwargs.get('interval', 1)
    rank = kwargs.get('rank', np.inf)
    cmap = kwargs.get('cmap', np.inf)
    zorder = kwargs.get('zorder', 0)
    initial = kwargs.get('initial', False)

    artists = []
    labels = []

    gen = generations[0]

    x, y = np.array(
        [[s['fitness'][xkey], s['fitness'][ykey]] for i, s in gen.items()]
    ).T

    compliant_indices = [
        i for i, s in enumerate(gen.values()) \
        if (s['penalty'] == 0) and (1 <= s['rank'] <= rank) \
        ]
    pareto_indices = [
        i for i, s in enumerate(gen.values()) \
        if (s['penalty'] == 0) and (s['rank'] == 0) \
        ]
    non_compliant_indices = [
        i for i, s in enumerate(gen.values()) \
        if (s['penalty'] > 0) and (s['rank'] <= rank) \
        ]

    color = '#cccccc'

    zorder = 100

    if initial:

        labels.append(f'Initial Population')

        anc = ax.scatter(
            x[non_compliant_indices] / 1e6, y[non_compliant_indices],
            ec = 'none', lw = .1,
            fc = color, zorder = zorder, marker = 'X',
        )

        ac = ax.scatter(
            x[compliant_indices] / 1e6, y[compliant_indices],
            ec = 'none', lw = .1,
            fc = color, zorder = zorder + 1,
        )

        ap = ax.scatter(
            x[pareto_indices] / 1e6, y[pareto_indices],
            ec = 'none', lw = .1,
            fc = color, zorder = zorder + 2, marker = 's'
        )

        artists.append((anc, ac, ap))

    n = max(generations.keys())

    if show is None:

        show = list(range(interval, n + 1, interval)) + [max(generations.keys()) - 1]
        cont = True

    else:

        cont = False

    ax.dataLim = Bbox.null()

    zorder = 0

    for jdx, idx in enumerate(show):

        idx = int(idx)
        gen = generations[idx]

        x, y = np.array(
            [[s['fitness'][xkey], s['fitness'][ykey]] for i, s in gen.items()]
        ).T

        compliant_indices = [
            i for i, s in enumerate(gen.values()) \
            if (s['penalty'] == 0) and (1 <= s['rank'] <= rank) \
            ]
        pareto_indices = [
            i for i, s in enumerate(gen.values()) \
            if (s['penalty'] == 0) and (s['rank'] == 0) \
            ]
        non_compliant_indices = [
            i for i, s in enumerate(gen.values()) \
            if (s['penalty'] > 0) and (s['rank'] <= rank) \
            ]

        color = cmap(idx) if cont else cmap(jdx)

        labels.append(f'Generation {idx}')

        anc = ax.scatter(
            x[non_compliant_indices] / 1e6, y[non_compliant_indices],
            ec = 'k', lw = .5, alpha = 1,
            fc = color, zorder = zorder, marker = 'X'
        )

        ac = ax.scatter(
            x[compliant_indices] / 1e6, y[compliant_indices],
            ec = 'k', lw = .5, alpha = 1,
            fc = color, zorder = zorder + 1,
        )

        ap = ax.scatter(
            x[pareto_indices] / 1e6, y[pareto_indices],
            ec = 'k', lw = .5, alpha = 1,
            fc = color, zorder = zorder + 2, marker = 's'
        )

        artists.append((anc, ac, ap))

        zorder += 3

    if cont:

        sm = matplotlib.cm.ScalarMappable(
            cmap = cmap.cmap, norm = cmap.norm
        )

        _ = plt.colorbar(sm, ax = ax, label = 'Generation')

    else:

        _ = ax.legend(
            artists, labels,
            handler_map = {tuple: HandlerTuple(ndivide = None)},
            loc = 1, framealpha = 1,
            )

    return ax

def fleet_scatter_pie(ax, population, fleet, **kwargs):

    n_shown = kwargs.get('n_shown', 30)
    size = kwargs.get('size', .35e-1)
    cmap = kwargs.get('cmap', Colormap())
    exponent = kwargs.get('exponent', 1)
    keys = kwargs.get('keys', [])
    rank = kwargs.get('rank', 0)
    xscale = kwargs.get('xscale', 1)
    yscale = kwargs.get('yscale', 1)
    exclude = kwargs.get('exclude', [])

    solutions = [p for p in population.values() if (p['rank'] <= rank)]

    indices = n_highest_spread(
        [list(s['fitness'].values()) for s in solutions], n_shown,
    )
    solutions = [solutions[i] for i in indices]

    indices = np.argsort([list(s['fitness'].values())[0] for s in solutions])
    solutions = [solutions[i] for i in indices]

    x, y = np.array(
            [list(s['fitness'].values()) for s in solutions]
        ).T
    
    p = {k: [] for k in keys if not k in exclude}

    for s in solutions:

        types = np.array(
            [v for d in s[fleet].values() for v in d]
            )

        for k, v in p.items():

            v.append(sum(types == k))

    pl = np.array(list(p.values())).T

    s = np.array([sum(pli) ** exponent for pli in pl], dtype = float)
    s /= s.mean()
    s *= size

    kw = {
        'pad': 0.005,
        'patch': {
            'edgecolor': 'k',
            'linewidth': .35,
            'zorder': 2,
        },
        'labels': list(p.keys()),
        'colors': cmap.colors(np.linspace(0, 1, len(p))),
    }

    _ = scatter_pie(ax, x * xscale, y * yscale, pl, s, **kw)

    pt = pl.sum(axis=1)

    _ = ax.text(
        x.min() * xscale, y.min() * yscale,
        f"Largest: {pt.max()}\nSmallest: {pt.min()}",
        bbox = {
            'facecolor': 'white', 'alpha': .8, 'edgecolor': '0.8',
            'boxstyle': "round,pad=0.3,rounding_size=0.2"
            }
        )

    _ = ax.legend()
    _ = ax.grid(ls='--')
    
    return ax

def vehicles_scatter_pie(ax, population, **kwargs):

    n_shown = kwargs.get('n_shown', 30)
    size = kwargs.get('size', .35e-1)
    cmap = kwargs.get('cmap', Colormap())
    exponent = kwargs.get('exponent', 1)
    keys = kwargs.get('keys', [])
    rank = kwargs.get('rank', 0)
    xscale = kwargs.get('xscale', 1)
    yscale = kwargs.get('yscale', 1)
    exclude = kwargs.get('exclude', [])

    solutions = [p for p in population.values() if (p['rank'] <= rank)]

    indices = n_highest_spread(
        [list(s['fitness'].values()) for s in solutions], n_shown,
    )
    solutions = [solutions[i] for i in indices]

    indices = np.argsort([list(s['fitness'].values())[0] for s in solutions])
    solutions = [solutions[i] for i in indices]

    x, y = np.array(
            [list(s['fitness'].values()) for s in solutions]
        ).T
    
    p = {k: [] for k in keys if not k in exclude}

    for s in solutions:

        types = np.array(
            [v for d in s['vehicles'].values() for v in d]
            )

        for k, v in p.items():

            v.append(sum(types == k))

    pl = np.array(list(p.values())).T

    s = np.array([sum(pli) ** exponent for pli in pl], dtype = float)
    s /= s.mean()
    s *= size

    kw = {
        'pad': 0.005,
        'patch': {
            'edgecolor': 'k',
            'linewidth': .35,
            'zorder': 2,
        },
        'labels': list(p.keys()),
        'colors': cmap.colors(np.linspace(0, 1, len(p))),
    }

    _ = scatter_pie(ax, x * xscale, y * yscale, pl, s, **kw)

    pt = pl.sum(axis=1)

    _ = ax.text(
        x.min() * xscale, y.min() * yscale,
        f"Largest: {pt.max()}\nSmallest: {pt.min()}",
        bbox = {
            'facecolor': 'white', 'alpha': .8, 'edgecolor': '0.8',
            'boxstyle': "round,pad=0.3,rounding_size=0.2"
            }
        )

    _ = ax.legend()
    _ = ax.grid(ls='--')
    
    return ax

def ports_scatter_pie(ax, population, **kwargs):

    n_shown = kwargs.get('n_shown', 30)
    size = kwargs.get('size', .35e-1)
    cmap = kwargs.get('cmap', Colormap())
    exponent = kwargs.get('exponent', 1)
    keys = kwargs.get('keys', [])
    rank = kwargs.get('rank', 0)
    xscale = kwargs.get('xscale', 1)
    yscale = kwargs.get('yscale', 1)
    exclude = kwargs.get('exclude', [])

    solutions = [p for p in population.values() if (p['rank'] <= rank)]

    indices = n_highest_spread(
        [list(s['fitness'].values()) for s in solutions], n_shown,
    )
    solutions = [solutions[i] for i in indices]

    indices = np.argsort([list(s['fitness'].values())[0] for s in solutions])
    solutions = [solutions[i] for i in indices]

    x, y = np.array(
            [list(s['fitness'].values()) for s in solutions]
        ).T
    
    p = {k: [] for k in keys if not k in exclude}

    for s in solutions:

        types = np.array([v for d in s['ports'].values() for v in d])

        for k, v in p.items():

            v.append(sum(types == k))

    pl = np.array(list(p.values())).T

    s = np.array([sum(pli) ** exponent for pli in pl], dtype = float)
    s /= s.mean()
    s *= size

    kw = {
        'pad': 0.005,
        'patch': {
            'edgecolor': 'k',
            'linewidth': .35,
            'zorder': 2,
        },
        'labels': list(p.keys()),
        'colors': cmap.colors(np.linspace(0, 1, len(p))),
    }

    _ = scatter_pie(ax, x * xscale, y * yscale, pl, s, **kw)

    pt = pl.sum(axis=1)

    _ = ax.text(
        x.min() * xscale, y.min() * yscale,
        f"Largest: {pt.max()}\nSmallest: {pt.min()}",
        bbox = {
        'facecolor': 'white', 'alpha': .8, 'edgecolor': '0.8',
        'boxstyle': "round,pad=0.3,rounding_size=0.2"
        }
        )

    _ = ax.legend()
    _ = ax.grid(ls='--')
    
    return ax