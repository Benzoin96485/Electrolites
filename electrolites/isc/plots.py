"""Optional figures of a :mod:`electrolites.isc.workflow` run, one panel
per PNG file, drawn from the run's checkpoints (matplotlib, Agg canvas):

``scan.png``
    both states along the interpolation between the minima, relative to
    the low-spin minimum, with the MECP energy;
``mecp_gap.png``, ``mecp_energy.png``
    convergence of the final MECP search: |gap| and E relative to the end;
``probability.png``
    LZ, WC and (when computed) ZN transition probabilities around the
    threshold (effective SOC);
``rates.png``
    k(T) of the models on an Arrhenius plot (effective SOC).

    python -m electrolites.isc.plots WORKDIR [OUTDIR]

or ``Spec(plots=True)`` / ``--plots`` in the workflow, which writes them to
``WORKDIR/plots``.
"""
import json
import os
import sys

import numpy as np

HARTREE_KCAL = 627.509474
AUTOCM = 219474.6313705
# neutral text inks and the first categorical slots of a validated
# colour-blind-safe palette (identity is also given by labels and markers)
INK, INK2, RULE, GRID = '#191919', '#666666', '#b3b3b3', '#e6e6e6'
SERIES = ('#257de0', '#f47230', '#00b894')
MARKERS = ('o', 's', '^')


def _load(workdir, step):
    path = os.path.join(workdir, f'{step}.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rec = json.load(f)
    d = dict(rec['data'])
    npz = os.path.join(workdir, f'{step}.npz')
    if rec.get('arrays') and os.path.exists(npz):
        with np.load(npz) as z:
            d.update({k: z[k] for k in z.files})
    return d


def _figure(title, xlabel, ylabel):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6.4, 4.0), dpi=150, layout='constrained')
    ax = fig.subplots()
    ax.set_title(title, loc='left', color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=INK2, labelcolor=INK2)
    ax.grid(True, axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _line(ax, x, y, i, label, end_label=True, **kw):
    """Series ``i`` as a 1.5 pt line with markers, labelled in text ink at
    its right end (the legend carries the same names)."""
    ax.plot(x, y, color=SERIES[i], linewidth=1.5, marker=MARKERS[i],
            markersize=5, markeredgecolor='white', markeredgewidth=0.8,
            label=label, **kw)
    if end_label:
        ax.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', color=INK2, fontsize=9, annotation_clip=False)


def _legend(ax):
    leg = ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    return leg


def _save(fig, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    fig.savefig(path, facecolor='white')
    return path


def scan(workdir, path):
    sc, lo = _load(workdir, 'scan'), _load(workdir, 'minimum_low')
    mc = _load(workdir, 'mecp')
    spec = _spec(workdir)
    lam = np.asarray(sc['lambdas'])
    e0 = lo['energy']
    fig, ax = _figure('Interpolation between the minima', 'interpolation coordinate λ',
                      f'E − E(min, {spec["low"]["label"]}) / kcal mol⁻¹')
    _line(ax, lam, (np.asarray(sc['e_low']) - e0) * HARTREE_KCAL, 0, spec['low']['label'])
    _line(ax, lam, (np.asarray(sc['e_high']) - e0) * HARTREE_KCAL, 1, spec['high']['label'])
    if mc is not None:
        ex = (0.5 * (mc['e_low'] + mc['e_high']) - e0) * HARTREE_KCAL
        ax.axhline(ex, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate(f'MECP {ex:.1f}', (0.0, ex), xytext=(2, 4), textcoords='offset points',
                    color=INK2, fontsize=9)
    ax.margins(x=0.12)
    _legend(ax)
    return _save(fig, path)


def mecp_convergence(workdir, path_gap, path_energy):
    mc = _load(workdir, 'mecp')
    hist = mc.get('history') or []
    if not hist:
        return []
    step = np.array([h['step'] for h in hist])
    gap = np.abs(np.array([h['gap'] for h in hist])) * AUTOCM
    e = np.array([h['e1'] for h in hist])
    fig, ax = _figure('MECP search: energy gap', 'step', '|E₁ − E₂| / cm⁻¹')
    ax.set_yscale('log')
    _line(ax, step, np.maximum(gap, 1e-6), 0, '', end_label=False)
    out = [_save(fig, path_gap)]
    fig, ax = _figure('MECP search: energy', 'step', 'E₁ − E₁(final) / kcal mol⁻¹')
    _line(ax, step, (e - e[-1]) * HARTREE_KCAL, 0, '', end_label=False)
    out.append(_save(fig, path_energy))
    return out


def probability(workdir, path, window=(-1500.0, 4500.0)):
    kin = _load(workdir, 'kinetics')
    if kin is None or 'p_lz' not in kin:
        return None
    e = np.asarray(kin['energies_cm1']) - kin['threshold_cm1']
    sel = (e >= window[0]) & (e <= window[1])
    sel[0] = False                     # bin 0 is unused
    fig, ax = _figure('Transition probability (effective SOC)',
                      'E − threshold / cm⁻¹', 'probability')
    # the curves meet at the right end: the legend names them, no end labels
    _line(ax, e[sel], np.asarray(kin['p_lz'])[sel], 0, 'Landau–Zener', end_label=False,
          markevery=0.1)
    _line(ax, e[sel], np.asarray(kin['p_wc'])[sel], 1, 'weak coupling', end_label=False,
          markevery=0.1)
    if 'p_zn' in kin:
        _line(ax, e[sel], np.asarray(kin['p_zn'])[sel], 2, 'Zhu–Nakamura', end_label=False,
              markevery=0.1)
    ax.axvline(0.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.margins(x=0.15)
    _legend(ax)
    return _save(fig, path)


def rates(workdir, path):
    kin = _load(workdir, 'kinetics')
    if kin is None:
        return None
    t = np.asarray(kin['temperatures'], dtype=float)
    order = np.argsort(-t)                 # 1000/T ascending: labels at the right end
    t = t[order]
    eff = {k: np.asarray(v)[order] for k, v in kin['rates'][0].items()
           if k in ('k_lz', 'k_wc', 'k_zn')}
    fig, ax = _figure('Rate constant (effective SOC)', '1000 K / T', 'k / s⁻¹')
    ax.set_yscale('log')
    for i, (key, name) in enumerate((('k_lz', 'Landau–Zener'), ('k_wc', 'weak coupling'),
                                     ('k_zn', 'Zhu–Nakamura'))):
        if key not in eff:
            continue
        k = np.asarray(eff[key], dtype=float)
        ok = k > 0
        if ok.any():
            _line(ax, 1000.0 / t[ok], k[ok], i, name)
    top = ax.secondary_xaxis('top', functions=(lambda x: 1000.0 / np.maximum(x, 1e-9),
                                               lambda x: 1000.0 / np.maximum(x, 1e-9)))
    top.set_xlabel('T / K', color=INK2)
    top.tick_params(colors=INK2, labelcolor=INK2)
    top.spines['top'].set_color(RULE)
    ax.margins(x=0.15)
    _legend(ax)
    return _save(fig, path)


def _spec(workdir):
    with open(os.path.join(workdir, 'spec.json')) as f:
        return json.load(f)


def write_all(workdir, outdir=None):
    """Every figure whose checkpoints exist; returns the paths written."""
    outdir = outdir or os.path.join(workdir, 'plots')
    os.makedirs(outdir, exist_ok=True)
    p = lambda name: os.path.join(outdir, name)
    out = []
    if _load(workdir, 'scan') is not None:
        out.append(scan(workdir, p('scan.png')))
    if _load(workdir, 'mecp') is not None:
        out += mecp_convergence(workdir, p('mecp_gap.png'), p('mecp_energy.png'))
    if _load(workdir, 'kinetics') is not None:
        out += [probability(workdir, p('probability.png')), rates(workdir, p('rates.png'))]
    return [x for x in out if x]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 1
    for path in write_all(argv[0], argv[1] if len(argv) > 1 else None):
        print(path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
