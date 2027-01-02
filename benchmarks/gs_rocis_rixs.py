"""Compare RIXS from ROCIS on reference CSFs with stored ORCA 7.0.0 GS-ROCIS data.

    python -m benchmarks.gs_rocis_rixs [name ...]
    python -m benchmarks.gs_rocis_rixs --read DIR > benchmarks/data/gs_rocis_rixs_orca7.json

DIR holds one directory per run with calc.inp, calc.out, the two scattering files and
calc.json (orca_2json with MO coefficients). The maps of ORCA are built here, not by
orca_mapspc: the spin-free one from the one-photon tables, the other from the products in
the SOC file. These contain the square root of the population of the initial level. Their
imaginary part of xx repeats the real part, so the xx pair is left out on both sides.
The products carry a phase of each intermediate level that does not cancel. The direct
map, a sum of squared products, does not depend on it. The total map does.
The comparison uses the ORCA orbitals and needs neither ORCA nor SCF.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf
from pyscf.data.nist import ALPHA, HARTREE2EV

from electrolites import gs_rocis_rixs

from .cas_xray import molecule, orbitals
from .gs_rocis_soc import _settings

DATA = Path(__file__).with_name('data') / 'gs_rocis_rixs_orca7.json'
WIDTH = .4           # eV, intermediate and final
TEMPERATURE = 10.    # K, as in the inputs


def _roots(text):
    rows = re.findall(r'^ +(\d+) +(\d+) +([-\d.]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$', text, re.M)
    return [[int(m), float(e)] for _, m, e in rows]


def _dipoles(text):
    """Signed transition dipoles of the spin-free tables, keyed by the two roots."""
    pairs = {}
    for line in text.splitlines():
        match = re.match(r'^ +(\d+)-\d+A +-> +(\d+)-\d+A +', line)
        if match:
            pairs[tuple(map(int, match.groups()))] = list(map(float, line.split()[-3:]))
    return pairs


def _records(path):
    """Scattering records of one ORCA file, E_v and (i, f, E_i, E_f, rows over v)."""
    lines = iter(path.read_text().splitlines()[2:])
    nv, count = map(int, next(lines).split())
    poles = np.array([float(next(lines)) for _ in range(nv)])
    out = []
    for _ in range(count):
        *_, i, f, ei, ef = next(lines).split()
        rows = np.array([next(lines).split()[1:] for _ in range(nv)], dtype=float)
        out.append((int(i), int(f), float(ei), float(ef), rows))
    return poles, out


def _grid(poles, losses):
    """Every distinct pole and the midpoints between them, and all losses, in eV."""
    x = np.unique(np.round(poles*HARTREE2EV, 1))
    x = x[np.unique(np.linspace(0, len(x)-1, 8).astype(int))]
    return np.sort(np.r_[x, .5*(x[1:]+x[:-1])]), np.unique(np.round(losses*HARTREE2EV, 1))


def _map(terms, x, y):
    """Total and direct maps from (E_f-E_i, E_v-E_i, products) of every initial-final pair."""
    w = WIDTH/HARTREE2EV
    inc, loss = x/HARTREE2EV, y/HARTREE2EV
    out = np.zeros((2, len(x), len(y)))
    for gap, poles, a in terms:
        green = 1./(poles-inc[:, None]-.5j*w)
        line = w/((gap-loss)**2+.25*w*w)
        out[0] += np.outer((abs(green @ a)**2).sum(axis=1), line)
        out[1] += np.outer(abs(green)**2 @ (abs(a)**2).sum(axis=1), line)
    return out*8*np.pi/9*ALPHA**4*inc[:, None]*np.maximum(inc[:, None]-loss, 0.)**3


def _digits(a):
    return [[float(f'{x:.6g}') for x in row] for row in a]


def extract(path):
    text = (path/'calc.out').read_text(errors='replace')
    deck = (path/'calc.inp').read_text()
    if 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'expected a finished ORCA 7.0.0 run in {path}')
    nv = int(re.search(r'Intermediate States: +(\d+)', text)[1])
    nf = int(re.search(r'Final States: +(\d+)', text)[1])
    free, mixed = text.split('Excitation energies (after SOC)')
    roots = _roots(free)
    mult = int(re.search(r'ReferenceMult +(\d+)', deck)[1])
    e = np.array([x for m, x in roots if m == mult])
    pairs = _dipoles(free)
    absorb = np.array([pairs[0, v] for v in range(nf+1, nf+nv+1)])
    terms = [(e[f], e[nf+1:], np.array([np.outer(pairs[v, f], absorb[v-nf-1]).ravel()
                                        for v in range(nf+1, nf+nv+1)]))
             for f in range(1, nf+1)]
    x, y = _grid(e[nf+1:], e[1:nf+1])
    free = _map(terms, x, y)[0]
    table = [x[-1] for x in _records(path/'calc.inel.rocis.rixs')[1]]
    levels = re.findall(r'^ +(\d+) +([-\d.]+\.\d{8}) +[-\d.]+ +[-\d.]+ *$', mixed, re.M)
    poles, records = _records(path/'calc.inel.rocis.rixssoc')
    rows = np.array([x[-1] for x in records])
    a, b, last = rows[..., :9], rows[..., 9:18], rows[..., 18]
    terms = [(ef-ei, poles-ei, (x[:, :9]+1j*x[:, 9:18])[:, 1:]) for _, _, ei, ef, x in records]
    total, direct = _map(terms, x, y)
    row = dict(input=deck, roots=roots, levels=[float(k) for _, k in levels], intermediate=nv,
               final=nf, soc_initial=len({x[0] for x in records}), soc_intermediate=len(poles),
               incident_ev=x.tolist(), loss_ev=y.tolist(), free=_digits(free),
               soc_total=_digits(total), soc_direct=_digits(direct),
               # Largest spin-free product, |Im xx - Re xx|, and the last column
               # against the sum of Re^2 - Im^2 (without Im xx) and of Re^2 + Im^2.
               free_file_peak=float(abs(np.array(table)).max()),
               imaginary_xx=float(abs(b[..., 0]-a[..., 0]).max()),
               difference=float(abs(last-(a**2).sum(-1)+(b[..., 1:]**2).sum(-1)).max()/last.max()),
               norm=float(abs(last-(a**2).sum(-1)-(b[..., 1:]**2).sum(-1)).max()/last.max()))
    if 'DoGenROCIS false' in deck:
        # Products of the strongest initial-final pairs, as (real, imaginary), without xx.
        pick = np.argsort(-(a**2+b**2)[..., 1:].sum(axis=(1, 2)))[:4]
        row['sample'] = [dict(initial=records[k][0], final=records[k][1],
                              products=[_digits(t[k, :, 1:]) for t in (a, b)])
                         for k in map(int, pick)]
    return row


def collect(root):
    runs, orbs = {}, {}
    for path in sorted(root.glob('*/calc.inp')):
        row = extract(path.parent)
        c = orbitals(molecule(row['input'], row['input'].split()[2]),
                     json.loads((path.parent/'calc.json').read_text()))
        name = next((k for k, v in orbs.items() if v.shape == c.shape and abs(v-c).max() < 1.e-7),
                    path.parent.name)
        orbs.setdefault(name, c)
        runs[path.parent.name] = dict(row, orbitals=name)
    return dict(program='ORCA 7.0.0', runs=runs,
                orbitals={k: np.round(v, 12).tolist() for k, v in orbs.items()})


def calculate(name, data, soc, shifted=False):
    """Our levels on the ORCA orbitals with the same roots, classes and window."""
    x = data['runs'][name]
    deck = x['input']
    csf, window, method, classes = _settings(deck)
    mf = scf.ROHF(molecule(deck, deck.split()[2]))
    c = np.array(data['orbitals'][x['orbitals']])
    w, u = np.linalg.eigh(c.T @ mf.get_ovlp() @ c)
    c = c @ (u/np.sqrt(w)) @ u.T
    mult = csf.count('+')-csf.count('-')+1
    count = {m: sum(k == m for k, _ in x['roots']) for m in (mult, mult+2)}
    opts = dict(higher=count[mult+2], classes=[k for k in classes[0] if k != 'ss'], method=method,
                soc_scale=float(soc), temperature=TEMPERATURE, origin=(0., 0., 0.),
                initial=x['soc_initial'])
    r = gs_rocis_rixs.analyze(mf, (csf, c), window, count[mult]-1, **opts)
    if shifted and count[mult+2]:
        s = r['reference_energy']-r['high_spin_energy']
        r = gs_rocis_rixs.analyze(mf, (csf, c), window, count[mult]-1, shifts=(s, 0.), **opts)
    return r


def _without_xx(r, grid, kind):
    axes = np.eye(3)
    opts = dict(gamma_ev=WIDTH, fwhm_ev=WIDTH, direct='state')
    return 8*np.pi/9*sum(gs_rocis_rixs.spectrum(r, *grid, polarization=(a, b), **opts)[kind]
                         for i, a in enumerate(axes) for j, b in enumerate(axes) if i or j)


def _phases(r, sample):
    """Compare single products up to phases.

    Returns the error of their norms, the error of their direction, and the spread over v
    of the phase between ORCA and us for one pair (i, f), before and after division by the
    phase of the first pair. Zero and zero are expected, since phases of v cancel.
    """
    v, d = r['intermediate'], r['dipoles']
    norms, angles, ratios = [], [], []
    for x in sample:
        i, f = x['initial'], x['final']
        ours = np.einsum('bv,av->vab', d[:, f, v], d[:, v, i]).reshape(len(v), 9)[:, 1:]
        ours = ours*np.sqrt(r['populations'][i])
        orca = np.array(x['products'][0])+1j*np.array(x['products'][1])
        a, b = (np.linalg.norm(q, axis=1) for q in (ours, orca))
        overlap = (orca*ours.conj()).sum(axis=1)
        big = a > .03*a.max()
        norms.append(abs(a-b).max()/a.max())
        angles.append(1-(abs(overlap)/(a*b+1.e-300))[big].min())
        ratios.append(np.where(big, overlap/(abs(overlap)+1.e-300), np.nan))
    ratios = np.array(ratios)
    relative = ratios[1:]*ratios[0].conj()

    def spread(q):
        q = q[~np.isnan(q)]
        return float(abs(q-q[0]).max()) if len(q) else 0.
    return dict(norm=float(max(norms)), direction=float(max(angles)),
                phase_over_v=max(map(spread, ratios)), after_division=max(map(spread, relative)))


def compare(name, data):
    """Errors of energies (Hartree) and maps (relative to the peak)."""
    x = data['runs'][name]
    grid = np.array(x['incident_ev']), np.array(x['loss_ev'])
    free = calculate(name, data, False, True)
    target = np.array([e for _, e in sorted(x['roots'])])
    want = np.array(x['free'])
    got = gs_rocis_rixs.spectrum(free, *grid, gamma_ev=WIDTH, fwhm_ev=WIDTH)['total']
    row = dict(name=name, offset=free['reference_energy']-free['high_spin_energy'],
               roots=float(abs(free['root_energy']-target).max()),
               free=float(abs(got-want).max()/got.max()))
    dark = {k: _without_xx(free, grid, k) for k in ('total', 'direct')}
    for key, shifted in (('ours', False), ('shifted', True)):
        if shifted and len(x['roots']) == len(free['sectors'][0]['coeff']):
            continue                                                # no S+1 roots
        r = calculate(name, data, True, shifted)
        row[key] = dict(levels=float(abs(r['energies']-r['energies'][0]-x['levels']).max()))
        for k in dark:
            got = _without_xx(r, grid, k)
            row[key][k] = float(abs(got-np.array(x['soc_'+k])).max()/got.max())
            row[key][k+'_soc_effect'] = float(abs(got-dark[k]).max()/got.max())
    row['same_partition'] = len(r['intermediate']) == x['soc_intermediate']
    if 'sample' in x:
        row['products'] = _phases(r, x['sample'])
    row.update({k: x[k] for k in ('free_file_peak', 'imaginary_xx', 'difference', 'norm')})
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--read', type=Path)
    args = parser.parse_args()
    if args.read:
        print(json.dumps(collect(args.read)))
    else:
        stored = json.loads(DATA.read_text())
        for name in args.names or stored['runs']:
            print(json.dumps(compare(name, stored)), flush=True)
