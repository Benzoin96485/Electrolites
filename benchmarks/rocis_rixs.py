"""Reconstruct RIXS independently from ORCA 7 signed XAS and XES tables."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from pyscf import fci
from pyscf.data.nist import ALPHA, HARTREE2EV

from .rocis import _solve_scf, peak
from .rocis_rixs_orca import DATA
from electrolites import rocis, rocis_rixs


@lru_cache(maxsize=48)
def _solve(body, basis, window, count, soc):
    mf = _solve_scf(body, basis)
    return rocis_rixs.analyze(mf, window, nroots=count, soc_scale=float(soc))


def calculation(row, soc=False):
    deck = row['input']
    win = tuple(map(int, re.search(r'OrbWin = (.*)', deck)[1].split(',')))
    return _solve(deck.split('* xyz ')[1], deck.split()[2], win, len(row['roots'])-1, soc)


def determinant_line(row, upper, lower):
    """Project two spin-free eigenvectors into PySCF full CI strings."""
    deck = row['input']
    mf = _solve_scf(deck.split('* xyz ')[1], deck.split()[2])
    result = calculation(row)
    block = rocis.matrices(mf, orbwin=result['orbwin'])
    mo = block['active']
    n = len(mo)
    if n > 8:
        raise ValueError('choose a small active space')
    ne = (int(sum(mf.mo_occ[mo] > 0)), int(sum(mf.mo_occ[mo] == 2)))
    ci = np.zeros((2, *(fci.cistring.num_strings(n, k) for k in ne)))
    energy, vectors = np.linalg.eigh(block['hamiltonian'])
    coeff = block['transform'] @ vectors[:, [upper, lower]]
    for mask, pair in zip(block['determinants'], coeff):
        a = fci.cistring.str2addr(n, ne[0], mask % (1 << n))
        b = fci.cistring.str2addr(n, ne[1], mask >> n)
        ci[:, a, b] = pair
    dm = fci.direct_spin1.trans_rdm1(*ci, n, ne)
    c = mf.mo_coeff[:, mo]
    pos = c.T @ mf.mol.intor_symmetric('int1e_r', comp=3) @ c
    dip = np.einsum('kpq,qp->k', pos, dm)
    factor = 2./3*(energy[upper]-energy[lower])
    m = mf.mol.spin+1
    full = result['dipoles'][:, m*lower, m*upper]
    return dict(moment=float(np.linalg.norm(dip)), strength=float(factor*(dip @ dip)),
                error=peak(abs(full)-abs(dip)))


def map_check(row, directory):
    """Check the three orca_mapspc maps, with the input axes in eV."""
    soc = directory.name == 'rixssoc'
    prefix = 'calc.inel.rocis.'+directory.name
    tables = [np.loadtxt(directory/(prefix+'.'+key+'_rixs.dat'))
              for key in ('total', 'direct', 'interference')]
    xy = tables[0][:, :2]
    x, y = [np.unique(axis) for axis in xy.T]
    if (not all(np.isfinite(t).all() and np.array_equal(t[:, :2], xy) for t in tables)
            or not np.array_equal(xy, np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2))):
        raise ValueError('inconsistent mapspc grids')
    total, direct, interference = [t[:, 2] for t in tables]
    ans = dict(points=len(total), peak=float(total.max()), min_direct=float(direct.min()),
               negative=int(sum(direct < 0)), closure=peak(total-direct-interference))
    # Coordinates in the data file have only four decimal places.
    x = np.linspace(x[0], x[-1], len(x))
    y = np.linspace(y[0], y[-1], len(y))
    calc = rocis_rixs.spectrum(calculation(row, soc), x, y, gamma_ev=.4, fwhm_ev=.4)
    ans['predicted_peak'] = peak(calc['total'])
    ans['predicted_at'] = xy[calc['total'].argmax()].tolist()
    if ans['peak']:
        ans['observed_at'] = xy[total.argmax()].tolist()
        ans['shape_error'] = peak(total/ans['peak']-calc['total'].ravel()/ans['predicted_peak'])
    return ans


def reconstruct(row, x, y, width_ev=.4):
    """One initial state. Use printed real dipoles on both legs, no RIXS file amplitudes."""
    nf = row['final']
    e = np.array(row['roots'])
    inc, loss = x/HARTREE2EV, y/HARTREE2EV
    width = width_ev/HARTREE2EV
    detuning = e[None, nf+1:]-inc[:, None]-.5j*width
    total = np.zeros((len(x), len(y)))
    direct = np.zeros_like(total)
    for f, moments in enumerate(row['emit']):
        products = np.array([np.outer(a, b) for a, b in zip(moments, row['absorb'])])
        terms = products[None]/detuning[:, :, None, None]
        line = width/((e[f+1]-loss)**2+(.5*width)**2)
        total += np.outer(np.sum(abs(terms.sum(axis=1))**2, axis=(1, 2)), line)
        direct += np.outer(np.sum(abs(terms)**2, axis=(1, 2, 3)), line)
    scale = 8*np.pi/9*ALPHA**4*inc[:, None]*np.maximum(inc[:, None]-loss, 0.)**3
    return total*scale, direct*scale


def audit(name, row):
    ans = dict(case=name)
    if 'excluded' in row:
        return dict(ans, excluded=row['excluded'])
    deck = row['input']
    mf = _solve_scf(deck.split('* xyz ')[1], deck.split()[2])
    ans['scf_error'] = abs(mf.e_tot-row['scf'])
    if not mf.converged or ans['scf_error'] > 1.e-7:
        return dict(ans, excluded='unmatched SCF')
    try:
        r = calculation(row)
    except ValueError as exc:
        if 'degenerate multiplet' in str(exc):
            return dict(ans, excluded='incomplete multiplet')
        raise
    m = mf.mol.spin+1
    nf, nv = row['final'], row['intermediate']
    expected = np.arange(m*(nf+1), m*(nf+1+nv))
    if not np.array_equal(r['intermediate'], expected):
        return dict(ans, excluded='different spin-free partition')
    ans.update(roots=len(row['roots']), paths=nf*nv, nonzero=row['nonzero'],
               energy=peak(r['root_energy']-row['roots']),
               min_hole=float(min(r['core_hole'][expected])),
               max_valence=float(max(r['core_hole'][r['inelastic']])))
    # Evaluate at every ORCA pole and loss plus midpoints between poles.
    e = HARTREE2EV*np.array(row['roots'])
    v = e[nf+1:]
    x = np.sort(np.r_[v, .5*(v[1:]+v[:-1])])
    y = e[1:nf+1]
    total, direct = reconstruct(row, x, y)
    ans['reconstructed_peak'] = peak(total)
    if not ans['reconstructed_peak']:
        return dict(ans, excluded='dark to printed precision')
    value = rocis_rixs.spectrum(r, x, y, gamma_ev=.4, fwhm_ev=.4, direct='state')
    for key, ref in [('total', total), ('direct', direct)]:
        ans[key] = peak(value[key]-ref)/peak(ref)
    if 'levels' in row:
        mixed = calculation(row, soc=True)
        ans['soc_energy'] = peak(mixed['energies']-mixed['energies'][0]-row['levels'])
        ans['soc_levels'] = len(row['levels'])
        ans['soc_partition'] = np.array_equal(mixed['intermediate'], expected) and (
            len(expected) == row['soc_intermediate'])
        ans['soc_nonzero'] = row['soc_nonzero']
    return ans


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='default to all cases')
    parser.add_argument('--maps', type=Path, help='mapspc root with case/rixs and case/rixssoc')
    args = parser.parse_args()
    data = json.loads(DATA.read_text())
    for name in args.cases or data:
        row = data[name]
        if args.maps:
            record = dict(case=name)
            for ext in ('rixs', 'rixssoc'):
                record[ext] = map_check(row, args.maps/name/ext)
        else:
            record = audit(name, row)
        print(json.dumps(record, allow_nan=False), flush=True)
