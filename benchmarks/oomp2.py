"""Regularized and orbital-optimized RI-MP2 against ORCA 7.0.0.

``run`` evaluates electrolites.oomp2. ``replay`` finds the stationary point of
an incomplete orbital gradient. It reproduces the orbital-optimized energies
and dipole moments of ORCA (docs/M3_OOMP2.md).

    python -m benchmarks.oomp2
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
import scipy.linalg

from electrolites import oomp2

GEOMETRY = {'h2o': ('O 0 0 0; H .1 .75 .52; H 0 -.78 .6', 0),
            'nh2': ('N 0 0 0; H 0 .802 .614; H .1 -.803 .617', 1)}
SCS = dict(c_os=6/5, c_ss=1/3)
FIXED = {'rimp2': {}, 'rimp2fc': dict(frozen=1), 'scs': SCS, 'sos': dict(c_os=1.3, c_ss=0.),
         'kappa': dict(kappa=1.1), 'sigma': dict(sigma=.5), 'sigma2': dict(sigma2=.5)}
# weight of the D F_ov terms in the orbital gradient that reproduces ORCA
ORBITAL = {'oo': ({}, .5), 'ooscs': (SCS, .5), 'ookappa': (dict(kappa=1.45), .5),
           'oosigma': (dict(sigma=.9), .5), 'rijkoo': ({}, 0.), 'rijkoofc': (dict(frozen=1), 0.)}
CASES = {f'{mol}_{key}': dict(kw=kw, fixed=True) for mol in GEOMETRY for key, kw in FIXED.items()}
CASES.update({f'{mol}_{key}': dict(kw=kw, fixed=False, weight=w)
              for mol in GEOMETRY for key, (kw, w) in ORBITAL.items()})
PATH = Path(__file__).with_name('data')/'oomp2_orca7.json'


def reference(name):
    return _reference(name.split('_')[0], 'rijk' in name)


@lru_cache
def _reference(molecule, fit):
    atom, spin = GEOMETRY[molecule]
    mol = gto.M(atom=atom, spin=spin, basis='def2-svp', verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol)
    if fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    return mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)


def run(name):
    case, mf = CASES[name], reference(name)
    if case['fixed']:
        return dict(e_tot=float(oomp2.MP2(mf, 'def2-svp-ri', **case['kw']).run().e_tot))
    oo = oomp2.OOMP2(mf, 'def2-svp-ri', **case['kw'])
    oo.conv_tol_grad = 1e-8
    oo.run()
    if not oo.converged:
        raise RuntimeError(name)
    return dict(e_tot=float(oo.e_tot), e_ref=float(oo.e_ref),
                dipole=oo.dipole(unit='AU').tolist(), gradient=oo.gradient().tolist())


class _Incomplete(oomp2.OOMP2):
    """Scale the terms 2 F_vo D_oo - 2 D_vv F_vo of the orbital gradient. With a
    regularizer, form D and Gamma from amplitudes with one damping factor. The
    frozen core is the lowest eigenvectors of the complete occupied Fock block,
    without core-active rotations."""
    weight_df = 1.
    exchange = False

    def _evaluate(self, c, density=True):
        if self.frozen:
            occ = [x[:, :n] for x, n in zip(c, self.nocc)]
            rotated = []
            for x, v, n in zip(c, self._g(occ, occ), self.nocc):
                u = np.eye(x.shape[1])
                u[:n, :n] = np.linalg.eigh(x[:, :n].T @ (self.h1+v) @ x[:, :n])[1]
                rotated.append(x @ u)
            c = rotated
        r = super()._evaluate(c, False)
        if not density:
            return r
        # Small, explicit benchmark sums. Do not modify the library's
        # global differentiated kernels, even temporarily.
        r['p'], r['gam'], r['grad'] = [], [], []
        nf = self.frozen
        for s, (e, n, b) in enumerate(zip(r['e'], self.nocc, r['b'])):
            p, gamma = np.zeros_like(r['fock'][s]), np.zeros_like(b)
            for same, scale in [(False, self.c_os), (True, self.c_ss)]:
                u = s if same else (s+1) % len(self.nocc)
                ed, m, bd = r['e'][u], self.nocc[u], r['b'][u]
                g, h = e[n:]-e[nf:n, None], ed[m:]-ed[nf:m, None]
                d = g[:, None, :, None]+h[None, :, None, :]
                k = np.einsum('iaQ,jbQ->ijab', b, bd, optimize=True)
                w = self.reg(np, d)
                if self.reg.kind == 'kappa':
                    w = -np.expm1(-self.reg.value*d)
                t = -w*(k-k.swapaxes(2, 3) if same else k)/d
                to = tv = tg = t
                if same and self.uhf and self.reg.kind == 'kappa' and self.exchange:
                    # Diagnostic only. The order-dependent variant loses
                    # electron number, even in a one-electron molecule.
                    i, j, a, v = np.ogrid[tuple(slice(n) for n in d.shape)]
                    extra = -w*(1-w)*k.swapaxes(2, 3)/d
                    to = t+np.where(a < v, extra, 0.)
                    tg = t+np.where(a > v, extra, 0.)
                    tv = np.where(i > j, tg, np.where(i < j, -tg.swapaxes(0, 1), 0.))
                z = scale*(.5 if same else 1.)
                p[nf:n, nf:n] -= z*np.einsum('ijab,kjab->ik', to, to, optimize=True)
                p[n:, n:] += z*np.einsum('ijab,ijcb->ac', tv, tv, optimize=True)
                gamma += 2*scale*np.einsum('ijab,jbQ->iaQ', tg, bd, optimize=True)
            r['p'].append(p)
            r['gam'].append(gamma)
        gp = self._g([x @ p for x, p in zip(r['c'], r['p'])], r['c'])
        for s, (x, n, f, p) in enumerate(zip(r['c'], self.nocc, r['fock'], r['p'])):
            y = (2*self.weight_df)*(f @ p)
            y[:, :n] += 2*(f+x.T @ gp[s] @ x)[:, :n]
            yo, yv = self.ints.yz(x, x[:, nf:n], x[:, n:], r['gam'][s])
            y[:, nf:n] += yo
            y[:, n:] += yv
            r['grad'].append(y-y.T)
        return r


def replay(name, weight=None):
    """Damped steps to the zero of the incomplete gradient."""
    case = CASES[name]
    oo = _Incomplete(reference(name), 'def2-svp-ri', **case['kw'])
    oo.weight_df = case['weight'] if weight is None else weight
    solve_incomplete(oo)
    return dict(e_tot=float(oo.e_tot), e_ref=float(oo.e_ref),
                dipole=oo.dipole(unit='AU').tolist())


def solve_incomplete(oo, tol=1.e-8):
    """Iterate the benchmark equations from an independent SCF guess."""
    oo._setup()
    r = oo._evaluate(oo._c0)
    for _ in range(100):
        g = [np.zeros_like(x) for x in r['grad']]
        for x, y, n in zip(g, r['grad'], oo.nocc):
            x[n:, :n] = y[n:, :n]
        if max(abs(x).max() for x in g) < tol:
            break
        step = [-.8*x/oo._diagonal(r, s) for s, x in enumerate(g)]
        r = oo._evaluate([c @ scipy.linalg.expm(x-x.T) for c, x in zip(r['c'], step)])
    else:
        raise RuntimeError('incomplete orbital equations did not converge')
    oo._store(r)
    oo.converged = True
    return oo


def collect(folder):
    """Read completed ORCA runs, one directory per case and displacement."""
    cases = {}
    for name, case in CASES.items():
        text = (folder/name/'calc.out').read_text()
        if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
            raise ValueError(f'{name}: expected a completed ORCA 7.0.0 calculation')
        row = dict(input=(folder/name/'calc.inp').read_text(), e_tot=_energy(text))
        if not case['fixed']:
            row['e_ref'] = float(re.findall(r'Reference +Energy +(?:=|\.\.\.) +(-[\d.]+)', text)[-1])
            block = text[text.index('MP2(OO)\n'):]
            row['dipole'] = [float(x) for x in re.search(
                r'Total Dipole Moment +:(.*)', block)[1].split()]
            grad = folder/name/'calc.engrad'
            if grad.exists():
                rows = [x for x in grad.read_text().splitlines() if not x.startswith('#')]
                row['gradient'] = np.reshape([float(x) for x in rows[2:11]], (3, 3)).tolist()
            for key in ('y', 'f'):
                shifted = sorted(folder.glob(f'{name}_{key}[-0]*/calc.out'))
                if shifted:
                    row[key] = {p.parent.name.rsplit(key, 1)[1]: _energy(p.read_text())
                                for p in shifted}
        cases[name] = row
    # same-spin kappa energies of UHF: closed-shell water and triplet H2
    checks = {k: dict(input=(folder/k/'calc.inp').read_text(),
                      e_tot=_energy((folder/k/'calc.out').read_text()))
              for k in ('h2o_uhfkappa', 'h2triplet_kappa')}
    return dict(program='ORCA 7.0.0', cases=cases, checks=checks)


def _energy(text):
    return float(re.findall(r'FINAL SINGLE POINT ENERGY +(-[\d.]+)', text)[-1])


def derivative(values, step):
    """Central difference extrapolated from steps ``step`` and ``step/2``."""
    d = [(values[str(h)]-values[str(-h)])/(2*h) for h in (step, step/2)]
    return (4*d[1]-d[0])/3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path, help='read ORCA outputs and write the data file')
    args = parser.parse_args()
    if args.collect:
        PATH.write_text(json.dumps(collect(args.collect), indent=1)+'\n')
    data = json.loads(PATH.read_text())['cases']
    bohr = 0.529177210903
    for name, case in CASES.items():
        ref, got = data[name], run(name)
        row = dict(case=name, e_tot=got['e_tot'], minus_orca=got['e_tot']-ref['e_tot'])
        if not case['fixed']:
            same = replay(name)
            row.update(replay_minus_orca=same['e_tot']-ref['e_tot'],
                       replay_e_ref_minus_orca=same['e_ref']-ref['e_ref'],
                       dipole_z=[got['dipole'][2], ref['dipole'][2], same['dipole'][2]])
        if 'gradient' in ref:
            row['gradient_max_difference'] = float(
                abs(np.subtract(got['gradient'], ref['gradient'])).max())
        if 'f' in ref:
            row['dipole_z_orca_field'] = -derivative(ref['f'], .002)
            row['gradient_1y'] = [got['gradient'][1][1], ref['gradient'][1][1],
                                  derivative(ref['y'], .004)*bohr]
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
