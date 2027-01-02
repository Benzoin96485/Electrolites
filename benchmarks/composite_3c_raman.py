"""Static 3c Raman checks with displaced polarizabilities and field perturbation theory."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.composite_3c_hessian import CASES as KS, MOLECULES, solve as solve_ks
from electrolites import composite_3c_raman as raman, multipole
from electrolites._equilibrium_hessian import _overlap
from electrolites.composite_3c import composite

DATA = Path(__file__).with_name('data')/'composite_3c_raman.json'
CASES = dict(KS, water_hf=('water', 'HF-3c', False), nh2_hf=('nh2', 'HF-3c', False),
             agh_hf=('agh', 'HF-3c', False))
DEFAULT = ['water_hf', 'nh2_hf', 'agh_hf', 'water_b3lyp', 'nh2_pbeh',
           'water_hse', 'water_hse_df', 'nh2_hse_df', 'agh_pbeh_df', 'csf_hse']


def solve(key, *, gpu=False, coords=None, dm=None, level=1, auxbasis=None):
    name, method, fit = CASES[key]
    if method != 'HF-3c':
        return solve_ks(name, method, fit, coords=coords, dm=dm, gpu=gpu, level=level,
                        auxbasis=auxbasis)
    atom, spin = MOLECULES[name]
    mol = gto.M(atom=atom, basis={'default': [[0, [1., 1.]]]}, spin=spin, verbose=0)
    if coords is not None:
        mol.set_geom_(coords, unit='Bohr')
    mf = composite(mol, method, gpu=gpu)
    mf.conv_tol, mf.conv_tol_grad = (1.e-12, 2.e-8) if gpu else (1.e-12, 1.e-9)
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'{key} SCF failed')
    return mf


def measure(key, *, gpu=False, level=1, step=.005):
    mf = solve(key, gpu=gpu, level=level)
    result = mf.raman_response()
    coeff = np.random.default_rng(43).normal(size=(mf.mol.natm, 3))
    coeff /= np.linalg.norm(coeff)
    # A second static beta by the 2n+1 energy rule. Only the first-order
    # orbital response enters this independent contraction.
    obj, xp, field, _ = raman._field(mf, 1.e-10, 80)
    kind = multipole._cubic_kind(obj, 2048)
    beta = -multipole._third(obj, field, kind, xp, 2048)
    xyz = mf.mol.atom_coords()
    dm = mf.make_rdm1()
    slopes = {}
    overlap = 1.
    for m in (4, 2, 1, -1, -2, -4):
        other = solve(key, coords=xyz+coeff*m*step/2, dm=dm, gpu=gpu, level=level)
        overlap = min(overlap, _overlap(mf, other))
        slopes[str(m)] = raman.polarizability(other).tolist()
    return dict(energy=float(mf.e_tot), level=level, step=step, overlap=overlap,
                direction=coeff.tolist(), displaced=slopes, beta_independent=beta.tolist(),
                **{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()})


def errors(row):
    exact = np.einsum('ax,axij->ij', row['direction'], row['derivative'])
    a = {int(k): np.asarray(v) for k, v in row['displaced'].items()}
    out = {}
    for n in (2, 1):
        v = (8*(a[n]-a[-n])-(a[2*n]-a[-2*n]))/(6*n*row['step'])
        out['large' if n == 2 else 'small'] = float(abs(v-exact).max())
    out['beta'] = float(abs(np.subtract(row['beta_independent'], row['hyperpolarizability'])).max())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path)
    mode.add_argument('--collect', type=Path)
    p.add_argument('--cases', nargs='+', choices=CASES, default=DEFAULT)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--gpu', action='store_true')
    opts = p.parse_args()
    if opts.run:
        opts.run.mkdir(parents=True, exist_ok=True)
        for key in opts.cases:
            record = measure(key, gpu=opts.gpu)
            print(key, record['backend'], errors(record), flush=True)
            path = opts.run/f"{key}_{record['backend']}.json"
            path.write_text(json.dumps(record, allow_nan=False)+'\n')
    elif opts.collect:
        rows = {path.stem: json.loads(path.read_text()) for path in sorted(opts.collect.glob('*.json'))}
        opts.data.write_text(json.dumps(rows, allow_nan=False, separators=(',', ':'))
                             .replace('},"', '},\n"')+'\n')
    else:
        for name, row in json.loads(opts.data.read_text()).items():
            print(name, errors(row))


if __name__ == '__main__':
    main()
