"""Test a model of the ORCA 7.0.0 S-1 DFT/ROCIS matrix on small windows, see docs/ORCA7_DISCREPANCIES.md.

ORCA keeps the whole space and rotates it to the Ritz vectors in every
iteration. For a nonsymmetric matrix of which one triangle is diagonalized
the energies then move, or settle on the eigenvalues of that matrix,
while the residual stays finite.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name('data') / 'rocis_lower_virtual_orca7.json'


def read(root):
    """Inputs, energies of every iteration and printed residuals of the S-1 block."""
    rows = {}
    for deck in sorted(Path(root).glob('*/calc.inp')):
        out = deck.with_name('calc.out').read_text().split('LOWER MULTIPLICITY CI')
        if len(out) != 2 or 'ORCA TERMINATED NORMALLY' not in out[1]:
            raise ValueError(f'incomplete calculation: {deck.parent.name}')
        n = int(re.search(r'Dimension of the eigenvalue problem\s+\.\.\.\s+(\d+)', out[1])[1])
        e = [float(x) for x in re.findall(r'E\[ *\d+\] =\s*(-?[\d.]+)', out[1])]
        res = [float(x) for x in re.findall(r'residual norm\s*:\s*([\d.]+)', out[1])]
        rows[deck.parent.name] = dict(input=deck.read_text(), residuals=res,
                                      energies=np.reshape(e, (-1, n)).tolist())
    return rows


def model(mf, row):
    """Our matrix, plus the two terms that turn it into the ORCA one.

    symmetric reverses the sign of a spin coupling of closed-to-virtual states.
    nonsymmetric counts an open-shell sum twice in one direction.
    """
    from pyscf import ao2mo
    from electrolites import rocis
    from .rocis_dft_orca import options
    opts = options(row['input'], len(mf.mo_occ))
    opts.pop('classes')
    occ = np.asarray(mf.mo_occ)
    opened = np.flatnonzero(occ == 1)
    # ORCA also accepts windows without open acceptors, a block of our matrix.
    lo, hi, first, last = opts['orbwin']
    opts['orbwin'] = lo, hi, min(first, int(opened[0])), last
    r = rocis.matrices(mf, spin_change=-1, lower_space='contracted', **opts)
    s, n = len(opened), last+1
    c = mf.mo_coeff[:, :n]
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n)
    x = np.einsum('ptqt->pq', g[:, opened][:, :, :, opened])
    keep = [m for m, label in enumerate(r['labels']) if label[2] >= first]
    labels = [r['labels'][m] for m in keep]
    symmetric, nonsymmetric = np.zeros((2, len(keep), len(keep)))
    for row_, (k, i, a) in enumerate(labels):
        for col, (q, j, b) in enumerate(labels):
            if row_ == col or k != q:
                continue
            if k == 'ia':
                symmetric[row_, col] = -8*(s-1)/(s**2*(s+1))*((i == j)*x[a, b]+(a == b)*x[i, j])
            elif i == j:
                nonsymmetric[row_, col] = (g[a, a, a, b]-g[b, b, a, b])/(s*(s-1))
    c3 = opts['dftcis'][2]
    return r['hamiltonian'][np.ix_(keep, keep)], c3*symmetric, c3*nonsymmetric


def ritz(matrix, start, steps):
    """Eigenvalues of the lower triangle and squared residuals, rotating the full space."""
    v, out = start, []
    for _ in range(steps):
        e, u = np.linalg.eigh(v.T @ matrix @ v, UPLO='L')
        v = v @ u
        out.append(np.r_[e, ((matrix @ v-v*e)**2).sum(axis=0).max()])
    return np.array(out)


def fit(matrix, energies, steps=7, tries=30, seed=1):
    """Fit only the unprinted starting rotation, with the trace taken from ORCA."""
    from scipy.linalg import expm
    from scipy.optimize import least_squares
    e = np.asarray(energies)
    n, steps = len(matrix), min(steps, len(e))
    upper = np.triu_indices(n, 1)
    m = matrix+np.eye(n)*(e[0].sum()-np.trace(matrix))/n

    def start(x):
        k = np.zeros((n, n))
        k[upper] = x
        return expm(k-k.T)

    rng, best = np.random.default_rng(seed), None
    for _ in range(tries):
        out = least_squares(lambda x: np.ravel(ritz(m, start(x), steps)[:, :n]-e[:steps]),
                            1.2*rng.normal(size=len(upper[0])), xtol=1.e-14, ftol=1.e-14,
                            gtol=1.e-14, max_nfev=150)
        best = out if best is None or out.cost < best.cost else best
        if best.cost < 1.e-9:
            break
    return ritz(m, start(best.x), len(e))


def compare(mf, row):
    h, symmetric, nonsymmetric = model(mf, row)
    e = np.array(row['energies'])
    out = dict(dimension=len(h))
    if row['residuals'][-1] < 1.e-8:
        gaps = np.diff(e[-1])
        for name, m in (('ours', h), ('model', h+symmetric)):
            out[name] = float(abs(np.diff(np.linalg.eigvalsh(m))-gaps).max())
        return out
    trial = fit(h+symmetric+nonsymmetric, e)
    n = min(10, len(row['residuals']))
    out.update(spread=float(np.ptp(e, axis=0).max()), model=float(abs(trial[:n, :-1]-e[:n]).max()),
               residual=float(abs(trial[:n, -1]-row['residuals'][:n]).max()))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--read')
    args = parser.parse_args()
    if args.read:
        print(json.dumps(read(args.read), indent=1))
    else:
        from .rocis_lower_open import roks_mf
        for key, item in json.loads(DATA.read_text()).items():
            print(key, json.dumps(compare(roks_mf(item), item)), flush=True)
