"""The ORCA 7.0.0 S-1 DFT/ROCIS matrix and its iterations, see docs/ORCA7_DISCREPANCIES.md.

ORCA keeps the whole space of a small window and rotates it to the Ritz
vectors in every iteration. Its matrix is not symmetric and one triangle
of it is diagonalized. The energies then move, or settle on the
eigenvalues of that matrix, while the residual stays finite. The model
below has no adjustable parameter.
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
    """Our published-weight matrix, the ORCA matrix and the ORCA starting matrix.

    ORCA takes the third component of the closed-to-virtual spin
    function with the wrong sign, and one open-shell sum twice.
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
    r = rocis.matrices(mf, spin_change=-1, lower_space='contracted', lower_exchange='published',
                       **opts)
    s, n = len(opened), last+1
    c = mf.mo_coeff[:, :n]
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n)
    x = np.einsum('ptqt->pq', g[:, opened][:, :, :, opened])
    keep = [m for m, label in enumerate(r['labels']) if label[2] >= first]
    labels = [r['labels'][m] for m in keep]
    ours = r['hamiltonian'][np.ix_(keep, keep)]
    c3 = opts['dftcis'][2]
    orca, start = ours.copy(), ours.copy()
    flip = 1-4/(s*(s+1))
    for m, (k, i, a) in enumerate(labels):
        for col, (q, j, b) in enumerate(labels):
            if m == col:
                continue
            if k == q == 'ia':
                orca[m, col] -= c3*8*(s-1)/(s**2*(s+1))*((i == j)*x[a, b]+(a == b)*x[i, j])
                start[m, col] = orca[m, col]
            elif k == q and i == j:
                orca[m, col] += c3*(g[a, a, a, b]-g[b, b, a, b])/(s*(s-1))
            elif k == 'is' and q == 'ia':
                # The exact element is sqrt((s+1)/s) times the beta Fock element less (ij|ab).
                direct = c3*((s+1)/s)**.5*g[i, j, a, b]
                fock = ours[m, col]+direct
                orca[m, col] = (1-2/s)*fock-flip*direct
                orca[col, m] = (1-2/s)*(fock-direct)
                start[m, col] = start[col, m] = orca[m, col]
    return ours, orca, start


def ritz(matrix, vectors, steps):
    """Eigenvalues of the lower triangle and squared residuals, rotating the full space."""
    v, out = vectors, []
    for _ in range(steps):
        e, u = np.linalg.eigh(v.T @ matrix @ v, UPLO='L')
        v = v @ u
        out.append(np.r_[e, ((matrix @ v-v*e)**2).sum(axis=0).max()])
    return np.array(out)


def compare(mf, row, steps=10):
    """Largest differences of the ORCA iterations from the model, after aligning the trace.

    ours is the largest gap error of our symmetric matrix at the last iteration.
    """
    ours, orca, start = model(mf, row)
    e, res = np.array(row['energies']), np.array(row['residuals'])
    n = min(steps, len(res))
    trial = ritz(orca, np.linalg.eigh(start)[1], n)
    shift = (e[0].sum()-np.trace(orca))/len(orca)
    return dict(dimension=len(orca), residual=float(res[-1]),
                ours=float(abs(np.diff(np.linalg.eigvalsh(ours))-np.diff(e[-1])).max()),
                energy_error=float(abs(trial[:, :-1]+shift-e[:n]).max()),
                residual_error=float(abs(trial[:, -1]-res[:n]).max()))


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
