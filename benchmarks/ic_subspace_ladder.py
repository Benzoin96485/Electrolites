"""Independent truncations for the H3+ two-mode IC control."""
import argparse
import json

import numpy as np
from pyscf.data import nist
from scipy import sparse
from scipy.sparse.linalg import eigsh

from .excited_ic import KT, WN
from .ic_subspace import OPTIONS, groups, solve
from electrolites import nonradiative as nr


def _block(r, name, n):
    """Two-mode Hamiltonian and lowering operators in a sparse product basis."""
    a = sparse.diags(np.sqrt(np.arange(1, n)/2), 1)
    modes = [sparse.kron(a, sparse.eye(n)), sparse.kron(sparse.eye(n), a)]
    energies = r[name+'_energies']
    h = sparse.kron(sparse.diags(energies), sparse.eye(n*n))
    for j, op in enumerate(modes):
        h += sparse.kron(r[name+'_slopes'][:, :, j], op+op.T)
        h += sparse.kron(sparse.eye(len(energies)), 2*r['frequency'][j]*(op.T @ op))
    return h.tocsr(), modes


def _spectrum(h, energy, vector, steps):
    """Evaluate the Lorentzian resolvent by Lanczos and convolve with a Gaussian."""
    length = np.linalg.norm(vector)
    if length == 0:
        return np.zeros(len(steps))
    q = vector/length
    old = np.zeros_like(q)
    diag, off = np.zeros(max(steps)), np.zeros(max(steps))
    for j in range(len(diag)):
        v = h @ q-off[j-1]*old
        diag[j] = v @ q
        v -= diag[j]*q
        off[j] = np.linalg.norm(v)
        if off[j] == 0:
            break
        old, q = q, v/off[j]
    x, w = np.polynomial.hermite.hermgauss(64)
    z = energy+np.sqrt(2)*OPTIONS['sigma']*x+1j*OPTIONS['gamma']
    out = []
    for n in steps:
        g = 0.
        for j in reversed(range(n)):
            g = 1/(z-diag[j]-off[j]**2*g)
        out.append(-length**2*(w @ g.imag)/np.pi**1.5)
    return np.array(out)


def ladder(name, initial, final, steps=(2048, 4096)):
    """Separate the final-state cutoff from the initial thermal population."""
    if final <= initial:
        raise ValueError('allow at least one extra quantum on the final ladder')
    r = nr.ic_subspace_from_td(solve(name), *groups(name), **OPTIONS)
    hi, _ = _block(r, 'initial', initial)
    hf, modes = _block(r, 'final', final)
    v0 = np.random.default_rng(701).normal(size=hi.shape[0])
    ei, ui = eigsh(hi, k=96, which='SA', v0=v0)
    weights = np.exp(-(ei-ei.min())/(KT*OPTIONS['temperature']))
    weights /= weights.sum()
    if weights[-1] > 1e-14:
        raise RuntimeError('increase the initial eigenpair count')
    # Embed before applying momentum to keep transitions out of the top level.
    embed = sparse.eye(final, initial)
    pad = sparse.kron(embed, embed)
    op = sum(sparse.kron(r['nac'][:, :, j]*np.sqrt(WN*r['frequency'][j]),
                         (a-a.T) @ pad) for j, a in enumerate(modes)).tocsr()
    rates = np.zeros(len(steps))
    active = np.flatnonzero(weights > 1e-13)
    for i in active:
        rates += weights[i]*_spectrum(hf, ei[i], op @ ui[:, i], steps)
    rates *= 4*np.pi**2*nist.LIGHT_SPEED_SI*100
    return dict(case=name, initial=initial, final=final, active=len(active), steps=steps,
                rates=rates.tolist(), last_weight=float(weights[-1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['h3-s', 'h3-split', 'h3-t'])
    parser.add_argument('initial', type=int)
    parser.add_argument('final', type=int)
    args = parser.parse_args()
    print(json.dumps(ladder(args.case, args.initial, args.final), allow_nan=False))
