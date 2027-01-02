"""Cartesian London expansion at fixed and self-consistent HF densities."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from scipy.linalg import eigh

from electrolites import magnetizability as mag, nmr
from .hf1e_magnetic import TRIANGLE
from .mp2_london_magnetizability import differentiate, london
from .ump2_ri_shielding import NH2, orbitals

WATER = 'O 0 0 0; H 0 -1.43 1.11; H .19 1.43 1.11'


def energies(mf):
    core = mf.mol.nelectron == 1
    ref = mf if mf.mo_occ.ndim == 2 else mf.to_uhf()
    dm0 = ref.make_rdm1()
    weighted = (ref.mo_coeff*(ref.mo_occ*ref.mo_energy)[:, None]) @ ref.mo_coeff.transpose(0, 2, 1)

    def evaluate(mf, h, overlap, j, k, g, frozen):
        def electronic(d):
            if core:
                return np.trace(h @ d.sum(0)).real
            coulomb = np.einsum('pqrs,sr->pq', j, d.sum(0))
            exchange = np.einsum('pqrs,tqr->tps', k, d)
            return np.einsum('sij,sji->', h+.5*(coulomb-exchange), d).real

        if core:
            optimum = eigh(h, overlap, eigvals_only=True)[0]
        else:
            optimum = electronic(orbitals(ref, h, overlap, j, k)[0])
        # The stationary Lagrangian has the energy-weighted overlap term.
        bare = electronic(dm0)-np.einsum('ij,ji->', weighted.sum(0), overlap).real
        return np.array([optimum+mf.energy_nuc(), bare])
    return london(mf, mf.with_df.auxbasis, 0, evaluate=evaluate)


def check(only=False, *, label='nh2', step=.003, gpu=False):
    if label == 'h3':
        m = gto.M(atom=TRIANGLE, basis='6-31g*', charge=2, spin=1, verbose=0)
    else:
        m = gto.M(atom=NH2 if label == 'nh2' else WATER, basis='sto-3g', unit='bohr',
                  spin=int(label == 'nh2'), verbose=0)
    mf = (scf.UHF if m.spin else scf.RHF)(m).density_fit(auxbasis='weigend', only_dfj=only)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    zero, v, values = differentiate(energies(mf), step)
    if gpu:
        from electrolites import fastdfj  # noqa: F401

        mf = mf.to_gpu()
    a = mag.magnetizability(mf)
    b = mag.spin_rotation(mf)
    c = mag.rotational_g(mf)
    shield = nmr.shielding(mf)['total']
    out = dict(only_dfj=only, label=label, step=step, gpu=gpu, zero=float(abs(zero[0]-mf.e_tot)),
               shielding=float(abs(shield.transpose(0, 2, 1)-b['shielding']).max()),
               rotational=float(abs(c['magnetizability']-a['total']).max()))
    for key, y in zip(('total', 'explicit', 'response'), (*values, values[0]-values[1])):
        out[key] = float(abs(np.einsum('vi,ij,vj->v', v, a[key], v)-y).max())
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--only', action='store_true')
    cli.add_argument('--label', choices=('water', 'nh2', 'h3'), default='nh2')
    cli.add_argument('--step', type=float, default=.003)
    cli.add_argument('--gpu', action='store_true')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
