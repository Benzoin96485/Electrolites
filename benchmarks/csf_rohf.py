"""Compare CSF-ROHF with stored ORCA 7.0.0 energies, couplings and gradients.

    python benchmarks/csf_rohf.py

The occupied ORCA orbitals (PySCF AO order) are the start, so both programs
describe the same stationary point.  The script does not need ORCA.
"""
import json
from pathlib import Path

import numpy as np

from pyscf import gto, scf
from pyscf.grad import rhf as rhf_grad

from electrolites import csf_rohf as cr

DATA = json.loads((Path(__file__).parent/'data/csf_rohf_orca7.json').read_text())


def complete(mf, occupied):
    """Orthonormal orbitals with the given occupied ones first."""
    s = mf.get_ovlp()

    def orthonormal(c):
        w, u = np.linalg.eigh(c.T @ s @ c)
        return c @ (u/np.sqrt(w)) @ u.T
    c = orthonormal(np.asarray(occupied).T)
    v = mf.eig(mf.get_hcore()+1.e4*s @ c @ c.T @ s, s)[1][:, :len(s)-c.shape[1]]
    return np.hstack([c, orthonormal(v-c @ (c.T @ s @ v))])


def dropped_term(mf, c, r):
    """Overlap term of the elements of F_I between orbitals of one shell.

    Subtracting it from the gradient gives an energy-weighted density made of
    orbital energies only.
    """
    f = cr._operators(mf, dict(r, mo_coeff=c))[-1]
    w = np.zeros_like(f[0])
    for k, p in enumerate(r['shells'][:len(f)]):
        x = c[:, p].T @ f[k] @ c[:, p]
        w += c[:, p] @ (x-np.diag(x.diagonal())) @ c[:, p].T
    s1 = rhf_grad.Gradients(mf).get_ovlp(mf.mol)
    return np.array([-2*np.einsum('xpq,pq->x', s1[:, i:j], w[i:j])
                     for i, j in mf.mol.aoslice_by_atom()[:, 2:]])


def main():
    print('Energies in Eh, gradients in Eh/Bohr (largest element). dg(diag): without the '
          'elements of F_I\nbetween orbitals of one shell.')
    print(f"{'molecule':34} {'CSF':13} RI  dB      E(ORCA)            dE  Hessian  dgrad  dg(diag)")
    for x in DATA['cases']:
        mol = gto.M(atom=x['atom'], charge=x['charge'], spin=x['spin'], basis=DATA['basis'],
                    verbose=0)
        mf = scf.ROHF(mol)
        if x['ri']:
            mf = mf.density_fit(auxbasis=DATA['auxbasis'])
        c = complete(mf, x['occupied'])
        r = cr.scf(mf, x['csf'], mo_coeff=c, conv_tol_grad=1.e-7)
        low = cr.stability(mf, r)['eigenvalues'][0]
        db = abs(np.array(x['beta'])-cr.coupling(x['csf'])[1][1]/4).max()
        line = (f"{x['atom']:34} {x['csf']:13} {'yes' if x['ri'] else 'no':3} {db:.0e}"
                f" {x['energy']:16.9f} {r['e_tot']-x['energy']:8.1e} {low:8.4f}")
        g = cr.gradient(mf, r)
        if x['gradient'] is not None:
            diff = np.array(x['gradient'])-g
            line += f" {abs(diff).max():.0e}  {abs(diff-dropped_term(mf, c, r)).max():.0e}"
        print(line)
        if 'numerical_gradient' in x:
            print(f"{'':10} ORCA numerical gradient: {abs(np.array(x['numerical_gradient'])-g).max():.0e}")
        for d in x.get('displaced', []):
            slope = (d['energies'][0]-d['energies'][1])/(2*d['step'])
            print(f"{'':10} ORCA difference, atom {d['atom']} axis {d['axis']} step {d['step']}: "
                  f"{slope:.6f}  here {g[d['atom'], d['axis']]:.6f}"
                  f"  ORCA analytic {x['gradient'][d['atom']][d['axis']]:.6f}")


if __name__ == '__main__':
    main()
