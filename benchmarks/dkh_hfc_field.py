"""Cross-check DKH SOC and nuclear orbital response by complex GHF/GKS fields."""
import json

import numpy as np
from pyscf import dft, gto, scf

from electrolites import dkh_hfc, efg_hfc
from electrolites.scalar_rel import scalar_relativistic

NH2 = 'N 0 0 0; H .1 .8 .62; H -.05 -.83 .55'
CH2 = 'C 0 0 0; H .1 .95 .32; H -.05 -1.0 .35'
CASES = [('dkh1', 'hf', 1), ('dkh2', 'hf', 1), ('dkh2', 'hf', 2),
         ('dkh2', 'pbe', 1), ('dkh2', 'pbe0', 2), ('dkh2', 'camb3lyp', 2)]


def solve(method, xc, spin, basis='6-31g'):
    mol = gto.M(atom=NH2 if spin == 1 else CH2, basis=basis, spin=spin, verbose=0)
    mf = scf.UHF(mol) if xc == 'hf' else dft.UKS(mol, xc=xc)
    if xc != 'hf':
        mf.grids.level = 1
        mf.small_rho_cutoff = 0.
    mf = scalar_relativistic(mf, method).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('scalar SCF did not converge')
    return mf


def perturbed(mf, field, spin):
    """Solve a two-component problem without the orbital-response kernel."""
    mol, n = mf.mol, mf.mol.nao
    other = scf.GHF(mol)
    if hasattr(mf, 'xc'):
        other = dft.GKS(mol, xc=mf.xc)
        other.grids, other.collinear, other.small_rho_cutoff = mf.grids, 'col', 0.
    h = np.kron(np.eye(2), mf.get_hcore())
    h = h + np.kron(np.diag([1., -1.]) if spin else np.eye(2), field)
    other.get_hcore = lambda *args: h
    dm = np.zeros((2*n, 2*n), dtype=complex)
    dm[:n, :n], dm[n:, n:] = mf.make_rdm1()
    other.conv_tol, other.conv_tol_grad = 1.e-13, 1.e-9
    other.max_cycle = 150
    other.kernel(dm)
    if not other.converged:
        raise RuntimeError('complex SCF did not converge')
    d = other.make_rdm1()
    if max(abs(d[:n, n:]).max(), abs(d[n:, :n]).max()) > 1.e-7:
        raise RuntimeError('departed from the collinear spin sector')
    if spin:
        return d[:n, :n]+d[n:, n:]
    return d[:n, :n]-d[n:, n:]


def check(method, xc, spin, *, basis='6-31g', axes=False):
    """Compute the full tensor or a row combination in each field order."""
    mf = solve(method, xc, spin, basis)
    a = dkh_hfc.analyze(mf, [0], conv_tol=1.e-12)
    b = dkh_hfc.analyze(mf, [0], response='nucorb', conv_tol=1.e-12)
    op = dkh_hfc.operators(mf.with_x2c, 0)
    z, j = op['soc'], op['noc']
    unit = efg_hfc._hyperfine_site(mf.mol, 0, None)[2]
    directions = np.eye(3) if axes else np.array([[.53, -.31, .74]])
    result = dict(method=method, xc=xc, spin=spin, basis=basis,
                  reciprocity=float(abs(a['A_orb']-b['A_orb']).max()),
                  orbital=float(abs(a['A_orb']).max()), count=8*len(directions))
    for label, first, last, target in (
            ('soc', z, j, a['A_orb'][0]), ('nucorb', j, z, a['A_orb'][0].T)):
        fields = np.einsum('da,aij->dij', directions, first)
        # Keep the orbital perturbations similar in size for the two routes.
        step = .002/abs(fields).max()
        rows = []
        for h in (step, step/2):
            estimates = []
            for f in fields:
                plus, minus = (perturbed(mf, sign*h*f, label == 'soc') for sign in (1., -1.))
                d = (plus-minus)/(2*h)
                estimates.append(unit*np.einsum('bij,ji->b', last, d).real)
            rows.append(np.array(estimates))
        rows.append((4*rows[-1]-rows[0])/3)
        result[label] = [float(abs(r-directions @ target).max()) for r in rows]
    return result


if __name__ == '__main__':
    for case in CASES:
        print(json.dumps(check(*case, axes=True)))
