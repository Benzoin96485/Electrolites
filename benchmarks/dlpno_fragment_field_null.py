"""Does removing an initially unoccupied beta PNO change coupled MP2?

A direct three-electron control. All orbitals, integrals, projectors and
linear systems are rebuilt independently of the local MP2 implementation.
"""
import argparse
import json

import numpy as np
from pyscf import df, scf

from benchmarks.dlpno_fragment_field import perturbation
from benchmarks.dlpno_fragment_field_orca import system


def boys_pair(mol, occ):
    """Solve the two-orbital Boys maximum by a 2x2 symmetric eigenproblem."""
    dip = np.einsum('xmn,mi,nj->xij', mol.intor('int1e_r', comp=3), occ, occ)
    # Under rotation the difference of the two centers equals
    # coords @ [cos(2*theta), sin(2*theta)]. Their sum is invariant.
    coords = np.column_stack((dip[:, 0, 0]-dip[:, 1, 1], 2*dip[:, 0, 1]))
    vec = np.linalg.eigh(coords.T @ coords)[1][:, -1]
    theta = np.arctan2(vec[1], vec[0])/2
    c, s = np.cos(theta), np.sin(theta)
    return occ @ np.array([[c, -s], [s, c]])


def semicanon(coeff, fock, n):
    x, a = coeff[:, :n], coeff[:, n:]
    eo, u = np.linalg.eigh(x.T @ fock @ x)
    ev, v = np.linalg.eigh(a.T @ fock @ a)
    x, a = x @ u, a @ v
    return x, a, ev, np.sum((x.T @ fock @ a)**2/(eo[:, None]-ev))


def opposite(k, fa, fb, ea, eb, bases):
    """Solve the two coupled AB residuals, one system per virtual alpha."""
    a, b = bases
    matrix = np.block([[a.T @ ((eb-fb-fa[0, 0])[:, None]*a), -fa[0, 1]*a.T @ b],
                       [-fa[1, 0]*b.T @ a, b.T @ ((eb-fb-fa[1, 1])[:, None]*b)]])
    source = np.hstack([k[0] @ a, k[1] @ b])
    amps = np.linalg.solve(matrix+ea[:, None, None]*np.eye(len(matrix)), -source[..., None])
    return np.sum(source*amps[..., 0])


def point(kind, field=0., geometry='full', check_backend=None):
    if kind not in ('rohf', 'uhf'):
        raise ValueError('This control requires a three-electron doublet')
    mol, opts = system(kind, 'mp2', geometry)
    v, nuc, axis = perturbation(mol, 'electric')
    mf = (scf.ROHF if kind == 'rohf' else scf.UHF)(mol)
    h = mf.get_hcore()+v*field
    mf.get_hcore = lambda *args: h
    mf.run(conv_tol=2.e-14, conv_tol_grad=1.e-10, max_cycle=240)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    f = h+mf.get_veff()
    c = (mf.mo_coeff,)*2 if kind == 'rohf' else mf.mo_coeff
    x, a, ea, sa = semicanon(c[0], f[0], 2)
    y, b, eb, sb = semicanon(c[1], f[1], 1)
    x = boys_pair(mol, x)
    fa, fb = x.T @ f[0] @ x, (y.T @ f[1] @ y).item()

    aux = df.addons.make_auxmol(mol, opts['auxbasis'])
    metric = aux.intor('int2c2e')
    ao = df.incore.aux_e2(mol, aux, aosym='s1')

    def ov(occupied, virtual):
        return np.einsum('uvP,ui,va->iaP', ao, occupied, virtual, optimize=True)

    aa, bb = ov(x, a), ov(y, b)[0]
    # There is only one AA pair and no BB pair. The trace of fa is
    # invariant and AA has no coupling to any other occupied pair.
    ks = aa[0] @ np.linalg.solve(metric, aa[1].T)
    same = -np.sum(ks*(ks-ks.T)/(ea[:, None]+ea-fa.trace()))
    k = aa @ np.linalg.solve(metric, bb.T)
    denom = ea[None, :, None]+eb-fb-np.diag(fa)[:, None, None]
    initial = -k/denom
    _, sigma, vh = np.linalg.svd(initial, full_matrices=True)
    if len(eb) != len(ea)+1 or np.min(sigma)**2 <= 1.e-14:
        raise RuntimeError('Expected only one removed direction per AB pair')
    complete = [np.eye(len(eb))]*2
    thin = [v[:-1].T for v in vh]
    zero = np.diag(np.diag(fa))
    full = opposite(k, fa, fb, ea, eb, complete)
    projected = opposite(k, fa, fb, ea, eb, thin)
    uncoupled = opposite(k, zero, fb, ea, eb, thin)
    offset = mf.e_tot+nuc*field+sa+sb+same
    result = dict(full=offset+full, projected=offset+projected, loss=projected-full,
                  uncoupled_error=uncoupled-np.sum(k*initial), aa=same, singles=sa+sb,
                  smallest_retained=np.min(sigma)**2, coupling=abs(fa[0, 1]))
    if check_backend:
        if kind != 'uhf' or field:
            raise ValueError('The separate unrestricted driver is compared at zero field')
        # Independent implementation of spin-specific PNOs, not the
        # common-orbital fragment MP2 solver.
        from electrolites.dlpno_ump2 import DLPNO_UMP2, exact_options
        result['ump2'] = {}
        for key, cut in [('projected', 1.e-14), ('full', 0.)]:
            opt = dict(exact_options(), T_CUT_PNO=cut, E_CONVERGENCE=1.e-13, R_CONVERGENCE=1.e-12)
            driver = DLPNO_UMP2(mf, backend=check_backend, frozen_core=False,
                                auxbasis=opts['auxbasis'], **opt)
            energy = driver.kernel()
            result['ump2'][key] = dict(energy=energy, dipole=driver.dipole() @ axis,
                                       error=energy-result[key])
    return result


def check(kind, geometry='full', backend=None):
    zero = point(kind, geometry=geometry, check_backend=backend)
    report = dict(kind=kind, geometry=geometry, **zero)
    dipoles = {k: [] for k in ('full', 'projected', 'loss')}
    for h in (4.e-4, 2.e-4, 1.e-4):
        minus, plus = (point(kind, sign*h, geometry) for sign in (-1, 1))
        for k, series in dipoles.items():
            series.append((minus[k]-plus[k])/(2*h))
    report['differences'] = dipoles
    report['dipoles'] = {k: (4*b-a)/3 for k, (a, b, _) in dipoles.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ump2-backend', choices=('cpu', 'gpu'))
    args = parser.parse_args()
    rows = [check(kind, geometry, args.ump2_backend if kind == 'uhf' else None)
            for kind in ('rohf', 'uhf') for geometry in ('full', 'tilted')]
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
