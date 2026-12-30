"""Independent transported Jacobians and split energies of RHF EOM-CCSD(2)."""
import argparse

import numpy as np
from numpy.testing import assert_allclose
from pyscf import lib, scf

from .eom_ccsd2_grad import FIELD, direction, displaced, perturbation
from .eom_ccsd2_h4 import AUX, SECTORS, reference
from .eom_degenerate import geometry
from .eom_degenerate_matrix import _rotations, _transport
from electrolites import eom_ccsd2_degenerate as deg

CASES = {'nh3': {s: (1, 2) for s in SECTORS},
         'ch4': {s: (0, 1, 2) for s in SECTORS}}


def mix(n):
    s = np.eye(n)
    s[:2, :2] = [[1.7, .63], [-.19, 1.]]
    if n > 2:
        s[1, 2], s[2, 0] = .32, -.27
    return s


def solve(name, fitted, backend, sectors=None):
    mol = geometry(name)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    options = dict(frozen=1, backend=backend, density_fit=fitted,
                   auxbasis=AUX if fitted else None)
    out = []
    for sector, indices in CASES[name.removesuffix('_dz')].items():
        if sectors is None or sector in sectors:
            out.append(deg.kernel(mf, indices, sector, basis=mix(len(indices)), **options))
    return reference(mf, fitted, frozen=1)[0], out


def _energies(obj, imds):
    """Use the dense spectrum in STO-3G and a right-only solve in cc-pVDZ."""
    if obj.vector_size() < 300:
        j = np.column_stack([obj.matvec(x, imds) for x in np.eye(obj.vector_size())])
        return np.linalg.eigvals(j)
    d = obj.get_diag(imds)
    starts = np.zeros((10, len(d)))
    starts[np.arange(10), np.argsort(d)[:10]] = 1.
    conv, w, vectors = lib.davidson_nosym1(
        lambda rows: [obj.matvec(x, imds) for x in rows], list(starts), d, nroots=5,
        tol=1.e-13, tol_residual=1.e-10, max_cycle=180, max_space=60, lindep=1.e-26)
    if not all(conv) or max(np.linalg.norm(obj.matvec(v, imds)-e*v)
                            for v, e in zip(vectors, w)) > 1.e-10:
        raise RuntimeError('one-sided displaced Davidson control failed')
    return w


def _measure(a, results, fitted, kind, step):
    """Transport each displaced right-action column back to the center.

    At degeneracy the derivative of the transport contributes a commutator
    whose projection onto the common eigenspace vanishes. No derivatives,
    root matching or left eigenvectors at displaced geometries enter here.
    """
    mf, nuc = displaced(a.mol, kind, step)
    b, eris = reference(mf, fitted, frozen=1)
    ref = mf.e_tot+nuc+b.e_corr
    o, v = _rotations(a, b, None)
    back = [x.T for x in o], [x.T for x in v]
    rows = []
    for r in results:
        obj = SECTORS[r.sector](b)
        imds = obj.make_imds(eris)
        indices = list(r.indices)
        values = _energies(obj, imds)
        roots = values[np.argsort(values.real)[indices]]
        if (np.max(abs(roots.imag)) > 1.e-10
                or np.max(abs(roots.real-r.omega)) > .25*r.gap):
            raise ValueError('unresolved displaced roots')
        shifted = []
        for x in r.right:
            y = obj.matvec(_transport(obj, r.sector, x, o, v), imds)
            shifted.append(_transport(obj, r.sector, y, *back))
        jac = r.left @ np.array(shifted).T
        rows.append((np.stack((jac+ref*np.eye(len(jac)), jac)),
                     np.stack((roots.real+ref, roots.real))))
    return rows


def check(name, fitted, backend='cpu', kinds=('coordinate', 'field', 'ao'), sectors=None):
    a, results = solve(name, fitted, backend, sectors)
    perturb = dict(coordinate=dict(direction=direction(a.mol)), field=dict(field=FIELD),
                   ao=dict(potential=perturbation(a.mol)))
    for kind in kinds:
        kw = perturb[kind]
        h = .0005 if kind == 'coordinate' else 5.e-5
        trials = [_measure(a, results, fitted, kind, k*h) for k in (-2, -1, 1, 2)]
        for r, group in zip(results, zip(*trials)):
            print(name, 'RI' if fitted else 'exact', backend, r.sector, kind, end=' ')
            for i, op in enumerate((r.directional_matrix, r.slopes)):
                goal = np.stack([op(relative=w, **kw) for w in (False, True)])
                lo2, lo, hi, hi2 = [pair[i] for pair in group]
                if i:
                    # Energy order reverses across a linearly split crossing.
                    lo2, lo = lo2[:, ::-1], lo[:, ::-1]
                coarse, fine = (hi2-lo2)/(4*h), (hi-lo)/(2*h)
                limit = (4*fine-coarse)/3
                print('matrix' if i == 0 else 'slopes',
                      *(f'{abs(x-goal).max():.3g}' for x in (coarse, fine, limit)), end=' ')
                assert_allclose(limit, goal, atol=1.e-7, rtol=0.)
            print(flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--dz', action='store_true', help='frozen-core NH3/cc-pVDZ')
    args = p.parse_args()
    if args.dz and not args.gpu:
        p.error('use --gpu for cc-pVDZ, which exceeds the CPU dense solver limit')
    for label in ('nh3_dz',) if args.dz else CASES:
        for fit in (False, True):
            if args.dz:
                check(label, fit, 'gpu', kinds=('coordinate', 'field'))
            else:
                check(label, fit, 'gpu' if args.gpu else 'cpu')
