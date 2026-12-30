"""Independent density-fit component checks and native GPU optimizations."""
import argparse
import numpy as np
from pyscf import df, gto

from benchmarks.cas_srdft_roots import CASES, SYSTEMS, check, solve
from benchmarks.dcdcas_gradient import finite_difference
from electrolites._population import host
from electrolites.cas_srdft_response import response


def coarse_fit(sr):
    """Deliberately truncate both operators for a moving-projector stress test."""
    for model in (sr.base, sr.mc):
        fit = model.with_df
        fit._cderi = df.incore.cholesky_eri(model.mol, auxmol=fit.auxmol,
                                             decompose_j2c='eig', lindep=.03)


def probe(sr, state=1, kind='ss', atom=1, axis=2, step=.002):
    """Differentiate the scalar response contraction at fixed MO coefficients.

    Move the primary basis, the third center of the three-center integral
    or the metric centers independently. Also hold the retained subspace
    fixed to isolate the projector contribution in the metric derivative.
    """
    r = response(sr, state, kind=kind)
    parts = r.df_terms()
    out = {}
    c = sr.mo_coeff
    n = c.shape[1]
    x = np.zeros((sr.base.mol.natm, 3))
    x[atom, axis] = 1.

    for label, model, adjoint in [('full', sr.base, r.two), ('long_range', sr.mc, r.two_lr)]:
        mol, aux = model.mol, model.with_df.auxmol
        rank = r.diagnostics[label]['auxiliary_rank']
        u0 = np.linalg.eigh(aux.intor_symmetric('int2c2e'))[1][:, -rank:]
        pair = host(adjoint).reshape(n*n, n*n)

        def move(m, t):
            moved = m.set_geom_(m.atom_coords()+t*x, unit='Bohr', inplace=False)
            moved.omega = m.omega
            return moved

        def three(m, a):
            raw = df.incore.aux_e2(m, a).transpose(2, 0, 1)
            return (c.T @ raw @ c).reshape(len(raw), -1)

        def total(three_center, metric, u=None):
            if u is None:
                w, v = np.linalg.eigh(metric)
                b = v[:, -rank:].T @ three_center
                eri = b.T @ (b/w[-rank:, None])
            else:
                b = u.T @ three_center
                eri = b.T @ np.linalg.solve(u.T @ metric @ u, b)
            return np.sum(pair*eri)

        original = aux.intor_symmetric('int2c2e')
        b0 = three(mol, aux)

        def displaced(t):
            m, a = move(mol, t), move(aux, t)
            v = a.intor_symmetric('int2c2e')
            return np.array([total(three(m, aux), original), total(three(mol, a), original),
                             total(b0, v), total(b0, v, u0)])

        name = ('primary', 'auxiliary', 'metric')
        expected = np.array([parts[label][k][atom, axis] for k in name])
        observed = finite_difference(displaced, step)
        out[label] = dict(derivative=expected, errors=observed[:, :3]-expected,
                          moving_projector=observed[-1, 2]-observed[-1, 3],
                          rank=rank, size=aux.nao)
    return out


def native(case='lih-df'):
    """Geometry and field differences with the native GPU fit at each point."""
    base = CASES[case]
    m = gto.M(atom=SYSTEMS[base['system']][0], basis='6-31g', verbose=0)
    options = dict(base, auxbasis=df.make_auxbasis(m), gpu=True)
    return check(options, device='gpu')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['lih-df', 'ion-df', 'soft-df', 'water-df'], default='soft-df')
    p.add_argument('--kind', choices=['ss', 'linearized'], default='ss')
    p.add_argument('--native-gpu', action='store_true')
    p.add_argument('--coarse-fit', action='store_true')
    args = p.parse_args()
    if args.native_gpu:
        if args.case == 'ion-df':
            p.error('the native benchmark covers LiH and water')
        if args.coarse_fit:
            p.error('coarse-fit is an independent PySCF metric stress test')
        states, sums, geometry, field, minimum = native(args.case)
        print('fit', states[0][0].diagnostics)
        print('gradient errors', geometry)
        print('dipole errors', field)
        print('min overlap, weighted linearized discrepancy', minimum, abs(sums[1]).max())
    else:
        print(probe(solve(**CASES[args.case], configure=coarse_fit if args.coarse_fit else None),
                    kind=args.kind))
