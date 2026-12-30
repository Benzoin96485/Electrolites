"""Small independent AO and determinant controls for fitted G05 parents."""
from types import SimpleNamespace

import numpy as np
from pyscf import df, dft, gto, scf

from benchmarks.td_window_fci import NH2, determinants
from benchmarks.td_windows import WATER
from electrolites import cis_d, dh_td
from electrolites._population import array_module, host


JFIT = 'def2-universal-jfit'
JKFIT = 'def2-universal-jkfit'
AUX = 'def2-svp-ri'


def integrals(mol, basis, omega=0.):
    """Explicit AO (pq|rs), with the same operator in both metric and RHS."""
    with mol.with_range_coulomb(omega):
        if basis is None:
            return mol.intor('int2e')
        aux = df.make_auxmol(mol, basis)
        with aux.with_range_coulomb(omega):
            raw = df.incore.aux_e2(mol, aux, aosym='s1').reshape(mol.nao**2, -1)
            metric = aux.intor('int2c2e')
    if omega:
        # A very low-rank long-range metric can fail Cholesky. Use the
        # backend's absolute cutoff in this case only.
        try:
            np.linalg.cholesky(metric)
        except np.linalg.LinAlgError:
            e, u = np.linalg.eigh(metric)
            keep = e > df.incore.LINEAR_DEP_THR
            x = raw @ u[:, keep]
            return ((x/e[keep]) @ x.T).reshape((mol.nao,)*4)
    return (raw @ np.linalg.solve(metric, raw.T)).reshape((mol.nao,)*4)


def _spin_pairs(td):
    """Spin-resolved ground state and unit transition densities."""
    mf, n = td._scf, td.mol.nao
    c, eps, occ = map(host, (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    restricted = c.ndim == 2
    if restricted:
        c, eps, occ = np.stack([c, c]), np.stack([eps, eps]), np.stack([occ, occ])*.5
        indices = [(td.occupied, td.virtual)]
    else:
        indices = zip(td.occupied, td.virtual)
    density = (c*occ[:, None, :]) @ c.transpose(0, 2, 1)
    gaps, pairs = [], []
    for spin, (i, a) in enumerate(indices):
        gaps.append((eps[spin, a][None, :]-eps[spin, i][:, None]).ravel())
        ci, ca = c[spin][:, i], c[spin][:, a]
        pairs.append(np.einsum('pi,qa->iapq', ci, ca).reshape(-1, n, n))
    gap = np.concatenate(gaps)
    if restricted:
        sign = 1 if td.singlet else -1
        tr = np.stack([pairs[0], sign*pairs[0]])/np.sqrt(2.)
    else:
        tr = np.zeros((2, len(gap), n, n))
        tr[0, :len(pairs[0])] = pairs[0]
        tr[1, len(pairs[0]):] = pairs[1]
    return c, eps, density, gap, tr


def explicit(td, parent_basis, *, only_j, tda):
    """Build Fock and projected A, B directly from AO tensors and spin XC.

    No SCF J/K, TD get_ab, response action or Electrolites fit routines
    enter this construction. The SCF density uses *all* occupied MOs.
    """
    mf, mol = td._scf, td.mol
    c, eps, density, gaps, tr = _spin_pairs(td)
    vxc = fxc = 0.
    omega, alpha, hyb = 0., 1., 1.
    if hasattr(mf, 'xc'):
        ni = dft.numint.NumInt()
        grids = dft.gen_grid.Grids(mol).set(level=mf.grids.level).build()
        vxc = ni.nr_uks(mol, grids, mf.xc, density)[2]
        fxc = ni.nr_uks_fxc(mol, grids, mf.xc, density, tr)
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    j = integrals(mol, parent_basis)
    k = hyb*(integrals(mol, None) if only_j else j)
    if omega:
        k += (alpha-hyb)*integrals(mol, None if only_j else parent_basis, omega)

    def coulomb(dm):
        return np.einsum('pqrs,...rs->...pq', j, dm.sum(axis=0), optimize=True)

    def exchange(dm):
        return np.einsum('prqs,...rs->...pq', k, dm, optimize=True)

    f = scf.hf.get_hcore(mol) + vxc + coulomb(density) - exchange(density)
    residual = c.transpose(0, 2, 1) @ f @ c - np.eye(c.shape[-1])*eps[:, :, None]
    direct, exch = coulomb(tr) + fxc, exchange(tr)

    def project(v):
        return np.einsum('sipq,sjpq->ij', tr, v, optimize=True)

    a = np.diag(gaps) + project(direct-exch)
    if tda:
        matrix = a
    else:
        b = project(direct-exch.swapaxes(-1, -2))
        matrix = np.block([[a, b], [-b, -a]])
    return float(abs(residual).max()), matrix


def _host_response(td):
    """Copy only the arrays needed by the independent determinant control."""
    def unpack(x):
        if isinstance(x, tuple):
            return tuple(unpack(v) for v in x)
        return x if np.isscalar(x) else host(x)

    mf = SimpleNamespace(mo_coeff=host(td._scf.mo_coeff), mo_energy=host(td._scf.mo_energy))
    return SimpleNamespace(_scf=mf, mol=td.mol, occupied=td.occupied, virtual=td.virtual,
                           singlet=getattr(td, 'singlet', None), e=host(td.e),
                           xy=[unpack(pair) for pair in td.xy])


def check(model, spin, singlet, tda, only_j, *, gpu=False, solver='dense'):
    """Compare explicit F, A/B, two roots and both full-response projections."""
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    basis = JFIT if only_j else JKFIT
    options = {'jfit' if only_j else 'jkfit': basis}
    api = dh_td if model else cis_d
    args = (model,) if model else ()
    mf = api.reference(mol, *args, gpu=gpu, **options)
    if model:
        mf.grids.level, mf.small_rho_cutoff = 1, 0.
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('unconverged DF reference')
    td = (mf.TDA() if tda else mf.TDDFT()).set(nstates=2, conv_tol=1e-9, lindep=1e-20)
    if not spin:
        td.singlet = singlet
    active = api.solve_window(td, occupied=([4, 2, 1], [3, 1]) if spin else [4, 1, 2],
                              virtual=([5, 9, 8], [6, 7, 11, 4]) if spin else [5, 9, 8, 7],
                              solver=solver)
    fock, matrix = explicit(active, basis, only_j=only_j, tda=tda)
    xp = array_module(mf.mo_coeff[0])
    applied = active.gen_vind()[0](xp.eye(len(matrix)))
    if (xp is np) == gpu or array_module(applied) is not xp:
        raise AssertionError('response on wrong device')
    expected = np.linalg.eigvals(matrix)
    np.testing.assert_allclose(expected.imag, 0., rtol=0, atol=1e-10)
    expected = np.sort(expected.real[expected.real > 0])[:td.nstates]
    control = _host_response(active)
    errors = dict(fock=fock, action=float(abs(host(applied).T-matrix).max()),
                  roots=float(abs(host(active.e)-expected).max()))
    for projection in (('x+y',) if tda else ('x+y', 'x')):
        opts = dict(projection=projection) if model else {}
        out = api.analyze(active, *args, auxbasis=AUX, block_size=2, **opts)
        if (td.xy is not None or out['backend'] != ('gpu' if gpu else 'cpu')
                or out['parent_fit'] != ('ri-j' if only_j else 'ri-jk')
                or out['jfit'] != options.get('jfit') or out['jkfit'] != options.get('jkfit')
                or out['auxbasis'] != AUX or mf.mol.omega):
            raise AssertionError('unexpected parent, response or doubles metadata')
        exact = [determinants(control, r, AUX, nonunit=not tda, projection=projection)
                 for r in range(td.nstates)]
        errors[projection] = float(abs(out['components']-exact).max())
        errors['residual'] = float(out['root_residual'].max())
        errors['canonical'] = out['parent_residual']
    return errors


def full_lc(spin, singlet, *, gpu=False, solver='iterative'):
    """Verify LC RI-JK roots on the full def2-SVP archive basis."""
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='def2-svp', verbose=0)
    mf = dh_td.reference(mol, 'WB2PLYP', gpu=gpu, jkfit=JKFIT)
    mf.grids.level, mf.small_rho_cutoff = 5, 0.
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=200)

    def solve(td):
        td.set(nstates=3, conv_tol=1e-9, lindep=1e-22, max_cycle=150)
        if not spin:
            td.singlet = singlet
        return dh_td.solve_window(td, solver=solver)

    td, tda = solve(mf.TDDFT()), solve(mf.TDA())
    fock, matrix = explicit(td, JKFIT, only_j=False, tda=False)
    n = len(matrix)//2
    roots = np.linalg.eigvals(matrix)
    np.testing.assert_allclose(roots.imag, 0., rtol=0, atol=1e-10)
    if np.count_nonzero(roots.real > 0) != n:
        raise ValueError('unexpected positive full response root count')
    return dict(fock=fock,
                tda=float(abs(np.linalg.eigvalsh(matrix[:n, :n])[:3]-host(tda.e)).max()),
                td=float(abs(np.sort(roots.real)[n:n+3]-host(td.e)).max()))


def main():
    """Run all 30 spin, response and density-fitting combinations."""
    import argparse
    from itertools import product
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--solver', choices=('dense', 'iterative'))
    task = parser.add_mutually_exclusive_group()
    task.add_argument('--families', action='store_true',
                      help='one full RI-JK singlet per distinct KS parent')
    task.add_argument('--archive-lc', action='store_true',
                      help='all-orbital WB2PLYP RI-JK roots on the ORCA archive basis')
    args = parser.parse_args()
    if args.archive_lc:
        for spin, singlet in ((1, None), (0, True), (0, False)):
            errors = full_lc(spin, singlet, gpu=args.gpu, solver=args.solver or 'iterative')
            print(json.dumps(dict(spin=spin, singlet=singlet, errors=errors),
                             allow_nan=False), flush=True)
        return
    maxima = {}
    if args.families:
        parents = {}
        for model in dh_td.MODELS:
            parents.setdefault(dh_td._model(model)[1], model)
        models = list(parents.values())
    else:
        models = (None, 'B2PLYP', 'WB2PLYP')
    for model in models:
        sectors = ((0, True), (0, False), (1, None))
        cases = ([(False, (0, True), False)] if args.families else
                 product((False, True), sectors, (True, False) if model else (True,)))
        for only_j, (spin, singlet), tda in cases:
            errors = check(model, spin, singlet, tda, only_j, gpu=args.gpu,
                           solver=args.solver or 'dense')
            print(json.dumps(dict(model=model, spin=spin, singlet=singlet, tda=tda,
                                  only_j=only_j, errors=errors), allow_nan=False), flush=True)
            for key, value in errors.items():
                maxima[key] = max(maxima.get(key, 0.), value)
    print(json.dumps(dict(maxima=maxima), allow_nan=False))


if __name__ == '__main__':
    main()
