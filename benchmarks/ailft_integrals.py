"""Dense, small-space controls for fitted and scalar X2C multistate AILFT."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from pyscf import ao2mo, df, gto, scf
from scipy.linalg import eigh

from electrolites import ailft, ailft_multistate as am


def system(fitted, x2c, core=1):
    """An intentionally short basis with one d shell and a distorted field."""
    mol = gto.M(atom='Ti 0 0 0; H .76 .28 -.36; H -.64 .66 .26; H -.12 -.51 .72',
                charge=23-2*core, spin=2, verbose=0, parse_arg=False,
                basis={'Ti': [[0, [32., 1.]], [2, [1.65, 1.]]],
                       'H': [[0, [.72, 1.]]]})
    mf = scf.ROHF(mol)
    if x2c:
        mf = mf.sfx2c1e()
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mo = np.linalg.inv(np.linalg.cholesky(mol.intor_symmetric('int1e_ovlp')).T)
    if not core:
        mo = mo[:, [1, 2, 3, 4, 5, 0, 6, 7, 8]]
    return mf, mo


def scalar(mol, helper):
    """Positive-energy block in an orthonormal representation of the large component."""
    from pyscf import lib
    from scipy.linalg import block_diag
    aux, coeff = helper.get_xmol(mol)
    t, v, w, s = (aux.intor_symmetric('int1e_'+k) for k in ('kin', 'nuc', 'pnucp', 'ovlp'))
    c2 = lib.param.LIGHT_SPEED**2
    n = aux.nao
    h = np.block([[v, t], [t, w/(4*c2)-t]])
    metric = block_diag(s, t/(2*c2))
    energy, states = eigh(h, metric)
    # Symmetric orthonormalization of the projected large components
    # in the S metric, followed by the back transformation to AO.
    u = states[:n, n:]
    d, vec = eigh(u.T @ s @ u)
    proj = s @ u @ (vec/d**.5) @ vec.T
    h = (proj*energy[n:]) @ proj.T
    return h if coeff is None else coeff.T @ h @ coeff


def four_center(mf):
    """(ij|P) V^{-1}(Q|kl), built independently of the production factors."""
    mol = mf.mol
    aux = df.addons.make_auxmol(mol, mf.with_df.auxbasis)
    b = df.incore.aux_e2(mol, aux, aosym='s1').reshape(-1, aux.nao)
    v = aux.intor_symmetric('int2c2e')
    return (b @ np.linalg.solve(v, b.T)).reshape((mol.nao,)*4)


@contextmanager
def dense_reference(mf):
    """Run the conventional four-index paths against explicit AO arrays."""
    mol = mf.mol
    ref = scf.ROHF(mol)
    if getattr(mf, 'with_x2c', None):
        h = scalar(mol, mf.with_x2c)
        np.testing.assert_allclose(h, mf.get_hcore(), atol=1.e-10, rtol=0.)
        ref.get_hcore = lambda *args: h
    if not getattr(mf, 'with_df', None):
        yield ref
        return
    eri = four_center(mf)
    ref._eri = ao2mo.restore(8, eri, mol.nao)
    full = ao2mo.full

    def transform(source, c, **kwargs):
        return full(eri if source is mol else source, c, **kwargs)

    def jk(m, dm, *args, **kwargs):
        assert m is mol
        return (np.einsum('pqrs,...rs->...pq', eri, dm),
                np.einsum('prqs,...rs->...pq', eri, dm))

    # QD's exact transformation and DCD's Fock driver take a molecule
    # directly. Restrict the substitutions to this serial benchmark.
    with patch.object(ao2mo, 'full', transform), patch.object(scf.hf, 'get_jk', jk):
        yield ref


def control(fitted, x2c, model, *, backend='cpu', spins=(0., 1.), **options):
    mf, mo = system(fitted, x2c)

    def run(obj, device):
        r = ailft.ailft(obj, 2, spins=spins, mo_coeff=mo, optimize=False)
        return r, am.multistate(obj, r, model=model, backend=device, **options)

    r, q = run(mf, backend)
    with dense_reference(mf) as ref:
        rr, qq = run(ref, 'cpu')
    errs = {}
    for key in ('h1', 'h2', 'ecore'):
        errs[key] = np.max(abs(getattr(r, key)-getattr(rr, key)))
    for key in ('e_cas', 'hamiltonian', 'energies'):
        a, b = getattr(q, key), getattr(qq, key)
        errs[key] = max(np.max(abs(a[s]-b[s])) for s in spins)
    errs['v'] = abs(q.fit.v-qq.fit.v).max()
    errs['slater'] = max(abs(q.fit.slater[k]-qq.fit.slater[k]) for k in q.fit.slater)
    if not all(map(np.isfinite, errs.values())):
        raise ValueError('select sufficient spins to identify every fitted parameter')
    print(backend, fitted, x2c, model, options, {k: float(v) for k, v in errs.items()}, flush=True)
    return errs


def vf3():
    """Optimized d² singlet and triplet blocks with both settings enabled."""
    mol = gto.M(atom='V 0 0 0; F 1.75 .05 .10; F -.90 1.52 .05; F -.85 -1.50 -.12',
                basis='sto-3g', spin=2, verbose=0, parse_arg=False)
    mf = scf.ROHF(mol).sfx2c1e().density_fit('weigend').newton().run(conv_tol=1.e-11)
    if not mf.converged:
        raise RuntimeError('ROHF did not converge')
    r = ailft.ailft(mf, 2, spins=(0., 1.), conv_tol=1.e-10, conv_tol_grad=1.e-6)
    for model in am.MODELS:
        q = am.multistate(mf, r, model=model)
        with dense_reference(mf) as ref:
            u = am.multistate(ref, r, model=model)
        err = max(abs(q.hamiltonian[s]-u.hamiltonian[s]).max() for s in q.hamiltonian)
        print('VF3', model, q.fit.racah, 'max |dH|', err, 'max |dV|', abs(q.fit.v-u.fit.v).max())
        assert np.isfinite(q.fit.v).all() and err < 2.e-8


if __name__ == '__main__':
    vf3()
    for fitted, x2c in [(True, False), (False, True), (True, True)]:
        for kwargs in [dict(model='dcd-cas2'), dict(model='qd-nevpt2'),
                       dict(model='qd-nevpt2', contraction='fic')]:
            control(fitted, x2c, **kwargs)
