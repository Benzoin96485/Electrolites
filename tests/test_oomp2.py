"""Regularized and orbital-optimized DF-MP2 against brute force and derivatives."""
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
from pyscf import df, gto, scf
from pyscf.mp import dfmp2_native, dfump2_native

from benchmarks.oomp2 import CASES, derivative, replay, run
from electrolites.oomp2 import MP2, OOMP2

AUX = 'def2-svp-ri'
OH = dict(atom='O 0 0 0; H .1 .2 .95', basis='6-31g', spin=1, verbose=0)
WATER = dict(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='6-31g', verbose=0)
OPTIONS = [{}, dict(kappa=1.2), dict(sigma=.7), dict(kappa=1.45, frozen=1, c_os=1.2, c_ss=.4),
           dict(sigma=.9, frozen=1, c_os=1.3, c_ss=0.), dict(sigma2=.5),
           dict(sigma2=.75, frozen=1, c_os=1.2, c_ss=1./3)]


def solve(mol, uhf=None, field=None, fit=False):
    uhf = mol.spin > 0 if uhf is None else uhf
    mf = (scf.UHF if uhf else scf.RHF)(mol)
    if fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if field is not None:
        h = mf.get_hcore() + np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)
    assert mf.converged
    return mf


def optimize(mf, tol=1e-8, **kw):
    oo = OOMP2(mf, AUX, **kw)
    oo.conv_tol_grad = tol
    oo.run()
    assert oo.converged and oo.grad_norm < tol
    return oo


def brute(mol, c, nocc, kappa=None, sigma=None, sigma2=None, frozen=0, c_os=1., c_ss=1.,
          semicanonical_core=False):
    """E_HF + E2 of arbitrary orbitals from spin-orbital integrals. The Fock
    matrix uses exact integrals, the amplitudes the fitted ones."""
    aux = df.make_auxmol(mol, AUX)
    i3 = df.incore.aux_e2(mol, aux).reshape(mol.nao**2, -1)
    fitted = (i3 @ np.linalg.solve(aux.intor('int2c2e'), i3.T)).reshape((mol.nao,)*4)
    eri = mol.intor('int2e')
    d = [x[:, :n] @ x[:, :n].T for x, n in zip(c, nocc)]
    h = scf.hf.get_hcore(mol)
    f = [h + np.einsum('ijkl,kl->ij', eri, d[0]+d[1]) - np.einsum('ikjl,kl->ij', eri, x)
         for x in d]
    e0 = .5*sum(np.sum(x*(h+y)) for x, y in zip(d, f)) + mol.energy_nuc()
    orb, e, spin = [], [], []
    for virtual in (False, True):
        for s, (x, n) in enumerate(zip(c, nocc)):
            fmo = x.T @ f[s] @ x
            a, b = (n, len(fmo)) if virtual else (frozen, n)
            first = 0 if semicanonical_core and not virtual else a
            w, u = np.linalg.eigh(fmo[first:b, first:b])
            w, u = w[a-first:], u[:, a-first:]
            orb.append(x[:, first:b] @ u)
            e.append(w)
            spin += [s]*len(w)
    no = len(e[0])+len(e[1])
    orb, e, spin = np.hstack(orb), np.concatenate(e), np.array(spin)
    g = np.einsum('mnkl,mp,nq,kr,ls->pqrs', fitted, orb, orb, orb, orb, optimize=True)
    same = spin[:, None] == spin
    g *= same[:, :, None, None]*same
    g = g.transpose(0, 2, 1, 3)
    g = (g-g.transpose(0, 1, 3, 2))[:no, :no, no:, no:]
    gap = (e[no:, None]+e[no:]) - (e[:no, None]+e[:no])[:, :, None, None]
    r = np.ones_like(gap)
    if kappa is not None:
        r = (1-np.exp(-kappa*gap))**2
    if sigma is not None:
        r = 1-np.exp(-sigma*gap)
    if sigma2 is not None:
        r = 1-np.exp(-sigma2*gap**2)
    scale = np.where(same[:no, :no], c_ss, c_os)[:, :, None, None]
    return e0 - .25*np.sum(scale*g*g*r/gap)


def displaced(oo, seed=3):
    """Orbitals away from both stationary points."""
    rng = np.random.default_rng(seed)
    out = []
    for x in oo._c0:
        k = .05*rng.standard_normal((x.shape[1],)*2)
        out.append(x @ scipy.linalg.expm(k-k.T))
    return out


@pytest.mark.parametrize('system', [WATER, OH])
@pytest.mark.parametrize('kw', OPTIONS)
def test_energy_and_orbital_gradient(system, kw):
    mf = solve(gto.M(**system))
    oo = OOMP2(mf, AUX, **kw)
    oo._setup()
    c = displaced(oo)
    r = oo._evaluate(c)
    full = r['c']*2 if len(c) == 1 else r['c']
    nocc = oo.nocc*2 if len(c) == 1 else oo.nocc
    assert abs(r['e_tot']-brute(mf.mol, full, nocc, **kw)) < 1e-9

    # one random direction through all rotations, also redundant ones
    rng = np.random.default_rng(7)
    ks = [rng.standard_normal(g.shape) for g in r['grad']]
    ks = [(k-k.T)/np.linalg.norm(k) for k in ks]
    slope = .5*oo.weight*sum(np.sum(g*k) for g, k in zip(r['grad'], ks))
    err = []
    for h in (4e-3, 2e-3):
        ep, em = (oo._evaluate([x @ scipy.linalg.expm(s*h*k) for x, k in zip(r['c'], ks)],
                               density=False)['e_tot'] for s in (1, -1))
        err.append((ep-em)/(2*h)-slope)
    assert abs(slope) > 1e-3
    assert abs((4*err[1]-err[0])/3) < 1e-7


@pytest.mark.parametrize('kw', [{}, dict(kappa=1.1), dict(sigma=.5), dict(sigma2=.5),
                                dict(frozen=1, c_os=1.2, c_ss=1/3)])
@pytest.mark.parametrize('system', [WATER, OH])
def test_fixed_orbitals(system, kw):
    mf = solve(gto.M(**system))
    mp = MP2(mf, AUX, **kw).run()
    c = mf.mo_coeff if mf.istype('UHF') else [mf.mo_coeff]*2
    assert abs(mp.e_tot-brute(mf.mol, c, mf.mol.nelec, **kw)) < 1e-9
    if not kw:
        native = dfump2_native.DFUMP2 if mf.mol.spin else dfmp2_native.DFMP2
        assert abs(mp.e_corr-native(mf, auxbasis=AUX).run().e_corr) < 1e-10


@pytest.mark.parametrize('kw', [{}, dict(kappa=1.45, frozen=1, c_os=1.2, c_ss=1/3)])
def test_closed_shell_limit(kw):
    mol = gto.M(**WATER)
    r, u = optimize(solve(mol), **kw), optimize(solve(mol, uhf=True), **kw)
    assert abs(r.e_tot-u.e_tot) < 1e-10
    assert abs(r.e_ss-u.e_ss) < 1e-7
    assert abs(r.make_rdm1()-u.make_rdm1().sum(axis=0)).max() < 1e-6
    assert abs(r.gradient()-u.gradient()).max() < 1e-7
    # below the energy at the Hartree-Fock orbitals, and the reference above
    assert r.e_tot < MP2(r._scf, AUX, **kw).run().e_tot
    assert r.e_ref > r._scf.e_tot


@pytest.mark.parametrize('system,fit,kw', [
    (WATER, False, dict(kappa=1.45, frozen=1)), (OH, False, dict(sigma=.9, c_os=1.2, c_ss=1/3)),
    (OH, True, dict(frozen=1)), (WATER, True, dict(sigma2=.5, frozen=1)),
    (OH, False, dict(sigma2=.75, c_os=1.2, c_ss=1/3))])
def test_dipole_and_nuclear_gradient(system, fit, kw):
    mol = gto.M(**system)
    oo = optimize(solve(mol, fit=fit), **kw)
    assert abs(np.trace(host_total(oo) @ mol.intor('int1e_ovlp'))-mol.nelectron) < 1e-9
    axis = np.array([.3, -.5, .8])
    nuclear = axis @ (mol.atom_charges() @ mol.atom_coords())
    dipole, force = [], []
    rng = np.random.default_rng(5)
    move = rng.standard_normal((mol.natm, 3))
    for h in (4e-3, 2e-3):
        e = [optimize(solve(mol, fit=fit, field=s*h*axis), 1e-7, **kw).e_tot for s in (1, -1)]
        dipole.append(nuclear-(e[0]-e[1])/(2*h))
        e = [optimize(solve(mol.set_geom_(mol.atom_coords()+s*h*move, unit='Bohr', inplace=False),
                            fit=fit), 1e-7, **kw).e_tot for s in (1, -1)]
        force.append((e[0]-e[1])/(2*h))
    assert abs((4*dipole[1]-dipole[0])/3 - axis @ oo.dipole(unit='AU')) < 1e-6
    grad = oo.gradient()
    assert abs((4*force[1]-force[0])/3 - np.sum(grad*move)) < 1e-6
    assert abs(grad.sum(axis=0)).max() < 1e-8


def host_total(oo):
    dm = oo.make_rdm1()
    return dm.sum(axis=0) if dm.ndim == 3 else dm


def test_two_level_and_dissociation():
    """Minimal-basis H2: symmetry fixes the orbitals and E2 is one term."""
    bare, reg = [], []
    for distance in (1.4, 4., 10.):
        mf = solve(gto.M(atom=f'H 0 0 0; H 0 0 {distance}', basis='sto-3g', unit='Bohr', verbose=0))
        mol, c = mf.mol, mf.mo_coeff
        aux = df.make_auxmol(mol, AUX)
        v = np.einsum('mnP,m,n->P', df.incore.aux_e2(mol, aux), c[:, 0], c[:, 1])
        k = v @ np.linalg.solve(aux.intor('int2c2e'), v)
        gap = 2*(mf.mo_energy[1]-mf.mo_energy[0])
        for kappa, out in ((None, bare), (1.45, reg)):
            r = 1. if kappa is None else (1-np.exp(-kappa*gap))**2
            oo = optimize(mf, kappa=kappa)
            assert abs(oo.e_corr+k*k*r/gap) < 1e-9
            assert abs(oo.e_ref-mf.e_tot) < 1e-10
            out.append(oo.e_corr)
    # the bare energy diverges with the closing gap, the regularized one does not
    assert bare[2] < -.5 and min(reg) > -.05

    # with free orbitals the bare functional collapses in the closed-shell form
    mf = solve(gto.M(atom='H 0 0 0; H 0 0 10', basis='cc-pvdz', unit='Bohr', verbose=0))
    collapsed = OOMP2(mf, AUX).run()
    assert not collapsed.converged and collapsed.e_tot < -10
    assert abs(optimize(mf, kappa=1.45).e_tot+.7928) < 1e-4


def test_limits_and_restart():
    mf = solve(gto.M(**OH))
    oo = optimize(mf)
    assert abs(optimize(mf, kappa=80.).e_tot-oo.e_tot) < 1e-9
    assert abs(optimize(mf, sigma=80.).e_tot-oo.e_tot) < 1e-9
    assert abs(optimize(mf, sigma2=500.).e_tot-oo.e_tot) < 1e-9
    assert abs(optimize(mf, c_os=0., c_ss=0.).e_tot-mf.e_tot) < 1e-10
    start = OOMP2(mf, AUX)
    start.kernel(mo_coeff=displaced(oo))
    assert start.converged and abs(start.e_tot-oo.e_tot) < 1e-9
    # one electron in the beta-empty limit
    atom = solve(gto.M(atom='H', basis='6-31g', spin=1, verbose=0))
    one = optimize(atom)
    assert one.e_corr == 0 and abs(one.e_tot-atom.e_tot) < 1e-10


def test_rejects():
    mol = gto.M(**WATER)
    mf = solve(mol)
    for kw in (dict(kappa=1., sigma=1.), dict(kappa=-1.), dict(kappa=True), dict(sigma=np.nan),
               dict(frozen=6), dict(frozen=-1), dict(frozen=[0]), dict(c_os=-1.)):
        with pytest.raises(ValueError):
            MP2(mf, AUX, **kw)
    with pytest.raises(ValueError):
        OOMP2(mf, AUX, sigma2=.5, kappa=1.)
    with pytest.raises(ValueError, match='ROHF'):
        OOMP2(scf.ROHF(gto.M(**OH)).run(), AUX, rohf_singles=True)
    for other in (mol.RKS(), mf.PCM()):
        with pytest.raises(NotImplementedError):
            MP2(other)
    with pytest.raises(ValueError):
        OOMP2(mf, AUX).make_rdm1()
    with pytest.raises(ValueError):
        OOMP2(mf, AUX).kernel(mo_coeff=2*mf.mo_coeff)


DATA = json.loads((Path(__file__).parents[1]/'benchmarks/data/oomp2_orca7.json').read_text())


@pytest.mark.parametrize('name', [k for k, v in CASES.items() if v['fixed']])
def test_orca_fixed_orbitals(name):
    difference = abs(run(name)['e_tot']-DATA['cases'][name]['e_tot'])
    if name == 'nh2_kappa':
        assert difference > 3e-4        # same-spin part of ORCA, see the document
    else:
        assert difference < 1e-9


def test_orca_uhf_kappa():
    """ORCA breaks the closed-shell limit and exceeds the undamped energy."""
    checks = {k: v['e_tot'] for k, v in DATA['checks'].items()}
    assert abs(checks['h2o_uhfkappa']-DATA['cases']['h2o_kappa']['e_tot']) > 2e-4
    mf = solve(gto.M(atom='H 0 0 0; H 0 0 1.5', basis='def2-svp', spin=2, verbose=0))
    bare, damped = (MP2(mf, AUX, kappa=k).run().e_corr for k in (None, 1.1))
    assert checks['h2triplet_kappa']-mf.e_tot < bare-1e-4 < bare < damped < 0


@pytest.mark.parametrize('name', ['h2o_oo', 'h2o_ookappa', 'nh2_oosigma', 'nh2_rijkoo'])
def test_orca_orbital_gradient(name):
    """An incomplete orbital gradient reproduces ORCA, above the minimum."""
    ref, same, full = DATA['cases'][name], replay(name), run(name)
    assert abs(same['e_tot']-ref['e_tot']) < 1e-9
    assert abs(same['e_ref']-ref['e_ref']) < 5e-9
    assert np.allclose(same['dipole'], ref['dipole'], rtol=0, atol=1e-7)
    assert full['e_tot'] < ref['e_tot']-2e-8
    if 'f' in ref:
        field = -derivative(ref['f'], .002)
        assert abs(full['dipole'][2]-field) < 3e-6 < 1e-4 < abs(ref['dipole'][2]-field)


@pytest.mark.parametrize('system,fit', [(WATER, True), (OH, False)])
@pytest.mark.parametrize('reg', [dict(kappa=1.45), dict(sigma2=.7)])
def test_gpu(system, fit, reg):
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from gpu4pyscf import scf as gpu_scf
    cpu = solve(gto.M(**system), fit=fit)
    gpu = (gpu_scf.UHF if cpu.mol.spin else gpu_scf.RHF)(cpu.mol)
    if fit:
        gpu = gpu.density_fit(auxbasis='def2-universal-jkfit')
    gpu.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    kw = dict(**reg, frozen=1, c_os=1.2, c_ss=1/3)
    a, b = optimize(cpu, **kw), optimize(gpu, **kw)
    assert abs(a.e_tot-b.e_tot) < 1e-9
    assert np.allclose(a.dipole(), b.dipole(), rtol=0, atol=1e-7)
    assert abs(a.gradient()-b.gradient()).max() < 1e-7
