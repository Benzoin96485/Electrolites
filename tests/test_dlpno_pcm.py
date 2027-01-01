"""DLPNO-CCSD(T) in a polarizable continuum: explicit fields and canonical limits."""
import numpy as np
import pytest
from pyscf import cc, gto, scf
from pyscf.solvent import pcm

from electrolites import cc_pcm, dlpno_pcm, solvent_corr, steom_pcm
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO

WATER = 'O 0 0 .1173; H 0 .7572 -.4692; H .1 -.7572 -.4692'
NH2 = 'N 0 0 0; H 0 .802 .614; H .1 -.803 .617'
AUX = 'cc-pvdz-ri'
TIGHT = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10)
# every truncation off
FULL = dict(TIGHT, T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0.,
            T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1., T_CUT_PRE=0., T_CUT_PAIRS_MP2=0., F_CUT=0.,
            MIN_PNOS=10000, T_CUT_TNO=0., T_CUT_TNO_PRE=0., T_CUT_DO_TRIPLES=0.,
            T_CUT_DO_TRIPLES_PRE=0., T_CUT_MKN_TRIPLES=0., T_CUT_MKN_TRIPLES_PRE=0.,
            T_CUT_TRIPLES_WEAK=0., F_CUT_T=0., T_CUT_ITER=0., MIN_TNOS=10000,
            TRIPLES_MAX_WEAK_PAIRS=3)


def solvated(kind, atom, spin=0, basis='6-31g', eps=78.3553, gpu=False):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    if gpu:
        from gpu4pyscf import scf as module
        from gpu4pyscf.solvent import pcm as solvent
    else:
        module, solvent = scf, pcm
    p = solvent.PCM(mol)
    p.eps, p.lebedev_order = eps, 17
    cls = {'RHF': module.hf.RHF, 'ROHF': module.rohf.ROHF, 'UHF': module.uhf.UHF}[kind]
    mf = cls(mol).PCM(p)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = (1e-11, 1e-7, 200) if gpu else (1e-13, 1e-8, 200)
    mf.run()
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def water():
    return solvated('RHF', WATER)


@pytest.fixture(scope='module')
def nh2():
    return solvated('UHF', NH2, 1)


def external(mf):
    """A vacuum SCF with the converged reaction field as an explicit operator."""
    dm = mf.make_rdm1()
    d = dm if dm.ndim == 2 else dm.sum(axis=0)
    e, v = mf.with_solvent._get_vind(d)
    new = {'RHF': scf.hf.RHF, 'ROHF': scf.rohf.ROHF, 'UHF': scf.uhf.UHF}[
        'ROHF' if mf.istype('ROHF') else 'UHF' if mf.istype('UHF') else 'RHF'](mf.mol)
    h, e_nuc = new.get_hcore()+v, mf.mol.energy_nuc()+e-np.sum(v*d)
    new.get_hcore, new.energy_nuc = lambda *args: h, lambda *args: e_nuc
    new.conv_tol, new.conv_tol_grad, new.max_cycle = 1e-13, 1e-8, 200
    new.run(np.asarray(dm))
    assert new.converged and abs(new.e_tot-mf.e_tot) < 1e-9
    return new, e_nuc-mf.mol.energy_nuc()


@pytest.mark.parametrize('kind', ['RHF', 'ROHF', 'UHF'])
def test_pte_is_an_external_operator(kind, water, nh2):
    """Truncated spaces, iterative triples. The gas-phase drivers see only h + v."""
    mf = {'RHF': water, 'UHF': nh2}.get(kind) or solvated('ROHF', NH2, 1)
    opts = dict(TIGHT, triples='t1', auxbasis=AUX)
    r = dlpno_pcm.kernel(mf, 'pte', **opts)
    plain, constant = external(mf)
    opts['c_lmo'] = r.solver.orb.C_lmo
    if kind == 'RHF':
        assert r.solver.orb.localization_info['verified_minimum']
        s = CPUDLPNO(plain, **opts)
        total = s.kernel()
    else:
        s = CPUUDLPNO(plain, reference='qro' if kind == 'UHF' else 'rohf', **opts)
        total = s.kernel()+constant        # this driver takes the nuclear term of the molecule
    assert r.e_field == 0. and r.e_t < -1e-4
    assert abs(r.e_tot-total) < 1e-8
    assert abs(r.e_ccsd-s.e['ccsd']) < 1e-8 and abs(r.e_t-s.e['t']) < 1e-8
    if kind != 'UHF':
        assert abs(r.e_ref-mf.e_tot) < 1e-9


@pytest.mark.parametrize('scheme, factor', [('pte', 1.), ('pte(s)', 1.), ('ptes-half', 1.),
                                            ('ptes', 10.)])
def test_closed_shell_canonical_limit(scheme, factor, water, monkeypatch):
    """Against RI-CCSD with closed-shell solvers, also with an exaggerated linear field."""
    linear = solvent_corr.Field.linear
    monkeypatch.setattr(solvent_corr.Field, 'linear', lambda self, d: factor*linear(self, d))
    c = steom_pcm.CCSD(water, 'pte' if scheme == 'pte(s)' else scheme, frozen=1, auxbasis=AUX)
    c.conv_tol, c.conv_tol_normt = 1e-12, 1e-10
    c.run()
    d = c._singles()
    field = 0. if scheme == 'pte' else .5*np.sum(c.field.linear(d)*d)
    e = c.e_corr+(field if scheme == 'pte(s)' else 0.)
    triples = 't1' if factor == 1. else None
    r = dlpno_pcm.kernel(water, scheme, triples=triples, auxbasis=AUX, **FULL)
    assert abs(r.e_ccsd-e) < 1e-9 and abs(r.e_field-field) < 1e-10
    if triples:
        assert abs(r.e_t-c.cc.ccsd_t()) < 1e-9


def unrestricted(r, scale):
    """RI-UCCSD of the same determinant with a macroiterated field, from PySCF."""
    s = r.solver
    c, nd, na, nf = s.C_ref, s.nd_all, s.nd_all+s.ns, s.ncore
    mf = scf.uhf.UHF(s.mol)
    mf.get_hcore = s.mf.get_hcore
    occ = np.zeros((2, c.shape[1]))
    occ[0, :na] = occ[1, :nd] = 1
    f = mf.get_fock(dm=np.array([c[:, :n] @ c[:, :n].T for n in (na, nd)]))
    mo = []
    for x, n in zip(f, (na, nd)):
        parts = [c[:, :nf], c[:, nf:n], c[:, n:]]
        mo.append(np.hstack([y @ np.linalg.eigh(y.T @ x @ y)[1] for y in parts]))
    mf.mo_coeff, mf.mo_occ, mf.converged = np.array(mo), occ, True
    m = cc.UCCSD(mf, frozen=nf).density_fit(auxbasis=AUX)
    m.conv_tol, m.conv_tol_normt, m.max_cycle = 1e-12, 1e-10, 200
    eris = m.ao2mo(m.mo_coeff)
    fock = eris.focka, eris.fockb
    act = [x[:, nf:] for x in mo]

    def density():
        d = sum(x[:, :len(t)] @ t @ x[:, len(t):].T for x, t in zip(act, m.t1))
        return .5*(d+d.T)

    m.kernel(eris=eris)
    v = np.zeros_like(f[0])
    for _ in range(40 if scale else 0):
        new = scale*s.coupling.field.linear(density())
        change, v = abs(new-v).max(), new
        if change < 1e-8:
            break
        eris.focka, eris.fockb = (x+y.T @ v @ y for x, y in zip(fock, act))
        m.kernel(m.t1, m.t2, eris=eris)
        assert m.converged
    assert not scale or change < 1e-8
    d = density()
    return m.e_corr-np.sum(v*d), .5*np.sum(s.coupling.field.linear(d)*d)


@pytest.mark.parametrize('scheme, factor', [('pte(s)', 1.), ('ptes-half', 4.)])
def test_open_shell_canonical_limit(scheme, factor, nh2, monkeypatch):
    linear = solvent_corr.Field.linear
    monkeypatch.setattr(solvent_corr.Field, 'linear', lambda self, d: factor*linear(self, d))
    r = dlpno_pcm.kernel(nh2, scheme, auxbasis=AUX, **FULL)
    e, field = unrestricted(r, dlpno_pcm.SCHEMES[scheme][0])
    assert abs(r.e_ccsd-e-field) < 1e-9 and abs(r.e_field-field) < 1e-9 and field < -1e-7


@pytest.mark.parametrize('kind', ['RHF', 'UHF'])
def test_solvent_terms_of_cc_pcm(kind, water):
    """Both drivers on a closed shell against the spin-orbital solver with exact integrals.

    The common error of density fitting cancels relative to PTE.
    """
    mf = water if kind == 'RHF' else solvated('UHF', WATER)
    ref = cc_pcm.CCSD(mf, frozen=1, tol=1e-11)
    schemes = ('pte', 'ptes') if kind == 'UHF' else dlpno_pcm.SCHEMES
    old = new = None
    for scheme in schemes:
        x, y = ref.kernel(scheme), dlpno_pcm.kernel(mf, scheme, auxbasis='cc-pv5z-ri', **FULL)
        old, new = old or x.e_tot, new or y.e_tot
        assert abs(y.e_ref-mf.e_tot) < 1e-9
        assert abs(y.e_field-x.e_field) < 1e-9 and abs(y.e_tot-new-x.e_tot+old) < 1e-9
        assert abs(y.e_tot-x.e_tot) < 1e-6      # fitting error of the correlation energy


@pytest.mark.parametrize('kind, atom, spin', [('RHF', WATER, 0), ('UHF', NH2, 1)])
def test_vacuum_limit(kind, atom, spin):
    mf = solvated(kind, atom, spin, eps=1.)
    r = dlpno_pcm.kernel(mf, 'ptes', triples='t0', auxbasis=AUX, **TIGHT)
    plain = (scf.uhf.UHF if spin else scf.hf.RHF)(mf.mol)
    plain.conv_tol, plain.conv_tol_grad = 1e-13, 1e-8
    plain.run()
    opts = dict(TIGHT, triples='t0', auxbasis=AUX, c_lmo=r.solver.orb.C_lmo)
    s = CPUUDLPNO(plain, reference='qro', **opts) if spin else CPUDLPNO(plain, **opts)
    assert abs(r.e_tot-s.kernel()) < 1e-8 and abs(r.e_field) < 1e-14


@pytest.mark.parametrize('name', ['water', 'nh2'])
def test_potential_is_the_derivative_of_the_energy(name, request):
    """In truncated PNO spaces the ov potential is dE/dt of the explicit energy."""
    s = dlpno_pcm.kernel(request.getfixturevalue(name), 'pte(s)', pno='loose', auxbasis=AUX).solver
    w = s.coupling
    w.scale = 1.
    rng = np.random.default_rng(1)
    t, dt = ([rng.normal(size=w.space(w.pair[x, x], k)[1].shape[1]) for x, k in w.so]
             for _ in range(2))
    v = w.blocks(t)
    slope = sum((1. if w.open else 2.)*w.virtual(v, w.pair[x, x], k, [x])[0][0] @ y
                for (x, k), y in zip(w.so, dt))
    plus, minus = (w.energy([x+h*y for x, y in zip(t, dt)]) for h in (.5, -.5))
    assert abs(slope) > 1e-4 and abs(plus-minus-slope) < 1e-11*max(1., abs(slope))


def test_device_drivers():
    """The same host reference on both drivers, and a GPU4PySCF reference."""
    cupy = pytest.importorskip('cupy')
    if not cupy.cuda.is_available():
        pytest.skip('no CUDA device')
    for kind, atom, spin in (('RHF', WATER, 0), ('UHF', NH2, 1)):
        mf, native = solvated(kind, atom, spin), solvated(kind, atom, spin, gpu=True)
        for scheme in ('pte', 'ptes'):
            opts = dict(TIGHT, triples='t1', auxbasis=AUX)
            if spin:        # pre-LMP2 PNOs close in occupation at the cut: both gas-phase
                opts['T_CUT_PNO_MP2'] = 0.      # drivers differ by 3e-7 Eh in this field
            a = dlpno_pcm.kernel(mf, scheme, driver='cpu', **opts)
            b = dlpno_pcm.kernel(mf, scheme, driver='gpu', c_lmo=a.solver.orb.C_lmo, **opts)
            c = dlpno_pcm.kernel(native, scheme, **opts)
            assert type(c.solver).__name__.startswith('Device')
            for key in ('e_ref', 'e_ccsd', 'e_field', 'e_t'):
                assert abs(getattr(a, key)-getattr(b, key)) < 1e-8
                assert abs(getattr(a, key)-getattr(c, key)) < 1e-7


@pytest.mark.parametrize('kind', ['ROHF', 'UHF'])
def test_direct_open_shell_drivers_refuse_a_solvent(kind):
    """They would combine solvated orbitals with gas-phase Fock matrices."""
    mol = gto.M(atom='N 0 0 0; H 0 .8 .6; H 0 -.8 .6', basis='sto-3g', spin=1, verbose=0)
    mf = getattr(scf, kind)(mol).PCM().run()
    ref = 'rohf' if kind == 'ROHF' else 'qro'
    with pytest.raises(NotImplementedError, match='dlpno_pcm'):
        CPUUDLPNO(mf, reference=ref).kernel()
    cupy = pytest.importorskip('cupy')
    if not cupy.cuda.is_available():
        pytest.skip('needs a device')
    from electrolites.dlpno.uhf import UDLPNO
    with pytest.raises(NotImplementedError, match='dlpno_pcm'):
        UDLPNO(mf, reference=ref).kernel()


def test_input_checks(water):
    with pytest.raises(ValueError, match='scheme'):
        dlpno_pcm.kernel(water, 'pted')
    with pytest.raises(ValueError, match='solvent'):
        dlpno_pcm.kernel(scf.RHF(water.mol).run(), 'pte')
    with pytest.raises(ValueError, match='converge'):
        dlpno_pcm.kernel(scf.RHF(water.mol).PCM(), 'pte')
    with pytest.raises(ValueError, match='triples'):
        dlpno_pcm.kernel(water, 'pte', triples='t2')
    with pytest.raises(ValueError, match='driver'):
        dlpno_pcm.kernel(water, 'pte', driver='tpu')
    with pytest.raises(ValueError, match='fragments'):
        dlpno_pcm.kernel(water, 'pte', fragments=[[0], [1, 2]])
    with pytest.raises(ValueError, match='qro_fock'):
        dlpno_pcm.kernel(water, 'pte', qro_fock='average')
    with pytest.raises(NotImplementedError):
        dlpno_pcm.kernel(scf.RKS(water.mol).PCM().run(), 'pte')
    frozen = water.copy()
    frozen.with_solvent = water.with_solvent.copy()
    frozen.with_solvent.frozen = True
    with pytest.raises(ValueError, match='frozen'):
        dlpno_pcm.kernel(frozen, 'pte')
    excited = water.copy()
    excited.mo_occ = water.mo_occ[::-1]
    with pytest.raises(NotImplementedError, match='occupied'):
        dlpno_pcm.kernel(excited, 'pte')


@pytest.mark.parametrize('fit', [False, True])
def test_smd_reference(fit):
    """The constant holds the nonelectrostatic term, also for a density-fitted SCF."""
    mf = scf.RHF(gto.M(atom=WATER, basis='6-31g', verbose=0))
    mf = (mf.density_fit() if fit else mf).SMD()
    mf.with_solvent.solvent = 'water'
    mf.conv_tol = 1e-12
    mf.run()
    r = dlpno_pcm.kernel(mf, 'ptes', auxbasis=AUX)
    assert abs(mf.with_solvent.e_cds) > 1e-5
    assert abs(r.e_ref-mf.e_tot) < 1e-9 and r.e_field < -1e-7
