"""Derivatives of solvated DLPNO-CCSD(T): finite differences, canonical limit, invariance."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.solvent import pcm

from electrolites import cc_pcm, dlpno_pcm, dlpno_pcm_grad, solvent_corr
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.reference_cpu import CPUDLPNO

ATOMS = 'O', 'H', 'H'
X0 = np.array([[0., 0., .2217], [0., 1.4309, -.8867], [.189, -1.4309, -.8867]])
NH2 = 'N 0 0 0; H 0 .802 .614; H .1 -.803 .617'
AUX = 'cc-pvdz-ri'
TIGHT = dict(E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150, T_CUT_ITER=0.,
             LOCAL_CONVERGENCE=1e-14, auxbasis=AUX)
# pair spaces of 3 to 5 of the 8 virtual orbitals
TRUNCATED = dict(TIGHT, T_CUT_PNO=1e-4, T_CUT_PNO_MP2=1e-5, T_CUT_TRACE=0., T_CUT_ENERGY=0.,
                 T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0., MIN_PNOS=1, MIN_TNOS=1, T_CUT_TNO=1e-5,
                 T_CUT_TNO_PRE=1e-4)
FULL = dict(TIGHT, auxbasis='cc-pv5z-ri', T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0.,
            T_CUT_MKN=0., T_CUT_PAIRS=0., T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1., T_CUT_PRE=0.,
            T_CUT_PAIRS_MP2=0., F_CUT=0., MIN_PNOS=10000)


def solvated(x=X0, field=None, eps=78.3553, fit=False, smd=False, gpu=False, dm=None):
    mol = gto.M(atom=list(zip(ATOMS, x)), unit='Bohr', basis='6-31g', verbose=0)
    if gpu:
        from gpu4pyscf import scf as module
    else:
        module = scf
    mf = module.hf.RHF(mol)
    mf = mf.density_fit() if fit else mf
    if smd:
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
    else:
        mf = mf.PCM()
        mf.with_solvent.eps = eps
    mf.with_solvent.lebedev_order = 17
    if field is not None:
        h = scf.hf.get_hcore(mol)+np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = (1e-11, 1e-8, 200) if gpu else (1e-13, 1e-9, 200)
    mf.kernel(dm)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def water():
    return solvated()


def extrapolated(f, h=2e-3):
    """Central differences with steps h and h/2, their extrapolation and difference."""
    a, b = ((f(s)-f(-s))/2/s for s in (h, h/2))
    return (4*b-a)/3, abs(a-b)


@pytest.mark.parametrize('scheme, triples, options', [
    ('pte', 't1', {}), ('ptes-half', None, {}), ('pte', None, dict(fit=True)),
    ('pte', None, dict(smd=True))])
def test_finite_differences(scheme, triples, options):
    """Truncated spaces. Every point has its own SCF, localization and local spaces."""
    mf = solvated(**options)
    r = dlpno_pcm.kernel(mf, scheme, triples=triples, **TRUNCATED)
    ranks = sorted(x.shape[1] for x in r.solver.X)
    assert ranks[0] < 6
    p = dlpno_pcm_grad.kernel(r, gradient=True)
    assert (p.dm_unrelaxed is None) == (triples is not None)
    dm = mf.make_rdm1()

    def energy(x, field=None):
        q = dlpno_pcm.kernel(solvated(x, field, dm=dm, **options), scheme, triples=triples,
                             **TRUNCATED)
        assert sorted(y.shape[1] for y in q.solver.X) == ranks
        return q.e_tot

    step = np.array([[.3, -.2, .5], [-.4, .6, .1], [.2, .1, -.3]])
    slope, _ = extrapolated(lambda h: energy(X0+h*step))
    assert abs(slope-np.sum(step*p.gradient)) < 2e-8
    if triples:
        axis = np.array([.2, -.5, .8])
        slope, _ = extrapolated(lambda h: energy(X0, h*axis))
        assert abs(-slope+axis @ (mf.mol.atom_charges() @ X0-p.dipole)) < 1e-7


def test_canonical_limit(water):
    """Against cc_pcm, a spin-orbital code with exact integrals.

    The fitting error is the same for every scheme and cancels in the differences.
    """
    ref, base = cc_pcm.CCSD(water, frozen=1, tol=1e-11), None
    for scheme in ('pte', 'pte(s)', 'ptes-half'):
        a = ref.kernel(scheme, gradient=True)
        b = dlpno_pcm_grad.kernel(dlpno_pcm.kernel(water, scheme, **FULL), gradient=True)
        pairs = [(a.dm.sum(axis=0), b.dm), (a.dm_unrelaxed.sum(axis=0), b.dm_unrelaxed),
                 (a.gradient, b.gradient), (a.dipole, b.dipole)]
        assert all(abs(x-y).max() < 1e-6 for x, y in pairs)
        if base is None:
            base = pairs
            continue
        for (x, y), (x0, y0) in zip(pairs, base):
            change = x-x0
            assert abs(change).max() > 1e-6 and abs(change-y+y0).max() < 1e-8


def test_vacuum_limit_and_invariance(water):
    """eps = 1 against the gas-phase gradient. Forces add to zero in solution."""
    mf = solvated(eps=1.)
    r = dlpno_pcm.kernel(mf, 'ptes', **TRUNCATED)
    p = dlpno_pcm_grad.kernel(r, gradient=True)
    gas = scf.hf.RHF(mf.mol)
    gas.conv_tol, gas.conv_tol_grad = 1e-13, 1e-9
    gas.run()
    s = CPUDLPNO(gas, triples=None, c_lmo=r.solver.orb.C_lmo, **TRUNCATED)
    s.kernel()
    assert abs(s.nuc_grad_method(method='adjoint').kernel()-p.gradient).max() < 1e-8
    assert abs(np.cross(X0, p.gradient).sum(axis=0)).max() < 1e-8

    p = dlpno_pcm_grad.kernel(dlpno_pcm.kernel(water, 'pte', **TRUNCATED), gradient=True)
    hf = water.nuc_grad_method().kernel()
    assert abs(p.gradient.sum(axis=0)).max() < 1e-10
    # The atomic Lebedev grids do not rotate with the molecule. The torque is
    # that of the SCF gradient, apart from a small correlation part.
    torque, scf_torque = (np.cross(X0, g).sum(axis=0) for g in (p.gradient, hf))
    assert abs(torque).max() < 3e-4 and abs(torque-scf_torque).max() < .2*abs(scf_torque).max()


def test_default_convergence(water):
    """The amplitudes of an energy with the default thresholds are converged further."""
    a = dlpno_pcm_grad.kernel(dlpno_pcm.kernel(water, 'pte', auxbasis=AUX))
    b = dlpno_pcm_grad.kernel(dlpno_pcm.kernel(water, 'pte', **TIGHT))
    assert abs(a.dm-b.dm).max() < 1e-7
    assert abs(np.sum(a.dm*water.get_ovlp())-10) < 1e-9


def test_unsupported_input(water):
    """Gas-phase gradient code must not silently accept a solvated reference."""
    r = dlpno_pcm.kernel(water, 'pte', auxbasis=AUX)
    for method in ('direct', 'adjoint'):
        with pytest.raises(NotImplementedError, match='dlpno_pcm_grad'):
            r.solver.nuc_grad_method(method=method).kernel()
    fixed = solvent_corr.in_field(water)
    for cls in (CPUDLPNO, LocalDLPNO):
        s = cls(fixed, triples=None, auxbasis=AUX, c_lmo=r.solver.orb.C_lmo)
        assert abs(s.kernel()-r.e_tot) < 1e-7        # the energy is the scheme PTE
        with pytest.raises(NotImplementedError, match='dlpno_pcm_grad'):
            s.nuc_grad_method(method='adjoint').kernel()
    with pytest.raises(NotImplementedError, match='olvent'):
        LocalDLPNO(water, triples=None, auxbasis=AUX).kernel()
    with pytest.raises(TypeError):
        dlpno_pcm_grad.kernel(r.solver)
    with pytest.raises(ValueError, match='backend'):
        dlpno_pcm_grad.kernel(r, response_backend='tpu')
    mol = gto.M(atom=NH2, basis='sto-3g', spin=1, verbose=0)
    mf = scf.uhf.UHF(mol).PCM(pcm.PCM(mol))
    mf.run(conv_tol=1e-12)
    r = dlpno_pcm.kernel(mf, 'pte', auxbasis=AUX)
    with pytest.raises(NotImplementedError, match='closed shells'):
        dlpno_pcm_grad.kernel(r)
    with pytest.raises(NotImplementedError, match='solvent'):
        r.solver.nuc_grad_method().kernel()


def test_ecp_is_refused():
    mol = gto.M(atom='H 0 0 0; I 0 0 1.61', basis='lanl2dz', ecp={'I': 'lanl2dz'}, verbose=0)
    mf = scf.hf.RHF(mol).PCM(pcm.PCM(mol)).run(conv_tol=1e-11)
    r = dlpno_pcm.kernel(mf, 'pte', triples=None, auxbasis='weigend')
    with pytest.raises(NotImplementedError, match='ECP'):
        dlpno_pcm_grad.kernel(r)


def test_device():
    """Energy, adjoint, integrals and response on the GPU against the host."""
    cupy = pytest.importorskip('cupy')
    if not cupy.cuda.is_available():
        pytest.skip('no CUDA device')
    host, native = solvated(), solvated(gpu=True)
    a = dlpno_pcm.kernel(host, 'ptes-half', triples='t1', **TIGHT)
    ref = dlpno_pcm_grad.kernel(a, gradient=True)
    b = dlpno_pcm.kernel(native, 'ptes-half', triples='t1', **TIGHT)
    assert type(b.solver).__name__ == 'DeviceClosed'
    p = dlpno_pcm_grad.kernel(b, gradient=True, backend='cupy', ri_backend='gpu',
                              response_backend='gpu')
    for key in ('dm', 'dipole', 'gradient'):
        assert abs(getattr(p, key)-getattr(ref, key)).max() < 1e-6
