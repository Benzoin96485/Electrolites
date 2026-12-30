"""DLPNO gradients of symmetric molecules with degenerate virtual orbitals.

The orbital energies alone do not carry the response of the Fock matrix
between degenerate orbitals. Without it, equivalent atoms get different forces.
"""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.dlpno import reverse as ad
from electrolites.dlpno.fock_frame import frame, quotient, triples_bar, triples_quotient

OPTIONS = dict(auxbasis='cc-pvdz-ri', E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-11, MIN_TNOS=1,
               verbose=0)
# A rotation without any relation to the axes of the molecules.
TURN = np.linalg.qr(np.array([[.3, 1., .2], [-.7, .4, .9], [.5, -.2, .8]]))[0]


def molecule(name):
    centre, r, z, spin, charge = dict(bh3=('B', 1.19, 0., 0, 0), ch3=('C', 1.079, 0., 1, 0), nh3p=('N', 1.02, 0., 1, 1))[name]
    a = 2*np.pi/3*np.arange(3)
    x = np.vstack([np.zeros(3), np.stack([r*np.sin(a), r*np.cos(a), np.full(3, z)], axis=1)])
    return [centre, 'H', 'H', 'H'], x/.529177210903, spin, charge


def solve(name, x, triples, **options):
    symbols, _, spin, charge = molecule(name)
    basis = '6-31g' if spin else 'sto-3g'
    mol = gto.M(atom=list(zip(symbols, x)), unit='bohr', basis=basis, spin=spin, charge=charge,
                verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    if spin:
        from electrolites.dlpno.reference_cpu import CPUUDLPNO
        driver = CPUUDLPNO(mf, reference='qro', ensure_minimum=True, triples=triples,
                           **OPTIONS, **options)
    else:
        from electrolites.dlpno.local import LocalDLPNO
        driver = LocalDLPNO(mf, triples=triples, pao_screen='component', lmo_cut=0., pao_cut=0.,
                            **OPTIONS, **options)
    driver.kernel()
    return driver


def spread(x, g):
    """Largest difference of the hydrogen forces after the threefold rotation."""
    c, s = np.cos(2*np.pi/3), np.sin(2*np.pi/3)
    turn = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    assert abs(x[1] @ turn.T-x[2]).max() < 1e-10
    return max(abs(g[1] @ turn.T-g[2]).max(), abs(g[2] @ turn.T-g[3]).max())


@pytest.mark.parametrize('name,level', [
    ('bh3', 'mp2'), ('bh3', 't0'), ('bh3', 't1'), ('ch3', 'mp2'), ('nh3p', 'mp2'),
    ('ch3', 'ccsd'), ('ch3', 't1')])
def test_equivalent_atoms_rotation_and_differences(name, level):
    x = molecule(name)[1]
    triples = level if level in ('t0', 't1') else None
    level_options = dict(level='mp2') if level == 'mp2' else {}
    driver = solve(name, x, triples)
    g = driver.nuc_grad_method(**level_options).kernel()
    assert spread(x, g) < 1e-8
    if driver.mol.spin == 0:
        # The forward response follows the perturbed eigenvectors instead.
        from electrolites.dlpno.gradient import Gradients
        assert abs(Gradients(driver, **level_options).kernel()-g).max() < 1e-8
    # A new SCF and localization, with another basis of each degenerate space.
    again = solve(name, x @ TURN.T, triples).nuc_grad_method(**level_options).kernel()
    assert abs(again-g @ TURN.T).max() < 1e-8
    if level != 'mp2':
        return

    # One atom moves out of the symmetric structure. All PNOs are kept, because
    # the cuts give another surface there: symmetry forbids some occupations.
    options = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_PAIRS=0., T_CUT_ITER=0.)
    g = solve(name, x, triples, **options).nuc_grad_method(**level_options).kernel()

    def energy(step):
        y = x.copy()
        y[1] += step*np.array([.6, .5, .3])
        e = solve(name, y, triples, **options)
        ref = e.mf.e_tot if e.mol.spin == 0 else e.e['ref']
        return ref+e.e['lmp2'] if level == 'mp2' else e.e['tot']
    h = 2e-3
    first, second = ((energy(k)-energy(-k))/(2*k) for k in (h, 2*h))
    assert abs((4*first-second)/3-g[1] @ [.6, .5, .3]) < 2e-8


def test_fixed_frame_operations():
    """Covariant functions of a degenerate matrix against differences."""
    rng = np.random.default_rng(4)
    q = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    f0, df = (q*[.3, .3, .3, .9]) @ q.T, rng.normal(size=(4, 4))
    df = df+df.T
    k, w = rng.normal(size=(4, 4)), rng.normal(size=(4, 4, 4))
    a, b = rng.normal(size=(4, 4)), rng.normal(size=(4, 4, 4))

    def value(f):
        fock, u = frame(f)
        t = quotient(u.T @ k @ u, ad.Variable(-1.), fock, fock)
        w3 = np.einsum('abc,ai,bj,ck->ijk', w, u, u, u)
        b3 = np.einsum('abc,ai,bj,ck->ijk', b, u, u, u)
        t3 = triples_quotient(w3, ad.Variable(-1.), fock)
        return (t*(u.T @ a @ u)).sum()+(t3*b3).sum()+(fock*(u.T @ a @ u)).sum()

    x = ad.Variable(f0)
    bar = ad.gradients(value(x), [x])[0]
    h = 1e-5
    fd = (value(ad.Variable(f0+h*df)).v-value(ad.Variable(f0-h*df)).v)/(2*h)
    assert abs((bar*df).sum()-fd) < 1e-6
    y, t = rng.normal(size=(2, 2, 3, 3, 3))
    expected = (np.einsum('xabc,xdbc->xad', y, t)+np.einsum('xbac,xbdc->xad', y, t)
                + np.einsum('xbca,xbcd->xad', y, t))
    assert abs(triples_bar(y, t)-expected).max() < 1e-12


def _cuda():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('CUDA device required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA device required')


@pytest.mark.parametrize('profile', ['array', 'fused', 'batched', 'resident'])
def test_gpu_backends(monkeypatch, profile):
    """Each GPU source path must return the full Fock matrix response."""
    _cuda()
    # The fused CC transpose and batched MP2 source require primary GPU 0.
    # The distributed worker paths have their own multi-device regressions.
    if profile in ('fused', 'batched'):
        monkeypatch.setenv('DLPNO_NGPU', '1')
    x = molecule('bh3')[1]
    driver = solve('bh3', x, 't1')
    reference = driver.nuc_grad_method().kernel()
    options = dict(backend='cupy')
    if profile != 'array':
        options = dict(triples_backend='cupy', ccsd_adjoint_backend='cupy', checkpoint_ccsd=True,
                       checkpoint_pnos=True)
    if profile == 'batched':
        for name, value in dict(DLPNO_PNO_BATCH_DEVICES='0', DLPNO_TNO_BATCH_DEVICES='0',
                                DLPNO_MP2_BATCHED_SOURCES='1', DLPNO_CCSD_BATCHED_SOURCES='1',
                                DLPNO_TRIPLES_SOURCE_BATCH='8').items():
            monkeypatch.setenv(name, value)
    if profile == 'resident':
        import json
        from pathlib import Path
        path = Path(__file__).parents[1]/'benchmarks/dlpno_multigpu_profiles.json'
        for name, value in json.loads(path.read_text())['profiles']['1'].items():
            monkeypatch.setenv(name, value)
    g = driver.nuc_grad_method(**options).kernel()
    assert spread(x, g) < 1e-8
    assert abs(g-reference).max() < 1e-8


def test_open_shell_gpu_backend():
    _cuda()
    from electrolites.dlpno.open_gradient import OpenShellGradients
    x = molecule('ch3')[1]
    driver = solve('ch3', x, 't1')
    g = OpenShellGradients(driver, backend='cupy', integral_backend='local').kernel()
    assert spread(x, g) < 1e-8
    assert abs(g-driver.nuc_grad_method().kernel()).max() < 1e-8
