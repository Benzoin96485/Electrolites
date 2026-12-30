"""CCSD polarizabilities on the GPU: fitted and exact integrals, both routes."""
import numpy as np
import pytest

cp = pytest.importorskip('cupy')
try:
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except cp.cuda.runtime.CUDARuntimeError:
    HAVE_GPU = False
pytestmark = pytest.mark.skipif(not HAVE_GPU, reason='needs a GPU')

from pyscf import cc, df, gto, scf                                 # noqa: E402
from pyscf.cc import dfccsd as host_dfccsd, dfuccsd as host_dfuccsd  # noqa: E402

from electrolites import cc_polarizability as ccp                  # noqa: E402
from electrolites.multipole import with_field                      # noqa: E402

FREQS = [0., .1, .2j, .19+.02j, -.19+.02j]


def _solve(mc, tol=1e-8):
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = min(1e-11, tol*1e-2), tol, 200
    mc.kernel()
    assert mc.converged
    return mc


def _scf(method, atom='O', spin=0):
    mol = gto.M(atom=atom+' .1 .05 0; H .08 .82 .55; H .13 -.76 .59', basis='6-31g',
                spin=spin, verbose=0)
    return method(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)


def _host_df(cls, mf):
    mc = cls(mf, frozen=1)
    mc.with_df = df.DF(mf.mol, df.make_auxbasis(mf.mol, mp2fit=True))
    return _solve(mc, 1e-10)


def _compare(a, b, tol=1e-6):
    a, b = (ccp.polarizability(m, FREQS, eom=True, tol=1e-8) for m in (a, b))
    assert (a['backend'], b['backend']) == ('gpu', 'cpu')
    for key in ('alpha', 'alpha_eom'):
        assert abs(a[key]-b[key]).max() < tol
        assert abs(a[key][-1]-a[key][-2].conj()).max() < 1.e-13
        assert abs(a[key][-1].imag).max() > 1.e-3


def test_restricted():
    from gpu4pyscf.cc import ccsd_incore
    from electrolites import ccsd_lambda_gpu, fastccsd             # noqa: F401
    from electrolites.dfccsd import DFCCSD
    mf = _scf(scf.RHF)
    gpu = _solve(DFCCSD(mf.to_gpu(), frozen=1))
    cpu = _host_df(host_dfccsd.RCCSD, mf)
    _compare(gpu, cpu)
    a = ccp.relaxed_polarizability(gpu, .002)
    b = ccp.relaxed_polarizability(cpu, .003)
    assert a['route'] == 'dipole' and a['asymmetry'] < 1e-5
    assert abs(a['alpha']-b['alpha']).max() < 1e-5
    _compare(_solve(ccsd_incore.CCSD(mf.to_gpu(), frozen=1)), _solve(cc.CCSD(mf, frozen=1)))


@pytest.mark.parametrize('method', [scf.UHF, scf.ROHF])
def test_unrestricted(method):
    from electrolites.dfuccsd import DFUCCSD
    mf = _scf(method, 'N', 1)
    gpu = _solve(DFUCCSD(mf.to_gpu(), frozen=1))

    def host(m):
        return _host_df(host_dfuccsd.UCCSD, m.to_uhf() if method is scf.ROHF else m)
    _compare(gpu, host(mf))
    a = ccp.relaxed_polarizability(gpu, .002)
    # host energies in ROHF or UHF fields along a general axis
    axis = np.array([.3, .8, .52])/np.linalg.norm([.3, .8, .52])

    def energy(h):
        f = with_field(mf, efield=h*axis)
        f.conv_tol, f.conv_tol_grad = 1e-12, 1e-8
        f.kernel(dm0=mf.make_rdm1())
        assert f.converged
        return host(f).e_tot
    e0 = energy(0.)
    d = [-(energy(h)+energy(-h)-2*e0)/h**2 for h in (.004, .008)]
    assert axis @ a['alpha'] @ axis == pytest.approx((4*d[0]-d[1])/3, abs=1e-5)


def test_damped_two_electrons():
    from gpu4pyscf.cc import ccsd_incore
    from electrolites import ccsd_lambda_gpu  # noqa: F401
    from benchmarks.ccsd_damping import two_electrons
    ref, fci = two_electrons()
    gpu = _solve(ccsd_incore.CCSD(ref._scf.to_gpu()), 1.e-10)
    z = fci.root+.01j
    points = [.35+.08j, z, -z.conjugate()]
    answer = ccp.polarizability(gpu, points, eom=True, tol=1.e-9)
    assert answer['backend'] == 'gpu'
    for key in ('alpha', 'alpha_eom'):
        x = answer[key]
        assert abs(x[0]-fci.spectrum(points[0])).max() < 1.e-7
        assert abs(x[1]-fci.spectrum(z)).max() < 1.e-5
        assert np.array_equal(x[2], x[1].conj())
