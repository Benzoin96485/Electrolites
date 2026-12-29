"""Device QR, diagonalization and integral transformation in three shells."""
import numpy as np
import pytest

from electrolites import ailft, ailft_shells as sh, ailft_three as three

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError
except RuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


def compare(a, b, tol):
    assert (a.rank, a.undetermined) == (b.rank, b.undetermined)

    def check(x, y):
        np.testing.assert_allclose(x, y, rtol=0., atol=tol)

    for name in ('v', 'matrix_rms', 'energy_rms', 'residual', 'singular_values'):
        check(getattr(a, name), getattr(b, name))
    check(a.nullspace.T @ a.nullspace, b.nullspace.T @ b.nullspace)
    for name in ('levels', 'slater', 'representative', 'energies', 'fitted_energies'):
        for k, x in getattr(a, name).items():
            check(x, getattr(b, name)[k])


@pytest.mark.parametrize('nelec,holes', [(17, None), (16, None), (12, 1)])
def test_device_fit(nelec, holes):
    rng = np.random.default_rng(302)
    h = rng.normal(size=(9, 9))
    h += h.T
    factors = rng.normal(size=(21, 9, 9)) * .1
    factors += factors.transpose(0, 2, 1)
    g = np.einsum('ipq,irs->pqrs', factors, factors)
    cpu = three.fit(h, g, nelec, core_holes=holes)
    gpu = three.fit(cp.asarray(h), cp.asarray(g), nelec, core_holes=holes, backend='gpu')
    compare(cpu, gpu, 1.e-10)
    p = {k: v for k, v in gpu.representative.items() if k in gpu.slater}
    e = three.spectrum(gpu.representative_integrals()[0], p, nelec,
                       core_holes=holes, backend='gpu')
    for s in cpu.energies:
        np.testing.assert_allclose(cpu.fitted_energies[s], e[s], rtol=0., atol=1.e-10)


def test_nif2():
    from pyscf import gto, scf

    mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', spin=2,
                basis={'Ni': 'def2-svp', 'F': '6-31g'}, verbose=0)
    mf = scf.ROHF(mol).newton().run(conv_tol=1.e-12)
    assert mf.converged
    one = ailft.ailft(mf, 8, conv_tol=1.e-11)
    mo, cols, ne = sh.add_shell(mf, one, '2p')
    cols['1s'] = [0]
    exact = None
    for ref in (mf, scf.ROHF(mol).density_fit(auxbasis='weigend')):
        cpu, gpu = (three.three_shell(ref, mo, cols, ne+2, core_holes=1, backend=b)
                    for b in ('cpu', 'gpu'))
        for name in ('h1', 'h2', 'ecore'):
            np.testing.assert_allclose(getattr(cpu, name), getattr(gpu, name),
                                       atol=2.e-9, rtol=0.)
        compare(cpu.casci, gpu.casci, 3.e-9)
        assert cpu.casci.rank == 52
        if exact is None:
            exact = cpu
        else:
            assert np.max(abs(cpu.h2-exact.h2)) > 1.e-7
