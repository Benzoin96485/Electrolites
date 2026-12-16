"""Native GPU TD roots, AO transition moments and independent populations."""
import numpy as np
import pytest

import electrolites
from benchmarks.atomic_properties import molecule
from electrolites._population import host

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', ['water', 'nh2'])
@pytest.mark.parametrize('method', ['tda', 'tdhf', 'pbe'])
def test_native_td(name, method):
    from gpu4pyscf import dft, scf
    from electrolites import excited_population, population
    electrolites.enable('excited_population')
    mol = molecule(name)
    if method == 'pbe':
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='pbe')
        mf.grids.level = 1
        mf.run(conv_tol=1e-11)
        td = mf.TDDFT()
    else:
        mf = (scf.UHF if mol.spin else scf.RHF)(mol).run(conv_tol=1e-11)
        td = mf.TDA() if method == 'tda' else mf.TDHF()
    # Keep small preconditioned directions until the requested residual is
    # reached. The default 1e-12 squared-norm cutoff can discard them early.
    td.set(nstates=3, conv_tol=1e-6, lindep=1e-18, max_cycle=120).run()
    assert host(td.converged)[0], (td.e, td.converged)
    d = excited_population.densities(td)
    assert isinstance(d['transition'], cp.ndarray)
    moment = cp.einsum('ij,xij->x', d['transition'].sum(axis=0),
                       cp.asarray(mol.intor_symmetric('int1e_r', comp=3)))
    np.testing.assert_allclose(host(moment), host(td.transition_dipole()[0]), atol=1e-9, rtol=0)
    methods = ('mulliken', 'lowdin', 'hirshfeld')
    ans = excited_population.analyze(td, methods=methods, level=1)
    assert ans['backend'] == 'gpu'
    ref = population.analyze(mf, dm=d['unrelaxed'], methods=methods, verbose=0,
                             stockholder_options=dict(level=1, moments=False))
    for method in methods:
        for key in ('charges', 'spin'):
            np.testing.assert_allclose(ans[method][key], host(ref[method][key]),
                                       atol=1e-9, rtol=0)
