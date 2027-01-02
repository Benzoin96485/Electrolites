"""Local excited states in a continuum: device paths against the host."""
import numpy as np
from numpy.testing import assert_allclose
import pytest

from electrolites import bt_eom, dlpno_pcm, local_eom as le, local_excited_pcm as lx, steom_pcm
from electrolites._population import host
from electrolites.solvent_corr import Field
from test_dlpno_pcm import FULL, WATER, solvated

AUX = 'def2-svp-ri'
ACTIVE = dict(active=(3, 2), conv_tol=1e-9)
OPTICAL = 1.776
PNO = dict(E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, T_CUT_PNO=1e-5, T_CUT_PNO_MP2=0.)


@pytest.fixture(scope='module')
def water():
    return solvated('RHF', WATER, gpu=True)


@pytest.fixture(scope='module')
def result(water):
    return dlpno_pcm.kernel(water, 'ptes-half', auxbasis=AUX, driver='gpu', **PNO)


def spectra(m):
    out = []
    for triplet in (False, True):
        for method in ('steom', 'ih-fsmr'):
            r = m.solve(3, triplet=triplet, method=method)
            out.append([r.energies, m.shifts(r), m.shifts(r, OPTICAL)])
    return np.array(out)


@pytest.mark.parametrize('form', ['pair', 'expanded'])
def test_steom(water, result, form):
    """One GPU ground state. CPU and GPU excited-state kernels."""
    models = [lx.prepare(result, form=form, backend=x, **ACTIVE) for x in ('cpu', 'gpu')]
    a, b = map(spectra, models)
    if form == 'pair':
        assert models[0].model._device is None
        assert type(models[1].model._device.ov).__module__.startswith('cupy')
    else:
        assert [hasattr(m._cc(), '_gscf') for m in models] == [False, True]
    print(form, 'largest difference', abs(a-b).max())
    assert_allclose(a, b, atol=2e-8, rtol=0)
    # the whole calculation on the host, with the same localized orbitals
    cpu = solvated('RHF', WATER)
    r = dlpno_pcm.kernel(cpu, 'ptes-half', auxbasis=AUX, c_lmo=host(result.solver.orb.C_lmo), **PNO)
    c = spectra(lx.prepare(r, form=form, **ACTIVE))
    print(form, 'host SCF and CCSD', abs(c-b).max())
    assert_allclose(c, b, atol=2e-7, rtol=0)


def test_canonical_limit(water):
    """Against the device path of steom_pcm, with every truncation off."""
    c = steom_pcm.CCSD(water, 'ptes-half', frozen=1, auxbasis=AUX)
    c.conv_tol, c.conv_tol_normt = 1e-11, 1e-9
    c.run()
    ref = steom_pcm.prepare(c, **ACTIVE)
    full = dlpno_pcm.kernel(water, 'ptes-half', auxbasis=AUX, driver='gpu',
                            **dict(FULL, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9))
    models = [lx.prepare(full, backend='gpu', **ACTIVE),
              lx.prepare(c, form='expanded', cutoff=0., **ACTIVE)]
    for triplet in (False, True):
        r = ref.solve(3, triplet=triplet)
        for m in models:
            x = m.solve(3, triplet=triplet)
            assert_allclose(x.energies, r.energies, atol=1e-7, rtol=0)
            assert_allclose(m.shifts(x, OPTICAL), steom_pcm.shifts(ref, r, OPTICAL), atol=1e-7)


def test_ee(result):
    for triplet in (False, True):
        a, b = (lx.excitations(result, triplet=triplet, backend=x) for x in ('cpu', 'gpu'))
        kw = dict(properties=False if triplet else 'fixed_t_bra')
        x, y = (m.solve(m.model.local_space(), 3, **kw) for m in (a, b))
        assert_allclose(x.energies, y.energies, atol=2e-8, rtol=0)
        for density in ('singles', 'unrelaxed')[:1 if triplet else 2]:
            assert_allclose(a.shifts(x, OPTICAL, density), b.shifts(y, OPTICAL, density),
                            atol=2e-8, rtol=0)


@pytest.mark.parametrize('smd', [False, True])
def test_reconstructed_fock(smd):
    """back_transform on the device kept the gas-phase Fock matrix of a solvated SCF."""
    from gpu4pyscf import scf
    from pyscf import gto
    from electrolites.dlpno.rhf import DLPNO
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).SMD() if smd else scf.RHF(mol).PCM()
    if smd:
        mf.with_solvent.solvent = 'water'
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-7)
    s = DLPNO(mf, triples=None, auxbasis=AUX, **PNO)
    s.kernel()
    a, b = (bt_eom.kernel(le.back_transform(s, backend=x), 2, properties='fixed_t')
            for x in ('cpu', 'gpu'))
    assert_allclose(a.e_reference, b.e_reference, atol=1e-8, rtol=0)
    assert_allclose(a.energies, b.energies, atol=2e-8, rtol=0)
    assert_allclose(a.absorption.f, b.absorption.f, atol=2e-8, rtol=0)
    # the reaction field of the response, static and optical, with both programs
    from pyscf import scf as host_scf
    other = host_scf.RHF(mol).SMD() if smd else host_scf.RHF(mol).PCM()
    if smd:
        other.with_solvent.solvent = 'water'
    other.run(conv_tol=1e-11, conv_tol_grad=1e-7)
    m = lx.prepare(s, backend='gpu', **ACTIVE)
    r = m.solve(3)
    field = Field(other)
    for eps in (None, OPTICAL):
        f = field if eps is None else steom_pcm._with_eps(field, eps)
        want = steom_pcm._response(f, [host(p) for p in m.differences(r)])
        assert_allclose(m.shifts(r, eps), want, atol=1e-8, rtol=0)
