"""Core IP windows, independent determinants and matched ion surfaces."""
from itertools import product

from numpy.testing import assert_allclose
from pyscf import scf
import pytest

from benchmarks import adc_cvs_ip_window as cases, radc_triplet, uadc
from electrolites import adc_charged as ions, adc_ion_vibration, adc_population, uadc_population


@pytest.mark.parametrize('uhf,fit,corr,both', product((False, True), repeat=4))
def test_complete_projected_spaces(uhf, fit, corr, both):
    cases.tiny(uhf, fit, corr, both)


@pytest.mark.parametrize('uhf', [False, True])
@pytest.mark.parametrize('solver', ['lanczos', 'rootwise', ions.Rootwise(method='lanczos')])
def test_iterative(uhf, solver):
    cases.tiny(uhf, True, False, True, solver=solver, complete=False)


@pytest.mark.parametrize('case', ['water', 'nh2', 'ch2', 'co'])
def test_native_packing(case):
    cases.prefix(case)


@pytest.mark.parametrize('corr,both', product((False, True), repeat=2))
def test_closed_shell_limit(corr, both):
    cases.closed(corr, both)


@pytest.mark.parametrize('fit', [False, True])
def test_carbon_only_multiplet(fit):
    cases.satellite(fit)


def test_cap_on_twelvefold_satellite():
    mf = cases.radc_cvs.reference(cases.uadc_cvs.CO)
    with pytest.raises(RuntimeError, match=r'max_roots=11.*outer count 14'):
        ions.solve(mf.to_uhf(), 'ip', 3, core_orbitals=((1,), (1,)))


@pytest.mark.parametrize('uhf,fit', product((False, True), repeat=2))
def test_total_and_relative_gradients(uhf, fit):
    cases.derivative(uhf, fit, False, True)


@pytest.mark.parametrize('uhf', [False, True])
def test_reference_convention_only_shifts_the_initial_surface(uhf):
    mol, reference, core, frozen = cases.model(uhf)
    mf = reference(mol)[0]
    a = ions.solve(mf, 'ip', 3, core_orbitals=core, frozen=frozen,
                   correlate_core=False, include_double_core=False)
    kernel = (cases.uadc_grad if uhf else cases.radc_grad).kernel
    masked = kernel(a)
    restored = kernel(a, reference='all-active')
    exact = cases.control.full(mf, 'ip', frozen, mol.intor('int2e'), core=core)
    assert_allclose(masked.reference_energy, mf.e_tot+a.e_corr, atol=1.e-10, rtol=0.)
    assert_allclose(restored.reference_energy, mf.e_tot+exact.mp2, atol=1.e-10, rtol=0.)
    assert abs(restored.energy-masked.energy) > 1.e-6
    assert restored.omega == masked.omega
    assert_allclose(restored.gradient-restored.reference_gradient,
                    masked.gradient-masked.reference_gradient, atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('uhf', [False, True])
def test_all_holes_and_no_satellites(uhf):
    mf = radc_triplet.reference('hydrogen')
    if uhf:
        mf = mf.to_uhf()
    full = ions.solve(mf, 'ip', 4 if uhf else 2)
    cvs = ions.solve(mf, 'ip', len(full.E), ncvs=1)
    assert_allclose(cvs.E, full.E, rtol=0., atol=1.e-12)
    for left, right in zip(cvs.pole_groups, full.pole_groups, strict=True):
        assert_allclose(left.density(), right.density(), rtol=0., atol=1.e-11)
    opts = dict(ncvs=1, correlate_core=False, include_double_core=False)
    a = ions.solve(mf, 'ip', **opts)
    assert len(a.E) == a.dimension == (2 if uhf else 1)
    assert_allclose(a.E, -mf.mo_energy.flat[0], atol=1.e-12, rtol=0.)
    assert_allclose(a.e_corr, 0., atol=1.e-13)
    assert_allclose(a.pole_groups[0].pole_strength, 2., atol=1.e-12)
    with pytest.raises(ValueError, match='nroots'):
        ions.solve(mf, 'ip', a.dimension+1, **opts)


@pytest.mark.parametrize('uhf', [False, True])
def test_fixed_populations(uhf):
    mol, reference, core, frozen = cases.model(uhf)
    a = ions.solve(reference(mol)[0], 'ip', 3, core_orbitals=core, frozen=frozen,
                   correlate_core=False, include_double_core=False)
    state, = (uadc_population if uhf else adc_population).solve(a)
    assert state.method.startswith('CVS-IP')
    assert_allclose(state.dyson_density, a.pole_groups[0].density(), atol=1.e-10, rtol=0.)
    assert_allclose(state.pole_strength, a.P[0], atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('uhf,both', product((False, True), repeat=2))
def test_tracking_nonprefix_ions(uhf, both):
    mol, reference, core, frozen = cases.model(uhf)
    scanner = adc_ion_vibration.Scanner(
        (scf.UHF if uhf else scf.RHF)(mol), 'cvs-ip', nroots=3, core_orbitals=core,
        frozen=frozen, correlate_core=False, include_double_core=both, backend='cpu',
        verify_count=True, min_weight=.15)
    moved = mol.atom_coords()
    moved[1, 1] += 2.e-4
    for current in (mol, mol.set_geom_(moved, unit='Bohr', inplace=False)):
        energy, _ = scanner(current)
        mf = reference(current)[0]
        exact = cases.control.full(mf, 'ip', frozen, current.intor('int2e'), core=core,
                                   corr=False, both=both)
        assert scanner.result.channel == ('beta' if uhf else 'both')
        assert scanner.result.overlap > .999
        assert_allclose(energy, mf.e_tot+exact.mp2+exact.energy[0], atol=1.e-8, rtol=0.)
        d = scanner.result.dyson
        ref = exact.dyson[:, :, 0]
        assert_allclose(d[:, :, None]*d[:, None, :], ref[:, :, None]*ref[:, None, :],
                        atol=1.e-8, rtol=0.)
    scanner.correlate_core = True
    with pytest.raises(ValueError, match='changing'):
        scanner(mol)


def test_asymmetric_masks_and_spin_reversal():
    mf = uadc.reference()
    core = ([1], [3, 1])
    frozen = ((0, 2, 6), (0, 5))
    obj = ions.solve(mf, 'ip', 4, frozen=frozen, core_orbitals=core, include_double_core=False)
    assert obj.core_orbitals == ((1,), (1, 3))
    exact = cases.control.full(mf, 'ip', frozen, mf.mol.intor('int2e'),
                               core=core, both=False)
    cases.control.errors(mf, obj, exact)
    core[1].clear()
    assert obj.core_orbitals == ((1,), (1, 3))
    assert tuple(x.shape for x in obj.one_hole_weights()) == ((1, 4), (2, 4))


def test_cut_pair_and_invalid_inputs():
    water = cases.radc_cvs.reference()
    with pytest.raises(RuntimeError, match='spectral ranks'):
        ions.solve(water, 'ip', 2, max_roots=2, ncvs=1)
    for opts in (dict(correlate_core=1), dict(include_double_core=0)):
        with pytest.raises(TypeError, match='boolean'):
            ions.solve(water, 'ip', ncvs=1, **opts)
    for opts in (dict(ncvs=1, core_orbitals=[0]), dict(core_orbitals=[0, 0]),
                 dict(core_orbitals=[0], frozen=1), dict(ncvs=0),
                 dict(core_orbitals=[5]), dict(correlate_core=False),
                 dict(include_double_core=False)):
        with pytest.raises(ValueError):
            ions.solve(water, 'ip', **opts)
    radical = uadc.reference()
    for opts in (dict(ncvs=1, frozen=1), dict(ncvs=True), dict(ncvs=5),
                 dict(core_orbitals=([0], [])), dict(core_orbitals=([0], [4])),
                 dict(core_orbitals=([0], [1, 1])), dict(core_orbitals=(0, 1)),
                 dict(core_orbitals=([1], [1]), frozen=((), (1,)))):
        with pytest.raises(ValueError):
            ions.solve(radical, 'ip', **opts)
    with pytest.raises(ValueError, match='ip sector'):
        ions.solve(water, 'ea', ncvs=1)
