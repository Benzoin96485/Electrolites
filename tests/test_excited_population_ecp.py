"""Atomic populations of scalar-ECP TDA and full response roots."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf
from pyscf.tdscf.rks import TDDFT

from benchmarks import excited_population_ecp as native, utd_population_fd
from benchmarks.triplet_grad import _polish
from electrolites import excited_population as ep, soc_td, stockholder
from test_magnetic_ecp import LOCAL, CHANNELS

METHODS = ('mulliken', 'lowdin', 'hirshfeld')


def compact(spin):
    """Asymmetric seven-AO numerical core, without assuming a chemical ground state."""
    return gto.M(atom='N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529', spin=spin,
                 charge=1-spin, basis='sto-3g', ecp={'N': [2, [LOCAL]+CHANNELS]}, verbose=0)


def sample(mol, xc, tda, triplet=False, frozen=None, field=0.):
    if mol.spin:
        return utd_population_fd._solve(mol, xc or 'uhf', tda, frozen, 0, field)
    mf = scf.RHF(mol) if not xc else dft.RKS(mol, xc=xc)
    if xc:
        mf.grids.level = 0
        mf.small_rho_cutoff = 0.
    h = mf.get_hcore()+field
    mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=160)
    assert mf.converged
    _polish(mf, tol=2.e-12)
    td = mf.TDA() if tda else (TDDFT(mf) if xc else mf.TDHF())
    td.singlet = not triplet
    n = mol.nelectron//2
    soc_td._dense(td, n, mol.nao-n, tda, 4, np, 1.e-9)
    return td


@pytest.mark.parametrize('name', [label for label, _ in native.inputs()])
def test_ecp_population_orca(name):
    td = native.solve(name)
    with np.load(native.DATA) as data:
        refs = json.loads(str(data['cases']))
        assert {k: v['input'] for k, v in refs.items()} == dict(native.inputs())
        for model in ('orca7', 'valence_hf'):
            diff = native.compare(td, data, name, proatoms=model)
            # Native Hg ECP precision differs from the default PySCF table.
            scf_error = diff.pop('scf')
            if name in ('hgh2-tda', 'hgh2-rpa'):
                assert 6.e-8 < scf_error < 6.2e-8
            else:
                assert scf_error < 1.e-9
            assert diff.pop('excitation') < 1.e-9
            assert diff.pop('dipole') < 4.e-7
            assert max(diff.values()) < 1.e-7
    a = ep.analyze(td, methods='hirshfeld', relaxed=True, level=5)['hirshfeld']
    assert a['proatoms'] == 'orca7'
    assert_allclose(a['charges'].sum(), td.mol.charge, atol=2.e-7, rtol=0.)
    assert_allclose(a['spin'].sum(), td.mol.spin, atol=2.e-7, rtol=0.)


def test_mercury_rounding():
    with np.load(native.DATA) as data:
        refs = json.loads(str(data['cases']))
        for name in ('hgh2-tda', 'hgh2-full-tda', 'hgh2-rounded-tda'):
            ref = refs[name]
            mf = scf.RHF(native.molecule(name))
            errors = native.component_errors(mf, data[name+'_ground'], ref['components'])
            if name == 'hgh2-tda':
                assert 6.e-8 < errors[1] < 6.3e-8
            else:
                assert abs(errors[1]) < 1.e-9
            assert max(abs(errors[[0, 2]])) < 1.e-9
        assert abs(refs['hgh2-rounded-tda']['scf']-refs['hgh2-tda']['scf']) < 1.e-11
        assert_allclose(data['hgh2-rounded-tda_relaxed'], data['hgh2-tda_relaxed'],
                        atol=1.e-9, rtol=0.)


def site_matrix(mol, model, grid):
    """Independent integration of a fixed local atom-weight operator."""
    coords = grid.coords
    ao = dft.numint.eval_ao(mol, coords)
    _, evaluate = stockholder._hirshfeld_weights(mol, mol.atom_coords(), model, np)
    w = evaluate(ao, coords)[0]*grid.weights
    return ao.T @ (w[:, None]*ao)


@pytest.mark.parametrize('spin,xc,tda,triplet,frozen,model', [
    (0, None, True, False, None, 'orca7'),
    (0, None, False, True, None, 'valence_hf'),
    (0, 'pbe0', False, False, None, 'orca7'),
    (0, 'tpss', True, True, None, 'valence_hf'),
    (1, 'pbe', True, False, None, 'orca7'),
    (1, 'pbe0', False, False, None, 'valence_hf'),
    (1, 'pbe0', True, False, 1, 'orca7'),
    (1, 'tpss', False, False, None, 'valence_hf')])
def test_local_fields(spin, xc, tda, triplet, frozen, model):
    mol = compact(spin)
    grid = dft.gen_grid.Grids(mol)
    grid.level = 1
    grid.radi_method = dft.radi.gauss_chebyshev
    grid.build(with_non0tab=False)

    def solve(field):
        return sample(mol, xc, tda, triplet, frozen, field)

    td = solve(0.)
    x = ep.analyze(td, relaxed=True, methods=METHODS, grids=grid, proatoms=model)
    s = td._scf.get_ovlp()
    ground = stockholder.hirshfeld(td._scf, grids=grid, proatoms=model)
    p = x['hirshfeld']
    assert_allclose(p['ground_charges'], ground['charges'], atol=1.e-11, rtol=0.)
    assert_allclose(p['ground_spin'], ground['spin'], atol=1.e-11, rtol=0.)
    for method in METHODS:
        q = x[method]
        assert_allclose(q['charges']-q['ground_charges'], q['delta_charges'], atol=1.e-12)
        assert_allclose(q['spin']-q['ground_spin'], q['delta_spin'], atol=1.e-12)
        assert_allclose(q['detachment']-q['attachment']+q['orbital_response_charges'],
                        q['delta_charges'], atol=1.e-12)
        assert_allclose(q['attachment_spin']-q['detachment_spin']+q['orbital_response_spin'],
                        q['delta_spin'], atol=1.e-12)
    op = site_matrix(mol, model, grid)
    tests = [(op, mol.atom_charge(0)-p['charges'][0])]
    if spin:
        tests.append((np.stack((op, -op)), p['spin'][0]))

    def transition(root):
        t = ep.densities(root)['transition']
        return t/np.sqrt(np.sum(t*(s@t@s)))

    metric = s@transition(td)@s
    for field, predicted in tests:
        energies = []
        for h in (2.e-4, -2.e-4, 1.e-4, -1.e-4):
            trial = solve(h*field)
            assert abs(np.sum(metric*transition(trial))) > .99
            energies.append(trial._scf.e_tot+trial.e[0])
        a, b, c, d = energies
        finite = (8*(c-d)-(a-b))/(12.e-4)
        print('field', spin, xc, tda, triplet, frozen, field.ndim, abs(finite-predicted))
        assert_allclose(finite, predicted, atol=3.e-7, rtol=0.)


def test_population_boundary(monkeypatch):
    from electrolites import _td_response
    td = sample(compact(0), None, True)
    # The generic TD nuclear response remains gated independently.
    with pytest.raises(NotImplementedError, match='all-electron'):
        _td_response.solve(td, 1)
    with pytest.raises(NotImplementedError, match='all-electron'):
        ep.analyze(td, methods='hirshfeld', proatoms='spherical_hf')
    with monkeypatch.context() as m:
        m.setattr(td._scf.mol, 'has_ecp_soc', lambda: True)
        with pytest.raises(NotImplementedError, match='spin-orbit'):
            ep.analyze(td)
    for attr in ('with_solvent', 'with_x2c'):
        with monkeypatch.context() as m:
            m.setattr(td._scf, attr, object(), raising=False)
            with pytest.raises(NotImplementedError, match='vacuum'):
                ep.densities(td, relaxed=True)
    with monkeypatch.context() as m:
        m.setattr(td._scf, 'with_df', object(), raising=False)
        with pytest.raises(NotImplementedError, match='conventional'):
            ep.densities(td, relaxed=True)


@pytest.mark.parametrize('spin,triplet', [(0, False), (0, True), (1, False)])
def test_population_phase_and_weight(spin, triplet):
    td = sample(compact(spin), 'pbe0', False, triplet)
    opts = dict(methods=METHODS, relaxed=True, level=5, block_size=3017)
    a = ep.analyze(td, **opts)
    x, y = td.xy[0]
    td.xy[0] = ((tuple(-v for v in x), tuple(-v for v in y)) if spin else (-x, -y))
    b = ep.analyze(td, **opts)
    assert a['weight'] > 1.
    for method in METHODS:
        tol = 3.e-6 if method == 'hirshfeld' else 1.e-12
        p = a[method]
        for key in ('attachment', 'detachment'):
            assert_allclose(p[key].sum(), a['weight'], atol=tol, rtol=0.)
        for key in ('delta_charges', 'delta_spin', 'transition', 'transition_spin'):
            assert_allclose(p[key].sum(), 0., atol=tol)
        if triplet:
            assert_allclose(p['transition'], 0., atol=1.e-14)
        for key, value in p.items():
            if key != 'proatoms':
                expected = -value if key.startswith('transition') else value
                assert_allclose(b[method][key], expected, atol=1.e-12, rtol=0.)
