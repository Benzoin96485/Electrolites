"""ECP shells, convergence and independent checks of the stockholder fit."""
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import dft, gto, scf
from pyscf.data.elements import ELEMENTS
import pytest

from benchmarks import hirshfeld_heavy as heavy, mbis_audit, mbis_ecp
from electrolites import stockholder as st


def _atoms(z, core):
    return SimpleNamespace(natm=len(z), atom_charges=lambda: np.subtract(z, core),
                           atom_pure_symbol=lambda i: ELEMENTS[z[i]],
                           atom_nelec_core=lambda i: core[i])


@pytest.mark.parametrize('z,core,principal,counts', [
    (11, 10, [3], [1]),
    (26, 18, [3, 4], [6, 2]),
    (29, 10, [3, 4], [18, 1]),
    (29, 28, [4], [1]),
    (37, 28, [4, 5], [8, 1]),
    (46, 28, [4], [18]),
    (53, 28, [4, 5], [18, 7]),
    (53, 46, [5], [7]),
    (56, 46, [5, 6], [8, 2]),
    (79, 60, [5, 6], [18, 1]),
    (80, 60, [5, 6], [18, 2]),
    (92, 78, [5, 6, 7], [3, 9, 2]),
])
def test_shell_occupations(z, core, principal, counts):
    # Include an all-electron H plus the same heavy center with no ECP.
    mol = _atoms([1, z, z], [0, core, 0])
    owner, n, width, label = st._mbis_shells(mol)
    assert_array_equal(np.bincount(owner, n), mol.atom_charges())
    assert_array_equal(label[owner == 1], principal)
    assert_array_equal(n[owner == 1], counts)
    assert_allclose(width[owner == 1], width[owner == 2][np.array(principal)-1])
    assert_allclose(n[owner == 2], st._initial_shells([z])[1])


@pytest.mark.parametrize('z,core', [(53, 13), (63, 51), (61, 60), (125, 60)])
def test_refuse_unknown_or_inconsistent_core(z, core):
    with pytest.raises(NotImplementedError, match='MBIS'):
        st._mbis_shells(_atoms([z], [core]))


def test_proportions_even_when_all_exponentials_underflow():
    radius = np.array([[1000., 1501.], [1000., 750.]])
    x, logs = st._slaters(radius, np.array([2., 1.]), np.array([.5, .5]), np,
                          log_density=True)
    assert_allclose(x[:, 0], [2/3, 1/3], atol=1e-12)
    assert_allclose(x[:, 1], [0., 1.])
    assert_allclose(logs, [-2000+np.log(3/np.pi), -1500-np.log(np.pi)], atol=1e-12)


@pytest.mark.parametrize('name', ['n2', 'cl2', 'i2m'])
def test_converge_beyond_charge_invariance(name):
    mol = heavy.molecule(name)
    mf = heavy.converge(mol)
    with pytest.raises(RuntimeError, match='did not converge'):
        st.mbis(mf, level=2, max_cycle=5)
    x = st.mbis(mf, level=2, tol=1e-10)
    other = mbis_audit.symmetry(name, level=2, dm=mf.make_rdm1())
    early = other['steps'][1]
    opt = other['minimum']
    assert abs(early['population']-x['population'][0]) < 2e-6
    assert abs(early['valence']-x['valence_population'][0]) > .1
    assert x['mbis_objective'] < early['objective_before']
    assert_allclose(x['mbis_objective'], opt['objective'], atol=1e-8, rtol=0.)
    assert_allclose(x['shell_population'], opt['populations'], atol=3e-6, rtol=0.)
    assert_allclose(x['shell_width'], opt['widths'], atol=1e-6, rtol=0.)
    assert_allclose(x['dipole'][0, 2], opt['dipole_z'], atol=2e-7)


def test_diffuse_valence_and_unstable_coalescence():
    mf = heavy.converge(heavy.molecule('baf'))
    audit = mbis_audit.diffuse('baf', level=2, dm=mf.make_rdm1())
    assert audit['curvature'] < -2.
    assert_allclose(audit['curvature'], audit['numerical'], atol=4e-5)
    assert audit['single']['objective']-audit['split']['objective'] > .1
    assert abs(audit['single']['populations'][0]-sum(audit['split']['populations'][:2])) > .03
    x = st.mbis(mf, level=2, tol=1e-9)
    assert not x['valence_coalesced'].any()
    assert_allclose(x['mbis_objective'], audit['split']['objective'], atol=1e-7, rtol=0.)
    assert_allclose(x['shell_population'], audit['split']['populations'], atol=5e-6, rtol=0.)


@pytest.mark.parametrize('name', ['rbcl', 'auh', 'agoh'])
def test_coalesced_shells_and_likelihood_curvature(name):
    mf = heavy.converge(heavy.molecule(name))
    x = st.mbis(mf, level=2, tol=1e-10, mbis_restart=False)
    assert x['valence_coalesced'][0] and not x['valence_coalesced'][1:].any()
    assert_allclose(x['valence_group_population'], x['population'] *
                    x['valence_coalesced'] + x['valence_population'] * ~x['valence_coalesced'],
                    rtol=0., atol=1e-8)
    # At equal widths and a fixed point, the integrated 1st radial moment
    # is 3*N*sigma. The second moment is minus the quadrupole trace.
    sigma = x['valence_width'][0]
    curve = 12*x['population'][0] + np.trace(x['quadrupole'][0])/sigma**2
    assert curve > 0.
    assert_allclose(x['shell_split_curvature'][x['shell_atom'] == 0].sum(), curve, atol=2e-6)


@pytest.mark.parametrize('name', ['agoh', 'srf', 'hi', 'csi'])
def test_joint_integration_and_independent_slater_moments(name, monkeypatch):
    mf = heavy.converge(heavy.molecule(name))
    mol = mf.mol
    g = dft.gen_grid.Grids(mol).set(level=2).build(with_non0tab=False)
    calls = []
    evaluate = st._ao_evaluator(np)

    def count(mol, coords):
        calls.append(len(coords))
        return evaluate(mol, coords)

    monkeypatch.setattr(st, '_ao_evaluator', lambda xp: count)
    data = st.analyze(mf, grids=g, block_size=7033, tail_bounds=True)
    assert sum(calls) == len(g.coords)
    ref, x = data['hirshfeld'], data['mbis']
    assert abs(sum(x['charges'])-mol.charge+x['electron_error']) < 1e-10
    assert abs(sum(x['spin'])-mol.spin-x['spin_error']) < 1e-10
    assert x['electrons'] == ref['electrons']
    assert x['total_spin'] == ref['total_spin']
    assert_allclose(mol.atom_charges()-x['charges'], x['population'], atol=1e-11)
    assert_allclose(x['population'], np.bincount(x['shell_atom'], x['shell_population']),
                    atol=3e-8, rtol=0.)
    # Rebuild an independent unshifted Slater mixture and integrate direct
    # contractions of the occupied orbitals, including all xyz permutations.
    ao = mol.eval_gto('GTOval_sph', g.coords)
    if mol.spin:
        a, b = [(ao@c)**2 @ occ for c, occ in zip(mf.mo_coeff, mf.mo_occ)]
    else:
        a = b = .5*((ao@mf.mo_coeff)**2 @ mf.mo_occ)
    xyz = g.coords[None]-mol.atom_coords()[:, None]
    r = np.linalg.norm(xyz, axis=2)
    s = x['shell_width']
    y = np.exp(-r[x['shell_atom']]/s[:, None])
    y *= (x['shell_population']/(8*np.pi*s**3))[:, None]
    pro = np.array([y[x['shell_atom'] == i].sum(axis=0) for i in range(mol.natm)])
    total = pro.sum(axis=0)
    w = g.weights*(a+b)
    mask = total > 0.
    assert np.abs(w[~mask]).sum() < 1e-13
    assert_allclose(x['mbis_objective'], x['shell_population'].sum() -
                    w[mask]@np.log(total[mask]), atol=1e-10, rtol=0.)
    pro[:, mask] /= total[mask]
    assert_allclose(x['spin'], pro@(g.weights*(a-b)), atol=1e-10)
    assert_allclose(x['radial3'], (pro*r**3)@w, atol=1e-10)
    assert_allclose(x['dipole'], -np.einsum('ag,agi,g->ai', pro, xyz, w), atol=1e-10)
    assert_allclose(x['quadrupole'], -np.einsum('ag,agi,agj,g->aij', pro, xyz, xyz, w), atol=1e-10)
    assert_allclose(x['octupole'], -np.einsum('ag,agi,agj,agk,g->aijk', pro, xyz, xyz, xyz, w),
                    atol=1e-10)


def test_lanl2dz_and_rotated_molecule():
    mol = gto.M(atom='Cu 0 0 0; H .3 .2 1.54', basis='lanl2dz', ecp={'Cu': 'lanl2dz'}, verbose=0)
    mf = heavy.converge(mol)
    g = dft.gen_grid.Grids(mol).set(level=1).build(with_non0tab=False)
    p, shift = [2, 0, 1], np.array([2.1, -1.8, .57])
    rot = mol.set_geom_(mol.atom_coords()[:, p]+shift, unit='Bohr', inplace=False)
    rotated = scf.RHF(rot).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    x = st.mbis(mf, grids=g)
    y = st.mbis(rotated, grids=SimpleNamespace(coords=g.coords[:, p]+shift, weights=g.weights))
    assert_array_equal(x['shell_principal'], [3, 4, 1])
    for key in ('charges', 'shell_population', 'shell_width', 'radial3',
                'dipole', 'quadrupole', 'octupole'):
        ref = x[key]
        for axis in range(1, ref.ndim):
            ref = ref.take(p, axis=axis)
        assert_allclose(y[key], ref, atol=3e-6, rtol=0.)


def test_archive_has_the_expected_protocols():
    data = json.loads(mbis_ecp.DATA.read_text())
    expected = list(mbis_ecp.cases())
    assert len(expected) == sum(map(len, data['cases'].values()))
    assert data['axes'] == mbis_ecp.AXES
    for group, name, acc, threshold, field in expected:
        x = data['cases'][group][name]
        assert x['threshold'] == float(threshold)
        assert f'IntAcc {acc} ' in mbis_ecp.deck(name, acc, threshold, field, group=group)
        assert_allclose(sum(x['charges']), heavy.SYSTEMS[name][0]-x['electron_error'], atol=5e-9)
        assert_allclose(sum(x['spin']), heavy.SYSTEMS[name][1]-1+x['spin_error'], atol=5e-9)
    for name in ('n2', 'cl2', 'i2m'):
        case = data['cases']
        q = case['field/0.0'][name]
        assert q['iterations'] <= 5
        ref = [case['field/'+str(f)][name]['valence_population'][0] for f in (1e-4, -1e-4)]
        assert abs(np.mean(ref)-q['valence_population'][0]) > .1


def test_threshold_controls_change_the_shell_solution():
    cases = json.loads(mbis_ecp.DATA.read_text())['cases']
    for name, acc in (('baf', 6.5), ('lao-tight', 5.), ('lao-tight', 9.)):
        a = cases[f'acc/{acc}'][name]
        b, c = (cases[f'cut/{th}/{acc}'][name] for th in ('1e-10', '1e-12'))
        assert a['iterations'] < 100 < b['iterations'] < c['iterations']
        assert abs(a['charges'][0] - c['charges'][0]) > .025
        assert a['valence_population'][0] > 6.
        assert c['valence_population'][0] < 1.
        for key in ('charges', 'valence_population', 'valence_width'):
            assert_allclose(b[key], c[key], atol=2e-6, rtol=0.)


@pytest.mark.parametrize('xc', ['PBE', 'PBE0'])
def test_dft_controls_distinguish_grid_and_state(xc):
    cases = json.loads(mbis_ecp.DATA.read_text())['cases']
    varied = [f'grid/{acc}/{xc}' for acc in (5., 9., 12.)]
    for group in varied:
        acc = float(group.split('/')[1])
        inp = mbis_ecp.deck('hgcl2', acc, '1e-8', 0., group=group)
        assert f'RKS {xc} ' in inp and ' Stab' not in inp
    rows = [cases[group]['hgcl2'] for group in [xc, *varied]]
    assert np.ptp([row['hirshfeld_charges'][1] for row in rows]) > .004
    assert np.ptp([row['charges'][1] for row in rows]) < 4e-7
    for name in ('lao', 'baf'):
        group = 'stab/'+xc
        inp = mbis_ecp.deck(name, 7.5, '1e-8', 0., group=group)
        assert f'UKS {xc} ' in inp and ' Stab' in inp
        assert cases[group][name]['stability'] > 0.


def test_diffuse_trial_preserves_mass_and_radius():
    initial = np.array([1., 3., 2., 8., 15., 1.])
    widths = np.array([.5, .72, .7200001, .2, .3, .3])
    n, w = st._diffuse_start(initial, widths, np.array([2, 5]), np)
    assert_array_equal(n[[0, 3]], initial[[0, 3]])
    assert_array_equal(w[[0, 3]], widths[[0, 3]])
    for start in (1, 4):
        sl = slice(start, start+2)
        assert_allclose(n[sl].sum(), initial[sl].sum(), atol=1e-15)
        assert_allclose(n[sl]@w[sl], initial[sl]@widths[sl], atol=1e-15)
        assert w[start+1] > 3*w[start] > 0.


@pytest.mark.parametrize('name', ['rbcl', 'auh', 'cdh2', 'hgcl2', 'rbh-ae'])
def test_restart_beyond_a_local_minimum(name):
    mf = heavy.converge(heavy.molecule(name))
    base = st.mbis(mf, level=2, tol=1e-9, mbis_restart=False)
    final = st.mbis(mf, level=2, tol=1e-9)
    assert base['valence_coalesced'].any()
    assert set(final['trial_objectives']) == {'neutral', 'diffuse'}
    assert_allclose(final['trial_objectives']['neutral'], base['mbis_objective'], atol=1e-11)
    other = mbis_audit.alternative(name, 2, None, base, dm=mf.make_rdm1())
    assert_allclose(final['mbis_objective'], other['objective'], atol=1e-9, rtol=0.)
    assert_allclose(final['charges'], other['charges'], atol=2e-6, rtol=0.)
    if name == 'hgcl2':
        assert final['mbis_start'] == 'neutral'
        assert final['valence_coalesced'][1]
        assert_allclose(final['valence_group_population'][1], final['population'][1], atol=1e-8)
    else:
        assert final['mbis_start'] == 'diffuse'
        assert not final['valence_coalesced'].any()
        assert final['mbis_objective'] < base['mbis_objective']-1e-4
        assert max(abs(final['charges']-base['charges'])) > .001


def test_trial_limits_and_guards():
    mf = heavy.converge(heavy.molecule('auh'))
    with pytest.warns(RuntimeWarning, match='diffuse trial did not converge'):
        kept = st.mbis(mf, level=2, max_cycle=100)
    assert kept['mbis_start'] == 'neutral'
    assert kept['trial_iterations']['diffuse'] == 100
    assert kept['trial_objectives']['diffuse'] is None
    with pytest.raises(ValueError, match='mbis_restart'):
        st.mbis(mf, mbis_restart='no')
    with pytest.raises(ValueError, match='mbis_restart'):
        st.hirshfeld(mf, mbis_restart=False)


def test_pbe_density_with_two_distinct_minima():
    mol = heavy.molecule('baf')
    mf = dft.UKS(mol, xc='PBE')
    mf.grids.level = 3
    mf.run(conv_tol=1e-11, conv_tol_grad=3e-7)
    base = st.mbis(mf, level=3, mbis_restart=False)
    new = st.mbis(mf, level=3)
    assert base['valence_coalesced'][0]
    assert (base['shell_split_curvature'][:2] > 0).all()
    assert new['mbis_start'] == 'diffuse'
    assert not new['valence_coalesced'][0]
    assert base['mbis_objective']-new['mbis_objective'] > .04
    assert abs(base['charges'][0]-new['charges'][0]) > .015


def test_orientation_uses_one_azimuth_for_both_atoms_and_all_ranks():
    def moments(xyz):
        return {key: np.column_stack([np.prod(xyz[:, list(map('xyz'.index, label))], axis=1)
                                      for label in labels.split()])
                for key, labels in mbis_ecp.AXES.items()}

    xyz = np.array([[.2, -.8, .4], [-1.2, .2, .1]])
    c, s = np.cos(.8), np.sin(.8)
    a = moments(xyz)
    b = moments(xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]))
    audit = mbis_audit.orientation(a, b)
    assert_allclose(audit['degrees'], np.degrees(.8), atol=1e-13)
    assert min(audit['raw'].values()) > .1
    assert max(audit['aligned'].values()) < 1e-14
    # A discrepancy on O must survive the rotation fitted on Pb.
    b['octupole'][1, -1] += .3
    assert_allclose(mbis_audit.orientation(a, b)['aligned']['octupole'], .3, atol=1e-14)
    with pytest.raises(ValueError, match='undefined azimuth'):
        mbis_audit.orientation(a, moments(np.zeros_like(xyz)))
    with pytest.raises(ValueError, match='invalid PbO'):
        mbis_audit.orientation(a, dict(b, dipole=np.zeros(2)))
