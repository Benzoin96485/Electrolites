"""Independent response, energy and field checks for direct RPA in solution."""
from dataclasses import replace
import json

import numpy as np
import pytest
from pyscf import scf

from benchmarks import rpa_pcm as archive
from benchmarks.rpa_pcm_derivatives import (AUX, CASES, DR, compare, differences,
                                            reference, solve)
from electrolites import solvent_corr
from electrolites.rpa import RPA


@pytest.mark.parametrize('label', ['rhf', 'uhf', 'smd-rhf', 'smd-uks'])
def test_energy_components_and_cache(label):
    """Use the bare HF energy at the solvated density and surface charges."""
    mf = reference(CASES[label])
    m = mf.mol
    initial = mf.with_solvent._intermediates['q'].copy()
    ref = scf.UHF(m) if m.spin else scf.RHF(m)
    dm = mf.make_rdm1()
    dm0 = dm.sum(axis=0) if m.spin else dm
    sol = mf.with_solvent
    direct = sol.copy()
    direct._intermediates = dict(sol._intermediates)
    field, _ = direct._get_vind(dm0)
    if CASES[label].model == 'SMD':
        field += float(direct.get_cds())
    r = RPA(mf, auxbasis=AUX, nw=60, x0=2.5).run()
    assert r._scf is not mf and r.field.pcm is not sol
    assert abs(r.e_hf - ref.energy_tot(dm) - field) < 2.e-9
    assert abs(r.e_corr - r.plasmon_energy()) < 2.e-9
    assert abs(r._scf.energy_tot(dm) - mf.e_tot) < 2.e-9
    for relaxed in (True, False):
        density = r.make_rdm1(relaxed)
        trace = np.einsum('...ij,ij->...', density, mf.get_ovlp())
        np.testing.assert_allclose(trace, m.nelec if m.spin else m.nelectron, atol=2e-9, rtol=0)
    g = r.gradient(grid_response=True)
    assert abs(g.sum(axis=0)).max() < 2.e-9
    np.testing.assert_array_equal(mf.with_solvent._intermediates['q'], initial)
    assert mf.with_solvent is sol
    assert not {'prel', 'gam', 'w'}.intersection(r._ints)


@pytest.mark.parametrize('label', ['rhf', 'uhf', 'rks', 'uks', 'meta',
                                   'smd-rhf', 'smd-rks', 'smd-uks'])
def test_relaxed_derivatives(label):
    d, g, _, _ = compare(label, basis='6-31g', level=1)
    assert max(abs(g.sum(0))) < 2.e-9
    assert abs(d[0, -1]) < 1.e-7
    assert abs(d[1, -1]) < 2.e-7


def test_vacuum_limit_and_reset():
    c = CASES['rhf']
    mf = reference(c)
    r = RPA(mf, auxbasis=AUX, frozen=1).run()
    original = r.e_tot
    r.gradient()
    with pytest.raises(ValueError, match='reset and reconverge'):
        r.reset(mf.mol.copy())
    mf.reset()
    mf.with_solvent.eps = 1.
    mf.kernel()
    assert mf.converged
    assert r.reset() is r and r.de is None and r.e_hf is None
    a = r.run()
    b = RPA(reference(replace(c, model='vac')), auxbasis=AUX, frozen=1).run()
    assert abs(a.e_tot-original) > 1.e-4
    assert abs(a.e_tot-b.e_tot) < 2.e-9
    np.testing.assert_allclose(a.gradient(), b.gradient(), atol=2.e-8, rtol=0)
    np.testing.assert_allclose(a.make_rdm1(), b.make_rdm1(), atol=2.e-8, rtol=0)


def test_response_field_once():
    mf = reference(CASES['uhf'])
    r = RPA(mf, auxbasis=AUX).run()
    # Passing an already wrapped reference must give the same gradient.
    wrapped = RPA(solvent_corr.in_field(mf), auxbasis=AUX).run()
    assert abs(r.e_tot - wrapped.e_tot) < 1.e-12
    np.testing.assert_allclose(wrapped.gradient(), r.gradient(), atol=2e-10, rtol=0)
    # Charge response cancels exactly for equal, opposite spin perturbations.
    d = mf.make_rdm1()
    x = np.array([d[0], -d[0]])
    a = mf.undo_solvent().gen_response(hermi=1)
    b = r._scf.gen_response(hermi=1)
    np.testing.assert_allclose(a(x), b(x), atol=2e-11, rtol=0)
    v = r.field.linear(d.sum(axis=0))
    assert np.linalg.norm(v) > 1e-6
    np.testing.assert_allclose(b(d)-a(d), [v, v], atol=2e-11, rtol=0)


@pytest.mark.parametrize('scales', [(0., 0.), (1., 1.)])
def test_smd_mp2(scales):
    def run(step):
        mf = reference(CASES['smd-rhf'], step=step)
        return solvent_corr.MP2(mf, AUX, c_os=scales[0], c_ss=scales[1]).run()
    r = run(0.)
    g = r.gradient()
    if not any(scales):
        mf = r._solvent_ref
        assert abs(r.e_tot-mf.e_tot) < 1.e-12
        np.testing.assert_allclose(g, mf.nuc_grad_method().kernel(), atol=2.e-8, rtol=0)
    d = differences(lambda h: run(h).e_tot, .001)
    assert abs((g*DR).sum()-d[-1]) < 1.e-7


def test_restrictions():
    mf = reference(CASES['rhf'])
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        RPA(mf)
    mf.converged = True
    mf.with_solvent.frozen = True
    with pytest.raises(ValueError, match='frozen reaction field'):
        RPA(mf)
    mf.with_solvent.frozen = False
    mf.with_solvent.method = 'unimplemented'
    with pytest.raises(NotImplementedError, match='solvent model'):
        RPA(mf)
    r = solve('smd-rhf', field=.0001)
    with pytest.raises(NotImplementedError, match='modified core Hamiltonian'):
        r.gradient()


def test_archive_and_generated_inputs(tmp_path):
    data = json.loads(archive.DATA.read_text())
    assert set(data['cases']) == set(archive.NAMES)
    archive.write(tmp_path)
    for d, key, model in archive.paths(tmp_path):
        assert (d/'calc.inp').read_text() == archive.deck(key, model)
        row = data['cases'][key][model]
        assert len(row['gradient']) == 9 and len(row['dipole']) == 3
        assert abs(row['e_tot']-row['e_hf']-row['e_corr']-row['e_cds']) < 2e-11
        assert ('cds_gradient' in row) == (model == 'smd')
        assert ('dielectric' in row) == (model != 'vac')


@pytest.mark.parametrize('key', ['water HF', 'NH2 HF'])
def test_matched_orca_cavity(key):
    for model in ['cpcm', 'smd']:
        errors = archive.compare(key, model)
        assert abs(errors['area']) < 3.e-6
        assert abs(errors['e_tot']) < 1.e-8
        assert abs(errors['dielectric']) < 1.e-8
        assert abs(errors['dipole']).max() < 3.e-8
        assert abs(errors['gradient']).max() < 2.e-8


def test_smd_double_hybrid_reuses_parent_only_once():
    from pyscf import gto
    from pyscf.solvent import smd

    mol = gto.M(atom='H 0 0 0; F 0 0 .95', basis='6-31g', verbose=0)
    pcm = smd.SMD(mol)
    pcm.solvent = 'water'
    dh = solvent_corr.double_hybrid(mol, solvent=pcm, grid_level=1, ri_auxbasis=AUX).run()
    assert dh.field.e_cds != 0.
    assert dh._solvent_ref.with_solvent is pcm
    assert abs(dh.e_tot - dh._solvent_ref.e_tot - dh.e_os - dh.e_ss) < 1.e-11
    old = dh.field
    assert dh.reset() is dh and dh.field is not old
    assert dh.e_os is dh.e_ss is dh.e_corr is dh.e_ref is None


@pytest.mark.parametrize('name', ['water TPSS_W1', 'water PBE'])
def test_orca_grid_controls(name):
    """Each response grid controls the derivative of the same SCF energy."""
    from benchmarks import rpa_pcm_grid as grid

    jobs = list(grid.decks(name))
    assert len(jobs) == len({(key, tag) for key, tag, _ in jobs}) == 89
    assert len({inp for _, _, inp in jobs}) == len(jobs)
    for model in grid.SOLVENTS:
        a, b, c, d = [grid.inputs(model, tag, name) for tag in grid.GRIDS]
        assert a['e_tot'] == c['e_tot']
        assert b['e_tot'] == d['e_tot']
        assert a['e_tot'] != b['e_tot']

        def slope(record, key, h):
            vals = [record[key+str(j)] for j in grid.STEPS]
            return grid.d4(vals, h)

        default = -slope(a, 'f', grid.F)
        refined = -slope(d, 'f', grid.F)
        assert abs(default - a['dipole'][2]) > 1.e-6
        assert abs(default - c['dipole'][2]) < 6.e-8
        assert abs(refined - d['dipole'][2]) < 6.e-8
        assert abs(slope(d, 'h', grid.H) - d['gradient'][5]) < 5.e-8
        if model == 'smd':
            assert abs(slope(d, 's', grid.SMALL) - d['gradient'][2]) < 1.e-7
        else:
            assert abs(slope(d, 'z', grid.H) - d['gradient'][2]) < 1.e-7
        if name == 'water TPSS_W1':
            assert abs(slope(a, 'h', grid.H) - a['gradient'][5]) > 1.e-5
