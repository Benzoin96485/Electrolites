"""Device RI, CC and ledger checks for doublet HFLD NEV-PNOs."""
import json

import numpy as np
import pytest
from pyscf import gto, scf

cp = pytest.importorskip('cupy')
if not cp.is_available():
    pytest.skip('requires a CUDA device', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from benchmarks.hfld_led import two_fragment_input  # noqa: E402
from benchmarks.hfld_nev import ARCHIVE, deck, inputs, solve, summary  # noqa: E402
from benchmarks.hfld_qro import inputs as qro_inputs  # noqa: E402
from electrolites.hfld import HFLD  # noqa: E402


@pytest.mark.parametrize('name,empty', [('water_oh_fixed', 0), ('normal_loose', 2),
                                        ('water_shift', 1), ('weak', 0), ('weakonly', 0)])
def test_device_pair_model(name, empty):
    mf, groups, opts = inputs(name)
    model = HFLD(mf.to_gpu(), groups, strong_model='pair_domain', led=True,
                 qro_fock='spin_blocks', pair_density='nev_doublet', uhf_stability=None, **opts)
    model.kernel()
    s = model.solver
    assert s.hfld_nev and isinstance(s.J2c, cp.ndarray)
    assert abs(model.hf_led.energy-model.e['determinant']) < 1e-10
    np.testing.assert_array_equal(model.electrons, [[5, 5], [5, 4]])
    assert abs(model.e_tot-mf.e_tot-model.e_corr) < 1e-11
    assert abs(model.weak.sum()-sum(p.weak for p in s.nev_pairs.values())) < 1e-12
    # Interoperate with the public atom partition and grid density.
    from electrolites import adld
    a = adld.local(model)
    assert abs(a.energy - model.e_corr) < 1e-12
    np.testing.assert_allclose(a.fragments(groups), model.dispersion, rtol=0., atol=1e-12)
    xyz = mf.mol.atom_coords()
    v = adld.interaction_density(model, xyz)
    ref = (mf.mol.eval_gto('GTOval', xyz) @ s.orb.C_lmo)**2 @ a.details['orbital_energies']
    np.testing.assert_allclose(v, ref, atol=1e-12, rtol=0.)
    info = summary(s, {})
    archive = json.loads(ARCHIVE.read_text())
    ref = archive[name]
    assert len([p for p in s.nev_pairs.values() if not p.rank]) == empty
    if name == 'weakonly':
        assert s.fragment_plan.weak_only
        assert abs(model.e_corr-sum(archive['water_oh_fixed']['fine']['pao'])) < 3e-10
        assert model.e['strong'] == 0.
        return

    for key in ('ij', 'ip'):
        np.testing.assert_allclose(info[key], ref[key], rtol=0, atol=1e-6)
    np.testing.assert_allclose(info['pno'], ref['fine']['pno'], rtol=0, atol=3e-10)
    z = sum(info['zero'])
    if empty:
        assert z < -5e-6
    assert abs(model.weak.sum()-ref['energy']['weak']-z) < 1e-10
    assert abs(model.e_corr-ref['energy']['dispersion']-z) < 1e-7
    assert abs(model.excitations.singles.sum()-ref['energy']['singles']) < 1e-7
    assert abs(model.excitations.pairs[0, 1]-ref['energy']['strong']) < 2e-7


def test_device_somo_sign_and_ld():
    mf, groups, opts = inputs('water_oh_fixed')
    model = HFLD(mf.to_gpu(), groups, strong_model='pair_domain', led=True,
                 qro_fock='spin_blocks', pair_density='nev_doublet', nev_somo='removal',
                 uhf_stability=None, **opts)
    model.kernel()
    summary_gpu = summary(model.solver, {})
    assert model.nev_somo == summary_gpu['nev_somo'] == 'removal'
    assert summary_gpu['pp_rank'] == 19 and summary_gpu['pp_positive'] == 6
    ref = json.loads(ARCHIVE.read_text())['water_oh_fixed']
    assert abs(summary_gpu['pp'] - ref['pp']) < 1e-10
    assert abs(model.weak.sum() - ref['energy']['weak']) < 1e-10
    assert 1.e-8 < model.excitations.singles.sum() - ref['energy']['singles'] < 2.e-8
    assert abs(model.e_tot - mf.e_tot - model.e_corr) < 1e-11
    from electrolites import adld
    assert abs(adld.local(model).energy - model.e_corr) < 1e-12


def test_device_nev_options():
    mf, groups, _ = inputs('heoh_normal')
    default = HFLD(mf, groups, strong_model='pair_domain', uhf_stability=None)
    assert default.pair_density == 'default'
    assert not default.build_solver().hfld_nev
    with pytest.raises(ValueError, match='pair_domain'):
        HFLD(mf, groups, pair_density='nev_doublet')
    with pytest.raises(ValueError, match='pair_density'):
        HFLD(mf, groups, pair_density='nev')
    with pytest.raises(ValueError, match='pair_density'):
        HFLD(mf, groups, hfld_nev=True)
    with pytest.raises(ValueError, match='pair_density'):
        HFLD(mf, groups, strong_model='pair_domain', nev_somo='removal')
    nev = dict(pair_density='nev_doublet', strong_model='pair_domain')
    with pytest.raises(ValueError, match='nev_somo'):
        HFLD(mf, groups, nev_somo=None, **nev)
    for conflicting in (dict(cc_singles_scale=.1), dict(cc_convention='nev_doublet')):
        with pytest.raises(ValueError, match='pair_density'):
            HFLD(mf, groups, nev_somo='removal', **nev, **conflicting)
    triplet, groups, _ = qro_inputs('hech2')
    with pytest.raises(ValueError, match='doublet'):
        HFLD(triplet, groups, pair_density='nev_doublet', strong_model='pair_domain')
    for charge, spin, reason in ((0, 0, 'doublet'), (1, 1, 'doubly occupied')):
        mol = gto.M(atom='H 0 0 0; H 0 0 1', charge=charge, spin=spin, basis='sto-3g', verbose=0)
        field = scf.UHF(mol) if spin else scf.RHF(mol)
        with pytest.raises(ValueError, match=reason):
            HFLD(field, [[0], [1]], pair_density='nev_doublet', strong_model='pair_domain')


def test_rohf_default_frame_and_all_empty_space():
    mf, groups, opts = two_fragment_input('heoh_normal', deck('heoh_normal'), rohf=True)
    host, cpu = solve(mf, groups, opts, gpu=False, mode='average')
    device, gpu = solve(mf, groups, opts, gpu=True, mode='average')
    assert host.reference == device.reference == 'rohf'
    assert host.qro_fock == device.qro_fock == 'average'
    for key in cpu:
        assert abs(cpu[key]-gpu[key]) < 1e-9
    high = dict(opts, T_CUT_PNO=1e4)
    empty, result = solve(mf, groups, high, gpu=True, mode='average')
    assert empty.nev_pairs and all(p.rank == 0 for p in empty.nev_pairs.values())
    assert empty.fragment_plan.weak_only
    assert abs(result['dispersion']-host.e['lmp2']) < 1e-10
