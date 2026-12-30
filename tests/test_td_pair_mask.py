"""Restrict individual singles while retaining entire orbital lists for doubles."""
from copy import copy

import numpy as np
import pytest
from pyscf import fci, gto

from benchmarks.td_df_control import AUX, JFIT, JKFIT, NH2, WATER
from benchmarks.td_pair_mask import check, selection
from benchmarks.td_window_fci import determinants
from electrolites import cis_d, dh_td


@pytest.mark.parametrize('model,singlet,tda,fit', [
    (None, True, True, 'conventional'), (None, False, True, 'ri-j'), (None, None, True, 'ri-jk'),
    ('B2PLYP', True, True, 'ri-jk'), ('B2PLYP', None, True, 'ri-j'),
    ('B2PLYP', False, False, 'conventional'), ('B2PLYP', True, False, 'ri-j'),
    ('B2PLYP', None, False, 'ri-jk'), ('WB2PLYP', False, True, 'ri-j'),
    ('WB2PLYP', True, False, 'ri-jk'), ('WB2PLYP', None, False, 'ri-j'),
])
def test_principal_matrix_and_projected_determinants(model, singlet, tda, fit):
    errors, _ = check(model, singlet, tda, fit)
    assert errors.pop('fock') < 1e-7
    assert max(errors.values()) < 2e-9


@pytest.fixture(scope='module', params=[(0, None), (1, None), (0, 'B2PLYP'), (1, 'WB2PLYP')])
def parent(request):
    spin, model = request.param
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    if model:
        mf = dh_td.reference(mol, model, jfit=JFIT)
        mf.grids.level, mf.small_rho_cutoff = 1, 0.
        api, args = dh_td, (model,)
    else:
        mf, api, args = cis_d.reference(mol, jkfit=JKFIT), cis_d, ()
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    return mf, api, args


def response(parent, n=2):
    mf, _, args = parent
    td = mf.TDDFT() if args else mf.TDA()
    return td.set(nstates=n, conv_tol=1e-9, lindep=1e-20)


def sectors(items, spin):
    return items if spin else (items,)


def combine(items, spin):
    return tuple(items) if spin else items[0]


def evaluate(parent, root):
    _, api, args = parent
    return api.analyze(root, *args, auxbasis=AUX)


@pytest.mark.parametrize('all_orbitals', [True, False])
def test_true_mask_reproduces_list_or_full_space(parent, all_orbitals):
    mf, api, _ = parent
    spin = mf.mol.spin
    td = response(parent)
    opts = {} if all_orbitals else selection(spin)
    opts.pop('pair_mask', None)
    plain = api.solve_window(td, **opts)
    mask = [np.ones((len(i), len(a)), bool) for i, a in
            zip(sectors(plain.occupied, spin), sectors(plain.virtual, spin))]
    masked = api.solve_window(td, **opts, pair_mask=combine(mask, spin))
    assert plain.pair_mask is None
    assert masked.pair_count == plain.pair_count == sum(m.size for m in mask)
    a, b = evaluate(parent, plain), evaluate(parent, masked)
    assert b['pair_count'] == masked.pair_count and a['pair_mask'] is None
    for key in ('components', 'excitation', 'min_abs_denominator'):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-10)
    assert td.xy is None and td.frozen is None


def test_rectangular_mask_preserves_doubles_not_trimmed_lists(parent):
    mf, api, _ = parent
    spin = mf.mol.spin
    td = response(parent)
    opts = selection(spin)
    occ = sectors(opts['occupied'], spin)
    vir = sectors(opts['virtual'], spin)
    masks = [np.zeros((len(i), len(a)), bool) for i, a in zip(occ, vir)]
    for mask in masks:
        mask[1:, 1:3] = True
    opts['pair_mask'] = combine(masks, spin)
    broad = api.solve_window(td, **opts)
    narrow = api.solve_window(td, occupied=combine([i[1:] for i in occ], spin),
                              virtual=combine([a[1:3] for a in vir], spin))
    np.testing.assert_allclose(broad.e, narrow.e, rtol=0, atol=1e-10)
    a, b = evaluate(parent, broad), evaluate(parent, narrow)
    assert abs(a['components']-b['components']).max() > 1e-5
    gaps = np.concatenate([(e[j][None, :]-e[i][:, None]).ravel()
                           for i, j, e in zip(occ, vir, sectors(mf.mo_energy, spin))])
    den = gaps[:, None]+gaps[None, :]
    nearest = [abs(den-w).min() for w in broad.e]
    np.testing.assert_allclose(a['min_abs_denominator'], nearest, rtol=0, atol=1e-13)
    assert max(nearest) < min(b['min_abs_denominator'])
    # A pole check must still see the omitted low-gap pairs.
    tol = (max(nearest)+min(b['min_abs_denominator']))*.5
    with pytest.raises(ValueError, match='pole'):
        api.analyze(broad, *parent[2], auxbasis=AUX, denom_tol=tol)
    api.analyze(narrow, *parent[2], auxbasis=AUX, denom_tol=tol)


def test_order_metadata_and_no_mutation(parent):
    mf, api, args = parent
    spin = mf.mol.spin
    td = response(parent)
    opts = selection(spin)
    i, a, m = [sectors(opts[k], spin) for k in ('occupied', 'virtual', 'pair_mask')]
    old = [v.copy() for v in m]
    root = api.solve_window(td, **opts)
    other = api.solve_window(td, occupied=combine([v[::-1] for v in i], spin),
                             virtual=combine([v[::-1] for v in a], spin),
                             pair_mask=combine([v[::-1, ::-1] for v in m], spin))
    for v, saved in zip(m, old):
        np.testing.assert_array_equal(v, saved)
        v[:] = False
    x, y = evaluate(parent, root), evaluate(parent, other)
    for key in ['components', 'excitation']+(['s2'] if spin and not args else []):
        np.testing.assert_allclose(x[key], y[key], atol=1e-9, rtol=0)
    scaled = dh_td.reweight(x, *args) if args else cis_d.rescale(x, (1, 1, 1, 1))
    for v, saved in zip(sectors(scaled['pair_mask'], spin), old):
        np.testing.assert_array_equal(v, saved)
        v[:] = False
    for v, saved in zip(sectors(root.pair_mask, spin), old):
        np.testing.assert_array_equal(v, saved)
    assert root.pair_count == sum(v.sum() for v in old)


def test_residual_and_support_checks(parent):
    mf, api, args = parent
    spin = mf.mol.spin
    td = response(parent)
    opts = selection(spin)
    root = api.solve_window(td, **opts)
    opts = dict(auxbasis=AUX, **({'projection': 'x'} if args else {}))
    mask = sectors(root.pair_mask, spin)[0]
    for amp in root.xy[0][:(2 if args else 1)]:
        block = sectors(amp, spin)[0]
        assert np.all(block[~mask] == 0)
        block[~mask] = 1e-14  # Smaller than the residual tolerance, still excluded.
        with pytest.raises(ValueError, match='outside pair_mask'):
            api.analyze(root, *args, **opts)
        block[~mask] = 0.
    with pytest.raises(ValueError, match='rectangular'):
        root.pack(np.ones((2, 1)))
    with pytest.raises(ValueError, match='compact'):
        root.gen_vind()[0](np.zeros((2, 2*len(root.gen_vind()[1]))))
    if args:
        root.xy = [(x, tuple(-a for a in y) if spin else -y) for x, y in root.xy]
    else:
        root.e += .001
    with pytest.raises(ValueError, match='residual'):
        api.analyze(root, *args, **opts)


def test_pair_mask_validation(parent):
    mf, api, _ = parent
    spin = mf.mol.spin
    td = response(parent)
    opts = selection(spin)
    masks = sectors(opts.pop('pair_mask'), spin)
    m = masks[0]
    invalid = [True, 1, [], m.T, m.ravel(), m[None], m.astype(int), m.astype(float),
               [[False], [False, True]], m.astype(object)]
    for item in invalid:
        both = (item, None) if spin else item
        with pytest.raises(ValueError, match='pair_mask'):
            api.solve_window(td, **opts, pair_mask=both)
    if spin:
        for wrong in (m, (m,), (None, None, None), (None, masks[1].T)):
            with pytest.raises(ValueError, match='pair_mask'):
                api.solve_window(td, **opts, pair_mask=wrong)
        assert api.solve_window(td, **opts, pair_mask=(None, None)).pair_mask is None
        one = api.solve_window(td, **opts, pair_mask=(m.tolist(), None))
        np.testing.assert_array_equal(one.pair_mask[0], m)
        assert one.pair_mask[1].all() and one.pair_count == m.sum()+masks[1].size
    empty = [np.zeros_like(v) for v in masks]
    with pytest.raises(ValueError, match='at least one'):
        api.solve_window(td, **opts, pair_mask=combine(empty, spin))
    empty[0][0, 0] = True
    with pytest.raises(ValueError, match='root count'):
        api.solve_window(td, **opts, pair_mask=combine(empty, spin))
    single = api.solve_window(response(parent, 1), **opts, pair_mask=combine(empty, spin))
    assert single.pair_count == 1
    assert max(evaluate(parent, single)['root_residual']) < 1e-10


@pytest.mark.parametrize('allowed', [0, 1])
def test_one_spin_singles_keep_both_spins_in_doubles_and_s2(allowed):
    mol = gto.M(atom=NH2, spin=1, basis='sto-3g', verbose=0)
    mf = cis_d.reference(mol).run(conv_tol=1e-12)
    masks = [np.zeros((2, 2), bool), np.zeros((2, 3), bool)]
    masks[allowed][0, 1] = masks[allowed][1, 0] = True
    win = cis_d.solve_window(mf.TDA().set(nstates=2), occupied=([4, 2], [1, 3]),
                             virtual=([5, 6], [4, 6, 5]), pair_mask=masks)
    result = cis_d.analyze(win, auxbasis=AUX)
    assert max(abs(result['direct'][:, 1])) > 1e-5
    n, (na, nb) = mol.nao, mol.nelec
    ref = np.zeros(tuple(fci.cistring.num_strings(n, i) for i in mol.nelec))
    ref[0, 0] = 1.
    for root, (x, _) in enumerate(win.xy):
        assert not x[1-allowed].any()
        np.testing.assert_allclose(result['components'][root], determinants(win, root, AUX),
                                   atol=1e-11, rtol=0)
        ci = np.zeros_like(ref)
        for s, (rows, occ, vir) in enumerate(zip(x, win.occupied, win.virtual)):
            des, cre = [(fci.addons.des_a, fci.addons.cre_a), (fci.addons.des_b, fci.addons.cre_b)][s]
            for row, i in zip(rows, occ):
                hole = des(ref, n, mol.nelec, i)
                for value, a in zip(row, vir):
                    ci += value*cre(hole, n, (na-1+s, nb-s), a)
        expected = fci.spin_op.spin_square(ci, n, mol.nelec, mf.mo_coeff, mf.get_ovlp())[0]
        assert abs(result['s2'][root]-expected) < 1e-12


def test_iterative_runs_without_dense_action_and_rejects_nonconvergence(monkeypatch):
    from electrolites import _doubles_window

    def forbidden(*args, **kwargs):
        raise AssertionError('dense action attempted in iterative route')

    monkeypatch.setattr(_doubles_window, '_action_ab', forbidden)
    mol = gto.M(atom=NH2, spin=1, basis='6-31g', verbose=0)
    mf = cis_d.reference(mol).run(conv_tol=1e-11)
    masks = [np.indices((n, mol.nao-n)).sum(axis=0) % 3 != 0 for n in mol.nelec]
    td = mf.TDA().set(nstates=3, max_cycle=150, conv_tol=1e-9)
    with pytest.raises(RuntimeError, match='failed to converge'):
        cis_d.solve_window(copy(td).set(max_cycle=1), pair_mask=masks, solver='iterative')
    root = cis_d.solve_window(td, pair_mask=masks, solver='iterative')
    assert root.solver_used == 'iterative'
    assert max(cis_d.analyze(root, auxbasis=AUX)['root_residual']) < 1e-9


@pytest.mark.parametrize('model', [None, 'B2PLYP'])
def test_equal_physical_masks_recover_spin_adapted_limit(model):
    """Opposite list orders, but the same three transitions in both spins."""
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    api, args = (dh_td, (model,)) if model else (cis_d, ())
    mf = api.reference(mol, *args)
    if model:
        mf.grids.level, mf.small_rho_cutoff = 1, 0.
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9)
    # Just duplicate the occupied space and canonical eigenvalues for the
    # opposite spin. Conversion drops the SCF convergence flag.
    other = (mf.to_uks() if model else mf.to_uhf()).set(converged=mf.converged)
    i, a = [4, 2], [6, 5]
    m = np.array([[True, True], [False, True]])
    td = (other.TDDFT() if model else other.TDA()).set(nstates=6)
    states = api.solve_window(td, occupied=(i, i[::-1]), virtual=(a, a[::-1]),
                              pair_mask=(m, m[::-1, ::-1]))
    u = api.analyze(states, *args, auxbasis=AUX)
    found = set()
    for singlet in (True, False):
        td = (mf.TDDFT() if model else mf.TDA()).set(nstates=3, singlet=singlet)
        roots = api.solve_window(td, occupied=i, virtual=a, pair_mask=m)
        r = api.analyze(roots, *args, auxbasis=AUX)
        for k, e in enumerate(roots.e):
            j = int(np.argmin(abs(states.e-e)))
            assert j not in found and abs(states.e[j]-e) < 1e-10
            found.add(j)
            np.testing.assert_allclose(u['components'][j], r['components'][k],
                                       atol=1e-9, rtol=0)
            if not model:
                assert abs(u['s2'][j] - (0 if singlet else 2)) < 1e-10


def test_full_response_projects_each_block_before_multiplication():
    """For one pair, the squared root must be A_pp**2 - B_pp**2."""
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = dh_td.reference(mol, 'B2PLYP')
    mf.grids.level, mf.small_rho_cutoff = 1, 0.
    mf.run(conv_tol=1e-11)
    td = mf.TDDFT().set(nstates=1)
    mask = np.zeros((5, 2), bool)
    mask[3, 0] = True
    root = dh_td.solve_window(td, pair_mask=mask)
    n = mask.size
    matrix = td.gen_vind()[0](np.eye(2*n)).T
    a, b = matrix[:n, :n], matrix[:n, n:]
    p = 6
    assert abs(root.e[0]**2 - (a[p, p]**2-b[p, p]**2)) < 1e-12
    assert abs(root.e[0]**2 - ((a-b) @ (a+b))[p, p]) > 1e-5
