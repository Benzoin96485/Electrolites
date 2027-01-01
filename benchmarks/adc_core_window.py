"""Check the CPU mixed-state core window and reproduce the earlier failure modes.

python -m benchmarks.adc_core_window --native
python -m benchmarks.adc_core_window --determinants
python -m benchmarks.adc_core_window --adcc [--gpu]
python -m benchmarks.adc_core_window --large [--gpu]
"""
import argparse
from itertools import product
import json

import numpy as np
from numpy.testing import assert_allclose
import pyscf
from pyscf import lib
from pyscf.adc import radc, radc_ao2mo, radc_ee, uadc, uadc_ao2mo

from electrolites import adc_ee, adc_ops, adc_rixs, radc_count, uadc_count
from electrolites._radc_space import _Space
from . import adc_df, adc_rixs as electronic, radc_cvs, uadc_grad, uadc_xas


def _max(a):
    return float(np.max(np.abs(a)))


def _restricted_problem(mf):
    """Build the former physical singles/doubles action with PySCF directly."""
    val = radc.RADC(mf, frozen=(0,))
    val.method_type = 'ee'
    val.compute_properties = True
    val.approx_trans_moments = False
    val.conv_tol, val.tol_residual = 1.e-12, 1.e-9
    val.max_cycle, val.max_space = 150, 64
    val.kernel(nroots=3)
    a = radc.RADC(mf)
    a.method_type = 'ee'
    a.e_corr = val.e_corr
    # Pad only the frozen 1s orbital. The ground reference is the
    # valence calculation and the core solve needs no optical ladder.
    a.t1 = (np.pad(val.t1[0], ((1, 0), (0, 0))), None)
    a.t2 = (np.pad(val.t2[0], ((1, 0), (1, 0), (0, 0), (0, 0))), None)
    a.approx_trans_moments = True
    es = radc_ee.RADCEE(a)
    eris = radc_ao2mo.transform_integrals_incore(a)
    imds = es.get_imds(eris)
    action = es.matvec(imds, eris)
    space = _Space('ee', np.arange(a._nocc) == 0, a._nvir, False)
    diagonal = es.get_diag(imds, eris)[np.r_[space.singles, space.first]]

    def sigma(x):
        return space.reduce(action(space.expand(x)))

    return sigma, diagonal


def _davidson(sigma, diagonal, nroots):
    """Exact parameters of the earlier mixed-state driver, including its guard."""
    k = nroots+1
    seed = np.argsort(diagonal)[:max(2*k, 8)]
    guess = list(np.eye(len(diagonal))[seed])
    conv, e, vectors = lib.linalg_helper.davidson1(
        lambda xs: [sigma(x) for x in xs], guess, diagonal,
        nroots=k, tol=1.e-13, tol_residual=1.e-9, lindep=1.e-26,
        max_cycle=180, max_space=64, verbose=0)
    x = np.asarray(vectors)
    gram = x @ x.T
    norms = np.linalg.norm(x, axis=1)
    residual = max(np.linalg.norm(sigma(v)-w*v) for w, v in zip(e, x, strict=True))
    return dict(converged=bool(np.all(conv)), energy=np.asarray(e).tolist(), norms=norms.tolist(),
                gram=_max(gram-np.eye(len(x))), off_diagonal=_max(gram-np.diag(np.diag(gram))),
                residual=float(residual))


def _unpack_control(mf):
    """Independent direct PySCF calls. Record behaviour even on a fixed release."""
    a = uadc.UADC(mf, frozen=((0, 1), (0, 1)))
    a.method_type = 'ee'
    a.approx_trans_moments = False
    eris = uadc_ao2mo.transform_integrals_incore(a)
    block = eris.OVvv
    nv = a._nvir[0]
    actual = radc_ao2mo.unpack_eri_1(block, nv)
    expected = lib.unpack_tril(block.reshape(-1, block.shape[-1])).reshape(*block.shape[:2], nv, nv)
    row = dict(packed=block.shape, unpacked=actual.shape, last_axis=expected.shape,
               layout_matches=bool(np.array_equal(actual, expected)))
    try:
        a.kernel(nroots=3)
    except ValueError as exc:
        if 'broadcast' not in str(exc):
            raise
        row.update(error=str(exc))
    else:
        row.update(error=None)
    return row


def native():
    """Log direct PySCF diagnostics, then verify the checked solutions."""
    mf = electronic.reference()
    sigma, diagonal = _restricted_problem(mf)
    exact = np.column_stack([sigma(x) for x in np.eye(len(diagonal))])
    assert_allclose(exact, exact.T, atol=1.e-12, rtol=0.)
    spectrum = np.linalg.eigvalsh(exact)
    valence = adc_ee.solve(mf, 3, frozen=[0])
    for nroots in (3, 4, 5):
        raw = _davidson(sigma, diagonal, nroots)
        core = adc_ops.core_states(valence, (0,), nroots)
        result = np.r_[core.E, core.next_energy]
        error = _max(result-spectrum[:nroots+1])
        assert error < 1.e-9
        yield dict(pyscf=pyscf.__version__, numpy=np.__version__, method='RHF', roots=nroots,
                   dimension=len(diagonal), native=raw, checked=result.tolist(), error=error,
                   residual=_max(core.residual), gram=core.gram_error)
    mf = electronic.reference(1)
    raw = _unpack_control(mf)
    valence = adc_ee.solve(mf, 3, frozen=2)
    core = adc_ops.core_states(valence, ((0, 1), (0, 1)), 3)
    assert valence.rank_check['complete'] and core.guard_rank_check['complete']
    yield dict(pyscf=pyscf.__version__, numpy=np.__version__, method='UHF', roots=3,
               dimension=core.dimension, native=raw, checked=core.E.tolist(),
               valence=valence.E.tolist(), residual=_max(core.residual), gram=core.gram_error)


def _cases(name):
    if name in ('water', 'selected'):
        mf = radc_cvs.reference()
        if name == 'water':
            return mf, (0,), ()
        return mf, (1, 2), (0, 6)
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    if name == 'radical':
        return mf, ((0,), (0,)), ((), ())
    if name == 'unequal':
        return mf, ((0,), (0, 1)), ((6,), (5,))
    raise ValueError(name)


def _frozen(mf, holes, spectators):
    if not mf.mol.spin:
        return tuple(sorted(holes+spectators))
    return tuple(tuple(sorted(a+b)) for a, b in zip(holes, spectators, strict=True))


def _gram(core):
    u = np.array(core.U)
    gram = u.T @ u
    es = core._adc_es
    if np.ndim(es._nocc) == 0:
        o, v = es._nocc, es._nvir
        d = u[o*v:].reshape(o, o, v, v, len(core.E))
        assert_allclose(d, d.transpose(1, 0, 3, 2, 4), atol=1.e-10)
        gram -= .5*np.einsum('ijabk,ijbal->kl', d, d)
    return _max(gram-np.eye(len(core.E)))


def determinants(name, *, fit=False, both=False):
    """Every physical energy, plus an audit on the spectrum with eigenvectors removed."""
    mf, holes, spectators = _cases(name)
    eri = adc_df.ao_fit(mf.mol) if fit else None
    opts = dict(correlate_core=False, include_double_core=both)
    if mf.mol.spin:
        w = uadc_xas.determinants(mf, holes, nroots=None, frozen=spectators, ao_eri=eri,
                                  **opts).energy
        audit = uadc_count
    else:
        w = radc_cvs.independent(mf, 'ee', holes, spectators, eri=eri, **opts).energy
        audit = radc_count
    val = adc_ee.solve(mf, 1, frozen=_frozen(mf, holes, spectators),
                       auxbasis=adc_df.RI if fit else None)
    core = adc_ops.core_states(val, holes, len(w), include_double_core=both)
    assert core.dimension == len(w)
    assert np.isinf(core.next_energy) and not len(core.guard_energies)
    assert core.guard_rank_check['complete']
    assert len(core.guard_rank_check['order']) == len(w)
    # Recompute the spectral counts against independent physical energies
    # without using the energies or the eigenvectors of the new solver.
    from copy import copy
    from dataclasses import replace
    trial = replace(core, _adc_es=copy(core._adc_es))
    trial._adc_es.E = trial._adc_es.U = None
    first = w[np.r_[True, np.diff(w) > 1.e-6]]
    cuts = np.r_[first-3.e-7, w[-1]+3.e-7]
    counts = audit.below(trial, cuts, block_size=1)
    np.testing.assert_array_equal(counts['count'], np.searchsorted(w, cuts))
    err = dict(energy=_max(core.E-w), gram=_gram(core), residual=_max(core.residual))
    assert max(err.values()) < 1.e-9, err
    return dict(name=name, fit=fit, both=both, dimension=len(w), cuts=len(cuts), **err)


def _compare(mf, nvalence, ncore, holes, gpu):
    """Check energies, projected dipole residues and coherent scattering against adcc."""
    a = adc_ee.solve(mf, nvalence, frozen=holes, gpu=gpu)
    selected = tuple(range(holes))
    b = adc_ops.core_states(a, (selected, selected) if mf.mol.spin else selected, ncore)
    result = adc_rixs.analyze(a, b, origin=electronic.ORIGIN)
    controls = electronic.adcc_reference(mf, result)
    err = electronic.checks(result, controls)
    counter = uadc_count if mf.mol.spin else radc_count
    assert counter.audit(b)['complete']
    assert len(b.E) == ncore
    err['gram'] = _gram(b)
    if not gpu:
        assert b.guard_rank_check['complete'] and b.next_energy > b.E[-1]
        # Recompute the core independently with full property amplitudes.
        parent = adc_ee.solve(mf, ncore+1, ncvs=holes)
        err['guard'] = abs(b.next_energy-float(parent.E[ncore]))
        err['residual'] = max(_max(b.residual), _max(b.guard_residuals))
    assert max(err.values()) < 1.e-6, err
    return dict(charge=mf.mol.charge, ncvs=holes, gpu=gpu, basis=mf.mol.basis,
                dimension=int(b.dimension), nvalence=nvalence, ncore=ncore, **err)


def adcc(charge, holes, *, gpu=False):
    return _compare(electronic.reference(charge), 3, 3, holes, gpu)


def large(charge, *, gpu=False):
    """Dimensions above the dense threshold. The cation needs a larger valence window."""
    from pyscf import gto, scf
    basis = 'cc-pvdz' if charge else '6-31+G*'
    mol = gto.M(atom=electronic.WATER, basis=basis, spin=charge, charge=charge, verbose=0)
    mf = (scf.UHF if charge else scf.RHF)(mol).run(conv_tol=1.e-13)
    assert mf.converged
    row = _compare(mf, 6 if charge else 4, 4, 1, gpu)
    assert row['dimension'] > 512
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for key in ('native', 'determinants', 'adcc', 'large'):
        modes.add_argument('--'+key, action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.gpu and (args.native or args.determinants):
        parser.error('use --gpu with --adcc or --large')
    if args.native:
        rows = native()
    elif args.determinants:
        grid = product(('water', 'selected', 'radical', 'unequal'), (False, True), (False, True))
        rows = (determinants(name, fit=fit, both=both) for name, fit, both in grid)
    elif args.adcc:
        rows = (adcc(c, k, gpu=args.gpu) for c, k in product((0, 1), (1, 2)))
    else:
        rows = (large(c, gpu=args.gpu) for c in (0, 1))
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
