"""Charged ADC(2) spin-square matrices against determinant and density controls.

python -m benchmarks.uadc_ion_spin --tiny [--gpu]
python -m benchmarks.uadc_ion_spin --complete [--gpu]
python -m benchmarks.uadc_ion_spin --closed [--gpu]
python -m benchmarks.uadc_ion_spin --edges [--gpu]
python -m benchmarks.uadc_ion_spin --pyscf
"""
import argparse
from copy import copy
from itertools import product
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_charged, uadc_spin
from electrolites._population import host
from electrolites._uadc_spin import Space, charged_amplitudes
from . import adc_df, radc_charged, radc_grad, uadc_grad, uadc_xas
from .uadc_spin import determinant_spin, _error


def _compare(a, ref, expected, gpu):
    if gpu:
        import cupy as xp
    else:
        xp = np
    idx = tuple(range(len(a.E)))
    space = Space(a, xp)
    space.amplitudes(*charged_amplitudes(a, xp))
    actual = tuple(map(host, space.charged(idx)))
    # Determine how much of the result would be lost by using only
    # the MP amplitudes needed for the Dyson vectors.
    space.data['v'].fill(0.)
    no_second_doubles = host(space.charged(idx)[-1])
    missing = _error(np.diag(no_second_doubles-actual[-1]))
    errors = dict(energy=_error(a.E-ref.energy), mp2=abs(a.e_corr-ref.mp2), mixed=0., spin=0.)
    for name, x, y in zip(('projection', 'bare', 'first', 'second'), actual, expected, strict=True):
        errors[name] = _error(np.linalg.eigvalsh(x)-np.linalg.eigvalsh(y))
    # Compare relative phases, including off-diagonal elements, in an
    # arbitrary basis of all solved columns. Single roots have gauge
    # freedom and degenerate groups may be rotated independently.
    for weights in ((0., 1., 1., 1.), (.7, .3, -.4, .9)):
        x, y = (sum(c*b for c, b in zip(weights, matrix, strict=True)) for matrix in (actual, expected))
        errors['mixed'] = max(errors['mixed'], _error(np.linalg.eigvalsh(x)-np.linalg.eigvalsh(y)))
    groups = uadc_spin.analyze(a)
    for group in groups:
        block = np.ix_(group.indices, group.indices)
        for x, y in zip((group.projection, group.bare, group.first, group.second), actual, strict=True):
            assert_allclose(x, y[block], atol=1.e-10, rtol=0.)
        for x, y in ((group.projection, expected[0]), (group.matrix, sum(expected[1:]))):
            errors['spin'] = max(errors['spin'], _error(np.linalg.eigvalsh(x)-np.linalg.eigvalsh(y[block])))
        for term in (group.bare, group.first, group.second):
            assert_allclose(term @ group.projection, group.projection @ term, atol=1.e-10, rtol=0.)
    assert max(errors.values()) < 2.e-8, errors
    return dict(roots=len(a.E), groups=len(groups), omitted_t2=missing,
                s2=np.concatenate([g.eigenvalues for g in groups]).tolist(),
                ms=np.concatenate([np.linalg.eigvalsh(g.projection) for g in groups]).tolist(),
                **errors)


def tiny(sector, fit, *, core=False, corr=True, both=True, complete=False, gpu=False):
    """NH2 in the full Fock basis with all orbitals in the spin ladder."""
    mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
    frozen = ((0, 6), (0, 1)) if complete else ((), ())
    selected = (((1, 3), (2,)) if complete else ((0,), (0,))) if core else ()
    eri = adc_df.ao_fit(mf.mol) if fit else mf.mol.intor('int2e')
    control = radc_charged.determinants(
        mf, sector, frozen=frozen, core=selected, correlate_core=corr,
        include_double_core=both, eri=eri, configuration_vectors=True)
    a = adc_charged.solve(mf, sector, len(control.energy) if complete else 5,
                          frozen=frozen, core_orbitals=selected or None, gpu=gpu,
                          auxbasis=adc_df.RI if fit else None, correlate_core=corr,
                          include_double_core=both)
    control.energy = control.energy[:len(a.E)]
    control.coefficients = control.coefficients[:, :len(a.E)]
    expected = determinant_spin(mf, control, eri, frozen,
                                selected if core and not corr else ((), ()), sector=sector)
    return dict(sector=sector, fit=fit, core=selected, corr=corr, both=both, complete=complete,
                gpu=gpu, **_compare(a, control, expected, gpu))


def closed(sector, fit, *, core=False, gpu=False):
    """Check spin partners against an independent restricted doublet solve."""
    mf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
    options = dict(gpu=gpu, auxbasis=adc_df.RI if fit else None, ncvs=1 if core else None)
    r = adc_charged.solve(mf, sector, 1 if core else 2, **options)
    u = adc_charged.solve(mf.to_uhf(), sector, 1 if core else 3, **options)
    groups = uadc_spin.analyze(u)
    errors = dict(energy=_error(u.E-np.repeat(r.E, 2)), spin=0., correction=0., projection=0.)
    for g in groups:
        assert len(g.indices) == 2
        errors['spin'] = max(errors['spin'], _error(g.eigenvalues-.75))
        errors['projection'] = max(errors['projection'], _error(np.linalg.eigvalsh(g.projection)-[-.5, .5]))
        errors['correction'] = max(errors['correction'], _error(g.first), _error(g.second))
    assert max(errors.values()) < 2.e-8, errors
    return dict(sector=sector, fit=fit, core=core, gpu=gpu, roots=len(u.E), **errors)


def _edge(name, fit, gpu):
    if name in ('carbon', 'oxygen'):
        mol = gto.M(atom=uadc_xas.CO, basis='cc-pvdz', charge=1, spin=1, verbose=0)
    else:
        mol = uadc_grad.radical(name, basis='cc-pvdz')
    mf = scf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-9)
    core = int(name == 'carbon')
    return adc_charged.solve(mf, 'ip', 4, core_orbitals=((core,), (core,)), gpu=gpu,
                             auxbasis=adc_df.RI if fit else None)


def edge(name, fit, *, gpu=False):
    """Leave the other K shell active in CO+."""
    a = _edge(name, fit, gpu)
    groups = uadc_spin.analyze(a)
    return dict(name=name, fit=fit, gpu=gpu, dimension=a.dimension, roots=len(a.E),
                energy_ev=(a.E*HARTREE2EV).tolist(), reference=groups[0].reference_s2,
                ms=np.concatenate([np.linalg.eigvalsh(g.projection) for g in groups]).tolist(),
                s2=np.concatenate([g.eigenvalues for g in groups]).tolist())


def external(sector, fit, core=False, *, reference=None, frozen=False, edge_name=None):
    """Optional PySCF charged 2-RDM reference applied to the same vectors."""
    if reference is None:
        from pyscf.adc import uadc_ea, uadc_ip
        reference = uadc_ip if sector == 'ip' else uadc_ea
    if not hasattr(reference, 'get_spin_square'):
        raise ImportError('use the PySCF charged spin-square reference listed in M3_UADC_ION_SPIN')
    if edge_name is None:
        mf = uadc_grad.reference(uadc_grad.radical(), jk=not fit)[0]
        masks = ((6,), (1,)) if frozen else ((), ())
        a = adc_charged.solve(mf, sector, 5, frozen=masks, ncvs=1 if core else None,
                              correlate_core=not core, auxbasis=adc_df.RI if fit else None)
    else:
        a = _edge(edge_name, fit, False)
    groups = uadc_spin.analyze(a)
    spin = np.concatenate([np.diag(g.matrix) for g in groups])
    ms = np.concatenate([np.diag(g.projection) for g in groups])
    trial = copy(a._adc_es)
    trial.t1, trial.t2 = charged_amplitudes(a, np)
    full, (na, nb) = reference.get_spin_square(trial)
    assert_allclose(spin, full, atol=1.e-9, rtol=0.)
    assert_allclose(ms, .5*(na-nb), atol=1.e-9, rtol=0.)
    # Reverse only the mixed occupied/virtual ladder blocks. All
    # amplitudes and vectors keep the same signs in both evaluations.
    rev = copy(trial)
    for field, counts in (('mo_coeff', trial._nocc), ('mo_coeff_hf', a._scf.nelec)):
        coeff = [c.copy() for c in getattr(trial, field)]
        for c, n in zip(coeff, counts, strict=True):
            c[:, :n] *= -1.
        setattr(rev, field, coeff)
    odd = .5*(full-reference.get_spin_square(rev)[0])
    space = Space(a, np)
    space.amplitudes(trial.t1, trial.t2)
    for key in ('mov', 'mvo', 'pov', 'pvo'):
        space.data[key] = -space.data[key]
    flipped = space.charged(tuple(range(len(a.E))))[1:]
    direct = .5*(spin-np.diag(sum(flipped)))
    assert_allclose(direct, odd, atol=1.e-9, rtol=0.)
    trial.t2 = (trial.t2[0], (None,))
    reduced = reference.get_spin_square(trial)[0]
    return dict(sector=sector, fit=fit, core=core, edge=edge_name, frozen=frozen, roots=len(a.E),
                error=_error(spin-full), projection=_error(ms-.5*(na-nb)),
                odd=odd.tolist(), odd_error=_error(direct-odd),
                omitted_t2=_error(spin-reduced))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    for name in ('tiny', 'complete', 'closed', 'edges', 'pyscf'):
        choice.add_argument('--'+name, action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.pyscf and args.gpu:
        parser.error('--pyscf uses a host density reference')
    if args.edges:
        for name, fit in product(('NH2', 'CH2', 'carbon', 'oxygen'), (False, True)):
            print(json.dumps(edge(name, fit, gpu=args.gpu)), flush=True)
        return
    for fit, (sector, core) in product((False, True), (('ip', False), ('ea', False), ('ip', True))):
        if args.closed:
            print(json.dumps(closed(sector, fit, core=core, gpu=args.gpu)), flush=True)
        elif args.pyscf:
            for frozen in (False, True):
                print(json.dumps(external(sector, fit, core, frozen=frozen)), flush=True)
        else:
            for corr, both in (product((False, True), repeat=2) if core else [(True, True)]):
                result = tiny(sector, fit, core=core, corr=corr, both=both,
                              complete=args.complete, gpu=args.gpu)
                print(json.dumps(result), flush=True)
    if args.pyscf:
        for name, fit in product(('NH2', 'CH2', 'carbon', 'oxygen'), (False, True)):
            print(json.dumps(external('ip', fit, True, edge_name=name)), flush=True)


if __name__ == '__main__':
    main()
