"""Independent determinant BCH, PySCF spin-square and literature controls.

python -m benchmarks.uadc_spin --tiny [--gpu]
python -m benchmarks.uadc_spin --closed [--gpu]
python -m benchmarks.uadc_spin --edges [--gpu]
python -m benchmarks.uadc_spin --published [--gpu]
python -m benchmarks.uadc_spin --alternate [--gpu]
python -m benchmarks.uadc_spin --diagnose
"""
import argparse
from copy import copy
from itertools import combinations, product
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.data.nist import HARTREE2EV
from scipy import sparse

from electrolites import adc_ee, uadc_spin
from electrolites._population import host
from electrolites._uadc_spin import Space
from . import adc_df, radc_grad, uadc_grad, uadc_xas
from .uadc_xas import _excite, _interaction

# Loos et al., 10.1021/acs.jctc.0c00227.s001, S4.2, in bohr.
PUBLISHED = {
    'BeH': ('Be 0 0 .25103976; H 0 0 -2.24485003', 2.60, .01),
    'BH2': ('B 0 0 .14984923; H 0 2.01119016 -.81846345; H 0 -2.01119016 -.81846345', 1.31, .02),
    'NH2': ('N 0 0 .15111603; H 0 1.51574744 -1.04982949; H 0 -1.51574744 -1.04982949', 2.22, .04),
}


def _generators(mf, frozen, excluded, eri):
    """Construct both orders of MP coefficients from Slater-Condon elements."""
    n = mf.mol.nao
    coeff = np.hstack(mf.mo_coeff)
    spin = np.repeat((0, 1), n)
    eps = np.hstack(mf.mo_energy)
    g = np.einsum('pqrs,pi,rj,qk,sl->ijkl', eri, coeff, coeff, coeff, coeff, optimize=True)
    same = spin[:, None] == spin
    g *= same[:, None, :, None] & same[None, :, None, :]
    g = g-g.swapaxes(2, 3)
    occupied = [s*n+i for s in range(2) for i in range(mf.nelec[s])]
    hf = sum(1 << p for p in occupied)
    inactive = {s*n+int(i) for s in range(2) for i in (*frozen[s], *excluded[s])}
    o = [p for p in occupied if p not in inactive]
    v = [p for p in range(2*n) if p not in inactive and p not in occupied]
    rows = []
    first = {}
    for rank in (1, 2):
        for holes in combinations(o, rank):
            for particles in combinations(v, rank):
                if sum(spin[list(holes)]) != sum(spin[list(particles)]):
                    continue
                d, sign = _excite(hf, holes, particles)
                gap = sum(eps[list(holes)])-sum(eps[list(particles)])
                rows.append((d, sign, holes, particles, gap))
                if rank == 2:
                    first[d] = _interaction(d, hf, hf, g)/gap
    amplitudes = []
    for d, sign, holes, particles, gap in rows:
        second = sum(c*_interaction(d, k, hf, g) for k, c in first.items())/gap
        amplitudes.append((holes, particles, sign*first.get(d, 0.), sign*second))
    return hf, amplitudes


def _matrix(dets, terms, *, targets=None):
    """Apply an arbitrary sparse fermion operator to bit determinants."""
    if targets is None:
        targets = dets
    index = {d: j for j, d in enumerate(targets)}
    rows, cols, values = [], [], []
    for holes, particles, coefficient in terms:
        if coefficient == 0.:
            continue
        take = sum(1 << p for p in holes)
        put = sum(1 << p for p in particles)
        for j, det in enumerate(dets):
            if det & take != take or det & put:
                continue
            other, sign = _excite(det, holes, particles)
            rows.append(index[other])
            cols.append(j)
            values.append(sign*coefficient)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(index), len(dets)))


def _basis(n, na, nb):
    return [sum(1 << k for k in (*a, *b))
            for a in combinations(range(n), na) for b in combinations(range(n, 2*n), nb)]


def determinant_spin(mf, ref, eri, frozen, excluded, *, odd_only=False, sector='ee'):
    """Form the full spin ladder and two explicit nested commutators."""
    n = mf.mol.nao
    na, nb = map(int, mf.nelec)
    hf, amplitudes = _generators(mf, frozen, excluded, eri)
    ca, cb = mf.mo_coeff
    flip = ca.T @ mf.get_ovlp() @ cb
    shifts = {'ee': [(0, 0)], 'ip': [(-1, 0), (0, -1)], 'ea': [(1, 0), (0, 1)]}
    sectors = [(na+i, nb+j) for i, j in shifts[sector]]
    dets = [d for i, j in sectors for d in _basis(n, i, j)]
    labels = {d: k for k, d in enumerate(dets)}
    targets = [d for i, j in sectors if j > 0 for d in _basis(n, i+1, j-1)]
    alpha_mask = (1 << n)-1
    projection = np.array([(d & alpha_mask).bit_count()-.5*d.bit_count() for d in dets])
    if odd_only:
        # Separate maps into the same intermediate spin sector, then
        # retain only their interference. No sign flips are needed.
        terms = [[], []]
        for i, j in product(range(n), repeat=2):
            terms[(i < na) != (j < nb)].append(((n+j,), (i,), flip[i, j]))
        even, odd = [_matrix(dets, part, targets=targets) for part in terms]
        spin = even.T @ odd + odd.T @ even
    else:
        terms = [((n+j,), (i,), flip[i, j]) for i, j in product(range(n), repeat=2)]
        ladder = _matrix(dets, terms, targets=targets)
        spin = ladder.T @ ladder + sparse.diags(projection*(projection+1))
    t = _matrix(dets, [(h, p, a) for h, p, a, _ in amplitudes])
    u = _matrix(dets, [(h, p, b) for h, p, _, b in amplitudes])
    a, b = t-t.T, u-u.T
    first = spin @ a-a @ spin
    second = spin @ b-b @ spin + .5*(first @ a-a @ first)
    y = np.zeros((len(dets), len(ref.energy)))
    s = np.zeros_like(y)
    for (holes, particles), row in zip(ref.configurations, ref.coefficients, strict=True):
        h, p = [tuple(int(i+n*q) for q, i in pair) for pair in (holes, particles)]
        det, sign = _excite(hf, h, p)
        y[labels[det]] = sign*row
        if len(h)+len(p) <= 2:
            s[labels[det]] = sign*row
    assert_allclose(y.T @ y, np.eye(len(ref.energy)), atol=1.e-11, rtol=0.)
    d = y-s
    values = y.T @ (spin @ y), y.T @ (first @ y)-d.T @ (first @ d), s.T @ (second @ s)
    if sector == 'ee':
        return values
    return y.T @ (projection[:, None]*y), *values


def _error(x):
    return float(np.max(abs(x), initial=0.))


def _compare(adc, ref, expected, gpu):
    """Compare each order in each cluster and in the entire selected span."""
    if gpu:
        import cupy as xp
    else:
        xp = np
    es = adc._adc_es
    space = Space(adc, xp)
    space.amplitudes(es.t1, es.t2)
    all_roots = tuple(range(len(adc.E)))
    actual = tuple(map(host, space.neutral(all_roots)))
    errors = dict(energy=_error(adc.E-ref.energy[:len(adc.E)]), bare=0., first=0., second=0.,
                  eigenvalues=0., cross=0.)
    # Eigenvectors in the determinant and solver calculations can have
    # different phases, or differ by entire rotations at degeneracies.
    for name, value, exact in zip(('bare', 'first', 'second'), actual, expected, strict=True):
        errors[name] = _error(np.linalg.eigvalsh(value)-np.linalg.eigvalsh(exact))
    for weights in ((1., 1., 1.), (.3, -.7, .5)):
        x = sum(w*b for w, b in zip(weights, actual, strict=True))
        z = sum(w*b for w, b in zip(weights, expected, strict=True))
        errors['cross'] = max(errors['cross'], _error(np.linalg.eigvalsh(x)-np.linalg.eigvalsh(z)))
    groups = uadc_spin.analyze(adc)
    for group in groups:
        idx = np.ix_(group.indices, group.indices)
        errors['eigenvalues'] = max(errors['eigenvalues'],
                                    _error(group.eigenvalues-np.linalg.eigvalsh(sum(expected)[idx])))
        assert_allclose(group.matrix, sum(actual)[idx], atol=1.e-10, rtol=0.)
    native = adc.get_spin_square() if gpu else es.get_spin_square()
    errors['pyscf'] = _error(native[0]-np.diag(sum(actual)))
    for counts, target in zip(native[1], adc._scf.nelec, strict=True):
        assert_allclose(counts, target, atol=1.e-10, rtol=0.)
    assert max(errors.values()) < 2.e-8, errors
    return dict(roots=len(adc.E), groups=len(groups), s2=np.diag(sum(actual)).tolist(), **errors)


def tiny(name, fit, *, corr=False, both=False, gpu=False):
    """Independent fits, valence and asymmetric CVS projections of NH2."""
    mol = uadc_grad.radical()
    mf = uadc_grad.reference(mol, jk=not fit)[0]
    core, frozen = {
        'valence': (None, ((0,), (0,))),
        'nitrogen': (((0,), (0,)), ((), ())),
        'unequal': (((0,), (0, 1)), ((6,), (5,))),
        'offset': (((1, 3), (1,)), ((0, 6), (0, 5, 6))),
    }[name]
    selected = tuple(tuple(range(n)) for n in mf.nelec) if core is None else core
    eri = adc_df.ao_fit(mol) if fit else mol.intor('int2e')
    adc = adc_ee.solve(mf, 4, frozen=frozen, core_orbitals=core, gpu=gpu,
                       correlate_core=corr, include_double_core=both,
                       auxbasis=adc_df.RI if fit else None)
    ref = uadc_xas.determinants(mf, selected, nroots=len(adc.E), frozen=frozen, ao_eri=eri,
                                correlate_core=corr or core is None,
                                include_double_core=both or core is None, configuration_vectors=True)
    expected = determinant_spin(mf, ref, eri, frozen, core if core and not corr else ((), ()))
    return dict(name=name, fit=fit, gpu=gpu, corr=corr, both=both, **_compare(adc, ref, expected, gpu))


def dimer(*, gpu=False):
    """Four exactly coincident spin-mixed roots at dissociation."""
    mol = gto.M(atom='He 0 0 0; He 0 0 25', unit='Bohr', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()
    adc = adc_ee.solve(mf, 5, ncvs=2, gpu=gpu)
    ref = uadc_xas.determinants(mf, ((0, 1), (0, 1)), nroots=8, configuration_vectors=True)
    eri = mol.intor('int2e')
    expected = determinant_spin(mf, ref, eri, ((), ()), ((0, 1), (0, 1)))
    errors = _compare(adc, ref, expected, gpu)
    last, = uadc_spin.analyze(adc, (5, 7))
    assert last.indices == (4, 5, 6, 7)
    assert_allclose(last.eigenvalues, [0., 0., 2., 2.], atol=1.e-10, rtol=0.)
    return dict(name='He2', gpu=gpu, diagonal=np.diag(last.matrix).tolist(),
                principal=last.eigenvalues.tolist(), **errors)


def closed(fit, core, *, gpu=False):
    """Identify the UHF roots by separate RHF singlet and triplet spectra."""
    hf = radc_grad.reference(radc_grad.water(), jk=not fit)[0]
    opts = dict(gpu=gpu, ncvs=1 if core else None, auxbasis=adc_df.RI if fit else None)
    u = adc_ee.solve(hf.to_uhf(), 6, **opts)
    groups = uadc_spin.analyze(u)
    singlet = adc_ee.solve(hf, 6, **opts)
    triplet = adc_ee.solve(hf, 6, triplet=True, **opts)
    pure = uadc_spin.analyze(triplet)
    errors = dict(energy=0., spin=0., correction=0.)
    for g in pure:
        errors['spin'] = max(errors['spin'], _error(g.eigenvalues-2.))
    for g in groups:
        e = np.mean(g.energies)
        selected = [(w, s) for a, s in ((singlet, 0.), (triplet, 2.))
                    for w in a.E if abs(w-e) < 1.e-6]
        assert len(selected) == len(g.indices)
        errors['spin'] = max(errors['spin'], _error(g.eigenvalues-[s for w, s in selected]))
        errors['energy'] = max(errors['energy'], max(abs(e-w) for w, s in selected))
        errors['correction'] = max(errors['correction'], _error(g.first), _error(g.second))
    assert max(errors.values()) < 2.e-8, errors
    return dict(name='water', fit=fit, gpu=gpu, core=core, roots=len(u.E),
                triplets=len(triplet.E), groups=len(groups), **errors)


def _odd_sector(adc, group, native):
    """Resolve 3h1p and 3p1h contractions by parity of the ladder factors.

    Keep amplitudes fixed. Reverse just occupied-virtual ladder blocks.
    Each product with one or three occupied indices then changes sign.
    The one-body part of S_- S_+ remains N_beta by completeness.
    """
    es = adc._adc_es
    if not isinstance(es.U, np.ndarray):
        raise ValueError('use the PySCF host solver for the diagnostic')
    space = Space(adc, np)
    space.amplitudes(es.t1, es.t2)
    for key in ('mov', 'pov', 'mvo', 'pvo'):
        # Transposed pairs share storage. Never change them in place.
        space.data[key] = -space.data[key]
    flipped = space.neutral(group.indices)
    orders = tuple((x-y)/2. for x, y in zip((group.bare, group.first, group.second),
                                           flipped, strict=True))
    # Re-evaluate the independent PySCF 2-RDM contraction using only
    # the sign-reversed opposite-spin MO overlaps, on a private copy.
    trial = copy(es)
    trial.mo_coeff_hf = [c.copy() for c in es.mo_coeff_hf]
    for c, n in zip(trial.mo_coeff_hf, adc._scf.nelec, strict=True):
        c[:, :n] *= -1.
    exact = .5*(native-trial.get_spin_square()[0])[list(group.indices)]
    assert_allclose(np.diag(sum(orders)), exact, atol=2.e-9, rtol=0.)
    return orders


def published(name, *, gpu=False, auxbasis=None, diagnose=False):
    """Valence comparison to Tables I and III of arXiv:2403.06241v2."""
    geometry, energy, excess = PUBLISHED[name]
    mol = gto.M(atom=geometry, unit='Bohr', basis='aug-cc-pvtz', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=2.e-9)
    if auxbasis is None:
        auxbasis = 'def2-qzvpp-ri' if name == 'BeH' else 'aug-cc-pvtz-ri'
    adc = adc_ee.solve(mf, 2 if name == 'BeH' else 1, auxbasis=auxbasis, tol_residual=1.e-8, gpu=gpu)
    result, = uadc_spin.analyze(adc)
    native = adc.get_spin_square() if gpu else adc._adc_es.get_spin_square()
    assert_allclose(np.diag(result.matrix), native[0], atol=2.e-8, rtol=0.)
    detail = {}
    if diagnose:
        odd = _odd_sector(adc, result, native[0])
        detail.update(odd_orders=[np.diag(x).tolist() for x in odd],
                      omitted=(np.linalg.eigvalsh(result.matrix-sum(odd))-.75).tolist())
        assert_allclose(detail['omitted'], excess, atol=.005, rtol=0.)
        assert_allclose(adc.E*HARTREE2EV, energy, atol=.005, rtol=0.)
    return dict(molecule=name, gpu=gpu, auxbasis=auxbasis, dimension=len(adc.U),
                roots=len(adc.E), reference=result.reference_s2-.75,
                ev=float(adc.E[0]*HARTREE2EV), paper_ev=energy, paper_excess=excess,
                bare=float(result.bare[0, 0]-.75), first=float(result.first[0, 0]),
                second=float(result.second[0, 0]), excess=result.excess(.5).tolist(),
                pyscf=_error(np.diag(result.matrix)-native[0]), **detail)


def edge(name, fit, *, gpu=False):
    """Core spin expectations in cc-pVDZ, retaining the other K shell in CO+."""
    core = int(name == 'carbon')
    if name in ('carbon', 'oxygen'):
        mol = gto.M(atom=uadc_xas.CO, basis='cc-pvdz', charge=1, spin=1, verbose=0)
    else:
        mol = uadc_grad.radical(name, basis='cc-pvdz')
    mf = scf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-9)
    adc = adc_ee.solve(mf, 4, core_orbitals=((core,), (core,)), gpu=gpu,
                       auxbasis=adc_df.RI if fit else None)
    groups = uadc_spin.analyze(adc)
    native = adc.get_spin_square() if gpu else adc._adc_es.get_spin_square()
    error = _error(np.concatenate([np.diag(g.matrix) for g in groups])-native[0])
    assert error < 1.e-8, error
    return dict(name=name, fit=fit, gpu=gpu, dimension=adc.dimension, full_rows=len(adc.U), roots=len(adc.E),
                reference=groups[0].reference_s2, energy_ev=(adc.E*HARTREE2EV).tolist(),
                bare=np.concatenate([np.linalg.eigvalsh(g.bare) for g in groups]).tolist(),
                s2=np.concatenate([g.eigenvalues for g in groups]).tolist(), pyscf=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--tiny', action='store_true')
    choice.add_argument('--closed', action='store_true')
    choice.add_argument('--edges', action='store_true')
    choice.add_argument('--published', action='store_true')
    choice.add_argument('--alternate', action='store_true')
    choice.add_argument('--diagnose', action='store_true')
    args = parser.parse_args()
    if args.edges:
        for name in ('NH2', 'CH2', 'carbon', 'oxygen'):
            for fit in (False, True):
                print(json.dumps(edge(name, fit, gpu=args.gpu)), flush=True)
    elif args.closed:
        print(json.dumps(dimer(gpu=args.gpu)), flush=True)
        for fit, core in product((False, True), repeat=2):
            print(json.dumps(closed(fit, core, gpu=args.gpu)), flush=True)
    elif args.published or args.alternate or args.diagnose:
        if args.diagnose and args.gpu:
            parser.error('--diagnose uses the host 2-RDM reference')
        for name in PUBLISHED:
            alt = 'def2-tzvpp-ri' if name == 'BeH' else 'def2-qzvpp-ri'
            result = published(name, gpu=args.gpu, auxbasis=alt if args.alternate else None,
                               diagnose=args.diagnose)
            print(json.dumps(result), flush=True)
    else:
        for fit in (False, True):
            print(json.dumps(tiny('valence', fit, gpu=args.gpu)), flush=True)
            for name in ('nitrogen', 'unequal', 'offset'):
                for corr, both in product((False, True), repeat=2):
                    print(json.dumps(tiny(name, fit, gpu=args.gpu, corr=corr, both=both)), flush=True)


if __name__ == '__main__':
    main()
