"""Hermitian and single-denominator controls for the ORCA 7 RI-ADC(2) shift.

    python -m benchmarks.adc_ri_control --helium
    python -m benchmarks.adc_ri_control --water [--adcc]
    python -m benchmarks.adc_ri_control --holdout
    python -m benchmarks.adc_ri_control --blocks

The asymmetric variant is a falsifiable diagnostic, never a production mode.
All calculations are CPU-only. Use one BLAS thread on these small systems.
"""
import argparse
import json

import numpy as np
from scipy.linalg import eigh

from .adc_ri_orca import EV, FITS, HELD, SMALL, TRIPLES, WATER, archive


def _max(x):
    return float(np.max(np.abs(x)))


def omega(row):
    if not row['normal'] or row['exit'] or not row['converged']:
        raise ValueError('incomplete ORCA result')
    return np.asarray(row['ev'])/EV


def _helium_scf(exponents):
    """Independent spherical s-Gaussian RHF without a quantum chemistry library."""
    a = np.asarray(exponents, dtype=float)
    p = a[:, None]+a
    s = (2*np.sqrt(a[:, None]*a)/p)**1.5
    h = s*(3*a[:, None]*a/p-4*np.sqrt(p/np.pi))
    t = p[:, :, None, None]
    eri = 2*s[:, :, None, None]*s*np.sqrt(t*p/((t+p)*np.pi))
    c = eigh(h, s)[1][:, 0]
    for _ in range(200):
        j = np.einsum('abcd,c,d->ab', eri, c, c)
        k = np.einsum('acbd,c,d->ab', eri, c, c)
        f = h+2*j-k
        e, coeff = eigh(f, s)
        if np.linalg.norm(f@c-e[0]*(s@c)) < 2.e-13:
            break
        c = coeff[:, 0]
    else:
        raise RuntimeError('helium RHF did not converge')
    mo = np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, coeff, coeff, coeff, coeff, optimize=True)
    return c@(h+f)@c, e, mo


def two_electron(exponents):
    """Build all normalized spatial singlets from one doubly occupied orbital."""
    ref, e, eri = _helium_scf(exponents)
    gap = e[1:]-e[0]
    k = eri[0, 1:, 0, 1:]
    j = eri[0, 0, 1:, 1:]
    t = -k/(gap[:, None]+gap)
    corr = np.sum(t*k)
    # No triples exist. The second-order singles term is -E_MP2 times I.
    singles = np.diag(gap-corr)+2*k-j
    b, c = np.triu_indices(len(gap))
    doubles = np.diag(gap[b]+gap[c])
    # Brillouin condition for a two-electron RHF at zero external field.
    h = -eri[0, 0, 0, 1:]
    r = eri[0, 1:, 1:, 1:]+np.einsum('b,ac->bac', h, np.eye(len(gap)))
    coupling = (r[b, :, c]+r[c, :, b]).T/np.sqrt(1.+(b == c))
    matrix = np.block([[singles, coupling], [coupling.T, doubles]])
    delta = np.zeros_like(matrix)
    delta[:len(gap), :len(gap)] = .5*(t@k-k@t)
    return ref, corr, matrix, delta


def helium(cases):
    probes = [(f'mini/he-{k}', x) for k, x in SMALL.items()]
    probes.extend((f'heS/exp-{i:02}', exp) for i, exp in enumerate(TRIPLES))
    probes.extend((f'heM/opts-{i:02}', TRIPLES[0]) for i in (0, 3, 5, 6))
    for key, exp in probes:
        row = cases[key]
        ref, corr, matrix, delta = two_electron(exp)
        e, u = np.linalg.eigh(matrix)
        y = np.linalg.eigvals(matrix+delta)
        if _max(y.imag) > 1.e-12:
            raise RuntimeError('nonreal eigenvalue')
        # Match the second rootwise result by singles character, not energy.
        idx = [0]
        singles = (u[:len(exp)-1]**2).sum(axis=0)
        if len(row['ev']) == 2:
            idx.append(int(np.argmax(singles[1:]))+1)
        normal, ordered = e[idx], np.sort(y.real)[idx]
        amplitudes = {}
        if 'pair_01' in row:
            # Phase- and normalization-independent double/single magnitude.
            single = next(x for i, a, x in row['singles'][0] if (i, a) == (0, 1))
            ratio = abs(row['pair_01']/single)
            amplitudes['ratio'] = ratio
            for label, z in [('symmetric', matrix), ('ordered', matrix+delta),
                             ('transpose', matrix-delta)]:
                values, vectors = np.linalg.eig(z)
                v = vectors[:, values.real.argmin()]
                amplitudes[label] = ratio-abs(np.sqrt(2)*v[len(exp)-1]/v[0])
        yield dict(case=key, reference=ref-row['reference'], mp2=corr-row['correlation'],
                   amplitudes=amplitudes,
                   roots=idx, weights=singles.tolist(), standard=normal.tolist(),
                   delta=_max(delta), shift=(omega(row)-normal).tolist(),
                   residual=(omega(row)-ordered).tolist())


def parts(mf, eris):
    """Rebuild the spatial singles matrix and three ordered MP2 products."""
    k = eris.ovvo.transpose(0, 3, 1, 2)
    n, _, m, _ = k.shape
    gap = mf.mo_energy[n:]-mf.mo_energy[:n, None]
    t = -k/(gap[:, None, :, None]+gap[None, :, None, :])
    w, b = 2*t-t.swapaxes(2, 3), 2*k-k.swapaxes(2, 3)
    occ = -np.einsum('ikac,jkac->ij', w, k, optimize=True)
    vir = -np.einsum('ikac,ikbc->ab', w, k, optimize=True)
    q = np.einsum('ikac,jkbc->iajb', w, b, optimize=True).reshape(n*m, n*m)
    cis = np.diag(gap.ravel())+np.einsum('ijab->iajb', 2*k-eris.oovv).reshape(n*m, n*m)
    return cis, np.kron(occ, np.eye(m)), np.kron(np.eye(n), vir), q


def roots(es, eris, singles):
    """A right eigenproblem in PySCF's nonorthogonal spatial representation."""
    from pyscf import lib
    from pyscf.adc import radc_ee

    action = radc_ee.matvec(es, M_ab=singles, eris=eris)
    diag = radc_ee.get_diag(es, M_ab=singles, eris=eris)
    conv, e, vec = lib.linalg_helper.davidson_nosym1(
        lambda xs: [action(x.copy()) for x in xs], list(es.U.T.copy()), diag,
        nroots=len(es.E), tol=1.e-14, tol_residual=1.e-10, lindep=1.e-27,
        max_cycle=150, max_space=70, verbose=0)
    x = np.asarray(vec)
    residual = max(np.linalg.norm(action(v.copy())-w*v) / np.linalg.norm(v)
                   for w, v in zip(e, x))
    # Merely identify the nearby partner. This is not a physical state overlap.
    dots = abs(x@es.U)/(np.linalg.norm(x, axis=1)[:, None]*np.linalg.norm(es.U, axis=0))
    continuity = float(np.min(dots.diagonal()))
    if (not np.all(conv) or not residual < 1.e-8 or np.any(np.diff(e) <= 0) or
            not continuity > .95 or np.any(np.argmax(dots, axis=1) != np.arange(len(e)))):
        raise RuntimeError(f'uncertain root assignment {conv}, {residual}, {dots}')
    return e, x.T, residual, continuity


def fitted_provider(mf, fitted):
    """Use the same fitted tensor for every adcc integral block.

    The ordinary adcc PySCF provider queries the Mole object and can silently
    recover *unfitted* ERIs despite a custom mf._eri. Override this instance.
    """
    from adcc.backends.pyscf import import_scf
    from pyscf import ao2mo

    provider = import_scf(mf)
    builder = provider.eri_builder
    seen = set()

    def integrate(blocks, spins):
        coeff = [builder.coefficients[b+s] for b, s in zip(blocks, spins)]
        seen.add(''.join(blocks))
        shape = tuple(c.shape[1] for c in coeff)
        return ao2mo.general(fitted, coeff, compact=False).reshape(shape)

    builder.compute_mo_eri = integrate
    return provider, seen


def external(mf, fitted, nroots=3):
    """Independent RI-ADC(2) via the explicit adcc fitted provider."""
    import adcc

    provider, seen = fitted_provider(mf, fitted)
    result = adcc.adc2(provider, n_singlets=nroots, conv_tol=1.e-9, output=None)
    if 'OVOV' not in seen or not result.converged:
        raise RuntimeError('adcc skipped fitted integrals or did not converge')
    return result.excitation_energy, result.oscillator_strength, sorted(seen)


def _ratios(row, es, x):
    """Compare magnitudes within one root independently of MO phases or scaling."""
    differences = []
    for root, values in enumerate(row['singles']):
        if len(values) < 2:
            continue
        printed = np.abs([s for i, a, s in values])
        model = np.abs([x[i*es._nvir+a-es._nocc, root] for i, a, s in values])
        k = printed.argmax()
        keep = np.arange(len(values)) != k
        differences.extend((printed/printed[k]-model/model[k])[keep])
    return differences


def _data(case, aux='cc-pvdz-ri'):
    from pyscf import gto, scf

    from .adc_df import ao_fit, fitted_reference, restricted_reference
    from .triplet_grad import _polish

    basis, atoms, charge = case
    m = gto.M(atom=atoms, basis=basis, charge=charge, verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=1.e-7)
    if not mf.converged:
        raise RuntimeError('reference did not converge')
    _polish(mf)
    if _max(mf.get_grad(mf.mo_coeff, mf.mo_occ)) > 1.e-10:
        raise RuntimeError('inconsistent polished orbitals')
    fitted = ao_fit(m, aux)
    ref, _ = restricted_reference(fitted_reference(mf, fitted), 'ee', None)
    eris = ref.transform_integrals()
    es = ref._adc_es
    singles = es.get_imds(eris=eris)
    cis, occ, vir, q = parts(mf, eris)
    raw = occ+vir+q
    error = _max(cis+.5*(raw+raw.T)-singles)
    if not error < 1.e-10:
        raise RuntimeError(f'inconsistent singles matrix {error}')
    return mf, fitted, ref, eris, es, singles, occ, vir, q, error


def _compare(key, row, data, adcc=False):
    mf, fitted, ref, eris, es, singles, _, _, q, error = data
    delta = .5*(q-q.T)
    e, v, residual, overlap = roots(es, eris, singles+delta)
    trans, vt, r, s = roots(es, eris, singles-delta)
    ratios = {name: _ratios(row, es, x)
              for name, x in [('symmetric', es.U), ('ordered', v), ('transpose', vt)]}
    out = dict(case=key, reference=mf.e_tot-row['reference'], mp2=ref.e_corr-row['correlation'],
               standard=es.E.tolist(), shift=(omega(row)-es.E).tolist(), matrix=error,
               prediction=(e-es.E).tolist(), residual=(omega(row)-e).tolist(),
               transpose=_max(e-trans), davidson=max(residual, r), min_cos=min(overlap, s),
               ratios=ratios)
    if adcc:
        ea, f, blocks = external(mf, fitted)
        out.update(adcc_energy=_max(ea-es.E), adcc_strength=_max(f-es.P), blocks=blocks)
    return out


def water(cases, adcc=False):
    for i, aux in enumerate(FITS):
        key = 'v1/'+(aux[:-2].lower() if i else 'tight')
        data = _data(('cc-pvdz', WATER, 0), aux[:-2].lower()+'-ri')
        yield _compare(key, cases[key], data, adcc)


def holdout(cases, adcc=False):
    from pyscf import gto

    for name, case in HELD.items():
        if name != 'lithium':
            key = 'held/'+name
            yield _compare(key, cases[key], _data(case), adcc)
    basis, atoms, charge = HELD['lithium']
    for exponent, keys in [(.1144, ['held/lithium', 'li/auto', 'li/aux']),
                           (.1239, ['li/ao', 'li/both'])]:
        li = gto.basis.load(basis, 'Li')
        if li[-1][0] != 2 or len(li[-1]) != 2:
            raise ValueError('unexpected Li d shell')
        li[-1][1][0] = exponent
        model = _data(({'H': basis, 'Li': li}, atoms, charge))
        for i, key in enumerate(keys):
            out = _compare(key, cases[key], model, adcc and i == 0)
            out['li_d'] = exponent
            yield out


def blocks(cases):
    """Control the first-order singles block, MP2 products and SD couplings separately."""
    from types import SimpleNamespace

    from pyscf.adc import radc

    from .adc_df import fitted_reference

    mf, _, ref, eris, es, singles, occ, vir, q, _ = _data(('cc-pvdz', WATER, 0))
    direct = radc.RADC(fitted_reference(mf, mf.mol.intor('int2e'))).transform_integrals()
    k = -np.einsum('ijab->iajb', direct.oovv-eris.oovv).reshape(singles.shape)
    j = 2*np.einsum('iabj->iajb', direct.ovvo-eris.ovvo).reshape(singles.shape)
    for label, correction, replacements in [
            ('cis', j+k, ()), ('coulomb', j, ()), ('exchange', k, ()),
            ('coupling', 0., ('ovoo', 'ovvv')), ('ovoo', 0., ('ovoo',)),
            ('ovvv', 0., ('ovvv',)), ('direct-kernel-fitted-t', -j, ('ovvo',)),
            ('direct-kernel', 0., ('ovvo', 'oovv', 'ovoo', 'ovvv'))]:
        # PySCF's ERI namespace may be a function carrying attributes.
        # copy.copy on a function would silently mutate the original.
        use = SimpleNamespace(**vars(eris))
        for key in replacements:
            setattr(use, key, getattr(direct, key))
        matrix = es.get_imds(eris=use)+correction
        e, *_ = roots(es, use, matrix)
        yield dict(case=label, shift=(e-es.E).tolist(),
                   residual=(omega(cases['v1/tight'])-e).tolist())
    for label, v in [('O', occ), ('V', vir), ('V+O', vir+occ), ('V-O', vir-occ),
                     ('Q+O', q+occ), ('Q-O', q-occ), ('Q', q)]:
        e, *_ = roots(es, eris, singles+.5*(v-v.T))
        yield dict(case=label, shift=(e-es.E).tolist(),
                   residual=(omega(cases['v1/tight'])-e).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--helium', action='store_const', dest='run', const=helium)
    mode.add_argument('--water', action='store_const', dest='run', const=water)
    mode.add_argument('--holdout', action='store_const', dest='run', const=holdout)
    mode.add_argument('--blocks', action='store_const', dest='run', const=blocks)
    parser.add_argument('--adcc', action='store_true')
    args = parser.parse_args()
    if args.adcc:
        if args.run not in (water, holdout):
            parser.error('use --adcc with --water or --holdout')
        import adcc
        adcc.set_n_threads(1)
    for row in args.run(archive(), **({'adcc': True} if args.adcc else {})):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
