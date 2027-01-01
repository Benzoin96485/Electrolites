"""Neutral core state interaction with independent determinant, adcc and Ar tests.

python -m benchmarks.adc_cvs_soc [--gpu] [--adcc | --argon | --molecule]
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf.data import nist

from electrolites import adc_ee, adc_soc
from .adc_soc import _error, _integrals, explicit, independent_adcc
from .radc_triplet import reference

P_SHELL = (2, 3, 4)


def solve(mf, nr, gpu, frozen, fit, **projection):
    """Run both spin sectors with the same MP reference and independent count checks."""
    s, t = (adc_ee.solve(mf, nr, triplet=q, gpu=gpu, frozen=frozen,
                         auxbasis='cc-pvdz-ri' if fit else None, **projection)
            for q in (False, True))
    data = adc_soc.densities(s, t, verify_count=False)
    return s, t, data


def shell(mf):
    """Keep precisely the three 2p and the first virtual s orbital of closed-shell Ar."""
    n = mf.mol.nelectron//2
    if n != 9 or np.ptp(mf.mo_energy[list(P_SHELL)]) > 1.e-9:
        raise ValueError('expected the degenerate Ar 2p shell')
    labels = mf.mol.ao_labels(fmt=False)
    virt = np.flatnonzero(np.linalg.norm(mf.mo_coeff[
        [i for i, label in enumerate(labels) if not label[2].endswith('s')], n:], axis=0) < 1.e-8)
    a = int(virt[0]+n)
    return tuple(i for i in range(len(mf.mo_occ)) if i != a and i not in P_SHELL)


def _s_fraction(mf, solver):
    """Invariant s-character of the promoted electron in the singlet singles block."""
    # All AOs are on one centre. Overlap is block diagonal in angular momentum.
    s = [i for i, label in enumerate(mf.mol.ao_labels(fmt=False)) if label[2].endswith('s')]
    n = solver._nocc*solver._nvir
    v = solver.U[:n].reshape(solver._nocc, solver._nvir, -1)
    amplitudes = np.einsum('pa,iax->pix', solver.mo_coeff[s, solver._nocc:], v)
    proj = np.einsum('pix,pq,qix', amplitudes, mf.get_ovlp()[np.ix_(s, s)], amplitudes)
    return float(proj/np.sum(v**2))


def angular(mf, data, *, one_electron=False):
    """LS-coupled p-hole and s-electron, with direct Coulomb and exchange."""
    n = mf.mol.nelectron//2
    a, = [i for i in range(n, len(mf.mo_occ)) if i not in shell(mf)]
    c = mf.mo_coeff[:, list(P_SHELL)+[a]]
    g = np.einsum('pqrs,pi,qj,rk,sl->ijkl', mf.mol.intor('int2e'), c, c, c, c, optimize=True)
    et = mf.mo_energy[a]-mf.mo_energy[P_SHELL[0]]-g[0, 0, -1, -1]
    es = et+2.*g[0, -1, 0, -1]
    _error(data.spin_free[1:], np.r_[np.repeat(es, 3), np.repeat(et, 9)], 1.e-9)
    p = c[:, :3]
    z = p.T @ _integrals(mf, None if one_electron else mf.make_rdm1()) @ p
    zeta = np.linalg.norm(z)/np.sqrt(6.)
    # -zeta L.s_h acts only on the hole. J=1 is the only coupled pair.
    w, u = np.linalg.eigh([[es, zeta/np.sqrt(2.)], [zeta/np.sqrt(2.), et+zeta/2.]])
    energies = np.r_[w, et+zeta, et-.5*zeta]
    sizes = np.array([3, 3, 1, 5])
    pos = np.argsort(energies)
    r = p.T @ mf.mol.intor('int1e_r', comp=3) @ c[:, -1]
    f = np.r_[4./3.*w*np.sum(r**2)*u[0]**2, 0., 0.]
    options = dict(method='1e') if one_electron else dict(somf_device=data.metadata['backend'])
    grouped = data.mix(**options).grouped()
    np.testing.assert_equal(list(map(len, grouped['groups'])), sizes[pos])
    return dict(zeta_ev=zeta*nist.HARTREE2EV, exchange_ev=(es-et)*nist.HARTREE2EV,
                bright_ev=(w*nist.HARTREE2EV).tolist(), bright_f=f[:2].tolist(),
                energy=_error(grouped['energy'], energies[pos], 1.e-9),
                strength=_error(grouped['f_length'], f[pos], 1.e-9),
                tensor=_error(grouped['f_length_tensor'],
                              f[pos, None, None]*np.eye(3), 1.e-9))


def controls(gpu, adcc):
    if adcc:
        examples = [
            ('water', 'sto-3g', (), (0,), 2, False, False),
            ('water', 'cc-pvdz', (), (0,), 4, False, False),
            ('formaldehyde', 'cc-pvdz', (), (0, 1), 3, False, False),
        ]
    else:
        examples = [
            ('water', 'sto-3g', (), (0,), 2, False, False),
            ('water', 'sto-3g', (0, 6), (1, 3), 2, False, True),
            ('water', 'sto-3g', (), (0, 2), 3, True, False),
            ('water', 'sto-3g', (), (0, 2), 3, True, True),
            ('hydrogen', 'sto-3g', (), (0,), 1, False, False),
            ('argon', '6-31g', (0, 1), P_SHELL, 1, False, False),
        ]
    for name, basis, frozen, core, nr, correlate, both in examples:
        mf = reference(name, basis, atom='Ar 0 0 0' if name == 'argon' else None)
        projection = dict(core_orbitals=core, correlate_core=correlate, include_double_core=both)
        for fit in (False, True):
            s, t, d = solve(mf, nr, gpu, frozen, fit, **projection)
            if adcc:
                errors = independent_adcc(mf, d, 0, fit, ncvs=len(core))
            else:
                errors = explicit(mf, d, frozen, fit, **projection)
            yield dict(source='adcc' if adcc else 'determinants', molecule=name, basis=basis,
                       gpu=gpu, frozen=frozen, fit=fit, **projection, errors=errors,
                       dimension=len(d.labels), s_window=s.window_sizes, t_window=t.window_sizes)


def argon(gpu):
    mf = reference(basis='6-31g', atom='Ar 0 0 0')
    frozen = shell(mf)
    _, _, data = solve(mf, 1, gpu, frozen, False, core_orbitals=P_SHELL)
    for nuclear in (True, False):
        yield dict(source='angular', gpu=gpu, nuclear=nuclear, frozen=frozen,
                   **angular(mf, data, one_electron=nuclear))
    for basis in ('6-31g', 'aug-cc-pvdz'):
        if basis != '6-31g':
            mf = reference(basis=basis, atom='Ar 0 0 0')
        s, t, data = solve(mf, 1, gpu, (0, 1), False, core_orbitals=P_SHELL)
        fraction = _s_fraction(mf, s)
        for method in ('1e', 'exact'):
            device = 'gpu' if gpu and method == 'exact' else 'cpu'
            result = data.mix(method=method, somf_device=device)
            g = result.grouped()
            sizes = list(map(len, g['groups']))
            np.testing.assert_equal(sizes, [5, 3, 1, 3])
            # From a closed-shell J=0 reference only J=1 is E1-allowed.
            np.testing.assert_allclose(g['f_length'][::2], 0., rtol=0., atol=1.e-15)
            yield dict(source='correlated', basis=basis, gpu=gpu, method=method,
                       s_window=s.window_sizes, t_window=t.window_sizes,
                       sizes=sizes, energy_ev=g['energy_ev'].tolist(),
                       strength=g['f_length'].tolist(),
                       s_fraction=fraction, singles=data.metadata['singles_weight'].tolist())


def molecule(gpu):
    """Window convergence of a sulfur 2p model. No empirical shift or broadening."""
    mf = reference(basis='cc-pvdz', atom='S 0 0 0; H 0 0 1.335; H 1.342 0 -.055')
    for nr in (3, 6, 9):
        start = perf_counter()
        s, t, data = solve(mf, nr, gpu, (0, 1), True, core_orbitals=P_SHELL)
        result = data.mix(somf_device=data.metadata['backend'])
        g = result.grouped()
        elapsed = perf_counter()-start
        k = min(6, len(g['groups']))
        # An invariant diagnostic of borrowing. Each group's total f is
        # weighted by its mean overlap with the lowest triplet manifold.
        first = int(np.count_nonzero(t.E-t.E[0] <= 1.e-8))
        w = g['weights'][len(s.E)+1:len(s.E)+1+first].sum(axis=0)
        strength = g['f_length']
        yield dict(source='H2S', gpu=gpu, basis='cc-pvdz', fit='cc-pvdz-ri', nr=nr,
                   s_window=s.window_sizes, t_window=t.window_sizes,
                   first_s_ev=float(s.E[0]*nist.HARTREE2EV),
                   first_t_ev=float(t.E[0]*nist.HARTREE2EV),
                   first_energies_ev=g['energy_ev'][:k].tolist(), first_f=g['f_length'][:k].tolist(),
                   first_triplet_weighted_f=float(w @ strength), total_f=float(strength.sum()),
                   max_doubles=float(1.-data.metadata['singles_weight'].min()),
                   sum_error=_error(g['f_ss']+g['f_tt']+g['f_interference'], g['f_length']),
                   seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    for name in ('adcc', 'argon', 'molecule'):
        mode.add_argument('--'+name, action='store_true')
    args = parser.parse_args()
    rows = (argon(args.gpu) if args.argon else molecule(args.gpu) if args.molecule else
            controls(args.gpu, args.adcc))
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
