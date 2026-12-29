"""Compare UADC populations with PySCF AO densities and a Cholesky metric.

    python -m benchmarks.uadc_population --cpu-only
    python -m benchmarks.uadc_population
"""
import argparse
import json

import numpy as np
import pyscf
from scipy.linalg import cholesky, eigh, solve_triangular, sqrtm, svdvals

from electrolites import uadc_population
from electrolites._population import host
from .uadc import cpu, reference


def control(mf, kind, frozen=None, nroots=3):
    """Diagonalize every column of the corresponding tiny PySCF operator."""
    ref = cpu(mf, 'ip' if kind == 'cvs' else kind, frozen)
    if kind == 'cvs':
        ref.ncvs = 1
    ref.if_heri_eris = True
    *_, eris = ref.kernel(nroots=nroots)
    es = ref._adc_es
    sigma, diag = es.gen_matvec(eris=eris)
    matrix = np.column_stack([sigma(x) for x in np.eye(len(diag))])
    np.testing.assert_allclose(matrix, matrix.T, atol=1.e-11, rtol=0.)
    w, v = eigh(matrix)
    es.E, es.U = w[:nroots], v[:, :nroots]
    es.P, es.X = es.get_properties(nroots)
    return ref


def decomposition(dm, factor):
    """Independent natural difference orbitals in a Cholesky AO basis."""
    values, vectors = eigh(factor.T @ dm @ factor)
    c = solve_triangular(factor.T, vectors)
    attach = (c * np.maximum(values, 0.)) @ c.T
    detach = (c * np.maximum(-values, 0.)) @ c.T
    return values, attach, detach


def reference_table(mol, ground, excited, attach, detach, signal, method):
    """Explicit AO block traces for atomic charges and spin populations."""
    s = mol.intor_symmetric('int1e_ovlp')
    if method == 'lowdin':
        root = sqrtm(s)

    def population(density):
        m = density @ s if method == 'mulliken' else root @ density @ root
        return np.array([np.trace(m[start:end, start:end])
                         for _, _, start, end in mol.aoslice_by_atom()])

    g = np.stack(list(map(population, ground)))
    e = np.stack(list(map(population, excited)))
    z = mol.atom_charges()
    sg, se = g[0]-g[1], e[0]-e[1]
    out = dict(ground_charges=z-g.sum(0), charges=z-e.sum(0), delta_charges=(g-e).sum(0),
               ground_spin=sg, spin=se, delta_spin=se-sg)
    for key, density in dict(attachment=attach, detachment=detach, **signal).items():
        channels = np.stack(list(map(population, density)))
        out[key] = channels.sum(0)
        if len(channels) == 2:
            out[key+'_spin'] = channels[0] - channels[1]
    return out


def comparison(ref, state):
    """Test all AO operators and both definitions of the difference split."""
    es, mol, i = ref._adc_es, ref.mol, state.index
    ground = np.array(ref.make_ref_rdm1(ao_repr=True))
    excited = np.array(ref.make_rdm1(ao_repr=True))[:, i]
    factor = cholesky(mol.intor_symmetric('int1e_ovlp'), lower=True)
    h = state.to_cpu()
    errors = dict(energy=abs(es.E[i]-h.excitation),
                  ground=np.max(abs(h.ground-ground)), excited=np.max(abs(h.excited-excited)),
                  ndo=0., split=0., populations=0.)
    if es.method_type == 'ee':
        t = np.stack([c @ x[i].T @ c.T for c, x in zip(es.mo_coeff, es.X)])
        if np.vdot(t, h.dm_0k) < 0:
            t = -t
        errors.update(transition=np.max(abs(t-h.dm_0k)), strength=abs(es.P[i]-h.f), nto=0.)
        sym = .5 * (t + t.swapaxes(1, 2))
        signal = dict(transition_0k=sym, transition_k0=sym)
    else:
        x = np.stack([c @ a[:, i] for c, a in zip(es.mo_coeff, es.X)])
        if np.vdot(x, h.dyson) < 0:
            x = -x
        errors.update(dyson=np.max(abs(x-h.dyson)), strength=abs(es.P[i]-h.pole_strength))
        signal = dict(dyson=x[:, :, None]*x[:, None, :])

    for spin in (False, True):
        diff = excited-ground
        channels = diff if spin else diff.sum(0, keepdims=True)
        occ, attach, detach = [np.stack(y) for y in zip(
            *(decomposition(d, factor) for d in channels))]
        ndo = state.ndo(spin_resolved=spin)
        errors['ndo'] = max(errors['ndo'], np.max(abs(host(ndo.occupations)-occ)))
        for block, expect in zip(ndo.split(), (attach, detach)):
            errors['split'] = max(errors['split'], np.max(abs(host(block)-expect)))
        if es.method_type == 'ee':
            transitions = t if spin else t.sum(0, keepdims=True)
            singular = np.stack([svdvals(factor.T @ d @ factor) for d in transitions])
            actual = state.nto(spin_resolved=spin)
            errors['nto'] = max(errors['nto'], np.max(abs(host(actual.singular_values)-singular)))
        result = state.analyze(spin_resolved=spin)
        for method in ('mulliken', 'lowdin'):
            table = reference_table(mol, ground, excited, attach, detach, signal, method)
            for key, expected in table.items():
                errors['populations'] = max(errors['populations'],
                                            np.max(abs(result[method][key]-expected)))
    return {k: float(v) for k, v in errors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    args = parser.parse_args()
    print('PySCF', pyscf.__version__)
    if not args.cpu_only:
        import cupy
        from electrolites.uadc_cvs import CVSIP
        from electrolites.uadc_gpu import UADC
        print('CuPy', cupy.__version__, cupy.cuda.runtime.getDeviceProperties(0)['name'])
    mf = reference()
    for kind in ('ee', 'ip', 'ea', 'cvs'):
        for frozen in (None, ([0], [0, 1, 6])) if kind != 'cvs' else (None,):
            ref = control(mf, kind, frozen)
            models = [('CPU', ref)]
            if not args.cpu_only:
                gpu = CVSIP(mf, ncvs=1) if kind == 'cvs' else UADC(
                    mf, frozen=frozen, method_type=kind, compute_properties=True)
                gpu.kernel(nroots=3)
                models.append(('GPU', gpu))
            for backend, solver in models:
                for state in uadc_population.solve(solver, indices=(0, 1)):
                    errors = comparison(ref, state)
                    print(backend, kind, frozen, state.index, json.dumps(errors))
                    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1.e-8:
                        raise ArithmeticError('population control failed')


if __name__ == '__main__':
    main()
