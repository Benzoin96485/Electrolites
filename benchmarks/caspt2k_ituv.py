"""Reproduce the ITUV discrepancy on common CASPT2-K checkpoints.

The alternative contractions here are diagnostic experiments. They deliberately
violate the single F+ operator of Eq. 25. No model selection is exposed by
the production solver. See docs/M5_CASPT2K_ITUV.md.

    python -m benchmarks.caspt2k_ituv [--gpu]
"""
import argparse
import json

import numpy as np
from pyscf import fci

from benchmarks.caspt2k_reference import ARCHIVE, cases, reference
from electrolites import caspt2_gpu as C
from electrolites._population import host
from electrolites.caspt2k import CASPT2K


def _three_strings(ci, nelec, difference):
    """<E_v'u' E_tt' E_uv (F+ - F-)> with (t',u',v') rows and (t,u,v) columns."""
    n = len(difference)
    z = fci.direct_spin1.contract_1e(difference, ci, n, nelec)
    st = C.host_transition_strings(ci, z, n, nelec)
    return st['E', 'E', 'E'].transpose(3, 1, 0, 2, 4, 5).reshape(n**3, n**3)


def _copy_triangle(raw, which):
    if which == 'average':
        return .5*(raw+raw.T)
    if which == 'upper':
        raw = raw.T
    elif which != 'lower':
        raise ValueError('expected lower, upper or average')
    return np.tril(raw) + np.tril(raw, -1).T


class _MixedITUV(CASPT2K):
    """Change just the three-E part of the final F contraction in class A."""

    triangle = 'lower'

    def _model_blocks(self, cls):
        s, b = super()._model_blocks(cls)
        if cls == 'A':
            # Eq. 24 (2021) has 2 delta - E in the middle. Replacing F+
            # with F- only behind the -E leaves the *positive* change below.
            t = _three_strings(self.ci, self.mc.nelecas, self.fock_plus-self.fock_minus)
            # Rotate the three raw indices back to the input orbitals and
            # order the composite index as (u,t,v), v running fastest.
            u = self.fit_rotation
            n = len(u)
            order = np.arange(n**3).reshape(n, n, n).transpose(1, 0, 2).ravel()
            rot = np.kron(np.kron(u, u), u)[:, order]
            raw = rot.T @ t @ rot
            self.asymmetry = float(np.max(abs(raw-raw.T)))
            b['A', 'A'] += rot @ _copy_triangle(raw, self.triangle) @ rot.T
        return s, b


def solve(mc, root=0, *, backend='cpu', method='physical', **options):
    if method == 'plain':
        pt = C.CASPT2(mc, root=root)
    else:
        pt = (CASPT2K if method == 'physical' else _MixedITUV)(mc, root=root)
        pt.active_basis = 'reference'
        if method != 'physical':
            pt.triangle = method
    pt.backend, pt.verbose = backend, 0
    pt.conv_tol, pt.max_cycle = 1.e-10, 400
    for name, value in options.items():
        setattr(pt, name, value)
    pt.kernel()
    if not pt.converged:
        raise ArithmeticError(f'{method} did not converge for root {root}')
    return pt


def summary(pt):
    """Unshifted A minimum, diagonal A correction and coupled correction."""
    sub = next(s for s in pt._subs if s.cls == 'A')
    return np.array([float(sub.D.min()), pt.e_class_d['A'], pt.e_corr])


def replay(backend='cpu', extended=False):
    data = json.loads(ARCHIVE.read_text())
    for key, _, c, states in cases():
        item = data[key]
        mc = reference(c, item['columns'])
        for i, ref in enumerate(states):
            target = np.array([ref['min_den_a'], ref['class_d']['V1_i'], ref['e2']])
            physical = solve(mc, i, backend=backend)
            mixed = solve(mc, i, backend=backend, method='lower')
            if abs(mixed.e_ref-ref['e_ref']) > 1.e-8:
                raise ArithmeticError(f'wrong reference energy for {key}, root {i}')
            den = host(next(s.D for s in mixed._subs if s.cls == 'A'))
            metric = mixed._block_cache['A'][0]['A', 'A']
            smallest = np.linalg.eigvalsh(metric)[-len(den)]
            warnings = [den[mu, j]-value for j, mu, value in item.get('ituv_warnings', [])]
            yield dict(key=key, root=i, target=target, physical=summary(physical),
                       mixed=summary(mixed), bound=physical.class_a_lower_bound,
                       warnings=np.array(warnings), asymmetry=mixed.asymmetry, metric=smallest)
        if extended:
            for run in c['runs']:
                if run['method'] != 'caspt2k' or not run['options']:
                    continue
                for i, ref in enumerate(run['states']):
                    pt = solve(mc, i, backend=backend, method='lower', **run['options'])
                    # For a real shift ORCA includes the shift in the printed
                    # minimum. Its class table also uses a different convention.
                    err = summary(pt)[0] + pt.shift - ref['min_den_a']
                    print(key, run['options'], f'gap {err:+.3e} E2 {pt.e_corr-ref["e2"]:+.3e}')
                    if abs(err) > 1.e-6 or abs(pt.e_corr-ref['e2']) > 5.e-8:
                        raise ArithmeticError(f'option control failed for {key}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    backend = 'gpu' if args.gpu else 'cpu'
    rows = list(replay(backend, extended=True))
    def fmt(a):
        return ' '.join(f'{x:+.4e}' for x in a)

    for r in rows:
        print(f"{r['key']:10s} {r['root']}  physical-target {fmt(r['physical']-r['target'])}"
              f"  mixed-target {fmt(r['mixed']-r['target'])}"
              f"  smallest metric {r['metric']:.4g}  asymmetry {r['asymmetry']:.4g}")
    for k in ('physical', 'mixed'):
        print(k, 'max error (ITUV minimum, diagonal A, coupled E2)',
              np.max([abs(r[k]-r['target']) for r in rows], axis=0))
    w = np.concatenate([r['warnings'] for r in rows])
    print(len(w), 'indexed negative denominators, largest discrepancy', max(abs(w)))
    mc = reference(next(c for key, _, c, _ in cases() if key == 'ch2_sto'),
                   json.loads(ARCHIVE.read_text())['ch2_sto']['columns'])
    for choice in ('physical', 'lower', 'average', 'upper'):
        print('ch2_sto', choice, summary(solve(mc, backend=backend, method=choice)))


if __name__ == '__main__':
    main()
