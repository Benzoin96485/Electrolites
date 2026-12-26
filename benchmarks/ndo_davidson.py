"""Polyene CIS and stability checks with scalar SCF actions and independent starts."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto

from electrolites._population import host
from electrolites.nddo import NDDO
from electrolites.ndo import NDO
from electrolites.ndo_post import _spaces
from electrolites.znddo import ZNDDO

ARCHIVE = Path(__file__).with_name('data')/'ndo_davidson.json'
CASES = {
    'zindo12': (NDO, 'ZINDO/S', 12, False),
    'pm3p10': (NDDO, 'PM3', 10, True),
    'znddo12': (ZNDDO, 'ZNDDO/1', 12, False),
    'pm3p20': (NDDO, 'PM3', 20, True),
    'zindo60': (NDO, 'ZINDO/S', 60, False),
}


def molecule(n, radical):
    """All-trans C_n H_(n+2). Distances in Angstrom."""
    xyz = []
    r = np.zeros(3)
    for i in range(n):
        y = -1 if i % 2 else 1
        xyz.extend([('C', r), ('H', r+np.array([0, -y*1.088, 0]))])
        if i in (0, n-1):
            tip = np.array([(-1 if i == 0 else 1)*np.sqrt(.75), .5*y, 0])
            xyz.append(('H', r+1.088*tip))
        r = r+(1.343 if i % 2 == 0 else 1.455)*np.array([np.sqrt(.75), .5*y, 0])
    return gto.M(atom=xyz, basis='sto-3g', verbose=0, charge=int(radical), spin=int(radical))


def _residual(mf, result, kind):
    """Reapply the scalar SCF Fock contraction to each individual trial."""
    xp = mf._xp
    blocks = _spaces(mf, 0, None)
    static = kind in ('internal', 'breaking')
    triplet = kind in ('triplet', 'breaking')
    if static:
        values = [result.curvature/(2*mf._fac)]
        vectors = [result.rotations]
    else:
        values = result.energies
        vectors = zip(*result.amplitudes)
    norms = []
    for energy, pair in zip(values, vectors):
        tensors = [xp.asarray(x) for x in pair]
        d = xp.stack([o @ x @ v.T for x, (o, v, _) in zip(tensors, blocks)])
        if static:
            d = d+d.swapaxes(-1, -2)
        if triplet:
            d = xp.concatenate((d, -d))
        f = mf._veff(d)
        r = [(gap-energy)*x+o.T @ f[s] @ v
             for s, (x, (o, v, gap)) in enumerate(zip(tensors, blocks))]
        norms.append(np.linalg.norm(np.concatenate([host(y).ravel() for y in r])))
    return max(norms)


def _values(result):
    if hasattr(result, 'curvature'):
        return np.array([result.curvature])
    return result.energies[:4]


def _solve(mf, kind, nroots=4, **kw):
    if kind in ('internal', 'breaking'):
        return mf.stability(spin_breaking=kind == 'breaking', **kw)
    spin = None if mf.unrestricted else kind == 'singlet'
    return mf.cis(nroots, singlet=spin, dipole='ndo', **kw)


def _check(mf, kind, cap):
    start = perf_counter()
    result = _solve(mf, kind, solver='davidson')
    duration = perf_counter()-start
    d = result.diagnostics
    values = _values(result)
    residual = _residual(mf, result, kind)
    if residual > 1.001e-8:
        raise AssertionError(f'scalar Fock residual {residual}')
    # For larger cases change the number of roots, seeds, starting and
    # maximum subspace dimensions, guard count and residual threshold.
    if d.dimension <= 1400:
        check = _solve(mf, kind)
    else:
        if 8e-6*d.dimension**2 > cap:
            try:
                _solve(mf, kind)
            except MemoryError:
                pass
            else:
                raise AssertionError('expected the dense memory check to fail')
        check = _solve(mf, kind, nroots=7, seed=319, solver='davidson',
                       nguess=28, max_space=78, guard_roots=4, tol=2e-9)
    err = max(abs(_values(check)-values))
    if err > 1e-9:
        raise AssertionError(f'root mismatch {err}')
    print(f'  {kind:12} {d.dimension:6d} {d.iterations:4d} {d.matvecs:4d} '
          f'{d.workspace_mb:7.2f} MB {duration:7.3f} s  residual {residual:.3g} '
          f'check {err:.3g}', flush=True)
    return result, dict(values=values.tolist(), dimension=d.dimension,
                        residual=float(residual), guard=float(max(d.guard_residuals)),
                        check=float(err), iterations=d.iterations, matvecs=d.matvecs,
                        estimate_MB=round(d.workspace_mb, 3))


def evaluate(mf, name, cap):
    mf.max_memory = cap
    spin = mf.spin_square()[0]
    print(f'{name} {mf.nao} orbitals, E = {mf.e_tot:.12f}, <S²> = {spin:.7f}', flush=True)
    rows = dict(energy=mf.e_tot, spin=spin)
    kinds = ('uhf', 'internal') if mf.unrestricted else ('singlet', 'triplet', 'internal', 'breaking')
    for kind in kinds:
        result, rows[kind] = _check(mf, kind, cap)
    return rows, result


def case(name, backend):
    cls, method, n, radical = CASES[name]
    mf = cls(molecule(n, radical), method, backend=backend).run()
    rows, mode = evaluate(mf, name, 192.)
    data = {name: rows}
    if name == 'zindo60':
        if mode.stable:
            raise AssertionError('expected a spin-breaking instability')
        # Follow the actual matrix-free negative mode into a broken-symmetry
        # M_S=0 determinant and test its unrestricted stability independently.
        other = NDO(mf.mol, method, backend=backend, unrestricted=True)
        other.damp, other.diis_space = .3, 14
        other.kernel(mode.perturbed_density(mf, angle=.7))
        if other.e_tot > mf.e_tot-.2:
            raise AssertionError('failed to lower the restricted energy')
        data['zindo60u'], second = evaluate(other, 'zindo60u', 320.)
        if not second.stable:
            raise AssertionError('unstable unrestricted solution')
    return data


def verify(data, reference):
    for name, row in data.items():
        ref = reference[name]
        for k, v in row.items():
            if isinstance(v, dict):
                if v['dimension'] != ref[k]['dimension']:
                    raise AssertionError('dimension mismatch')
                a, b = v['values'], ref[k]['values']
            else:
                a, b = v, ref[k]
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-7, err_msg=name+' '+k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--case', action='append', choices=CASES)
    parser.add_argument('--save', type=Path, help='record a fresh run instead of replaying')
    args = parser.parse_args()
    data = {}
    for name in args.case or CASES:
        data.update(case(name, args.backend))
    if args.save:
        args.save.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    else:
        verify(data, json.loads(ARCHIVE.read_text()))
        print('All energies, curvatures and reference spins agree with the archive.')


if __name__ == '__main__':
    main()
