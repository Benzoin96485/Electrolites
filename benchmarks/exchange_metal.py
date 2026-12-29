"""Exchange couplings of copper and manganese complexes on the GPU.

    python -m benchmarks.exchange_metal cu2cl6 mn2
    python -m benchmarks.exchange_metal trimer --xyz hakkej.xyz

The structure of the copper trimer is in the supporting information of
10.1021/acs.jctc.2c01022 (section 1.1) and is not part of this repository.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto

from electrolites.exchange import follow_stability, multicenter_exchange
from electrolites.exchange_analysis import (decompose, generalized_projection,
                                            magnetic_orbitals, recompose, spin_levels)

DATA = json.loads((Path(__file__).parent/'data/exchange_analysis_orca7.json').read_text())['metal']
CU2CL6 = ('Cu 1.695738 0 0; Cu -1.695738 0 0; Cl 0 1.553857 0; Cl 0 -1.553857 0; '
          'Cl 3.215816 1.658874 0; Cl 3.215816 -1.658874 0; Cl -3.215816 1.658874 0; '
          'Cl -3.215816 -1.658874 0')


def manganese_dimer():
    """Idealized D2h [Mn(IV)2(mu-O)2(OH)4(NH3)4]: four NH3 on the axis normal to the
    Mn2O2 plane, four terminal OH in the plane (Mn-O 1.80, 1.85, Mn-N 2.08 Angstrom)."""
    half = 1.36
    atoms = [('Mn', (half, 0, 0)), ('Mn', (-half, 0, 0))]
    y = np.sqrt(1.80**2-half**2)
    atoms += [('O', (0, y, 0)), ('O', (0, -y, 0))]
    for sx in (1, -1):
        for sy in (1, -1):
            d = np.array([sx*np.cos(np.pi/4), sy*np.sin(np.pi/4), 0])
            o = np.array([sx*half, 0, 0])+1.85*d
            # O-H in the plane, bent by 110 degrees away from the bridge
            a = np.deg2rad(70)
            h = np.array([d[0]*np.cos(a)+sx*sy*d[1]*np.sin(a),
                          d[1]*np.cos(a)-sx*sy*d[0]*np.sin(a), 0])
            atoms += [('O', o), ('H', o+.965*h)]
        for sz in (1, -1):
            n = np.array([sx*half, 0, sz*2.08])
            atoms.append(('N', n))
            for k in range(3):
                p = 2*np.pi*k/3
                r, up = 1.017*np.sin(np.deg2rad(111.5)), -1.017*np.cos(np.deg2rad(111.5))
                atoms.append(('H', n+[sx*r*np.cos(p), r*np.sin(p), sz*up]))
    return [(a, tuple(float(v) for v in x)) for a, x in atoms]


def system(name, xyz=None):
    """Molecule, centers and spins."""
    if name == 'cu2cl6':
        mol = gto.M(atom=CU2CL6, charge=-2, spin=2, basis='def2-svp', verbose=0)
        return mol, [[0], [1]], [.5, .5]
    if name == 'mn2':
        mol = gto.M(atom=manganese_dimer(), spin=6, basis='def2-svp', verbose=0)
        return mol, [[0], [1]], [1.5, 1.5]
    mol = gto.M(atom=xyz, charge=2, spin=3, verbose=0,
                basis={'default': 'def2-svp', 'Cu': 'def2-qzvpp'})
    return mol, [[0], [1], [2]], [.5]*3


def mean_field(mol, method, df, restricted=False):
    """HF, or Kohn-Sham with the functional ``method``. ROKS starts from the UKS density."""
    import cupy
    from gpu4pyscf import dft, scf
    hf = method == 'hf'
    mf = scf.UHF(mol) if hf else dft.UKS(mol, xc=method)
    if df:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if not hf:
        mf.grids.level = 4
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-11, 1e-6, 200
    mf.kernel()
    if restricted:
        ro = scf.ROHF(mol) if hf else dft.ROKS(mol, xc=method)
        if df:
            ro = ro.density_fit(auxbasis='def2-universal-jkfit')
        if not hf:
            ro.grids.level = 4
        ro.conv_tol, ro.conv_tol_grad, ro.max_cycle = 1e-11, 1e-6, 200
        # without the UKS orbital tags, which ROKS would misread
        ro.kernel(dm0=cupy.asarray(mf.make_rdm1()).copy().view(cupy.ndarray))
        return ro
    return mf


def run(name, method='b3lyp5', *, df=False, restricted=False, relaxed=True, xyz=None):
    """Decomposition and, with ``relaxed``, stable determinants with both fits."""
    mol, centers, spins = system(name, xyz)
    t0 = perf_counter()
    mf = mean_field(mol, method, df, restricted)
    if not mf.converged:
        raise RuntimeError('high-spin SCF')
    out = dict(system=name, method=method, df=df, restricted=restricted, nao=mol.nao,
               e_hs=float(mf.e_tot), t_hs=perf_counter()-t0)
    if not restricted:
        stable, out['hs_hessian'] = follow_stability(mf)
        out['hs_was_stable'] = stable is mf
        mf = stable
    t0 = perf_counter()
    parts = [('decompose', decompose(mf, centers, spins, conv_tol=1e-9, conv_tol_grad=1e-6))]
    if set(spins) == {.5}:
        parts.append(('recompose', recompose(mf, centers, conv_tol=1e-9, conv_tol_grad=1e-6)))
    for key, d in parts:
        out[key] = {k: np.asarray(getattr(d, k)).tolist() for k in
                    ('pairs', 'signs', 'direct', 'kinetic', 'polarization', 'sum', 'weights')}
        out[key].update({k: {a: np.asarray(b).tolist() for a, b in getattr(d, k).items()}
                         for k in ('energies', 'spin_square')})
        if key == 'recompose':
            out[key].update({k: getattr(d, k).tolist() for k in
                             ('kinetic_other', 'hopping', 'repulsion', 'mixing')})
        else:
            out[key].update(yamaguchi={k: float(v) for k, v in d.yamaguchi.items()},
                            aufbau=d.aufbau)
    out['t_parts'] = perf_counter()-t0
    if relaxed and not restricted:
        t0 = perf_counter()
        calc = multicenter_exchange(mf, centers, spins, conv_tol=1e-10, keep_states=True,
                                    stability=True, min_spin=.4)
        gp = generalized_projection(calc)
        levels = spin_levels(gp)
        out['relaxed'] = dict(
            signs=calc.fit.signs.tolist(), energies=calc.fit.energies.tolist(),
            spin_square=calc.spin_square.tolist(), spin_populations=calc.spin_populations.tolist(),
            hessian_minimum=calc.hessian_minimum.tolist(),
            J_nominal=calc.fit.couplings.tolist(), J_projected=gp.couplings.tolist(),
            antiparallel=gp.antiparallel.tolist(), polarization=gp.polarization,
            overlap_square=gp.overlap_square.tolist(),
            pair_square=[magnetic_orbitals(x, centers).pair_square.tolist() for x in calc.states],
            S=levels.S.tolist(), levels_cm=levels.energies.tolist(), time=perf_counter()-t0)
    if f'{name}_{method}' in DATA and not df:
        ref, e = DATA[f'{name}_{method}'], out['decompose']['energies']
        mine = dict(hs_reference=e['nopt'][0], hs_magnetic=e['magnetic'][0], bs_nopt=e['nopt'][1],
                    bs_core=e['core'][1], bs_magnetic=e['magnetic'][1])
        if 'relaxed' in out:
            mine['bs_relaxed'] = out['relaxed']['energies'][1]
        out['minus_orca'] = {k: v-ref['energies'][k] for k, v in mine.items()}
        out['orca_J_cm'] = ref['printed_J_cm']
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('systems', nargs='+', choices=['cu2cl6', 'mn2', 'trimer'])
    parser.add_argument('--method', default='b3lyp5')
    parser.add_argument('--df', action='store_true')
    parser.add_argument('--restricted', action='store_true')
    parser.add_argument('--no-relaxed', action='store_true')
    parser.add_argument('--xyz')
    args = parser.parse_args()
    for name in args.systems:
        print(json.dumps(run(name, args.method, df=args.df, restricted=args.restricted,
                             relaxed=not args.no_relaxed, xyz=args.xyz)), flush=True)
