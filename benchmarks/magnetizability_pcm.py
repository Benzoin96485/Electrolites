"""C-PCM magnetizability comparisons with independently generated ORCA 7 tensors.

    python -m benchmarks.magnetizability_pcm --write-inputs DIR
    python -m benchmarks.magnetizability_pcm --collect DIR
    python -m benchmarks.magnetizability_pcm h2o2_camb3lyp h2o2_camb3lyp_shift --diagnose
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from pyscf.dft.gen_grid import LEBEDEV_ORDER

from benchmarks import magnetizability as vacuum
from electrolites import magnetizability as mag, td_point_potential
from electrolites._population import host

DATA = Path(__file__).with_name('data')/'magnetizability_pcm_orca7.json'
ORDERS = {v: k for k, v in LEBEDEV_ORDER.items()}


def inputs():
    for label, ref in json.loads(vacuum.DATA.read_text())['cases'].items():
        for n in (110, 590):
            deck = re.sub(r'^Nuclei =.*\n', '', ref['input'], flags=re.M)
            deck = deck.replace(' Mass2016', ' Mass2016 CPCM(Water) NoAutoStart')
            deck = deck.replace('%scf ', f'%cpcm num_leb {n} end\n%scf ')
            yield f'{label}_{n}', deck


def collect(work):
    cases = {}
    for name, deck in inputs():
        d = work/name
        result = vacuum.parse(d)
        n = int(name.split('_')[-1])
        cavity = (d/'calc.cpcm').read_text()
        points = int(re.search(r'(\d+)\s+# Number of surface points', cavity)[1])
        grid = int(re.search(r'(\d+)\s+# Number of Leb. points', cavity)[1])
        if result['input'] != deck or grid != n or points <= 0:
            raise ValueError(f'unexpected input or cavity for {name}')
        out = (d/'calc.out').read_text()
        diel = float(re.search(r'CPCM Dielectric\s+:\s+(\S+)', out)[1])
        cases[name] = dict(result, points=points, num_leb=n, dielectric_energy=diel)
    return dict(version='ORCA 7.0.0', cases=cases)


def solve(row, *, gpu=False, point=True):
    mf = vacuum.driver(row)
    # A converged vacuum guess removes an oscillation in the HO2 UHF solve.
    dm0 = None
    if mf.mol.spin:
        vac = mf.copy().run(conv_tol=1.e-11, max_cycle=200)
        if not vac.converged:
            raise RuntimeError('vacuum guess did not converge')
        dm0 = vac.make_rdm1()
    if gpu:
        mf = mf.to_gpu()
        if dm0 is not None:
            import cupy
            dm0 = cupy.asarray(dm0)
    kw = dict(lebedev_order=ORDERS[row['num_leb']], eps=80.151)
    if point:
        mf = td_point_potential.attach(mf, width_table='jpcb2005', switch_cutoff=1.e-7, **kw)
    else:
        mf = mf.PCM()
        mf.with_solvent.set(**kw)
    mf.run(dm0=dm0, conv_tol=1.e-12, conv_tol_grad=1.e-7, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('solvated SCF did not converge')
    return mf


def exchange_control(mf):
    """Change only explicit exchange in the Hessian, retaining the solved orbitals."""
    bare = mf.undo_solvent()
    xp, (omega, alpha, hyb, _) = mag._reference(bare, 1.e-10, 80)
    co, _, _, restricted, fac = mag._orbitals(bare, xp)
    occ, e = host(mf.mo_occ), host(mf.mo_energy)
    if restricted:
        occ, e = occ[None], e[None]
    energies = [a[b > 0] for a, b in zip(e, occ)]
    args = bare, [host(c) for c in co], energies, fac
    centers = mag._centers(mf.mol)
    with mag._origin(mf.mol):
        nominal = mag._second_order(*args, (omega, alpha, hyb, 'HF'), centers)
        full = mag._second_order(*args, (0., 1., 1., 'HF'), centers)
    return nominal-full


def compare(row, *, gpu=False, point=True, diagnose=False):
    mf = solve(row, gpu=gpu, point=point)
    points = len(mf.with_solvent.surface['grid_coords'])
    if point and points != row['points']:
        raise ValueError(f"surface count changed from {row['points']} to {points}")
    m = mag.magnetizability(mf)
    ref = np.asarray(row['magnetizability'])
    diff = m['total']-ref
    out = dict(points=points, energy=float(mf.e_tot)-row['energy'],
               dielectric=float(mf.scf_summary['e_solvent'])-row['dielectric_energy'],
               isotropic=float(m['isotropic']), orca=float(ref.trace()/3),
               tensor_error=float(abs(diff).max()), residual=float(m['magnetic_residual']))
    if diagnose:
        out['unscaled_explicit_error'] = float(abs(diff+exchange_control(mf)).max())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--write-inputs', type=Path)
    g.add_argument('--collect', type=Path)
    p.add_argument('--gpu', action='store_true', help='HF or GGA cases only')
    p.add_argument('--gaussian', action='store_true', help='use the backend default cavity and ESP')
    p.add_argument('--diagnose', action='store_true')
    names = sorted({s.rsplit('_', 1)[0] for s, _ in inputs()})
    p.add_argument('cases', nargs='*', help=', '.join(names))
    a = p.parse_args()
    if a.write_inputs:
        for key, deck in inputs():
            path = a.write_inputs/key
            path.mkdir(parents=True, exist_ok=True)
            (path/'calc.inp').write_text(deck)
        return
    if a.collect:
        DATA.write_text(json.dumps(collect(a.collect), indent=1)+'\n')
        return
    if set(a.cases)-set(names):
        p.error('unrecognized case name')
    for name, row in json.loads(DATA.read_text())['cases'].items():
        if a.cases and name.rsplit('_', 1)[0] not in a.cases:
            continue
        if a.gpu and 'tpss' in name:
            if a.cases:
                p.error('meta-GGA response requires a CPU reference')
            print(name, 'skipped, meta-GGA requires CPU')
            continue
        print(name, json.dumps(compare(row, gpu=a.gpu, point=not a.gaussian,
                                       diagnose=a.diagnose)), flush=True)


if __name__ == '__main__':
    main()
