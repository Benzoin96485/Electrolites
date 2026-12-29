"""Moving-grid dRPA/σ gradients against total-energy displacements on GPU.

    python benchmarks/rpa_grid.py
    python benchmarks/rpa_grid.py --case u-tpss --component all --output results.json
    python benchmarks/rpa_grid.py --case r-pbe-sigma --component all --cpu-control
    python -c 'from benchmarks.rpa_grid import compare_archive; compare_archive()'
    python -c 'from benchmarks.rpa_grid import diagnose_lda; diagnose_lda()'
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from pyscf import dft, gto

from electrolites.rpa import RPA


GEOM = ('O 0 0 .05; H 0 -.757 .587; H .1 .79 .55',
        'N 0 0 0; H .05 .80 .60; H 0 -.82 .63')
# XC, DF reference, RPA options. r = water, u = NH2.
CASES = {
    'r-lda': ('lda,vwn', False, {}),
    'u-lda': ('lda,vwn', False, {}),
    'r-pbe-sigma': ('pbe', False, dict(sigma='PBE_S1')),
    'u-pbe0-df': ('pbe0', True, dict(frozen=1)),
    'r-tpss': ('tpss', False, dict(exx='fit')),
    'u-tpss': ('tpss', False, dict(frozen=1)),
    'u-camb3lyp': ('camb3lyp', False, {}),
}
STEPS = (4e-3, 2e-3, 1e-3)


def diagnose_lda():
    """Monitor tight DIIS, a fresh potential on its last DM and a Newton step."""
    import cupy as cp
    from gpu4pyscf import dft as gdft
    from electrolites import smartscf
    from electrolites.scf_recovery import strict_builds

    mol = gto.M(atom=GEOM[0], basis='6-31g', verbose=0)
    for h in (-.002, .002):
        xyz = mol.atom_coords()
        xyz[2, 1] += h
        for full in (False, True):
            mf = gdft.RKS(mol.set_geom_(xyz, unit='Bohr', inplace=False), xc='lda,vwn')
            mf.small_rho_cutoff, mf.grids.level = 0, 1
            mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9, 200
            history = []

            def capture(e):
                history.append((e['e_tot'] - e['last_hf_e'], float(e['norm_gorb'])))

            mf.callback = capture
            with strict_builds(mf, full_fock=full):
                mf.kernel()
            de, norm = history[-1]
            dm = mf.make_rdm1()
            hcore, potential = mf.get_hcore(), mf.get_veff(dm=dm)
            rebuilt = mf.energy_tot(dm, hcore, potential)
            g = mf.get_grad(mf.mo_coeff, mf.mo_occ, hcore + potential)
            print(f'h={h:+.3f} full={full} DIIS={mf.converged} cycles={mf.cycles} '
                  f'dE={de:.4g} |g|={norm:.4g} E-E(rebuilt)={mf.e_tot-rebuilt:.4g} '
                  f'|g(rebuilt)|={float(cp.linalg.norm(g)):.4g}', flush=True)
            final = smartscf.kernel(mf, start='local', method='nr', mo_coeff=mf.mo_coeff,
                                    mo_occ=mf.mo_occ, check=False, conv_tol_grad=1e-11)
            print(f"  NR={final['status']} steps={final['macro']} "
                  f"|g|={final['gradient_norm']:.4g} E={mf.e_tot:.14f}", flush=True)


def compare_archive():
    """Use the published M3_RPA settings and the existing ORCA output archive."""
    from benchmarks.rpa import DATA, compute

    archive = json.loads(DATA.read_text())
    for label in ('water PBE', 'NH2 PBE', 'water PBE_S1', 'water TPSS_W1'):
        cpu, _, ref = compute(label)
        gpu = RPA(cpu._scf.to_gpu(), auxbasis=cpu.auxbasis, sigma=cpu.sigma,
                  nw=cpu.nw, x0=cpu.x0).run()
        fixed = gpu.gradient().ravel()
        g = gpu.gradient(grid_response=True).ravel()
        orca = np.asarray(archive[label]['gradient'])
        print(f'{label}: max |GPU-CPU| {abs(g-ref).max():.4g}  '
              f'max |grid correction| {abs(g-fixed).max():.4g}  '
              f'max |GPU-ORCA| {abs(g-orca).max():.4g}', flush=True)


def run(name, basis='6-31g', level=1, all_components=False, cpu_control=False,
        tol_grad=1e-10):
    if cpu_control:
        backend = dft
    else:
        import cupy as cp
        from gpu4pyscf import dft as backend
        from electrolites import smartscf
    xc, fit, options = CASES[name]
    spin = int(name.startswith('u'))
    mol = gto.M(atom=GEOM[spin], spin=spin, basis=basis, verbose=0)
    xyz = mol.atom_coords()
    scfs = []

    def energy(system, backend):
        mf = (backend.UKS if spin else backend.RKS)(system, xc=xc)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        mf.grids.level = level
        mf.small_rho_cutoff = 0
        device = backend is not dft
        mf.conv_tol = 1e-11 if device else 1e-13
        mf.conv_tol_grad = 1e-7 if device else tol_grad
        mf.max_cycle = 200
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f'Unconverged {name} SCF for {system.atom_coords()}')
        record = dict(backend='gpu' if device else 'cpu', diis_cycles=int(mf.cycles),
                      coords_bohr=system.atom_coords().tolist())
        # Tight DIIS alone can stagnate at a displaced geometry. Apply the
        # same orbital Newton finalizer at every GPU point before taking E.
        if device:
            mf.conv_tol, mf.conv_tol_grad = 1e-13, tol_grad
            final = smartscf.kernel(mf, method='nr', start='local', check=False,
                                    mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
            if not final['converged']:
                raise RuntimeError(f"{name}: {final['status']}, |g|={final['gradient_norm']}")
            record.update(nr_steps=int(final['macro']), gradient_norm=float(final['gradient_norm']))
        scfs.append(record)
        return RPA(mf, **options).run()

    start = time.perf_counter()
    mp = energy(mol, backend)
    fixed = mp.gradient()
    if not cpu_control:
        cp.cuda.Device().synchronize()
    t = time.perf_counter()
    g = mp.gradient(grid_response=True)
    if not cpu_control:
        cp.cuda.Device().synchronize()
    wall = time.perf_counter() - t
    cpu = mp if cpu_control else energy(mol, dft)
    ref = g if cpu_control else cpu.gradient(grid_response=True)
    err = abs(ref - g).max()
    shift = abs(fixed - g).max()
    drift = abs(g.sum(axis=0)).max()
    source = 'CPU control' if cpu_control else f'GPU, CPU Δg={err:.3g}'
    print(f'{name}: E={mp.e_tot:.12f}  {source}  max correction={shift:.3g}'
          f'  translation={drift:.3g}  Z={mp.z_residual:.2g}  gradient={wall:.2f}s',
          flush=True)
    data = dict(name=name, basis=basis, level=level, atom=GEOM[spin], tol_grad=tol_grad,
                backend='cpu' if cpu_control else 'gpu',
                energy=float(mp.e_tot), cpu_energy=float(cpu.e_tot),
                analytic=g.tolist(), fixed=fixed.tolist(), cpu=ref.tolist(),
                grad_seconds=wall, residual=mp.z_residual, differences=[], scf=scfs)
    for i, j in (np.ndindex(g.shape) if all_components else [(2, 1)]):
        displaced, slopes = [], []
        for h in STEPS:
            pair = []
            for sign in (-1, 1):
                x = xyz.copy()
                x[i, j] += sign*h
                moved = mol.set_geom_(x, unit='Bohr', inplace=False)
                pair.append(float(energy(moved, backend).e_tot))
            displaced.append(dict(step=h, minus=pair[0], plus=pair[1]))
            slopes.append((pair[1] - pair[0]) / (2*h))
        rich = [(4*fine - coarse)/3 for coarse, fine in zip(slopes, slopes[1:])]
        delta = np.asarray(rich) - g[i, j]
        print(f'  ({i},{j}) {g[i,j]:+.10f}  central {slopes}  '
              f'Richardson errors {delta[0]:+.3g}, {delta[1]:+.3g}  '
              f'fixed error {fixed[i,j] - rich[1]:+.3g}', flush=True)
        data['differences'].append(dict(index=[i, j], energies=displaced,
                                        central=slopes, richardson=rich))
    data['wall_seconds'] = time.perf_counter() - start
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append', choices=CASES)
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--tol-grad', type=float, default=1e-10)
    parser.add_argument('--component', choices=('all', '2y'), default='2y')
    parser.add_argument('--cpu-control', action='store_true',
                        help='independently run all SCFs and displacements on the CPU')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = []
    for label in args.case or CASES:
        results.append(run(label, args.basis, args.level, args.component == 'all',
                           args.cpu_control, args.tol_grad))
        if args.output:
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
