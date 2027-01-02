"""Test scalar EFG, spin hyperfine and 57Fe response in equilibrium PCM.

Use --gpu to converge both central and displaced NH2 and H2O on the device.
With --iron the FeF3 displacement references always use CPU integrals.
"""
import argparse
import json

import numpy as np
from pyscf import dft, gto, scf, solvent

from benchmarks import efg_hfc_grad as ref, electric_pc_grad as iron
from electrolites import efg_hfc as eh
from electrolites.scalar_rel import scalar_relativistic

CASES = {
    'nh2-x2c': {},
    'h2o-dkh2': dict(method='dkh2', closed=True, xc='pbe0', fit=True),
    'nh2-dkh1': dict(method='dkh1', xc='b3lyp5', pcm='IEF-PCM', surface='SWIG'),
    'nh2-8+': dict(method='nr', single=True, pcm='C-PCM'),
    'nh2-zora': dict(method='zora', pcm='SS(V)PE'),
    'nh2-fit': dict(method='x2c', fit=True, finite=False),
}


def attach(mf, *, gpu=False, pcm='COSMO', surface='ISWIG', order=11, eps=80.151):
    if gpu:
        from gpu4pyscf import solvent as backend
    else:
        backend = solvent
    mf = backend.PCM(mf)
    mf.with_solvent.set(method=pcm, eps=eps, surface_discretization_method=surface,
                        lebedev_order=order)
    return mf


def solve(h, *, method='x2c', closed=False, xc='HF', finite=True, fit=False,
          pcm='COSMO', surface='ISWIG', gpu=False, single=False, outer=False,
          fixed=None, eps=80.151, atomic=False, prepare=None, direct_scf=False,
          only_dfj=False):
    """A broad Gaussian and small c make omitted picture change easier to see."""
    symbols = ('O' if closed else 'N', 'H', 'H')
    mol = gto.M(atom=list(zip(symbols, ref.COORDS+h*ref.DIRECTION)),
                unit='Bohr', basis='6-31g', spin=int(not closed),
                charge=8 if single else 0, verbose=0)
    if finite:
        mol.set_nuc_mod(0, 13.17)
    if xc == 'HF':
        # HF1e bypasses the self-consistent reaction field.
        mf = (scf.RHF if closed else scf.uhf.UHF)(mol)
    else:
        mf = (dft.RKS if closed else dft.UKS)(mol, xc=xc)
        mf.grids.level = 0
        mf.small_rho_cutoff = 0.
    if gpu:
        mf = mf.to_gpu()
    mf = scalar_relativistic(mf, method, grid=(120, 194), light_speed=17.,
                              one_centre=atomic)
    if only_dfj and not fit:
        raise ValueError('RI-J requires fit=True')
    if fit and not outer:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit', only_dfj=only_dfj)
    if prepare is not None:
        mf = prepare(mf)
    elif pcm:
        mf = attach(mf, gpu=gpu, pcm=pcm, surface=surface, eps=eps)
    if fit and outer:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit', only_dfj=only_dfj)
    if fixed is not None:
        # Wrapping the reference may reset a previously built quadrature.
        mf.grids.coords = fixed.coords.copy()
        mf.grids.weights = fixed.weights.copy()
    mf.chkfile = None
    if gpu:
        from gpu4pyscf.scf.diis import CDIIS

        class TightDIIS(CDIIS):
            def push_err_vec(self, xerr):
                super().push_err_vec(1.e5*xerr)
        mf.DIIS = TightDIIS
    else:
        mf.DIIS = ref.TightDIIS
    mf.direct_scf = direct_scf
    mf.diis_space = 12
    mf.run(conv_tol=1.e-13, conv_tol_grad=2.e-10 if gpu else 2.e-11, max_cycle=160)
    del mf.DIIS
    if not mf.converged:
        raise RuntimeError(f'{method} SCF failed at {h} bohr')
    return mf


def response(mf, *, grid_response=True, directions=ref.DIRECTION):
    driver = eh.hfc_grad if mf.with_x2c.method == 'zora' else eh.gradients
    return driver(mf, directions=directions, tol=1.e-11, grid_response=grid_response)


def values(mf, factors, rows=None):
    """Remove the magnetic prefactor. Keep all nine tensor components."""
    v = {}
    if rows is not None:
        def field(key):
            return np.asarray([r['d'+key][0] for r in rows])
        if 'dV' in rows[0]:
            v.update(efg=field('V'), rho=field('rho0'))
        if 'dA' in rows[0]:
            v.update(a=field('A')/factors, spin=field('rho_spin'))
    else:
        if mf.with_x2c.method != 'zora':
            sites = eh.efg(mf)
            v.update(efg=np.asarray([s['V'] for s in sites]),
                     rho=np.asarray([s['rho0'] for s in sites]))
        if mf.mol.spin:
            sites = eh.hfc(mf)
            v.update(a=np.asarray([s['A'] for s in sites])/factors,
                     spin=np.asarray([s['rho_spin'] for s in sites]))
    return v


def compare(*, grid_response=True, h=.001, steps=(2, 1), gradient=None, **options):
    mf = solve(0., **options)
    rows = response(mf, grid_response=grid_response)
    factors = np.array([s.get('prefactor', 1.) for s in rows])[:, None, None]
    analytic = values(mf, factors, rows)
    if gradient is not None:
        g = gradient(mf, grid_response=grid_response)
        analytic['energy'] = np.sum(g * ref.DIRECTION)
    fixed = None if grid_response else mf.grids
    shifts = sorted({i*k for k in steps for i in (-2, -1, 1, 2)})
    displaced = {}
    for i in shifts:
        x = solve(i*h, fixed=fixed, **options)
        if iron._occupied_overlap(mf, x) < .95:
            raise ValueError('check the displaced occupied space')
        if fixed is not None:
            for key in ('coords', 'weights'):
                np.testing.assert_array_equal(iron.host(getattr(x.grids, key)),
                                              iron.host(getattr(fixed, key)))
        displaced[i] = values(x, factors)
        if gradient is not None:
            displaced[i]['energy'] = float(x.e_tot)
    errors = {}
    for k in steps:
        errors[k*h] = {
            name: float(np.max(abs(analytic[name]-iron.spin._five(
                {i: r[name] for i, r in displaced.items()}, k, h))))
            for name in analytic}
    return errors


def wet_iron(mf):
    return attach(mf, pcm='C-PCM', order=17)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--iron', action='store_true')
    parser.add_argument('--case', choices=CASES)
    args = parser.parse_args()
    for name in ([args.case] if args.case else CASES):
        result = compare(gpu=args.gpu, **CASES[name])
        print(name, json.dumps(result), flush=True)
    if args.iron:
        for name in ('dkh22_gauss', 'x2c2'):
            iron.slopes(name, prepare=wet_iron, gpu=args.gpu)


if __name__ == '__main__':
    main()
