"""Independent coordinate and mixed-field controls for UHF/UKS local MP2."""
import argparse
import numpy as np
from pyscf import dft, gto, scf

from benchmarks import dlpno_ump2_second as field
from benchmarks.triplet_grad import _polish
from electrolites import dlpno_field, mp2_vcd
from electrolites.dlpno_ump2 import DLPNO_UMP2, tighten

DISPLACEMENT = np.array([[.1, .3, -.1], [.4, -.4, .2], [.6, -.2, .2]])
CASES = dict(radical={}, fitted=dict(fit='J', scaled=True),
             core=dict(fit='JK', frozen=False, scaled=True), distant=dict(atom=field.DIMER))


def direction(case='radical', backend='numpy', step=.001, **options):
    kw = dict(CASES[case], **options)
    xc = kw.get('xc')
    check_adj = not (xc and kw.get('fit') == 'J')
    mp = field.solve(**kw)
    v = DISPLACEMENT
    if case == 'distant':
        v = np.vstack([v, [.3, -.2, .7], [.21, .52, .16]])
    f = field.PROBE
    z = dlpno_field.nuclear_hessian(mp, [v, 0*v], fields=[0*f, f], backend=backend)
    initial = mp.mf.make_rdm1()
    labels = list(z.components)

    def get(t):
        if t == 0:
            a = mp
        else:
            mol = mp.mol.copy().set_geom_(mp.mol.atom_coords()+t*v, unit='bohr')
            if xc:
                mf = dft.UKS(mol, xc=xc)
                mf.grids.level = mp.mf.grids.level
                mf.small_rho_cutoff = 0.
                mf.direct_scf_tol = 1.e-15
            else:
                mf = scf.UHF(mol)
            if kw.get('fit'):
                mf = mf.density_fit(auxbasis='weigend', only_dfj=kw['fit'] == 'J')
            mf.set(conv_tol=1.e-11, max_cycle=200).kernel(initial)
            a = mp.copy_for(tighten(mf, tol=1.e-12))
            a.kernel()
        energies = []
        for k in labels:
            if k == 'reference':
                energies.append(a.mf.e_tot)
            else:
                label, term = k.split('.')
                factor = a.c_os if label == 'ab' else a.c_ss
                energies.append(factor*a.spin_components[label][term])
        g = a.nuc_grad_method().kernel() if check_adj else 0.
        return np.array([*energies, np.sum(g*v), -a.dipole() @ f])

    zero, p, m, q, r = [get(t*step) for t in (0, 1, -1, 2, -2)]
    slope = (8*(p-m)-q+r)/(12*step)
    curvature = (16*(p+m)-30*zero-q-r)/(12*step**2)
    values = np.array([z.components[k][0, 0] for k in labels])
    corr = abs(curvature[:-3]-values[:-1])
    errors = dict(gradient=abs(z.gradient[0]-(zero[-2] if check_adj else sum(slope[:-2]))), dipole=abs(z.gradient[1]-zero[-1]),
                  mixed=abs(z.total[0, 1]-slope[-1]),
                  spin=max(corr), energy=abs(z.total[0, 0]-sum(curvature[:-2])))
    if check_adj:
        errors['hessian'] = abs(z.total[0, 0]-slope[-2])
    print(case, xc, kw.get('fit'), backend, 'step', step, 'd2E', z.total[0, 0], 'd2E_mixed', z.total[0, 1],
          {k: float(v) for k, v in errors.items()}, flush=True)
    return errors, z


def closed(backend='numpy'):
    """The closed-shell full-space limit has an independent RI-MP2 IR driver."""
    mol = gto.M(atom='O 0 0 0; H 0 .8 .62; H .05 -.82 .6', basis='sto-3g', verbose=0)
    rhf = scf.RHF(mol).density_fit(auxbasis='weigend', only_dfj=True)
    rhf.run(conv_tol=1.e-13)
    _polish(rhf)
    ref = mp2_vcd.kernel(rhf, frozen=1, auxbasis=field.AUX)
    u = DLPNO_UMP2(rhf, frozen_core=True, auxbasis=field.AUX, **field.exact_options(), **field.TIGHT)
    z = u.infrared(backend=backend)
    errors = {k: float(abs(z[k]-ref[k]).max()) for k in ('hessian', 'gradient', 'dipole', 'apt')}
    for k in ('frequency', 'ir_intensity'):
        errors[k] = float(abs(z[k]-ref['length'][k]).max())
    print('water', backend, errors, flush=True)
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    args = parser.parse_args()
    for key in CASES:
        direction(key, args.backend)
    closed(args.backend)
