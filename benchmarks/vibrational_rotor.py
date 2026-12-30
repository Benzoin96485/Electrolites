"""Leading quantum centrifugal shifts for HDO, HF and DF at their RHF minima.

Run python -m benchmarks.vibrational_rotor hf hdo df [--gpu].
"""
import argparse

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_rotor as vr

H, D, O16, F = 1.007825032, 2.014101778, 15.99491462, 18.99840316
CASES = {
    'hf': ('F 0 0 0; H 0 0 .916', [F, H]),
    'df': ('F 0 0 0; H 0 0 .916', [F, D]),
    'hdo': ('O 0 0 0; H 0 .76 .58; H 0 -.76 .58', [O16, H, D]),
}


def derivative_error(ff, t, grad, step):
    """Rebuild both the principal axes and partition at each displaced geometry."""
    m = ff['mass']*nist.AMU2AU

    def free_energy(x):
        r = x-m @ x/m.sum()
        cross = np.cross(r[:, None], np.eye(3))
        inertia = np.einsum('a,aij,aik->jk', m, cross, cross)
        n = 2 if ff['rotor'] == 'linear' else 3
        b = .5/np.linalg.eigvalsh(inertia)[-n:]
        return vr.ensemble(b, t, rtol=1.e-13)['free_energy']

    numeric = []
    for d in ff['displacement']:
        plus = free_energy(ff['coords']+step*d)
        minus = free_energy(ff['coords']-step*d)
        numeric.append((plus-minus)/(2*step))
    return abs(grad-np.array(numeric).T).max()


def evaluate(mf, mass, temperatures, step, extrapolate):
    ff, surfaces = va.scf_surfaces(mf, ('dipole', 'efg'), mass=mass, step=step,
                                   extrapolate=extrapolate)
    t = np.asarray(temperatures)
    results = va.average_surfaces(ff, surfaces, temperature=t, rotation='quantum')
    r = results['dipole']['rotor']
    b, db = r['rotational'], r['inverse_inertia1']
    kt = t[:, None]*nist.BOLTZMANN/nist.HARTREE2J
    classical = -.5*kt*(db/b[:, None]).sum(axis=0)/ff['omega']
    if ff['rotor'] == 'nonlinear':
        np.testing.assert_allclose(va.moments(ff, t, rotation=True)['centrifugal'],
                                   classical, atol=1.e-13, rtol=0.)
    dip = results['dipole']['centrifugal']
    efg = results['efg']['centrifugal']
    print('B (cm^-1)', b*an.CM)
    print('T(K)   Jmax   J2 error bound  quantum mu_z   classical mu_z   quantum Vzz')
    for k, temp in enumerate(t):
        print('%6.2f  %4d    %11.4g  %15.8g  %15.8g  %15.8g' % (
            temp, r['last_j'][k], r['j2_error'][k], dip[k, 2],
            classical[k] @ surfaces['dipole']['first'][:, 2], efg[k, 0, 2, 2]))
    for h in (.001, .0005):
        print('max |dF/dq - central| at h=%.4g   %.4g Eh' %
              (h, derivative_error(ff, t, r['gradient'], h)))
    if len(b) == 3 and np.any(t == 4.):
        # Closed J=1 controls use E=(B+C,A+C,A+B), with three M for each.
        angular = 1.-np.eye(3)
        weights = 3*np.exp(-(angular @ b)/(4*nist.BOLTZMANN/nist.HARTREE2J))
        j1 = weights @ angular/(1.+weights.sum())
        proj = -(db/ff['omega']) @ surfaces['dipole']['first'][:, 2]
        print('4 K  J=0,1 mu_z  %.9g  full terms' % (proj @ j1),
              proj*r['mean_j2'][np.flatnonzero(t == 4.)[0]])
    return dict(omega=ff['omega']*an.CM, dipole=dip, efg=efg, centrifugal=r['centrifugal'],
                angular=r['mean_j2'], dipole_total=results['dipole']['value'],
                efg_total=results['efg']['value'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='+', choices=CASES)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--step', type=float, default=.05)
    parser.add_argument('--extrapolate', action='store_true')
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--temperature', type=float, nargs='+',
                        default=[0., 4., 30., 77., 298.15, 900.])
    args = parser.parse_args()
    for name in args.case:
        atom, mass = CASES[name]
        mol = gto.M(atom=atom, basis=args.basis, verbose=0)
        eq = an.relax(scf.RHF(mol).run(conv_tol=1.e-12), tol=1.e-7)
        print(name, args.basis, 'CPU', eq.e_tot, eq.mol.atom_coords().tolist(), flush=True)
        controls = (mass, args.temperature, args.step, args.extrapolate)
        ref = evaluate(eq, *controls)
        if args.gpu:
            import cupy as cp
            gpu = scf.RHF(eq.mol).to_gpu().run(conv_tol=1.e-12, direct_scf_tol=1.e-15)
            assert isinstance(gpu.mo_coeff, cp.ndarray)
            print(name, 'GPU', gpu.e_tot, flush=True)
            dev = evaluate(gpu, *controls)
            for k in ref:
                print('max GPU-CPU %s   %.5g' % (k, abs(ref[k]-dev[k]).max()))


if __name__ == '__main__':
    main()
