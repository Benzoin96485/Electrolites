"""Check spin-conditioned thermal centrifugal shifts for the two H/D pairs.

python -m benchmarks.rotor_spin [h2 d2 h2o d2o hdo] [--gpu]
"""
import argparse
from dataclasses import replace

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.vibrational_rotor import D, H, O16
from electrolites import anharmonic as an
from electrolites import vibrational_average as va
from electrolites import vibrational_rotor as vr

T = np.array([0., 4., 20., 77., 100., 300., 900., 1800.])
MASSES = {'h2': [H, H], 'd2': [D, D], 'h2o': [O16, H, H], 'd2o': [O16, D, D],
          'hdo': [O16, H, D]}


def spectroscopic_control():
    # Tennyson et al., JPCRD 2001, Table 2, J=1 levels of H2(16)O.
    e = np.array([23.79436, 37.13711, 42.37174])
    b = (.5*e.sum()-e)/an.CM
    spin = vr.SpinStatistics('1H', electronic_parity=1, vibrational_parity=1,
                             exchange_axis=1)
    r = vr.ensemble(b, [100., 300.], spin=spin, rtol=1.e-13)
    print('H2O effective J=1 constants (cm^-1)', b*an.CM)
    for iso, q in [('para', [8.78855, 44.5301]), ('ortho', [26.36458, 133.5904])]:
        value = r[iso]['partition']
        print(iso, 'rigid Q at 100/300 K', value, 'relative to Furtenbacher 2016 Table 2',
              value/q-1.)


def derivative_error(ff, r, h):
    """Displace geometry, recompute the rotor and hold vibration spacings fixed.

    Project the inverse inertia into the exchange-symmetric subspace of
    the equilibrium frame. The removed terms have zero thermal trace at
    equilibrium and test the absence of a first-order odd displacement.
    """
    m = ff['mass']*nist.AMU2AU
    x = ff['coords']
    spin = r['spin']
    axis = spin.exchange_axis
    kw = {}
    if axis is not None:
        v = x[1]+x[2]-2*x[0]
        exchange = 2*np.outer(v, v)/(v @ v)-np.eye(3)
        if spin.vibrational_parity == 'thermal':
            kw['odd_frequency'] = ff['omega'][spin.odd_mode]

    def free(y):
        z = y-m @ y/m.sum()
        cross = np.cross(z[:, None], np.eye(3))
        inertia = np.einsum('a,aij,aik->jk', m, cross, cross)
        if axis is not None:
            inv = np.linalg.inv(inertia)
            b = .25*np.linalg.eigvalsh(inv+exchange @ inv @ exchange)[::-1]
        else:
            b = .5/np.linalg.eigvalsh(inertia)[-2:]
        return vr.ensemble(b, T, spin=spin, rtol=1.e-13, **kw)['free_energy']

    numeric = np.array([(free(x+h*d)-free(x-h*d))/(2*h) for d in ff['displacement']])
    return abs(r['gradient']-numeric.T).max()


def calculate(mf, mass, step=.05, extrapolate=False, checks=True):
    ff, props = va.scf_surfaces(mf, ('dipole', 'efg'), mass=mass, step=step,
                                extrapolate=extrapolate)
    linear = len(mass) == 2
    hdo = mass[-1] != mass[-2]
    controls = {'unweighted': None}
    if not hdo:
        equilibrium = vr.SpinStatistics(electronic_parity=1,
                                        vibrational_parity=1 if linear else 'thermal')
        fixed = replace(equilibrium, ortho_fraction=.75 if mass[-1] == H else 2/3)
        controls.update(equilibrium=equilibrium, fixed=fixed,
                        ortho=replace(fixed, ortho_fraction=1.),
                        para=replace(fixed, ortho_fraction=0.))
    out = {'frequency': ff['frequency']}
    levels = {}
    for label, spin in controls.items():
        res = va.average_surfaces(ff, props, T, rotation='quantum', rotor_options={'spin': spin})
        r = res['dipole']['rotor']
        if label == 'unweighted':
            print('rotational constants cm^-1', r['rotational']*an.CM)
        elif label == 'equilibrium':
            print('assignment', r['spin'])
            print('ortho/para origins cm^-1', r['ortho']['origin']*an.CM, r['para']['origin']*an.CM)
            if checks:
                print('last J', r['last_j'], 'max J^2 error bound', r['j2_error'].max())
                print('T', T, 'ortho fractions', r['ortho']['fraction'])
                print('odd vibrational fractions', r['odd_vibration_fraction'])
        if checks and label in ('fixed', 'equilibrium'):
            print('max |dF/dq - central| Eh, h=.001/.0005', label,
                  [derivative_error(ff, r, h) for h in (.001, .0005)])
        val = dict(angular=r['mean_j2'], energy=r['energy']*an.CM,
                   centrifugal=r['centrifugal'], gradient=r['gradient'],
                   dipole=res['dipole']['centrifugal'], efg=res['efg']['centrifugal'],
                   total_dipole=res['dipole']['value'], total_efg=res['efg']['value'])
        if spin is not None:
            val['fractions'] = r['ortho']['fraction']
        levels[label] = val
    if checks:
        unit = 'Vzz (au)' if linear else 'mu_z (e bohr)'
        print('T (K), centrifugal', unit, *levels.keys())
        for j, t in enumerate(T):
            values = (row['efg'][j, 0, 2, 2] if linear else row['dipole'][j, 2]
                      for row in levels.values())
            print(f'{t:7.2f}', *(f'{value:+.9g}' for value in values))
    for key in levels['unweighted']:
        out[key] = np.array([x[key] for x in levels.values()])
    if not hdo:
        out['fractions'] = levels['equilibrium']['fractions']
        p = controls['fixed'].ortho_fraction
        for key in ('angular', 'energy', 'dipole', 'efg', 'total_dipole', 'total_efg'):
            np.testing.assert_allclose(levels['fixed'][key], p*levels['ortho'][key]+
                                       (1.-p)*levels['para'][key], atol=2.e-12, rtol=0.)
    # The normal-mode phase is arbitrary on each electronic backend.
    out['displacement'] = ff['displacement']
    return out


def compare(cpu, gpu):
    """Align the mode signs before checking the linear force coefficients."""
    overlap = np.einsum('ijk,ijk->i', cpu['displacement'], gpu['displacement'])
    errors = {}
    for key in cpu:
        if key == 'displacement':
            continue
        sign = np.sign(overlap) if key in ('gradient', 'centrifugal') else 1.
        errors[key] = abs(cpu[key]-gpu[key]*sign).max()
    return errors


def reference(name, basis='def2-svp'):
    atom = 'H 0 0 -.37; H 0 0 .37' if len(MASSES[name]) == 2 else 'O 0 0 0; H 0 .76 .58; H 0 -.76 .58'
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    return an.relax(scf.RHF(mol).run(conv_tol=1.e-12), tol=1.e-7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', nargs='*', default=list(MASSES))
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--step', type=float, default=.05)
    parser.add_argument('--extrapolate', action='store_true')
    args = parser.parse_args()
    if not set(args.case) <= MASSES.keys():
        parser.error('choose among '+', '.join(MASSES))
    spectroscopic_control()
    for name in args.case:
        mf = reference(name)
        print(name, 'RHF/def2-SVP', mf.e_tot, mf.mol.atom_coords().tolist(), flush=True)
        settings = (MASSES[name], args.step, args.extrapolate)
        cpu = calculate(mf, *settings)
        if args.gpu:
            import cupy as cp
            gpu = scf.RHF(mf.mol).to_gpu().run(conv_tol=1.e-12, direct_scf_tol=1.e-15)
            assert isinstance(gpu.mo_coeff, cp.ndarray)
            device = calculate(gpu, *settings, checks=False)
            print(name, 'max CPU-GPU differences', flush=True)
            for key, value in compare(cpu, device).items():
                print(f'  {key} {value:.6g}')


if __name__ == '__main__':
    main()
