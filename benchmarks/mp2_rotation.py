"""Rotational tensors from mixed energy slopes in real Cartesian Gaussian expansions."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import mp2_rotation as rot
from .mp2_london_magnetizability import MODELS as SCALED, _basis, _coeff, _exact, _fit, energy, ri, system
from .mp2_rotation_orca import MASS, base

MODELS = {**SCALED, 'ri-exact': ('exact', ri.PAIR, 1., 1.), 'ri-j': ('j', ri.PAIR, 1., 1.)}

SPIN = np.array([.36, -.48, .8])
AXIS = np.array([.8, .48, -.36])


def inertia(m, mass):
    center = np.average(m.atom_coords(), axis=0, weights=mass)
    inertia = np.zeros((3, 3))
    for r, w in zip(m.atom_coords()-center, mass, strict=True):
        cross = np.cross(np.eye(3), r)
        inertia += w*(cross @ cross.T)
    return center, np.linalg.pinv(inertia, rcond=1.e-8)/nist.AMU2AU


def field(mf, gauge, auxbasis, frozen, site, mass):
    """Only terms linear in the angular velocity and the spin or external field.

    Omitting the explicit local diamagnetic cross term isolates the
    paramagnetic response entering the electronic part of the rotor.
    """
    m = mf.mol
    com, inverse = inertia(m, mass)
    omega = inverse @ AXIS
    norm = np.linalg.norm(omega)
    pos = m.atom_coord(site)
    aug = _basis(m)
    h, s = scf.hf.get_hcore(aug), aug.intor('int1e_ovlp')
    with aug.with_rinv_origin(pos):
        moment = -1j*aug.intor_asymmetric('int1e_prinvxp', 3)
    ops = []
    for origin in (pos, com):
        with aug.with_common_orig(origin):
            ops.append(-.5j*aug.intor('int1e_cg_irxp', comp=3, hermi=2))
    fit = getattr(mf, 'with_df', None)
    if fit is None or mf.only_dfj or auxbasis is None:
        exact = _exact(aug)
    j = _fit(m, aug, fit.auxbasis) if fit is not None else exact
    k = j if fit is not None and not mf.only_dfj else exact
    g = _fit(m, aug, auxbasis) if auxbasis else exact

    def perturb(which, step, sign):
        b = step*omega/norm
        extra = step*sign*SPIN
        if which == 'spin':
            shift = np.einsum('i,ipq->pq', extra, moment)
            origin, op = pos, ops[0]
        else:
            b = b+extra
            origin, op = com, ops[1]
            shift = 0.
        f = h+np.einsum('i,ipq->pq', b, op)+shift
        phase = b if gauge == 'london' else np.zeros(3)
        coeff = _coeff(m, aug, phase, origin)
        c = np.vstack(coeff)
        gj = j(coeff)
        gk = k(coeff) if k is not j else gj
        v = g(coeff) if g is not j else gj
        return energy(mf, c.conj().T @ f @ c, c.conj().T @ s @ c, gj, gk, v, frozen)

    return norm, perturb


def check(model='scs', label='water', frozen=1, gauge='london', *, step=.003, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    site = 1
    if label == 'native':
        m = gto.M(atom=base.WATER, unit='Bohr', basis='def2-svp', verbose=0)
        mass, gn = MASS, 5.58569468
    else:
        m = system(label)
        mass = np.asarray(m.atom_mass_list(isotope_avg=True))
        mass[site] = 2.01410177812
        gn = 0.8574382338
    mf = ri.solve(m, method=method)
    ref = mf.to_gpu() if gpu else mf
    kw = dict(frozen=frozen, gauge=gauge, auxbasis=auxbasis, c_os=os, c_ss=ss, mass=mass)
    spin = rot.spin_rotation(ref, atoms=[site], g_factors={site: gn}, **kw)
    rotor = rot.rotational_g(ref, **kw)
    norm, perturb = field(mf, gauge, auxbasis, frozen, site, mass)
    mp = nist.PROTON_MASS/nist.E_MASS
    scale = -gn*nist.ALPHA**2*nist.HARTREE2J/(mp*nist.PLANCK*1.e3)
    result = dict(model=model, label=label, frozen=frozen, gauge=gauge, gpu=gpu, step=step)
    for key, conversion, x in [('spin', scale, spin), ('rotor', 4*mp, rotor)]:
        diff = []
        for h in (step, step/2):
            slope = (perturb(key, h, 1.)-perturb(key, h, -1.))/(2*h*h)
            diff.append(norm*conversion*np.array([slope[0], os*slope[1]+ss*slope[2]]))
        numerical = (4*diff[1]-diff[0])/3
        if key == 'spin' and label == 'native':
            inv = inertia(m, mass)[1]
            el = x['electronic'][0]
            swapped = (el @ np.linalg.inv(inv)).T @ inv
            result.update(analytic_khz=float(SPIN @ el @ AXIS),
                          numerical_khz=float(numerical.sum()),
                          transposed_khz=float(SPIN @ swapped @ AXIS))
        for target, exp in zip(('scf', 'corr'), numerical, strict=True):
            item = x['electronic_'+target]
            item = item[0] if key == 'spin' else item
            result[key+'_'+target] = float(abs(SPIN @ item @ AXIS-exp))
            if key == 'spin' and target == 'corr':
                inv = inertia(m, mass)[1]
                swapped = (item @ np.linalg.pinv(inv)).T @ inv
                result['swapped'] = float(abs(SPIN @ swapped @ AXIS-exp))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gauge', choices=('common', 'london'), default='london')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, args.gauge, gpu=args.gpu),
                     allow_nan=False))
