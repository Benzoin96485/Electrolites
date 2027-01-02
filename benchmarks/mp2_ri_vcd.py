"""Complex finite-field determinant loops for common-origin and London RI-MP2 VCD."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import df, gto
from scipy.linalg import eigh, solve

from electrolites import mp2_vcd

from . import mp2_ri_motion as ri
from .mp2_vcd import MASS, PEROXIDE, determinants, overlap
from .mp2_vcd_london import dipole

POINT = np.array([.37, -.55, .92])
GAUGES = ['common', 'london']


def system(label):
    if label == 'peroxide':
        return gto.M(atom=PEROXIDE, unit='Bohr', basis='sto-3g', verbose=0)
    return ri.molecule(label)


def fitted(m, basis, field=None):
    """Direct density fitting of AO pairs, including both complex factors."""
    aux = df.addons.make_auxmol(m, basis)
    b = df.incore.aux_e2(m, aux)
    if field is not None:
        ig = df.incore.aux_e2(m, aux, intor='int3c2e_ig1', comp=3)
        b = b-1j*np.einsum('x,xijP->ijP', field, ig)
    b = b.reshape(-1, aux.nao)
    x = solve(aux.intor('int2c2e'), b.T, assume_a='pos')
    return (b @ x).reshape((m.nao,)*4)


def _complex(mf, h, s, field, *, fixed_fit=False):
    """Independent Roothaan iteration with complex AO J and K integrals."""
    m = mf.mol
    scf_fit = getattr(mf, 'with_df', None)
    if scf_fit is None or mf.only_dfj:
        k = m.intor('int2e')
        if field is not None:
            u = -1j*np.einsum('x,xpqrs->pqrs', field, m.intor('int2e_ig1', comp=3))
            k = k+u+u.transpose(2, 3, 0, 1)
    if scf_fit is None:
        j = k
    else:
        j = fitted(m, scf_fit.auxbasis, None if fixed_fit else field)
        if not mf.only_dfj:
            k = j
    dm = mf.make_rdm1().astype(complex)
    for _ in range(500):
        f = (h + np.einsum('pqrs,sr->pq', j, dm)
             - .5*np.einsum('pqrs,qr->ps', k, dm))
        e, c = eigh(f, s)
        o = c[:, :m.nelectron//2]
        d = 2*(o @ o.conj().T)
        if np.max(abs(d-dm)) < 8.e-14:
            return SimpleNamespace(mol=m, mo_coeff=c, mo_energy=e)
        dm += .65*(d-dm)
    raise RuntimeError('complex RHF failed to converge')


def finite(mf, method, frozen, gauge, point, direction, step, seed, *,
           fixed_fit=False, auxbasis=ri.PAIR, field_ecp=None):
    """Evaluate the phase of the normalized overlap around a closed path."""
    m = mf.mol
    if bool(m.has_ecp()) != (field_ecp is not None):
        raise ValueError('supply an independent field_ecp only for ECP calculations')
    rng = np.random.default_rng(seed)
    xyz, charges = m.atom_coords(), m.atom_charges()
    centers = np.array([xyz[k[0]] for k in m.ao_labels(fmt=False)])-point

    def wave(state, field=None):
        phase = rng.normal(size=m.nao)
        if auxbasis is None:
            eri = state.mol.intor('int2e')
            if field is not None:
                u = -1j*np.einsum('x,xpqrs->pqrs', field, m.intor('int2e_ig1', comp=3))
                eri = eri+u+u.transpose(2, 3, 0, 1)
        else:
            eri = fitted(state.mol, auxbasis, None if fixed_fit else field)
        return determinants(state, frozen, phase=phase, eri=eri)

    def metric(left, field):
        if field is None:
            return None
        s = gto.intor_cross('int1e_ovlp', left[0], m)
        r = gto.intor_cross('int1e_r', left[0], m, comp=3)
        return s-.5j*np.einsum('pk,kqp->qp', np.cross(field, centers), r)

    zero = wave(mf)
    displaced = []
    for sign in (-1., 1.):
        mol = m.set_geom_(xyz+sign*step*direction, unit='Bohr', inplace=False)
        displaced.append(wave(ri.solve(mol, method=method, seed=mf.make_rdm1())))
    anchors = [overlap(zero, x) for x in displaced]
    lo, hi = [dipole(x) for x in displaced]
    expectation = (hi-lo)/(2*step)

    hcore = mf.get_hcore() if field_ecp is None else m.intor('int1e_kin')+m.intor('int1e_nuc')
    metric0 = mf.get_ovlp()
    if gauge == 'london':
        b = -.5*m.intor('int1e_giao_irjxp', 3)
        b -= m.intor_asymmetric('int1e_ignuc', 3)+m.intor('int1e_igkin', 3)
        ds = -m.intor('int1e_igovlp', comp=3)
    else:
        with m.with_common_orig(point):
            b = -.5*m.intor('int1e_cg_irxp', 3, hermi=2)
    loops = []
    for i, op in enumerate(np.concatenate([b, m.intor('int1e_ipovlp', 3)])):
        field, s = None, metric0
        if gauge == 'london' and i < 3:
            field = step*np.eye(3)[i]
            s = s+1j*step*ds[i]
        h = hcore+1j*step*op
        if field_ecp is not None:
            origin = point if gauge == 'common' else None
            if i < 3:
                h += field_ecp(m, step*np.eye(3)[i], origin=origin)
            else:
                h += field_ecp(m, np.zeros(3), vector=step*np.eye(3)[i-3])
        state = _complex(mf, h, s, field, fixed_fit=fixed_fit)
        psi = wave(state, field)
        end = overlap(zero, psi, metric=metric(zero, field)).conjugate()
        lo, hi = [a*overlap(x, psi, metric=metric(x, field))*end
                  for a, x in zip(anchors, displaced, strict=True)]
        loops.append((hi-lo).imag/(2*step**2))
    axial = np.array(loops[:3])+.25*charges @ np.cross(xyz-point, direction)
    velocity = 2*np.array(loops[3:])+charges @ direction
    return np.r_[axial, expectation, velocity]


def check(label, method, frozen, gauge, *, step=.001, gpu=False, probe=False):
    """Two increments and unrelated random MO phases in each calculation."""
    m = system(label)
    v = ri.direction(m)
    mf = ri.solve(m, method=method)
    result = mp2_vcd.tensors(mf.to_gpu() if gpu else mf, frozen=frozen, auxbasis=ri.PAIR,
                             origin=POINT, gauge=gauge)
    fields = ('aat', 'apt_expectation', 'apt_velocity')
    actual = np.concatenate([np.einsum('aiy,ai->y', result[k], v) for k in fields])
    values = [finite(mf, method, frozen, gauge, POINT, v, h, seed)
              for h, seed in ((step, 123), (step/2, 483))]
    error = abs(actual-(4*values[1]-values[0])/3)
    moment = dipole(determinants(mf, frozen, eri=fitted(m, ri.PAIR)))
    out = dict(label=label, method=method, frozen=frozen, gauge=gauge, gpu=gpu, step=step,
               moment=ri.maximum(moment-result['dipole_expectation']),
               coarse=ri.maximum(actual-values[0]), refined=ri.maximum(actual-values[1]),
               **{k: ri.maximum(y) for k, y in zip(fields, np.split(error, 3), strict=True)})
    if probe:
        fixed = finite(mf, method, frozen, gauge, POINT, v, step/2, 483, fixed_fit=True)
        out['fixed_fit'] = ri.maximum(fixed[:3]-values[1][:3])
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', default='peroxide')
    p.add_argument('--method', choices=ri.METHODS, default='jk')
    p.add_argument('--frozen', type=int, default=2)
    p.add_argument('--gauge', choices=GAUGES, default='london')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--probe', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.label, args.method, args.frozen, args.gauge,
                           gpu=args.gpu, probe=args.probe), allow_nan=False))
