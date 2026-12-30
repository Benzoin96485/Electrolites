"""Test the linear SOC response against complex, finite-field RKB determinants.

    python -m benchmarks.x2c_magnetic_response [--gpu]
"""
import argparse
import json

import numpy as np
from pyscf import gto

from electrolites import efg_hfc, x2c_mean_field as mm, x2c_magnetic_response as resp
from . import magnetic_pc, x2c_coulomb as ref, x2c_gradient as base, x2c_mean_field as mean


def _cross(mol, c):
    """Form the three full pair operators without magnetic Fock derivatives."""
    n = mol.nao
    t = np.zeros((3,)+(2*n,)*4)
    ip = mol.intor('int2e_ipvip1').reshape(3, 3, n, n, n, n)
    t[:, n:, n:, :n, :n] = (ip[[1, 2, 0], [2, 0, 1]] -
                             ip[[2, 0, 1], [1, 2, 0]])/(2*c)**2
    # Take the vector on electron 2 first, then interchange the electron labels.
    ss = mol.intor('int2e_spsp1spsp2').reshape(4, 4, n, n, n, n)
    t[:, n:, n:, n:, n:] = ss[:3, 3].transpose(0, 3, 4, 1, 2)/(2*c)**4
    return t


def _expectation(d, z, t):
    """Spin derivative from Coulomb and exchange expectations for both pairs."""
    n = z.shape[-1]
    one = 2j*np.einsum('aij,ji->a', z, d[0, n:, n:]-d[1, n:, n:])
    two = np.zeros(3, dtype=complex)
    for spin, sign in enumerate((1., -1.)):
        for partner, other in enumerate((1., -1.)):
            pair = np.einsum('ji,lk->ijkl', d[spin], d[partner])
            if spin == partner:
                pair -= np.einsum('li,jk->ijkl', d[spin], d[spin])
            two += 1j*(sign*np.einsum('aijkl,ijkl->a', t, pair)
                       + other*np.einsum('aklij,ijkl->a', t, pair))
    en = np.stack((one, two))
    if np.max(abs(en.imag)) > 2.e-10:
        raise ArithmeticError('expected real SOC energy')
    return en.real


def probe(mol, *, c=12., site=0, gpu=False, step=4.e-3, electric=False):
    r = ref.RKB(mol, c, uncontract=False)
    field = ref.DIRECTION*(.017 if electric else 0.)
    state = mm.solve(mol, light_speed=c, conv_tol_grad=2.e-10, conv_tol=1.e-13,
                     field=field, origin=ref.ORIGIN, gpu=gpu)
    out = resp.analyze(state, [site], g_factors={site: 1.})
    n = mol.nao
    z = mol.intor('int1e_spnucsp')[:3]/(2*c)**2
    base_h = r.h4+r.electric(field)
    with mol.with_common_orig(ref.ORIGIN):
        v = mol.intor('int1e_sprsp').reshape(3, 4, n, n)
    z += np.einsum('a,axij->xij', field, v[:, :3])/(2*c)**2
    t = _cross(mol, c)
    with mol.with_rinv_at_nucleus(site):
        j = -.5j*mol.intor('int1e_prinvxp')
    h = np.zeros((3, 2*n, 2*n), dtype=complex)
    h[:, :n, n:] = j
    h[:, n:, :n] = j.conj().transpose(0, 2, 1)

    def energy(a, b):
        f = base_h+b*h[a]
        mf = mean.dense(mol, c, np.stack([f, f]), rkb=r, conv_tol_grad=1.e-11)
        return _expectation(mf.make_rdm1(), z, t)

    def slope(a, dh):
        return (energy(a, dh)-energy(a, -dh))/(2*dh)

    def diff(delta):
        return np.stack([slope(a, delta) for a in range(3)], axis=-1)

    coarse, fine = diff(step), diff(step/2)
    extrap = (4.*fine-coarse)/3.
    factor = efg_hfc._hyperfine_site(mol, site, {site: 1.})[2]
    expected = np.stack([out[k][0] for k in ('A_orb_1e', 'A_orb_2e')])/factor
    return dict(gpu=gpu, c=c, n=n, site=site, spin=mol.spin, cart=mol.cart, electric=electric,
                zeta=float(out['magnetization_zeta'][0]), residual=out['response_residual'],
                reciprocity=out['reciprocity_error'], coarse=ref.error(coarse, expected),
                fine=ref.error(fine, expected), one=ref.error(expected[0], extrap[0]),
                two=ref.error(expected[1], extrap[1]),
                maximum=float(np.max(abs(expected))), nscf=12,
                negative=float(np.max(abs(out['A_orb_negative']/factor))))



def tiny(label):
    if label in ('finite', 'point', 'cart', 'one'):
        m = ref.cluster(label != 'point', cart=label == 'cart')
        if label == 'one':
            m.charge = 3
            m.build(False, False)
        return m
    if label == 'ch2':
        return gto.M(atom='C 0 0 0;H .1 .77 .73; H .08 -.89 .60', spin=2,
                     basis='sto-3g', verbose=0)
    if label == 'nh':
        return gto.M(atom='N 0 .12 .4;H .4 -.1 -.61', spin=2, basis='sto-3g', verbose=0)
    raise ValueError(label)


def real_case(label, *, gpu=False, rotated=False):
    """Uncontracted cc-pVDZ-DK with the finite nuclear charge model."""
    m = base.system(label)
    r = np.array([[.36, -.48, .8], [.8, .60, .0], [-.48, .64, .60]])
    if rotated:
        m = m.set_geom_(m.atom_coords()@r.T, unit='Bohr', inplace=False)
    state = mm.solve(m, gpu=gpu, light_speed=magnetic_pc.C_ORCA,
                     max_cycle=150, conv_tol_grad=2.e-9, conv_tol=1.e-12)
    out = resp.analyze(state)
    factor = np.array([efg_hfc._hyperfine_site(m, k, None)[2] for k in out['atoms']])
    values = {}
    for key, value in out.items():
        if key.startswith('A_') and value.ndim == 3:
            a = value/factor[:, None, None]
            values[key] = (r.T@a@r if rotated else a).tolist()
    return dict(label=label, n=m.nao, c=magnetic_pc.C_ORCA, rotated=rotated, gpu=gpu,
                energy=state.e_tot, residual=out['response_residual'],
                rcond=out['scaled_rcond'], reciprocity=out['reciprocity_error'],
                workspace=out['workspace_mb'], **values)


CASES = [('finite', 0, False), ('point', 1, True), ('cart', 2, False),
         ('finite', 0, True), ('one', 0, True), ('ch2', 0, False), ('nh', 1, False)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--rotated', action='store_true')
    parser.add_argument('--label', choices=['nh2', 'ph2'])
    parser.add_argument('--case', type=int, choices=range(len(CASES)))
    args = parser.parse_args()
    if args.label:
        row = real_case(args.label, gpu=args.gpu, rotated=args.rotated)
        print(json.dumps(row, allow_nan=False))
        if max(row['residual'], row['reciprocity']) > 2.e-9:
            raise AssertionError(row)
        return
    for i, (label, k, field) in enumerate(CASES):
        if args.case is not None and i != args.case:
            continue
        row = probe(tiny(label), site=k, gpu=args.gpu, electric=field)
        print(json.dumps(dict(case=i, label=label, **row), allow_nan=False), flush=True)
        if max(row['one'], row['two']) > 2.e-8:
            raise AssertionError(row)


if __name__ == '__main__':
    main()
