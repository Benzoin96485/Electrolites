"""Independent tests of magnetic operators in Dirac Kramers pairs."""
import argparse
from itertools import combinations
import json
from math import comb

import numpy as np
import scipy.linalg as la
from scipy.special import erf
from pyscf import dft, gto, lib

from electrolites import x2c_spinor as sp, spinor_doublet as sd
from electrolites._population import host
from .x2c_spinor import molecule


def maximum(a):
    return float(np.max(abs(a)))


def hydrogenic(z, count=110, largest=1.e17, *, gpu=False):
    """Point-source 1s ion. The magnetic comparison omits the nuclear prefactor."""
    shells = [[0, [t*z*z, 1.]] for t in np.geomspace(largest, .018, count)]
    m = gto.M(atom=[(z, (0., 0., 0.))], basis=shells, spin=1, charge=z-1, verbose=0)
    gamma = np.sqrt(1.-(z/lib.param.LIGHT_SPEED)**2)
    if gamma <= .5:
        raise ValueError('point hyperfine integral diverges')
    y = sd.one_electron(m, gpu=gpu)
    g = (2./3.)*(1.+2.*gamma)
    h = 8./(3.*gamma*(2.*gamma-1.))
    a = y.hyperfine[0].reduced/z**3
    return dict(z=z, count=count, largest=largest, gpu=gpu, energy=y.energy,
                e_error=abs(y.energy+z**2/(1.+gamma)), g=float(np.trace(y.g)/3.),
                g_error=maximum(y.g-g*np.eye(3)), h=float(np.trace(a)/3.),
                h_rel=maximum(a/h-np.eye(3)))


def trimer(heavy=False):
    return gto.M(atom='H1 0 0 0; H .11 .36 1.35; H .19 -.24 -.84',
                 spin=1, basis={'H1': 'cc-pvdz', 'H': 'sto-3g'} if heavy else 'sto-3g',
                 verbose=0)


def _time_reverse(m, c):
    idx = np.asarray(m.time_reversal_map())
    out = np.empty_like(c)
    for j in (0, len(idx)):
        out[j+abs(idx)-1] = np.sign(idx)[:, None]*c[j:j+len(idx)].conj()
    return out


def _fock_space(c):
    """Expand two determinants and apply one creation/annihilation pair at a time."""
    n, k = c.shape[1:]
    if comb(n, k) > 50000:
        raise ValueError('small determinant control only')
    dets = list(combinations(range(n), k))
    lookup = {d: i for i, d in enumerate(dets)}
    v = np.linalg.det(c[:, np.asarray(dets)])
    if maximum(v.conj()@v.T-np.eye(2)) > 1.e-10:
        raise ArithmeticError('pair lost orthonormality')
    d = np.zeros((2, 2, n, n), dtype=complex)
    for ket, cols in enumerate(dets):
        for step, q in enumerate(cols):
            rest = cols[:step]+cols[step+1:]
            for p in range(n):
                if p in rest:
                    continue
                final = tuple(sorted((*rest, p)))
                sign = (-1)**(step+final.index(p))
                bra = lookup[final]
                d[:, :, q, p] += sign*np.outer(v[:, bra].conj(), v[:, ket])
    return len(dets), d


def determinants(*, heavy=False, gpu=False, light_speed=12., exponent=4.7):
    """Cross-check signed two-state matrices using complex spherical integrals."""
    mol = trimer(heavy)
    x = sp.solve(mol, gpu=gpu, light_speed=light_speed)
    z = (.12, -.19, .33)
    y = sd.project(x, origin=z, magnetization=exponent)
    s = np.vstack(mol.sph2spinor_coeff())
    u = la.block_diag(s, s)
    occ = u.conj().T@host(xp_stack(x)@x.mo_coeff[:, :mol.nelectron])
    t = _time_reverse(mol, occ)
    partner = u.conj().T@host(sd._partner(xp_stack(x)@x.mo_coeff[:, :mol.nelectron]))
    if maximum(t-partner) > 1.e-10 and maximum(t+partner) < 1.e-10:
        t = -t
    if maximum(t-partner) > 1.e-10:
        raise ArithmeticError('time reversal maps disagree')
    metric = la.block_diag(mol.intor('int1e_ovlp_spinor'), mol.intor('int1e_spsp_spinor'))
    factor = la.cholesky(metric)
    inv = la.inv(factor)
    count, d = _fock_space(factor@np.stack([occ, t]))

    def check(ls, target):
        zero = np.zeros_like(ls)
        op = np.block([[zero, ls], [ls.conj().swapaxes(1, 2), zero]])
        v = np.einsum('abji,xij->xab', d, inv.conj().T@op@inv)
        return maximum(target-v)

    with mol.with_common_orig(z):
        err = check(2.*light_speed*mol.intor('int1e_cg_sa10sp_spinor'), y.zeeman)
    errors = []
    for h in y.hyperfine:
        with mol.with_rinv_origin(mol.atom_coord(h.atom)), mol.with_rinv_zeta(h.zeta):
            op = light_speed*mol.intor('int1e_sa01sp_spinor')
        errors.append(check(op, h.operator))
    return dict(count=count, gpu=gpu, e=x.e_tot, g=y.g.tolist(), exponent=exponent,
                h=errors, zeeman=err, overlap=y.overlap_singular_values.tolist())


def xp_stack(x):
    return x._system.xp.vstack((x.large, x.small))



def _pair(m, c):
    # Generalized eigenproblem in libcint's spherical spinors. Both
    # degenerate vectors are kept, with no choice of pseudospin axes.
    s = m.intor('int1e_ovlp_spinor')
    t = m.intor('int1e_spsp_spinor')
    v = m.intor('int1e_nuc_spinor')
    w = m.intor('int1e_spnucsp_spinor')
    h = np.block([[v, c*t], [c*t, w-2*c*c*t]])
    e, a = la.eigh(h, la.block_diag(s, t))
    k = len(s)
    u = np.vstack(m.sph2spinor_coeff())
    coeff = la.block_diag(u, u)@a[:, k:k+2]
    return float(e[k]), coeff.reshape(2, 2, m.nao, 2)


def _dots(v):
    """sigma dot a using explicit Cartesian components."""
    x, y, z = np.moveaxis(v, -1, 0)
    return np.stack([z, x-1j*y, x+1j*y, -z], axis=-1).reshape(*x.shape, 2, 2)


def grid_reference(m, c, eps, coeff, gauge, balance, origin, zeta, grid, step):
    """Real-space energies in finite fields on the unperturbed pair.

    Evaluate the upper and lower components and sigma.pi times the upper
    component pointwise, including the London phase and vector potential.
    Form h(B) - epsilon S(B), then differentiate its 2 by 2 matrix. The
    zero-field eigenvalue removes the field-induced metric derivative.
    """
    g = dft.gen_grid.Grids(m)
    g.atom_grid, g.prune, g.alignment = grid, None, 1
    g.build()
    dr = g.coords[:, None, :]-m.atom_coords()
    r = np.linalg.norm(dr, axis=-1)
    potential = np.zeros(len(g.coords))
    for k, charge in enumerate(m.atom_charges()):
        a = m._env[m._atm[k, gto.PTR_ZETA]]
        potential -= charge*(erf(np.sqrt(a)*r[:, k]) if a else 1.)/r[:, k]
    ao = dft.numint.eval_ao(m, g.coords, deriv=1)
    funcs, kinetic = [], []
    for i, j in m.aoslice_by_atom()[:, 2:]:
        phi = np.einsum('gi,asik->agsk', ao[0, :, i:j], coeff[:, :, i:j])
        p = -1j*np.einsum('xgi,asik->agskx', ao[1:, :, i:j], coeff[:, :, i:j])
        t = np.stack([p[:, :, 0, :, 2]+p[:, :, 1, :, 0]-1j*p[:, :, 1, :, 1],
                      p[:, :, 0, :, 0]+1j*p[:, :, 0, :, 1]-p[:, :, 1, :, 2]], axis=2)
        funcs.append(phi)
        kinetic.append(t)
    f, kin = np.stack(funcs, axis=2), np.stack(kinetic, axis=2)

    def dot(a, b):
        return np.einsum('gsi,gsj->ij', a.conj(), b)

    def energy(axis, field):
        if gauge == 'london':
            a = .5*field*np.cross(axis, dr)
            phase = np.exp(-.5j*field*g.coords@np.cross(axis, m.atom_coords()).T)
            phase = phase[:, :, None, None]
        else:
            a = .5*field*np.cross(axis, g.coords[:, None, :]-origin)
            phase = 1.
        angular = _dots(a)@f
        large = np.sum(phase*f[0], axis=1)
        p = np.sum(phase*(kin[0]+angular[0]), axis=1)
        s = np.sum(phase*(kin[1]+(angular[1] if balance == 'rmb' else 0.)), axis=1)
        e = dot(large, (g.weights*(potential-eps))[:, None, None]*large)
        e += dot(s, (g.weights*(potential-eps-2*c*c))[:, None, None]*s)
        k = c*dot(p, g.weights[:, None, None]*s)
        return e+k+k.conj().T

    def diff(h):
        return np.stack([(energy(axis, h)-energy(axis, -h))/h for axis in np.eye(3)])

    coarse, fine = diff(step), diff(.5*step)
    y = (4*fine-coarse)/3.
    large = f[0].sum(axis=1)
    s = kin[1].sum(axis=1)
    nucleus = []
    for k in range(m.natm):
        d, radius = dr[:, k], r[:, k]
        scale = radius*np.sqrt(zeta)
        factor = ((erf(scale)-2.*scale*np.exp(-scale**2)/np.sqrt(np.pi))
                  if zeta else 1.)
        field = d*(factor*g.weights/radius**3)[:, None]
        b = c*np.stack([dot(large, _dots(np.cross(a, field))@s) for a in np.eye(3)])
        nucleus.append(b+b.conj().swapaxes(1, 2))
    return y, np.asarray(nucleus), maximum(fine-coarse)


def grid_check(*, gpu=False, gauge='london', balance='rmb', origin=(.23, .07, -.45),
               grid=(60, 302), step=.002, zeta=3.6, c=12.):
    m = molecule('one')
    m.set_nuc_mod(0, 8.)
    epsilon, coeff = _pair(m, c)
    o = None if gauge == 'london' else origin
    x = sd.one_electron(m, gpu=gpu, gauge=gauge, balance=balance,
                        origin=o, light_speed=c, magnetization=zeta or 'point')
    op, h, change = grid_reference(m, c, epsilon, coeff, gauge, balance, origin, zeta, grid, step)
    # Products of two moment matrices are independent of the Kramers basis.
    metric = 2.*np.einsum('aij,bji->ab', op, op)
    mixed = 2.*np.einsum('aij,kbji->kab', op, h)
    target = np.stack([x.g@v.reduced for v in x.hyperfine])
    return dict(gpu=gpu, gauge=gauge, balance=balance, grid=grid, g=x.principal_magnitudes.tolist(),
                energy=abs(epsilon+m.energy_nuc()-x.energy), field_change=change,
                G=maximum(x.G-metric), mixed=maximum(target-mixed))



def origin_check(*, gpu=False, c=12.):
    """Common-origin dependence and translation of all centers and their London phases."""
    m = molecule('one')
    shift = np.array([1.32, -.64, .91])
    moved = m.set_geom_(m.atom_coords()+shift, unit='Bohr', inplace=False)
    rows = {}
    for balance in ('rkb', 'rmb'):
        for gauge in ('common', 'london'):
            opts = dict(gpu=gpu, light_speed=c, gauge=gauge, balance=balance)
            a = sd.one_electron(m, **opts)
            b = sd.one_electron(moved, **opts)
            v = dict(g=a.principal_magnitudes.tolist(), translated=maximum(a.G-b.G))
            if gauge == 'common':
                d = sd.one_electron(m, origin=a.origin+shift, **opts)
                v['shifted'] = maximum(a.G-d.G)
            rows[balance+'-'+gauge] = v
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--atom', type=int)
    parser.add_argument('--grid', type=int, nargs=2)
    parser.add_argument('--balance', choices=['rkb', 'rmb'], default='rmb')
    parser.add_argument('--gauge', choices=['london', 'common'], default='london')
    parser.add_argument('--heavy', action='store_true')
    parser.add_argument('--point', action='store_true')
    parser.add_argument('--origin', action='store_true')
    args = parser.parse_args()
    if args.atom is not None:
        row = [hydrogenic(args.atom, k, b, gpu=args.gpu) for k, b in
               [(24, 1.e8), (36, 1.e12), (58, 1.e14), (90, 1.e15), (110, 1.e17)]]
    elif args.origin:
        row = origin_check(gpu=args.gpu)
    elif args.grid:
        row = grid_check(grid=tuple(args.grid), gpu=args.gpu, balance=args.balance,
                         gauge=args.gauge, zeta=0. if args.point else 3.6)
    else:
        row = determinants(heavy=args.heavy, gpu=args.gpu,
                           exponent='point' if args.point else 4.7)
    print(json.dumps(row, allow_nan=False))


if __name__ == '__main__':
    main()
