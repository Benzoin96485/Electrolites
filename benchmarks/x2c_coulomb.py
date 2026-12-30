"""Independent RKB, Pauli, finite-field and SCF checks for sfX2C Coulomb.

    python -m benchmarks.x2c_coulomb [--gpu]
    python -m benchmarks.x2c_coulomb --molecules [--gpu]
"""
import argparse
import json

import numpy as np
import scipy.linalg as la
from pyscf import gto, lib, scf

from electrolites import efg_hfc, scalar_rel, x2c_coulomb
from electrolites._population import host

ORIGIN = np.array([.4, -.26, .34])
DIRECTION = np.array([.23, .31, -.53])
SPIN = np.array([[.29, .16, -.12], [.21, -.13, .18], [-.10, -.52, .15]])


def cluster(finite=True, cart=False):
    """Small noncollinear example. Primitive and contracted bases differ."""
    return gto.M(atom='He .1 .1 -.18; H -.4 .63 .7; H .92 .1 -.23',
                 basis={'He': [[0, [3.8, .38], [.54, .87]], [1, [.66, 1.]]],
                        'H': [[0, [1.7, .31], [.33, .84]], [1, [.55, 1.]]]},
                 charge=1, spin=1, cart=cart, verbose=0,
                 nucmod={'He': gto.mole.dyall_nuc_mod} if finite else None)


class RKB:
    """Full spin-free four-component arrays in (chi, sigma.p chi/(2c)).

    Direct generalized eigenvectors and a polar map set the gauge.
    No momentum orthogonalizer, X matrix, X2C helper or pair packing.
    """
    def __init__(self, mol, c, uncontract=True):
        if uncontract:
            from pyscf.x2c.x2c import _uncontract_mol
            m, self.contr = _uncontract_mol(mol, True)
        else:
            m, self.contr = mol, np.eye(mol.nao)
        self.mol, self.c, self.n = m, c, m.nao
        n = self.n
        if n > 30:
            raise ValueError('dense RKB check is for small primitive bases only')
        s, t, v, w = (m.intor(name) for name in
                      ('int1e_ovlp', 'int1e_kin', 'int1e_nuc', 'int1e_pnucp'))
        self.metric = la.block_diag(s, t/(2*c*c))
        self.root = la.sqrtm(s).real
        self.h4 = np.block([[v, t], [t, w/(4*c*c)-t]])
        self.g4 = g = np.zeros((2*n,)*4)
        ll, z = slice(None, n), slice(n, None)
        # Select the I tensor I terms of the quaternion form. Cross
        # check the first small pair using all nine Cartesian derivatives.
        g[ll, ll, ll, ll] = m.intor('int2e')
        sl = m.intor('int2e_spsp1')[3]
        trace = m.intor('int2e_ipvip1')[::4].sum(axis=0)
        np.testing.assert_allclose(trace, sl, atol=2.e-12, rtol=2.e-12)
        g[z, z, ll, ll] = sl/(2*c)**2
        g[ll, ll, z, z] = sl.transpose(2, 3, 0, 1)/(2*c)**2
        g[z, z, z, z] = m.intor('int2e_spsp1spsp2')[15]/(2*c)**4

    def states(self, h):
        _, vec = la.eigh(h, self.metric)
        pos = vec[:, self.n:]
        q = la.polar(self.root @ pos[:self.n])[0]
        return pos @ q.T @ self.root @ self.contr

    def blocks(self, dm):
        """Return the projected one- and two-electron matrices and full J,K."""
        p = self.states(self.h4)
        g = np.einsum('ijkl,ia,jb,kc,ld->abcd', self.g4, p, p, p, p, optimize=True)
        d4 = p @ dm @ p.T
        j = p.T @ np.einsum('ijkl,...kl->...ij', self.g4, d4) @ p
        k = p.T @ np.einsum('ijkl,...jk->...il', self.g4, d4) @ p
        return p.T @ self.h4 @ p, g, j, k

    def electric(self, direction=DIRECTION):
        with self.mol.with_common_orig(ORIGIN):
            r = self.mol.intor('int1e_r')
            w = self.mol.intor('int1e_sprsp').reshape(3, 4, self.n, self.n)[:, 3]
        return la.block_diag(np.einsum('x,xij->ij', direction, r),
                             np.einsum('x,xij->ij', direction, w)/(2*self.c)**2)

    def magnetic(self, atom=0, direction=SPIN):
        with self.mol.with_rinv_at_nucleus(atom):
            ab = self.mol.intor('int1e_iprinvip', comp=9)
            aa = self.mol.intor('int1e_ipiprinv', comp=9)
        op = ab + aa.swapaxes(1, 2)
        weights = direction - np.eye(3)*np.trace(direction)
        ls = np.einsum('x,xij->ij', weights.ravel(), op)
        zero = np.zeros_like(ls)
        return np.block([[zero, ls], [ls.T, zero]])

    def energy(self, dm, perturbation, spin, step):
        """Recompute both positive subspaces before embedding each density."""
        ha = self.h4 + step*perturbation
        hb = self.h4 - step*perturbation if spin else ha
        ua, ub = self.states(ha), self.states(hb)
        d = np.array([ua @ dm[0] @ ua.T, ub @ dm[1] @ ub.T])
        first = np.sum(d[0]*ha + d[1]*hb)
        charge = d.sum(axis=0)
        j = np.einsum('ijkl,ij,kl', self.g4, charge, charge, optimize=True)
        k = np.einsum('ijkl,xjk,xil', self.g4, d, d, optimize=True)
        return np.array([first, .5*(j-k)])

    def finite(self, dm, spin, step=5.e-4):
        op = self.magnetic() if spin else self.electric()

        def central(h):
            return (self.energy(dm, op, spin, h) - self.energy(dm, op, spin, -h))/(2*h)
        return (4*central(.5*step) - central(step))/3


def error(a, b):
    return float(np.max(np.abs(host(a)-b)))


def compare(mol, c=15., *, gpu=False, block_size=2, uncontract=True):
    ref = RKB(mol, c, uncontract=uncontract)
    model = x2c_coulomb.build(mol, light_speed=c, uncontract=uncontract, gpu=gpu,
                               block_size=block_size, origin=ORIGIN)
    ao = mol.nao
    index = np.tril_indices(ao)
    # Random spin densities normalized in the molecular overlap metric.
    q = la.inv(la.sqrtm(mol.intor('int1e_ovlp')).real)
    rng = np.random.default_rng(172)
    orbitals = [q @ la.qr(rng.normal(size=(ao, ao)))[0][:, :k] for k in mol.nelec]
    dm = np.array([x @ x.T for x in orbitals])
    h, g, j, k = ref.blocks(dm)
    ej, ek = model.get_jk(dm)
    expected = g[index[0], index[1]][:, index[0], index[1]]
    one, two = model.energy(dm)
    common = ref.energy(dm, ref.electric(), False, 0.)
    electric = model.dipole(dm)
    nuclear = mol.atom_charges() @ (mol.atom_coords()-ORIGIN)
    efield = np.array([nuclear-electric.one, -electric.two]) @ DIRECTION
    magnetic = model.hfc(model._maps.xp.asarray(dm), [0], g_factors={0: 1.})[0]
    scale = efg_hfc._hyperfine_site(mol, 0, {0: 1.})[2]
    spin = np.array([(magnetic[k]*SPIN).sum()/scale for k in ('A_one', 'A_two')])
    return dict(gpu=gpu, c=c, cart=mol.cart, uncontract=uncontract,
                norm=model.norm_error, hcore=error(model.hcore, h), eri=error(model.eri, expected),
                j=error(ej, j), k=error(ek, k), energy=error([one, two], common),
                electric=efield.tolist(), spin=spin.tolist(),
                electric_error=abs(efield-ref.finite(dm, False)).tolist(),
                spin_error=abs(spin-ref.finite(dm, True)).tolist())


def direct(model, dm):
    """Compare against unpacked large/small AO direct contractions.

    The reference uses a different kernel for LS than SL. Explicitly
    keep the two cross blocks of exchange, including both spin channels.
    """
    from pyscf.scf.jk import get_jk
    d = np.asarray(host(dm))
    if d.ndim == 2:
        d = np.stack([d, d])*.5
    maps = (host(model.large), host(model.small))
    j = np.zeros_like(d[0])
    k = np.zeros_like(d)
    derivatives = np.zeros((2, 2, *maps[0].shape))
    for u, a in enumerate(maps):
        for v, b in enumerate(maps):
            intor = (('int2e', 'int2e_pp2'), ('int2e_pp1', 'int2e_pp1pp2'))[u][v]
            total = b @ (d[0]+d[1]) @ b.T
            spin = a @ d @ b.T
            jab, ka, kb = get_jk(model.xmol, [total, *spin],
                                 ['ijkl,lk->ij', 'ijkl,jk->il', 'ijkl,jk->il'],
                                 intor=intor, aosym='s4', comp=1, hermi=0)
            kab = np.asarray([ka, kb])
            j += a.T @ jab @ a
            k += a.T @ kab @ b
            derivatives[:, u] += 2.*(jab @ a - kab @ b) @ d
    j1, k1 = model.get_jk(d)
    errors = dict(j=error(j1.sum(axis=0), j), k=error(k1, k))
    for name, sign in (('charge', 1), ('spin', -1)):
        expected = derivatives[0] + sign*derivatives[1]
        test = model._adjoint(model._spins(d), sign < 0)
        errors[name] = max(error(x, y) for x, y in zip(test, expected, strict=True))
    return errors


def magnetic_scf(mol, *, gpu=False, c=12., step=4.e-5):
    """Resolve the spin-polarized positive branches and reoptimize UHF.

    Recompute all Coulomb and exchange terms with the two embeddings in
    the full RKB basis at each field. No transformed ERIs enter the FD.
    """
    ref = RKB(mol, c)
    field = ref.magnetic()
    x = x2c_coulomb.solve(mol, gpu=gpu, light_speed=c, conv_tol=1.e-13,
                           conv_tol_grad=2.e-9)
    tensor = x.hfc([0], g_factors={0: 1.})[0]
    scale = efg_hfc._hyperfine_site(mol, 0, {0: 1.})[2]
    one, two = [float((tensor[key]*SPIN).sum()/scale) for key in ('A_one', 'A_two')]

    def energy(t):
        h = np.array([ref.h4 + t*field, ref.h4 - t*field])
        p = np.array([ref.states(block) for block in h])
        pt = p.transpose(0, 2, 1)

        def veff(mol=None, dm=None, *args, **kwargs):
            d = p @ dm @ pt
            j = np.einsum('ijkl,kl->ij', ref.g4, d[0]+d[1])
            k = np.einsum('ijkl,sjk->sil', ref.g4, d)
            return pt @ (j-k) @ p

        mf = scf.uhf.UHF(mol)
        mf.get_hcore = lambda *args: pt @ h @ p
        mf.get_veff = veff
        mf.direct_scf, mf.chkfile = False, None
        mf.run(dm0=host(x.density), conv_tol=1.e-13, conv_tol_grad=2.e-9, max_cycle=150)
        if not mf.converged:
            raise RuntimeError('RKB spin-dependent UHF failed to converge')
        return mf.e_tot

    def central(h):
        return (energy(h)-energy(-h))/(2*h)
    fd = (4*central(step/2)-central(step))/3.
    return dict(gpu=gpu, c=c, spin_scf=one+two, two=two, finite=fd,
                error=abs(fd-one-two), e0=abs(energy(0.)-x.e_tot))


def molecule(label, finite, gpu=False, *, block_size=None, cross=False):
    """Hold coordinates, basis and one-electron model fixed across the comparison."""
    from . import magnetic_pc as ref
    xyz = [(s, coord) for s, *coord in ref.SYSTEMS[label]]
    mol = gto.M(atom=xyz, unit='Bohr', spin=1, basis=ref._basis(label), verbose=0,
                nucmod=gto.mole.dyall_nuc_mod if finite else {})
    case = label+'_x2c2'+('_gauss' if finite else '')
    native = np.asarray(json.loads(ref.DATA.read_text())['examples'][case])
    control = scalar_rel.scalar_relativistic(scf.UHF(mol), 'x2c', light_speed=ref.C_ORCA)
    control.run(conv_tol=1.e-12, conv_tol_grad=1.e-9, max_cycle=160)
    if not control.converged:
        raise RuntimeError(f'failed to converge 1e control for {case}')
    dm0 = control.make_rdm1()
    base = efg_hfc.hfc(control, atoms=[0], picture_change=2)[0]
    scale = efg_hfc._hyperfine_site(mol, 0, None)[2]
    ints = x2c_coulomb.build(mol, gpu=gpu, light_speed=ref.C_ORCA, block_size=block_size)
    first = sum(ints.energy(dm0))+mol.energy_nuc()
    answer = x2c_coulomb.solve(ints, dm0=dm0, conv_tol=1.e-12, conv_tol_grad=1.e-9,
                               max_cycle=160)
    tensor = answer.hfc([0])[0]
    fixed = ints.hfc(dm0, [0])[0]
    expected = (base['A']+base['A'].T)*.5/scale
    np.testing.assert_allclose(fixed['A_one'], base['A'], atol=5.e-7, rtol=1.e-9)
    reference = np.zeros((3, 3))
    reference[np.triu_indices(3)] = native[1:]
    reference += np.triu(reference, 1).T
    a = {k: tensor[k]/scale for k in ('A', 'A_one', 'A_two')}
    operators = [base['A']/scale, a['A_one']-base['A']/scale, a['A_two'], a['A']]
    spins = [float(np.trace(t)/3.) for t in operators]
    sd = [float(abs(.5*(t+t.T)-np.eye(3)*s).max()) for t, s in zip(operators, spins)]
    check = direct(ints, answer.density) if cross else None
    return dict(case=case, direct=check, nao=mol.nao, gpu=gpu, one=control.e_tot,
                projected=answer.e_tot, cycles=answer.cycles, residual=answer.residual,
                first=first-control.e_tot, relaxation=answer.e_tot-first,
                one_orca=control.e_tot-native[0], hfc_orca=error(expected, reference),
                iso=spins, sd_max=sd, tensor=a['A'].tolist(), two=a['A_two'].tolist(),
                memory_mb=ints.workspace_mb, blocks=ints.blocks)


def field_scf(mol, *, gpu=False, c=12., step=1.e-3):
    """Reoptimize both Hamiltonian terms under a physical electric field."""
    options = dict(gpu=gpu, light_speed=c, origin=ORIGIN, conv_tol=1.e-12,
                   conv_tol_grad=5.e-9, max_cycle=150)
    ref = x2c_coulomb.solve(mol, **options)
    mu = ref.dipole()

    def energy(t):
        return x2c_coulomb.solve(mol, field=t*DIRECTION, dm0=ref.density, **options).e_tot

    def central(h):
        return -(energy(h)-energy(-h))/(2*h)
    fd = (4*central(step/2)-central(step))/3.
    return dict(gpu=gpu, c=c, field=float(mu.total@DIRECTION),
                two=float(mu.two@DIRECTION), finite=fd,
                error=float(abs(fd-mu.total@DIRECTION)), residual=ref.residual)


def controls(gpu):
    for finite in (False, True):
        for c in (15., lib.param.LIGHT_SPEED):
            for uncontract in (False, True):
                yield compare(cluster(finite), c, gpu=gpu, uncontract=uncontract)
    for mol in (cluster(), gto.M(atom='Li 0 0 0; H .3 -.1 1.65', basis='sto-3g', verbose=0)):
        yield field_scf(mol, gpu=gpu)
    yield magnetic_scf(cluster(), gpu=gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--direct', action='store_true', help='cross-check J/K and map derivatives')
    parser.add_argument('--block-size', type=int)
    parser.add_argument('--molecules', action='store_true')
    parser.add_argument('--label', choices=['na', 'nh2', 'ph2'])
    args = parser.parse_args()
    if args.molecules:
        labels = [args.label] if args.label else ['na', 'nh2', 'ph2']
        rows = (molecule(key, finite, args.gpu, block_size=args.block_size, cross=args.direct)
                for key in labels for finite in (False, True))
    else:
        rows = controls(args.gpu)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
