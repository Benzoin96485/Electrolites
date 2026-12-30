"""Independent scalar RKB and four-component atomic controls.

    python -m benchmarks.x2c_mean_field [--gpu]
    python -m benchmarks.x2c_mean_field --label ph2 [--gpu]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la
from pyscf import gto, lib, scf

from electrolites import efg_hfc, x2c_coulomb as fixed, x2c_mean_field as mm
from electrolites._population import host
from . import magnetic_pc, x2c_coulomb as ref, x2c_gradient as base


def dense(mol, c, h, *, rkb, conv_tol_grad=2.e-9):
    """Generalized RKB UHF using full Pauli tensors and PySCF's SCF driver."""
    n = mol.nao
    mf = scf.uhf.UHF(mol)
    mf.chkfile, mf.direct_scf = None, False
    mf.get_hcore = lambda *args: h
    mf.get_ovlp = lambda *args: rkb.metric

    def occupations(mo_energy, mo_coeff=None):
        occ = np.zeros((2, 2*n))
        for s, number in enumerate(mol.nelec):
            occ[s, n:n+number] = 1.
        return occ

    def veff(mol=None, dm=None, *args, **kwargs):
        j = np.einsum('ijkl,kl->ij', rkb.g4, dm.sum(axis=0))
        k = np.einsum('ijkl,sjk->sil', rkb.g4, dm)
        return j-k

    mf.get_occ = occupations
    mf.get_veff = veff
    # Use the generalized one-electron eigenvectors as initial guesses.
    coeff = [la.eigh(a, rkb.metric)[1] for a in h]
    dm0 = np.array([p[:, n:n+k] @ p[:, n:n+k].conj().T
                    for p, k in zip(coeff, mol.nelec, strict=True)])
    mf.run(dm0, conv_tol=1.e-13, conv_tol_grad=conv_tol_grad, max_cycle=160)
    if not mf.converged:
        raise RuntimeError('dense scalar RKB benchmark failed to converge')
    return mf


def dense_probe(mol, c=12., *, gpu=False, h=1.e-4):
    """Reoptimize the Dirac-Coulomb determinant for every spin and electric field."""
    r = ref.RKB(mol, c, uncontract=False)
    x = mm.solve(mol, gpu=gpu, light_speed=c, conv_tol=1.e-13, conv_tol_grad=2.e-10)
    old = fixed.solve(mol, gpu=gpu, light_speed=c, uncontract=False,
                      conv_tol=1.e-13, conv_tol_grad=2.e-9)
    n = mol.nao
    f = dense(mol, c, np.stack((r.h4, r.h4)), rkb=r)
    u = np.diag(np.repeat([1., 1./(2*c)], n))
    d = u @ f.make_rdm1() @ u
    # Check the spin channels and all nonsymmetric LS exchange blocks
    # on deliberately nonphysical off-stationary densities.
    trial = np.random.default_rng(37).normal(size=d.shape)
    trial += trial.swapaxes(1, 2)
    j = np.einsum('ijkl,kl->ij', r.g4, trial.sum(axis=0))
    k = np.einsum('ijkl,xjk->xil', r.g4, trial)
    ej, ek = x._system.g.jk(x._system.xp.asarray(u @ trial @ u))
    electronic = (mol.atom_charges() @ mol.atom_coords() - x.dipole()) @ ref.DIRECTION
    mag = x.hfc([0], g_factors={0: 1.})[0]['A']
    scale = efg_hfc._hyperfine_site(mol, 0, {0: 1.})[2]
    spin = float(np.sum(mag*ref.SPIN)/scale)

    def fd(op, sign):
        def energy(step):
            fields = np.stack((r.h4+step*op, r.h4+sign*step*op))
            return dense(mol, c, fields, rkb=r).e_tot

        def slope(t):
            return (energy(t)-energy(-t))/(2.*t)
        return (4*slope(.5*h)-slope(h))/3

    # ref.electric measures r-O. Remove the constant from the electronic trace.
    electronic -= mol.nelectron*(ref.ORIGIN @ ref.DIRECTION)
    efd, mfd = fd(r.electric(), 1), fd(r.magnetic(), -1)
    return dict(label='rkb', gpu=gpu, c=c, e=x.e_tot, fixed=old.e_tot, delta=x.e_tot-old.e_tot,
                energy_error=abs(x.e_tot-f.e_tot), density_error=ref.error(x.rkb_density, d),
                eps_error=ref.error(x.mo_energy, f.mo_energy[:, n:]),
                j=ref.error(u @ host(ej) @ u, j), k=ref.error(u @ host(ek) @ u, k),
                electric=float(electronic), spin=spin,
                electric_error=float(abs(efd-electronic)), spin_error=float(abs(mfd-spin)),
                projection=x.projection_error, gap=x.gap, residual=x.residual)


def atom(symbol, charge, spin, *, gpu=False, finite=False):
    """In a concentric all-s basis, the vector cross products vanish pointwise."""
    z = gto.charge(symbol)
    m = gto.M(atom=symbol+' 0 0 0', basis=[[0, [z*z*a, 1.]] for a in [6., 1., .18, .03]],
              charge=charge, spin=spin, verbose=0,
              nucmod=gto.mole.dyall_nuc_mod if finite else None)
    y = scf.dhf.DHF(m)
    y.with_ssss = True
    y.with_gaunt = y.with_breit = False
    y.run(y.init_guess_by_1e(), conv_tol=1.e-11, conv_tol_grad=5.e-8, max_cycle=150)
    if not y.converged:
        raise RuntimeError(f'unconverged spinor DHF for {symbol}')
    x = mm.solve(m, gpu=gpu, conv_tol_grad=2.e-9)
    return dict(label=symbol, charge=charge, spin=spin, finite=finite, gpu=gpu,
                energy=x.e_tot, spinor=y.e_tot, error=abs(x.e_tot-y.e_tot),
                gap=x.gap, residual=x.residual, projection=x.projection_error)


def check(label, *, gpu=False, field=False, step=.001, directional=False):
    mol = base.system(label)
    f = ref.DIRECTION*(.01 if field else 0.)
    c = (12. if label == 'cluster' else (magnetic_pc.C_ORCA if label in ('nh2', 'ph2')
                                        else lib.param.LIGHT_SPEED))
    opts = dict(gpu=gpu, origin=ref.ORIGIN, light_speed=c, field=f, max_cycle=150,
                conv_tol=1.e-12, conv_tol_grad=2.e-9)
    x = mm.solve(mol, **opts)
    g = x.gradient()
    mu = x.dipole()
    dm0 = x.density if mol.spin else x.density.sum(axis=0)
    old = fixed.solve(mol, dm0=dm0, uncontract=False, newton_cycles=10, **opts)

    def energy(offset):
        return mm.solve(base.displaced(mol, offset), dm0=dm0, **opts).e_tot

    if directional:
        dirs = np.random.default_rng(34).normal(size=(1, mol.natm, 3))
        dirs /= np.linalg.norm(dirs)
    else:
        dirs = np.eye(mol.natm*3).reshape(-1, mol.natm, 3)

    def slopes(h):
        return np.array([(energy(h*d)-energy(-h*d))/(2*h) for d in dirs])
    coarse, fine = slopes(step), slopes(step/2)
    exact = np.einsum('kij,ij->k', dirs, g)
    fd = (4*fine-coarse)/3.
    force = g.sum(axis=0)+mol.charge*f
    torque = np.cross(mol.atom_coords()-ref.ORIGIN, g).sum(axis=0) + np.cross(mu, f)
    spin = {}
    if mol.spin:
        scale = efg_hfc._hyperfine_site(mol, 0, None)[2]
        a = x.hfc([0])[0]['A']/scale
        delta = a-old.hfc([0])[0]['A']/scale
        spin.update(hfc=a.tolist(), iso=float(np.trace(a)/3.), delta_iso=float(np.trace(delta)/3.))
    return dict(label=label, gpu=gpu, field=field, energy=x.e_tot,
                fixed=old.e_tot, delta=x.e_tot-old.e_tot, gap=x.gap,
                residual=x.residual, projection=x.projection_error,
                gradient=g.tolist(), dipole=mu.tolist(), rho=x.efg([0])[0]['rho0'],
                nfd=len(dirs)*4, error=base._max(exact-fd), force=base._max(force),
                torque=base._max(torque), coarse=base._max(coarse-exact),
                fine=base._max(fine-exact), **spin)


def oh_rotation(*, refined=False):
    """Test an observed degeneracy without fitting an arbitrary 3D rotation."""
    raw = json.loads(Path(__file__).with_name('data').joinpath(
        'x2c_mean_field_oh.json').read_text())
    d = np.array(raw['axis'])
    d /= np.linalg.norm(d)
    rows = raw['refined' if refined else 'data']
    a, b, af, bf = (np.array(row['hfc']) for row in rows)
    frames, eigs = [], []
    for t in (a, b):
        e, v = np.linalg.eigh(.5*(t+t.T))
        eigs.append(e)
        x = v[:, -1].copy()
        x -= d*(d@x)
        x /= np.linalg.norm(x)
        # Each eigenaxis is unoriented. Use the representative above 90°.
        if frames and frames[0][:, 0]@x > 0.:
            x = -x
        frames.append(np.column_stack([x, np.cross(d, x), d]))
    r = frames[0] @ frames[1].T
    return dict(angle_deg=float(np.rad2deg(np.arccos(np.clip((np.trace(r)-1)/2, -1., 1.)))),
                rotation=r.tolist(), axis_error=base._max(r@d-d),
                eigenvalues=eigs[0].tolist(), principal_error=base._max(eigs[0]-eigs[1]),
                raw=base._max(a-b), rotated=base._max(r.T@a@r-b), field=base._max(af-bf),
                energy=abs(rows[0]['energy']-rows[1]['energy']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', choices=['cluster', 'lih', 'water', 'oh', 'nh2', 'ph2'])
    for key in ('gpu', 'field', 'directional', 'oh-rotation'):
        parser.add_argument('--'+key, action='store_true')
    args = parser.parse_args()
    if args.oh_rotation:
        for refined in (False, True):
            print(json.dumps(dict(refined=refined, **oh_rotation(refined=refined)),
                             allow_nan=False))
    elif args.label:
        info = check(args.label, gpu=args.gpu, field=args.field, directional=args.directional)
        print(json.dumps(info, allow_nan=False), flush=True)
        if max(info[k] for k in ('error', 'force', 'torque', 'projection')) > 1.e-6:
            raise AssertionError(info)
    else:
        for finite in (False, True):
            info = dense_probe(ref.cluster(finite), gpu=args.gpu)
            print(json.dumps(info, allow_nan=False), flush=True)
            if max(info[k] for k in ('energy_error', 'density_error', 'eps_error',
                                     'j', 'k', 'electric_error', 'spin_error')) > 5.e-7:
                raise AssertionError(info)
            for symbol, q, spin in (('He', 0, 0), ('Li', 0, 1), ('Be', 0, 0),
                                    ('Na', 9, 0), ('Xe', 52, 0)):
                info = atom(symbol, q, spin, gpu=args.gpu, finite=finite)
                print(json.dumps(info, allow_nan=False), flush=True)
                if info['error'] > 1.e-9:
                    raise AssertionError(info)


if __name__ == '__main__':
    main()
