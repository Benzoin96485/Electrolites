"""Reoptimize complex RI-J/RI-JK SCF and integrate its current on a real grid."""
import argparse
import json

import numpy as np
from pyscf import df, gto, lib, scf
from pyscf.data import nist
from scipy.linalg import eigh
from scipy.special import erf, gammainc

from electrolites import nmr
from .mp2_gaussian_moments import grid
from .mp2_london_magnetizability import _basis, _coeff, _exact, _fit
from .ump2_ri_shielding import NH2, POINT

WATER = 'O 0 0 0; H 0 -1.43 1.11; H .19 1.43 1.11'


def solve(only, spin, cavity, gpu=False, *, method='C-PCM'):
    m = gto.M(atom=NH2 if spin else WATER, spin=spin, unit='Bohr', basis='sto-3g', verbose=0)
    base = (scf.UHF if spin else scf.RHF)(m)
    if gpu:
        from electrolites import fastdfj  # noqa: F401
        base = base.to_gpu()
    if only is not None:
        base = base.density_fit(auxbasis='weigend', only_dfj=only)
    kw = dict(eps=5., lebedev_order=11, method=method)
    if cavity == 'gaussian':
        base = base.PCM()
        base.with_solvent.set(**kw)
    elif cavity != 'vacuum':
        raise ValueError('select vacuum or Gaussian surface charges')
    return base.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)


def _reaction(mf, aug, cavity):
    """Recompute the equilibrium surface potential for every complex density."""
    if cavity == 'vacuum':
        return lambda c: lambda d: 0.
    pcm = mf.with_solvent
    xyz = pcm.surface['grid_coords']
    r = np.linalg.norm(xyz[:, None]-mf.mol.atom_coords(), axis=-1)
    xi = pcm.surface['charge_exp']
    point = cavity == 'point'
    vn = ((1. if point else erf(xi[:, None]*r))/r) @ mf.mol.atom_charges()
    surface = (gto.fakemol_for_charges(xyz) if point else
               gto.fakemol_for_charges(xyz, expnt=xi**2))
    surface.cart = aug.cart
    eri = df.incore.aux_e2(aug, surface)
    matrix = np.linalg.solve(pcm._intermediates['K'], pcm._intermediates['R'])
    matrix = .5*(matrix+matrix.T)

    def shifted(c):
        v = np.einsum('ia,ijp,jb->abp', c.conj(), eri, c, optimize=True)

        def potential(d, *, energy=False):
            phi = vn-np.einsum('ijp,ji->p', v, d).real
            q = matrix @ phi
            if energy:
                return .5*(phi @ q)
            return -v @ q
        return potential
    return shifted


def _density(m, dm, hc, metric, gj, gk, reaction, *, tol=2.e-12):
    """Complex UHF iteration with a self-consistent reaction field."""
    diis = lib.diis.DIIS()
    d = dm.copy()
    for _ in range(120):
        total = d.sum(0)
        f = hc+np.einsum('pqrs,sr->pq', gj, total)+reaction(total)
        f = f-np.einsum('pqrs,tqr->tps', gk, d)
        err = f @ d @ metric
        err -= err.conj().transpose(0, 2, 1)
        norm = abs(err).max()
        if norm < tol:
            return d
        if norm > 1.e-8:
            f = diis.update(f, err)
        o = [eigh(fs, metric)[1][:, :n] for fs, n in zip(f, m.nelec)]
        d = np.array([co @ co.conj().T for co in o])
    raise RuntimeError(f'unconverged complex SCF, {norm:.1e}')


def _solve_field(mf, cavity, *, curvature=False, spin_response=False):
    """Polynomial London orbitals on ordinary Cartesian shells in all AO integrals."""
    m = mf.mol
    aug = _basis(m)
    fit = getattr(mf, 'with_df', None)
    j = _fit(m, aug, fit.auxbasis) if fit else _exact(aug)
    k = _exact(aug) if fit and mf.only_dfj else j
    solvent = _reaction(mf, aug, cavity)
    h = scf.hf.get_hcore(aug)
    s = aug.intor('int1e_ovlp')
    z = -.5j*aug.intor('int1e_cg_irxp', comp=3, hermi=2)
    dm = np.array(mf.make_rdm1(), dtype=complex)
    if dm.ndim == 2:
        dm = np.stack((.5*dm, .5*dm))

    if curvature:
        rr = aug.intor('int1e_rr', comp=9).reshape(3, 3, aug.nao, aug.nao)
        c0 = mf.mo_coeff
        weighted = (c0*(mf.mo_occ*mf.mo_energy)[..., None, :]) @ c0.swapaxes(-1, -2)
        weighted = weighted.reshape(-1, m.nao, m.nao).sum(0)

    def solve_field(field):
        coeff = _coeff(m, aug, field)
        c = np.vstack(coeff)
        gj = j(coeff)
        gk = gj if k is j else k(coeff)
        reaction = solvent(c)
        hc = c.conj().T @ (h+np.einsum('x,xij->ij', field, z)) @ c
        metric = c.conj().T @ s @ c
        if not curvature:
            relaxed = _density(m, dm, hc, metric, gj, gk, reaction,
                               tol=5.e-14 if spin_response else 2.e-12)
            if spin_response:
                total = dm.sum(0)
                f = hc+np.einsum('pqrs,sr->pq', gj, total)+reaction(total)
                return f-np.einsum('pqrs,tqr->tps', gk, dm), relaxed
            return relaxed.sum(0)

        b = .125*((field @ field)*np.einsum('iipq->pq', rr)
                  -np.einsum('i,j,ijpq->pq', field, field, rr))
        hc += c.conj().T @ b @ c

        def energy(d):
            total = d.sum(0)
            coul = np.einsum('pqrs,sr->pq', gj, total)
            exch = np.einsum('pqrs,tqr->tps', gk, d)
            value = np.einsum('sij,sji->', hc+.5*(coul-exch), d).real
            return value+(reaction(total, energy=True) if cavity != 'vacuum' else 0.)

        relaxed = _density(m, dm, hc, metric, gj, gk, reaction)
        fixed = energy(dm)-np.trace(weighted @ metric).real
        return np.array([energy(relaxed)+m.energy_nuc(), fixed])
    return solve_field


def currents(mf, cavity, point, width, level=3, step=.002):
    """Integrate u × current times the radial field, using the full London phase."""
    m = mf.mol
    xyz, w, ao = grid(m, level, 1)
    u = xyz-point
    r = np.linalg.norm(u, axis=1)
    factor = w*np.divide(gammainc(1.5, width*r**2), r**3,
                         out=np.zeros_like(r), where=r > 0.)
    shells = m.aoslice_by_atom()
    centers = np.repeat(m.atom_coords(), shells[:, 3]-shells[:, 2], axis=0)
    density = _solve_field(mf, cavity)

    def current(field):
        d = density(field)
        grad = -.5*np.cross(field, centers)
        phase = np.exp(1j*(xyz @ grad.T))
        vec = .5*np.cross(field, xyz)[:, None, :]+grad
        ao_d = (phase*ao[0]) @ d
        velocity = phase[:, :, None]*(-1j*ao[1:].transpose(1, 2, 0)+ao[0, :, :, None]*vec)
        j = np.einsum('gi,gix->gx', ao_d.conj(), velocity).real
        return factor @ np.cross(u, j)

    # Time reversal makes the current odd in the field.
    def differentiate(size):
        return np.array([current(axis*size) for axis in np.eye(3)])/size
    return (4*differentiate(step/2)-differentiate(step))/3*nist.ALPHA**2*1.e6


def check(only=False, spin=1, cavity='vacuum', *, level=3, width=2.5, gpu=False):
    mf = solve(only, spin, cavity)
    ref = currents(mf, cavity, POINT, width, level)
    active = solve(only, spin, cavity, True) if gpu else mf
    x = nmr.shielding(active, points=POINT, magnetization=width)
    return dict(only_dfj=only, spin=spin, cavity=cavity, level=level, width=width, gpu=gpu,
                error=float(abs(ref-x['total'][0]).max()), reference=ref.tolist())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--only', action='store_true')
    cli.add_argument('--spin', type=int, choices=(0, 1), default=1)
    cli.add_argument('--cavity', choices=('vacuum', 'gaussian'), default='vacuum')
    cli.add_argument('--level', type=int, default=3)
    cli.add_argument('--width', type=float, default=2.5)
    cli.add_argument('--gpu', action='store_true')
    print(json.dumps(check(**vars(cli.parse_args())), allow_nan=False))
