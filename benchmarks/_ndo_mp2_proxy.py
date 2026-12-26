"""Independent PySCF control for the printed NDO + DoMP2 EnGrad results.

Keep every central valence integral fixed. Perturb this Hamiltonian by
increments of the auxiliary Gaussian integrals, including metric changes.
The resulting slope is a diagnostic, not the physical NDO derivative.
"""
import numpy as np
from pyscf import gto, mp, scf
from scipy.optimize import root

from electrolites._ndo_integrals import one_center
from electrolites.ndo import NDO


def _gaussian(mf, printed):
    basis = {}
    for symbol, shells in printed.items():
        basis[symbol] = []
        for angular, *terms in shells:
            if angular not in (0, 1):
                raise ValueError('the auxiliary control supports s,p only')
            primitives = []
            for a, c in terms:
                norm = (2*a/np.pi)**.75*(4*a)**(.5*angular)
                primitives.append([a, c/norm])
            basis[symbol].append([angular, *primitives])
    return gto.M(atom=[(a.symbol, r) for a, r in zip(mf._atoms, mf._coords)],
                 unit='bohr', basis=basis, spin=mf.mol.spin, verbose=0,
                 charge=int(mf.mol.atom_charges().sum()-mf.nelectron))


def _dense(mf):
    """Expand the central AO integrals, bypassing the valence MO transform."""
    eri = np.zeros((mf.nao,)*4)
    if isinstance(mf, NDO):
        i = np.arange(mf.nao)
        eri[i[:, None], i[:, None], i, i] = mf._eri
        for a, sl in zip(mf._atoms, mf._slices):
            local = one_center(a)[1]
            if local is not None:
                eri[sl, sl, sl, sl] += local
    else:
        offsets = np.cumsum([0]+[a.nbf for a in mf._atoms])
        for i, a in enumerate(mf._atoms):
            x = slice(*offsets[i:i+2])
            for j, b in enumerate(mf._atoms):
                y = slice(*offsets[j:j+2])
                eri[x, x, y, y] = mf._eri[i, j, :a.nbf, :a.nbf, :b.nbf, :b.nbf]
    return eri


def _integrals(mol, xyz, charge):
    m = mol.set_geom_(xyz, unit='bohr', inplace=False)
    h = m.intor('int1e_kin')
    rep = 0.
    for i, (z, r) in enumerate(zip(charge, xyz)):
        with m.with_rinv_origin(r):
            h -= z*m.intor('int1e_rinv')
        for j in range(i):
            rep += z*charge[j]/np.linalg.norm(r-xyz[j])
    return h, m.intor('int1e_ovlp'), m.intor('int2e'), rep


def _energy(mf, mol, eri, deltas, frozen=None):
    """Solve the actual density fixed point in the perturbed metric."""
    dh, ds, dg, dr = deltas
    trial = scf.UHF(mol) if mf.unrestricted else scf.RHF(mol)
    trial.get_hcore = lambda *args: mf.get_hcore()+dh
    trial.get_ovlp = lambda *args: np.eye(mf.nao)+ds
    trial.energy_nuc = lambda: mf.energy_nuc()+dr
    trial._eri = eri+dg
    ref = mf.make_rdm1()
    metric = trial.get_ovlp()

    def residual(x):
        dm = x.reshape(ref.shape)
        f = trial.get_hcore()+trial.get_veff(dm=dm)
        e, c = trial.eig(f, metric)
        trial.mo_energy = e
        trial.mo_coeff = c
        trial.mo_occ = trial.get_occ(e, c)
        return (trial.make_rdm1()-dm).ravel()

    ans = root(residual, ref.ravel(), tol=1.e-11)
    if np.linalg.norm(residual(ans.x)) > 2.e-12 or np.linalg.norm(ans.x-ref.ravel()) > .01:
        raise RuntimeError('the perturbed Gaussian control lost the central SCF state')
    trial.converged = True
    trial.e_tot = trial.energy_tot(dm=trial.make_rdm1())
    corr = mp.MP2(trial, frozen=frozen).kernel()[0]
    return trial.e_tot+corr


def proxy(mf, printed, coord, *, step=5.e-5, all_electron=False):
    """Symmetric difference with core charges (or full Z as a negative control)."""
    xyz = mf._coords
    mol = _gaussian(mf, printed)
    charge = mf.mol.atom_charges() if all_electron else np.array([a.core for a in mf._atoms])
    base = _integrals(mol, xyz, charge)
    eri = _dense(mf)

    def energy(h):
        moved = xyz.copy()
        moved[coord] += h
        changes = [x-y for x, y in zip(_integrals(mol, moved, charge), base)]
        return _energy(mf, mol, eri, changes)

    return (energy(step)-energy(-step))/(2*step)


def conventional(mf, printed, frozen=0, nvir=None, *, delta_h=0):
    """Independent conventional MP2 energy with explicit spin-orbital exclusions."""
    mol = _gaussian(mf, printed)
    omit = []
    for s, n in enumerate(mf._occupied):
        count = frozen[s] if isinstance(frozen, tuple) else frozen
        nv = nvir[s] if isinstance(nvir, tuple) else nvir
        end = n+nv if nv else mf.nao
        omit.append([*range(count), *range(end, mf.nao)])
    exclude = (omit if mf.unrestricted else omit[0]) if any(omit) else None
    return _energy(mf, mol, _dense(mf), (delta_h, 0, 0, 0), exclude)


def h2_shift(mf, printed, delta_u, step=1.e-5):
    """Change of the auxiliary metric slope under a uniform on-site shift."""
    mol = _gaussian(mf, printed)

    def overlap(h):
        xyz = mf._coords.copy()
        xyz[1, 2] += h
        moved = mol.set_geom_(xyz, unit='bohr', inplace=False)
        return moved.intor('int1e_ovlp')[0, 1]

    ds = (overlap(step)-overlap(-step))/(2*step)
    # (gu|gu) for g=(1,1)/sqrt(2), u=(1,-1)/sqrt(2).
    eri = _dense(mf)
    g = .5*(eri[0, 0, 0, 0]-eri[0, 0, 1, 1])
    gap = mf.mo_energy[1]-mf.mo_energy[0]
    return -(2-(g/gap)**2)*delta_u*ds
