"""Controlled restriction of only the ip doubles in ordinary PySCF UCCSD.

No DLPNO residuals or density code is used. The model diagnoses what
the ip projection alone can explain about a final energy or HFC.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from pyscf import df, lib, scf
from pyscf.cc import uccsd
from pyscf.data import nist
from pyscf.data.nucprop import ISOTOPE_GYRO

from benchmarks.dlpno_hfc import ARCHIVE, mean_field
from benchmarks.dlpno_hfc_projection import projection, _loss


class _Projected(uccsd.UCCSD):
    """Galerkin residual on fixed ip supports, all other amplitudes free."""

    def _restrict(self, t2, eris, old=None):
        na, p = eris.nocc
        if na != p+1:
            raise ValueError('This control requires a doublet')
        ea, eb = eris.mo_energy
        for i, q in enumerate(self.projectors):
            # aa(i,p) and ab(p,i). The beta virtual space also contains p.
            for s, right, j, k in ((0, q, i, p), (1, block_diag(q, 1.), p, i)):
                z = t2[s][j, k]
                if old is not None:
                    e, n = (eb, p) if s else (ea, na)
                    den = ea[j]+e[k]-np.add.outer(ea[na:], e[n:])
                    z0 = old[s][j, k]
                    # Recover the residual before projection. Applying
                    # the mask only after division solves a different system.
                    z = z0 + (q @ ((z-z0)*den) @ right) / den
                t2[s][j, k] = q @ z @ right
                if not s:
                    t2[0][k, j] = t2[0][j, k].T
        return t2

    def init_amps(self, eris=None):
        e, t1, t2 = super().init_amps(eris)
        return e, t1, self._restrict(t2, eris)

    def update_amps(self, t1, t2, eris):
        u1, u2 = super().update_amps(t1, t2, eris)
        return u1, self._restrict(u2, eris, t2)


def restrict_ip(mf, atoms=(0, 1)):
    """Return projected energies and two independent contact conventions."""
    mol = mf.mol
    record, occ, v, spaces = projection(mf, with_spaces=True)
    coeff = np.stack([np.column_stack([occ, v]), np.column_stack([occ[:, :-1], v, occ[:, -1]])])
    na, p = mol.nelec
    occupied = np.array([np.arange(mol.nao) < k for k in mol.nelec], dtype=float)
    dm = np.stack([(c*mask) @ c.T for c, mask in zip(coeff, occupied)])
    vhf = mf.get_veff(mol, dm)
    core = mf.get_hcore()
    b = df.incore.cholesky_eri(mol, auxbasis=df.autoaux(mol))
    eri = b.T @ b
    b = lib.unpack_tril(b)
    bp = np.einsum('Qmn,m,na->Qa', b, occ[:, p], v, optimize=True)
    bia = np.einsum('Qmn,mi,na->iQa', b, occ[:, :p], coeff[1, :, p:], optimize=True)
    pairs = bia.transpose(0, 2, 1) @ bp

    def energy(field, active=True):
        h = core+field
        ref = scf.UHF(mol)
        ref.mo_coeff, ref.mo_occ = coeff, occupied
        ref.mo_energy = np.array([np.diag(x.T @ f @ x) for x, f in zip(coeff, h+vhf)])
        ref.get_hcore = lambda *args: h
        ref.e_tot = ref.energy_tot(dm=dm, vhf=vhf)
        ref.converged = True
        ref.get_veff = lambda *args, **kw: vhf
        ref._eri = eri
        cc = _Projected(ref)
        cc.projectors = [u @ u.T for u in spaces] if active else []
        cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-13, 5e-11, 180
        cc.kernel()
        if not cc.converged:
            raise RuntimeError('Projected UCCSD did not converge')
        # Separately differentiate the diagonal-denominator UMP2 loss
        # at fixed orbitals and projectors to test its possible size.
        loss = 0.
        ea, eb = ref.mo_energy
        for i, (k, y) in enumerate(zip(pairs, spaces)):
            g = k[:-1]-k[:-1].T
            aa = g/(ea[i]+ea[p]-np.add.outer(ea[na:], ea[na:]))
            ba = k/(eb[i]+ea[p]-np.add.outer(eb[p:], ea[na:]))
            loss += .5*_loss(g, aa, y)+_loss(k, ba, y, block_diag(y, 1.))
        return np.array([cc.e_tot, cc.e_tot-loss])

    zero = np.zeros_like(dm)
    full = energy(zero, False)[0]
    projected = energy(zero)
    if abs(projected[0]-projected[1]-record['aa']-record['ab']) > 1e-10:
        raise RuntimeError('Inconsistent UMP2 loss')
    contacts = {}
    for atom in atoms:
        ao = mol.eval_gto('GTOval', mol.atom_coords()[[atom]])[0]
        op = np.outer(ao, ao)
        field = np.stack([op, -op])
        h = 1.5e-4/max(1., abs(op).max())
        g = ISOTOPE_GYRO[mol.atom_charge(atom)][0][2]
        f = (nist.ALPHA**2*nist.G_ELECTRON*g*nist.E_MASS/(4*nist.PROTON_MASS*mol.spin)
             * nist.HARTREE2J/nist.PLANCK*1e-6*8*np.pi/3)
        contacts[atom] = [(f*(energy(s*field)-energy(-s*field))/(2*s)).tolist() for s in (h, h/2)]
    return dict(full=full, raw=projected[0], corrected=projected[1], contact=contacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('molecules', nargs='*', default=['nh2', 'ch3'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    native = json.loads(ARCHIVE.read_text())
    rows = {}
    for name in args.molecules:
        r = rows[name] = restrict_ip(mean_field(name))
        ref = native[name]['1e-11']
        print(name, r, 'native E and Aiso', ref['energy'], ref['a_iso'])
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
