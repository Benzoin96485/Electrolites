"""London EPR g on fitted references from explicit complex AO integrals."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import epr_response as epr
from electrolites._vcd import _fock
from .mp2_london_magnetizability import _coeff, _exact, _fit
from .ump2_ri_shielding import AUX, AXIS, NH2, SPIN, _basis, energy, mag, orbitals


def finite(mf, z, *, step, frozen, c_os, c_ss):
    """Fixed-density Fock, converged density and canonical energy at a finite field."""
    m = mf.mol
    aug = _basis(m)
    h = scf.hf.get_hcore(aug)
    s = aug.intor('int1e_ovlp')
    operator = -.5j*aug.intor('int1e_cg_irxp', comp=3, hermi=2)
    j = _fit(m, aug, mf.with_df.auxbasis)
    k = _exact(aug) if mf.only_dfj else j
    g = _fit(m, aug, AUX)
    dm = mf.make_rdm1()
    spin = 1.e4j*np.einsum('x,sxij->sij', SPIN, z)

    def evaluate(field):
        coeff = _coeff(m, aug, field)
        c = np.vstack(coeff)
        hc = c.conj().T @ (h+np.einsum('x,xij->ij', field, operator)) @ c
        overlap = c.conj().T @ s @ c
        gj = j(coeff)
        gk = k(coeff) if k is not j else gj
        return hc, overlap, gj, gk, coeff

    def data(size):
        fock, density = [], []
        for axis in np.eye(3):
            h, s, gj, gk, _ = evaluate(axis*size)
            f = h+np.einsum('pqrs,sr->pq', gj, dm.sum(0))-np.einsum('pqrs,tqr->tps', gk, dm)
            fock.append(f.imag/size)
            density.append(orbitals(mf, h, s, gj, gk)[0].imag/size)
        h, s, gj, gk, coeff = evaluate(AXIS*size)
        v = g(coeff)
        plus = energy(mf, h+size*spin, s, gj, gk, v, frozen)
        minus = energy(mf, h-size*spin, s, gj, gk, v, frozen)
        e = (plus-minus)/(2.e4*size**2)
        return np.stack(fock, axis=1), np.stack(density, axis=1), np.array([e[0], c_os*e[1]+c_ss*e[2]])

    return tuple((4*x-y)/3 for x, y in zip(data(step/2), data(step)))


def check(only=False, *, basis='sto-3g', fit='weigend', frozen=1, c_os=1.2, c_ss=.4,
          step=.0005):
    m = gto.M(atom=NH2, basis=basis, spin=1, unit='bohr', verbose=0)
    mf = scf.UHF(m).density_fit(auxbasis=fit, only_dfj=only)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('unconverged UHF')
    dm, dms = epr._densities(mf)
    z = epr._spin_orbit(mf, dm, dms, 'exact')
    opts = dict(frozen=frozen, c_os=c_os, c_ss=c_ss)
    f0, d0, mix = finite(mf, z, step=step, **opts)
    # Reproduce the previous hybrid of conventional explicit derivatives
    # and a fitted induced field on exactly the same orbitals.
    loc = m.aoslice_by_atom()
    centers = np.repeat(m.atom_coords(), loc[:, 3]-loc[:, 2], axis=0)
    old = _fock(mf, centers, 1., np)
    actual, overlap = epr._london_fock(mf, 1., 0., 0., np)
    factors = nist.G_ELECTRON*1.e6/m.spin
    result = dict(only_dfj=only, basis=basis, fit=fit, step=step, **opts,
                  finite_scf=float(factors*mix[0]), finite_corr=float(factors*mix[1]))

    def projected(d):
        return factors*np.einsum('sapq,sbpq->ab', d, z)
    ref = projected(d0)
    result['density_energy'] = float(abs(AXIS @ ref @ SPIN-factors*mix[0]))
    for label, f in [('conventional', old), ('fitted', actual)]:
        deriv = epr._response(mf, f, np, 1.e-11, 80, overlap)[0]
        if label == 'conventional':
            old_density = deriv
        result[label+'_fock'] = float(abs(f-f0).max())
        result[label+'_density'] = float(abs(deriv-d0).max())
        result[label+'_soc'] = float(abs(projected(deriv)-ref).max())
    a = epr.g_tensor(mf, 'giao', conv_tol=1.e-11)
    b = mag.g_tensor(mf, auxbasis=AUX, tol=1.e-11, **opts)

    def coupling(x):
        return x.contributions['soc_1e']+x.contributions['soc_2e']
    result['soc'] = float(abs(coupling(a)-ref).max())
    result['corr'] = float(abs(AXIS @ (coupling(b)-coupling(a)) @ SPIN-factors*mix[1]))
    before = epr._g_parts(mf, dm, dms, dms, old_density, old_density, None, 'exact', True)
    result['shift_change'] = float(abs(a.shift_ppm-factors*sum(before.values())).max())
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--only', action='store_true')
    cli.add_argument('--basis', default='sto-3g')
    cli.add_argument('--fit', default='weigend')
    cli.add_argument('--frozen', type=int, default=1)
    cli.add_argument('--step', type=float, default=.0005)
    cli.add_argument('--matrix', action='store_true', help='run the full 16-case diagnostic')
    opts = vars(cli.parse_args())
    if opts.pop('matrix'):
        rows = [check(only, basis=basis, fit=fit, step=step)
                for step in (.002, .0005) for basis in ('sto-3g', '6-31g')
                for fit in ('weigend', 'def2-universal-jkfit') for only in (False, True)]
        print(json.dumps(rows, allow_nan=False, indent=2))
    else:
        print(json.dumps(check(**opts), allow_nan=False))
