"""Scalar ECP tests for local MP2 and spin-resolved canonical derivatives."""
import argparse
import numpy as np
from pyscf import gto, scf

from benchmarks import dlpno_mp2_second as rhf
from benchmarks import dlpno_ump2_second as uhf
from benchmarks.triplet_grad import _polish
from electrolites import dlpno_field, mp2_hessian
from electrolites.dlpno.reference_cpu import CPUDLPNO, minimum_boys, stationary_boys
from electrolites.dlpno_ump2 import DLPNO_UMP2, exact_options, tighten

SYSTEMS = {
    'mgh': ('Mg', 1, 0, 'H .1 .2 1.77'),
    'mgh2': ('Mg', 0, 0, 'H .1 -.2 1.77; H -.1 .3 -1.68'),
    'teh2+': ('Te', 1, 1, 'H .05 1.31 1.1; H .11 -1.27 1.08'),
    'teh2': ('Te', 0, 0, 'H .05 1.31 1.1; H .11 -1.27 1.08'),
}
AUX = 'weigend'
F = uhf.PROBE


def molecule(name):
    atom, spin, charge, hydrogens = SYSTEMS[name]
    mol = gto.M(atom=atom+' 0 0 0; '+hydrogens, basis={atom: 'lanl2dz', 'H': 'sto-3g'},
                ecp={atom: 'lanl2dz'}, charge=charge, spin=spin, verbose=0)
    if mol.atom_nelec_core(0) != {'Mg': 10, 'Te': 46}[atom]:
        raise ValueError('unexpected model core')
    return mol


def reference(mol, fit=None, field=None, dm=None):
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if fit:
        mf = mf.density_fit(auxbasis=AUX, only_dfj=fit == 'J')
    if field is not None:
        h = mf.get_hcore()+np.einsum('x,xij->ij', field, mol.intor_symmetric('int1e_r', comp=3))
        mf.get_hcore = lambda *args: h
    mf.set(conv_tol=1.e-12, max_cycle=200).kernel(dm)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    if mol.spin:
        tighten(mf, tol=1.e-12)
    else:
        _polish(mf)
    return mf


def local(mf, full, previous=None):
    if mf.mol.spin:
        if previous is not None:
            d = previous.copy_for(mf)
        else:
            opts = exact_options() if full else dict(T_CUT_PNO=2.e-5, c_os=1.2, c_ss=1/3)
            d = DLPNO_UMP2(mf, auxbasis=AUX, frozen_core=False, **opts, **uhf.TIGHT)
        d.kernel()
        return d

    def solve(**kwargs):
        d = CPUDLPNO(mf, triples=None, auxbasis=AUX, frozen_core=False, verbose=0, **rhf.COMMON,
                     **(rhf.FULL if full else rhf.TRUNC), **kwargs)
        d.stop_after = 'mp2'
        d.kernel()
        return d

    if previous is None:
        d = solve()
        if full:
            return d
        y, _ = minimum_boys(mf.mol, d.orb.C_lmo)
    else:
        c = mf.mo_coeff[:, mf.mo_occ > 0]
        u, _, vt = np.linalg.svd(c.T @ mf.get_ovlp() @ previous.orb.C_lmo)
        y = stationary_boys(mf.mol, c @ (u @ vt))
    d = solve(c_lmo=y)
    if previous is not None and rhf.topology(previous) != rhf.topology(d):
        raise ValueError('changed pair space')
    return d


def integral_probe(mf, d, v, step):
    """Isolate a core-integral mismatch before forming any MP2 derivatives."""
    from electrolites.dlpno._second_integrals import OneElectron

    mol = mf.mol
    dh, hh = OneElectron(mf).along(v)[2]

    def core(t):
        m = mol.copy().set_geom_(mol.atom_coords()+t*v, unit='bohr')
        ref = scf.UHF(m) if m.spin else scf.RHF(m)
        return np.array([ref.get_hcore(), OneElectron(ref).along(v)[2][0]])

    p, m, q, r = [core(k*step) for k in (1, -1, 2, -2)]
    gh, g2 = (8*(p-m)-q+r)/(12*step)
    delta = gh-dh
    delta = (delta+delta.T)*.5
    if mol.spin:
        change = np.einsum('sij,ji->', d.make_rdm1(), delta)
    else:
        change = dlpno_field.hessian(d, delta).gradient[0]
    return abs(delta).max(), abs(g2-hh).max(), change


def probe(name, fit=None, full=False, step=.001, backend='numpy', diagnose=False):
    mol = molecule(name)
    v = np.random.default_rng(31).normal(size=(mol.natm, 3))*.25
    mf = reference(mol, fit)
    d = local(mf, full)
    axes = [v, 0*v]
    kw = dict(fields=[0*F, F], backend=backend)
    z = dlpno_field.nuclear_hessian(d, axes, **kw)

    def gradient(obj):
        g = obj.nuc_grad_method() if mol.spin else obj.nuc_grad_method(level='mp2')
        return (v*g.kernel()).sum()

    errors = {'gradient': abs(gradient(d)-z.gradient[0])}
    if full:
        a = mp2_hessian.directional(mf, axes, auxbasis=AUX, **kw)
        errors['full'] = max(abs(z.total-a['hessian']).max(), abs(z.gradient-a['gradient']).max())
    else:
        def value(t, sign=0):
            if t:
                m = mol.copy().set_geom_(mol.atom_coords()+t*v, unit='bohr')
                x = reference(m, fit, t*sign*F if sign else None, mf.make_rdm1())
                w = local(x, full, d)
            else:
                w, m, x = d, mol, mf
            ref = x.e_tot-t*sign*m.atom_charges() @ m.atom_coords() @ F
            return np.array([ref, w.e['corr' if mol.spin else 'lmp2'],
                             0. if sign else gradient(w)])

        zero = value(0)
        for sign in (0, 1, -1):
            p, m, q, r = [value(i*step, sign) for i in (1, -1, 2, -2)]
            slope = (8*(p-m)-q+r)/(12*step)
            curve = (16*(p+m)-30*zero-q-r)/(12*step**2)
            x = np.array([1., sign])
            c = x @ z.components['reference'] @ x
            for key, error in [('slope', slope[:2].sum()-z.gradient @ x),
                               ('second', curve[:2].sum()-x @ z.total @ x),
                               ('correlation', curve[1]-(x @ z.total @ x-c))]:
                errors[key] = max(errors.get(key, 0.), abs(error))
            if not sign:
                errors['force'] = abs(slope[2]-z.total[0, 0])
                if diagnose:
                    e, f, correction = integral_probe(mf, d, v, step)
                    discrepancy = slope[:2].sum()-z.gradient[0]
                    errors.update(hcore_slope=e, hcore_second=f, energy_slope=discrepancy,
                                  predicted=correction, remaining=abs(discrepancy-correction))
    errors = {k: float(v) for k, v in errors.items()}
    print(name, fit, full, backend, z.total.ravel()[:2], errors, flush=True)
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    parser.add_argument('--step', default=.001, type=float)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--systems', nargs='+', default=list(SYSTEMS))
    args = parser.parse_args()
    for name in args.systems:
        for fit in (None, 'J', 'JK'):
            probe(name, fit, args.full, args.step, args.backend, args.diagnose)
