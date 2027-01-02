"""Complex-current UKS field checks and nuclear shifts for DKH hyperfine response."""
import argparse
import json

import numpy as np
from pyscf import dft, gto, lib

from benchmarks import dkh_hfc_field as fields, dkh_hfc_grad as grad
from benchmarks.efg_hfc_grad import TightDIIS
from benchmarks.polar_ri_odd import delta
from electrolites import dkh_hfc, efg_hfc
from electrolites.scalar_rel import scalar_relativistic


CASES = {
    'tpss': dict(method='dkh1', xc='tpss', finite=False),
    'tpssh': dict(xc='tpssh', fit=True),
    'r2scan': dict(xc='r2scan', fit=True, only_dfj=True),
    'fixed': dict(xc='tpss', moving=False, h=.000125),
    'ief': dict(xc='tpssh', solvent='gaussian', pcm='IEF-PCM'),
    'point': dict(xc='tpss', solvent='point'),
}


def _functional(mf):
    """Build an independent nonlinear UKS potential from complex densities."""
    xyz, w = mf.grids.coords, mf.grids.weights
    ao = dft.numint.eval_ao(mf.mol, xyz, deriv=1)
    phi, grad_phi = ao[0], ao[1:]
    # Local Hermitian matrices of density, gradient, tau and momentum.
    pair = np.einsum('gi,gj->gij', phi, phi)
    right = np.einsum('gi,xgj->xgij', phi, grad_phi)
    gradient = right+right.swapaxes(-2, -1)
    current = (right-right.swapaxes(-2, -1))/(2j)
    tau = .5*np.einsum('xgi,xgj->gij', grad_phi, grad_phi)
    operators = np.concatenate([pair[None], gradient, tau[None], current])
    omega, _, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    assert not omega
    j = k = mf.mol.intor('int2e')
    if getattr(mf, 'with_df', None) is not None:
        j = j + delta(mf, 0.)
        if not mf.only_dfj:
            k = j

    def evaluate(dm, field):
        x = np.einsum('xgij,sji->sxg', operators, dm).real
        rho, cur = x[:, 0], x[:, 5:]
        u = np.divide(cur, rho[:, None], where=rho[:, None] > 1.e-12, out=np.zeros_like(cur))
        x[:, 4] -= .5*(u*cur).sum(axis=1)
        energy, v = mf._numint.eval_xc_eff(mf.xc, x[:, :5], deriv=1,
                                            xctype='MGGA', spin=1)[:2]
        v = v.reshape(2, 5, -1)
        v[:, 0] += .5*v[:, 4]*(u*u).sum(axis=1)
        weights = np.concatenate([v, -v[:, 4:5]*u], axis=1)
        f = np.einsum('xgij,sxg->sij', operators, weights*w)
        coul = np.einsum('ijkl,lk->ij', j, dm.sum(axis=0))
        exchange = -hyb*np.einsum('ijkl,sjk->sil', k, dm)
        ej = .5*np.einsum('ij,sji->', coul, dm).real
        exc = w @ (rho.sum(axis=0)*energy)
        # Keep the spin-specific perturbation outside the common hcore.
        exc += np.einsum('sij,sji->', field+.5*exchange, dm).real
        return lib.tag_array(f+coul+exchange+field, ecoul=ej, exc=exc)
    return evaluate


def _perturbed(mf, evaluate, field):
    other = dft.UKS(mf.mol, xc=mf.xc)
    h = mf.get_hcore()
    other.get_hcore = lambda *args: h
    other.get_veff = lambda mol, dm, *args, **kwargs: evaluate(dm, field)
    other.DIIS, other.diis_space = TightDIIS, 12
    other.direct_scf = False
    other.chkfile = None
    other.run(dm0=mf.make_rdm1().astype(complex), conv_tol=1.e-13, conv_tol_grad=1.e-11,
              max_cycle=180)
    if not other.converged:
        raise RuntimeError('complex UKS did not converge')
    return other.make_rdm1()


def check(xc, fit=None):
    m = gto.M(atom=fields.NH2, spin=1, basis='sto-3g', verbose=0)
    mf = scalar_relativistic(dft.UKS(m, xc=xc), 'dkh2', light_speed=17.)
    mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    mf.small_rho_cutoff = 0.
    if fit:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=fit == 'ri-j')
    mf.DIIS = TightDIIS
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-11)
    if not mf.converged:
        raise RuntimeError('real UKS did not converge')
    evaluate = _functional(mf)
    a = dkh_hfc.analyze(mf, [0], conv_tol=1.e-12)
    b = dkh_hfc.analyze(mf, [0], response='nucorb', conv_tol=1.e-12)
    op = dkh_hfc.operators(mf.with_x2c, 0)
    unit = efg_hfc._hyperfine_site(m, 0, None)[2]
    direction = np.array([.53, -.31, .74])
    result = dict(xc=xc, fit=fit, reciprocity=float(abs(a['A_orb']-b['A_orb']).max()))
    for first, second, target in [('soc', 'noc', a['A_orb'][0]), ('noc', 'soc', b['A_orb'][0].T)]:
        f = np.einsum('a,aij->ij', direction, op[first])
        source = np.stack([f, f if first == 'noc' else -f])
        h = .001/abs(f).max()
        estimates = []
        for step in (h, h/2):
            plus, minus = [_perturbed(mf, evaluate, sign*step*source) for sign in (1., -1.)]
            density = (plus-minus)/(2*step)
            contracted = density[0]+(density[1] if first == 'soc' else -density[1])
            estimates.append(unit*np.einsum('bij,ji->b', op[second], contracted).real)
        result[first] = float(abs((4*estimates[1]-estimates[0])/3-direction @ target).max())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=(*CASES, 'fields', 'fixed-series'))
    args = parser.parse_args()
    if args.case in (None, 'fields'):
        for xc, fit in [('tpss', None), ('tpssh', 'ri-jk'), ('r2scan', 'ri-j')]:
            print(json.dumps(check(xc, fit)), flush=True)
    if args.case == 'fixed-series':
        options = dict(CASES['fixed'], h=.0000625)
        print(json.dumps(grad.check(steps=(1, 2, 4, 8), **options)))
    elif args.case != 'fields':
        for label in ([args.case] if args.case else CASES):
            print(json.dumps(dict(case=label, **grad.check(steps=(1,), **CASES[label]))),
                  flush=True)


if __name__ == '__main__':
    main()
