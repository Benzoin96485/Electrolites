"""DHF CPHF and finite-moment controls of fixed-RKB nuclear coupling."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from electrolites import x2c_spinor as sp
from electrolites._population import host
from .spinor_magnetic_response import molecule, rpa, finite


def _molecule(label):
    if label == 'H2':
        return gto.M(atom='H 0 0 0; H .13 -.07 .72', basis='6-31g**', verbose=0)
    return molecule(label)


def _state(label, gpu, speed):
    return sp.solve(_molecule(label), gpu=gpu, light_speed=speed, conv_tol=1.e-13,
                    conv_tol_grad=1.e-10)


def check(label, *, gpu=False, speed=12., exponent='point', negative=True):
    state = _state(label, gpu, speed)
    result = state.spin_spin(magnetization=exponent, negative=negative, density=True)
    a, d = rpa(state, result.magnetic)
    energy = np.array([-a[3+3*i:6+3*i, 3+3*j:6+3*j] for i, j in result.pairs])
    data = dict(label=label, speed=speed, gpu=gpu, negative=negative, exponent=exponent,
                J=host(result.J_iso).tolist(), K=host(result.K_iso).tolist(),
                rpa=float(np.max(abs(host(result.energy_derivative)-energy))),
                density=float(np.max(abs(host(result.magnetic.response.rkb_density)[3:]-d[3:]))),
                reciprocity=result.reciprocity_error)
    if negative:
        errors = []
        for k in range(state.mol.natm):
            v = np.zeros(len(a))
            v[3+3*k:6+3*k] = np.array([.8, -.36, .48])
            _, slope, _ = finite(state, result.magnetic, v, step=.002)
            for p, (i, j) in enumerate(result.pairs):
                if k not in (i, j):
                    continue
                t = j if k == i else i
                raw = host(result.energy_derivative[p])
                pred = (raw if k == j else raw.T) @ v[3+3*k:6+3*k]
                errors.append(float(np.max(abs(pred+slope[3+3*t:6+3*t]))))
        data['finite'] = max(errors)
    return data


def external(label, *, gpu=False):
    """Compare both orders and measure the unscaled external residual."""
    from pyscf.prop.ssc import dhf
    s = _state(label, gpu, None)
    m = s.mol.copy()
    mf = scf.DHF(m)
    mf.conv_tol = 1.e-13
    mf.conv_tol_grad = 1.e-9
    mf.direct_scf_tol = 1.e-15
    mf.kernel()
    if not mf.converged:
        raise ArithmeticError('DHF reference did not converge')
    sol = dhf.SpinSpinCoupling(mf)
    sol.mb, sol.conv_tol, sol.max_cycle_cphf = 'RKB', 1.e-12, 120
    sol.nuc_pair = [(i, j) for i in range(m.natm) for j in range(m.natm) if i != j]
    x = s.spin_spin(sol.nuc_pair, magnetization='point')
    co, occ, e = mf.mo_coeff, mf.mo_occ, mf.mo_energy
    h = np.array(dhf.make_h1(m, co, occ, list(range(m.natm))))
    vind = dhf.gen_vind(mf, co, occ)
    data = dict(label=label, gpu=gpu, ground=s.e_tot-mf.e_tot,
                J=host(x.J_iso).tolist(), K=host(x.K_iso).tolist(),
                c_alpha=nist.ALPHA*x.magnetic.speed, reciprocity=x.reciprocity_error)
    for scale in (1, 100, 10000, 1000000):
        mo = sol.solve_mo1(h1=h*scale)[0]/scale
        err = mo*(e[occ == 0, None]-e[occ > 0])+h+vind(mo).reshape(h.shape)
        ref = sol.kernel(mo1=mo)/data['c_alpha']**4
        delta = host(x.energy_derivative)-ref
        unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2/nist.PLANCK
        g = np.array([x.isotopes[i].g_N*x.isotopes[j].g_N for i, j in x.pairs])
        data[str(scale)] = dict(residual=float(np.max(abs(err))),
                                energy=float(np.max(abs(delta))),
                                Hz=float(np.max(abs(delta*unit*g[:, None, None]))))
    return data


def projected_dso(mol, dm, pairs):
    """Trace the finite RKB resolution of the small-component identity."""
    from scipy.linalg import block_diag
    u = np.vstack(mol.sph2spinor_coeff())
    d = .5*u.conj().T @ block_diag(dm, dm) @ u
    s = mol.intor('int1e_spsp_spinor')
    v = []
    for k in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(k)), mol.with_rinv_zeta(0.):
            v.append(mol.intor('int1e_sa01sp_spinor'))
    output = []
    for i, j in pairs:
        # v_i (sigma.p sigma.p)^-1 v_j^dagger, real spin trace.
        a = np.linalg.solve(s, v[j].conj().swapaxes(-1, -2))
        output.append(np.einsum('ipq,jqp->ij', d@v[i], a).real)
    return np.array(output)


def limit(label, *, gpu=False, c=60.):
    """Independent RHF spin, orbital and projected diamagnetic contributions."""
    from itertools import combinations
    from electrolites import nmr
    m = _molecule(label)
    mf = scf.RHF(m).run(conv_tol=1.e-12, conv_tol_grad=5.e-10)
    pairs = list(combinations(range(m.natm), 2))
    ref = nmr.spin_spin(mf, pairs, tol=1.e-12, max_cycle=180)
    g = ref['g_factors']
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2/nist.PLANCK*nist.ALPHA**4
    gg = np.array([g[i]*g[j] for i, j in pairs])
    pro = projected_dso(m, mf.make_rdm1(), pairs)*(gg*unit)[:, None, None]
    paramag = ref['J']['total']-ref['J']['dso']
    target = paramag+pro
    err = []
    for speed in (c, 2*c, 4*c, 8*c):
        s = _state(label, gpu, speed)
        a, b = [host(s.spin_spin(pairs, negative=y).J)*(nist.ALPHA*speed)**4
                for y in (False, True)]
        err.append([float(np.max(abs(x))) for x in (a-paramag, b-target, b-a-pro)])
    return dict(label=label, gpu=gpu, c=c, error=err, rhf=ref['J_iso']['total'].tolist(),
                projected=(target.trace(axis1=1, axis2=2)/3).tolist(),
                dso=ref['J_iso']['dso'].tolist(), projected_dso=(pro.trace(axis1=1, axis2=2)/3).tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label', default='HeH', choices=['H2', 'HeH', 'water', 'LiH'])
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--pyscf', action='store_true')
    p.add_argument('--positive', action='store_true')
    p.add_argument('--gaussian', action='store_true')
    p.add_argument('--limit', action='store_true')
    args = p.parse_args()
    if args.limit:
        print(json.dumps(limit(args.label, gpu=args.gpu)))
    elif args.pyscf:
        print(json.dumps(external(args.label, gpu=args.gpu)))
    else:
        print(json.dumps(check(args.label, gpu=args.gpu, negative=not args.positive,
                               exponent=4.7 if args.gaussian else 'point')))
