"""Apply the fixed-basis CIS charge diagnostic to Cartesian displacements."""
import json

import numpy as np

from electrolites import _td_response, _tda_integrals, tda_hessian
from .cas_xray import molecule
from .cis_charge_reference import fingerprint
from .tda_hessian_orca import DATA, probes
from .triplet_cpcm import solve


def trial(td, state, axis):
    """Stationary CIS tangent for one axis in three MO-frame conventions."""
    mf = td._scf
    n = mf.mol.nelectron//2
    s, c = mf.get_ovlp(), mf.mo_coeff
    o, v = c[:, :n], c[:, n:]
    eo, ev = mf.mo_energy[:n], mf.mo_energy[n:]
    r = _td_response.solve(td, state, tol=1.e-12)
    z = 2*v.T @ s @ r.difference @ s @ o
    p, x = np.sqrt(2.)*r.plus, np.sqrt(2.)*td.xy[state-1][0].T
    explicit = _tda_integrals.first(mf, r.ground, r.difference, p, r.exchange, True)
    s1, f1 = explicit[:2]
    gap = ev[:, None]-eo
    charge, a = tda_hessian._rhf_matrices(td, o, v, gap)
    o1, v1, f1, cp = tda_hessian._orbitals(mf, o, v, eo, ev, s1, f1.copy(), a=charge)
    u = v.T @ s @ o1
    overlap = v.T @ s1 @ o
    np.testing.assert_allclose(u+overlap, -v1.swapaxes(1, 2) @ s @ o, rtol=0., atol=1.e-10)
    oo = o.T @ f1 @ o - .5*(eo[:, None]+eo)*(o.T @ s1 @ o)
    vv = v.T @ f1 @ v - .5*(ev[:, None]+ev)*(v.T @ s1 @ v)
    t = (o1 @ o.T+v1 @ v.T) @ s
    h, trans, trans1 = tda_hessian._stationary(mf, r, p, True, t, explicit)

    # Solve the projected equation directly for one amplitude tangent.
    # The dense TDA operator uses occupied-major rows.
    i = slice(axis, axis+1)
    rhs = (vv[i] @ x - x @ oo[i] + v.T @ trans1[i] @ o + v.T @ trans @ o1[i]
           + v1[i].swapaxes(1, 2) @ trans @ o)
    dw = np.einsum('xai,ai->x', rhs, x)
    if a is None:
        a = td.gen_vind()[0](np.eye(x.size))
    omega = td.e[state-1]
    lhs = a - omega*np.eye(x.size) + np.outer(x.T, x.T)
    target = dw[0]*x.T.ravel() - rhs[0].T.ravel()
    dx = np.linalg.solve(lhs, target).reshape(x.T.shape).T[None]
    np.testing.assert_allclose(np.sum(dx*x), 0., rtol=0., atol=1.e-10)
    curvature = h[axis, axis] + 2*np.sum(rhs*dx)
    tests = []
    for factor in (0., .5, 1.):
        check = fingerprint(z, u[i]+factor*overlap[i], vv[i], oo[i], gap, omega, x, dx, dw)
        tests.append([check[k].item() for k in ('orbital', 'estimate')])
    return dict(curvature=float(curvature), cpscf=cp, trials=tests)


def results():
    controls = {(v['case'], v['step']): v for v in probes()}
    for name, row in DATA['cases'].items():
        if '-hf-s' not in name:
            continue
        probe = row['probe']
        td = solve(molecule(probe['input'], 'def2-svp'), tda=True, eps=None, singlet=True)
        state, axis = row['state'], probe['axis']
        result = trial(td, state, axis)
        h = tda_hessian.kernel(td, state)
        value = h.transpose(0, 2, 1, 3).reshape(3*len(h), -1)[axis, axis]
        np.testing.assert_allclose(value, result['curvature'], atol=1.e-10, rtol=0.)
        slopes = [controls[name, step]['gradient_fd'] for step in (.002, .001)]
        yield dict(name=name, axis=axis, freq=probe['analytic'],
                   gradient_extrapolated=(4*slopes[1]-slopes[0])/3,
                   residual=float(probe['analytic']-value), **result)


if __name__ == '__main__':
    for record in results():
        print(json.dumps(record, allow_nan=False))
