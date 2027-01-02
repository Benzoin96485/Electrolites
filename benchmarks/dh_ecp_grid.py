"""Locate and integrate the large third-XC terms in closed-shell RbH."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyscf.mp import dfmp2_native

from benchmarks.dh_ecp_dynamic import reference
from benchmarks.triplet_grad import _polish
from electrolites import _td_grid, mp2_polar


def fields(mf, opts, axis, n=8):
    """Five-point valence energy curvature on the unmodified SCF quadrature."""
    dm, mol = mf.make_rdm1(), mf.mol
    h0 = mf.get_hcore()
    v = mol.intor_symmetric('int1e_r')[axis]
    ion = (mol.atom_charges() @ mol.atom_coords())[axis]

    def energy(field):
        f = mf.copy()
        f.get_hcore = lambda *args: h0+field*v
        if field:
            f.set(conv_tol=1.e-12, conv_tol_grad=1.e-8).kernel(dm0=dm)
            if not f.converged:
                raise RuntimeError('field SCF failed')
            _polish(f, tol=2.e-11)
        with dfmp2_native.SCSDFRMP2(f, ps=opts['c_os'], pt=opts['c_ss'],
                                    auxbasis=opts['auxbasis']) as mp:
            mp.kernel()
            return np.array([f.e_tot-field*ion, mp.e_corr])

    zero = energy(0.)
    prev = None
    for step in .0005/2**np.arange(n+1):
        pm = np.array([energy(step), energy(-step)])
        alpha = -(pm-zero).sum(axis=0)/step**2
        out = dict(axis=axis, step=step, zero=zero.tolist(), energies=pm.tolist())
        if prev is not None:
            result = (4*alpha-prev)/3
            out.update(ks=result[0], corr=result[1], total=result.sum())
        prev = alpha
        yield out


def integrand(mf, dms):
    """Return the three diagonal third-XC contributions per unit volume."""
    dm = mf.make_rdm1()

    def evaluate(coords):
        ao = _td_grid._ao(mf, coords, 1, np)
        ground = _td_grid._density(ao, dm, 'GGA', np)
        k = mf._numint.eval_xc_eff(mf.xc, ground, deriv=3, xctype='GGA', spin=0)[3]
        k = np.where(np.isfinite(k) | (ground[0] > 1.e-12), k, 0.)
        response = np.stack([_td_grid._density(ao, d, 'GGA', np) for d in dms])
        # Contract kxc[d_x,d_x,P] at each point for x = 1, 2, 3.
        k2 = np.einsum('abcg,cg->abg', k, response[3])
        value = -np.einsum('abg,xag,xbg->gx', k2, response[:3], response[:3])
        return value, ground

    return evaluate


def diagnose(mf, opts):
    """Freeze both the ground-state and response matrices for the quadrature test."""
    original = mp2_polar._kxc_term
    perturbations = []

    def trace(obj, response, kind, xp, block_size):
        if kind != 'GGA' or not response['restricted'] or xp is not np:
            raise ValueError('closed-shell GGA CPU diagnostic')
        perturbations.append(response['dms'][0])
        return original(obj, response, kind, xp, block_size)

    with patch.object(mp2_polar, '_kxc_term', trace):
        st = mp2_polar.polarizability(mf, **opts)
    dms, = perturbations
    evaluate = integrand(mf, dms)
    blocks = []
    for coords, weight, *_ in _td_grid._blocks(mf, np, 4096, False):
        value, ground = evaluate(coords)
        blocks.append(np.column_stack((coords, weight, ground[0],
                                       np.linalg.norm(ground[1:], axis=0),
                                       weight[:, None]*value)))
    points = np.vstack(blocks)
    alpha = np.diag(st['polarizability'])
    kxc = points[:, -3:].sum(axis=0)
    out = dict(energy=st['e_tot'], alpha=alpha.tolist(), kxc=kxc.tolist())
    for name, axis in (('xx', -3), ('zz', -1)):
        largest = points[np.argsort(-abs(points[:, axis]))[:10]]
        out[name] = dict(top10=largest[:, axis].sum(), largest=largest[0].tolist())
    return out, evaluate


def axial(evaluate, tol, *, size=24., limit=13000):
    """Integrate transverse and axial terms at fixed orbitals and response.

    Rb at the origin, H at z = 4.47 bohr. The azimuthal average of the
    transverse component for this axial state is half the xy trace.
    """
    from scipy.integrate import cubature

    if tol <= 0 or size <= 0 or limit < 1:
        raise ValueError('positive tolerance, size and subdivision limit required')

    def kernel(x):
        r, z = x.T
        value, _ = evaluate(np.column_stack((r, np.zeros_like(r), z)))
        transverse = (value[:, 0]+value[:, 1])*.5
        return np.column_stack((transverse, value[:, 2]))*(2*np.pi*r[:, None])

    result = cubature(kernel, [0., -size], [size, size+4.47], rule='gk15',
                      rtol=tol, atol=tol, max_subdivisions=limit)
    return dict(value=result.estimate.tolist(), error=result.error.tolist(),
                status=result.status, subdivisions=result.subdivisions)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aux', type=Path, required=True)
    p.add_argument('--case', choices=['0b20', '0pbe0'], default='0b20')
    p.add_argument('--grid', type=int, default=770)
    p.add_argument('--radial', type=int, default=110)
    p.add_argument('--fields', action='store_true')
    p.add_argument('--write-fields', type=Path)
    p.add_argument('--axial', type=float, help='adaptive absolute and relative tolerance')
    p.add_argument('--size', type=float, default=24., help='outer margin in bohr')
    p.add_argument('--limit', type=int, default=13000)
    args = p.parse_args()
    mf, opts = reference(args.case, args.aux, radial=args.radial, grid=args.grid)
    report, f = diagnose(mf, opts)
    print(json.dumps(report, allow_nan=False), flush=True)
    if args.axial is not None:
        result = axial(f, args.axial, size=args.size, limit=args.limit)
        print(json.dumps(result, allow_nan=False), flush=True)
        if result['status'] != 'converged':
            raise RuntimeError('adaptive integral unconverged')
    if args.fields or args.write_fields:
        rows = []
        for axis in (0, 2):
            for row in fields(mf, opts, axis):
                print(json.dumps(row, allow_nan=False), flush=True)
                rows.append(row)
        if args.write_fields:
            data = dict(case=args.case, radial=args.radial, grid=args.grid, report=report, fields=rows)
            args.write_fields.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
