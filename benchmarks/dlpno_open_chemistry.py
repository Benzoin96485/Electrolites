"""Open-shell chemical coverage for the local DLPNO-CCSD(T1) gradient.

Use python -m benchmarks.dlpno_open_chemistry nh2 --devices 0,1 --cartesian.
The control always uses NumPy and CPU RI. Finite differences solve fresh
SCF and local problems on both sides, without sharing discrete selections.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyscf import gto, scf

from benchmarks.dlpno_open_gradient_check import TIGHT, native
from benchmarks.dlpno_open_local import signature
from benchmarks.dlpno_open_metals import four_coordinate, mp2_selection, reference
from benchmarks.dlpno_open_spatial import displacement
from benchmarks.dlpno_open_triples import _solve
from electrolites.dlpno.reference_cpu import CPUUDLPNO


def tetrahedron(metal):
    """Use the same distorted fluoride cage for the three metal centres."""
    return four_coordinate('Mn', 4).replace('Mn', metal, 1)


CASES = {
    # Coordinates in angstrom. Small departures from symmetry are intentional.
    'oh_water': ('O 0 0 0; H .976 .024 -.045; O 2.822 .13 .037; '
                 'H 3.329 .86 .40; H 3.105 -.663 .53', 0, 1, '6-31g'),
    'nh2_hf': ('N 0 0 0; H .799 .618 .07; H -.84 .56 -.065; '
               'F 7.903 .31 -.152; H 7.036 .518 .112', 0, 1, '6-31g'),
    'nh2_water': ('N 0 0 0; H .799 .618 .07; H -.84 .56 -.065; '
                  'O 7.87 .13 .037; H 8.377 .86 .40; H 8.153 -.663 .53', 0, 1, '6-31g'),
    'ch2_nh2': ('C 0 0 0; H .14 .97 .36; H -.09 -.85 .63; '
                'N 3.73 .136 -.21; H 4.529 .754 -.14; H 2.89 .696 -.275', 0, 3, 'sto-3g'),
    'n_water': ('N .07 -.063 .06; O 3.187 .12 .008; '
                'H 3.809 .816 -.298; H 3.713 -.667 .205', 0, 3, 'sto-3g'),
    'bh2': ('B 0 0 0; H 1.086 .48 .076; H -1.122 .40 -.021', 0, 1, '6-31g'),
    'nitroxide': ('N 0 0 0; O 1.297 -.03 .019; H -.537 .874 .05; H -.545 -.864 .08', 0, 1, '6-31g'),
    'chloromethyl': ('C 0 0 0; Cl 1.744 .054 .103; H -.47 .982 .011; H -.604 -.902 -.082', 0, 1, 'sto-3g'),
    'nh2_dz': ('N 0 0 0; H .799 .618 .07; H -.84 .56 -.065', 0, 1, 'cc-pvdz'),
    'nh2': ('N 0 0 0; H .799 .618 .07; H -.84 .56 -.065', 0, 1, '6-31g'),
    'water_cation': ('O 0 0 0; H .82 .57 .06; H -.78 .64 -.10', 1, 1, '6-31g'),
    'formyl': ('C 0 0 0; O 1.174 .02 .06; H -.62 .931 -.04', 0, 1, '6-31g'),
    'ho2': ('O 0 0 0; O 1.32 .12 -.034; H -.405 .894 .086', 0, 1, '6-31g'),
    'no2_dz': ('N 0 0 0; O 1.094 .46 .11; O -1.133 .39 -.061', 0, 1, '6-31g'),
    'no2': ('N 0 0 0; O 1.094 .46 .11; O -1.133 .39 -.061', 0, 1, 'sto-3g'),
    'co2_anion': ('C 0 0 0; O 1.17 .47 .12; O -1.136 .506 -.04', -1, 1, '6-31g'),
    'oxygen': ('O -.01 .013 -.02; O 1.199 .107 .046', 0, 2, '6-31g'),
    'formaldehyde': ('C 0 0 0; O 1.295 .02 -.02; H -.60 .932 .16; H -.535 -.935 .18', 0, 2, '6-31g'),
    'allyl': ('C 0 0 0; C 1.22 .684 -.036; C -1.186 .74 .032; H .015 -1.08 .044; '
              'H 1.26 1.76 .12; H 2.14 .104 -.065; H -1.16 1.82 .047; H -2.12 .252 -.04',
              0, 1, 'sto-3g'),
    'cf3': ('C 0 0 0; F 1.288 .037 .30; F -.61 1.135 .262; F -.677 -1.104 .213', 0, 1, 'sto-3g'),
    'ph2': ('P 0 0 0; H 1.028 .957 .147; H -1.08 .91 -.064', 0, 1, '6-31g'),
    'hs': ('S 0 0 0; H 1.319 .107 .12', 0, 1, '6-31g'),
    'so2_anion': ('S 0 0 0; O 1.182 .82 .066; O -1.232 .711 -.065', -1, 1, 'sto-3g'),
    'methylthiyl': ('S 0 0 0; C 1.798 .12 -.1; H 2.142 1.12 .034; '
                    'H 2.255 -.53 .655; H 2.11 -.25 -1.062', 0, 1, 'sto-3g'),
    'silylene': ('Si 0 0 0; H 1.341 .657 .14; H -1.297 .753 -.07', 0, 2, '6-31g'),
    'nh3_cation': ('N 0 0 0; H 1.03 .02 .056; H -.54 .856 -.022; H -.485 -.913 .10', 1, 1, '6-31g'),
    'fe4f': (tetrahedron('Fe'), -1, 5, 'sto-3g'),
    'co4f': (tetrahedron('Co'), -2, 3, 'sto-3g'),
    'cr4f': (tetrahedron('Cr'), -1, 3, 'sto-3g'),
}

SEED = 472
FLAGS = ('CCSD_FUSED_VJP', 'CCSD_FUSED_RING', 'CCSD_SOURCE_CHECK',
         'SPIN_RI_PULLBACK', 'OVERLAP_GROUPS')
SIGNATURE_FIELDS = ('pairs', 'strong', 'pao', 'ri', 'ranks', 'triplets', 'tno_scale',
                    'lmo_atoms', 'pao_atoms', 'somo', 'neighbors', 'pivots', 'tree')


def molecule(case):
    geom, charge, spin, basis = CASES[case]
    mol = gto.M(atom=geom, charge=charge, spin=spin, basis=basis, verbose=0)
    mol.set_geom_(mol.atom_coords() + [1.337, 1.792, 1.208], unit='Bohr')
    return mol


def uhf_reference(mol, guess):
    """Require a stationary, internally stable UHF determinant for QRO."""
    from pyscf.soscf.newton_ah import gen_g_hop_uhf

    mf = scf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=180,
                          init_guess=guess)
    for attempt in range(6):
        mo, _, stable, _ = mf.stability(return_status=True)
        norm = np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ))
        if mf.converged and stable and norm < 1.e-10:
            return mf
        if attempt == 5:
            break
        opt = mf.newton().set(conv_tol=1.e-14, conv_tol_grad=5.e-12, max_cycle=100)
        if stable:
            # Resolve a small residual left by the SCF energy stopping test.
            grad, hop, _ = gen_g_hop_uhf(mf, mo, mf.mo_occ)
            if len(grad) < 384 and np.linalg.norm(grad) < 1.e-5:
                hessian = np.stack([hop(v) for v in np.eye(len(grad))], axis=1)
                rotation = np.linalg.solve(hessian, -grad)
                if np.linalg.norm(rotation) < 1.e-3:
                    mo = mo @ opt.update_rotate_matrix(rotation, mf.mo_occ)
        opt.kernel(mo, mf.mo_occ)
        mf = opt.undo_soscf()
    raise RuntimeError('UHF failed convergence or internal stability after restarts')


def digest(value):
    return hashlib.sha256(json.dumps(value, default=native, sort_keys=True).encode()).hexdigest()


def parent(case, mode, space, offset=None):
    mol = molecule(case)
    if offset is not None:
        mol.set_geom_(mol.atom_coords()+offset, unit='Bohr')
    metal = case.endswith('4f')
    retry = False
    if mode == 'rohf':
        try:
            mf = reference(mol, guess='huckel' if case == 'fe4f' else 'minao',
                           second_order=case in ('cr4f', 'co4f', 'no2', 'oxygen', 'allyl'))
        except RuntimeError:
            if case != 'so2_anion' or offset is None:
                raise
            # Start again from MINAO and keep the same stability and overlap tests.
            mf = reference(mol, second_order=True)
            retry = True
    elif mode == 'qro':
        mf = uhf_reference(mol, 'huckel' if case in ('formyl', 'no2') else 'minao')
    else:
        raise ValueError('Expected a ROHF or QRO reference')
    options = dict(MIN_TNOS=1)
    if space in ('pnofull', 'pnotnofull'):
        options.update(MIN_PNOS=10000, F_CUT=0., F_CUT_T=0.)
    if space == 'pnotnofull':
        options.update(MIN_TNOS=10000)
    d = CPUUDLPNO(
        mf, reference=mode, triples='t1', integral_backend='local', local_screening_options={},
        lmo_cut=1.e-5, pao_cut=1.e-5, dipole_tail_options=dict(order=6, theta=.25, leaf_width=4.),
        ensure_minimum=True, coupled_singles=metal, DIIS_MAX_VECS=48 if metal else 8,
        singles_floor=.05 if metal else 0., verbose=0, **TIGHT, **options)
    domains = []
    set_pairs, lmp2_pnos = d.set_pairs, d.lmp2_pnos

    def pairs(mask, dom):
        set_pairs(mask, dom)
        domains.append(digest((d.pl.pairs, d.pao, d.ribfs)))

    def mp2():
        lmp2_pnos()
        d._benchmark_mp2 = digest(mp2_selection(d))

    with patch.object(d, 'set_pairs', pairs), patch.object(d, 'lmp2_pnos', mp2):
        _solve(d)
    fields = dict(zip(SIGNATURE_FIELDS, map(digest, signature(d)), strict=True))
    fields.update(domains=domains, mp2=d._benchmark_mp2,
                  passes=list(map(digest, d._benchmark_passes)),
                  fock=digest([abs(f) > d.opt[cut] for f in (d.Fa_lmo, d.Fb_lmo)
                               for cut in ('F_CUT', 'F_CUT_T')]))
    point = dict(total=d.e['tot'], scf_norm=np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)),
                 spin_square=mf.spin_square()[0], branch=digest(fields))
    if retry:
        point['second_order_retry'] = True
    return d, point


def overlap(center, shifted):
    cross = gto.intor_cross('int1e_ovlp', center.mol, shifted.mol)
    return float(np.min(abs(np.diag(center.orb.C_lmo.T @ cross @ shifted.orb.C_lmo))))


def check_point(center, point):
    if point['branch'] != center['branch']:
        raise RuntimeError('Discrete selections changed across a displacement')
    if not .999 <= point['min_overlap'] <= 1.+1.e-10:
        raise RuntimeError('Occupied orbitals changed branch')


def settings(fused, devices):
    values = {'DLPNO_OPEN_'+flag: str(int(fused)) for flag in FLAGS}
    values.update(DLPNO_ADJOINT_CUDA_GRAPH='1', DLPNO_OPEN_SOURCE_WORKERS='3' if devices else '0',
                  DLPNO_OPEN_TRIPLES_SOURCE_WORKSPACE_MIB='1024',
                  DLPNO_OPEN_LINK_RESIDENT_MIB='64' if devices and fused else '0')
    for stage in ('CCSD', 'RING', 'TRIPLES', 'TRIPLES_SOURCE'):
        values['DLPNO_OPEN_'+stage+'_DEVICES'] = ','.join(map(str, devices))
    return values


def gradient_record(g, diag, fused, devices):
    levels = ('ccsd', 'triples', 'lmp2')
    residual = np.max([diag[k][side+'_residual'] for k in levels for side in ('primal', 'adjoint')])
    flags = [diag['ccsd_blocks']['fused_vjp'], diag['ccsd_blocks']['fused_ring'],
             diag['ccsd'].get('verification_in_source_sweep', False)]
    if flags != [fused]*3 or any(diag[k]['lambda_solves'] != 1 for k in levels):
        raise RuntimeError('Unexpected derivative mode or number of adjoint solves')
    links = diag['triples_links']
    if links['links'] != links['reverse_links']:
        raise RuntimeError('Inconsistent forward and reverse triples links')
    record = dict(gradient=g, max_residual=residual, energy_error=diag['energy_error'],
                  fused=fused, links=links['links'])
    if (not np.isfinite(g).all() or not residual < 1.e-8 or not abs(record['energy_error']) < 2.e-8
            or not np.max(abs(np.sum(g, axis=0))) < 1.e-8):
        raise RuntimeError('Gradient, residual, energy or translation check failed')
    if len(devices) > 1:
        panels = links['overlap_panels']
        stages = dict(ccsd=diag['ccsd']['operator'], rings=diag['ccsd_sources']['mixed_ring'],
                      forward=diag['triples']['forward'], adjoint=diag['triples']['operator'],
                      sources=diag['triples_sources'], overlaps=panels)
        record['devices'] = {k: [s['device'] for s in v['shards']] for k, v in stages.items()}
        if any(sorted(ids) != sorted(devices) for ids in record['devices'].values()):
            raise RuntimeError('Missing GPU shard')
        rows = [s['reverse_rows'] for s in panels['shards']]
        if sum(rows) != panels['links'] or rows != [s['forward_rows'] for s in panels['shards']]:
            raise RuntimeError('Inconsistent grouped TNO overlap derivatives')
        record['overlap_rows'] = rows
    return record


def gradient(d, fused, devices=()):
    with patch.dict(os.environ, settings(fused, devices)):
        method = d.nuc_grad_method(level='t1', backend='cupy' if devices else 'numpy',
                                   ri_backend='gpu' if devices else 'cpu')
        return gradient_record(method.kernel(), method.diagnostics, fused, devices)


def run(case, *, mode='rohf', space='local', devices=(), step=None, cartesian=False):
    import cloudpickle

    if step is None:
        step = 2.e-4 if case.endswith('4f') else 1.e-4
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Expected a positive finite step in bohr')
    d, center = parent(case, mode, space)
    d._S = {}
    snapshot = cloudpickle.dumps(d)
    control = gradient(cloudpickle.loads(snapshot), False)
    candidate = gradient(cloudpickle.loads(snapshot), True, devices)
    del snapshot
    np.testing.assert_allclose(candidate['gradient'], control['gradient'], atol=2.e-9, rtol=0.)
    checks = []
    direction = displacement(d.mol.natm, seed=SEED)
    axes = [None]
    if cartesian:
        axes.extend(range(direction.size))
    for axis in axes:
        v = direction.copy()
        if axis is not None:
            v.fill(0.)
            v.flat[axis] = 1.
        points = {}
        for sign, key in ((1, 'plus'), (-1, 'minus')):
            other, point = parent(case, mode, space, sign*step*v)
            point['min_overlap'] = overlap(d, other)
            check_point(center, point)
            points[key] = point
            del other
        fd = (points['plus']['total']-points['minus']['total'])/(2*step)
        analytic = np.vdot(v, candidate['gradient'])
        np.testing.assert_allclose(analytic, fd, atol=2.e-8, rtol=0.)
        checks.append(dict(axis=axis, step=step, analytic=analytic, fd=fd, **points))
    return dict(case=case, reference=mode, space=space, center=center, control=control,
                candidate=candidate, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=sorted(CASES))
    parser.add_argument('--reference', choices=['rohf', 'qro'], default='rohf')
    parser.add_argument('--space', choices=['local', 'pnofull', 'pnotnofull'], default='local')
    parser.add_argument('--devices', help='Comma-separated CUDA ordinals. Omit for NumPy.')
    parser.add_argument('--step', type=float, help='Central difference step in bohr')
    parser.add_argument('--cartesian', action='store_true', help='Also check every Cartesian component')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    devices = tuple(map(int, args.devices.split(','))) if args.devices else ()
    if any(i < 0 for i in devices) or len(devices) != len(set(devices)):
        parser.error('Expected distinct nonnegative CUDA ordinals')
    result = run(args.case, mode=args.reference, space=args.space, devices=devices,
                 step=args.step, cartesian=args.cartesian)
    data = json.dumps(result, indent=2, default=native, allow_nan=False)
    if args.output:
        args.output.write_text(data+'\n')
    else:
        print(data)


if __name__ == '__main__':
    main()
