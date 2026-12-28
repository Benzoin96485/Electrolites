"""Decompose fixed-direction DLPNO curvature errors on a shared RHF stencil.

Use Cartesian displacement vectors, with one row per atom. This diagnostic
does not optimize a geometry or find eigenvectors. All energies are in Eh.
"""
import argparse
import json

import numpy as np
from pyscf import cc, df, gto, lo
from pyscf.data import elements, nist
from scipy.linalg import expm, logm

from electrolites.dlpno.adaptive_pno import _supplement, plan_cc_pnos
from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.reference_cpu import boys_curvature
from electrolites.dlpno.selection import Selection, _Decisions, _json, _prepare, _result
from electrolites.dlpno.setup import count_frozen_core

if __package__:
    from .dlpno_selection_opt import reference
else:
    from dlpno_selection_opt import reference


CM2 = (nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI**2)
       / (2 * np.pi * nist.LIGHT_SPEED_SI * 100)**2)


def direction(vector, mass):
    """A Cartesian unit vector and its effective mass in u."""
    v, m = np.asarray(vector, float), np.asarray(mass, float)
    if (m.ndim != 1 or v.shape != (m.size, 3) or not np.isfinite(v).all()
            or not np.all(np.isfinite(m) & (m > 0))):
        raise ValueError('Expected one Cartesian vector and one positive mass per atom')
    size = np.linalg.norm(v)
    if not 0. < size < np.inf:
        raise ValueError('Expected a finite nonzero displacement vector')
    v = v / size
    return v, float(np.sum(m[:, None] * v**2))


def curvature(minus, center, plus, step, mass):
    """Signed additive components in cm^-2, with CCSD counted above MP2."""
    if not (0. < step < np.inf and 0. < mass < np.inf):
        raise ValueError('Expected a positive finite step and effective mass')
    k = {}
    for key in ('hf', 'mp2', 'ccsd', 'triples'):
        delta = (minus[key] - center[key]) + (plus[key] - center[key])
        k[key] = float(delta * CM2 / (mass * step**2))
    k['post_mp2'] = k.pop('ccsd') - k['mp2']
    total = sum(k.values())
    slope = sum(plus[key] - minus[key] for key in ('hf', 'ccsd', 'triples')) / (2 * step)
    return dict(terms_cm2=k, total_cm2=total, slope_hartree_per_bohr=float(slope),
                projected_cm=float(np.sign(total) * np.sqrt(abs(total))))


def canonical(mf):
    """Use the same RI basis and frozen-core convention as LocalDLPNO."""
    aux = df.make_auxbasis(mf.mol, mp2fit=True)
    solver = cc.CCSD(mf, frozen=count_frozen_core(mf.mol)).density_fit(auxbasis=aux)
    solver.conv_tol, solver.conv_tol_normt, solver.max_cycle = 1.e-12, 1.e-10, 150
    solver.kernel()
    if not solver.converged:
        raise RuntimeError('DF-CCSD failed to converge')
    return dict(hf=mf.e_tot, mp2=solver.emp2, ccsd=solver.e_corr, triples=solver.ccsd_t())


def transport(mf, snapshot):
    """Closest occupied frame before any Boys rotation, for energy controls only."""
    data = snapshot._decode()
    mol = mf.mol
    origin = mol.set_geom_(np.array(data['xyz']), unit='Bohr', inplace=False)
    c = mf.mo_coeff[:, count_frozen_core(mol):mol.nelectron//2]
    cross = np.array(data['lmo']).T @ gto.intor_cross('int1e_ovlp', origin, mol) @ c
    left, singular, right = np.linalg.svd(cross, full_matrices=False)
    if singular.min() < .98:
        raise ValueError('Occupied subspace changed too far for transport')
    return c @ right.T @ left.T


def rotation_log(rotation):
    """Principal logarithm of a real, near-identity orthogonal matrix."""
    a = logm(rotation)
    if not np.isrealobj(a) or not np.allclose(a, -a.T, atol=1.e-10, rtol=0.):
        raise ValueError('Cannot resolve a real occupied rotation on this stencil')
    return .5 * (a - a.T)


def split_rotation(rotation, generator):
    """Decompose in the tangent space, then exponentiate each part separately."""
    a = rotation_log(rotation)
    low = (.5 * np.sum(a * generator)) * generator
    return expm(low), expm(a - low)


def _solver(mf, level):
    return LocalDLPNO(mf, pno=level, triples='t1', lmo_cut=1.e-6, pao_cut=1.e-6,
                      cache_bytes=2 << 30, E_CONVERGENCE=1.e-11, R_CONVERGENCE=1.e-10,
                      MAXITER=150, T_CUT_ITER=0., LOCAL_CONVERGENCE=1.e-12)


def local(mf, level, snapshot=None, *, center_lmo=None, projected=False, refresh=False,
          rotation=None):
    """Inspect the private energy driver before disposing of its intermediates."""
    solver = _solver(mf, level)
    base, settings, ov, sub, previous = _prepare(solver, snapshot, 'project', .98, refresh=refresh)
    if center_lmo is not None:
        if snapshot is not None or projected:
            raise ValueError('A common Boys frame is only for initial screening')
        base.c_lmo = np.array(center_lmo, copy=True)
    if projected:
        if snapshot is None or refresh:
            raise ValueError('Projected controls require a frozen center')
        # _prepare has already checked both the subspace and the Boys branch.
        base.c_lmo = transport(mf, snapshot)
        if rotation is not None:
            base.c_lmo = base.c_lmo @ rotation
    elif rotation is not None:
        raise ValueError('A partial rotation must use the transported frame')
    base._selection = _Decisions(previous, snapshot is not None and not refresh)
    energy = base.kernel()
    result = _result(base, settings, ov, sub, energy, None, snapshot)
    terms = dict(hf=mf.e_tot, mp2=base.e['lmp2'], ccsd=base.e['ccsd'], triples=base.e['t'])
    return terms, result


def rotation_response(info, generator, minus, plus, step):
    """Resolve the occupied response onto one lowest scaled Boys mode."""
    tangent = (rotation_log(plus) - rotation_log(minus)) / (2 * step)
    power = np.sum(tangent**2) / 2
    coefficient = np.sum(tangent * generator) / 2
    return dict(scaled_curvature=info['scaled_curvature'], speed_per_bohr=float(np.sqrt(power)),
                squared_projection=float(coefficient**2 / power) if power > 1.e-20 else None,
                orbital_shares=(np.sum(generator**2, axis=1) / 2).tolist())


def response_plan(ref, full, speeds):
    """Ablate the occupied-orbital criterion, keeping only projector motion."""
    active = set(_supplement(speeds, ()))
    data = ref._decode()
    increases = [row for row in full.increases if row[0] in active]
    for pair, _, rank in increases:
        data['choices']['pno_cc/%d,%d' % pair] = rank
    return Selection(_json(data)), dict(increases=increases, extra_rank=sum(n-m for _, m, n in increases))


def study(mol, vector, masses, steps, levels, projected=False, anchor=None, isolate=False,
          adaptive=False, response_step=None):
    projected = projected or isolate
    if mol.natm != len(masses):
        raise ValueError('Expected one mass per atom')
    v, mass = direction(vector, masses)
    if not levels or len(set(levels)) != len(levels) or not steps or not all(0 < h < np.inf for h in steps):
        raise ValueError('Expected unique PNO levels and positive finite steps')
    x, mf = mol.atom_coords(), reference(mol)
    centers = {'canonical': canonical(mf)}
    snapshots = {}
    lmo = None
    for level in levels:
        values, res = local(mf, level, anchor, center_lmo=lmo, refresh=anchor is not None)
        centers[level], snapshots[level] = values, res.selection
        if lmo is None:
            lmo = res.selection._decode()['lmo']
            anchor = None
        if projected:
            centers[level + '_transport'] = values
        if isolate:
            centers[level + '_soft'] = centers[level + '_rest'] = values

    plans = {}
    if adaptive or response_step is not None:
        level = levels[0]
        solver = _solver(mf, level)
        branches = {}
        for name, coverage in (('adaptive', .95), ('all_pairs', 1.)):
            plan = plan_cc_pnos(solver, snapshots[level], coverage=coverage)
            plans[name] = dict(level=level, scaled_curvature=plan.scaled_curvature,
                               weights=plan.weights, orbitals=plan.orbitals,
                               increases=plan.increases, extra_rank=plan.extra_rank)
            branches[name] = plan.selection
            if name == 'all_pairs':
                full = plan
        if response_step is not None:
            joint = plan_cc_pnos(solver, snapshots[level], response_step=response_step)
            plans['joint'] = dict(level=level, step_rad=response_step, speeds=joint.response_speeds,
                                  additional_pairs=joint.additional_pairs, increases=joint.increases,
                                  extra_rank=joint.extra_rank)
            branches['joint'] = joint.selection
            branch, details = response_plan(snapshots[level], full, joint.response_speeds)
            plans['response'] = dict(level=level, **details)
            branches['response'] = branch
        for name, branch in branches.items():
            source = next((k for k, v in snapshots.items() if v == branch), None)
            if source is None:
                centers[name], _ = local(mf, level, branch)
                snapshots[name] = branch
            else:
                plans[name]['reuse'] = source
                centers[name] = centers[source]

    generator = None
    if projected:
        info, d = boys_curvature(mol, np.asarray(lmo))
        if d.size:
            generator = lo.Boys(mol, np.asarray(lmo)).unpack_uniq_var(d)
        elif isolate:
            raise ValueError('At least two active occupied orbitals are needed to isolate rotations')

    for h in steps:
        samples, rotations = [], []
        for sign in (-1, 1):
            mf = reference(mol.set_geom_(x + sign * h * v, unit='Bohr', inplace=False))
            values = {'canonical': canonical(mf)}
            for level, snap in snapshots.items():
                if level in plans:
                    values[level], _ = local(mf, plans[level]['level'], snap)
                    continue
                values[level], relaxed = local(mf, level, snap)
                if projected:
                    values[level + '_transport'], fixed = local(mf, level, snap, projected=True)
                    if level == levels[0]:
                        a = np.array(fixed.selection._decode()['lmo'])
                        b = np.array(relaxed.selection._decode()['lmo'])
                        rotations.append(a.T @ mf.get_ovlp() @ b)
                        if isolate:
                            soft, rest = split_rotation(rotations[-1], generator)
                    if isolate:
                        for label, rot in (('_soft', soft), ('_rest', rest)):
                            values[level + label], _ = local(mf, level, snap, projected=True,
                                                              rotation=rot)
            for name, plan_info in plans.items():
                if name not in values:
                    values[name] = values[plan_info['reuse']]
            samples.append(values)
        cases = {k: curvature(samples[0][k], center, samples[1][k], h, mass)
                 for k, center in centers.items()}
        for case in cases.values():
            case['error_cm2'] = {k: t - cases['canonical']['terms_cm2'][k]
                                 for k, t in case['terms_cm2'].items()}
        response = (rotation_response(info, generator, *rotations, h)
                    if generator is not None else None)
        record = dict(step_bohr=h, effective_mass_u=mass, cases=cases, boys=response)
        if plans:
            record['plans'] = plans
        yield record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('xyz', help='neutral closed-shell XYZ in angstrom')
    p.add_argument('vector', help='Cartesian displacement file in XYZ atom order, N rows of 3 floats')
    p.add_argument('--basis', default='cc-pvdz')
    p.add_argument('--masses', type=float, nargs='+', help='isotope masses in u')
    p.add_argument('--levels', nargs='+', default=['normal', 'tight', 'very_tight'],
                   choices=['loose', 'normal', 'tight', 'very_tight'])
    p.add_argument('--steps', type=float, nargs='+', default=[.0005, .001])
    p.add_argument('--anchor', help='optional matching first-level selection for tracking Boys')
    p.add_argument('--transport', action='store_true', help='also suppress occupied Boys rotations')
    p.add_argument('--isolate-soft', action='store_true',
                   help='add transport and two complementary single-mode controls')
    p.add_argument('--adaptive', action='store_true',
                   help='compare soft-mode and all-pair CC expansions at the first level')
    p.add_argument('--response-step', type=float, metavar='RADIANS',
                   help='also test selection by projector response to an occupied rotation')
    args = p.parse_args()
    mol = gto.M(atom=args.xyz, basis=args.basis, verbose=0)
    mass = (args.masses if args.masses else
            mol.atom_mass_list(mass_table=elements.COMMON_ISOTOPE_MASSES))
    anchor = Selection.load(args.anchor) if args.anchor else None
    for record in study(mol, np.loadtxt(args.vector, ndmin=2), mass, args.steps, args.levels,
                        args.transport, anchor, args.isolate_soft, args.adaptive, args.response_step):
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
