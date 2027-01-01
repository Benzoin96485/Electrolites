"""Closed-form CSF-ROPT2 gradients checked against independently relaxed energies.

    python -m benchmarks.csf_ropt2_analytic
    python -m benchmarks.csf_ropt2_analytic --full-fd
    python -m benchmarks.csf_ropt2_analytic --refine-hno
    python -m benchmarks.csf_ropt2_analytic --blocked
    python -m benchmarks.csf_ropt2_analytic --gpu
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import gto

from benchmarks.csf_ropt2 import DATA as ENERGY, reference
from benchmarks.csf_ropt2_gradient import DATA, torque
from benchmarks.csf_ropt2_roots import DATA as ROOTS, fourth_order
from electrolites import _csf_numgrad as fd
from electrolites._population import host
from electrolites import csf_rohf, csf_ropt2, trah


def cases():
    runs = json.loads(DATA.read_text())['runs']
    for group in ('gradientfine', 'gradientcepa'):
        data = runs[group]
        for name, row in data['cases'].items():
            mf, ref, kw = reference(data, name)
            label = name
            if group == 'gradientcepa':
                kw.update(internal='cepa0')
                label += '_cepa0'
            yield label, mf, ref, kw, np.array(row['gradient']), None
    data = json.loads(ENERGY.read_text())
    for name in ('n2loc_exact', 'n2loc_cisd', 'n2loc_ri_fc_cisd'):
        mf, ref, kw = reference(data, name)
        yield name, mf, ref, dict(kw, projector='sparse'), None, None
    data = json.loads(ROOTS.read_text())
    direct = fourth_order(data)[1][-1]
    for name, root in [('t400', 0), ('t400', 4), ('exactd', 0), ('rifcd', 4)]:
        mf, ref, kw = reference(data, name)
        # A 0.4643 cutoff in the two density decks would exclude root 4 at +h.
        # The local derivative uses a fixed energy index for either root.
        kw.update(cisd_root=root, cisd_thresh=.4)
        independent = None if kw['cisd_density'] else direct[root//4]
        yield f'hcn_{name}_{root}', mf, ref, kw, None, independent


def check(name, mf, ref, kw, orca, independent, full, *, gpu=False, blocked=False):
    center = csf_rohf.scf(mf, ref['csf'], mo_coeff=ref['mo_coeff'],
                           conv_tol_grad=1.e-11, max_cycle=800)
    device = mf.to_gpu() if gpu else mf
    t0 = perf_counter()
    calc = csf_ropt2.gradient(device, center, return_info=True, blocked=blocked or gpu, **kw)
    t1 = perf_counter()
    g = calc['gradient']
    grad = csf_rohf.gradient(mf, center)
    agreement = abs(grad-calc['reference_gradient']).max()
    trans = abs(g.sum(axis=0)).max()
    rot = torque(mf.mol, g)
    record = dict(analytical=t1-t0, reference=agreement, force=trans, torque=rot,
                  residual=calc['response_residual'], stationarity=calc['linearized_residual'])
    if blocked or gpu:
        dense = csf_ropt2.gradient(mf, center, return_info=True, **kw)
        for key in ('gradient', 'reference_gradient', 'internal_gradient', 'external_gradient',
                    'orbital_curvatures'):
            record['dense_'+key] = abs(dense[key]-calc[key]).max(initial=0.)
        record['dense_class'] = max(abs(value-dense['class_gradients'][k]).max()
                                    for k, value in calc['class_gradients'].items())
        if (max(v for k, v in record.items() if k.startswith('dense_')) > 1.e-8
                or not calc['blocked'] or calc['backend'] != ('gpu' if gpu else 'cpu')):
            raise AssertionError(record)
        record['MB'] = calc['estimated_memory_mb']
        record['dense_MB'] = dense['estimated_memory_mb']
    if max(trans, rot, agreement) > 1.e-8:
        raise AssertionError(record)
    if independent is not None:
        record['triplet'] = abs(g[1, 2]-independent)
        if record['triplet'] > 1.e-8:
            raise AssertionError(record)
    if orca is not None:
        # ORCA's DoCEPA energy convention differs from the linear equation.
        cepa = kw.get('internal') == 'cepa0'
        error = abs(g-orca).max()
        record['DoCEPA' if cepa else 'ORCA'] = error
        if (not cepa and error > 1.e-4) or (cepa and error < 1.e-4):
            raise AssertionError(record)
    if full:
        # Use the documented displaced SCF tolerance for the soft ++-+ state.
        tol = 1.e-10 if name == 'hnot_thr40' else 1.e-11
        t0 = perf_counter()
        stencil = csf_ropt2.numerical_gradient(
            mf, center, conv_tol_grad=tol, max_cycle=1000, order=4, step=.003,
            return_info=True, **kw)
        record['numerical'] = perf_counter()-t0
        for part in ('gradient', 'internal_gradient', 'external_gradient'):
            record[part] = abs(calc[part]-stencil[part]).max()
        record['class'] = max(abs(value-stencil['class_gradients'][k]).max()
                              for k, value in calc['class_gradients'].items())
        record['coordinates'] = g.size
        bound = 2.e-7 if name == 'hnot_thr40' else 5.e-8
        if max(record[k] for k in ('gradient', 'class', 'internal_gradient', 'external_gradient')) > bound:
            raise AssertionError(record)
    return record


def refine(mf, ref):
    """One direct Newton step using the independent stability implementation."""
    c = ref['mo_coeff']
    model = csf_rohf._ShellModel(mf, c, ref)
    old = trah._Point(model, [c])
    matrix = np.vstack([old.product(b) for b in np.array_split(np.eye(model.size), 8)])
    rotation = np.linalg.solve(matrix, -old.g)
    new = trah._Point(model, model.rotate([c], rotation))
    residual = 2*abs(new.g).max()
    if not (residual < 1.e-12 and np.linalg.norm(rotation) < 1.e-6):
        raise AssertionError('the independent Newton correction left the local solution')
    return dict(ref, mo_coeff=new.c[0], e_tot=new.energy, grad=residual)


def hno_check(name, step=.003, *, gpu=False, blocked=False):
    """Distinguish a derivative error from residual SCF noise in displaced HNO."""
    data = json.loads(DATA.read_text())['runs']['gradientfine']
    mf, ref, kw = reference(data, name)
    pattern = ref['csf']
    start = fd._cached_scf(mf, np)
    init = csf_rohf.scf(start, pattern, mo_coeff=ref['mo_coeff'], conv_tol_grad=1.e-10,
                         max_cycle=800)
    calc = csf_ropt2.gradient(mf.to_gpu() if gpu else mf, refine(start, init), return_info=True,
                               blocked=blocked or gpu, **kw)
    center, mol = calc['center'], mf.mol
    c = host(center['mo_coeff'])
    closed = (mol.nelectron-len(pattern))//2
    nocc = closed+len(pattern)
    ne = (pattern.count('+'), pattern.count('-'))
    report = []

    def energy(atom, axis, delta):
        xyz = mol.atom_coords()
        xyz[atom, axis] += delta
        moved = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        other = mf.copy().reset(moved)
        cross = gto.intor_cross('int1e_ovlp', mol, moved)
        guess = fd._guess(c, cross, other.get_ovlp())
        cache = fd._cached_scf(other, np)
        state = csf_rohf.scf(cache, pattern, mo_coeff=guess, conv_tol=1.e-12,
                              conv_tol_grad=1.e-10, max_cycle=1000)
        refined = refine(cache, state)
        aligned = fd._align(c, refined['mo_coeff'], cross, init['shells'][1:-1], .98)[0]
        val = csf_ropt2.kernel(other, dict(refined, mo_coeff=aligned),
                               stationarity_tol=1.e-11, **kw)
        fd._isolated(val, 1.e-6)
        fd._same_branch(center, val)
        overlap = c[:, :nocc].T @ cross @ val['mo_coeff'][:, :nocc]
        weight = abs(fd._overlap(overlap, closed, ne, center['cisd_ci'], val['cisd_ci']))
        report.append((state['grad'], val['residual'], weight))
        return np.array([val['e_tot'], val['e_internal'], *val['e_class'].values()])

    numeric = np.empty((10, mol.natm, 3))
    for atom, axis in np.ndindex(mol.natm, 3):
        samples = [energy(atom, axis, i*step) for i in (-2, -1, 1, 2)]
        numeric[:, atom, axis] = np.array([1., -8, 8, -1]) @ samples/(12*step)
    analytic = np.array([calc['gradient'], calc['internal_gradient'], *calc['class_gradients'].values()])
    errors = abs(numeric-analytic).max(axis=(1, 2))
    minimum = np.min(report, axis=0)[2]
    initial, final = np.max(report, axis=0)[:2]
    print(f'{name} SCF residual {initial:.5g} to {final:.5g} Eh, minimum overlap {minimum:.8f}')
    print('Gradient errors in Eh/bohr (total, internal, eight classes)', errors)
    if not (minimum > .999 and np.all(errors < 1.e-9)):
        raise AssertionError(name)


def replay(full, *, gpu=False, blocked=False):
    records = []
    print('Absolute maxima in Eh/bohr, torques in Eh, times in seconds')
    for case in cases():
        data = check(*case, full=full, gpu=gpu, blocked=blocked)
        print(f'{case[0]:18}', *(f'{k}={v:.6g}' for k, v in data.items()), flush=True)
        records.append(data)
    print('Maxima and totals')
    for label in sorted(set().union(*records)):
        aggregate = sum if label in ('coordinates', 'analytical', 'numerical') else max
        value = aggregate(row.get(label, 0.) for row in records)
        print(f'{label:20} {value:.10g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-fd', action='store_true')
    parser.add_argument('--refine-hno', action='store_true')
    parser.add_argument('--blocked', action='store_true', help='compare shell-sliced and dense')
    parser.add_argument('--gpu', action='store_true', help='compare GPU with dense CPU')
    args = parser.parse_args()
    if args.refine_hno:
        for name in ('hnot_thr40', 'hnos_ri_fc_cisd'):
            hno_check(name, gpu=args.gpu, blocked=args.blocked)
    if args.full_fd or not args.refine_hno:
        replay(args.full_fd, gpu=args.gpu, blocked=args.blocked)
