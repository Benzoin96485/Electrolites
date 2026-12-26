"""Rebuild or replay ORCA 7.0.0 valence CIS gradient and displacement cases."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto

from benchmarks.nddo import packed
from benchmarks.znddo import _occupied, determinant
from electrolites._population import host
from electrolites.nddo import NDDO
from electrolites.ndo import NDO
from electrolites.znddo import ZNDDO

ARCHIVE = Path(__file__).with_name('data')/'ndo_cis_grad.json'
BOHR = .5291772083


def model(data, key, backend='cpu'):
    token, name, _, _ = key.split('_')
    method = token.upper().replace('-', '/')
    xyz, charge, spin = data['molecules'][name]
    atoms = [(s, np.array(c, float)/BOHR) for s, *c in (x.split() for x in xyz.split(';'))]
    mol = gto.M(atom=atoms, unit='bohr', basis='sto-3g', charge=charge, spin=spin, verbose=0)
    overrides = {'H': {'betas': 16.}} if name == 'h2beta' else None
    if method in ('MNDO', 'AM1', 'PM3'):
        mf = NDDO(mol, method, profile='orca7', backend=backend)
    else:
        cls = ZNDDO if method.startswith('ZNDDO/') else NDO
        mf = cls(mol, method, backend=backend, parameters=overrides)
    mf.conv_tol_grad, mf.conv_tol, mf.max_cycle = 1e-12, 1e-13, 350
    return mf


def _deck(data, key, strict, step=None):
    token, name, spin, root = key.split('_')
    xyz, charge, ms2 = data['molecules'][name]
    atoms = xyz.split(';')
    method = token.upper().replace('-', '/')
    job = ' EnGrad' if step is None else ''
    label = 'gcis_'+key
    if token.startswith(('cndo-', 'indo-')):
        inp = f'! VeryTightSCF{job} NoFrozenCore PrintMOs\n'
        inp += '%method\n Method '+method.replace('/', '_')+'\nend\n'
        label += '_block'
    else:
        inp = f'! {method} VeryTightSCF{job} NoFrozenCore PrintMOs\n'
    inp += f'%cis\n NRoots {1 if name.startswith("h2") else 4}\n IRoot {root}\n'
    if spin == 't':
        inp += ' Triplets true\n IRootMult Triplet\n'
    if strict:
        inp += ' ETol 1e-10\n RTol 1e-8\n MaxDim 30\n'
        label += '_tight_strict'
    inp += 'end\n'
    if strict:
        inp += ('%scf\n ConvCheckMode 0\n TolE 1e-12\n TolG 2e-9\n TolErr 1e-9\n'
                ' TolMaxP 1e-9\n TolRMSP 1e-10\n MaxIter 400\nend\n')
    if name == 'h2beta':
        inp += '%ndoparas\n P[1,25] 16.0\nend\n'
    if step is not None:
        line = atoms[1].split()
        line[-1] = f'{float(line[-1])+float(step)*BOHR:.15f}'
        atoms[1] = ' '.join(line)
        label += '_fd_'+step
    inp += f'* xyz {charge} {ms2+1}\n'+'\n'.join(atoms)+'\n*\n'
    return label, inp


def _reference(data, folder, key, inp, gradient):
    text = (folder/'calc.out').read_text()
    if ((folder/'calc.inp').read_text() != inp or 'Program Version 7.0.0' not in text
            or 'ORCA TERMINATED NORMALLY' not in text):
        raise ValueError(f'unexpected ORCA input, version or termination in {folder}')
    _, name, spin, root = key.split('_')
    scf = float(re.findall(r'Total Energy\s*:\s*([-0-9.]+)', text)[-1])
    total = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+([-0-9.]+)', text)[-1])
    marker = re.findall(r'^    DE\(CIS\) = .*', text, re.M)[-1].rstrip()
    target = re.search(r'=\s+([-0-9.]+) Eh \((Triplet root|Root)\s+(\d+)\)', marker)
    if (target is None or target[3] != root or (target[2] == 'Triplet root') != (spin == 't')
            or abs(total-scf-float(target[1])) > 1e-9):
        raise ValueError(f'inconsistent target root in {folder}')
    levels = re.findall(r'^STATE +\d+: +E= +([-0-9.]+) au', text, re.M)
    count = 1 if name.startswith('h2') else 4
    levels = list(map(float, levels[-count:]))
    if len(levels) != count or abs(levels[int(root)-1]-total+scf) > 6e-7:
        raise ValueError(f'inconsistent CIS levels in {folder}')
    if not gradient:
        return [scf, total, levels]
    rows = (folder/'calc.engrad').read_text().splitlines()
    n = int(rows[3])
    if abs(total-float(rows[7])) > 2.e-10 or 'EXCITED STATE GRADIENT DONE' not in text:
        raise ValueError(f'wrong or missing excited-state gradient in {folder}')
    record = {'scf': scf, 'total': total, 'levels': levels, 'target': marker,
              'gradient': list(map(float, rows[11:11+3*n]))}
    if key in ('znddo-1_h2_s_1', 'znddo-1_h2beta_s_1', 'zindo-s_wat_s_1', 'pm3_h2_s_1'):
        record['gradient_terms'] = re.findall(
            r'^(?:Nuc\. rep\. gradient|HCore & Overlap gradient|Two-electron gradient).*?\(SHARK\)',
            text, re.M)
    if total < scf and 'ConvCheckMode 0' in inp:
        record['occupied'] = _occupied(text, model(data, key))
    if key in ('znddo-1_h2_s_1', 'znddo-1_h2beta_s_1'):
        record['parameters'] = re.search(r'^  U\(s\).*Beta\(s\).*', text, re.M)[0].rstrip()
    if name == 'cu2cl2p':
        record['scf_mode'] = re.search(r'^ Convergence Check Mode .*', text, re.M)[0].rstrip()
        record['scf_check'] = re.findall(r'^  Last .*Tolerance .*', text, re.M)[-5:]
    return record


def references(data, directory, write=False):
    for key, row in data['cases'].items():
        def process(strict, step=None):
            label, inp = _deck(data, key, strict, step)
            folder = directory/label
            if write:
                folder.mkdir(parents=True)
                (folder/'calc.inp').write_text(inp)
                return
            return _reference(data, folder, key, inp, step is None)

        for name in ('standard', 'strict'):
            if name in row:
                result = process(name == 'strict')
                if not write:
                    row[name] = result
        for h in row['steps']:
            result = [process(True, s+h) for s in ('-', '+')]
            if not write:
                row['steps'][h] = result


def _transitions(mf, result, frozen):
    """Compare transition densities in the common orthogonal AO labels."""
    trans = []
    for s, (n, x) in enumerate(zip(mf._occupied, result.amplitudes)):
        c = host(mf.mo_coeff[s] if mf.unrestricted else mf.mo_coeff)
        trans.append(c[:, frozen:n] @ x @ c[:, n:n+x.shape[2]].T)
    return np.stack(trans, axis=1)


def native_difference(mf, root, *, singlet=None, frozen=0, nvir=None, step=2e-4,
                      solver='dense'):
    """Four-point, state-followed directional difference of total CIS energy."""
    import copy
    options = dict(singlet=singlet, frozen=frozen, nvir=nvir, dipole='ndo', solver=solver)
    if solver == 'davidson':
        options.update(guard_roots=4, seed=309, tol=1e-10)
    ref = _transitions(mf, mf.cis(root, **options), frozen)[root-1]
    count = sum((n-frozen)*(nvir or mf.nao-n) for n in mf._occupied)
    direction = np.random.default_rng(117).normal(size=mf._coords.shape)
    direction /= np.linalg.norm(direction)
    p = mf.make_rdm1()

    def energy(h):
        displaced = mf.mol.set_geom_(mf._coords+h*direction, unit='bohr', inplace=False)
        new = copy.copy(mf).reset(displaced)
        new.kernel(p, mom=True)
        result = new.cis(min(root+2, count), **options)
        projection = np.einsum('sij,ksij->k', ref, _transitions(new, result, frozen))
        k = np.argmax(abs(projection))
        if abs(projection[k]) < .99:
            raise ValueError('no unambiguous CIS root in displaced geometry')
        return new.e_tot+result.energies[k]

    value = (energy(-2*step)-8*energy(-step)+8*energy(step)-energy(2*step))/(12*step)
    return direction, value


def auxiliary_h2_gradient(mf, triplet):
    """Diagnostic only. Replace the model derivatives by Gaussian AO derivatives."""
    from electrolites.ndo_post import _gaussian

    shell = mf._atoms[0].shells[0]
    basis = {'H': [_gaussian(shell, 0)]}
    length = np.linalg.norm(mf._coords[1]-mf._coords[0])

    def integrals(r):
        aux = gto.M(atom=f'H 0 0 0; H 0 0 {r}', basis=basis, unit='bohr', verbose=0)
        eri = aux.intor('int2e')
        return np.array([aux.intor('int1e_nuc')[0, 0], aux.intor('int1e_ovlp')[0, 1],
                         eri[0, 0, 1, 1], eri[0, 1, 0, 1]])

    step = 2e-5
    dh, ds, dj, dk = (integrals(length+step)-integrals(length-step))/(2*step)
    hab = float(mf.get_hcore()[0, 1])
    return -1/length**2+2*dh-dk-2*hab*ds+(dj if triplet else 0.)


def replay(data, backend='cpu', *, native=False, verbose=False, solver='dense'):
    errors = {}
    models = {}

    def report(label, key, value):
        value = float(abs(value))
        if not np.isfinite(value):
            raise ValueError(f'nonfinite {label} for {key}')
        errors.setdefault(label, {})[key] = value
        if verbose:
            print(f'{key:24s} {label:32s} {value:.9e}', flush=True)

    for key, case in data['cases'].items():
        token, name, spin, root = key.split('_')
        root = int(root)
        ref = case['strict']
        if 'occupied' in ref:
            # Track the specific ORCA solution for negative-root diagnostics.
            # Its gradient is outside the domain of the isolated-root API.
            bad = model(data, key, backend)
            seed, _ = determinant(bad, ref)
            bad.kernel(seed, mom=True)
            energy = bad.e_tot+bad.cis(root, dipole='ndo').energies[-1]
            report('negative.energy', key, energy-ref['total'])
            if energy >= bad.e_tot:
                raise AssertionError(f'{key} did not recover the negative CIS root')
            try:
                bad.cis_gradient(root, solver=solver)
            except ValueError as exc:
                if 'nonpositive' not in str(exc):
                    raise
            else:
                raise AssertionError(f'{key} accepted a negative CIS root')
            continue
        if (token, name) not in models:
            models[token, name] = model(data, key, backend).run()
        mf = models[token, name]
        opts = {'singlet': False} if spin == 't' else {}
        info = mf.cis_gradient(root, solver=solver, **opts)
        if solver == 'davidson':
            dense = mf.cis_gradient(root, **opts)
            report('iterative.vs_dense', key, abs(info.gradient-dense.gradient).max())
            report('iterative.z_density', key,
                   abs(info.response_density-dense.response_density).max())
        external = np.array(ref['gradient']).reshape(-1, 3)
        report('energy.total', key, info.e_tot-ref['total'])
        report('energy.excitation', key, info.e_exc-(ref['total']-ref['scf']))
        report('orbital.residual', key, info.response_residual)
        report('gradient.vs_engrad', key, abs(info.gradient-external).max())
        if 'standard' in case:
            base = case['standard']
            report('engrad.tightening', key, abs(external.ravel()-base['gradient']).max())
        if name.startswith('h2'):
            control = auxiliary_h2_gradient(mf, spin == 't')
            report('auxiliary.vs_engrad', key, control-external[1, 2])
        for size, (minus, plus) in case['steps'].items():
            h = float(size)
            # Compare only the same spin sector and root rank. Check how
            # far the displaced excitation moved relative to its neighbours.
            levels = np.array(ref['levels'])
            gap = min(abs(np.delete(levels, root-1)-levels[root-1]), default=np.inf)
            for item in (minus, plus):
                if abs(item[2][root-1]-levels[root-1]) > .25*gap:
                    raise ValueError(f'{key} shifted across the root tracking window')
            fd = (plus[1]-minus[1])/(2*h)
            report('analytic.vs_orca_fd.'+size, key, info.gradient[1, 2]-fd)
            report('engrad.vs_orca_fd.'+size, key, external[1, 2]-fd)
        if native:
            direction, fd = native_difference(mf, root, **opts)
            report('analytic.vs_native_fd', key, np.sum(info.gradient*direction)-fd)
            if not name.startswith('h2'):
                window = dict(frozen=1, nvir=2, **opts)
                direction, fd = native_difference(mf, root, **window)
                value = mf.cis_gradient(root, solver=solver, **window)
                if solver == 'davidson':
                    dense = mf.cis_gradient(root, **window)
                    report('window.vs_dense', key, abs(value.gradient-dense.gradient).max())
                report('window.vs_native_fd', key, np.sum(value.gradient*direction)-fd)
    for label, group in sorted(errors.items()):
        worst, best = max(group, key=group.get), min(group, key=group.get)
        print(f'{label:32s} {len(group):3d} min {group[best]:.3e}'
              f' max {group[worst]:.8e}  {worst}')
    limits = {'energy.total': 6e-6, 'energy.excitation': 2e-6, 'orbital.residual': 1e-9,
              'analytic.vs_orca_fd.0.0001': 1.3e-4, 'auxiliary.vs_engrad': 6e-7}
    if native:
        limits.update({'analytic.vs_native_fd': 1e-8, 'window.vs_native_fd': 1e-8})
    if solver == 'davidson':
        limits.update({'iterative.vs_dense': 1e-8, 'iterative.z_density': 1e-8})
        if native:
            limits['window.vs_dense'] = 1e-8
    for label, limit in limits.items():
        if max(errors[label].values()) > limit:
            raise AssertionError(f'{label} exceeds {limit}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--solver', choices=('dense', 'davidson'), default='dense')
    parser.add_argument('--native', action='store_true', help='additional native energy differences')
    parser.add_argument('--verbose', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--inputs', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.archive.read_text())
    if args.inputs:
        references(data, args.inputs, write=True)
    elif args.extract:
        if not args.output:
            parser.error('--extract requires --output')
        references(data, args.extract)
        with args.output.open('x') as f:
            for line in packed(data):
                print(line, file=f)
    else:
        replay(data, args.backend, native=args.native, verbose=args.verbose, solver=args.solver)


if __name__ == '__main__':
    main()
