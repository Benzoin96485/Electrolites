"""Correlated CAS magnetism against stored ORCA 7.0.0 results.

ORCA and this code use the same orbitals (benchmarks/data/qdpt_orca7.json).
Columns: largest errors of the spin-free energies (Eh), spin-orbit levels
(cm-1), D (cm-1) or g g^T, hyperfine values (MHz), moment at 4 K (mu_B)
and chi T (cm3 K/mol). ORCA is not needed.

    python -m benchmarks.cas_magnetic [cpu|gpu]
    python -m benchmarks.cas_magnetic [cpu|gpu] --coverage
    python -m benchmarks.cas_magnetic --inputs DIR
    python -m benchmarks.cas_magnetic --verify DIR
"""
import argparse
import json
import re
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from electrolites.cas_magnetic import CASReference, MODELS, _GPU_ONLY
from electrolites.kramers import kramers_tensors

DATA = Path(__file__).with_name('data')
MODEL = {'sc': ('sc-nevpt2', {'pt2_single_cutoff': 1e-6}), 'qd': ('qd-nevpt2', {}),
         'fic': ('fic-nevpt2', {}), 'caspt2': ('caspt2', {}),
         'ac0': ('ac0', {})}


def decks(step=100):
    """Emit the archived ROHF and one-iteration CASSCF decks, plus frame tests."""
    base = json.loads((DATA / 'qdpt_orca7.json').read_text())
    data = json.loads((DATA / 'cas_magnetic_orca7.json').read_text())
    for name, models in data.items():
        if step != 100 and name != 'h2cn':
            continue
        yield name, 'rohf', base[name]['rohf']
        for key, model in models.items():
            if step == 100 or key in ('sc', 'qd'):
                yield name, key, model['deck'].replace('MAGFieldStep 100.0', f'MAGFieldStep {step}.0')

    def variant(text, kind):
        lines = text.splitlines()
        i = lines.index('* xyz 0 4')+1
        if kind == 'swap':
            lines[i+2], lines[i+3] = lines[i+3], lines[i+2]
        else:
            for k in range(i, i+4):
                a, x, y, z = lines[k].split()
                coords = (y, z, x) if kind == 'cyclic' else (-float(y), float(x), float(z))
                lines[k] = a+' '+' '.join(map(str, coords))
        return '\n'.join(lines)+'\n'

    for kind in ('swap', 'cyclic', 'z90'):
        name = 'h2cn_'+kind
        yield name, 'rohf', variant(base['h2cn']['rohf'], kind)
        for key in ('sc', 'qd'):
            yield name, key, variant(data['h2cn'][key]['deck'], kind).replace(
                'MAGFieldStep 100.0', f'MAGFieldStep {step}.0')


def write_inputs(path, step=100):
    for name, key, deck in decks(step):
        target = path/name if key == 'rohf' else path/name/key
        target.mkdir(parents=True)
        (target/(key+'.inp')).write_text(deck)


def read_orca(path, name, key):
    """Read the correlated QDPT section, excluding the preceding CASCI and SC results."""
    source = path / name / key
    text = (source / (key+'.out')).read_text()
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'unfinished ORCA run in {source}')
    section = text.rsplit('QDPT WITH ', 1)[1]
    if section.startswith('QD-NEVPT2') != (key == 'qd'):
        raise ValueError(f'unexpected QDPT section in {source}')
    tag = key + ('.qdnevpt2' if key == 'qd' else '.nevpt2')

    def matches(pattern, body):
        return np.asarray(re.findall(pattern, body, flags=re.M), dtype=float)

    out = dict(e_corr=matches(r'Total Energy Correction\s*:\s*dE\s*=\s*(\S+)', text)[-4:],
               levels_cm=matches(r'^ STATE\s+\d+:\s+([-.\d]+)', section),
               moment_4K=np.loadtxt(source / (tag+'.mag'), usecols=-1),
               chiT=np.loadtxt(source / (tag+'.sus'), usecols=-1))
    if name == 'ch2':
        out['D_cm'] = matches(r'^D\s*=\s*([-.\d]+)\s+cm-1', section)[0]
        return out
    for symbol, label in [('S', 'g_spin'), ('L', 'g_orbital')]:
        block = section.split(f'ELECTRONIC G-MATRIX: {symbol} contribution', 1)[1]
        lines = block.split('total g-matrix:', 1)[1].strip().splitlines()
        out[label] = np.loadtxt(lines[1:4], usecols=(1, 2, 3))
    for symbol, label in [('Tot', 'A_values'), ('DIA', 'A_gauge'),
                          ('FC', 'A_contact'), ('ORB', 'A_orbital')]:
        # The following effective-Hamiltonian printout uses a different sign convention.
        rows = matches(r'^ A\('+symbol+r'\)\s+(\S+)\s+(\S+)\s+(\S+)', section)
        if rows.shape != (4, 3):
            raise ValueError(f'unexpected {symbol} hyperfine data in {source}')
        out[label] = rows[::2]
    return out


def verify(path, step=100):
    """Compare a new ORCA 7 run with the archive and test H2CN frame covariance."""
    refs = json.loads((DATA / 'cas_magnetic_orca7.json').read_text())
    for name, key, _ in decks(step):
        if key == 'rohf':
            continue
        data = read_orca(path, name, key)
        old = refs[name.split('_')[0]][key]
        err = {k: np.max(abs(data[k] - old[k])) for k in ('e_corr', 'levels_cm', 'moment_4K', 'chiT')}
        if key == 'ac0':
            from benchmarks.ac0 import _classes
            classes = _classes(path / name / key / (key+'.out'))
            err['classes'] = max(abs(x[k]-y[k]) for x, y in zip(classes, old['classes'], strict=True)
                                 for k in y)
        if name == 'ch2':
            err['D_cm'] = abs(data['D_cm'] - old['D_cm'])
        else:
            def g2(x):
                g = np.asarray(x['g_spin']) + x['g_orbital']
                return g @ g.T

            frame = {'h2cn_cyclic': np.eye(3)[[1, 2, 0]],
                     'h2cn_z90': np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])}
            u = frame.get(name, np.eye(3))
            err['ggT'] = np.max(abs(g2(data) - u @ g2(old) @ u.T))
            for k in ('A_values', 'A_gauge'):
                err[k] = np.max(abs(abs(data[k])-abs(np.asarray(old[k]))))
            if key in ('sc', 'qd'):
                print(name, key, 'chiT', data['chiT'], 'C |FC|', abs(data['A_contact'][0]),
                      'C A(ORB)', data['A_orbital'][0], 'C |A|', abs(data['A_values'][0]))
        print(name, key, ' '.join(f'{k} {v:.2g}' for k, v in err.items()))
        limits = {'e_corr': 1e-7, 'levels_cm': .03, 'ggT': 2e-5, 'D_cm': 2e-6, 'classes': 1e-7,
                  'moment_4K': 3e-6, 'chiT': .001, 'A_values': .001, 'A_gauge': .001}
        if step != 100:
            # Different numerical field derivatives. Keep these as diagnostics.
            limits['moment_4K'] = limits['chiT'] = np.inf
        if not all(v < limits[k] for k, v in err.items()):
            raise ValueError(f'ORCA archive check failed for {name}/{key}')


def coverage(backend):
    """Small exact and fitted ROHF references. One line per supported route."""
    mol = gto.M(atom='N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1', unit='B', spin=1,
                basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError('NH2 SCF failed')
    print('integrals  model         backend  s     E[0,2,4,6] (Eh)     max|transition DM|')
    for fit in (False, True):
        ref = CASReference(mf, 3, 3, {1.5: 1, .5: 2}, density_fit=fit)
        for model in MODELS:
            if backend == 'cpu' and model in _GPU_ONLY:
                continue
            if fit and model.startswith('fic-') and model != 'fic-nevpt2':
                continue
            options = {}
            if model not in ('cas', 'dcd-cas2'):
                options['backend'] = backend
            if model == 'xdw-caspt2':
                options['zeta'] = 20.
            if model not in ('cas', 'sc-nevpt2'):
                options['nfrozen'] = 1
            start = perf_counter()
            r = ref.interaction(model, **options)
            if not np.isfinite(r.energies).all() or np.ptp(r.energies.reshape(-1, 2), axis=1).max() > 1e-8:
                raise RuntimeError(f'broken Kramers pairs in {model}')
            print(f'{"df" if fit else "exact":10s} {model:13s} {options.get("backend", "cpu"):7s}'
                  f'{perf_counter()-start:6.2f}', *r.energies[::2],
                  np.max(abs(r.transition_dm)), flush=True)


def reference(name, backend='cpu'):
    """CASReference on ORCA's core and active orbitals, any virtual basis."""
    s = json.loads((DATA / 'qdpt_orca7.json').read_text())[name]
    n = s['spin']
    mol = gto.M(atom=s['atom_bohr'], unit='Bohr', basis='def2-tzvp', spin=n, verbose=0)
    w, u = np.linalg.eigh(mol.intor('int1e_ovlp'))
    half, inv = (u * w**.5) @ u.T, (u * w**-.5) @ u.T
    occ = np.array(s['orbitals'])
    q = np.linalg.qr(half @ occ, mode='complete')[0]
    mo = np.hstack([occ, inv @ q[:, occ.shape[1]:]])
    return CASReference(scf.ROHF(mol), n, n, {n/2: 1, n/2 - 1: 3}, mo_coeff=mo, backend=backend)


def compare(r, ref):
    """Largest error of each quantity."""
    out = {'energy': abs(state_errors(r, ref)).max(),
           'levels': abs(r.levels_cm - ref['levels_cm']).max(),
           'moment': max(abs(r.powder_moment(4., b) - m)
                         for b, m in zip((0., 3.5, 7.), ref['moment_4K'])),
           'chiT': max(abs(t*r.magnetic_response(t).isotropic_cm3_mol - x)
                       for t, x in zip((100., 300.), ref['chiT']))}
    if 'D_cm' in ref:
        out['D'] = abs(r.zfs().D_cm - ref['D_cm'])
        return out
    k = kramers_tensors(r, atoms=[0, 1])
    g = np.array(ref['g_spin']) + ref['g_orbital']
    out['ggT'] = abs(k.g.matrix @ k.g.matrix.T - g @ g.T).max()
    out['A'] = max(abs(np.sort(abs(k.hyperfine[a].values)) - np.sort(
        abs(np.array(ref['A_values'][a]) - ref['A_gauge'][a]))).max() for a in (0, 1))
    return out


def mixed_basis(r, cas):
    """Diagnostic only. Apply a trial phase to one doublet, omit the state rotation."""
    sign = np.array([-1 if root == 1 else 1 for root, _, _ in r.labels])
    return replace(r, states=cas.states, transition_dm=cas.transition_dm,
                   vectors=sign[:, None] * r.vectors)


def original_basis(r, cas):
    """Back-transform the SO eigenvectors to evaluate operators in the CASCI roots."""
    vectors = np.empty_like(r.vectors)
    for s, u in r.metadata['rotation'].items():
        for m in np.arange(-s, s+1):
            k = [i for i, (_, t, n) in enumerate(r.labels) if (t, n) == (s, m)]
            vectors[k] = u @ r.vectors[k]
    return replace(cas, vectors=vectors)


def qd_checks(r, cas):
    """Compare HFC operators in two consistent bases and two mixed-basis controls."""
    print('QD-NEVPT2 chiT', [t * r.magnetic_response(t).isotropic_cm3_mol for t in (100., 300.)])
    print('doublet rotation', r.metadata['rotation'][.5])
    tensors = {}
    for label, trial in [('rotated', r), ('original', original_basis(r, cas)),
                         ('omitted U', replace(cas, vectors=r.vectors)),
                         ('omitted U, phase', mixed_basis(r, cas))]:
        tensors[label] = h = kramers_tensors(trial, atoms=[0, 1]).hyperfine
        for i in h:
            fc = np.linalg.svd(h[i].parts['contact'], compute_uv=False)
            print(f'{label:18s} {"CN"[i]} |A|', np.abs(h[i].values), '|FC|', fc)
    diff = max(abs(x.matrix - tensors['original'][i].matrix).max()
               for i, x in tensors['rotated'].items())
    print(f'max|A(rotated) - A(original)| = {diff:.3g} MHz')


def state_errors(r, reference):
    """Signed residual per spin-free root before spin-orbit coupling, Eh."""
    e = np.array([st.energy for st in r.states]) + r.shifts
    s = json.loads((DATA / 'qdpt_orca7.json').read_text())
    s = s['ch2' if 'D_cm' in reference else 'h2cn']['energies']
    return e - s - reference['e_corr']


def main(backend='cpu'):
    data = json.loads((DATA / 'cas_magnetic_orca7.json').read_text())
    for name, refs in data.items():
        cas = reference(name, backend)
        for key, ref in refs.items():
            model, options = MODEL[key]
            if backend == 'cpu' and model in _GPU_ONLY:
                continue
            r = cas.interaction(model, **options)
            err = compare(r, ref)
            if key == 'ac0':
                print('AC0 root errors (Eh)', state_errors(r, ref))
            elif key == 'sc':
                plain = cas.interaction('sc-nevpt2')
                print('SC without cutoff, root errors (Eh)', state_errors(plain, ref))
            if key == 'qd' and 'A' in err:
                err['A, mixed basis'] = compare(mixed_basis(r, cas.cas), ref)['A']
                qd_checks(r, cas.cas)
            print(f'{name:5s} {model:11s}', '  '.join(f'{k} {v:.1e}' for k, v in err.items()),
                  flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend', nargs='?', default='cpu', choices=['cpu', 'gpu'])
    parser.add_argument('--field-step', type=int, choices=(100, 1000, 10000), default=100)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--inputs', type=Path)
    action.add_argument('--verify', type=Path)
    action.add_argument('--coverage', action='store_true')
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs, args.field_step)
    elif args.verify:
        verify(args.verify, args.field_step)
    elif args.coverage:
        coverage(args.backend)
    else:
        main(args.backend)
