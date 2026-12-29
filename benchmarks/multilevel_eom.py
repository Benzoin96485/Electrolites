"""Multilevel RI IP and EA calculations on H2O···H2O and H2O···OH."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pyscf
from pyscf import gto, lib, scf

from electrolites import local_eom
from electrolites import multilevel_eom
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO


GEOMETRY = """O 0 0 0
H 0 0 .96
H .93 0 -.24
O 0 0 2.9
H .8 .4 3.3
H -.8 .4 3.3"""
BASIS = 'def2-svp'
AUX = 'def2-svp-ri'
DATA = Path(__file__).parent / 'data' / 'multilevel_eom.json'


def _ground(mf, open_shell, levels, c_lmo, **options):
    cls = CPUUDLPNO if open_shell else CPUDLPNO
    d = cls(mf, fragments=[[0, 1, 2], list(range(3, mf.mol.natm))], pair_levels=levels,
            c_lmo=c_lmo, auxbasis=AUX, pno='normal', triples=None,
            E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, **options,
            **({'reference': 'qro'} if open_shell else {}))
    d.kernel()
    return d


def _record(model, problem, space, standard):
    roots = problem.solve_local(space, 4, max_cycle=200, max_space=60, tol=1e-7,
                                method='davidson', check_full=True)
    match = local_eom.track(standard, roots) if standard is not None else None
    row = dict(dim=space.size, doubles=model.dimensions(space).tolist(),
               energy=roots.energies.round(10).tolist(),
               first_fragment=model.character(roots)[:, 0].round(7).tolist(),
               projected=float(roots.projected_residual.max()),
               full=roots.full_residual.round(8).tolist())
    if match is not None:
        row.update(order=match.order.tolist(), score=match.scores.round(6).tolist(),
                   accepted=match.accepted.tolist())
    return roots, row


def _spaces(model, sector, spin):
    yield 'ground', model.local_space(sector, spin=spin)
    pno = model.pno_cutoffs
    if sector == 'EA':
        # Normal 1e-12 and its per-level scaled analogs.
        cuts = {i: pno[i, i]*1e-12/3.33e-7 for i in range(2) if not model.hf[i, i]}
    else:
        cuts = {(i, j): pno[i, j] for i in range(2) for j in range(i, 2)
                if not model.hf[i, j]}
    yield 'mp2', model.local_space(sector, spin=spin, cutoffs=cuts)


def run(open_shell, output):
    atom = GEOMETRY.rsplit('\n', 1)[0] if open_shell else GEOMETRY
    mol = gto.M(atom=atom, basis=BASIS, spin=int(open_shell), verbose=0)
    mf = (scf.UHF if open_shell else scf.RHF)(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    active, env = (1, 0) if open_shell else (0, 1)
    levels = {'normal': {},
              'loose': {(0, 1): 'loose', (env, env): 'loose'},
              'tight': {(active, active): 'tight', (env, env): 'loose'},
              'hf': {(0, 1): 'loose'}}
    if not open_shell:
        tightpair = {'pno': 'loose', 'T_CUT_PAIRS': 1e-5}
        levels.update(tightpair={(0, 1): tightpair, (1, 1): tightpair},
                      diagonal=levels['loose'], hf_default={}, hf_contacts={})
    levels.update(loose_other={(0, 1): 'loose', (active, active): 'loose'},
                  hf_other=levels['hf'])
    output = Path(output)
    reference, data = {}, {}
    c_lmo = None
    for name, rules in levels.items():
        print('Reference', name, flush=True)
        options = dict(T_CUT_PNO_DIAG_SCALE=1e-12/3.33e-7) if name == 'diagonal' else {}
        d = _ground(mf, open_shell, rules, c_lmo, **options)
        if c_lmo is None:
            c_lmo = d.orb.C_lmo
        hf = [(env, env)] if name.startswith('hf') else []
        if name == 'hf_contacts':
            hf.append((0, 1))
        if name == 'hf_other':
            hf = [(active, active)]
        m = multilevel_eom.from_dlpno(d, hf_pairs=hf)
        print('LMOs', m.lmo_fragments, 'CCSD', m.reference.e_reference, flush=True)
        results = {}
        data[name] = dict(labels=m.lmo_fragments.tolist(),
                          strong=int(np.triu(m.reference.strong).sum()),
                          e_reference=m.reference.e_reference,
                          diagnostics=asdict(m.diagnostics) if hf else None,
                          results=results)
        if name == 'normal':
            data[name]['koopmans'] = {}
        for sector in (('IP',) if open_shell else ('IP', 'EA')):
            w = m.problem(sector)
            for spin in (('alpha', 'beta') if open_shell else (None,)):
                if name == 'normal':
                    label = sector if spin is None else sector+'_'+spin
                    guess = multilevel_eom.koopmans(
                        mf, sector, [[0, 1, 2], list(range(3, mol.natm))], spin=spin)
                    data[name]['koopmans'][label] = dict(
                        indices=guess.indices[:4].tolist(),
                        estimates=guess.energies[:4].round(10).tolist(),
                        first_fragment=guess.populations[:4, 0].round(7).tolist())
                for mode, space in _spaces(m, sector, spin):
                    label = '_'.join(k for k in (sector, spin, mode) if k is not None)
                    print(name, label, space.size, flush=True)
                    roots, row = _record(m, w, space, reference.get(label))
                    print(row['energy'], row.get('score'), flush=True)
                    if name == 'normal':
                        reference[label] = roots
                    results[label] = row
                    output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    return data


def refine():
    """Target the fragment with the largest residual on the RHF dimer."""
    mol = gto.M(atom=GEOMETRY, basis=BASIS, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    d = _ground(mf, False, {(0, 1): 'loose', (1, 1): 'loose'}, None)
    m = multilevel_eom.from_dlpno(d)
    data = _metadata()
    for sector in ('IP', 'EA'):
        problem = m.problem(sector)
        full = m.local_space(sector, cutoff=0.)
        target, entry = _record(m, problem, full, None)
        data[sector] = {'full': entry}
        space = m.local_space(sector)
        for step in range(6):
            roots, row = _record(m, problem, space, target)
            report = m.residuals(problem, roots)
            if not np.allclose(report.full, roots.full_residual, rtol=0., atol=2e-12):
                raise RuntimeError('fragment norms do not add up to the full residual')
            i, j = map(int, np.unravel_index(report.peak.argmax(), report.peak.shape))
            key = (i, j) if sector == 'IP' else i
            delta = (roots.energies[row['order']]-target.energies).round(10)
            row.update(peak=report.peak.round(8).tolist(), largest=key, delta=delta.tolist())
            print(sector, step, space.size, key, report.full.max(), abs(delta).max(), flush=True)
            data[sector][str(step)] = row
            if step+1 < 6:
                space = m.enlarge(problem, roots, labels=[key], add=2)
    return data


def dense_ip():
    """Test the two sensitive IP assignments with additional dense roots."""
    data = _metadata()
    for open_shell in (False, True):
        atom = GEOMETRY.rsplit('\n', 1)[0] if open_shell else GEOMETRY
        mol = gto.M(atom=atom, basis=BASIS, spin=int(open_shell), verbose=0)
        mf = (scf.UHF if open_shell else scf.RHF)(mol).run(conv_tol=1e-12)
        d = _ground(mf, open_shell, {}, None)
        normal = multilevel_eom.from_dlpno(d)
        restricted = _ground(mf, open_shell, {(0, 1): 'loose'}, d.orb.C_lmo)
        hf = multilevel_eom.from_dlpno(restricted, hf_pairs=[(1, 1)])
        for spin in (('alpha', 'beta') if open_shell else (None,)):
            label = spin or 'rhf'
            print('Dense IP', label, flush=True)
            a = normal.local_space('IP', spin=spin)
            b = hf.local_space('IP', spin=spin)
            reference = normal.problem('IP').solve_local(a, 4, method='dense')
            problem = hf.problem('IP')
            direct = problem.solve_local(b, 8, method='dense')
            iterative = problem.solve_local(b, 4, method='davidson', tol=1e-7,
                                            max_cycle=200, max_space=60)
            match = local_eom.track(reference, direct)
            row = dict(normal=reference.energies.round(10).tolist(),
                       energy=direct.energies.round(10).tolist(),
                       davidson=iterative.energies.round(10).tolist(),
                       first_fragment=hf.character(direct)[:, 0].round(7).tolist(),
                       projected=float(direct.projected_residual.max()),
                       order=match.order.tolist(), score=match.scores.round(6).tolist(),
                       accepted=match.accepted.tolist())
            print(row, flush=True)
            data[label] = row
    return data


def inputs():
    """ORCA 7 single-process controls. Each case has a fresh directory."""
    n = 'NormalPNOFragInter {1 1}'
    loose = 'LoosePNOFragInter {1 2}'
    a = 'LoosePNOFragInter {1 1}'
    h = 'HFFragInter {2 2}'
    alias = 'HFFragmentInteraction {2 2}'
    for sec in ('IP', 'EA'):
        for label, commands in {
            'normal': [],
            'uniform': [n+' {1 2} {2 2}'],
            'loose': [n, loose+' {2 2}'],
            'loose_other': ['NormalPNOFragInter {2 2}', loose+' {1 1}'],
            'hf_other': ['NormalPNOFragInter {2 2}', loose, 'HFFragInter {1 1}'],
            'tight': ['TightPNOFragInter {1 1}', 'NormalPNOFragInter {1 2}',
                      'LoosePNOFragInter {2 2}'],
            'tightpair': ['LoosePNOTightPairFragInter {1 2} {2 2}'],
            'hf': [n, loose, h],
            'hf_loose2': [n, loose, alias],
            'mp2': [n, loose, 'MP2FragInter {2 2}'],
            'hf_default': [n, h],
            'hf_loose1': [a, h],
            'hf_contacts': ['HFFragInter {1 2} {2 2}'],
            'duplicate': [n, a, alias],
            'duplicate_reverse': [a, n, h],
            'singles': [n, loose+' {2 2}']
        }.items():
            if (sec == 'EA') != (label == 'singles'):
                commands.append('TCutPNOSingles 1e-12')
            yield sec+'_'+label, _input(sec, False, commands)
    for spin in ('alpha', 'beta'):
        for label, commands in {
            'normal': [],
            'uniform': ['NormalPNOFragInter {2 2} {1 2} {1 1}'],
            'loose': ['NormalPNOFragInter {2 2}', loose+' {1 1}'],
            'loose_other': [n, loose+' {2 2}'],
            'hf_other': [n, loose, h],
            'hf': ['NormalPNOFragInter {2 2}', loose, 'HFFragInter {1 1}'],
            'tight': ['TightPNOFragInter {2 2}', 'NormalPNOFragInter {1 2}', a]
        }.items():
            commands.extend(['Do'+spin.title()+' true', 'DoDyson false'])
            yield 'IP_'+spin+'_'+label, _input('IP', True, commands)


def _input(sec, uhf, commands):
    atoms = GEOMETRY.splitlines()[:5 if uhf else 6]
    atom = '\n'.join(f'{s[0]}({1 + int(i >= 3)}){s[1:]}' for i, s in enumerate(atoms))
    body = '\n  '.join(commands)
    return f"""! {"UHF " if uhf else ""}{sec}-EOM-DLPNO-CCSD NormalPNO def2-SVP def2-SVP/C TightSCF NoRI NoAutoStart
%maxcore 3200
%mdci
  NRoots 3
  DTol 1e-7
  MaxIter 200
  {body}
end
* xyz 0 {1 + int(uhf)}
{atom}
*
"""


def _parse(folder, inp):
    if (folder/'test.inp').read_text() != inp:
        raise ValueError(f'input mismatch in {folder}')
    z = (folder/'test.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in z or 'Program Version 7.0.0' not in z:
        raise ValueError(f'expected ORCA 7.0.0 normal termination in {folder}')

    def number(pattern):
        return float(re.findall(pattern+r'\s+\.\.\.\s+([-\d.]+)', z)[-1])

    roots = re.findall(r'IROOT=\s*(\d+):\s*([-\d.]+) au', z)
    if [i for i, w in roots] != ['1', '2', '3']:
        raise RuntimeError(f'expected three roots in {folder}')
    cuts = {}
    if 'Pairs will be selected according to these' in z:
        table = z.split('intra(inter)fragment cutoffs')[-1].split('\n\n')[0]
        fields = re.split(r'\n  (\d+ <-> \d+)\s*\n', table)
        for name, text in zip(fields[1::2], fields[2::2]):
            if 'neglected for CCSD' in text:
                cuts[name] = 'HF'
            else:
                row = [float(re.search(k+r'\s*=\s*([\d.e+-]+)', text)[1])
                       for k in ('TCutPairs', 'TCutPNO', 'TCutPNOSingles')]
                if 'treated at MP2 level' in text:
                    row.append('MP2')
                cuts[name] = row
        if set(cuts) != {'1 <-> 1', '1 <-> 2', '2 <-> 2'}:
            raise RuntimeError(f'incomplete threshold table in {folder}')
    return dict(energy=[float(w) for i, w in roots],
                e_scf=number(r'E\(0\)'),
                strong=number(r'E\(CORR\)\(strong-pairs\)'),
                corrected=number(r'E\(CORR\)\(corrected\)'),
                pairs=int(number('Number of (?:unrestricted )?pairs included')),
                amplitudes=int(number('Number of PNO amplitudes to be optimized')),
                cutoffs=cuts)


def controls(binary, scratch, collect):
    if binary:
        binary = Path(binary).resolve(strict=True)
        root = Path(tempfile.mkdtemp(prefix='multilevel-', dir=scratch))
        print('ORCA working directory', root, flush=True)
        for label, inp in inputs():
            print(label, flush=True)
            folder = root/label
            folder.mkdir()
            (folder/'test.inp').write_text(inp)
            with (folder/'test.out').open('w') as fd:
                subprocess.run([binary, 'test.inp'], cwd=folder, stdout=fd,
                               stderr=subprocess.STDOUT, check=True)
        collect = [root]
    rows = {}
    for label, inp in inputs():
        candidates = [Path(p)/label for p in collect if (Path(p)/label).is_dir()]
        if len(candidates) != 1:
            raise RuntimeError(f'expected exactly one folder for {label}')
        rows[label] = _parse(candidates[0], inp)
    return rows


def _archive(data):
    """Render one line per numerical record for compact diffs."""
    def encode(obj, depth):
        if isinstance(obj, dict) and any(isinstance(y, dict) for y in obj.values()) \
                and 'energy' not in obj:
            items = [('  '*(depth+1)+json.dumps(key)+': '+encode(row, depth+1))
                     for key, row in obj.items()]
            return '{\n'+',\n'.join(items)+'\n'+'  '*depth+'}'
        return json.dumps(obj, allow_nan=False)
    return encode(data, 0)+'\n'


def _metadata():
    return dict(atom=GEOMETRY, basis=BASIS, auxiliary=AUX, pyscf=pyscf.__version__,
                numpy=np.__version__, threads=lib.num_threads())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--refine-only', action='store_true',
                       help='run the selective domain extension benchmark')
    group.add_argument('--dense-ip', action='store_true',
                       help='check sensitive assignments with eight dense IP roots')
    group.add_argument('--orca', type=Path, help='absolute path to ORCA 7.0.0')
    group.add_argument('--collect', nargs='+', type=Path,
                       help='collect existing unmodified ORCA controls')
    p.add_argument('--scratch', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.refine_only or args.dense_ip:
        args.out.write_text(_archive(refine() if args.refine_only else dense_ip()))
        return
    data = _metadata()
    for spin, label in enumerate(('rhf', 'qro')):
        data[label] = run(bool(spin), args.out.with_suffix('.'+label+'.json'))
    if args.orca or args.collect:
        data['orca7'] = controls(args.orca, args.scratch, args.collect)
    args.out.write_text(_archive(data))


if __name__ == '__main__':
    main()
