"""Uncontracted MRCI, coupled-pair models, DDCI, SORCI, MRMP2 and SOC against
ORCA 7.0.0.

    python benchmarks/mrci.py                   # compare with the data
    python benchmarks/mrci.py --inputs DIR      # write the ORCA inputs
    python benchmarks/mrci.py --extract DIR     # collect */calc.out

Run ``orca calc.inp > calc.out`` in each directory in between.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

DATA = Path(__file__).with_name('data') / 'mrci_orca7.json'
BASIS = 'cc-pVDZ'
# spin of the orbitals, frozen, active space, CASSCF, geometry in angstrom
MOLECULES = {
    'ch2': (0, 1, 2, 2, False, 'C 0 0 0; H 0 .9 .6; H .05 -.88 .62'),
    'nh2': (1, 1, 6, 7, True, 'N 0 0 0; H 0 .8 .63; H 0 -.82 .6'),
    'n2': (0, 2, 6, 6, True, 'N 0 0 0; N 0 0 1.6'),
    'h2o': (0, 1, 1, 2, False, 'O 0 0 0; H .1 .76 .6; H 0 -.8 .55'),
}
ROOTS = {'ch2': {0: 2, 1: 1}, 'nh2': {.5: 1}, 'n2': {0: 1, 1: 1},
         'h2o': {0: 1}}
CI = {'mrci': 'MRCI', 'ddci1': 'MRDDCI1', 'ddci2': 'MRDDCI2', 'ddci3': 'MRDDCI3',
      'mracpf': 'MRACPF', 'mracpf2': 'MRACPF2', 'mraqcc': 'MRAQCC', 'mrcepa(0)': 'MRCEPA_0',
      'mrcepa(r)': 'MRCEPA_R'}
# h0, g3, shift
PT = {'mp2': ('projected', False, 0), 'mp2_g3': ('projected', True, 0),
      'mp2_g3_shift': ('projected', True, .3), 'mp2_diag': ('Diagonal', False, 0)}
# tsel, tpre, tnat, MP2 energy of the core pairs
SORCI = {'sorci_none': (0, 0, 0, False), 'sorci_tnat': (0, 1e-2, 1e-4, False),
         'sorci_pairs': (0, 1e-2, 1e-4, True), 'sorci': (1e-5, 1e-2, 1e-4, False)}
# incomplete reference lists: configurations of the active orbitals outside of the list
LIST = [[2, 0], [1, 1]]
COLUMNS = 'none', 'davidson1', 'davidson2', 'siegbahn', 'pople'


def cases():
    for m in CI:
        yield 'ch2', m
    for m in PT:
        yield 'ch2', m
    for t in ('1e-4', '1e-5', '1e-6'):
        yield 'ch2', 'tsel='+t
    yield 'ch2', 'soc'
    for m in ('mracpf', 'mracpf2', 'mraqcc', 'mrcepa(0)', 'mrcepa(r)'):
        yield 'ch2', 'list='+m
    for m in SORCI:
        yield 'ch2', m
    for m in ('mracpf2', 'mrcepa(r)', 'sorci_tnat', 'sorci'):
        yield 'nh2', m
    yield 'h2o', 're'
    for mol in ('nh2', 'n2'):
        for m in ('mrci', 'mracpf', 'mp2_g3', 'tpre=1e-2'):
            yield mol, m


def folder(mol, name):
    return re.sub('[()=]', '', f'{mol}_{name}')


def write_inputs(root):
    for mol, name in cases():
        spin, frozen, ncas, ne, cas, atoms = MOLECULES[mol]
        path = root / folder(mol, name)
        path.mkdir(parents=True)
        if name == 're':                # Partitioning RE of the MRCI module aborts
            (path / 'calc.inp').write_text('\n'.join([
                f'! RHF {BASIS} CEPA/0 ExtremeSCF Conv NoUseSym FrozenCore',
                '%scf Thresh 1e-14 TCut 1e-15 TolG 1e-9 end',
                '%mdci STol 1e-10 MaxIter 100 TCutInt 0 UseQROs false Singles false end',
                '* xyz 0 1', *atoms.split('; '), '*', '']))
            continue
        method, listed = name.removeprefix('list='), name.startswith('list=')
        tsel, tpre, tnat, pairs = SORCI.get(name, (0, 0, 0, False))
        block = ['CIType '+CI.get(method, 'MRMP2' if name in PT else
                                  'SORCI' if name in SORCI else 'MRCI')]
        block += ['tsel '+(name[5:] if name.startswith('tsel') else str(tsel)),
                  'tpre '+(name[5:] if name.startswith('tpre') else str(tpre)),
                  'EUnselOpt '+('2' if name.startswith('tsel') or tsel else '0')]
        if name in SORCI:
            block += [f'tnat {tnat}', 'Densities 5,5', f'DoDDCIMP2 {pairs}'.lower()]
        if name in PT:
            h0, g3, shift = PT[name]
            block += ['H0Opt '+h0, 'Fopt '+('G3' if g3 else 'Standard')]
            block += [f'MRPT_shift {shift}'] if shift else []
        exc = name if name.startswith('ddci') else 'cisd'
        refs = f'cas({ne},{ncas})' if not listed else '{2 0} {1 1}'
        block += [f'newblock {int(2*s+1)} * nroots {1 if listed else k} excitations {exc} '
                  f'refs {refs} end end' for s, k in ROOTS[mol].items() if not (listed and s)]
        block += ['soc dosoc true PrintLevel 3 end'] if name == 'soc' else []
        lines = [f'! {"RHF" if spin == 0 else "ROHF"} {BASIS} ExtremeSCF Conv NoUseSym FrozenCore'
                 + (' NoRI' if name == 'soc' else ''),
                 '%maxcore 6000', '%scf Thresh 1e-14 TCut 1e-15 TolG 1e-9 end']
        if name == 'soc':
            lines.append('%rel SOCType 3 SOCFlags 1,4,3,0 SOCMaxCenter 4 end')
        if cas:
            lines.append(f'%casscf nel {ne} norb {ncas} mult {spin+1} nroots 1 '
                         'ETol 1e-11 GTol 1e-7 end')
        # tight thresholds: the solver of ORCA stops early with the default ones
        tol = ['ETol 1e-9', 'RTol 1e-8'] if mol == 'n2' else ['ETol 1e-15', 'RTol 1e-17']
        lines += ['%mrci', *block, 'IntMode FullTrafo', 'AllSingles true', 'MaxIter 200',
                  *tol, 'end', f'* xyz 0 {spin+1}', *atoms.split('; '),
                  '*', '']
        (path / 'calc.inp').write_text('\n'.join(lines))


def extract(root):
    rows = []
    num = r'(-?[\d.]+)'
    for mol, name in cases():
        text = (root / folder(mol, name) / 'calc.out').read_text()
        if 'Program Version 7.0.0' not in text or 'TERMINATED NORMALLY' not in text:
            raise ValueError(f'{mol} {name}: no complete ORCA 7.0.0 output')
        row = {'molecule': mol, 'method': name}
        if name == 're':
            row['energy'] = [float(re.search(r'E\(TOT\) +\.\.\. +'+num, text)[1])]
            rows.append(row)
            continue
        table = re.findall(r'^ *\d+ +0\.\d+ +'+' +'.join([num]*8)+r'$', text, re.M)
        final = [re.findall(r'STATE +\d+: +Energy= +'+num, part.split('TRANSITION ENERGIES')[0])
                 for part in text.split('MR-PT SELECTION')[1:]]
        k = [r for r in ROOTS[mol].values()]
        if name.startswith('list='):
            k = [1]
        if name in SORCI:                       # two steps, each with all spins
            n = len(k)
            row['first'] = [float(e) for part, r in zip(final, k) for e in part[:r]]
            final, table = final[n:], None
            occ = re.findall(r'^N\[ *\d+\] = +'+num, text, re.M)
            row['occupations'] = [float(x) for x in occ]
            dip = re.findall(r'State +: +(\d+)\s+Multiplicity +: +(\d+).*?Total Dipole Moment'
                             r' +: +'+' +'.join([num]*3), text, re.S)
            dip = {(int(m), int(r)): [float(x) for x in d] for r, m, *d in dip}
            row['dipole'] = [dip[int(2*s+1), r] for s, m in ROOTS[mol].items() for r in range(m)]
        row['energy'] = [float(e) for part, r in zip(final, k) for e in part[:r]]
        if table:
            row['correlation'] = [float(t[2]) for t in table]
            row['corrections'] = [[float(x) for x in t[3:]] for t in table]
        if name == 'mp2_diag':
            row['energy'] = [float(e) for part in re.findall(
                r'E\(2\)unsel\n-+\n(.*?)\n\n', text, re.S)
                for e in re.findall(r'^ +\d+ +'+num, part, re.M)]
        if name.startswith('tsel'):
            row['unselected'] = [float(e) for e in re.findall(r'E\(unsel\)= +'+num, text)]
            row['configurations'] = [int(n) for n in re.findall(
                r'Number of selected configurations +: +(\d+)', text)]
        if name in SORCI:
            row['configurations'] = [int(n) for n in re.findall(
                r'Number of selected configurations +: +(\d+)', text)]
        row['csfs'] = [int(n) for n in re.findall(
            r'Total number of generated CSFs +: +(\d+)', text)]
        if name == 'soc':
            part = text.split('Lowest eigenvalue of the SOC matrix')[1]
            row['levels_cm'] = [float(x) for x in re.findall(
                r'^ *\d+: +'+num, part, re.M)][:5]
            row['elements_cm'] = [[float(x) for x in t] for t in re.findall(
                r'^ +0 +\d+ +0\.0 +0\.0 +1 +0 +1\.0 +-?\d\.0 +'+num+' +'+num, text, re.M)]
        rows.append(row)
    text = json.dumps(dict(program='ORCA 7.0.0', basis=BASIS, unit='hartree', rows=rows))
    DATA.write_text(text.replace(' {"molecule"', '\n{"molecule"')+'\n')


def orbitals(mol):
    from pyscf import gto, mcscf, scf
    spin, _, ncas, ne, cas, atoms = MOLECULES[mol]
    m = gto.M(atom=atoms, basis=BASIS, spin=spin, verbose=0)
    mf = (scf.ROHF if spin else scf.RHF)(m).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    if not cas:
        return mf
    mc = mcscf.CASSCF(mf, ncas, ne)
    mc.fix_spin_(ss=spin/2*(spin/2+1))
    mc.fcisolver.conv_tol = 1e-13
    mc.natorb = True            # Tpre depends on the active orbitals
    mc.run(conv_tol=1e-11, conv_tol_grad=1e-6, max_cycle_macro=200)
    if mol == 'n2':
        # x and y partners of the pi pairs, which are arbitrary otherwise
        rr = m.intor('int1e_rr', comp=9)
        occ = mc.mo_occ
        for a in range(mc.ncore, mc.ncore+ncas-1):
            if abs(occ[a]-occ[a+1]) < 1e-5:
                c = mc.mo_coeff[:, a:a+2]
                mc.mo_coeff[:, a:a+2] = c @ np.linalg.eigh(c.T @ (rr[0]-rr[4]) @ c)[1]
    return mc


def compute(ref, mol, name, **kwargs):
    from electrolites import mrci
    _, frozen, ncas, ne, *_ = MOLECULES[mol]
    args = (ref, ncas, ne, ROOTS[mol])
    if name in PT:
        h0, g3, shift = PT[name]
        return mrci.mrpt2(*args, frozen=frozen, h0=h0.lower(), g3=g3, shift=shift, **kwargs)
    if name == 're':
        return mrci.mrpt2(*args, frozen=frozen, h0='re', **kwargs)
    if name in SORCI:
        tsel, tpre, tnat, pairs = SORCI[name]
        return mrci.sorci(*args, frozen=frozen, tsel=tsel, tpre=tpre, tnat=tnat,
                          ddci_mp2=pairs, conv_tol=1e-8, **kwargs)
    opt = dict(kwargs)
    if name.startswith('list='):
        args = (*args[:3], {0: 1})
        opt.update(method=name[5:], reference='relaxed', refs=LIST)
    elif name in CI and name.startswith('mr'):
        opt.update(method=name, reference='relaxed')
    elif name in CI:
        opt.update(excitations=name)
    elif '=' in name:
        key, value = name.split('=')
        opt[key] = float(value)
    return mrci.kernel(*args, frozen=frozen, conv_tol=1e-8, **opt)


def compare():
    from pyscf.data import nist
    from electrolites import mrci
    refs = {}
    for row in json.loads(DATA.read_text())['rows']:
        mol, name = row['molecule'], row['method']
        if mol not in refs:
            refs[mol] = orbitals(mol)
        r = compute(refs[mol], mol, name)
        if name == 'soc':
            # ORCA takes the density of the lowest state for the mean field
            low = min(r.states, key=lambda s: s.e_tot)
            soc = mrci.state_interaction(r.states, density=low.rdm1_ao(),
                                         correction=('davidson1', 'relaxed'))
            print(f'{mol} soc levels/cm-1', soc.levels_cm.round(3), row['levels_cm'])
            z = abs(soc.soc[:2, 2:]*nist.HARTREE2WAVENUMBER).ravel()
            print('    |elements|/cm-1', z.round(3),
                  abs(np.array(row['elements_cm']) @ [1, 1j]).round(3), flush=True)
            continue
        if 'corrections' in row and 'tsel' not in name:
            d = [abs(np.array([s.energy-s.e_relaxed for s in r.states])
                     + row['correlation']).max()]
            total = np.array(row['energy']) - np.array(row['corrections'])[:, 1]
            for k, kind in enumerate(COLUMNS):
                mine = r.e_tot if not k else r.corrected(kind, 'relaxed')
                d.append(abs(mine-total-np.array(row['corrections'])[:, k]).max())
        elif 'tsel' in name:
            mine = r.corrected('davidson1', 'relaxed')
            d = [abs(mine-row['energy']).max()]
        else:
            d = [abs(r.e_tot-row['energy']).max()]
        if name in SORCI:
            first, nf = r.details['first'], r.details['first'].details['frozen']
            d += [abs(first.corrected('davidson1', 'relaxed')-row['first']).max(),
                  abs(r.details['occupations'][nf:]-row['occupations']).max(),
                  abs(np.array([s.dipole() for s in r.states])-row['dipole']).max()]
            print('  selected', [v['configurations'][1] for q in (first, r)
                                 for v in q.details.values() if isinstance(v, dict)
                                 and 'configurations' in v], row['configurations'])
        print(f'{mol:4s}{name:13s}', ' '.join(f'{x:.9f}' for x in r.e_tot),
              ' |diff|', ' '.join(f'{x:.1e}' for x in d),
              *([[s.e_unselected for s in r.states], row['unselected'],
                 [v['configurations'][1] for v in r.details.values()
                  if isinstance(v, dict)], row['configurations']] if 'tsel' in name else []),
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        extract(args.extract)
    else:
        compare()
