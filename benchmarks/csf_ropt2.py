"""Replay the ORCA 7.0.0 CSF-ROPT2 comparison. See docs/M5_CSF_ROPT2.md.

    python -m benchmarks.csf_ropt2
    python -m benchmarks.csf_ropt2 --gpu
    python -m benchmarks.csf_ropt2 --write-inputs DIR
    python -m benchmarks.csf_ropt2 --seed DIR
    python -m benchmarks.csf_ropt2 --collect DIR --output data.json
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import fci, gto, mcscf, scf
from scipy.linalg import null_space

from benchmarks.csf_rohf import complete
from benchmarks.ormas import BOHR, orbitals
from electrolites import csf_rohf, csf_ropt2

DATA = Path(__file__).with_name('data')/'csf_ropt2_orca7.json'
CLASSES = ('Vijab', 'Viab', 'Vab', 'Vija', 'Vij', 'Via', 'Va', 'Vi')
AMBIGUOUS = ('hcn_thr40', 'hcn_thr45')


def parse(deck):
    header, *rows = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    xyz = [(x.split()[0], [float(y)/BOHR for y in x.split()[1:]]) for x in rows[:rows.index('*')]]
    match = re.search(r'ROHF_Ref\s*{([^}]+)}', deck)
    csf = ('+'*(mult-1) if not match else
           ''.join('+' if x == '1' else '-' for x in match[1].split()))
    if csf.count('+')-csf.count('-') != mult-1:
        raise ValueError('inconsistent CSF multiplicity')
    mol = gto.M(atom=xyz, unit='Bohr', spin=len(csf), charge=charge, basis='def2-svp', verbose=0)
    match = re.search(r'CISDThresh ([0-9.]+)', deck)
    opts = dict(nfrozen=0 if 'NoFrozenCore' in deck else int((mol.atom_charges() > 2).sum()),
                auxbasis='def2-svp-ri' if 'RI true' in deck else None,
                cisd_density='CISDdens true' in deck,
                cisd_thresh=.9 if not match else float(match[1]))
    return mol, csf, opts


def collect(folder):
    """Read only normally terminated energies. Retain H3 failures separately."""
    occupied, cases = {}, {}
    for inp in sorted(folder.glob('*/calc.inp')):
        name = inp.parent.name
        model = name.split('_')[0]
        deck = inp.read_text()
        text = inp.with_suffix('.out').read_text()
        if 'CSF-ROPT2' not in deck or 'def2-SVP' not in deck or '7.0.0' not in text:
            raise ValueError(f'unexpected deck or program version for {name}')
        if 'ORCA TERMINATED NORMALLY' not in text:
            if not (model == 'h3' and 'TMatrix::CopyBlock: Invalid subblock' in text
                    and 'ORCA finished by error termination in MP2' in text):
                raise ValueError(f'ORCA failed for {name}')
            cases[name] = dict(deck=deck, failure='orca_mp2 TMatrix::CopyBlock, 0 columns')
            continue
        mol, csf, _ = parse(deck)
        data = json.loads(inp.with_suffix('.json').read_text())
        c = orbitals(mol, data)
        occ = c[:, :(mol.nelectron+len(csf))//2].T
        old = occupied.setdefault(model, np.round(occ, 12).tolist())
        if abs(occ-np.array(old)).max() > 1.e-9:
            raise ValueError(f'expected the same occupied orbitals for all {model} cases')

        def value(tag):
            return float(re.findall(tag+r'\s+(-?[0-9.]+)', text)[-1])

        e = {k: value(rf'PT Class {k}:\s*dE =') for k in CLASSES}
        method = 'CEPA' if 'DoCEPA true' in deck else 'CISD'
        internal = value(method+' correction:') if '-' in csf else 0.
        e_ref = value('SCF Energy:')
        e_tot = value('FINAL SINGLE POINT ENERGY')
        if abs(e_ref+sum(e.values())+internal-e_tot) > 1.e-9:
            raise ValueError(f'inconsistent class sum for {name}')
        cases[name] = dict(deck=deck, e_ref=e_ref, e_class=e, e_internal=internal, e_tot=e_tot,
                           fallback='No CISD state meets the criteria' in text)
    if not cases:
        raise ValueError('no calc.inp files')
    return dict(program='ORCA 7.0.0', occupied=occupied, cases=cases)


def write_seed(folder, data):
    """Use the ORCA N2 basis and the archived localized occupied space."""
    source = folder/'n2bare_default'/'calc.json'
    info = json.loads(source.read_text())
    mol, _, _ = parse(data['cases']['n2loc_exact']['deck'])
    old = orbitals(mol, info)
    mos = info['Molecule']['MolecularOrbitals']['MOs']
    raw = np.array([o['MOCoefficients'] for o in mos]).T
    c = complete(scf.ROHF(mol), data['occupied']['n2loc'])
    for mo, col in zip(mos, (raw @ np.linalg.solve(old, c)).T):
        mo['MOCoefficients'] = col.tolist()
    info['Molecule']['BaseName'] = 'seed'
    for atom in info['Molecule']['Atoms']:
        atom.pop('BasisAuxC', None)
    (folder/'seed.json').write_text(json.dumps(info))


def reference(data, name, gpu=False):
    item = data['cases'][name]
    mol, pattern, opts = parse(item['deck'])
    mf = scf.ROHF(mol)
    c = complete(mf, data['occupied'][name.split('_')[0]])
    if gpu:
        import cupy
        from gpu4pyscf import scf as gscf
        mf, c = gscf.ROHF(mol), cupy.asarray(c)
    if item['fallback']:
        opts.update(cisd_fallback='lowest')
    return mf, dict(mo_coeff=c, csf=pattern, e_tot=item['e_ref']), opts


def cepa_diagnostic(mf, r):
    """Unshifted linearized CI in the complementary space of HNO CAS(4,4).

    Every singlet is in the singles and doubles span for this CSF. Spin
    invariance lets us solve the complementary system at fixed M_S = 0.
    """
    mc = mcscf.CASCI(scf.ROHF(mf.mol), 4, (2, 2))
    c = r['mo_coeff']
    c = c.get() if hasattr(c, 'get') else c
    h = fci.direct_spin1.pspace(mc.get_h1eff(c)[0], mc.get_h2eff(c), 4, (2, 2), np=36)[1]
    u = csf_rohf.ci_vector(r['csf']).ravel()
    q = null_space(u[None, :])
    v = q.T @ h @ u
    return -v @ np.linalg.solve(q.T @ h @ q-(u @ h @ u)*np.eye(q.shape[1]), v)


def replay(data, gpu=False):
    print('Energies in Eh at fixed occupied orbitals. Differences are Electrolites minus ORCA.')
    print(f"{'case':20} {'weight':>9} {'max |class|':>13} {'dInternal':>13} {'dTotal':>13}")
    matched, failed, different, probes = 0, 0, 0, 0
    for name, item in data['cases'].items():
        if 'failure' in item:
            print(f"{name:20} ORCA failed in {item['failure']}")
            failed += 1
            continue
        mf, r, opts = reference(data, name, gpu)
        if 'DoCEPA true' in item['deck']:
            out = csf_ropt2.kernel(mf, r, internal='cepa0', **opts)
            if abs(out['e_cepa0']-cepa_diagnostic(mf, r)) > 1e-9:
                raise AssertionError(f'internal CEPA(0) linear solve mismatch in {name}')
            if max(abs(out['e_class'][k]-item['e_class'][k]) for k in CLASSES) > 1e-9:
                raise AssertionError(f'external CEPA(0) class mismatch in {name}')
            print(f"{name:20} CEPA(0) linear solve {out['e_cepa0']:.12f}, "
                  f"ORCA DoCEPA {item['e_internal']:.12f}")
            probes += 1
            continue
        out = csf_ropt2.kernel(mf, r, **opts)
        diff = {k: out['e_class'][k]-item['e_class'][k] for k in CLASSES}
        dmax = max(map(abs, diff.values()))
        di = out['e_cisd']-item['e_internal']
        dt = out['e_tot']-item['e_tot']
        label = '  lowest-root fallback' if item['fallback'] else ''
        print(f"{name:20} {out['cisd_weight']:9.6f} {dmax:13.3e} {di:13.3e} {dt:13.3e}{label}")
        if item['fallback'] != out['cisd_fallback_used']:
            raise AssertionError(f'fallback mismatch in {name}')
        if name in AMBIGUOUS:
            i = int(np.argmin(abs(out['cisd_energies']-item['e_internal'])))
            if not (dmax < 1.e-9 and out['cisd_root'] == 0 and i == 4 and
                    abs(out['cisd_energies'][i]-item['e_internal']) < 1.e-9):
                raise AssertionError(f'changed root assignment in {name}')
            print(f"  ORCA energy identifies root {i} with weight {out['cisd_weights'][i]:.7f}")
            different += 1
            continue
        if name.startswith('n2loc_') and opts['cisd_density']:
            alt = csf_ropt2.kernel(mf, r, **opts, metric_thresh=1.e-6)
            dva = alt['e_class']['Va']-item['e_class']['Va']
            print(f"  dVa at metric thresholds 1e-10 and 1e-6 is {diff['Va']:.3e} and {dva:.3e}")
            if abs(dva) > 1.e-9 or abs(diff['Va']) > 2.e-8:
                raise AssertionError(f'Va mismatch in {name}')
            dt -= diff.pop('Va')
        if max(abs(dt), abs(di), *map(abs, diff.values())) > 1.e-9:
            raise AssertionError(f'energy mismatch in {name}')
        matched += 1
    print(f'{matched} within stated tolerances, {different} root differences, '
          f'{failed} ORCA failures, {probes} CEPA probes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--collect', type=Path)
    action.add_argument('--write-inputs', type=Path)
    action.add_argument('--seed', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.collect:
        if not args.output:
            parser.error('--collect requires --output')
        data = collect(args.collect)
        args.output.write_text(json.dumps(data, separators=(',', ':'))+'\n')
        return
    data = json.loads(DATA.read_text())
    if args.write_inputs:
        for name, case in data['cases'].items():
            folder = args.write_inputs/name
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(case['deck'])
    elif args.seed:
        write_seed(args.seed, data)
    else:
        replay(data, args.gpu)


if __name__ == '__main__':
    main()
