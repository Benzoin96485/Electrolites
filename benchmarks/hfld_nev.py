"""Reproduce open-shell HFLD NEV-PNO trace, UMP2 and energy comparisons."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks import hfld_qro
from electrolites.dlpno import led
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.hfld_nev import validate_reference


ARCHIVE = Path(__file__).parent / 'data/hfld_nev_orca7.json'
FULL = 'TCutPairs 0\n  TCutMKN 0\n  TCutDO 0\n  TCutPreScr 0'
NEW = dict(heoh_normal=('heoh', ''), henh2_normal=('henh2', ''),
           heoh_full=('heoh', FULL), henh2_full=('henh2', FULL),
           water_shift=('water_oh_fixed', FULL),
           loose_all=('water_oh_fixed', 'TCutPairs 0\n  TCutPNO 1e-6\n  TCutMKN 0\n  '
                      'TCutDO 0\n  TCutPreScr 0\n  UseFullLMP2Guess true'),
           pno7=('water_oh_fixed', 'TCutPNO 7e-7'), pno5=('water_oh_fixed', 'TCutPNO 5e-7'),
           pno3=('water_oh_fixed', 'TCutPNO 3e-7'), weak=('water_oh_fixed', 'TCutPairs 1e-4'),
           weakonly=('water_oh_fixed', 'TCutPairs 0.1'))
NAMES = ('water_oh_fixed', 'normal_tight', 'normal_loose', 'water_oh_limit',
         'nodo', 'pno', 'heoh', *NEW)


def deck(name):
    if name not in NEW:
        return hfld_qro.deck(name)
    orig, controls = NEW[name]
    common = hfld_qro.deck('water_oh_fixed').split('* xyz')[0]
    inp = common + '* xyz' + hfld_qro.deck(orig).split('* xyz')[1]
    if controls:
        inp = inp.replace('PrintLevel 3', 'PrintLevel 3\n  '+controls)
    if name == 'water_shift':
        inp = inp.replace('0 0 2.9', '0.25 -0.3 3.1').replace('.8 .4 3.3', '1.05 .1 3.5')
    return inp


def inputs(name):
    if name not in NEW:
        return hfld_qro.inputs(name)
    inp = deck(name)
    mf, groups, opts = hfld_qro.two_fragment_input(name, inp)
    for native, key in [('TCutPairs', 'T_CUT_PAIRS'), ('TCutPNO', 'T_CUT_PNO')]:
        if native+' ' in inp:
            opts[key] = float(inp.split(native+' ')[1].split()[0])
    return mf, groups, opts


def _guess(text):
    """Read a single native UMP2 guess, preserving all spin components."""
    rows = text.splitlines()
    if not rows[4].startswith(' UMP2 correlation energy (PNO)'):
        raise ValueError('Missing native PNO spin breakdown')

    def spin(first):
        return [float(x.split('...')[1].split()[0]) for x in rows[first:first+3]]

    return dict(pao=spin(1), pno=spin(5),
                pair_loss=float(rows[9].split('...')[1].split()[0]),
                pno_loss=float(rows[10].split('...')[1].split()[0]))


def native(folder, name, orca):
    folder = folder.resolve()
    if orca:
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'x.inp').write_text(deck(name))
        with (folder/'x.out').open('w') as out:
            subprocess.run([str(orca), 'x.inp'], cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
    if (folder/'x.inp').read_text() != deck(name):
        raise ValueError(f'Unexpected ORCA input in {folder}')
    text = (folder/'x.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise RuntimeError(f'ORCA did not complete in {folder}')
    if 'No CCSD pairs left' in text:
        energy = dict(dispersion=float(re.findall(
            r'^Inter-fragment dispersion\s+(-?\d+\.\d+)', text, re.M)[-1]))
    else:
        energy = hfld_qro.parse(folder)['energy']
    traces = re.findall(r'\(\s*\d+,\s*\d+\):\s+(\d+\.\d+) % \((IJ|IP)\)', text)
    singles = re.findall(r'\(\s*\d+\):\s+(\d+\.\d+) % \(IJ\)', text)
    crude, fine = text.split(' UMP2 correlation energy (PAO)')[1:]
    return dict(energy=energy, crude=_guess(crude), fine=_guess(fine),
                ij=sorted(float(v)/100 for v, k in traces if k == 'IJ'),
                ip=sorted(float(v)/100 for v, k in traces if k == 'IP'),
                ii=sorted(float(v)/100 for v in singles[:-1]),
                pp=float(singles[-1])/100 if singles else None)


def solve(mf, groups, opts, *, gpu, mode='spin_blocks', somo='paper'):
    if gpu:
        from electrolites.hfld import HFLD
        d = HFLD(mf, groups, strong_model='pair_domain', pair_density='nev_doublet',
                 qro_fock=mode, nev_somo=somo, uhf_stability=None, **opts)
        d.kernel()
        s, x, ld = d.solver, d.excitations, d.e_corr
    else:
        opts = dict(opts, localizer='boys', ensure_minimum=True)
        validate_reference(mf, opts.get('frozen_core', True))
        reference = 'qro' if mf.mo_occ.ndim == 2 else 'rohf'
        s = CPUUDLPNO(mf, fragments=groups, reference=reference, qro_fock=mode,
                      hfld_nev=True, nev_somo=somo, triples=None, **opts)
        s.fragment_plan.restrict_doubles(strong_model='pair_domain')
        s.kernel()
        if s.fragment_plan.weak_only:
            x = led.Excitations({}, np.zeros(len(groups)))
        else:
            with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
                x = led._strong(s, mf.mol.intor_symmetric('int1e_r', comp=3))
        ld = float(x.dispersion.sum()+s.fragment_plan.weak_dispersion.sum())
    energy = dict(strong=float(x.pairs[0, 1]), singles=float(x.singles.sum()),
                  local_dipole=float(x.local_dipole.sum()), cross=float(x.cross.sum()),
                  to_second=float(x.charge_transfer[0, 1]), to_first=float(x.charge_transfer[1, 0]),
                  weak=float(s.fragment_plan.weak_dispersion.sum()), dispersion=ld,
                  hf=float(mf.e_tot), reference=float(s.e_ref), total=float(mf.e_tot+ld))
    return s, energy


def summary(s, energy):
    pairs = list(s.nev_pairs.values())
    pao = np.zeros(3)
    pno = np.zeros(3)
    zero = np.zeros(3)
    traces = dict(ij=[], ip=[])
    for pair in pairs:
        pao += pair.pao
        if pair.strong:
            pno += pair.pno
            key = 'ip' if pair.occupied[1] == s.nda else 'ij'
            traces[key].append(pair.retained_trace)
        if pair.rank == 0:
            zero += pair.pao
    return dict(energy=energy, pao=pao.tolist(), pno=pno.tolist(), zero=zero.tolist(),
                ii=sorted(v for i, (_, v) in s.nev_singles.items() if i != s.nda),
                pp=s.nev_singles[s.nda][1], pp_rank=s.nev_singles[s.nda][0],
                nev_somo=s.nev_somo, pp_min_gap=s.nev_somo_gap,
                pp_positive=s.nev_somo_positive,
                zero_pairs=[dict(occupied=p.occupied, energy=sum(p.pao))
                            for p in pairs if not p.rank],
                **{k: sorted(v) for k, v in traces.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', choices=NAMES, nargs='+')
    parser.add_argument('--native', type=Path, help='root of ORCA scratch runs to read or generate')
    parser.add_argument('--orca', type=Path, help='run this ORCA executable under --native')
    parser.add_argument('--backend', choices=['cpu', 'gpu', 'none'], default='cpu')
    parser.add_argument('--somo', choices=('paper', 'removal'), default='paper')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.orca and not args.native:
        parser.error('--orca requires --native')
    if not args.native:
        archive = json.loads(ARCHIVE.read_text())
    out = {}
    for name in args.cases:
        if args.native:
            ref = native(args.native/name, name, args.orca.resolve() if args.orca else None)
        else:
            ref = archive[name]
        if args.backend == 'none':
            out[name] = ref
            continue
        s, energy = solve(*inputs(name), gpu=args.backend == 'gpu', somo=args.somo)
        record = out[name] = summary(s, energy)
        differences = {k: round((energy[k]-v)*1.e6, 6) for k, v in ref['energy'].items()}
        trace_error = record['pp'] - ref['pp'] if ref['pp'] is not None else None
        print(name, record['nev_somo'], 'pp rank', record['pp_rank'],
              'pp trace difference', trace_error,
              'zero-rank UMP2', round(sum(record['zero'])*1.e6, 6),
              'errors in microhartree', differences, flush=True)
    if args.output:
        args.output.write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    main()
