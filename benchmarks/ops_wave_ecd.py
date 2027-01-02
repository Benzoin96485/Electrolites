"""Natural circular differences for molecular TD roots and excited pairs."""
import argparse
import json
from pathlib import Path
import re

from pyscf import gto, scf

from benchmarks.ecp_transient import run
from electrolites import xas

DATA = Path(__file__).with_name('data')/'ops_wave_ecd_orca7.json'
ATOMS = """O 0 0 0
O 0 0 1.452
H .953 0 -.16
H -.37 .90 1.599
"""


def inputs():
    reference = json.loads((DATA.parent/'ops_orca7.json').read_text())['cases']
    template = reference['water-o-rhf-tda-valence']['input'].split('* xyz')[0]
    for charge, ref in enumerate(('rhf', 'uhf')):
        for mode, end in (('val', -1), ('core', 1)):
            for tda in (True, False):
                prefix = template.replace('0,-1,-1,-1', f'0,{end},-1,-1')
                if charge:
                    prefix = prefix.replace('RHF', 'UHF').replace('  Triplets false\n', '')
                    prefix = prefix.replace('  ETol ', f'  OrbWin[1] = 0,{end},-1,-1\n  ETol ')
                if tda:
                    prefix = prefix.replace('  ETol ', '  DoTrans All\n  ETol ')
                else:
                    prefix = prefix.replace('TDA true', 'TDA false')
                key = ref+'_'+mode+('_tda' if tda else '_td')
                yield key, prefix+f'* xyz {charge} {charge+1}\n'+ATOMS+'*\n'


def collect(root):
    data = {}
    for key, deck in inputs():
        folder = root/key
        text = (folder/'calc.out').read_text()
        if (deck != (folder/'calc.inp').read_text() or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text):
            raise ValueError(f'incomplete input or output in {folder}')
        scf_e = float(re.search(r'E\(SCF\) += +(-?\d+\.\d+) Eh', text)[1])
        ref = data[key] = dict(input=deck, scf=scf_e)
        for mode, count in [('ground', 5), ('transient', 10)]:
            if mode == 'transient' and 'DoTrans All' not in deck:
                continue
            sub = ref[mode] = {}
            for quantity, label in [('f_semiclassical', 'ABSORPTION SPECTRUM VIA FULL SEMI-CLASSICAL'),
                                    ('R_velocity_cgs', 'CD SPECTRUM VIA TRANSITION VELOCITY DIPOLE'),
                                    ('R_semiclassical_cgs', 'CD SPECTRUM VIA FULL SEMI-CLASSICAL')]:
                if mode == 'transient':
                    label = 'TRANSIENT '+label
                block = text.split(label, 1)[1]
                rows = re.findall(r'^ +(\d+)-\d+A +-> +(\d+)-\d+A +(.*)$',
                                  '\n'.join(block.splitlines()[:count+5]), re.M)
                labels = [[int(a), int(b)] for a, b, _ in rows]
                ev = [float(s.split()[0]) for _, _, s in rows]
                if (len(rows) != count or len(set(map(tuple, labels))) != count
                        or sub.setdefault('pairs', labels) != labels or sub.setdefault('energy_ev', ev) != ev):
                    raise ValueError(f'missing {key} transitions for {mode}, {label}')
                sub[quantity] = [float(s.split()[3]) for _, _, s in rows]
    return data


def stable(mf):
    """Follow both signs of the UHF instability, then refine the lower minimum."""
    if not mf.converged:
        raise RuntimeError('peroxide SCF did not converge')
    import numpy as np

    if mf.mol.spin:
        coeff, _, ok, _ = mf.stability(return_status=True)
    if mf.mol.spin and not ok:
        # Reflect the virtual components of the trial occupied orbitals.
        # The two signs need not yield the same local minimum in an asymmetric geometry.
        reflection = 2*mf.make_rdm1() @ mf.get_ovlp()-np.eye(mf.mol.nao)
        trials = [mf.copy().run(mf.make_rdm1(c, mf.mo_occ))
                  for c in (coeff, reflection @ coeff)]
        if not all(m.converged for m in trials):
            raise RuntimeError('unstable UHF trial did not converge')
        mf = min(trials, key=lambda m: m.e_tot)
    # Restart DIIS when the energy has converged but the gradient is still noisy.
    mf.set(conv_tol=1.e-12, conv_tol_grad=2.e-9, max_cycle=25, conv_check=False)
    for _ in range(8):
        mf.kernel(mf.make_rdm1())
        if mf.converged:
            break
    if not mf.converged or (mf.mol.spin and not mf.stability(return_status=True)[2]):
        raise RuntimeError('no stable, converged HF solution')
    return mf


def calculate(key, gpu=False, points=110, *, mirror=False):
    kind, mode, theory = key.split('_')
    spin = int(kind == 'uhf')
    mol = gto.M(atom=ATOMS, charge=spin, spin=spin, basis='def2-svp', parse_arg=False, verbose=0)
    if mirror:
        mol.set_geom_(mol.atom_coords()*[1., -1., 1.], unit='Bohr')
    mf = (scf.UHF if spin else scf.RHF)(mol)
    mf = stable(mf.run(conv_tol=1.e-11, direct_scf_tol=1.e-15, max_cycle=160))
    if gpu:
        mf = mf.to_gpu()
    td = mf.TDA() if theory == 'tda' else mf.TDHF()
    td.nstates = 5
    window = (0, 1 if mode == 'core' else -1, -1, -1)
    if spin:
        window = window, window
    result = xas.analyze(td, window, multipoles=True, semiclassical=True, angular_points=points,
                         transient='all' if theory == 'tda' else None)
    result['scf'] = float(mf.e_tot)
    return result


def deviations(output, ref):
    errors = dict(scf=abs(output['scf']-ref['scf']))
    for key in ('ground', 'transient'):
        if key not in ref:
            continue
        s = output if key == 'ground' else output[key]
        pairs = ([(0, j+1) for j in range(5)] if key == 'ground' else list(zip(s['initial'], s['final'])))
        ix = [pairs.index(tuple(pair)) for pair in ref[key]['pairs']]
        errors[key] = {k: float(abs(s[k][ix]-v).max()) for k, v in ref[key].items() if k != 'pairs'}
        errors[key]['change'] = float(abs(s['R_semiclassical_cgs']-s['R_velocity_cgs']).max())
    return errors


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--write', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--points', type=int, default=110)
    p.add_argument('systems', nargs='*')
    args = p.parse_args()
    if args.orca:
        if args.root is None:
            p.error('--orca requires a fresh --root')
        run(args.root, args.orca, args.jobs, inputs())
    data = collect(args.root) if args.root else json.loads(DATA.read_text())
    if args.write:
        args.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for key in args.systems or data:
        print(key, deviations(calculate(key, args.gpu, args.points), data[key]), flush=True)
