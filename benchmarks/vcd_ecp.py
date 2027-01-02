"""Valence VCD with nonlocal scalar ECPs, compared against native ORCA 7.0.0."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from benchmarks.minix_ecp_fd import run
from benchmarks.vibrations import VCD_DATA, extract, inputs
from electrolites import _vcd, vibrations

DATA = Path(__file__).with_name('data')/'vcd_ecp_orca7.json'
# Published in M3_VCD.md before these calculations. Use as a diagnostic
# only, keeping the physical conversion in the library and raw errors.
PRIOR = .9938223
TEOH = 'O 0 0 0\nTe 0 0 1.92\nH .96 0 -.25\nH -.55 1.43 2.26'
CASES = dict(teoh=(TEOH, 0), mirror=(TEOH.replace(' 1.43 ', ' -1.43 '), 0),
             ion=(TEOH, 1), iooh=('O 0 0 -.725\nO 0 0 .725\nH .96 0 -.9\nI -.61 1.83 1.13', 0),
             tete=('Te 0 0 0\nTe 0 0 2.7\nH 1.51 0 -.39\nH -.55 1.43 3.04', 0))


def tasks():
    head = json.loads(VCD_DATA.read_text())['cases']['per-rhf']['input'].split('* xyz')[0]
    for name, (geom, spin) in CASES.items():
        template = head.replace('RHF', 'UHF') if spin else head
        yield 'vcd', name, template+f'* xyz {spin} {spin+1}\n{geom}\n*\n'


def collect(root):
    data = extract(root/'vcd')
    if data['cases'].keys() != CASES.keys():
        raise ValueError('missing or unexpected scalar ECP controls')
    for group, key, text in tasks():
        row = data['cases'][key]
        log = (root/group/key/'calc.out').read_text()
        if (row['input'] != text or 'SCF CONVERGED AFTER' not in log or 'not fully converged' in log
                or 'ECP Hessian' not in log or 'GIAO ECP integrals' not in log
                or 'replacing 28 core electrons' not in log):
            raise ValueError(f'incomplete native calculation for {key}')
    return data


def reference(row, gpu=False):
    mol, h, mass = inputs(row)
    mol.ecp = {a: 'def2-svp' for a in row['atoms'] if gto.charge(a) > 36}
    mol.build()
    if any(mol.atom_nelec_core(i) != 28 for i, a in enumerate(row['atoms']) if a in mol.ecp):
        raise ValueError('expected a 28-electron core')
    mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-12, conv_tol_grad=2.e-8, max_cycle=150)
    if not mf.converged or abs(float(mf.e_tot)-row['energy']) > 5.e-8:
        raise RuntimeError('SCF control failed')
    return mf, h, mass


def errors(calc, row):
    if not np.array_equal(calc['mode_index']+6, row['indices']):
        raise ValueError('inconsistent mode selection')
    amp = calc['rotatory_strength']
    delta = amp-row['rotatory_strength']
    return dict(frequency=float(abs(calc['all_frequencies']-row['frequency'][6:]).max()),
                apt=float(abs(calc['apt'].reshape(-1, 3)-row['apt']).max()),
                ir=float(abs(calc['ir_intensity']-row['ir_intensity']).max()),
                strength=float(abs(delta).max()),
                diagnostic=float(abs(PRIOR*amp-row['rotatory_strength']).max()),
                sign_changes=int((amp*row['rotatory_strength'] < 0).sum()))


def measure(row, *, gpu=False, native=False):
    mf, h, mass = reference(row, gpu)
    out = dict(energy=float(mf.e_tot)-row['energy'])
    for path in ('center', 'straight'):
        calc = vibrations.vcd(mf, h, ecp_path=path, mass=mass)
        out[path] = errors(calc, row)
        if native and path == 'center':
            direct, hh = _vcd.response(mf, True, 1.e-10, 80, ecp_path=path)
            projected = vibrations.vcd_modes(mf.mol, hh, direct['apt'], direct['aat'], mass=mass)
            out['direct'] = errors(dict(**projected, **direct), row)
            out['hessian'] = float(abs(hh.transpose(0, 2, 1, 3).reshape(h.shape)-h).max())
            out['adjoint'] = max(float(abs(direct[k]-calc[k]).max()) for k in ('apt', 'aat'))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--collect', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--native', action='store_true')
    opts = p.parse_args()
    if opts.run:
        if not opts.orca or opts.collect:
            p.error('--run requires --orca and excludes --collect')
        run(opts.run, opts.orca, opts.jobs, tasks=tasks())
    if opts.run or opts.collect:
        data = collect(opts.run or opts.collect)
        opts.data.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    else:
        cases = json.loads(opts.data.read_text())['cases']
        for name in opts.cases:
            print(name, measure(cases[name], gpu=opts.gpu, native=opts.native), flush=True)


if __name__ == '__main__':
    main()
