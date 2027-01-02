"""Scalar-ECP IR, Raman and hyper-Raman against independent ORCA field scans."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from pyscf import gto
from pyscf.gto.basis import parse_gaussian

from benchmarks import magnetizability_ecp as systems
from benchmarks import mp2_magnetizability_orca as native
from benchmarks.mp2_density_motion import _weights
from benchmarks.mp2_hyper_raman_orca import _property
from benchmarks.mp2_ri_vcd import ri
from electrolites import mp2_hessian, mp2_hyper_raman, mp2_ir, mp2_raman

DATA = Path(__file__).with_name('data')/'mp2_ecp_raman_orca7.json'
# Geometry, correlation fit, opposite- and same-spin coefficients.
CASES = {'canonical': ('hi', False, 1., 1.), 'ri': ('rbh', True, 1., 1.),
         'scs': ('teh2', True, 1.2, 1/3)}
FIELD = np.array([1., -2., 2.])/3
H = .003


def _name(case, k):
    return f'{case}-{str(k).replace("/", "over")}'


def inputs():
    for case, (label, fit, os, ss) in CASES.items():
        _, atoms, coords = systems.spec(label)
        geom = '\n'.join(f'{s} {x:.8f} {y:.8f} {z:.8f}' for s, (x, y, z) in zip(atoms, coords))
        method = 'RI-MP2 def2-SVP/C' if fit else 'MP2'
        scale = f'DoSCS true PS {os:.15g} PT {ss:.15g}' if case == 'scs' else ''
        factors = (1, 2, 4, 8) if case == 'ri' else (1,)
        nodes = {Fraction(k, f) for f in factors for k in range(-4, 5)}
        for k in sorted(nodes):
            values = ','.join(f'{x:.12f}' for x in H*float(k)*FIELD)
            field = f'EField {values} EFieldOrigin 0,0,0 ' if k else ''
            conv = native.STRICT.replace('%scf ', f'%scf {field}')
            lines = [f'! {method} NoRI NoFrozenCore ExtremeSCF NoSOSCF NoSym '
                     'NoAutoStart def2-SVP EnGrad Bohrs', '%maxcore 1100', conv,
                     f'%mp2 Density relaxed {scale} end', '%method Z_Tol 1e-11 end',
                     '* xyz 0 1', geom, '*', '']
            yield _name(case, k), '\n'.join(lines)


def collect(root):
    rows = {}
    for key, deck in inputs():
        p = root/key
        text = (p/'calc.out').read_text()
        if ((p/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text or int((p/'status').read_text())
                or 'replacing 28 core electrons' not in text):
            raise ValueError(f'incomplete native case {key}')
        vals = [float(line) for line in (p/'calc.engrad').read_text().splitlines()
                if not line.startswith('#') and len(line.split()) == 1]
        props = (p/'calc.property.txt').read_text()
        dip = _property(props, 'MP2_Dipole_Moment', 'dipoleTotal', 1).ravel()
        nat = len(systems.spec(CASES[key.split('-')[0]][0])[1])
        residual = float(text.rsplit('Last Orbital Gradient', 1)[1].split('...')[1].split()[0])
        if (len(vals) != 2+3*nat or vals[0] != nat or not np.isfinite(vals).all()
                or not 0 <= residual < 1.e-8):
            raise ValueError(f'inconsistent native gradient for {key}')
        rows[key] = dict(input=deck, energy=vals[1], gradient=vals[2:],
                         dipole=dip.tolist(), residual=residual)
    return rows


def compare(case, data, aux=None, *, gpu=False):
    label, fit, os, ss = CASES[case]
    if any(data[key]['input'] != deck for key, deck in inputs()):
        raise ValueError('different native inputs')
    if fit and aux is None:
        raise ValueError('specify the complete def2-svp-ri.gbs for the fitted controls')
    charge, atoms, geom = systems.spec(label)
    mol = gto.M(atom=list(zip(atoms, geom)), charge=charge, verbose=0, unit='bohr',
                basis='def2-svp', ecp={atoms[0]: 'def2-svp'})
    if mol.atom_nelec_core(0) != 28:
        raise ValueError('expected a 28-electron core')
    mf = ri.solve(mol, method='exact')
    if gpu:
        mf = mf.to_gpu()
    basis = {s: parse_gaussian.load(aux, s) for s in set(atoms)} if fit else None
    opts = dict(c_os=os, c_ss=ss, auxbasis=basis)
    energy = mp2_hessian.kernel(mf, **opts)
    ir = mp2_ir.tensors(mf, **opts)
    ram = mp2_raman.tensors(mf, **opts)
    hyper = mp2_hyper_raman.tensors(mf, **opts)
    zero = data[case+'-0']
    out = dict(energy=abs(float(mf.e_tot)+energy['e_corr']-zero['energy']),
               dipole=ri.maximum(ir['dipole']-zero['dipole']),
               gradient=ri.maximum(energy['gradient'].ravel()-zero['gradient']),
               asymmetry=energy['hessian_asymmetry'])
    v = FIELD
    out['scale'] = dict(gamma=ri.maximum(hyper['gamma'] @ v @ v @ v),
                        hyper_raman=ri.maximum(hyper['derivative'] @ v @ v @ v))
    scans = [(2, 2), (2, 1), (4, 1)]
    if case == 'ri':
        scans.extend((4, Fraction(1, k)) for k in (2, 4, 8))
    for radius, spacing in scans:
        def diff(key, degree):
            samples = [data[_name(case, k*spacing)][key] for k in range(-radius, radius+1)]
            return _weights(radius, degree) @ (np.array(samples)-samples[radius])/(H*spacing)**degree

        out[f'{2*radius+1}x{H*spacing}'] = dict(
            apt=ri.maximum((ir['apt'] @ v).ravel()+diff('gradient', 1)),
            alpha=ri.maximum(ram['alpha'] @ v-diff('dipole', 1)),
            beta=ri.maximum(ram['beta'] @ v @ v-diff('dipole', 2)),
            gamma=ri.maximum(hyper['gamma'] @ v @ v @ v-diff('dipole', 3)),
            raman=ri.maximum((ram['derivative'] @ v @ v).ravel()+diff('gradient', 2)),
            hyper_raman=ri.maximum((hyper['derivative'] @ v @ v @ v).ravel()+diff('gradient', 3)))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--collect', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--aux', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    args = p.parse_args()
    if args.run:
        if not args.orca or args.collect:
            p.error('use --run with --orca and without --collect')
        native.generate(args.run, args.orca, args.jobs, cases=inputs)
    if args.run or args.collect:
        args.data.write_text(json.dumps(collect(args.run or args.collect), indent=2,
                                        allow_nan=False)+'\n')
    else:
        data = json.loads(args.data.read_text())
        for case in args.cases:
            print(case, json.dumps(compare(case, data, args.aux, gpu=args.gpu),
                                   allow_nan=False), flush=True)
