"""Native frequency and magnetic-response coverage probes for RI-MP2 peroxide."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import mp2_vcd_orca as conventional
from .mp2_density_motion_orca import STRICT
from .mp2_ri_motion_orca import METHODS

DATA = Path(__file__).with_name('data')/'mp2_ri_vcd_orca7.json'
BACKENDS = {**{k: 'RI-MP2 '+v for k, v in METHODS.items()}, 'dedicated': 'RIJK-MP2 def2/JK'}


def inputs():
    yield 'hf-anvcd', conventional.inputs()['hf-anvcd']
    for model, label in BACKENDS.items():
        for job, step in (('AnFreq', None), ('NumFreq', None), ('NumFreq', 2), ('NumFreq', 1)):
            name = job if step is None else f'num{step}'
            freq = 'doVCD true Increment .002' if step is None else f'Increment .00{step}'
            rows = [f'! {label} def2-SVP/C FrozenCore ExtremeSCF NoSOSCF NoSym '
                    f'NoAutoStart STO-3G {job} Bohrs', '%maxcore 1400', STRICT,
                    '%mp2 Density relaxed end', '%method Z_Tol 1e-11 end',
                    f'%freq {freq} end', '*xyz 0 1', conventional.PEROXIDE, '*', '']
            yield f'{model}-{name}', '\n'.join(rows)


def generate(root, exe, workers):
    def run(item):
        key, deck = item
        path = root/key
        path.mkdir(parents=True)
        (path/'calc.inp').write_text(deck)
        with (path/'calc.out').open('w') as stream:
            result = subprocess.run([str(exe.resolve()), 'calc.inp'], cwd=path,
                                    timeout=600, stdout=stream, stderr=subprocess.STDOUT)
        (path/'status').write_text(f'{result.returncode}\n')
        print(key, result.returncode, flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, inputs()))


REJECTIONS = {
    'AnFreq': conventional.REJECT,
    'NumFreq': 'VCD can only be calculated in conjunction with AnFreq',
}


def extract(root, *, decks=inputs):
    """Check input and version, preserving both diagnostics and numerical controls."""
    from .vibrations import hessian_data

    cases = {}
    for key, deck in decks():
        path = root/key
        text = (path/'calc.out').read_text()
        code = int((path/'status').read_text())
        if (path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text:
            raise ValueError(f'deck or version mismatch in {path}')
        hfile = path/'calc.hess'
        reason = REJECTIONS.get(key.split('-')[-1])
        normal = 'ORCA TERMINATED NORMALLY' in text
        vcd = 'VCD-Intensity' in text
        if (normal != (reason is None) or code != (0 if normal else 25)
                or vcd != (key == 'hf-anvcd') or normal != hfile.is_file()
                or (reason is not None and reason not in text)):
            raise ValueError(f'unexpected termination, diagnostic or VCD output in {path}')
        rec = dict(input=deck, status=code, vcd=vcd)
        if reason:
            rec['diagnostic'] = reason
        elif not vcd:
            hess = hfile.read_text()

            def rows(section):
                return hess.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

            rec.update(hessian_data(path, deck, rows))
            apt = np.array([row.split() for row in rows('dipole_derivatives')], float)
            ir = np.array([row.split() for row in rows('ir_spectrum')], float)
            if (apt.shape != (12, 3) or ir.shape != (12, 6)
                    or not np.allclose(ir[:, 0], rec['frequency'], atol=.005, rtol=0)):
                raise ValueError(f'incomplete dipole response or spectrum in {path}')
            rec.update(apt=apt.tolist(), ir=ir[:, 2].tolist())
        cases[key] = rec
    return cases


def probe(record, step):
    """Recreate the RI-MP2 RIJK numerical Hessian with an exact bare dK."""
    from electrolites import vibrations
    from . import mp2_ri_gradient_orca as grad
    from .mp2_ri_vcd import ri, system

    m = system('peroxide')
    mf = ri.solve(m, method='jk')
    dx = .001*step
    rows = []
    for v in np.eye(12)[:9].reshape(9, 4, 3):
        g = []
        for s in (1, -1):
            mol = m.set_geom_(m.atom_coords()+s*dx*v, unit='Bohr', inplace=False)
            x = ri.solve(mol, method='jk', seed=mf.make_rdm1())
            g.append(grad.gradient(x, np.zeros(3), 2, 1., 1., grad._BareExactK))
        rows.append((g[0]-g[1])/(2*dx))
    # ORCA uses translations to restore the last atom and reports a symmetric array.
    omitted = -np.asarray(rows).reshape(3, 3, 12).sum(0)
    h = np.vstack((rows, omitted))
    asymmetry = ri.maximum(h-h.T)
    h = .5*(h+h.T)
    apt = np.array(record['apt']).reshape(4, 3, 3)
    lines = vibrations.ir_modes(m, h.reshape(4, 3, 4, 3).transpose(0, 2, 1, 3),
                                 apt, mass=record['mass'])
    upper = np.concatenate(record['hessian_upper'])
    return dict(probe_hessian=ri.maximum(h[np.triu_indices(12)]-upper),
                probe_frequency=ri.maximum(lines['all_frequencies']-record['frequency'][-6:]),
                probe_asymmetry=asymmetry)


def compare(data, *, gpu=False, diagnostic=False):
    """Compare length-gauge electric observables, keeping VCD coverage separate."""
    from electrolites import mp2_vcd
    from .mp2_ri_vcd import ri, system

    m = system('peroxide')
    for name, deck in inputs():
        if data[name]['input'] != deck:
            raise ValueError(f'stale input for {name}')
    result = {}
    for method in BACKENDS:
        mf = ri.solve(m, method='jk' if method == 'dedicated' else method)
        mass = data[method+'-num1']['mass']
        calc = mp2_vcd.kernel(mf.to_gpu() if gpu else mf, gauge='london', frozen=2,
                              auxbasis=ri.PAIR, mass=mass)
        h = calc['hessian'].transpose(0, 2, 1, 3).reshape(12, 12)
        apt = calc['apt'].reshape(12, 3)
        lines = calc['length']
        for step in (2, 1):
            key = f'{method}-num{step}'
            record = data[key]
            if record['mass'] != mass or not np.allclose(record['bohr'], m.atom_coords(),
                                                         atol=1.e-9, rtol=0):
                raise ValueError(f'wrong geometry or mass for {key}')
            freqs = np.array(record['frequency'])
            result[key] = dict(
                hessian=ri.maximum(h[np.triu_indices(12)]-np.concatenate(record['hessian_upper'])),
                apt=ri.maximum(apt-record['apt']),
                frequency=ri.maximum(lines['all_frequencies']-freqs[-6:]),
                ir=ri.maximum(lines['ir_intensity']-np.array(record['ir'])[freqs > 0]))
            if diagnostic and method == 'jk':
                result[key].update(probe(record, step))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--folder', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--diagnostic', action='store_true')
    args = p.parse_args()
    if (args.run or args.save) and not args.folder:
        p.error('--folder is required with --run or --save')
    if args.run:
        generate(args.folder, args.run, args.workers)
    archive = extract(args.folder) if args.folder else json.loads(DATA.read_text())
    errors = compare(archive, gpu=args.gpu, diagnostic=args.diagnostic)
    if args.save:
        args.save.write_text(json.dumps(archive, allow_nan=False, separators=(',', ':'))
                             .replace('],[', '],\n[').replace('},', '},\n')+'\n')
    print(json.dumps(errors, allow_nan=False, indent=2))
