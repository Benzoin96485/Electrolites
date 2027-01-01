"""Independent controls with AmberTools resp and identical rounded ESP samples."""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks.chelpg_orca import reference
from electrolites import chelpg, resp


def _case(mf, free, name):
    m = mf.mol
    coords = m.atom_coords()
    a = chelpg.kernel(mf, return_grid=True)
    atoms = m.atom_charges()
    title = f'    1.0\n{name}\n{m.charge:5d}{m.natm:5d}\n'
    rows = ''.join(f'{z:5d}    0\n' for z in atoms)
    header = f'{m.natm:5d}{len(a["grid"]):5d}    0\n'

    def fmt(v):
        return ''.join('%16.7E' % x for x in v)+'\n'

    header += ''.join(' '*16+fmt(v) for v in coords)
    body = ''.join(fmt([q, *p]) for p, q in zip(a['grid'], a['potential']))
    # Quantize exactly once. Feed the same coordinates and potentials to
    # both solvers, including the last printed digit of the ESP records.
    sites = np.array([fmt(v).split() for v in coords], float)
    field = np.fromstring(body, sep=' ').reshape(-1, 4)
    weights = np.where((atoms == 1) & free, 0., .0005)
    return title+rows+'\n', header+body, (sites, field[:, 1:], field[:, 0]), weights


def run(executable, root, names, free):
    refs = [reference(name) for name in names]
    n = len(names)
    path = root/('-'.join(names)+f'-{int(free)}')
    path.mkdir(parents=True, exist_ok=True)
    control = f'Electrolites\n &cntrl\n  nmol={n}, ihfree={int(free)}, qwt=0.0005, ioutopt=1,\n &end\n'
    esp, samples = '', []
    for mf, name in zip(refs, names):
        block, encoded, sample, weights = _case(mf, free, name)
        control += block
        esp += encoded
        samples.append(sample)
    m = refs[0].mol
    if n > 1:
        control += '\n'  # end of inter-molecular total-charge constraints
        for i in range(1, m.natm+1):
            control += f'{n:5d}\n'+''.join(f'{k:5d}{i:5d}' for k in range(1, n+1))+'\n'
    (path/'resp.in').write_text(control+'\n\n')
    (path/'esp').write_text(esp)
    subprocess.run([executable, '-O', '-i', 'resp.in', '-o', 'out', '-e', 'esp',
                    '-t', 'qout', '-p', 'punch'], cwd=path, check=True)
    text = (path/'out').read_text()
    cycles = int(re.findall(r'Convergence in\s+(\d+) iterations', text)[-1])
    q = np.fromstring((path/'qout').read_text(), sep=' ').reshape(n, m.natm)
    if not np.allclose(q, q[0], atol=1.e-7, rtol=0.):
        raise ValueError('reference charges were not tied across conformers')
    for factor in sorted({1, n}):
        r = resp.fit_conformers(samples, m.charge, weights=weights*factor)
        error = float(abs(q[0]-r['charges']).max())
        print(names, 'ihfree', int(free), 'cycles', cycles, 'factor', factor,
              'max error', error, flush=True)
        # Amber restrains each molecule before identifying the charges.
        if factor == n and error > 5.1e-7:
            raise ValueError('charge outside the six-place Amber rounding envelope')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', default='resp')
    parser.add_argument('--folder', type=Path, required=True)
    args = parser.parse_args()
    for names in [('water',), ('acetate',), ('h2co',), ('nh2',), ('water', 'rotated')]:
        for free in (False, True):
            run(args.exe, args.folder, names, free)


if __name__ == '__main__':
    main()
