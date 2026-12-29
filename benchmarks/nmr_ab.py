"""ORCA 7.0.0 two-spin controls with synthetic isotropic tensors and couplings.

Run with --run DIR and a local ORCA installation to regenerate the small numeric
archive. The default replays it and checks the full isotropic spin Hamiltonian.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from electrolites import nmr_spectrum

DATA = Path(__file__).parent/'data/nmr_ab_orca7.json'
SEED = """! RHF def2-SVP TightSCF NoAutoStart
* xyz 0 1
C -0.67 0 0
C  0.67 0 0
H -1.22 0.94 0
H -1.22 -0.94 0
H  1.22 0.94 0
H  1.22 -0.94 0
*
%eprnmr
 Ori GIAO
 GIAO_1el giao_1el_analytic
 GIAO_2el giao_2el_analytic
 Tol 1e-10
 Nuclei = all H {shift, ssall}
end
"""
SPEC = """NMRShieldingFile = "calc"
NMRCouplingFile = "calc"
NMRSpecFreq = {field}
PrintLevel = 0
NMRCoal = 0.001
NMRREF[1] 0.00
END
"""


def cases():
    """Frequency (MHz), unperturbed separation (Hz), signed coupling (Hz), swap."""
    for gap in (4, 10, 20, 40, 100):
        for coupling in (20, -20):
            for swap in (False, True):
                yield 1, gap, coupling, swap
    for field in (2, 10, 100, 400):
        yield field, 20, 20, False
        yield field, 20*field, 20*field, False
    for coupling in (.5, .99, 1., 1.01, 1.5, 2., 5., 10., 40.):
        yield 1, 20, coupling, False


def property_file(text, field, gap, coupling, swap):
    """Replace the four shifts and the six pair couplings of the ethene template."""
    if re.findall(r'&NUC .*?\]\s+(\d+)', text) != ['2', '3', '4', '5']:
        raise ValueError('unexpected atoms in the shielding file')
    head, table = text.split('&pairsTotalSSCIso')
    info = head.split('&pairsInfo')[-1].split('&pairsDistances')[0]
    pairs = [list(map(int, s.split()[1::2])) for s in info.splitlines()
             if re.match(r'^\d+\s+', s)]
    if len(pairs) != 6 or pairs.count([2, 3]) != 1:
        raise ValueError('unexpected coupling table')
    shifts = [0., -gap/field, -200., -300.]
    if swap:
        shifts[:2] = reversed(shifts[:2])
    sigmas = iter(shifts)

    def tensor(m):
        rows = np.eye(3)*next(sigmas)
        return m[1]+''.join(str(i)+' '*33+''.join(f'{v:28.16e}' for v in row)+'\n'
                           for i, row in enumerate(rows))

    head, count = re.subn(r'(&STot [^\n]*\n[^\n]*\n\n)(?:\d[^\n]*\n){3}', tensor, head)
    sigmas = iter(shifts)
    head, niso = re.subn(r'(&siso .*?\]\s+)\S+', lambda m: m[1]+f'{next(sigmas):.16e}', head)
    values = iter(coupling if pair == [2, 3] else 0. for pair in pairs)
    table, nj = re.subn(r'^(\d+ +)-?\d\.\d+e[+-]\d+', lambda m: m[1]+f'{next(values):.16e}',
                        table, count=6, flags=re.M)
    if (count, niso, nj) != (4, 4, 6):
        raise ValueError('unsupported property file layout')
    return head+'&pairsTotalSSCIso'+table


def parse(out):
    block = out.split('NMR Peaks for atom type 1, ref value')[1].split('NMR Peaks for')[0]
    if float(block.split()[0]) != 0.:
        raise ValueError('expected a zero reference shielding')
    rows = re.findall(r'^ +(\d+) +(-?\d+\.\d+) +(\d+\.\d+) *$', block, re.M)
    if sorted(float(x) for k, x, w in rows if k in ('4', '5')) != [200., 300.]:
        raise ValueError('the two isolated lines changed')
    lines = sorted((float(x), float(w)) for k, x, w in rows if k in ('2', '3'))
    sizes = re.findall(r'Atom [23], diagonalizing spin Hamiltonian of size (\d+)', out)
    if not lines or len(sizes) != 2 or sizes[0] != sizes[1]:
        raise ValueError('incomplete spectrum')
    return int(sizes[0]), lines


def collect(path, orca):
    path.mkdir(parents=True, exist_ok=False)
    (path/'calc.inp').write_text(SEED)
    with (path/'calc.out').open('w') as out:
        subprocess.run([orca/'orca', 'calc.inp'], cwd=path, stdout=out, check=True)
    output = (path/'calc.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in output or not re.search(
            r'Program Version +7\.0\.0\b', output):
        raise RuntimeError('requires a converged ORCA 7.0.0 template')
    template = (path/'calc.property.txt').read_text()
    archive = []
    for n, inputs in enumerate(cases()):
        d = path/str(n)
        d.mkdir()
        (d/'calc.property.txt').write_text(property_file(template, *inputs))
        (d/'probe.nmrspec').write_text(SPEC.format(field=float(inputs[0])))
        shutil.copyfile(path/'calc.gbw', d/'calc.gbw')
        with (d/'probe.out').open('w') as log:
            subprocess.run([orca/'orca_nmrspectrum', 'calc.gbw', 'probe.nmrspec'],
                           cwd=d, stdout=log, check=True)
        dim, rows = parse((d/'probe.out').read_text())
        archive.append(dict(inputs=inputs, dimension=dim, lines=rows))
    return archive

def positions(field, gap, j, transverse):
    """AB frequencies in ppm when transverse=1, or a diagnostic rescaling."""
    split = np.hypot(gap, j*transverse)
    return np.sort([gap+s*split+t*j for s in (-1, 1) for t in (-1, 1)])/(2*field)


def compare(rows):
    """Verify the archived patterns and separately check the isotropic solution."""
    if [tuple(row['inputs']) for row in rows] != list(cases()):
        raise ValueError('missing or reordered AB controls')
    exact, half, position_err, intensity_err = [], [], [], []
    for row in rows:
        field, gap, j, swap = row['inputs']
        reference = positions(field, gap, j, 1.)
        outer = (1-abs(j)/np.hypot(gap, j))/2
        ref_intensity = np.array([outer, 1-outer, 1-outer, outer])
        a = [0., -gap/field]
        result = nmr_spectrum.simulate('HH', a[::-1] if swap else a, {(0, 1): j},
                                       frequency=field, min_coupling=0., merge=0.,
                                       threshold=0.)
        position_err.append(max(abs(result.shift-reference)))
        intensity_err.append(max(abs(result.intensity-ref_intensity)))
        x, y = np.array(row['lines']).T
        np.testing.assert_array_equal(y, 1.)
        if abs(j) <= 1.:
            np.testing.assert_array_equal(x, [0., gap/field])
            assert row['dimension'] == 2
        else:
            assert row['dimension'] == 4 and len(x) == 4
            exact.append(max(abs(x-reference)))
            half.append(max(abs(x-positions(field, gap, j, .5))))
    return dict(split=len(exact), isolated=len(rows)-len(exact),
                orca_full_max_ppm=float(max(exact)), orca_full_min_ppm=float(min(exact)),
                orca_half_max_ppm=float(max(half)), position_error_ppm=float(max(position_err)),
                intensity_error=float(max(intensity_err)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='create a new directory in scratch')
    parser.add_argument('--orca-dir', type=Path, help='directory of ORCA 7.0.0 executables')
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    if args.run:
        if not args.orca_dir:
            parser.error('--run requires --orca-dir')
        rows = collect(args.run, args.orca_dir.resolve())
    else:
        rows = json.loads(args.data.read_text())
    result = compare(rows)
    print(json.dumps(result, indent=2))
    if args.run:
        args.data.write_text(json.dumps(rows, indent=1)+'\n')


if __name__ == '__main__':
    main()
