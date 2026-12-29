"""Compare electrolites.aniso with SINGLE_ANISO and POLY_ANISO of ORCA 7.0.0.

  python benchmarks/aniso.py                 # replay the two small JSON archives
  python benchmarks/aniso.py --collect DIR   # rebuild the data from ORCA files
  python benchmarks/aniso.py --ito DIR       # compare co.inp/.out/.CASSCF.anisofile

Both programs start from the same energies, spin and moment matrices (the
ORCA datafile), so the differences test the analysis only. Moments are the
stored -(L + g S) of ORCA. See docs/M3_ANISO.md.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data import nist

from electrolites import aniso

DATA = Path(__file__).resolve().parent / 'data/aniso_orca7.json'
ITO = DATA.with_name('aniso_ito_orca7.json')
FLOAT = r'[-+]?\d+\.\d*(?:E[-+]\d+)?'


def pack(a):
    """Upper triangles of Hermitian (3, n, n) matrices as real, imaginary lists."""
    i, j = np.triu_indices(a.shape[1])
    return [[[float(f'{x:.10g}') if abs(x) > 1e-11 else 0 for x in part]
             for part in (m[i, j].real, m[i, j].imag)] for m in a]


def unpack(rows, n):
    i, j = np.triu_indices(n)
    out = np.zeros((3, n, n), complex)
    for m, (re_, im) in zip(out, rows):
        m[i, j] = np.array(re_) + 1j*np.array(im)
        m[j, i] = m[i, j].conj()
    return out


def model(record):
    e = np.array(record['energies_cm'])
    spin, minus = unpack(record['spin'], len(e)), unpack(record['moment'], len(e))
    return aniso.SpinOrbitModel(e, spin, -minus - aniso.GE*spin)


def read_datafile(path, nstates=None):
    """Energies (cm^-1), spin and moment matrices of an ORCA .anisofile."""
    blocks, key = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith('$'):
            key = line[1:].strip()
            blocks[key] = []
        elif key and not line.startswith('#'):
            blocks[key] += line.split()

    def matrix(name):
        n, m = map(int, blocks[name][:2])
        return np.array(blocks[name][2:], float).reshape(n, m)

    e = np.array(blocks['eso'][1:], float)
    c = slice(nstates)
    spin, mom = (np.array([matrix(f'{k}_{x}r') + 1j*matrix(f'{k}_{x}i') for x in 'xyz'])[:, c, c]
                 for k in ('spin', 'magn'))
    e = ((e - e.min())*nist.HARTREE2WAVENUMBER)[c]
    record = {'energies_cm': [round(x, 9) for x in e], 'spin': pack(spin), 'moment': pack(mom)}
    if nstates is None:         # the 3F or 4F term: seven spin-free roots, <L> = i A
        e = np.array(blocks['esfs'][1:8], float)
        ang = np.array([matrix(f'angmom_{x}i')[:7, :7] for x in 'xyz'])
        record['term'] = {'energies_cm': [round(x, 9) for x in (e-e[0])*nist.HARTREE2WAVENUMBER],
                          'orbital_imag': ang.round(10).tolist()}
    return record


def numbers(line):
    return [float(x) for x in re.findall(FLOAT, line)]


def read_output(path):
    """g tensors, Stevens coefficients, chi T, powder moments and barrier elements."""
    lines = Path(path).read_text().splitlines()
    out = {'g': [], 'axes': [], 'stevens': [], 'chi_t': {}, 'powder': {}, 'torque': [], 'vectors': []}
    for i, line in enumerate(lines):
        if re.match(r' gX = +\S+ \| Xm', line):
            rows = [numbers(x) for x in lines[i:i+3]]
            out['g'].append([r[0] for r in rows])
            out['axes'].append([r[1:] for r in rows])
        elif re.search(r'k \| +q +\| +\((Knm|K)\)\^2 +\| +B\(k,q\)', line):
            b = {}
            for x in lines[i+1:]:
                row = re.match(r' *(\d+) \| *(-?\d+) \|[^|]*\| *(\S+) \|', x)
                if row:
                    b[f'{row[1]},{row[2]}'] = float(row[3])
                elif not x.startswith('----|') and b:
                    break
            out['stevens'].append(b)
        elif re.match(r' +\| Xm \|', line) and len(numbers(line)) == 3:
            out.setdefault('frame', [numbers(x) for x in lines[i:i+3]])   # crystal-field axes
        elif 'STATISTICAL |' in line and not out['chi_t']:
            for x in lines[i+5:]:
                v = numbers(x)
                if not v:
                    break
                if v[0] >= 1:
                    out['chi_t'][f'{v[0]:g}'] = v[3]
        elif 'HIGH-FIELD POWDER' in line:
            for x in lines[i+6:]:
                v = numbers(x)
                if not v:
                    break
                out['powder'][f'{v[0]:g}'] = v[2:]
        elif 'rotation in the YZ plane' in line and 'Magnetic field' in lines[i-3]:
            v = numbers(lines[i+2])        # field along y
            out['torque'].append([numbers(lines[i-3])[0], numbers(lines[i-2])[0], *v[1:4]])
        elif 'Magnetization Vector' in line and len(out['vectors']) < 2:
            unit = numbers(' '.join(lines[i-5:i-2]))
            rows = [numbers(x) for x in lines[i+2:i+10]]            # first two are at 2 K
            out['vectors'].append({'direction': unit, 'rows': rows[1:]})
        elif re.search(r'\| mu_Y \|.*\|.*\| +\S+ \|$', line) and '1.1+ | mu_Y | 1.1-' in line:
            out.setdefault('reversal', numbers(line)[-1])
    return out


def collect(root):
    root = Path(root)
    data = {'program': 'ORCA 7.0.0', 'centers': {}, 'single': {}, 'dimer': {}}
    for name, nstates in (('co', None), ('ni', None), ('dy', 16)):
        if not (root / name / 'calc.CASSCF.anisofile').exists():
            continue
        data['centers'][name] = read_datafile(root / name / 'calc.CASSCF.anisofile', nstates)
        data['centers'][name]['input'] = (root / name / 'calc.inp').read_text()
        data['centers'][name]['analysis'] = read_output(root / name / 'calc.out')
        for key in ('chi_t', 'powder', 'torque', 'vectors'):       # taken from the runs below
            del data['centers'][name]['analysis'][key]
    for name in ('co_zj0', 'co_zj', 'ni_zj0', 'ni_zj'):
        out = read_output(root / name / 'a.out')
        data['single'][name] = {k: out[k] for k in ('chi_t', 'powder', 'torque', 'vectors')}
        data['single'][name]['input'] = (root / name / 'a.inp').read_text()
    for name in ('p1', 'p2', 'p3'):
        out = read_output(root / name / 'a.out')
        data['dimer'][name] = {k: out[k] for k in ('g', 'chi_t', 'powder', 'reversal')}
        data['dimer'][name]['input'] = (root / name / 'a.inp').read_text()
    DATA.write_text(json.dumps(data, separators=(',', ':')) + '\n')


def signed(b):
    """Undo the axis choice: compare B_kq up to a rotation by pi about X, Y or Z."""
    # Signs of O_k^q under C2(z), C2(x) and C2(y), from the classical polynomials.
    ops = [lambda k, q: 1, lambda k, q: (-1)**q,
           lambda k, q: (-1)**(k-abs(q)) * (1 if q >= 0 else -1),
           lambda k, q: (-1)**(k-abs(q)) * (1 if q >= 0 else -1) * (-1)**q]
    return [{kq: v*f(*kq) for kq, v in b.items()} for f in ops]


def stevens_error(p, ref):
    """Largest |difference| of B_kq, relative to the largest term of the same rank."""
    ref = {tuple(map(int, k.split(','))): v for k, v in ref.items()}
    top = {k: max(abs(v) for (j, _), v in ref.items() if j == k) for k, _ in ref}
    return min(max(abs(b[kq]-v)/top[kq[0]] for kq, v in ref.items()) for b in signed(p.stevens()))


def compare(data):
    """Maximum relative differences for every reference."""
    out = {}

    def report(name, ours, ref):
        ours, ref = np.array(ours), np.array(ref)
        out[name] = float(np.max(abs(ours-ref)) / np.max(abs(ref)))

    def thermal(name, m, ref, zj=0., powder=True):
        report(f'{name} chi T', m.chi_t([float(t) for t in ref['chi_t']], zj=zj),
               list(ref['chi_t'].values()))
        if powder:
            fields = [b for b in ref['powder'] if float(b) >= 1]
            report(f'{name} powder M', [[m.powder(t, float(b), zj=zj, order=23)[0] for t in (2., 5.)]
                                        for b in fields], [ref['powder'][b] for b in fields])

    groups = {'co': (2, 2, 4), 'ni': (3, 2), 'dy': (2,)*8}
    models = {k: model(v) for k, v in data['centers'].items()}
    for name, m in models.items():
        ref, first = data['centers'][name]['analysis'], 0
        for i, n in enumerate(groups[name]):
            p = aniso.pseudospin(m, first, n)
            report(f'{name} g {i+1}', p.main_values, ref['g'][i])
            if n > 2:
                table = [b for b in ref['stevens'] if len(b) == sum(2*k+1 for k in range(2, n, 2))]
                out[f'{name} B_kq {i+1}'] = stevens_error(p, table[0])
            first += n
        b = aniso.blocking_barrier(m, groups[name]).reversal()[0]
        if 'reversal' in ref and name != 'ni':
            report(f'{name} reversal', [b], [ref['reversal']])
    for name in ('co', 'ni'):
        term = data['centers'][name]['term']
        orbital = 1j * np.array(term['orbital_imag'])
        m = aniso.SpinOrbitModel(term['energies_cm'], np.zeros_like(orbital), orbital)
        ref = data['centers'][name]['analysis']
        p = aniso.crystal_field(m, 3, kind='L', axes=np.array(ref['frame']).T)
        out[f'{name} L=3 B_kq'] = stevens_error(p, max(ref['stevens'], key=len))
    if 'dy' in models:
        # ORCA defines this pseudospin by the magnetic moment, not by J = L + S.
        ref = data['centers']['dy']['analysis']
        p = aniso.pseudospin(models['dy'], 0, 16, axes=np.array(ref['frame']).T)
        table = max(ref['stevens'], key=len)
        out['dy J=15/2 B_kq'] = stevens_error(p, table)
    for name, ref in data['single'].items():
        m, zj = models[name[:2]], -.12 if name.endswith('zj') else 0.
        thermal(name, m, ref, zj, powder=not zj)
        if not zj:
            nm = nist.AVOGADRO * nist.BOHR_MAGNETON
            rows = [r for r in ref['torque'] if r[0] >= 1]
            report(f'{name} torque', [nm*m.response(t, [0, b, 0]).torque for b, t, *_ in rows],
                   [r[2:] for r in rows])
    centers = [aniso.Center(models['co'], 4, np.zeros(3)),
               aniso.Center(models['ni'], 3, np.array([2., 1.5, 3.])/nist.BOHR)]
    for name, j, dipolar, zj in (('p1', [3., 1.5, -2.], True, 0.), ('p2', -4., False, 0.),
                                 ('p3', [3., 1.5, -2.], True, -.2)):
        m, ref = aniso.couple(centers, [(0, 1, j)], dipolar=dipolar), data['dimer'][name]
        for i in range(2):
            report(f'{name} g {i+1}', aniso.pseudospin(m, 2*i, 2).main_values, ref['g'][i])
        report(f'{name} reversal', aniso.blocking_barrier(m, [2, 2]).reversal()[:1],
               [ref['reversal']])
        thermal(name, m, ref, zj, powder=not zj)
    return out


def weighted_mean_field(m, field, n, zj, temperature=2.):
    """M along n if each average spin component is first multiplied by n (not physical)."""
    s = np.zeros(3)
    for _ in range(200):
        _, mean, _ = aniso._ensemble(m.parts, aniso.KB_CM*temperature, aniso.MUB_CM*field*n,
                                     -zj*n*s)
        s = .5*(s + mean[3:])
    return -mean[:3]


def co_moment(folder):
    """CoH2, eight lowest states. Retain both signed moment decompositions."""
    root = Path(folder)
    record = read_datafile(root / 'co.CASSCF.anisofile', nstates=8)
    record['input'] = (root / 'co.inp').read_text()
    record['axes'] = read_output(root / 'co.out')['axes'][0]
    text = (root / 'co.out').read_text().split('DECOMPOSITION OF THE MAGNETIC MOMENT')[1]
    text = text.split('DECOMPOSITION OF THE ZERO-FIELD SPLITTING')[0]
    first, second = text.split('Mu_i = SUM_{k,q}', 1)
    rows = re.compile(r'^\s*(\d+)\s*\|\s*(-?\d+)\s*\|\s*([XYZ])\s*\|([^|]*)\|([^|]+)\|',
                      re.MULTILINE)
    tensors = {}
    for k, m, axis, b, c in rows.findall(first):
        k, m = int(k), int(m)
        for q, value in [(m, b), (-m, c)] if m else [(m, b)]:
            entry = tensors.setdefault((k, q), {'ito': [None]*3, 'eso': [None]*3})
            entry['ito']['XYZ'.index(axis)] = float(value)
    for k, q, axis, factor, value in rows.findall(second):
        entry = tensors[int(k), int(q)]
        entry['eso']['XYZ'.index(axis)] = float(value)
        if factor.strip():
            entry['k2'] = float(factor)
    if len(tensors) != 36 or any('k2' not in a or None in a['ito'] + a['eso']
                                for a in tensors.values()):
        raise ValueError('incomplete CoH2 moment tables')
    record['components'] = [[k, q, a['k2'], a['ito'], a['eso']]
                            for (k, q), a in sorted(tensors.items())]
    return record


def check_moment(record):
    """Relative ITO error by rank, printed conversion error and K² differences."""
    m = model(record)
    p = aniso.pseudospin(m, 0, 8)
    # Match signs with the printed axes, retaining full numerical precision.
    signs = np.sign(np.diag(p.axes.T @ np.array(record['axes']).T))
    p = aniso.pseudospin(m, 0, 8, axes=p.axes*signs)
    ours = p.moment_stevens(normalization='ito')
    scale, error, factors = {}, {}, {}
    conversion = 0.
    for k, q, k2, ito, eso in record['components']:
        ito, eso = np.array(ito), np.array(eso)
        scale[k] = max(scale.get(k, 0.), abs(ito).max())
        # The stored moment has the opposite sign to our Zeeman operator.
        error[k] = max(error.get(k, 0.), abs(ito + ours[k, q]).max())
        exact = aniso.ito_ratio(k, q)**2
        if abs(k2-exact) > 5.e-4:
            factors[k, q] = (k2, exact)
        conversion = max(conversion, abs(eso-np.sqrt(k2)*ito).max())
    return {k: float(error[k]/scale[k]) for k in scale}, float(conversion), factors


def direction_weights(data):
    """How ORCA prints M and applies zJ in the magnetization (docs/M3_ANISO.md)."""
    out = {}
    for name, ref in data['single'].items():
        m, zj = model(data['centers'][name[:2]]), -.12 if name.endswith('zj') else 0.
        diff = np.zeros(3)
        for v in ref['vectors']:
            n = np.array(v['direction'])
            for b, *vec, along in v['rows']:
                full = m.response(2., b*n, zj=zj).moment_mu_b
                other = weighted_mean_field(m, b, n, zj)
                diff = np.maximum(diff, [abs(full @ n - along), abs(other @ n - along),
                                         max(abs(other*n - vec))])
        out[name] = diff
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--collect', metavar='DIR')
    parser.add_argument('--ito', metavar='DIR')
    args = parser.parse_args()
    if args.ito:
        print('CoH2 moment control', check_moment(co_moment(args.ito)))
        return
    if args.collect:
        collect(args.collect)
    data = json.loads(DATA.read_text())
    for name, error in compare(data).items():
        print(f'{name:22s} max relative difference {error:.1e}')
    for name, (full, other, vector) in direction_weights(data).items():
        print(f'{name:22s} M along B (mu_B): mean field {full:.1e}, n-weighted {other:.1e}, '
              f'printed components as M_a n_a {vector:.1e}')
    print('CoH2 moment control', check_moment(json.loads(ITO.read_text())))


if __name__ == '__main__':
    main()
