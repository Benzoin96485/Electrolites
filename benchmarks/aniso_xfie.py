"""ORCA 7.0 XFIE along three axes and independent powder integration.

python -m benchmarks.aniso_xfie
python -m benchmarks.aniso_xfie --quadrature 34
python -m benchmarks.aniso_xfie --collect DIR

The input pair rotates the same CoH2 geometry about y. See docs/M3_ANISO_XFIE.md.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.aniso import model, numbers, read_datafile
from electrolites.aniso import GE, KB_CM, MOLAR, MUB_CM, SpinOrbitModel

DATA = Path(__file__).resolve().parent / 'data/aniso_xfie_orca7.json'


def read_table(path, settings, driver=True):
    """Use the temperature rows, then check both of the printed diagonal tables."""
    text = path.read_text()
    if (not re.search(r'SINGLE_ANISO ENDED +OK', text)
            or (driver and 'ORCA TERMINATED NORMALLY' not in text)):
        raise ValueError(f'incomplete calculation in {path.name}')
    block = text.partition('CALCULATION OF THE FIELD-DEPENDENT MAGNETIC SUSCEPTIBILITY')[2]
    if not block:
        raise ValueError('missing finite-field susceptibility table')
    field = float(re.search(r'Magnetic field strength: +(\S+) Tesla', block)[1])
    count = int(re.search(r'calculated in +(\d+) points', block)[1])
    table, diff, ratio = block.split('VAN VLECK SUSCEPTIBILITY TENSOR FOR THE')
    rows = [numbers(x) for x in table.splitlines() if re.match(r'^ +\| +\d+\.\d+ \|', x)]
    if not rows or any(len(r) != 5 for r in rows):
        raise ValueError('incomplete XFIE scalar table')

    first, last, n = re.search(r'\bTINT\s+(.+)', settings)[1].replace(',', ' ').split()
    expected = np.linspace(float(first), float(last), int(n))
    if len(rows) != len(expected) or not np.allclose(np.array(rows)[:, 0], expected, rtol=0, atol=5.1e-7):
        raise ValueError('XFIE temperatures disagree with TINT')
    f = float(re.search(r'\bXFIE\s+(\S+)', settings)[1])
    if abs(f-field) > 5.1e-7:
        raise ValueError('XFIE field strength disagrees with the input')

    def projections(tensor, key):
        if not tensor.splitlines()[0].strip().startswith(key):
            raise ValueError('unexpected tensor label')
        lines = [numbers(x.split('|')[1]) for x in tensor.splitlines()
                 if re.search(r'\| [XYZ]:', x)]
        values = np.array(lines).reshape(len(rows), 3, 3)
        if np.any(values*(1 - np.eye(3))):
            raise ValueError('the finite-field table has nonzero off-diagonals')
        return np.diagonal(values, axis1=1, axis2=2).tolist()

    return dict(field=field, header_count=count, temperatures=[r[0] for r in rows],
                chi_t=[r[2:] for r in rows], differential=projections(diff, 'X=dM/dH'),
                ratio=projections(ratio, 'X=M/H'))


def collect(root):
    records = {}
    for name in ['co', 'rot']:
        path = root / name
        data = path / 'co.CASSCF.anisofile'
        record = read_datafile(data, 40)
        settings = (path / 'co.inp').read_text()
        record.update(input=settings, table=read_table(path / 'co.out', settings),
                      sha256=hashlib.sha256(data.read_bytes()).hexdigest())
        records[name] = record
    # Optional native utility controls on exactly the original electronic file.
    control = root / 'control'
    for name in ['weak', 'seven', 'reversed', 'mean']:
        out = control / f'{name}.out'
        if out.exists():
            if ((control / 'co.CASSCF.anisofile').read_bytes()
                    != (root / 'co/co.CASSCF.anisofile').read_bytes()):
                raise ValueError('control uses different electronic data')
            settings = (control / f'{name}.in').read_text()
            records[name] = dict(input=settings, table=read_table(out, settings, driver=False))
    return records


def compare(m, table, zj=0.):
    """T times the longitudinal responses with separate Cartesian bias fields."""
    t, f = np.asarray(table['temperatures']), table['field']
    xyz = m.field_susceptibility(t, f, orientation='xyz', zj=zj)
    axes, restricted = [], []
    for n in np.eye(3):
        axes.append(m.field_susceptibility(t, f, orientation=n, zj=zj).chi_t)
        if zj:
            # Diagnostic only. Hold the Zeeman operator fixed and project the
            # spin entering both sides of the self-consistency equation.
            spin = n[:, None, None]*m.spin
            alt = SpinOrbitModel(m.energies_cm, spin, m.moment - GE*spin)
            restricted.append(alt.field_susceptibility(t, f, orientation=n, zj=zj).chi_t)
    ref = np.array(table['chi_t'])
    ref_axes = np.stack([table['differential'], table['ratio']], axis=-1)
    error = np.max(abs(xyz.chi_t / ref - 1), axis=0)
    components = np.max(abs(np.stack(axes, axis=1)[:, :, 1:] - ref_axes))
    alternative = np.max(abs(np.mean(restricted, axis=0) / ref - 1), axis=0) if zj else None
    return error, components, alternative


def quadrature(m, t, b, k, step=.001):
    """Product integration of the Zeeman moment and its five-point derivative at zJ=0."""
    u, w = np.polynomial.legendre.leggauss(k)
    phi = np.arange(2*k)*np.pi/k
    radial = np.sqrt(1-u*u)[:, None]
    points = np.stack([radial*np.cos(phi), radial*np.sin(phi),
                       np.broadcast_to(u[:, None], (k, 2*k))], axis=-1).reshape(-1, 3)
    weights = np.repeat(w, 2*k)/(4*k)
    fields = b + step*np.arange(-2, 3)
    total = np.zeros(5)
    for i in range(0, len(points), 24):
        n = points[i:i+24]
        op = np.einsum('na,aij->nij', n, m.moment)
        h = np.diag(m.energies_cm) + MUB_CM*fields[:, None, None, None]*op
        e, v = np.linalg.eigh(h)
        p = np.exp(-(e-e[:, :, :1])/(KB_CM*t))
        p /= p.sum(axis=-1, keepdims=True)
        moments = -(v.conj().swapaxes(-1, -2) @ op @ v).diagonal(axis1=-2, axis2=-1).real
        total += np.einsum('kni,kni,n->k', moments, p, weights[i:i+24])
    deriv = np.dot([1., -8., 0., 8., -1.], total)/(12*step)
    return MOLAR*t*np.array([deriv, total[2]/b])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--quadrature', type=int, metavar='N')
    args = parser.parse_args()
    data = collect(args.collect) if args.collect else json.loads(DATA.read_text())
    for name, row in data.items():
        m = model(row if name in ('co', 'rot') else data['co'])
        table = row['table']
        error, components, alt = compare(m, table, zj=-.12 if name == 'mean' else 0.)
        print(name, 'header/actual points', table['header_count'], len(table['temperatures']),
              'max relative errors (zero, dM/dB, M/B)', error, 'axis max absolute', components)
        if alt is not None:
            print('projected mean-field diagnostic relative errors', alt)
        if name in ('co', 'rot'):
            t, f = table['temperatures'][0], table['field']
            powder = m.field_susceptibility(t, f, order=53).chi_t
            print('native', table['chi_t'][0], 'powder', powder)
            if args.quadrature:
                check = quadrature(m, t, f, args.quadrature)
                print('product quadrature', check, 'delta', check-powder[1:])
    rot = Rotation.from_euler('y', 45., degrees=True).as_matrix()
    m = model(data['co'])
    for orient in ['xyz', 'powder']:
        both = [x.field_susceptibility(5., 3., orientation=orient, order=53).chi_t
                for x in (m, m.rotated(rot))]
        print(orient, 'exact operator rotation delta', both[1]-both[0])


if __name__ == '__main__':
    main()
