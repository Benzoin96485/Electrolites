"""Magnetic INS of copper acetate and a (Mn4)2 dimer. See docs/M3_ANISO_INS.md."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.data import nist

from benchmarks.aniso import DATA as ROOT
from electrolites import aniso, aniso_giant_spin as gs, aniso_ins as ins

DATA = ROOT.with_name('aniso_ins_orca7.json')
COEFFICIENTS = [.0232, 34.9686, .4023, 11.5640, .5882, 3.8428, -.0137]
SEPARATION = 2.614
BONDS = {'af': -298., 'half': -149., 'ferro': 298., 'zero': 0.,
         'diagonal': [-312., -278., -298.]}


def copper_sites():
    s = aniso._spin(.5)
    m = aniso.SpinOrbitModel(np.zeros(2), s, (2.-aniso.GE)*s)
    return [aniso.Center(m, 2, [0., 0., z/nist.BOHR]) for z in [0., SEPARATION]]


def copper(bond=-298., field=(0., 0., 0.)):
    return ins.Scattering.from_centers(copper_sites(), [(0, 1, bond)], field=field)


def radial(q):
    return ins.form_factor(q, COEFFICIENTS)


def manganese(pressure):
    """Two effective S=9/2 subunits. Input fitted parameters in micro-eV."""
    d = -62.2-.037*pressure
    b40 = -.0071+.000022*pressure
    exchange = 7.3+.20*pressure
    unit = .001/ins.MEV_PER_CM
    m = gs.from_coefficients(4.5, {(2, 0): d*unit/3, (4, 0): b40*unit}, g=2.).model()
    # Only the self terms are used below. No subunit positions are fitted.
    sites = [aniso.Center(m, 10, np.zeros(3))]*2
    return ins.Scattering.from_centers(sites, [(0, 1, -exchange*unit)])


def self_lines(model, t):
    """Sum self contributions for two equivalent sites, excluding interference."""
    r = model.powder(0., t, factors=[1., 0.])
    return r.transfer_mev, 2*r.intensity_mu_b2[0]


def deck(j):
    edge = f'PAIR\n 1\n 1 2 {j}' if np.isscalar(j) else 'LIN3\n 1\n 1 2 '+' '.join(map(str, j))
    return f"""&POLY_ANISO
NNEQ
 2 F
 1 1
 2 2
 B B
 2.0 2.0 2.0 0.0 0.0
 2.0 2.0 2.0 0.0 0.0
{edge}
TINT
 77.0 300.0 3
HINT
 0.01 0.1 2
TMAG
 1 77.0
PRLV
 3
End of Input
"""


def native(path):
    exe = Path(os.environ['ORCA_PATH'])/'otool_poly_aniso'
    archive = dict(sha256=sha256(exe.read_bytes()).hexdigest(), cases={})
    for name, j in BONDS.items():
        d = path/name
        d.mkdir(parents=True)
        (d/'poly.in').write_text(deck(j))
        # This build rewinds unit 5. A pipe gives a Fortran illegal seek.
        with (d/'poly.in').open() as stdin:
            run = subprocess.run([str(exe)], cwd=d, stdin=stdin, capture_output=True, text=True)
        (d/'poly.out').write_text(run.stdout)
        (d/'poly.err').write_text(run.stderr)
        (d/'poly.status').write_text(str(run.returncode)+'\n')
        text = run.stdout
        if run.returncode or 'POLY_ANISO ENDED  OK' not in text:
            raise RuntimeError(f'incomplete POLY_ANISO calculation in {d}')
        table = text.split('EigenValues of the Magnetic Interaction')[1].split('EigenVectors')[0]
        energies = [float(s.split('|')[-2]) for s in table.splitlines()
                    if re.match(r'^\s+\d+\s+\|', s)]
        table = text.split('EigenVectors of the Total Magnetic Interaction')[1].split('POPULATION ANALYSIS')[0]
        u = np.zeros((4, 4, 2))
        for line in table.splitlines():
            if re.match(r'^\s*<\s+\d+\s+\d+\|', line):
                cells = line.split('|')
                i, k = map(int, cells[0].replace('<', '').split())
                u[2*(i-1)+(k-1)] = [list(map(float, s.split())) for s in cells[1:-1]]
        if len(energies) != 4 or np.any(np.linalg.norm(u, axis=(1, 2)) < .99):
            raise ValueError('incomplete four-state table')
        archive['cases'][name] = dict(input=deck(j), status=run.returncode,
                                       energies_cm=energies, vectors=u.tolist())
    (path/DATA.name).write_text(json.dumps(archive, indent=2)+'\n')


def compare():
    """Use the printed product-state eigenvectors, without diagonalizing H."""
    data = json.loads(DATA.read_text())
    s = .5*np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    m = -2*np.stack((np.kron(s, np.eye(2)), np.kron(np.eye(2), s)))
    for name, j in BONDS.items():
        row = data['cases'][name]
        if row['input'] != deck(j) or row['status']:
            raise ValueError('unexpected native record')
        x = np.asarray(row['vectors'])
        u = x[:, :, 0]+1j*x[:, :, 1]
        np.testing.assert_allclose(u.conj().T @ u, np.eye(4), rtol=0., atol=3.e-9)
        positions = [site.position for site in copper_sites()]
        printed = ins.Scattering(row['energies_cm'], u.conj().T @ m @ u, positions)
        calc = copper(j)
        reference = printed.powder([0., .6, 1.8, 3.5], 77., elastic=True)
        test = calc.powder([0., .6, 1.8, 3.5], 77., elastic=True)
        yield name, max(abs(calc.energies_cm-printed.energies_cm)), abs(
            test.intensity_mu_b2-reference.intensity_mu_b2).max()


def report():
    cu = copper()
    print('Cu loss meV', cu.levels_cm[1]*ins.MEV_PER_CM)
    for t in (77., 300.):
        r = cu.powder([.5, 1., 2., 4.], t, factors=radial)
        print('Cu', t, r.populations, r.cross_section(80.)[:, -1])
    q = np.pi/SEPARATION
    print('Cu along/perpendicular at Qd=pi', cu.crystal([[0, 0, q], [q, 0, 0]], 0.).intensity_mu_b2[:, -1])
    for p in (0., 17.):
        mn = manganese(p)
        for t in (0., 3.5, 19.):
            loss, weight = self_lines(mn, t)
            hot = np.where((loss > .1) & (weight > .01))[0]
            keep = hot[np.argsort(-weight[hot])[:6]]
            print('Mn pressure, T', p, t, 'self contributions', np.c_[loss[keep], weight[keep]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--native', type=Path)
    args = ap.parse_args()
    if args.native:
        native(args.native)
    else:
        for item in compare():
            print(*item)
        report()
