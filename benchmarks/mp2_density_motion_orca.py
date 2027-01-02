"""Independent relaxed-density tests from native ORCA 7 MP2 field and geometry scans."""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from math import factorial
from pathlib import Path

import numpy as np
from pyscf import gto

from .displacement_motion_orca import SYSTEMS
from .eda_ghost_grid import density
from .eda_spin_endpoint import CONFIG
from .mp2_raman_orca import CASES as RAMAN
from .mp2_vcd_orca import SCF

DATA = Path(__file__).with_name('data')/'mp2_density_motion_orca7.json'
CASES = {k: (*r, 0) for k, r in RAMAN.items()}
for k in ('heh', 'co'):
    geom, charge = SYSTEMS[k]
    CASES[k] = (geom, 'def2-SVP', 0, charge)
CASES['co_fc'] = (CASES['co'][0], 'def2-SVP', 2, 0)
FIELD = np.array([-.36, .48, .8])
Z = np.array([-.25, .4, 1.25])
H = dict(field=.002, motion=.0005)
STRICT = SCF.replace(
    'TolE 1e-12 TolG 1e-8 TolErr 1e-9 TolX 1e-8 TolMaxP 1e-9 TolRMSP 1e-10',
    'TolE 5e-13 TolG 1e-10 TolErr 1e-11 TolX 1e-10 TolMaxP 1e-11 TolRMSP 1e-12')


def steps():
    yield 'base', 0
    for kind, ids in [('field', (1, 2, 3, 4, 6, 8)), ('motion', (1, 2, 4))]:
        for j in ids:
            yield kind, j
            yield kind, -j


def system(key):
    geom, basis, frozen, charge = CASES[key]
    mol = gto.M(atom=geom, charge=charge, basis=basis, verbose=0, unit='Bohr')
    v = np.random.default_rng(773).normal(size=(mol.natm, 3))
    return mol, frozen, v/np.linalg.norm(v)


def geometry(key, kind, k, *, field=None, make_system=system, spacing=H):
    m, frozen, v = make_system(key)
    scf = STRICT
    if kind == 'motion':
        m = m.set_geom_(m.atom_coords()+k*spacing[kind]*v, unit='Bohr', inplace=False)
    if kind == 'field':
        field = k
    if field:
        f = ','.join(f'{x:.10f}' for x in FIELD*field*spacing['field'])
        scf = scf.replace('%scf ', f'%scf EField {f} EFieldOrigin 0,0,0 ')
    core = 'FrozenCore' if frozen else 'NoFrozenCore'
    xyz = '\n'.join(m.atom_symbol(i)+' '+' '.join(f'{x:.14f}' for x in r)
                    for i, r in enumerate(m.atom_coords()))
    deck = (f'! MP2 NoRI {core} ExtremeSCF NoSOSCF NoSym NoAutoStart {m.basis} SP Bohrs\n'
            f'%maxcore 1400\n{scf}\n%mp2 Density relaxed end\n%method Z_Tol 1e-11 end\n'
            f'%elprop Polar false Dipole true Origin 0,0,0 Tol 1e-11 end\n'
            f'*xyz {m.charge} 1\n{xyz}\n*\n')
    return m, deck


def generate(folder, exe, workers, *, stencil=steps, make_input=geometry, cases=CASES):
    def run(args):
        key, kind, k = args
        p = folder/f'{key}-{kind}-{k}'
        p.mkdir(parents=True)
        (p/'calc.inp').write_text(make_input(key, kind, k)[1])
        (p/'calc.json.conf').write_text(json.dumps(CONFIG))
        for cmd, arg, log in ((exe, 'calc.inp', 'calc.out'),
                              (exe.with_name('orca_2json'), 'calc.gbw', 'export.log')):
            with (p/log).open('w') as out:
                subprocess.run([str(cmd), arg], cwd=p, check=True, timeout=600,
                               stdout=out, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, ((name, *step) for name in cases for step in stencil())))


def extract(folder, key, *, stencil=steps, make_input=geometry, make_system=system):
    from electrolites import eda_displacement as cd

    frozen = make_system(key)[1]
    rows = {}
    for kind, k in stencil():
        p = folder/f'{key}-{kind}-{k}'
        m, deck = make_input(key, kind, k)
        text = (p/'calc.out').read_text()
        fc = [int(b) for b in re.findall(r'Freezing NCore=(\d+) chemical core', text)]
        if ((p/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text or 'SCF NOT CONVERGED' in text
                or 'FINAL SINGLE POINT ENERGY' not in text or 'Relaxed density' not in text
                or (fc or [0]) != [2*frozen]):
            raise ValueError(f'unexpected input, version, frozen count or termination at {p}')
        printed = np.array([r.split() for r in re.findall(r'Total Dipole Moment\s+:([^\n]+)', text)],
                           dtype=float)
        if printed.shape != (3, 3):
            raise ValueError(f'missing dipoles at {p}')
        xyz = m.atom_coords()
        axis = (xyz[1]-xyz[0])/np.linalg.norm(xyz[1]-xyz[0])
        ref = m.atom_charges() @ xyz
        op = m.intor('int1e_r', 3)
        result = {}
        errors, counts = [], []
        for label, value in zip(('scfp', 'pmp2ur', 'pmp2re'), printed, strict=True):
            d = density(m, p/'calc.json', units='Bohrs', key=label)
            mu = ref-np.einsum('xij,ij->x', op, d)
            np.testing.assert_allclose(mu, value, atol=1.e-8, rtol=0., err_msg=str(p))
            errors.append(float(np.max(abs(mu-value))))
            g = cd.project(m, d, Z, axis=axis, origin=xyz[0])
            counts.append(float(abs(g.electrons-m.nelectron)))
            # Use the measured trace in the origin transformation. Rounding
            # of the exported AO matrices can make it slightly noninteger.
            dipole = (m.atom_charges() @ (xyz-xyz[0])) @ axis-g.first_moment
            total = m.atom_charges().sum()-g.electrons
            np.testing.assert_allclose(dipole, axis @ (mu-total*xyz[0]), atol=1.e-11, rtol=0.)
            result[label] = np.r_[g.charge, g.density, dipole].tolist()
        rows[f'{kind}{k}'] = dict(input=deck, check=max(errors), trace=max(counts), **result)
    return rows


def validate(data, key, *, stencil=steps, make_input=geometry):
    expected = set()
    for kind, k in stencil():
        name = f'{kind}{k}'
        expected.add(name)
        row = data[name]
        if (row['input'] != make_input(key, kind, k)[1] or not 0. <= row['check'] < 1.e-8
                or not 0. <= row['trace'] < 4.e-8):
            raise ValueError('changed inputs or damaged MP2 reference')
        for label in ('scfp', 'pmp2ur', 'pmp2re'):
            value = np.asarray(row[label])
            if value.shape != (7,) or not np.isfinite(value).all():
                raise ValueError('invalid profile')
    if set(data) != expected:
        raise ValueError('wrong stencil')


def difference(data, kind, degree, scale, *, label='pmp2re', correlation_only=False, spacing=H):
    """Differentiate signed profiles, with no division by a Cartesian component."""
    radius = 4 if kind == 'field' else 2
    nodes = np.arange(-radius, radius+1)
    rhs = np.zeros(len(nodes))
    rhs[degree] = factorial(degree)
    w = np.linalg.solve(nodes[None, :]**np.arange(len(nodes))[:, None], rhs)
    # Cancel the constant term before applying the antisymmetric weights.
    def get(k):
        row = data[f'{kind}{scale*k}' if k else 'base0']
        a = np.asarray(row[label])
        return a-row['scfp'] if correlation_only else a

    return w @ np.array([get(k)-get(0) for k in nodes])/(scale*spacing[kind])**degree


def project(profile, dipole):
    return np.concatenate([profile.charge, profile.density, dipole[..., None]], axis=-1)


def contract(array, n):
    for _ in range(n):
        array = np.tensordot(FIELD, array, axes=1)
    return array


def compare(key, data, gpu=False, correlation_only=False, *, make_input=geometry,
            solver=None, auxbasis=None, c_os=1., c_ss=1., make_system=system, spacing=H):
    from electrolites import mp2_density_motion as md

    from .mp2_vcd import solve
    from .spinor_raman import maximum

    validate(data, key, make_input=make_input)
    mol, frozen, v = make_system(key)
    mf = (solver or solve)(mol)
    if gpu:
        mf = mf.to_gpu()
    xyz = mol.atom_coords()
    kw = dict(frozen=frozen, correlation_only=correlation_only, auxbasis=auxbasis,
              c_os=c_os, c_ss=c_ss)
    r = md.kernel(mf, Z, v, bond=(0, 1), **kw)
    e = md.electric(mf, Z, order=3, origin=xyz[0], axis=xyz[1]-xyz[0], **kw)
    static = np.r_[r.reference.charge, r.reference.density]
    base = data['base0']
    expected = np.array(base['pmp2re'][:6])
    if correlation_only:
        expected -= base['scfp'][:6]
    stats = dict(key=key, gpu=gpu, correlation_only=correlation_only,
                 static=maximum(static-expected),
                 unrelaxed=maximum(np.array(base['pmp2ur'])-base['pmp2re']),
                 residual=max(r.residual, e.residual))

    def test(name, kind, ref, degree):
        a, b = [difference(data, kind, degree, k, correlation_only=correlation_only, spacing=spacing)
                for k in (1, 2)]
        stats[name] = dict(small=maximum(a-ref), large=maximum(b-ref), step=maximum(a-b),
                           size=maximum(ref), charge=maximum(b[:3]-ref[:3]),
                           density=maximum(b[3:6]-ref[3:6]), dipole=float(abs(b[-1]-ref[-1])))

    test('motion', 'motion', project(r.derivative, r.dipole)[0], 1)
    for j, name in enumerate(('first', 'second', 'third'), start=1):
        p = getattr(e, name)
        test(name, 'field', contract(project(p, -p.first_moment), j), j)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--correlation-only', action='store_true')
    parser.add_argument('--case', choices=CASES)
    args = parser.parse_args()
    if (args.run or args.save) and not args.folder:
        parser.error('specify a scratch --folder')
    if args.run:
        generate(args.folder, args.run.resolve(), args.workers)
    if args.folder:
        with ThreadPoolExecutor(args.workers) as pool:
            records = dict(zip(CASES, pool.map(lambda k: extract(args.folder, k), CASES),
                               strict=True))
        if args.save:
            args.save.write_text(json.dumps(records, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(DATA.read_text())
    for name in ([args.case] if args.case else CASES):
        res = compare(name, records[name], args.gpu, args.correlation_only)
        print(json.dumps(res, allow_nan=False), flush=True)
