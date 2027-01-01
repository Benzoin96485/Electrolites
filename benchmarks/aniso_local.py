"""POLY_ANISO site moments and independent perturbations. See M3_POLY_ANISO_LOCAL.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.special import logsumexp

from benchmarks.aniso import numbers
from benchmarks.aniso_zeeman import DATA as CUT, model, replay
from electrolites import aniso
from electrolites.aniso_local import Cluster

DATA = CUT.with_name('aniso_local_orca7.json')
PAIRS = ('af', 'f', 'flip', 'lin3', 'dip', 'eight', 'g', 'g4', 'nozeem',
         'j8', 'weak', 'hi', 'low', 'analytic', 'axial', 'mixed')
STEPS = (-2, -1, 1, 2)
FIELDS = np.linspace(.25, 5.75, 6)
TEMPS = (2.5, 8.5)
Z = np.array([0., 0., 1.])


def _pair(path, text):
    n = 8 if path.name.endswith('_eight') else 4
    e = text.split('EigenValues of the Magnetic Interaction')[1].split('EigenVectors')[0]
    energy = [numbers(x)[-2] for x in e.splitlines() if re.match(r'^\s+\d+\s+\|', x)]
    if len(energy) != n:
        raise ValueError('incomplete eigenvalue table')
    # The first site varies fastest in the native product basis.
    rows = [x for x in text.splitlines() if x.startswith('< ')]
    labels = [(i+1, j+1) for j in range(2) for i in range(n//2)]
    if [tuple(map(int, x.split('|')[0][1:].split())) for x in rows] != labels*(n//4):
        raise ValueError('unexpected product ordering')
    vectors = np.array([numbers(x) for x in rows]).reshape(-1, 2, n//2, 4, 2)
    vectors = vectors.transpose(2, 1, 0, 3, 4).reshape(n, n, 2)
    pop = text.split('POPULATION ANALYSIS')[1].split('EXPECTATION VALUES')[0]
    pops = np.array([numbers(x) for x in pop.splitlines() if re.match(r'^\s+\d+\s+\|', x)])
    pops = pops.reshape(n, n//2, 2)
    site = []
    for section in ('MAGNETIC MOMENT (M=-L-2S)', 'ORBITAL MOMENT (L)'):
        lines = text.split(section, 1)[1].splitlines()
        values = [numbers(x) for x in lines if '|' in x and len(numbers(x)) == 8][:n*2]
        v = np.array(values).reshape(n, 2, 2, 4)
        np.testing.assert_allclose(np.linalg.norm(v[..., :3], axis=-1), v[..., 3], atol=1.4e-5)
        site.append(v[..., :3])
    row = dict(energy=energy, vectors=vectors.tolist(), population=pops.tolist(),
               moments=np.concatenate(site, axis=2).tolist())
    if path.name in ('p_g', 'p_g4'):
        axis = next(x for x in text.splitlines() if ' gZ =' in x and '| Zm |' in x)
        row['axis'] = numbers(axis)[-3:]
    if path.name in ('p_af', 'p_analytic', 'p_eight', 'p_dip', 'p_mixed'):
        lines = text.splitlines()
        dirs, table = [], []
        for i, line in enumerate(lines):
            if 'Magnetization Vector' in line:
                dirs.append(numbers(' '.join(lines[i-5:i-2])))
                rows = np.array([numbers(x) for x in lines[i+2:i+8]])
                np.testing.assert_allclose(rows[:, 0], FIELDS)
                np.testing.assert_allclose(numbers(lines[i-2]), [TEMPS[(len(dirs)-1)//6]])
                table.append(rows[:, 1:])
        dirs = np.array(dirs).reshape(2, 6, 3)
        np.testing.assert_allclose(dirs[0], dirs[1])
        np.testing.assert_allclose(dirs[0, 2:4], dirs[0, 4:6])
        row.update(directions=dirs[0].tolist(), mvec=np.array(table).reshape(2, 6, 6, 4).tolist())
    return row


def collect(root):
    archive, _ = replay()
    cases = {}
    names = ['p_'+name for name in PAIRS] + ['p_lin9', 'p_diag', 'mixed_sym',
                                             'mixed_sym_fix', 'analytic']
    names += ['slope_'+name for name in ('af', 'eight', 'analytic', 'axial')]
    names += [f'cal_{key}_{i}' for key in ('g0', 'g1', 'j') for i in STEPS]
    for name in names:
        path = root / 'native' / name
        text = (path / 'poly.out').read_text()
        err = (path / 'poly.err').read_text()
        status = int((path / 'poly.status').read_text())
        inp = (path / 'poly.in').read_text()
        files = sorted(path.glob('aniso_*.input'))
        hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
        idx = [archive['sha256'].index(digest) for digest in hashes]
        if (' B B' in inp and idx or ' A B' in inp and idx != [0]
                or ' 2 T' in inp and idx != ([1, 0] if name == 'p_flip' else [0, 1])):
            raise ValueError('unexpected electronic data')
        row = cases[name] = dict(input=inp, files=idx, status=status)
        ok = 'POLY_ANISO ENDED  OK' in text
        if name in ('p_lin9', 'p_diag'):
            if ok or status != 2 or 'Expected REAL for item 1' not in err or 'input_process.f90' not in err:
                raise ValueError('unexpected LIN9 behavior')
            continue
        if name == 'mixed_sym':
            if ok or status != 128 or 'INPUT ERROR' not in text or 'STOP 128' not in err:
                raise ValueError('unexpected NNEQ behavior')
            continue
        if name == 'analytic':
            if ok or status or '|E/D| for center  1 > 1/3' not in text:
                raise ValueError('unexpected analytic NNEQ behavior')
            continue
        if not ok or status:
            raise ValueError(f'unsuccessful run {name}')
        if name == 'mixed_sym_fix':
            continue
        if name.startswith('slope_'):
            parent = cases['p_'+name[6:]]
            if parent['moments'] != _pair(path, text)['moments']:
                raise ValueError('site table changed when requesting a new field grid')
            directions, energies = [], []
            for i in (1, 2):
                f = path / f'zeeman_energy_{i:03d}.dat'
                direction = f.read_text().splitlines()[0].split(':')[1].split()
                directions.append([float(x) for x in direction])
                z = np.loadtxt(f)
                np.testing.assert_allclose(z[:, 0], .01 + np.arange(-2, 3)*1.e-5, atol=1.e-12)
                energies.append(z[:, 1:].tolist())
            np.testing.assert_allclose(directions[0], -np.array(directions[1]))
            row.update(axis=directions[0], energies=energies)
            continue
        if name.startswith('p_'):
            row.update(_pair(path, text))
        if name.startswith('cal_j_'):
            row['energy'] = _pair(path, text)['energy']
        if name != 'p_nozeem':
            z = np.loadtxt(path / 'zeeman_energy_001.dat')
            np.testing.assert_allclose(z[:, 0], FIELDS)
            row['zeeman'] = z[:, 1:].tolist()
    if cases['mixed_sym']['input'].replace('2.3 2.3 2.3', '2.3 2.3 2.3 0.0 0.0') != cases['mixed_sym_fix']['input']:
        raise ValueError('unexpected change to NNEQ control')
    return dict(sha256=archive['sha256'], cases=cases)


def _half(g):
    spin = aniso._spin(.5)
    return aniso.SpinOrbitModel(np.zeros(2), spin, (np.broadcast_to(g, 3)-aniso.GE)[:, None, None]*spin)


def system(row, models):
    s = row['input']
    local = [models[i] for i in row['files']]
    if len(local) != 2:
        if ' B B' in s:
            local.append(_half([float(x) for x in s.split(' B B\n')[1].splitlines()[0].split()[:3]]))
        local.append(_half(2.3))
    dims = [int(x) for x in s.split('NNEQ\n')[1].splitlines()[2].split()]
    pos = [None, None]
    if '\nCOOR\n' in s:
        pos = np.array([x.split() for x in s.split('\nCOOR\n')[1].splitlines()[:2]], float)/aniso.nist.BOHR
    centers = [aniso.Center(m, n, r) for m, n, r in zip(local, dims, pos, strict=True)]
    j = numbers(re.search(r'^(?:PAIR|LIN3)\s+1\s+(.+)', s, re.M)[1])
    return Cluster(centers, [(0, 1, j[0] if len(j) == 1 else j)], dipolar=pos[0] is not None)


def _observables(m, spin):
    # The orbital column uses the free electron g despite the rounded label.
    orbital = -m-aniso.GE*spin
    return np.stack((m, spin, orbital, orbital+spin), axis=-2)


def state_checks(c, row):
    u = np.array(row['vectors']) @ np.array([1., 1j])
    e = np.array(row['energy'])
    ref = np.array(row['moments'])
    np.testing.assert_allclose(u.conj().T @ u, np.eye(len(e)), atol=4.e-9)
    stats = dict(energy=abs(np.linalg.eigvalsh(c.h0_cm)-e).max(),
                 residual=abs(c.h0_cm @ u-u*e).max())
    # Independent check using only the printed native coefficients and the
    # two isolated-site matrices. No diagonalization or thermal response.
    z = u.T.reshape(len(e), *c.dims)
    direct, pop = [], np.zeros_like(row['population'])
    for i, m in enumerate(c._models):
        coeff = z if i == 0 else z.transpose(0, 2, 1)
        rho = coeff @ coeff.conj().swapaxes(1, 2)
        pop[:, :c.dims[i], i] = np.diagonal(rho, axis1=1, axis2=2).real
        op = _observables(-m.moment.transpose(1, 2, 0), m.spin.transpose(1, 2, 0))
        direct.append(np.einsum('kij,jiba->kba', rho, op).real)
    direct = np.stack(direct, axis=1)
    stats['population'] = abs(pop-row['population']).max()
    m, spin, orbital = (ref[:, :, j] for j in range(3))
    stats['label'] = abs(m+orbital+2*spin).max()
    stats['ge'] = abs(m+orbital+aniso.GE*spin).max()
    stats['zero_vs_ref'] = abs(direct[:, :, 0]-m).max()
    states = c.states()
    if len(states.sizes) == len(e):
        stats['zero_check'] = abs(direct[:, :, 0]-states.moment_mu_b).max()
    # In the isotropic test the triplet is not split. Choose z explicitly.
    n = Z if len(states.sizes) < len(e) else c.principal_axis()
    probe = c.states(.01*n)
    obs = _observables(probe.moment_mu_b, probe.spin)
    stats['probe_m'] = abs(obs[:, :, 0]-ref[:, :, 0]).max()
    stats['probe_all'] = abs(obs-ref).max()
    stats['count'] = ref.size
    if 'axis' in row:
        v = c.principal_axis(size=4 if 'MLTP\n 1\n 4' in row['input'] else 2)
        stats['axis'] = abs(v-row['axis']).max()
    return stats


def compare(saved):
    archive, co = replay()
    if saved['sha256'] != archive['sha256']:
        raise ValueError('unexpected archived model')
    models = [model(co), model(archive['cobalt'])]
    for name in PAIRS:
        row = saved['cases']['p_'+name]
        c = system(row, models)
        stats = state_checks(c, row)
        if 'zeeman' in row:
            en = np.array([c._solve(b*Z)[1] for b in FIELDS])-np.linalg.eigvalsh(c.h0_cm)[0]
            stats['zeeman'] = abs(en-row['zeeman']).max()
        if 'mvec' in row:
            obs = []
            for t in TEMPS:
                for n in np.array(row['directions']):
                    for b in FIELDS:
                        m = c.response(t, b*n).moment_mu_b.sum(axis=0)
                        obs.append([*(m*n), m @ n])
            stats['mvec'] = abs(np.array(obs)-np.array(row['mvec']).reshape(-1, 4)).max()
        yield name, stats


def field_slopes(saved):
    """Independent of any electronic matrices. Differentiate native energies."""
    cases = saved['cases']
    for name in ('af', 'eight', 'analytic', 'axial'):
        row = cases['slope_'+name]
        m = np.array(cases['p_'+name]['moments'])[:, :, 0].sum(axis=1)
        projection = m @ row['axis']
        # Reverse the probe together with the moment when reversing the field.
        slopes = np.array([1., -8., 0., 8., -1.]) @ np.array(row['energies'])/(12.e-5)
        yield name, slopes.size, abs(-slopes/aniso.MUB_CM-projection).max()


def perturbations(saved):
    archive, co = replay()
    models = [model(co), model(archive['cobalt'])]
    cases = saved['cases']
    for key in ('g0', 'g1', 'j'):
        row = cases['p_af' if key == 'j' else 'p_analytic']
        c = system(row, models)
        errors = []
        for temp in TEMPS:
            kt = aniso.KB_CM*temp
            free = []
            for step in STEPS:
                r = cases[f'cal_{key}_{step}']
                e = np.array(r['zeeman'])
                # Restore the parameter-dependent zero-field ground energy
                # for the real pair. It is fixed for the g perturbations.
                e += r['energy'][0] if 'energy' in r else 0.
                free.append(-kt*logsumexp(-e/kt, axis=1))
            slope = np.array([1., -8., 8., -1.]) @ np.array(free)/(.002*12)
            for b, d in zip(FIELDS, slope):
                response = c.response(temp, b*Z)
                if key == 'j':
                    errors.append(d-np.trace(response.exchange_gradient(0, 1)))
                else:
                    i = int(key[1])
                    errors.append(-d*(2.1+.2*i)/(b*aniso.MUB_CM)-response.moment_mu_b[i, 2])
        yield key, np.max(np.abs(errors))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collect', type=Path)
    args = ap.parse_args()
    if args.collect:
        DATA.write_text(json.dumps(collect(args.collect), separators=(',', ':'), allow_nan=False)+'\n')
    saved = json.loads(DATA.read_text())
    for key, result in compare(saved):
        print(key, ' '.join(f'{k}={v:.5g}' for k, v in result.items()))
    print(dict(perturbations(saved)))
    print(list(field_slopes(saved)))
