"""Replay SINGLE/POLY_ANISO UBAR and independent FeCl4- population dynamics.

See docs/M3_MAGRELAX_PATHWAYS.md for the inputs and command sequence.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso_symmetry import _models
from benchmarks.aniso_zeeman import DATA as CUT, replay
from benchmarks.magrelax_fe import FIELD
from electrolites import aniso, aniso_giant_spin as gs, magrelax as mr

DATA = CUT.with_name('magrelax_pathways_orca7.json')
FE = CUT.with_name('magrelax_pathways_fe.json')
CASES = ('h', 'cl', 'hq', 'clq', 'h6', 'cl6', 'h8', 'cl8',
         'hp', 'clp', 'hpq', 'clpq', 'ax40', 'ax41', 'ax60', 'ax61', 'ax80', 'ax81')


def prepare(root, sources):
    archive = json.loads(DATA.read_text())
    files = [(sources/f'{stem}.CASSCF.anisofile').read_bytes() for stem in ('co', 'cobalt')]
    if [sha256(data).hexdigest() for data in files] != archive['sha256']:
        raise ValueError('expected the reference Co inputs')
    for name, row in archive['cases'].items():
        d = root/name
        d.mkdir(parents=True)
        (d/'deck.in').write_text(row['input'])
        if row['file'] is not None:
            target = 'aniso_1.input' if 'POLY' in row['input'] else 'co.CASSCF.anisofile'
            (d/target).write_bytes(files[row['file']])


def collect(root):
    """Preserve the native column headings, matrix labels and complex triplets."""
    hashes = replay()[0]['sha256']
    cases = {}
    for name in CASES:
        d = root/name
        deck = (d/'deck.in').read_text()
        status = int((d/'utility.status').read_text())
        text = (d/'utility.out').read_text()
        if status or deck.splitlines()[0][1:]+' ENDED  OK' not in text:
            raise ValueError(f'unexpected termination for {name}')
        path = d/('aniso_1.input' if 'POLY' in deck else 'co.CASSCF.anisofile')
        index = None if name.startswith('ax') else hashes.index(sha256(path.read_bytes()).hexdigest())
        table = text.split('Zeeman eigenstates:')[1]
        header = table.split('Matrix elements of the magnetic moment')[0]
        labels = re.findall(r'\d+[+-]', header.split('Mult.')[1].splitlines()[0])
        rows = [[float(y) for y in line.split('|')[1:-1] if y.strip()]
                for line in header.splitlines() if re.match(r'^\s*\d+\.', line)]
        data = [line.split('|') for line in table.splitlines() if re.search(r'\| mu_[XYZ] \|', line)]
        transitions = []
        for i in range(0, len(data), 3):
            triple = data[i:i+3]
            if len(triple) != 3 or any(x[1::2][:2] != triple[0][1::2][:2] for x in triple):
                raise ValueError('incomplete transition')
            left, right = (triple[0][k].strip('<> ') for k in (1, 3))
            axes = ''.join(x[2].strip()[-1] for x in triple)
            values = [list(map(float, x[4].split())) for x in triple]
            transitions.append([left, right, axes, values, float(triple[1][5])])
        cases[name] = dict(input=deck, status=status, file=index, labels=labels,
                           zeeman=rows, transitions=transitions)
    return dict(sha256=hashes, cases=cases)


def barrier(row, models):
    sizes = list(map(int, row['input'].split('MLTP\n')[1].splitlines()[1].split()))
    if row['file'] is None:
        dz = float(row['input'].split(' B B\n')[1].splitlines()[0].split()[3])
        m = gs.from_coefficients((sizes[0]-1)/2, {(2, 0): dz/3}, g=[2., 2.1, 3.]).model()
    else:
        m = models[row['file']]
        if 'POLY' in row['input']:
            b = gs.from_coefficients(1, {(2, 0): -.5, (2, 2): .15}, g=2).model()
            m = aniso.couple([aniso.Center(m, 4), aniso.Center(b, 3)],
                             [(0, 1, [-.23, -.19, -.32])], excited=False)
    return aniso.blocking_barrier(m, sizes), sizes


def compare(row, models):
    """Compare magnitudes immune to eigenvector phases and both pair orders."""
    b, sizes = barrier(row, models)
    e = [r[-1] for r in row['zeeman']]
    mu = [m for r in row['zeeman'] for m in r[:-1]]
    literal, outer = [], []
    # Electrolites lists positive moments first. ORCA's minus columns
    # hold the positive moments. Trim padding in narrower multiplets.
    for k, size in enumerate(sizes, 1):
        low = (max(sizes)-size)//2
        cols = row['labels'][low:low+size][::-1]
        literal.extend(f'{k}.{s}' for s in cols)
        outer.extend(f'{k}.{1+size//2-int(s[:-1])}{s[-1]}' for s in cols)
    errors = []
    for left, right, _, values, mean in row['transitions']:
        vals = np.linalg.norm(values, axis=1)
        i, j = outer.index(left), outer.index(right)
        a, z = literal.index(left), literal.index(right)
        errors.append([abs(vals-abs(b.components[:, a, z])).max(),
                       abs(vals-abs(b.components[:, i, j])).max(), abs(mean-b.mean[i, j])])
    return np.r_[max(abs(b.energies_cm-e)), max(abs(b.moments_mu_b+mu)), np.max(errors, axis=0)]


def fe_archive(path):
    model = mr.SpinPhononModel.load_npz(path)
    cases = []
    for t in (5., 10., 20.):
        r = model.rates(t, field=FIELD, min_gap=.001, shape='damped', fwhm=10.,
                        raman=mr.RamanGrid(0., 800., 800, backend='cpu'))
        q = mr.magnetic_pathways(r, 4.)
        pop = r.total
        mu = np.asarray(FIELD)/np.linalg.norm(FIELD) @ r.magnetic_moments
        cases.append(dict(temperature=t, energies_cm=pop.energies_cm.tolist(),
                          moment_mu_b=mu.tolist(), downhill=np.triu(pop.generator, 1).tolist(),
                          frequency=float(q.frequency), mean_s=float(q.mean_first_passage_s)))
    return dict(sha256=sha256(path.read_bytes()).hexdigest(), field=FIELD, cases=cases)


def fe_replay():
    times = []
    for case in json.loads(FE.read_text())['cases']:
        p = mr.population(case['energies_cm'], case['downhill'], case['temperature'])
        mu = np.asarray(case['moment_mu_b'])
        x = mr.pathways(p, np.flatnonzero(mu >= 4.), np.flatnonzero(mu <= -4.))
        np.testing.assert_allclose([x.frequency, x.mean_first_passage_s],
                                   [case['frequency'], case['mean_s']], rtol=2.e-12)
        print(p.temperature, x.frequency, x.mean_first_passage_s, x.transition_time_s,
              p.gap_time, x.routes(2))
        times.append(x.mean_first_passage_s)
    print('apparent activation, cm^-1', mr.activation_cm([5., 10., 20.], times))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare', type=Path)
    ap.add_argument('--sources', type=Path)
    ap.add_argument('--collect', type=Path)
    ap.add_argument('--fe', type=Path)
    args = ap.parse_args()
    if args.prepare:
        prepare(args.prepare, args.sources)
    else:
        if args.collect:
            DATA.write_text(json.dumps(collect(args.collect), separators=(',', ':'))+'\n')
        if args.fe:
            FE.write_text(json.dumps(fe_archive(args.fe), indent=2)+'\n')
        models = _models()
        print('name triples E mu literal outer mean')
        for name, row in json.loads(DATA.read_text())['cases'].items():
            print(name, len(row['transitions']), compare(row, models))
        fe_replay()
