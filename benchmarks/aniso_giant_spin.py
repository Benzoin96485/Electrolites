"""Native SINGLE_ANISO rank and field controls. See M3_ANISO_GIANT_SPIN.md."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.aniso_zeeman import DATA as CUT, model, replay
from benchmarks.aniso_zeem import _success
from electrolites import aniso, aniso_giant_spin as gs

DATA = CUT.with_name('aniso_giant_spin_orca7.json')
SIZES = (4, 6, 8, 10, 12)
SPECIES = ('co', 'cobalt')
DIRECTIONS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 3], [2, 1, -1]])
FIELDS = np.linspace(.125, 15.125, 7)


def settings(size):
    directions = '\n'.join(' '+' '.join(map(str, v)) for v in DIRECTIONS)
    return f"""&SINGLE_ANISO
DATA
 co.CASSCF.anisofile
MLTP
 1
 {size}
TINT
 5.0 20.0 3
HINT
 0.125 15.125 7
TMAG
 2 4.5 11.7
NCUT
 {size}
ZEEM
 {len(DIRECTIONS)}
{directions}
PRLV
 2
XFIE
 0.0
End Of Input
"""


def _check(source, digest):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('unexpected electronic data')
    return data


def prepare(root, sources):
    archive, _ = replay()
    for species, digest in zip(SPECIES, archive['sha256'], strict=True):
        data = _check(sources/f'{species}.CASSCF.anisofile', digest)
        for size in SIZES:
            path = root/f'{species}{size}'
            path.mkdir(parents=True, exist_ok=False)
            (path/'co.CASSCF.anisofile').write_bytes(data)
            (path/'co.anisoinp').write_text(settings(size))


def _terms(block, size, magnetic, ito):
    d = 3 if magnetic else 1
    rows = {}
    for line in block.splitlines():
        if not re.match(r'^ *\d+ *\| *-?\d+ *\|', line):
            continue
        words = [s.strip() for s in line.split('|')]
        k, q = map(int, words[:2])
        i = 'XYZ'.index(words[2]) if magnetic else 0
        b, c = words[-3:-1]
        if ito:
            rows[k, q, i] = float(b)
            if q:
                rows[k, -q, i] = float(c)
        else:
            rows[k, q, i] = float(c)
    values = []
    for k in range(1 if magnetic else 2, size, 2):
        for q in range(-k, k+1):
            values.append([k, q] + [rows[k, q, i] for i in range(d)])
    if len(rows) != len(values)*d or not np.isfinite(values).all():
        raise ValueError('incomplete coefficient table')
    return values


def collect(root):
    archive, _ = replay()
    result = dict(sha256=archive['sha256'], cases={})
    for species, digest in zip(SPECIES, archive['sha256'], strict=True):
        for size in SIZES:
            name = f'{species}{size}'
            path = root/name
            _check(path/'co.CASSCF.anisofile', digest)
            if _success(path, 'utility') != size or (path/'co.anisoinp').read_text() != settings(size):
                raise ValueError('unexpected multiplet or input')
            text = (path/'utility.out').read_text()
            axes = np.array([line.split() for line in re.findall(
                r'^ g[XYZ] = +\S+ \| [XYZ]m \|([^|]+)\|', text, re.M)], float).T
            if axes.shape != (3, 3) or abs(np.linalg.det(axes)-1.) > 3.e-6:
                raise ValueError('missing or invalid axes')
            magnetic, zfs = text.split('DECOMPOSITION OF THE ZERO-FIELD SPLITTING')
            ma, mb = magnetic.split('Mu_i = SUM_{n,m}')[1].split('Mu_i = SUM_{k,q}')
            ha, hb = zfs.split('ZFS = SUM_{n,m}')[1].split('ZFS = SUM_{k,q}')
            hb = hb.split('****')[0]
            levels = []
            for j, direction in enumerate(DIRECTIONS, 1):
                f = path/f'zeeman_energy_{j:03d}.dat'
                actual = np.array(f.read_text().splitlines()[0].split(':')[1].split(), float)
                np.testing.assert_allclose(actual, direction/np.linalg.norm(direction), atol=1.e-14)
                table = np.loadtxt(f)
                if table.shape != (len(FIELDS), size+1) or not np.isfinite(table).all():
                    raise ValueError('incomplete ZEEM table')
                np.testing.assert_array_equal(table[:, 0], FIELDS)
                levels.append(table[:, 1:].tolist())
            result['cases'][name] = dict(axes=axes.tolist(), input=settings(size), levels=levels,
                                         mu_ito=_terms(ma, size, True, True),
                                         mu_eso=_terms(mb, size, True, False),
                                         h_ito=_terms(ha, size, False, True),
                                         h_eso=_terms(hb, size, False, False))
    return result


def native(case, kind='ito', axes=None):
    if axes is None:
        u, _, vh = np.linalg.svd(case['axes'])
        axes = u @ vh
    size = len(case['levels'][0][0])
    return gs.from_coefficients(
        (size-1)/2, {(k, q): b for k, q, b in case['h_'+kind]},
        {(k, q): -np.array(v) for k, q, *v in case['mu_'+kind]},
        normalization='stevens' if kind == 'eso' else kind, axes=axes)


def fields():
    dirs = DIRECTIONS/np.linalg.norm(DIRECTIONS, axis=1)[:, None]
    return dirs[:, None]*FIELDS[None, :, None]


def energy(m):
    h = np.diag(m.energies_cm)+aniso.MUB_CM*np.einsum('...a,aij->...ij', fields(), m.moment)
    return np.linalg.eigvalsh(h)


def compare(records):
    """Compare projected and native energy grids. Strengths use one oblique B."""
    from electrolites.aniso_cw_epr import lines

    archive, co = replay()
    if archive['sha256'] != records['sha256']:
        raise ValueError('mismatched SOC files')
    for species, source in zip(SPECIES, [co, archive['cobalt']], strict=True):
        system = model(source)
        exact = energy(system)
        for size in SIZES:
            name = f'{species}{size}'
            row = records['cases'][name]
            low = system.truncated(size)
            reference = energy(low)
            ito, eso = native(row), native(row, 'eso')
            # This finite-precision electronic input can have weak X links.
            p = aniso.pseudospin(system, size=size)
            projected = gs.from_pseudospin(p, tolerance=1.e-5)
            models = dict(ito=ito, eso=eso, projected=projected, d=ito.truncated(zfs_rank=2),
                          g=ito.truncated(moment_rank=1), dg=ito.truncated(zfs_rank=2, moment_rank=1))
            sticks = lines(low, 5.125, 4.5, orientation=DIRECTIONS[3])
            error = {'native': abs(reference-row['levels']).max()}
            strength = {}
            for key, high in models.items():
                approx = high.model()
                error[key] = abs(reference-energy(approx)).max()
                probe = lines(approx, 5.125, 4.5, orientation=DIRECTIONS[3])
                strength[key] = abs(probe.strength_mu_b2-sticks.strength_mu_b2).max()
            error['outside'] = abs(exact[..., :size]-reference).max()
            z = gs.isolation(system, 0, size, fields())
            if not np.all(z.isolated):
                raise ValueError('unexpected intruder')
            if np.any(abs(exact[..., :size]-reference) > z.level_error_bound_cm[..., None]+1.e-10):
                raise ValueError('projection bound exceeded')
            yield name, error, strength


def mn12():
    """Mn12-acetate INS fits I and II. Report first band center in GHz."""
    from scipy.constants import c, e, h
    from electrolites.aniso_cw_epr import lines

    unit = 1.e-3*e/(h*c*100)
    for b44, rhombic in [(-3.2e-6, .00068), (5.1e-6, .00053)]:
        sample = gs.from_coefficients(
            10, {(2, 0): -.057*unit/3, (2, 2): rhombic*unit, (4, 0): -2.78e-6*unit,
                 (4, 4): b44*unit}, g=2.)
        for approx in (sample, sample.truncated(zfs_rank=2)):
            sticks = lines(approx.model(), 0., 2.1, orientation=(0, 0, 1))
            idx = (sticks.initial < 2) & (sticks.final >= 2) & (sticks.final < 4)
            yield np.average(sticks.frequency_ghz[idx], weights=sticks.weight_mu_b2[idx])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--collect', type=Path)
    group.add_argument('--prepare', type=Path)
    ap.add_argument('--sources', type=Path)
    args = ap.parse_args()
    if args.prepare:
        if not args.sources:
            ap.error('--prepare needs --sources')
        prepare(args.prepare, args.sources)
    else:
        if args.collect:
            rows = collect(args.collect)
            DATA.write_text(json.dumps(rows, separators=(',', ':'), allow_nan=False)+'\n')
        print('Max level errors (cm^-1), then max strength errors (mu_B^2)')
        for i, (label, energies, weights) in enumerate(compare(json.loads(DATA.read_text()))):
            if not i:
                print('case', *energies, '|', *weights)
            print(label, *(f'{x:.5g}' for x in energies.values()), '|',
                  *(f'{x:.5g}' for x in weights.values()))
        print('Mn12 I, II full / quadratic (GHz)', *mn12())
