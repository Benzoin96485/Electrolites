"""Two solute potentials against 24 water C-PCM displacements of high-spin FeF3.

The archive stores the upper triangles and printed surface potentials and
charges. Full Gaussian widths, weights and switches occur once per geometry.
The magnetic mirror below is a diagnostic of ORCA 7.0.0's printed matrix.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf.solvent.pcm import modified_Bondi
from scipy.spatial.distance import cdist

from benchmarks import electric_pc_grad as ref
from benchmarks import scalar_pcm_grad as native
from electrolites import scalar_point_potential as point

ARCHIVE = Path(__file__).parent / 'data/scalar_cpcm_orca7.npz'
MODELS = ('nr0', 'dkh22', 'dkh22_gauss', 'x2c2')
EPS = 80.151
RADII = np.array([2.4, 1.764])/ref.lib.param.BOHR
FACTOR = 1.-1./EPS
TRI = np.triu_indices(3)


def deck(case, i, n=110):
    text = ref.deck('iron', case, i)
    return text.replace('! UHF ', '! UHF CPCM(Water) ').replace(
        '%scf\n', f'%cpcm\n num_leb {n}\nend\n%scf\n')


def _digest():
    inputs = ''.join(deck(case, i) for case in MODELS for i in ref.FE_STEPS)
    return hashlib.sha256(inputs.encode()).hexdigest()


def _surface(path, i, ng=110):
    data = path.with_suffix('.cpcm').read_text().splitlines()

    def scalar(field):
        value, = [float(row.split()[0]) for row in data if '# '+field in row]
        return value

    def table(header, n):
        pos, = [j for j, row in enumerate(data) if header in row]
        lines = [r for r in data[pos+1:] if r.strip() and not r.startswith('#')]
        return np.array([r.split() for r in lines[:n]], float)

    center = table('# CARTESIAN COORDINATES', 4)
    n = int(scalar('Number of surface points'))
    points = table('Switch_F', n)
    if (scalar('Number of atoms') != 4 or scalar('Number of Leb.') != ng or
            scalar('cutoff switching') != 1.e-7 or n <= 0 or points.shape != (n, 10) or
            not np.isfinite(points).all() or np.any(points[:, 7] < 1.e-7) or
            not np.array_equal(center[:, 4], [26, 9, 9, 9]) or
            not np.allclose(center[:, 3], RADII[[0, 1, 1, 1]], atol=3.e-8, rtol=0) or
            not np.allclose(center[:, :3], ref.FE_COORDS+i*ref.FE_STEP*ref.FE_DIR,
                            atol=6.e-10, rtol=0)):
        raise ValueError(f'unexpected cavity for {path}')
    dielectric = scalar('CPCM dielectric energy')
    # The header in ORCA 7 explicitly labels the charges as unscaled.
    np.testing.assert_allclose(.5*FACTOR*(points[:, 4] @ points[:, 5]),
                               dielectric, atol=4.e-9, rtol=0)
    text = path.with_suffix('.out').read_text()
    if not re.search(r'Epsilon\s+\.\.\.\s+80\.1510\s', text):
        raise ValueError(f'check water dielectric in {path}')
    energy, = re.findall(r'CPCM Dielectric\s+:\s+([+-]?[0-9.]+) Eh', text)
    np.testing.assert_allclose(float(energy), dielectric, atol=6.e-10, rtol=0)
    return points, float(energy), center[:, 3]


def collect(work, orca, save):
    data = dict(inputs=_digest(), version='ORCA 7.0.0 UHF CPCM(Water)')
    for case in MODELS:
        for i in ref.FE_STEPS:
            expected = deck(case, i)
            path = work/f'110_{case}_{i:+d}'/'calc.inp'
            if orca:
                path.parent.mkdir(parents=True)
                path.write_text(expected)
                with path.with_suffix('.out').open('w') as f:
                    subprocess.run([str(orca.resolve()), path.name], cwd=path.parent,
                                   stdout=f, stderr=subprocess.STDOUT, check=True)
            if path.read_text() != expected:
                raise ValueError(f'input mismatch for {path}')
            row = ref.parse(path, expected, 'iron')
            points, energy, _ = _surface(path, i)
            geo = np.delete(points, [4, 5], axis=1)
            np.testing.assert_array_equal(data.setdefault(f'geo_{i}', geo), geo)
            # Both fields are printed to nine decimals in the surface file.
            integers = np.rint(points[:, 4:6]*1.e9).astype(np.int32)
            np.testing.assert_allclose(integers/1.e9, points[:, 4:6], atol=1.e-15, rtol=0)
            data[f'vq_{case}_{i}'] = integers
            data[f'row_{case}_{i}'] = np.array([*row, energy])
        print('validated', case, flush=True)
    np.savez_compressed(save, **data)


def prepare(mf, *, use_point, width_table='jcp2005', switch_cutoff=None):
    if use_point:
        wet = point.attach(mf, width_table=width_table, switch_cutoff=switch_cutoff)
    else:
        if width_table != 'jcp2005' or switch_cutoff is not None:
            raise ValueError('custom widths and screening require point solute potentials')
        wet = native.wet_iron(mf)
    radius = 1.2 * modified_Bondi
    radius[[26, 9]] = RADII
    wet.with_solvent.radii_table = radius
    return wet


def surface_error(pcm, geo, vq):
    surface = pcm.surface
    coords = surface['grid_coords']
    dist = cdist(geo[:, :3], coords)
    nearest = dist.argmin(axis=1)
    registered = np.flatnonzero(surface['switch_fun'] >= 1.e-7)
    if (not np.array_equal(np.sort(nearest), registered) or
            not np.isfinite(dist).all() or dist.min(axis=1).max() > 5.e-8):
        raise ValueError('unpaired ORCA surface points')
    grids = pcm._intermediates
    return dict(distance=dist.min(axis=1).max(),
                omitted=len(coords)-len(geo),
                width=max(abs(surface['charge_exp'][nearest]-geo[:, 6])),
                potential=max(abs(grids['v_grids'][nearest]-vq[:, 0])),
                charge=max(abs(grids['q'][nearest]-vq[:, 1]*FACTOR)))


def compare(archive, case, use_point, *, width_table='jcp2005', switch_cutoff=None):
    """Compare raw SCF properties and independently differentiated tensors."""
    if (archive['inputs'] != _digest() or archive['version'] != 'ORCA 7.0.0 UHF CPCM(Water)'
            or case not in MODELS):
        raise ValueError('mismatched water C-PCM archive')
    setup = partial(prepare, use_point=use_point, width_table=width_table,
                    switch_cutoff=switch_cutoff)
    model = partial(ref.iron, case, prepare=setup)
    mf = model()
    row, = ref.efg_hfc.gradients(mf, [0], directions=ref.FE_DIR, tol=1.e-11)
    a = row['dA'][0] / (row['prefactor']*mf.mol.spin)
    analytic = np.r_[row['drho0'][0], row['dV'][0][TRI], (.5*(a+a.T))[TRI]]
    method, order, _ = ref.ref._options(case)
    scores, records, errors = [], {}, []
    for i in ref.FE_STEPS:
        geo = archive[f'geo_{i}']
        raw = archive[f'row_{case}_{i}']
        vq = archive[f'vq_{case}_{i}']/1.e9
        if (raw.shape != (16,) or geo.ndim != 2 or geo.shape[1] != 8 or
                vq.shape != (len(geo), 2) or not np.isfinite(raw).all() or
                not np.isfinite(geo).all() or not np.isfinite(vq).all()):
            raise ValueError('invalid water archive data')
        x = model(i*ref.FE_STEP, mf.make_rdm1())
        scores.append(ref._occupied_overlap(mf, x))
        v, = ref.efg_hfc.efg(x, [0])
        da, db = x.make_rdm1()
        direct, reverse, _ = ref.audit.tensors(x.with_x2c, order, da-db)
        mirror = ref.audit.mirrored(direct, reverse, method)[TRI] / x.mol.spin
        # Mirror is never used in the production derivative.
        records[i] = dict(orca=raw[2:15], mirror=mirror,
                          own=np.r_[v['rho0'], v['V'][TRI],
                                    (.5*(direct+direct.T))[TRI]/x.mol.spin])
        errors.append(dict(energy=abs(x.e_tot-raw[0]), dielectric=abs(x.with_solvent.e-raw[15]),
                           spin=abs(x.spin_square()[0]-raw[1]), rho=abs(v['rho0']-raw[2]),
                           efg=max(abs(v['V'][TRI]-raw[3:9])),
                           **surface_error(x.with_solvent, geo, vq)))
    summary = {k: float(max(row[k] for row in errors)) for k in errors[0]}
    if min(scores) < .95 or summary['spin'] > 1.e-5 or summary['energy'] > 1.e-4:
        raise ValueError(f'check the SCF branch for {case}')
    results = {}
    for k, record in ref._estimates(records, ref.FE_STEP, (2, 1)).items():
        error = analytic - record['orca']
        iso = np.mean(error[[7, 10, 12]])
        sd = error[7:].copy()
        sd[[0, 3, 5]] -= iso
        results[k] = dict(rho=abs(error[0]), efg=max(abs(error[1:7])),
                          iso=abs(iso), sd=max(abs(sd)),
                          mirror=max(abs(record['mirror']-record['orca'][7:])),
                          internal=max(abs(analytic-record['own'])))
    return dict(static=summary, overlap=min(scores), slopes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--case', choices=MODELS)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--orca', type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.orca, args.archive)
        return
    if args.orca:
        parser.error('--orca requires a new --collect directory')
    with np.load(args.archive, allow_pickle=False) as archive:
        for case in ([args.case] if args.case else MODELS):
            for use_point in (False, True):
                label = 'point' if use_point else 'Gaussian'
                print(case, label, json.dumps(compare(archive, case, use_point),
                                              allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
