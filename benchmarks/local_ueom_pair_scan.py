"""NH2 scan separating changes in T amplitudes and excitation projection."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from electrolites import local_ueom as le, local_ueom_pair as pair
from .local_ueom import ATOM, AUX, UNCUT
from .local_ueom_pair import DATA, SECTORS, SPINS, _roots, _solver
from .local_ueom_pair_gauge import localization


SCAN = DATA.with_name('local_ueom_pair_scan.json')
PROTOCOLS = dict(limit=UNCUT,
                 coarse=dict(T_CUT_PAIRS=.005, T_CUT_PNO=1e-4),
                 pairs=dict(T_CUT_PAIRS=.001, T_CUT_PNO=1e-4),
                 pno=dict(UNCUT, T_CUT_PNO=1e-4),
                 tight=dict(T_CUT_PNO=1e-7))


def _compare(reference, current, ao_overlap):
    """Score the first two levels in the complete determinant metric."""
    current = current.in_basis(reference, ao_overlap)
    match = le.track(reference, current)
    a, b = current, reference
    r = a.space.expand(a.right)
    left = a.space.expand(a.left)
    p = b.space.expand(b.right)
    q = b.space.expand(b.left)
    overlaps = []
    for x, y in [(r, p), (left, q)]:
        overlap = y@x.T
        overlap /= np.linalg.norm(y, axis=1)[:, None]
        overlap /= np.linalg.norm(x, axis=1)[None, :]
        overlaps.append(overlap)
    expected = np.sqrt(abs(overlaps[0]*overlaps[1]))
    np.testing.assert_allclose(b._local_score(a), expected, atol=1e-11, rtol=0.)
    return dict(energy=a.energies.round(11).tolist(), full_residual=a.full_residual.round(11).tolist(),
                match=match.order.tolist(), score=match.scores.round(10).tolist(),
                accepted=match.accepted.tolist())


def _scan(basis, frames=None):
    mf = scf.UHF(gto.M(atom=ATOM, basis=basis, spin=1, verbose=0)).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('unconverged UHF')
    overlap = mf.get_ovlp()
    rows, references, rotations = {}, {}, {}
    for name, cutoffs in PROTOCOLS.items():
        for gauge in ('minimum', 'stationary'):
            rotation = rotations.get(gauge) if frames is None else frames[gauge]
            c = None if rotation is None else np.asarray(rotation)
            d = _solver(mf, tight=True, ensure_minimum=gauge == 'minimum',
                        c_lmo=c, **cutoffs)
            # Preserve all binary64 coefficients. Fixed decimal rounding can
            # turn a small Mulliken population into an exact zero, changing
            # the auxiliary domain even at T_CUT_MKN=0.
            rotations[gauge] = d.orb.C_lmo.tolist()
            ref = pair.from_dlpno(d, missing='mp2')
            smallest = min(map(len, d.ribfs))
            if name in ('limit', 'pno') and smallest != d.auxmol.nao:
                raise RuntimeError('projected RI domain in a full-fitting control')
            row = dict(reference=round(ref.e_reference, 11), strong=int(ref.strong.sum()),
                       smallest_aux=smallest, full_aux=d.auxmol.nao)
            for sector in SECTORS:
                p = pair.Problem(ref, sector, mode='projected')
                for spin in SPINS:
                    channel = sector+'_'+spin
                    space = ref.local_space(spin, sector=sector)
                    roots = _roots(p, space)
                    target = references.setdefault(channel, roots)
                    item = dict(size=space.size, full=space.sector_size,
                                selected=_compare(target, roots, overlap))
                    if space.size != space.sector_size:
                        restored = _roots(p, ref.full_space(spin, sector=sector))
                        item['restored'] = _compare(target, restored, overlap)
                    row[channel] = item
            print(basis, name, gauge, row, flush=True)
            rows[name+'_'+gauge] = row
    return dict(frames=rotations, rows=rows,
                boys={key: localization(mf.mol, np.asarray(c)) for key, c in rotations.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', nargs='+', default=['6-31g', 'def2-svp'])
    parser.add_argument('--fresh', action='store_true',
                        help='generate occupied frames instead of replaying stored AO columns')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    records = {} if args.fresh else json.loads(SCAN.read_text())['records']
    data = dict(atom=ATOM, auxbasis=AUX, protocols=PROTOCOLS, records={})
    for basis in args.basis:
        frames = None if args.fresh else records[basis]['frames']
        result = _scan(basis, frames)
        data['records'][basis] = result
        if not args.fresh:
            for key, row in result['rows'].items():
                target = records[basis]['rows'][key]
                for field in ('smallest_aux', 'full_aux', 'strong'):
                    if row[field] != target[field]:
                        raise RuntimeError('changed fitting domain or pair classification')
                for sector in SECTORS:
                    for spin in SPINS:
                        channel = sector+'_'+spin
                        x, y = row[channel], target[channel]
                        if x['size'] != y['size']:
                            raise RuntimeError('changed selected dimension')
                        for label in ('selected', 'restored'):
                            if label not in y:
                                continue
                            for field in ('energy', 'full_residual', 'match', 'score', 'accepted'):
                                np.testing.assert_allclose(x[label][field], y[label][field],
                                                           atol=1e-8, rtol=0.)
    if args.out:
        args.out.write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    main()
