"""Explain the S to S-1 spin-orbit couplings of ORCA 7.0.0 ROCIS with virtual acceptors.

Two changes to our couplings reproduce them without fitted parameters.
The published S-1 function has a wrong sign, and the resulting amplitude
on the overlapping open-shell triplets enters without their metric.
"""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np

from .rocis_dft_orca import build, options, reference
from .rocis_dft_replay import _columns
from .rocis_root_scan import DATA as EARLIER, _counts, _moment
from .rocis_soc_orca import _extract

DATA = Path(__file__).with_name('data') / 'rocis_lower_soc_orca7.json'
SYSTEMS = {'vo': 2, 'crf3': 3, 'crf2': 4, 'mnf2': 5}
DONORS = ('all', '0', '1', '2')


def collect(root):
    """Names are system-virtuals-donor-sectors, sectors one of all, plus, same."""
    rows = {}
    for path in sorted(root.glob('*/calc.inp')):
        row = _extract(path.parent)
        if 'failure' in row or max(row['last_residual']) > 1.e-8:
            raise ValueError(f'failed control in {path.parent}')
        rows[path.parent.name] = {k: row[k] for k in (
            'input', 'scf', 'dimensions', 'last_residual', 'roots', 'levels')}
    return rows


def load():
    """Add the earlier VO+ controls of rocis_root_scan."""
    rows = json.loads(DATA.read_text())
    earlier = json.loads(EARLIER.read_text())
    earlier = earlier.get('runs', earlier)
    for v in (0, 1):
        for donor in DONORS:
            for flag, name in (('true', 'all'), ('false', 'plus')):
                rows[f'vo-{v}-{donor}-{name}'] = earlier[f'identity/vo-1e-{v}-{donor}-{flag}']
    return rows


def factor(s):
    """ORCA over exact amplitude on the normalized sum of the open-shell triplets.

    The sign error gives (s-2)/(s+2). The missing metric, whose
    eigenvalue for the sum is (s+2)/3, adds its square root.
    """
    return (s-2)/(s+2)*((s+2)/3)**.5


def strengths(s):
    """Squared inter-donor couplings per spatial integral, summed over M.

    Return those of one closed-to-open and one closed-to-virtual S-1
    function, the latter also with the ORCA amplitude, and of S+1.
    """
    same = (s-1)*(s-2)/(12*s)
    # Final states with the pair (i, a) coupled to a singlet, and the triplet sum.
    singlet = (s-1)/6
    triplet = (s-1)*(s+2)/(6*s)
    return dict(open=(s*s-1)/(3*s)+same, virtual=singlet+triplet+same,
                orca=singlet+triplet*factor(s)**2+same,
                higher=(s+3)/4+(s+3)*(s+1)/(6*(s+2)))


def moments(rows, system):
    """Donor differences D_v for S-1 and S+1 from printed spectra only."""
    def change(v, on, off):
        value = bound = 0.
        for donor in DONORS:
            for name, sign in ((on, 1), (off, -1)):
                row = rows[f'{system}-{v}-{donor}-{name}']
                roots = np.array([w for m, w in row['roots'] for _ in range(m)])
                moment, rounding = _moment(np.array(row['levels']), roots)
                value += (sign if donor == 'all' else -sign)*moment
                bound += rounding
        return value, bound
    s = SYSTEMS[system]
    (zero, b0), (one, b1), (high, b2) = (
        change(0, 'all', 'plus'), change(1, 'all', 'plus'), change(1, 'plus', 'same'))
    unit = zero/(s*strengths(s)['open'])
    return dict(D0=zero, D1=one, ratio=one/zero, ratio_bound=(b1+b0*one/zero)/zero,
                higher=high/unit, higher_bound=(b2+high*b0/zero)/unit)


def _occupations(dets, n):
    return np.array([[(d >> p & 1)+(d >> n+p & 1) for p in range(n)] for d in dets])


def triplet_sum(dets, occupation, n):
    """Normalized sums over t of the (it, ta) functions in the determinants dets."""
    from electrolites._rocis_space import parity

    def excite(det, create, remove):
        sign = parity(det, remove)
        det ^= 1 << remove
        return det | 1 << create, sign*parity(det, create)
    occ = np.asarray(occupation)
    closed, opened, virtual = (np.flatnonzero(occ == k) for k in (2, 1, 0))
    ref = sum(1 << int(p) for p in np.flatnonzero(occ))+sum(1 << n+int(p) for p in closed)
    index = {d: k for k, d in enumerate(dets)}
    s = len(opened)
    out = np.zeros((len(dets), len(closed)*len(virtual)))
    pairs = [(int(i), int(a)) for i in closed for a in virtual]
    for k, (i, a) in enumerate(pairs):
        for create, remove, x in ((a, i, s), (n+a, n+i, -s)):
            det, sign = excite(ref, create, remove)
            out[index[det], k] += sign*x
        flipped, left = excite(ref, a, n+i)
        for t in map(int, opened):
            det, right = excite(flipped, n+t, t)
            out[index[det], k] += 2*left*right
    return out/np.linalg.norm(out, axis=0)


def orca_adjacent(original, low_dets, occupation, metric=True):
    """Replace the S to S-1 contraction for closed-to-virtual S-1 functions."""
    occ = np.asarray(occupation)
    n, s = len(occ), int((occ == 1).sum())
    scale = factor(s) if metric else (s-2)/(s+2)

    def adjacent(high, low, z):
        (bra, hd), (ket, ld) = high, low
        if ld is not low_dets:
            return original(high, low, z)
        o = _occupations(ld, n)
        ia = (o[:, occ == 1] == 1).all(axis=1) & (o[:, occ == 0].sum(axis=1) == 1)
        o = _occupations(hd, n)
        # The third spin component alone moves an electron between open shells.
        moved = ((o[:, occ == 1] == 2).any(axis=1) & (o[:, occ == 0].sum(axis=1) == 1)
                 & (o[:, occ == 2].sum(axis=1) == 2*(occ == 2).sum()-1))
        u = triplet_sum(hd, occ, n)
        changed = bra+(scale-1)*(u @ (u.T @ bra))
        changed[moved] *= -1
        return (original((bra, hd), (ket*~ia[:, None], ld), z)
                + original((changed, hd), (ket*ia[:, None], ld), z))
    return adjacent


def replay(row, molden):
    """Level errors against ORCA on its orbitals, in Hartree."""
    from electrolites import _rocis_soc, rocis_soc
    mf = build(reference(row['input']))
    with redirect_stdout(sys.stderr):
        mf.mo_coeff, mf.mo_occ = _columns(mf.mol, molden)
    mf.e_tot = mf.energy_tot(dm=mf.make_rdm1())
    mf.converged = True
    opts = options(row['input'], len(mf.mo_occ))
    opts.pop('classes')
    n, higher, lower = _counts(row, mf.mol.spin+1)
    opts.update(stationarity_tol=1.e-3, lower_space='contracted', somf_device='cpu',
                method='1e', higher=higher)
    if lower:
        opts['lower_exchange'] = 'published'
    kept, mix, contract = {}, rocis_soc._mix, _rocis_soc._adjacent

    def capture(*args):
        kept['args'] = args
        return mix(*args)
    rocis_soc._mix = capture
    try:
        result = rocis_soc.analyze(mf, n, lower=lower, **opts)
        found = {'exact': result['energies']}
        if lower:
            lo, hi, start, stop = opts['orbwin']
            occ = np.r_[mf.mo_occ[lo:hi+1], mf.mo_occ[start:stop+1]]
            dets = kept['args'][0][-1]['determinants']
            for name, metric in (('sign', False), ('orca', True)):
                _rocis_soc._adjacent = orca_adjacent(contract, dets, occ, metric)
                found[name] = mix(*kept['args'])['energies']
    finally:
        rocis_soc._mix, _rocis_soc._adjacent = mix, contract
    levels = np.array(row['levels'])
    errors = {k: float(max(abs(e-e[0]-levels))) for k, e in found.items()}
    return dict(levels=len(levels), gradient=result['orbital_residual'], **errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--root', type=Path,
                        help='ORCA folders, each system-1-all-all with calc.molden.input')
    parser.add_argument('--collect', type=Path, help='write a new table here from --root')
    args = parser.parse_args()
    if args.collect:
        with args.collect.open('x') as f:
            json.dump(collect(args.root), f, indent=1)
        return
    rows = load()
    for system, s in SYSTEMS.items():
        x, m = strengths(s), moments(rows, system)
        line = dict(system=system, s=s, **m, exact=1+x['virtual']/(s*x['open']),
                    model=1+x['orca']/(s*x['open']), higher_exact=x['higher'])
        if args.root:
            path = args.root/f'{system}-1-all-all'/'calc.molden.input'
            line['with_lower'] = replay(rows[f'{system}-1-all-all'], path)
            line['without_lower'] = replay(rows[f'{system}-1-all-plus'], path)
        print(json.dumps(line), flush=True)


if __name__ == '__main__':
    main()
