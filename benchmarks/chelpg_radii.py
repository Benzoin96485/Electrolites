"""Check which exclusion radii ORCA 7.0.0 actually uses for CHELPG."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyscf.data.elements import ELEMENTS
from scipy.spatial.distance import cdist

from electrolites import chelpg
from electrolites._esp_grid import BOHR, radii_of

DATA = Path(__file__).with_name('data')/'chelpg_radii.json'
POS = np.array([[0., 0., 0.], [4.823623, .263143, .1245]])
RMAX = 3.409
STEP = .1723


def probes():
    """Use a single electron and a supplied s basis on both sites."""
    for z in range(1, 119):
        symbol = ELEMENTS[z]
        for key in ('COSMO', 'BW'):
            yield z, key, f"""! UHF def2-SVP NoRI NoCOSX HCore NoIter NoAutoStart CHELPG
%basis DelECP {symbol} end
%chelpg vdwradii {key} grid .1723 rmax 3.409 end
*xyz {z+1} 2
He 0 0 0 NewGTO S 1 1 0.7 1.0 end
{symbol} 4.823623 .263143 .1245 NewGTO S 1 1 1.7 1.0 end
*
"""


def extract(path, deck):
    out = (path/'calc.out').read_text()
    if ((path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in out
            or 'ORCA TERMINATED NORMALLY' not in out or int((path/'status').read_text())):
        raise ValueError(f'unexpected probe {path}')
    p = np.loadtxt(path/'calc.vpot', skiprows=3, usecols=(1, 2, 3))
    with (path/'calc.vpot').open() as f:
        if list(map(int, f.readline().split())) != [2, len(p)]:
            raise ValueError(f'inconsistent count {path}')
    # Recover integer lattice coordinates from all points, without
    # assigning either atom a radius. Save a compact membership signature.
    return signature(p)


def signature(p):
    import hashlib

    idx = np.rint((p*BOHR+RMAX)/STEP).astype('<i2')
    if not np.allclose(p*BOHR, idx*STEP-RMAX, atol=4.e-7, rtol=0.):
        raise ValueError('off-lattice point')
    return dict(count=len(p), members=hashlib.sha256(idx.tobytes()).hexdigest())


def verify(data):
    checks = {}
    counts = 0
    # Independent interval for the second radius on this deliberately
    # asymmetric grid. Neither the admissible radii nor the production
    # masks are fitted to the measured counts.
    shape = np.floor((np.ptp(POS, axis=0)+2*RMAX)/STEP).astype(int)
    grid = np.indices(shape).reshape(3, -1).T*STEP-RMAX
    d = cdist(grid, POS)
    for z, key, _ in probes():
        tag = f'{key}-{z}'
        m = SimpleNamespace(natm=2, elements=['He', ELEMENTS[z]], atom_charges=lambda: np.array([2, z]),
                            atom_coords=lambda: POS/BOHR)
        if key == 'BW' and z > 18:
            # Diagnostic only. No exclusion for the second center.
            r = np.array([1.45, 0.])
            p = grid[(d.min(1) < RMAX) & (d[:, 0] >= r[0])]/BOHR
        else:
            r = radii_of(m, key)
            p = chelpg.grid(m, spacing=STEP, rmax=RMAX, radii=key)
        if signature(p) != data[tag]:
            raise ValueError(f'grid disagreement for {tag}')
        counts += len(p)
        available = np.sort(d[(d.min(1) < RMAX) & (d[:, 0] >= r[0]), 1])
        index = len(available)-data[tag]['count']
        lo = available[index-1] if index else -np.inf
        hi = available[index]
        if not lo < r[1] <= hi:
            raise ValueError(f'radius outside interval for {tag}')
        checks.setdefault((key, r[1]), (lo, hi))
    for (key, r), (lo, hi) in sorted(checks.items()):
        print(key, f'{lo:.8f} < {r:g} <= {hi:.8f} angstrom')
    print('verified', len(data), 'probes and', counts, 'points')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    if args.write:
        for z, key, deck in probes():
            p = args.write/f'{key}-{z}'
            p.mkdir(parents=True)
            (p/'calc.inp').write_text(deck)
        return
    if args.read:
        data = {f'{key}-{z}': extract(args.read/f'{key}-{z}', deck) for z, key, deck in probes()}
    else:
        data = json.loads(DATA.read_text())
    verify(data)
    if args.save:
        args.save.write_text(json.dumps(data, indent=1)+'\n')


if __name__ == '__main__':
    main()
