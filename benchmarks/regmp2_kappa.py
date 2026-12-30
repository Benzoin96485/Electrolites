"""Reproducible same-spin kappa anomaly in ORCA 7.0.0.

Write native inputs, run each as 'orca case.inp >case.out', then collect
the final energies and replay the diagnostic against independent SCFs.

    python -m benchmarks.regmp2_kappa --write /scratch/kappa
    # For hf* and o2* export MO frames with 'orca_2mkl case -molden'.
    python -m benchmarks.regmp2_kappa --read /scratch/kappa --save results.json
    python -m benchmarks.regmp2_kappa
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from .oomp2 import GEOMETRY
from electrolites.oomp2 import MP2


@dataclass(frozen=True)
class Problem:
    geometry: str
    spin: int = 0
    basis: str = 'def2-SVP'
    frozen: int = 0
    restricted: bool = False


SCAN = {
    'h2': Problem('H 0 0 0; H 0 0 1.5', 2),
    'h2_far': Problem('H 0 0 0; H 0 0 3.0', 2),
    'h2o': Problem(*GEOMETRY['h2o']),
    'h2o_r': Problem(*GEOMETRY['h2o'], restricted=True),
    'nh2': Problem(*GEOMETRY['nh2']),
    'h': Problem('H 0 0 0', 1),
    'he': Problem('He 0 0 0'),
}
HOLDOUT = {
    'beh': Problem('Be 0 0 0; H .2 .1 1.33', 1, 'cc-pVDZ'),
    'ch3': Problem('C 0 0 0; H .03 1.06 .1; H .925 -.54 0; H -.96 -.56 .01',
                   1, 'def2-TZVP', frozen=1),
    'hf': Problem('F .1 .2 0; H 0 0 .92', 0, 'def2-TZVP', frozen=1),
    'nh3': Problem('N .03 0 .08; H .1 .91 -.26; H .8 -.41 -.32; H -.8 -.5 -.3',
                   0, 'cc-pVDZ'),
    'o2': Problem('O 0 0 0; O 0 0 1.197', 2, 'def2-SVP', frozen=2),
}
PATH = Path(__file__).with_name('data') / 'regmp2_kappa.json'


def orientations():
    """Rigidly turn two linear molecules, holding all physical inputs fixed."""
    for name in ('hf', 'o2'):
        p = HOLDOUT[name]
        first = 'F' if name == 'hf' else 'O'
        second = 'H' if name == 'hf' else 'O'
        length = np.sqrt(.1**2+.2**2+.92**2) if name == 'hf' else 1.197
        for i, direction in enumerate(((0, 0, 1), (1, 1, 1), (2, -3, 7), (4, 5, -1))):
            xyz = length*np.array(direction)/np.linalg.norm(direction)
            r = ' '.join(f'{x:.14f}' for x in xyz)
            yield f'{name}_{i}', Problem(f'{first} 0 0 0; {second} {r}', p.spin, p.basis, p.frozen)


def cases():
    for problems, kappas in [(SCAN, (0.0001, .05, .25, .55, 1.1, 2.2, 4., 100.)),
                             (HOLDOUT, (.17, .81, 1.45, 2.78))]:
        for name, problem in problems.items():
            for kappa in kappas:
                yield f'{name}-{kappa}', problem, kappa
    for name, p in orientations():
        for kappa in (.81, 1.45, 100.):
            yield f'{name}-{kappa}', p, kappa


def native_input(p, kappa):
    ref = 'RHF' if p.restricted else 'UHF'
    core = 'FrozenCore' if p.frozen else 'NoFrozenCore'
    xyz = p.geometry.replace('; ', '\n')
    return (f'! {ref} RI-MP2 NoRI {core} ExtremeSCF NoSym {p.basis} {p.basis}/C\n'
            f'%mp2 DoRegMP2 true RegMP2Type 0 RegMP2Kappa {kappa} end\n'
            f'* xyz 0 {1+p.spin}\n{xyz}\n*\n')


def collect(output):
    if 'ORCA TERMINATED NORMALLY' not in output or not re.search(r'Program Version\s+7\.0\.0', output):
        raise ValueError('requires completed ORCA 7.0.0 output')
    result = {}
    for key, pattern in [('total', 'FINAL SINGLE POINT ENERGY'), ('ref', r'Total Energy\s+:')]:
        result[key] = float(re.findall(pattern + r'\s+([-+.0-9]+)', output)[-1])
    for s, t, value in re.findall(r'E2 for (alpha|beta)/(alpha|beta)\s+pairs\s+:\s+([-+.0-9]+)',
                                  output):
        result[s[0]+t[0]] = float(value)
    return result


@lru_cache(maxsize=1)
def reference(p):
    basis = p.basis
    if p == HOLDOUT['beh']:
        # Use the exponent reported by orca_2json for this named basis.
        be = gto.basis.load(p.basis, 'Be')
        be = [shell if shell[0] != 2 else [2, [.2354, 1.]] for shell in be]
        basis = {'Be': be, 'H': p.basis}
    mol = gto.M(atom=p.geometry, spin=p.spin, basis=basis, verbose=0)
    mf = (scf.RHF if p.restricted else scf.UHF)(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise ValueError('SCF failed')
    return MP2(mf, p.basis.lower()+'-ri', frozen=p.frozen).run()


def same_spin(b, gap, kappa):
    """Separate direct and exchange for distinct occupied and virtual pairs.

    Sum over i<j and a<b, so diagonals vanish before any damping.
    Return the physical energy and the change if one of each pair of
    exchange products gets an extra factor of (1-exp(-kappa D)).
    """
    correct, delta = 0., 0.
    a, v = np.triu_indices(gap.shape[1], k=1)
    for i in range(len(gap)):
        for j in range(i):
            k = b[i] @ b[j].T
            x, y = k[a, v], k[v, a]
            d = gap[i, a] + gap[j, v]
            exp = np.exp(-kappa*d)
            fac = np.expm1(-kappa*d)**2/d
            correct -= np.dot((x-y)**2, fac)
            delta -= np.dot(x*y, exp*fac)
    return float(correct), float(delta)


def read_frames(path, mp):
    """Read only AO pivots fixing arbitrary orientations inside exact degeneracies."""
    from pyscf.tools import molden
    from scipy.linalg import qr
    src, _, coef, *_ = molden.load(str(path), verbose=0)
    coeff = np.array(coef)
    if (not np.array_equal(src.atom_charges(), mp.mol.atom_charges()) or
            np.max(abs(src.atom_coords()-mp.mol.atom_coords())) > 1.e-6):
        raise ValueError('wrong molecule for native orbitals')
    for i, label in enumerate(mp.mol.ao_labels()):
        if label.strip().endswith(('f-3', 'f+3')):
            coeff[:, i] *= -1
    frames = []
    for s, (c, e) in enumerate(zip(mp._r['c'], mp._r['e'])):
        bounds = np.r_[0, np.flatnonzero(np.diff(e) > 1.e-7)+1, len(e)]
        for i, j in zip(bounds[:-1], bounds[1:]):
            if j-i < 2:
                continue
            cols = coeff[s, :, i:j]
            _, _, piv = qr(cols.T, pivoting=True)
            piv = piv[:j-i]
            frames.append([s, int(i), piv.tolist(), cols[piv].tolist()])
        u = rotate(mp, frames, s)
        d = (c @ u).T @ mp.s1 @ coeff[s]
        if np.max(abs(d*d-np.eye(len(e)))) > 2.e-6:
            raise ValueError('exported orbitals do not span the same energy blocks')
    return frames


def rotate(mp, frames, spin):
    """Align degenerate eigenvectors, without changing any nondegenerate level."""
    e, c = mp._r['e'][spin], mp._r['c'][spin]
    u = np.eye(len(e))
    for s, i, piv, anchor in frames:
        if s != spin:
            continue
        j = i + len(piv)
        if (np.ptp(e[i:j]) > 1.e-7 or i < mp.frozen < j or i < mp.nocc[s] < j):
            raise ValueError('not a degenerate subspace')
        x, sv, y = np.linalg.svd(np.linalg.solve(c[piv, i:j], anchor))
        if np.max(abs(sv-1)) > 5.e-5:
            raise ValueError('incompatible degenerate frame')
        u[i:j, i:j] = x @ y
    return u


def replay(p, kappa, frames=()):
    mp = reference(p)
    gaps = [e[n:]-e[p.frozen:n, None] for e, n in zip(mp._r['e'], mp.nocc)]
    bs = mp._r['b']
    out = dict(ref=float(mp.e_ref))
    for s, (name, b, gap, n) in enumerate(zip(('aa', 'bb'), bs, gaps, mp.nocc)):
        if frames:
            u = rotate(mp, frames, s)
            b = np.einsum('iaP,ij,ab->jbP', b, u[p.frozen:n, p.frozen:n], u[n:, n:], optimize=True)
        out[name], out[name+'_change'] = same_spin(b, gap, kappa)
    if p.restricted:
        out['bb'] = out['aa']
        out['aa_change'] = out['bb_change'] = 0.
    ab = 0.
    for bi, di in zip(bs[0], gaps[0]):
        for bj, dj in zip(bs[-1], gaps[-1]):
            d = di[:, None]+dj
            ab -= (((bi @ bj.T)*np.expm1(-kappa*d))**2/d).sum()
    out['ab'] = float(ab)
    out['total'] = out['ref'] + out['aa'] + out['bb'] + out['ab']
    out['change'] = out['aa_change'] + out['bb_change']
    return out


def stored_frames(data, name):
    return data[name].get('frames', data.get('frames', {}).get(name.split('-')[0], ()))


def archive(data):
    """Keep the scalar comparisons and the small gauge blocks readable."""
    entries = []
    for name, row in data.items():
        if name == 'frames':
            frames = []
            for block, matrices in row.items():
                values = ',\n   '.join(json.dumps(x) for x in matrices)
                frames.append(f'  "{block}": [\n   {values}\n  ]')
            payload = '{\n'+',\n'.join(frames)+'\n }'
        else:
            payload = json.dumps(row)
        entries.append(f' "{name}": {payload}')
    return '{\n'+',\n'.join(entries)+'\n}\n'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--read', type=Path)
    cli.add_argument('--save', type=Path)
    args = cli.parse_args()
    data = {} if args.read or args.write else json.loads(PATH.read_text())
    for name, p, kappa in cases():
        if args.write:
            dest = args.write / name
            dest.mkdir(parents=True, exist_ok=True)
            (dest/'case.inp').write_text(native_input(p, kappa))
            continue
        if args.read:
            if (args.read / name / 'case.inp').read_text() != native_input(p, kappa):
                raise ValueError(f'input mismatch for {name}')
            data[name] = collect((args.read / name / 'case.out').read_text())
            if name.startswith(('hf', 'o2')) and kappa != 100.:
                frames = read_frames(args.read/name/'case.molden.input', reference(p))
                block = name.split('-')[0]
                store = data.setdefault('frames', {})
                if store.setdefault(block, frames) != frames:
                    # Different MP2 inputs can lead to a new degenerate orientation.
                    data[name]['frames'] = frames
        obs = data[name]
        theory = replay(p, kappa, stored_frames(data, name))
        err = obs['total'] - theory['total']
        print(f"{name:18} dE {err:+.5e}  predicted {theory['change']:+.5e}  "
              f"rest {err-theory['change']:+.5e}  SCF {obs['ref']-theory['ref']:+.5e}")
    if args.save:
        args.save.write_text(archive(data))


if __name__ == '__main__':
    main()
