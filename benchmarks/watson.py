"""Watson reductions and ORCA 7.0.0 orientation controls.

python -m benchmarks.watson
python -m benchmarks.watson --scf
python -m benchmarks.watson --run /scratch/fresh --orca /absolute/path/to/orca
python -m benchmarks.watson --extract /scratch/fresh --save /scratch/controls.json
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.rotor_distortion import ARCHIVE, decode, extract, run
from electrolites import anharmonic as an
from electrolites import rotor_distortion as rd

CONTROL = ARCHIVE.with_name('watson_orca7.json.gz')
PAIRS = ('nhclf', 'ch2clf', 'nh2d')


def coefficients(tau, sigma):
    """Independent commuting-polynomial formulas in I^r, with explicit sigma."""
    x, y, z = 1, 2, 0
    xx, yy, zz = (tau[i, i, i, i] for i in (x, y, z))
    xy, xz, yz = (tau[i, i, j, j]+2*tau[i, j, i, j] for i, j in ((x, y), (x, z), (y, z)))
    dj = -(3*(xx+yy)+2*xy)/32
    djk = -2*dj-(xz+yz)/4
    dk = dj+(xz+yz-zz)/4
    delta = (yy-xx)/16
    r5 = (yy-xx+2*(xz-yz))/32
    r6 = (xx+yy-2*xy)/64
    a = dict(DJ=dj, DJK=djk, DK=dk, DelJ=dj-2*r6, DelJK=djk+12*r6, DelK=dk-10*r6,
             delJ=delta, delK=-2*r5-4*sigma*r6)
    s = dict(DJ=dj+r5/sigma, DJK=djk-6*r5/sigma, DK=dk+5*r5/sigma,
             D1=-delta, D2=r6+r5/(2*sigma))
    return dict(R5=r5, R6=r6, a_cm=a, s_cm=s)


def _sigma(b):
    return (2*b[0]-b[1]-b[2])/(b[1]-b[2])


def _inertia(x, m):
    r = x-m @ x/m.sum()
    rr = (m[:, None]*r).T @ r
    return np.trace(rr)*np.eye(3)-rr


def _raw(row):
    # Extract the literal ORCA input in angstrom. Each pinned case has a
    # single Cartesian block and isotopic masses follow the .vpt2 record.
    before, block = row['input'].split('* xyz ')
    xyz = block.split('\n', 1)[1]
    lines = [line.split() for line in xyz.split('*')[0].splitlines()]
    return (before.split()[2], [v[0] for v in lines],
            np.array([v[1:4] for v in lines], float))


def _frame_error(raw, m, x, flip_row):
    """Match coordinates, allowing arbitrary signs of principal-axis columns."""
    axes = np.linalg.eigh(_inertia(raw, m))[1]
    if flip_row:
        axes[2] *= -1
    expected = (raw-m @ raw/m.sum()) @ axes
    expected *= np.where(np.einsum('ai,ai->i', expected, x) < 0, -1., 1.)
    return abs(expected-x).max()


def diagnose(row):
    """Quantify two choices of frame and three choices of rotational constants."""
    x, m, h = decode(row)
    tensor = rd.from_hessian(x, m, h)
    a = tensor['axes']
    physical = np.einsum('ia,jb,kc,ld,abcd->ijkl', a, a, a, a, tensor['tau']*an.CM)
    inertia = _inertia(x, m*nist.AMU2AU)
    diag = .5/np.diag(inertia)*an.CM
    off = abs(inertia-np.diag(np.diag(inertia))).max()*nist.BOHR**2/nist.AMU2AU
    raw = _raw(row)[2]
    frame = [_frame_error(raw, m, x*nist.BOHR, flip) for flip in (False, True)]

    # Diagnostic use of diagonal entries as principal moments, even if the
    # stored frame is oblique to the principal axes. This approximation
    # appears only in the benchmark.
    mass = np.sqrt(m*nist.AMU2AU).repeat(3)
    e = np.linalg.eigvalsh(h/mass[:, None]/mass)
    derivative = np.array(row['inertia1_sqrt_amu_A'])
    w = np.sqrt(e[-len(derivative):])
    di = derivative*np.sqrt(nist.AMU2AU/w)[:, None, None]/nist.BOHR
    db = -2*di*(diag/an.CM)[None, :, None]*(diag/an.CM)[None, None, :]
    approx = -2*np.einsum('iab,icd,i->abcd', db, db, 1/w)*an.CM
    tau = np.array(row['tau_cm'], float).reshape((3,)*4)
    q = np.array([tau[i, j, i, j] for i, j in ((1, 2), (0, 2), (0, 1))])
    shift = 1.25*q-.5*q.sum()   # Piccardo et al., Eq. (91)
    alternative = shift.copy()
    alternative[1] = .75*q[1]-q[0]
    sigma = _sigma(diag+alternative)
    est = coefficients(tau, sigma)
    delta = max(abs(est[k][i]-v) for k in ('a_cm', 's_cm') for i, v in row[k].items())
    return dict(off=off, frame=frame, tau=abs(tau-physical).max(),
                diagonal=abs(tau-approx).max(), bare=_sigma(tensor['rotational']),
                corrected=_sigma(diag+shift), alternative=sigma, coefficient_error=delta,
                A=rd.watson(tensor, 'A')['quartic']['Delta_K']*an.CM)


def scf_control(row):
    """Recompute the force field at the literal input orientation and isotope masses."""
    basis, atoms, x = _raw(row)
    mol = gto.M(atom=list(zip(atoms, x)), unit='Angstrom', basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    _, mass, _ = decode(row)
    ff = an.force_field(mf, mass=mass)
    vpt2 = an.vpt2(ff, window=10., martin=0.)
    distortion = rd.watson(rd.tensor(ff))
    return dict(Delta_K=distortion['quartic']['Delta_K']*an.CM,
                B_0=vpt2['rotational_0'],
                deperturbed=vpt2['deperturbed']['energy'][:len(ff['omega'])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--run', type=Path)
    group.add_argument('--extract', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--scf', action='store_true')
    args = parser.parse_args()
    primary = json.loads(ARCHIVE.read_text())['cases']
    extra = json.loads(gzip.decompress(CONTROL.read_bytes()))['cases']
    inputs = [(name, row['input']) for name, row in extra.items()]
    if args.run:
        if not args.orca:
            parser.error('--run requires --orca')
        run(args.run, args.orca.resolve(), inputs)
    if args.run or args.extract:
        extra = extract(args.run or args.extract, inputs)['cases']
    if args.save:
        args.save.write_text(json.dumps(dict(version='ORCA 7.0.0', cases=extra),
                                        indent=2, allow_nan=False)+'\n')
    for name, row in (primary | extra).items():
        if name == 'hcn':
            continue
        d = diagnose(row)
        print(name, 'sigma bare, cyclic, diagnostic, printed',
              d['bare'], d['corrected'], d['alternative'], row['sigma'])
        print('  max off-diagonal I, frame and row-flip errors', d['off'], *d['frame'])
        print('  tau errors full vs diagonal, reduced coefficient error',
              d['tau'], d['diagonal'], d['coefficient_error'])
        print('  Delta_K projected vs printed', d['A'], row['a_cm']['DelK'])
    for key in PAIRS:
        pair = [extra[key+label] for label in ('_com', '_aligned')]
        for field in ('B_e', 'B_0', 'fundamentals'):
            print(key, field, 'native change', abs(np.subtract(*(r[field] for r in pair))).max())
        if args.scf:
            left, right = map(scf_control, pair)
            for field in left:
                print(key, field, 'independent change', np.max(abs(left[field]-right[field])),
                      'aligned result', right[field], flush=True)


if __name__ == '__main__':
    main()
