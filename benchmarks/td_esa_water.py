"""Compare with Širůček et al., DOI 10.1021/acs.jctc.5c00159.s001.

Water geometry in bohr from S1.30. The published 1B1 -> 1A2 energies
(eV) and oscillator strengths are from Tables S14, S16, S33 and S35.
Use python -m benchmarks.td_esa_water --gpu for the A100 calculation.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from pyscf import dft, gto, symm
from pyscf.data.nist import HARTREE2EV

from benchmarks.td_esa import roots
from electrolites import ops
from electrolites._population import host


ATOM = 'O 0 0 -0.13209669; H 0 1.43152878 0.97970006; H 0 -1.43152878 0.97970006'
# Initial, final, gap (independently rounded), f_length and f_velocity.
PUBLISHED = {'b3lyp5': (6.886, 8.223, 1.336, .281, .279),
             'camb3lyp': (7.124, 8.682, 1.558, .286, .287),
             'bhandhlyp': (7.667, 9.242, 1.575, .266, .267)}
DALTON = {'b3lyp5': 'B3LYP', 'camb3lyp': 'CAM-B3LYP', 'bhandhlyp': 'BHandHLYP'}


def basis():
    # Additional uncontracted shells from Basis Set Exchange d-aug-cc-pVTZ v0.
    # https://www.basissetexchange.org/api/basis/d-aug-cc-pvtz/format/nwchem/?elements=1,8
    diffuse = {'O': [.0228, .0167, .071, .175], 'H': [.00621, .0268, .0577]}
    return {k: gto.basis.load('aug-cc-pvtz', k) + [[angular, [x, 1.]] for angular, x in enumerate(v)]
            for k, v in diffuse.items()}


def write_dalton(target, bse):
    """Write C2v controls with explicitly specified Dalton basis data."""
    lines = []
    for line in bse.read_text().splitlines():
        if not line.strip():
            continue
        if line.startswith('!'):
            line = '$'+line[1:]
        if line.startswith('H '):
            _, n, m = line.split()
            line = f'{int(n):5d}{int(m):5d}{0:5d}'
        lines.append(line)
    molecule = """BASIS
DAVTZ
Water S1.30
d-aug-cc-pVTZ
Atomtypes=2 Generators=2 X Y
Charge=8.0 Atoms=1
O 0.00000000 0.00000000 -0.13209669
Charge=1.0 Atoms=1
H 0.00000000 1.43152878 0.97970006
"""
    target.mkdir(parents=True)
    for xc in DALTON.values():
        for gauge in ('DIPLEN', 'DIPVEL'):
            job = target/f'{xc.lower()}-{gauge.lower()}'
            job.mkdir()
            (job/'DAVTZ').write_text('\n'.join(lines)+'\n')
            (job/'mol.mol').write_text(molecule)
            (job/'job.dal').write_text(f"""**DALTON
.RUN RESPONSE
**WAVE FUNCTIONS
.DFT
{xc}
*SCF INPUT
.THRESH
1.0D-10
*DFT INPUT
.GRID TYPE
GC2 SSF
.RADINT
1e-13
.ANGINT
59
**RESPONSE
*QUADRATIC
.DOUBLE RESIDUE
.{gauge}
.ROOTS
 0 1 0 1
.THCLR
1.0D-8
.THCPP
1.0D-8
.MAX IT
100
**END OF
""")


def read_dalton(target):
    """Extract one symmetry-allowed component per gauge, with printed energies."""
    for name, xc in DALTON.items():
        energies = None
        strengths = []
        for gauge in ('DIPLEN', 'DIPVEL'):
            job = target/f'{xc.lower()}-{gauge.lower()}'
            text = (job/'job_mol.out').read_text()
            lines = text.splitlines()
            indices = [i for i, line in enumerate(lines) if line.startswith('@ A operator label,')
                       and line.split(':')[1].split() == ['Y'+gauge, '3', '0']]
            if len(indices) != 1 or 'Total wall time used in DALTON:' not in text:
                raise ValueError(f'incomplete calculation in {job}')
            k = indices[0]
            labels = [lines[k+i].split(':')[1].split() for i in (1, 2)]
            if labels != [['1', '2', '0'], ['1', '4', '0']]:
                raise ValueError(f'wrong initial or final irrep in {job}')
            a, b, component = map(float, lines[k+4].split(':')[1].split())
            if b <= a or (energies is not None and energies != (a, b)):
                raise ValueError(f'inconsistent levels in {job}')
            energies = a, b
            gap = b-a
            strengths.append((2./3)*component**2*(gap if gauge == 'DIPLEN' else 1/gap))
        values = [a*HARTREE2EV, b*HARTREE2EV, gap*HARTREE2EV, *strengths]
        yield dict(xc=name, values=values, published=PUBLISHED[name],
                   delta=(np.asarray(values)-PUBLISHED[name]).tolist())


def _dalton_grid(file):
    """Read the serial Dalton 32-bit DALTON.cQUAD for the XY generators below."""
    blocks = []
    with file.open('rb') as f:
        while True:
            data = np.fromfile(f, '<i4', 2)
            if not len(data):
                break
            n, b = data
            if not 0 < n <= 99000 or not 0 < b < 100:
                raise ValueError('unexpected Dalton grid record')
            f.seek(8*b, 1)  # active shell ranges
            xyz = np.fromfile(f, '<f8', 3*n).reshape(n, 3)
            weight = np.fromfile(f, '<f8', n)
            blocks.append(np.column_stack((xyz, weight)))
    # Restore the second H by reflection and average over both sectors.
    a = np.concatenate(blocks)
    x, y, z, w = np.vstack((a, a*[1, -1, 1, 1])).T
    for center in (-1.5, 0., 1.5):
        area = .5*w @ np.exp(-x*x-(y-center)**2-z*z)
        if abs(area-np.pi**1.5) > 1e-4:
            raise ValueError('invalid grid, check symmetry and radial accuracy')
    return np.column_stack((x, y, z)), .5*w


def reference(atom, basis, unit, xc, gpu, level):
    mf = dft.RKS(gto.M(atom=atom, basis=basis, unit=unit, verbose=0), xc=xc)
    xp = np
    if gpu:
        import cupy as xp
        mf = mf.to_gpu()
    if isinstance(level, Path):
        coords, weights = _dalton_grid(level)
        pad = (-len(coords)) % 256
        mf.grids.coords = xp.asarray(np.pad(coords, [(0, pad), (0, 0)], constant_values=1.e4))
        mf.grids.weights = xp.asarray(np.pad(weights, (0, pad)))
    else:
        mf.grids.level = level
    # Do not screen the grid by the ground-state density for these diffuse states.
    mf.small_rho_cutoff = 0
    return mf.run(conv_tol=1e-11, conv_tol_grad=1e-7, max_cycle=100)


def _labels(td):
    """Check the state assignment by independent C2v projections on the host."""
    mol = gto.M(atom=ATOM, basis=basis(), unit='Bohr', verbose=0, symmetry='C2v')
    labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, host(td._scf.mo_coeff),
                                 check=False)
    no = mol.nelectron//2
    products = labels[:no, None] ^ labels[None, no:]
    names = []
    for x, y in td.xy:
        norm = host(x)**2+host(y)**2
        weights = np.bincount(products.ravel(), norm.ravel())
        if weights.max()/norm.sum() < .9999:
            raise ValueError('ambiguous excited-state symmetry')
        names.append(symm.irrep_id2name('C2v', int(weights.argmax())))
    return names


def calculate(xc, gpu, level):
    start = perf_counter()
    mf = reference(ATOM, basis(), 'Bohr', xc, gpu, level)
    td = roots(mf, 4, True)
    labels = _labels(td)
    i, j = labels.index('B1'), labels.index('A2')
    w = host(td.e)*HARTREE2EV
    for method in ('unrelaxed', 'quadratic'):
        t = perf_counter()
        r = ops.transient(td, i+1, method=method)
        elapsed = perf_counter()-t
        line = list(r['final']).index(j+1)
        values = [w[i], w[j], r['energy_ev'][line], r['f_length'][line], r['f_velocity'][line]]
        ref = PUBLISHED['b3lyp5' if xc == 'b3lyp' else xc]
        yield dict(xc=xc, backend=r['backend'], level=str(level), nao=mf.mol.nao,
                   reference_energy=mf.e_tot, ngrid=len(mf.grids.weights),
                   method=method, labels=labels, values=values, published=ref,
                   delta=(np.asarray(values)-ref).tolist(), transient_s=elapsed,
                   total_s=perf_counter()-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--level', type=int, default=4)
    options.add_argument('--dalton-grid', type=Path, help='DALTON.cQUAD from the C2v calculation')
    options.add_argument('--write-dalton', nargs=2, metavar=('DIR', 'BSE_FILE'), type=Path,
                         help='write C2v input decks using Dalton-format BSE data for H and O')
    options.add_argument('--read-dalton', type=Path, help='read the six C2v outputs')
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    if args.write_dalton:
        write_dalton(*args.write_dalton)
        raise SystemExit
    if args.read_dalton:
        for result in read_dalton(args.read_dalton):
            print(json.dumps(result, allow_nan=False))
        raise SystemExit
    for name in args.names:
        if name not in PUBLISHED and name != 'b3lyp':
            parser.error(f'no published reference for {name}')
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    for name in args.names or PUBLISHED:
        for result in calculate(name, args.gpu, args.dalton_grid or args.level):
            print(json.dumps(result, allow_nan=False), flush=True)
