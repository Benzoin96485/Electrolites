"""Controls for adiabatic double-hybrid dynamic dipole polarizabilities."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf import dft, gto

from benchmarks._dh_floquet import PeriodicKS
from benchmarks.mp2_dynamic import AUX, GEOM, UNAVAILABLE
from benchmarks.triplet_grad import _polish
from electrolites import dh_dynamic, mp2_dynamic
from electrolites.dhdft import PARAMETERS

DATA = Path(__file__).with_name('data')/'dh_dynamic_orca7.json'
ROT = np.array([[1., 8., 4.], [8., 1., -4.], [-4., 4., -7.]])/9
RECIPES = {
    'LDA': ('0.5*HF + 0.5*LDA, VWN', .3, .2),
    'TPSS': ('0.6*HF + 0.4*MGGA_X_TPSS, 0.7*MGGA_C_TPSS', .33, .24),
    **{k: PARAMETERS[k] for k in ['B2PLYP', 'RSX-QIDH', 'WB2PLYP', 'PR2SCAN50', 'PBE0-DH']}}


def geometry(spin, rotate=False):
    text = ('N' if spin else 'O')+GEOM
    if not rotate:
        return text
    out = []
    for line in text.split('; '):
        elem, *xyz = line.split()
        out.append(elem+' '+' '.join(f'{x:.14f}' for x in ROT @ np.array(xyz, dtype=float)))
    return '; '.join(out)


def reference(name, spin=0, basis='sto-3g', level=None, rotate=False):
    """A small fixed quadrature is the default for the periodic tests."""
    mol = gto.M(atom=geometry(spin, rotate), basis=basis, spin=spin, verbose=0)
    xc, os, ss = RECIPES[name]
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    if level is None:
        mf.grids.atom_grid = (10, 26)
        mf.grids.prune = None
    else:
        mf.grids.level = level
    mf.small_rho_cutoff = 0
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
    if not mf.converged:
        # On coarse molecular grids NH2 can stall in the first DIIS run.
        # Restart from the last density and retain the strict final check.
        mf.conv_tol, mf.conv_tol_grad = 1.e-10, 1.e-7
        mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf, tol=3.e-12)
    return mf, dict(c_os=os, c_ss=ss, auxbasis=AUX, frozen=1)


def inputs():
    for spin in (0, 1):
        ks = 'UKS' if spin else 'RKS'
        for tag, name in [('b2', 'LibXC(B2PLYP)'), ('pbe', 'LibXC(PBE0-DH)')]:
            for suffix, freq in (('0', ''), ('r', ' Freq_r 0.04'), ('i', ' Freq_i 0.13'), ('q', '')):
                atom = geometry(spin, suffix == 'q').replace('; ', '\n')
                yield f'{spin}{tag}{suffix}', (
                    f'! {ks} {name} FrozenCore def2-SVP def2-SVP/C DefGrid3 VeryTightSCF NoRI NoCOSX\n'
                    '%scf TolE 1e-12 TolG 1e-8 TolX 1e-8 end\n'
                    '%mp2 Density relaxed RI true end\n'
                    '%method Z_GridXC 6 Z_IntAccXC 5.0 Z_Tol 1e-9 end\n'
                    f'%elprop Polar true Dipole true Origin 0,0,0 Tol 1e-9{freq} end\n'
                    f'* xyz 0 {spin+1}\n{atom}\n*\n')


def field_inputs():
    """Re-differentiate the printed water dipoles on ORCA's own grid."""
    for key, deck in inputs():
        if key not in ('0b20', '0pbe0'):
            continue
        for i, axis in enumerate(np.eye(3)):
            for n in (-2, -1, 1, 2):
                field = ','.join(f'{v:.6f}' for v in .0005*n*axis)
                text = deck.replace('Polar true', 'Polar false')
                yield f'{key}-{i}-{n}', text.replace(
                    '%scf ', f'%scf EField {field} EFieldOrigin 0,0,0 ')


def grid_inputs():
    """Separate the roles of the ground-state and property quadratures."""
    old = 'Z_GridXC 6 Z_IntAccXC 5.0'
    grid = 'AngularGrid 7 IntAcc 7 GridPruning 0 HGridReduced false '
    new = 'Z_GridXC 7 Z_IntAccXC 7'
    for key, deck in inputs():
        if key.endswith('0'):
            yield key+'a', deck.replace(old, grid+new)
        if key == '0b20':
            yield key+'b', deck.replace(old, new)
            yield key+'c', deck.replace(old, grid+old)


def decks():
    yield from inputs()
    yield from field_inputs()
    yield from grid_inputs()


def extract(folder, *, cases=decks):
    """Read the static results, finite-field dipoles and rejected dynamic inputs."""
    data = {}
    for key, deck in cases():
        work = folder/key
        text = (work/'calc.out').read_text()
        if (work/'calc.inp').read_text() != deck or not re.search(r'Program Version 7\.0\.0\s', text):
            raise ValueError(f'{key} input or version mismatch')
        row = data[key] = dict(input=deck)
        done = 'ORCA TERMINATED NORMALLY' in text
        if key[-1] in 'ri':
            if done or UNAVAILABLE not in text:
                raise ValueError(f'{key} unexpected outcome, check this version')
            row['error'] = UNAVAILABLE
            continue
        echo = re.findall(r'^\| +\d+> (.*)$', text, re.M)
        if not done or echo[:-1] != deck.splitlines():
            raise ValueError(f'{key} incomplete calculation or different input')
        if '-' in key:
            for block in text.split('DIPOLE MOMENT\n')[1:]:
                before, sep, after = block.partition('Total Dipole Moment    :')
                if not sep:
                    continue
                if re.search(r'Method\s+:\s+SCF\s', before):
                    name = 'scf_dipole'
                elif re.search(r'Method\s+:\s+MP2\s', before) and 'Relaxed density' in before:
                    name = 'dipole'
                else:
                    continue
                value = np.array(after.splitlines()[0].split(), dtype=float)
                if value.shape != (3,) or not np.isfinite(value).all():
                    raise ValueError(f'{key} invalid dipole')
                row[name] = value.tolist()
            if 'scf_dipole' not in row or 'dipole' not in row:
                raise ValueError(f'{key} missing field dipole')
            continue
        marker = 'The raw Cartesian tensor (atomic units):'
        for block in text.split('STATIC POLARIZABILITY TENSOR (Dipole/Dipole)')[1:]:
            before, sep, after = block.partition(marker)
            if not sep:
                continue
            if re.search(r'Method\s+:\s+SCF\s', before):
                name = 'scf_polarizability'
            elif re.search(r'Method\s+:\s+MP2\s', before) and 'Relaxed density' in before:
                name = 'polarizability'
            else:
                continue
            tensor = np.array([line.split() for line in after.splitlines()[1:4]], dtype=float)
            if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
                raise ValueError(f'{key} invalid tensor')
            row[name] = tensor.tolist()
        if 'scf_polarizability' not in row or 'polarizability' not in row:
            raise ValueError(f'{key} missing a static tensor')
    return dict(program='ORCA 7.0.0', runs=data)


def slopes(data, key):
    """Cartesian dipole derivatives at 0.001, 0.0005 and extrapolated."""
    def mu(n):
        return np.array([[data['runs'][f'{key}-{i}-{n}'][name] for i in range(3)]
                         for name in ('scf_dipole', 'dipole')]).swapaxes(-1, -2)

    large, small = [(mu(n)-mu(-n))/(.001*n) for n in (2, 1)]
    return np.stack([large, small, (4*small-large)/3])


def compare(data, name, spin, level=3, gpu=False, rotate=False, unpruned=None):
    tag = {'B2PLYP': 'b2', 'PBE0-DH': 'pbe'}[name]
    keys = ('scf_polarizability', 'polarizability')
    controls, results, out = [], [], {}
    for suffix in ('0q' if rotate else '0'):
        row = data['runs'][f'{spin}{tag}{suffix}']
        mf, opts = reference(name, spin, 'def2-svp', 2 if unpruned else level, rotate=suffix == 'q')
        if unpruned:
            initial = mf.make_rdm1()
            mf = (dft.UKS if spin else dft.RKS)(mf.mol, xc=mf.xc)
            mf.grids.atom_grid = (110, unpruned)
            mf.grids.prune = None
            mf.small_rho_cutoff = 0
            # StreamObject.run forwards positional arguments to the SCF kernel.
            mf.run(initial, conv_tol=1.e-10, conv_tol_grad=1.e-7)
            if not mf.converged:
                raise RuntimeError('unpruned SCF failed')
            _polish(mf, tol=2.e-11)
        r = dh_dynamic.polarizability(mf.to_gpu() if gpu else mf, 0., **opts)
        controls.append(np.array([row[k] for k in keys]))
        results.append(np.array([r[k] for k in keys]))
        out[suffix] = abs(results[-1]-controls[-1]).max(axis=(-1, -2)).tolist()
    if spin == 0:
        finite = slopes(data, f'0{tag}0')
        for key, exact in [('ORCA vs fields', controls[0]), ('library vs fields', results[0])]:
            out[key] = abs(finite-exact).max(axis=(-1, -2)).tolist()
    for label in ('abc' if spin == 0 and tag == 'b2' else 'a'):
        dense = data['runs'][f'{spin}{tag}0{label}']
        out[label] = abs(results[0]-np.array([dense[k] for k in keys])).max(axis=(-1, -2)).tolist()
    if rotate:
        for key, (a, b) in [('ORCA rotation', controls), ('library rotation', results)]:
            out[key] = abs(ROT @ a @ ROT.T-b).max(axis=(-1, -2)).tolist()
    return out


def periodic(name, spin, freq=None, *, k=4, step=None, kinetic=None, gpu=False, tensor=False):
    """Richardson field curvature and analytic SCF/PT2 parts separately."""
    if freq is None:
        freq = [.057 if spin else .071, .125j]
    if step is None:
        step = .002 if spin else .003
    mf, opts = reference(name, spin)
    finite = PeriodicKS(mf, kinetic=kinetic, **opts)
    r = dh_dynamic.polarizability(mf.to_gpu() if gpu else mf, freq, kinetic=kinetic, **opts)
    for idx, w in enumerate(freq):
        a = np.stack([r[key][idx] for key in ('scf_polarizability', 'corr_polarizability')])
        if not tensor:
            v = np.array([.21, .57, -.44])
            v /= np.linalg.norm(v)
            yield w, v @ a @ v, finite.derivative(v, w, step=step, k=k)
            continue
        ref = np.zeros((3, *a.shape))
        for i, axis in enumerate(np.eye(3)):
            ref[:, :, i, i] = finite.derivative(axis, w, step=step, k=k)
            for j, other in enumerate(np.eye(3)[:i]):
                xy = finite.derivative((axis+other)/np.sqrt(2), w, step=step, k=k)
                xy -= .5*(ref[:, :, i, i]+ref[:, :, j, j])
                ref[:, :, i, j] = ref[:, :, j, i] = xy
        yield w, a, ref


def profile(name, spin, gpu=False, repeat=1, solvers=False):
    """Time the property only, optionally forcing the CPU Krylov route."""
    from unittest.mock import patch

    freq = [0., .037, .083j, .15j, .24j]
    mf, opts = reference(name, spin, '6-31g', level=1)

    def measure(obj):
        seconds = []
        for _ in range(repeat):
            start = time.perf_counter()
            r = dh_dynamic.polarizability(obj, freq, **opts)
            seconds.append(time.perf_counter()-start)
        return r['polarizability'], dict(seconds=seconds, isotropic=r['isotropic'].tolist(),
                                        residual=r['residual'])

    host, cpu = measure(mf)
    result = dict(cpu=cpu)
    if gpu:
        a, result['gpu'] = measure(mf.to_gpu())
        result['gpu']['max_error'] = float(abs(a-host).max())
    if solvers:
        with patch.object(mp2_dynamic, '_explicit', return_value=False):
            a, result['krylov'] = measure(mf)
        result['krylov']['max_error'] = float(abs(a-host).max())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--decks', type=Path)
    g.add_argument('--extract', type=Path)
    g.add_argument('--periodic', action='store_true')
    g.add_argument('--profile', action='store_true')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--solvers', action='store_true')
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--name', choices=list(RECIPES))
    p.add_argument('--spin', type=int, choices=(0, 1))
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--kinetic', choices=('dobson', 'plain'))
    p.add_argument('--step', type=float)
    p.add_argument('--freq', type=complex, nargs='+')
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--tensor', action='store_true')
    p.add_argument('--rotate', action='store_true')
    p.add_argument('--level', type=int, default=3)
    p.add_argument('--unpruned', type=int, metavar='NANG',
                   help='use an unpruned (110, NANG) grid for the ORCA comparisons')
    args = p.parse_args()
    if args.repeat < 1:
        p.error('--repeat must be positive')
    if args.decks:
        for key, deck in decks():
            folder = args.decks/key
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'calc.inp').write_text(deck)
        return
    if args.extract:
        args.data.write_text(json.dumps(extract(args.extract), indent=2)+'\n')
        return
    if args.gpu:
        from electrolites import xc_omega
        xc_omega.apply()
    names = [args.name] if args.name else ['B2PLYP', 'PBE0-DH']
    if not args.profile and not args.periodic and args.name not in (None, 'B2PLYP', 'PBE0-DH'):
        p.error('ORCA controls available for B2PLYP and PBE0-DH')
    for name in names:
        for spin in ((0, 1) if args.spin is None else (args.spin,)):
            if args.periodic:
                freq = None if args.freq is None else [x if x.imag else x.real for x in args.freq]
                for w, a, rows in periodic(name, spin, freq, k=args.k, step=args.step,
                                           kinetic=args.kinetic, gpu=args.gpu, tensor=args.tensor):
                    errors = abs(a-rows)
                    if args.tensor:
                        errors = errors.max(axis=(-1, -2))
                    print(name, spin, w, 'errors at h, h/2 and extrapolated (KS, PT2)\n', errors)
            elif args.profile:
                print(name, spin, json.dumps(profile(name, spin, args.gpu, args.repeat, args.solvers)))
            else:
                data = json.loads(args.data.read_text())
                result = compare(data, name, spin, args.level, args.gpu, args.rotate, args.unpruned)
                print(name, spin, 'max tensor errors (SCF, total)', json.dumps(result))


if __name__ == '__main__':
    main()
