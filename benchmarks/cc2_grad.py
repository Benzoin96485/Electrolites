"""CC2 analytic force, relaxed density and independent finite-difference controls."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf import scf

from benchmarks.ccsdtq_orca import CASES, molecule, orca_input
from benchmarks.triplet_grad import _polish
from electrolites.cc_triples import IterativeCC, _cc2_residual

DATA = Path(__file__).with_name('data')/'cc2_grad_orca7.json'
AUX = 'def2-svp-ri'
JKFIT = 'def2-universal-jkfit'
FIELD = np.array([.6, -.48, .64])
STEP = .0005
NAMES = ('water', 'nh2', 'h4', 'nh2_all', 'ch2', 'water_631g', 'nh2_631g')


def displacement(mol):
    v = np.random.default_rng(2211).normal(size=(mol.natm, 3))
    v -= v.mean(axis=0)
    return v/np.linalg.norm(v)


def inputs(name, finite=False):
    mol = molecule(name)
    ref = 'UHF' if mol.spin else 'RHF'
    base = orca_input(name, 'CC2', ref)
    grad = (base.replace('NoAutoStart', 'NoAutoStart EnGrad')
            .replace('MaxIter 120', 'MaxIter 120 Density Relaxed'))
    yield name, grad
    yield name+'-tight', grad.replace('%scf ', '%method Z_Tol 1e-11 end\n%scf ')
    if finite:
        for index, k in enumerate((-2, -1, 1, 2)):
            field = ','.join(f'{a:.14f}' for a in k*STEP*FIELD)
            moved = mol.atom_coords()+k*2*STEP*displacement(mol)
            xyz = [f'{mol.atom_symbol(i)} {x:.15f} {y:.15f} {z:.15f}'
                   for i, (x, y, z) in enumerate(moved)]
            yield f'{name}-field{index}', base.replace(
                '%scf ', f'%scf EField {field} EFieldOrigin 0,0,0 ')
            yield f'{name}-geom{index}', base.replace(
                CASES[name][0].replace('; ', '\n'), '\n'.join(xyz))


def decks(folder, names=NAMES):
    for name in names:
        for key, deck in inputs(name, name in ('water', 'nh2')):
            target = folder/key
            target.mkdir(parents=True, exist_ok=True)
            (target/'calc.inp').write_text(deck)


def extract(folder):
    records = {}
    for name in NAMES:
        n = molecule(name).natm
        for key, inp in inputs(name, name in ('water', 'nh2')):
            path = folder/key
            output = (path/'calc.out').read_text()
            echo = re.findall(r'^\| +\d+> (.*)$', output, re.M)
            if ((path/'calc.inp').read_text() != inp or echo[:-1] != inp.splitlines()
                    or not re.search(r'Program Version 7\.0\.0\s', output)
                    or 'ORCA TERMINATED NORMALLY' not in output
                    or not re.search(r'Correlation treatment\s+\.\.\. CC2\s', output)):
                raise ValueError('incomplete or incorrect run '+key)
            energy = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?[\d.]+)', output)[-1])
            row = records[key] = dict(input=inp, energy=energy)
            if 'EnGrad' not in inp:
                continue
            if 'CARTESIAN GRADIENT (ANALYTIC)' not in output:
                raise ValueError('missing analytic gradient '+key)
            raw = (path/'calc.engrad').read_text().split('# The current gradient')[1]
            grad = np.array(re.findall(r'^\s*(-?\d+\.\d+)\s*$', raw, re.M), dtype=float)
            row['gradient'] = grad.reshape(n, 3).tolist()
            row['z_last'] = float(re.findall(r'\|\|err\|\|_max\s+=\s+(\S+)', output)[-1])
            for item in output.split('DIPOLE MOMENT\n')[1:]:
                if not re.search(r'Method\s+:\s+AUTOCI\s', item):
                    continue
                label = re.search(r'Level\s+:\s+(\w+) density', item)[1].lower()
                value = re.search(r'Total Dipole Moment\s+:\s+(.+)', item)[1]
                row[label] = np.array(value.split(), dtype=float).reshape(3).tolist()
            if not {'unrelaxed', 'relaxed'} <= row.keys():
                raise ValueError('missing AUTOCI dipole '+key)
    return dict(program='ORCA 7.0.0', units='hartree, hartree/bohr, e bohr', runs=records)


def reference(mol, *, field=None, one=None, jfit=False, gpu=False):
    """All orbital and SCF-energy terms are recomputed even for a field."""
    xp = np
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if jfit:
        mf = mf.density_fit(auxbasis=JKFIT)
    if gpu:
        import cupy as xp
        mf = mf.to_gpu()
    if field is not None or one is not None:
        h = mf.get_hcore()
        if field is not None:
            h += xp.asarray(np.einsum('x,xmn->mn', field, mol.intor('int1e_r')))
            nuc = mol.energy_nuc()-mol.atom_charges() @ mol.atom_coords() @ field
            mf.energy_nuc = lambda *args, **kw: nuc
        else:
            h = h + xp.asarray(one)
        mf.get_hcore = lambda *args, **kw: h
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    _polish(mf, tol=1.e-10 if gpu else 2.e-12)
    return mf


def slope(energies, step):
    a, b, c, d = energies
    large, small = (d-a)/(4*step), (c-b)/(2*step)
    return np.array([large, small, (4*small-large)/3])


def independent(mf, **opt):
    """Refine the folded spatial/spin-block equations, without Lambda or Z."""
    calc = IterativeCC(mf, 'cc2', **opt)
    calc.conv_tol, calc.conv_tol_normt = 1.e-10, 1.e-7
    calc.max_cycle = 120
    calc.run()
    if not calc.converged:
        raise RuntimeError('independent CC2 calculation failed')
    t1 = [calc.t1] if calc.restricted else calc.t1
    # DIIS may stagnate close to machine precision. At this point plain
    # damped Jacobi is enough to remove energy noise on these molecules.
    for _ in range(100):
        r, e, _ = _cc2_residual(calc.factors, t1, calc.max_memory)
        if max(float(abs(x).max()) for x in r if x.size) < 5.e-13:
            return float(mf.e_tot)+e
        for s, (t, x) in enumerate(zip(t1, r)):
            t += .8*x/calc.factors.gap(s)
    raise RuntimeError('independent CC2 refinement failed')


def probe(mol, seed=867):
    """Dense Hermitian AO perturbation. Independent spin blocks for UHF."""
    shape = ((2,) if mol.spin else ())+(mol.nao, mol.nao)
    x = np.random.default_rng(seed).normal(size=shape)
    x += x.swapaxes(-1, -2)
    return x/np.linalg.norm(x)


def finite(name, *, auxbasis=None, jfit=False, gpu=False, full=False, one=None):
    """Derivatives of the independent IterativeCC energy at two step sizes."""
    mol = molecule(name)
    opt = dict(frozen=CASES[name][3], auxbasis=auxbasis)

    def energy(k, *, move=None, field=None, perturb=None):
        m = mol
        if move is not None:
            m = mol.set_geom_(mol.atom_coords()+k*move, unit='Bohr', inplace=False)
        v = None if field is None else k*field
        one = None if perturb is None else k*perturb
        mf = reference(m, field=v, one=one, jfit=jfit, gpu=gpu)
        return independent(mf, **opt)

    def values(step, **kw):
        return slope([energy(k*step, **kw) for k in (-2, -1, 1, 2)], step)

    if one is not None:
        return values(STEP, perturb=one)
    if full:
        v = np.eye(mol.natm*3).reshape(-1, mol.natm, 3)
        g = np.array([values(2*STEP, move=x) for x in v]).T.reshape(3, mol.natm, 3)
        mu = -np.array([values(STEP, field=x) for x in np.eye(3)]).T
        return g, mu
    return values(2*STEP, move=displacement(mol)), -values(STEP, field=FIELD)


def compare(name, records, device='cpu'):
    from electrolites.cc2_grad import kernel
    mol = molecule(name)
    result = kernel(reference(mol), frozen=CASES[name][3], device=device)
    errors = {}
    for end in ('', '-tight'):
        r = records[name+end]
        errors[end or 'default'] = dict(
            energy=abs(r['energy']-result.e_tot), gradient=abs(r['gradient']-result.de).max(),
            dipole=abs(r['relaxed']-result.dipole).max(),
            unrelaxed_bare=abs(r['unrelaxed']-result.bare_dipole).max(),
            unrelaxed_fixed=abs(r['unrelaxed']-result.fixed_dipole).max(), z_last=r['z_last'])
    if name+'-geom0' in records:
        for key, val, step in [('geom', np.vdot(result.de, displacement(mol)), 2*STEP),
                               ('field', -result.dipole @ FIELD, STEP)]:
            e = [records[f'{name}-{key}{i}']['energy'] for i in range(4)]
            errors[key] = abs(slope(e, step)-val).tolist()
    return errors


def numerical(name, *, auxbasis=None, jfit=False, gpu=False, full=False):
    """Independent total-energy checks. The AO perturbation uses host UHF."""
    from electrolites.cc2_grad import kernel
    mol = molecule(name)
    mf = reference(mol, jfit=jfit, gpu=gpu)
    result = kernel(mf, frozen=CASES[name][3], auxbasis=auxbasis)
    geom, mu = finite(name, auxbasis=auxbasis, jfit=jfit, gpu=gpu, full=full)
    analytic = result.de if full else np.vdot(result.de, displacement(mol))
    dip = result.dipole if full else result.dipole @ FIELD
    perturb = probe(mol)
    dh = finite(name, auxbasis=auxbasis, jfit=jfit, one=perturb)

    def errors(a):
        return np.max(np.abs(a).reshape(3, -1), axis=1).tolist()

    return dict(backend=result.backend, e_tot=result.e_tot, residual=result.residual,
                gradient=errors(geom-analytic), dipole=errors(mu-dip),
                density=errors(dh-np.sum(result.dm1*perturb)),
                translation=float(np.linalg.norm(result.de.sum(0))),
                torque=float(np.linalg.norm(np.cross(mol.atom_coords(), result.de).sum(0))))


def timing(name, *, auxbasis=None, jfit=False, gpu=False, basis=None, repeat=2):
    """Compare complete derivatives on identical converged host orbitals."""
    from electrolites.cc2_grad import kernel
    mol = molecule(name)
    if basis:
        mol.basis = basis
        mol.build(verbose=0)
    mf = reference(mol, jfit=jfit)
    results = []
    for device in (['cpu', 'gpu'] if gpu else ['cpu']):
        for _ in range(repeat):
            if device == 'gpu':
                import cupy as cp
                cp.cuda.runtime.deviceSynchronize()
            start = time.perf_counter()
            r = kernel(mf, device=device, frozen=CASES[name][3], auxbasis=auxbasis)
            if device == 'gpu':
                cp.cuda.runtime.deviceSynchronize()
            seconds = time.perf_counter()-start
            if not results:
                cpu = r
            results.append(dict(backend=r.backend, seconds=seconds, nao=mol.nao,
                                solver=r.solver, e_tot=r.e_tot, residual=r.residual,
                                gradient=abs(r.de-cpu.de).max(),
                                dipole=abs(r.dipole-cpu.dipole).max(),
                                density=abs(r.dm1-cpu.dm1).max()))
    return results


def linearity(name):
    """Compare small signed DF Fock responses with and without explicit factors."""
    import cupy as cp
    from electrolites.cc2_grad import _response
    mol = molecule(name)
    mf = reference(mol, jfit=True)
    gpu = mf.to_gpu()
    dm = probe(mol)
    target = mf.gen_response(hermi=1)(dm)
    response = _response(gpu, cp)
    result = {}
    for scale in (1., 1.e-11):
        small = cp.asarray(dm)*scale
        raw = gpu.gen_response(hermi=1)(small)
        out = response(small)
        result[str(scale)] = dict(plain=abs(cp.asnumpy(raw)/scale-target).max(),
                                  factored=abs(cp.asnumpy(out)/scale-target).max())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--decks', type=Path, help='generate ORCA 7 inputs in this directory')
    action.add_argument('--extract', type=Path, help='validate and read completed ORCA 7 runs')
    action.add_argument('--finite', action='store_true', help='compare independent energy slopes')
    action.add_argument('--timing', action='store_true', help='compare complete derivatives')
    action.add_argument('--linearity', action='store_true', help='test GPU DF linearity')
    parser.add_argument('--data', type=Path, default=DATA, help='ORCA 7 JSON archive')
    parser.add_argument('--names', nargs='+', default=NAMES, choices=NAMES)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--full', action='store_true', help='all geometry and field components')
    parser.add_argument('--fit', nargs='?', const=AUX, help='use RI for CC2, optionally specify basis')
    parser.add_argument('--jfit', action='store_true', help='use DF for SCF')
    parser.add_argument('--basis', help='orbital basis override for timing only')
    parser.add_argument('--repeat', type=int, default=2, help='timing repetitions per device')
    args = parser.parse_args()
    if args.basis and not args.timing:
        parser.error('--basis requires --timing')
    if (args.fit or args.jfit) and not (args.finite or args.timing):
        parser.error('the ORCA archive uses conventional integrals')
    if args.full and not args.finite:
        parser.error('--full requires --finite')
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    if args.decks:
        return decks(args.decks, args.names)
    if args.extract:
        args.data.write_text(json.dumps(extract(args.extract), indent=2)+'\n')
        return
    if not (args.finite or args.timing):
        records = json.loads(args.data.read_text())['runs']
    for name in args.names:
        opt = dict(auxbasis=args.fit, jfit=args.jfit, gpu=args.gpu)
        if args.finite:
            info = numerical(name, full=args.full, **opt)
        elif args.linearity:
            info = linearity(name)
        elif args.timing:
            info = timing(name, basis=args.basis, repeat=args.repeat, **opt)
        else:
            info = compare(name, records, 'gpu' if args.gpu else 'cpu')
        print(json.dumps({name: info}), flush=True)


if __name__ == '__main__':
    main()
