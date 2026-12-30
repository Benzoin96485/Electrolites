"""Independent replay of the ORCA 7.0.0 regularized OO-RI-MP2 controls.

Run each generated case.inp as 'orca case.inp >case.out 2>&1'. For
the successful energies also run 'orca_2json case.gbw -json'. The
configuration beside the input requests MOs, S and AO densities.
Use --read DIR --save FILE to collect the compact archive. The normal
run solves the benchmark equations from fresh RHF or UHF orbitals.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from electrolites.oomp2 import OOMP2
from .oomp2 import PATH as ORIGINAL, reference, _Incomplete, solve_incomplete
from .regmp2_kappa import same_spin

PATH = ORIGINAL.with_name('oomp2_regularization.json')
CONFIG = dict(MOCoefficients=True, BasisSet=True, **{'1elIntegrals': ['S']}, Densities=['all'])

EXTRA = {
    'h3pp': (2, 1, 'H 0 0 0; H 0 .2 .7; H .2 0 1.8'),
    'hhp': (1, 1, 'H 0 0 0; H .1 .2 1.16'),
    'hehp': (1, 0, 'He 0 0 0; H -.2 .1 .96'),
    'heh': (0, 1, 'He 0 0 0; H .07 .2 1.3'),
    'water_u': (0, 0, 'O 0 0 0; H .1 .75 .52; H 0 -.78 .6'),
    'h3': (0, 1, 'H 0 0 0; H 0 .2 .7; H .2 0 1.8'),
    'ch2': (0, 2, 'C .04 0 0; H .03 1.01 .42; H .1 -1.02 .45'),
    'nh2b': (0, 1, 'N 0 0 0; H .1 .8 .593; H -.11 -.73 .65'),
}


def extra_inputs():
    for name, (charge, spin, xyz) in EXTRA.items():
        for kappa in (.55, .81, 1.45):
            header = ('! UHF OO-RI-MP2 NoRI NoFrozenCore ExtremeSCF NoSym def2-SVP def2-SVP/C\n'
                      f'%mp2 DoRegMP2 true RegMP2Type 0 RegMP2Kappa {kappa} end\n')
            inp = header + f'* xyz {charge} {1+spin}\n'+xyz.replace('; ', '\n')+'\n*\n'
            yield f'{name}-extra-{kappa}', name, kappa, inp


def controls():
    for atom in ('hhp', 'h3pp', 'water_u'):
        charge, spin, xyz = EXTRA[atom]
        for kind, par in [('bare', 0.), ('sigma', .9), ('sigma2', .9), ('kappa', 100.)]:
            header = '! UHF OO-RI-MP2 NoRI NoFrozenCore ExtremeSCF NoSym def2-SVP def2-SVP/C\n'
            if par:
                t = ['kappa', 'sigma', 'sigma2'].index(kind)
                label = 'Sigma' if t else 'Kappa'
                header += f'%mp2 DoRegMP2 true RegMP2Type {t} RegMP2{label} {par} end\n'
            inp = header+f'* xyz {charge} {1+spin}\n'+xyz.replace('; ', '\n')+'\n*\n'
            yield f'{atom}-control-{kind}', atom, kind, par, inp


def cases():
    original = json.loads(ORIGINAL.read_text())['cases']
    for name in ('h2o', 'nh2'):
        template = original[name+'_ookappa']['input']
        for k, method in enumerate(('kappa', 'sigma', 'sigma2')):
            for nf in (0, 1):
                inp = template.replace('NoFrozenCore', 'FrozenCore' if nf else 'NoFrozenCore')
                if k:
                    inp = inp.replace('RegMP2Type 0 RegMP2Kappa 1.45',
                                      f'RegMP2Type {k} RegMP2Sigma 0.9')
                key = f'{name}-{method}-{nf}'
                par = .9 if k else 1.45
                yield key, name, method, par, inp
                yield key+'-grad', name, method, par, inp.replace('! ', '! EnGrad ', 1)
    for key, name, par, inp in extra_inputs():
        yield key, name, 'kappa', par, inp
    yield from controls()


@lru_cache(maxsize=16)
def scf_reference(name):
    if name not in EXTRA:
        return reference(name)
    charge, spin, xyz = EXTRA[name]
    mol = gto.M(atom=xyz, charge=charge, spin=spin, basis='def2-svp', verbose=0)
    mf = scf.uhf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'{name} SCF failed')
    return mf


def coefficients(data):
    """ORCA to PySCF real spherical order, only s,p,d in these def2-SVP decks."""
    s = np.array(data['S-Matrix'])
    labels = data['MolecularOrbitals']['OrbitalLabels'][:len(s)]
    order = []
    while len(order) < len(labels):
        n = len(order)
        j = labels[n].split()[-1].lstrip('0123456789')
        local = {'s': [0], 'pz': [1, 2, 0], 'dz2': [4, 2, 0, 1, 3]}[j]
        order.extend(n+i for i in local)
    arrays = np.asarray([m['MOCoefficients'] for m in data['MolecularOrbitals']['MOs']])
    c = [x.T[order] for x in np.split(arrays, len(arrays)//len(s))]
    return s[np.ix_(order, order)], c, order


def matrices(data):
    s, c, order = coefficients(data)
    idx = np.ix_(order, order)
    d = data['Densities']
    den = np.array(d['pmp2re'])[idx]
    spin = np.array(d.get('rmp2re', np.zeros_like(s)))[idx]
    return s, c, den, spin


def extract(path, key, inp):
    work = path/key
    if (work/'case.inp').read_text() != inp:
        raise ValueError(f'input mismatch for {key}')
    out = (work/'case.out').read_text()
    if not re.search(r'Program Version\s+7\.0\.0', out):
        raise ValueError(f'unexpected ORCA version for {key}')
    disabled = 'in OO-RI-MP2 calculations frozen core orbitals are not allowed' in out
    if key.endswith('-grad'):
        if ('Regularized MP2 density is not available yet' not in out
                or 'FINAL SINGLE POINT ENERGY' in out):
            raise ValueError(f'unexpected EnGrad result for {key}')
        return dict(stopped='density unavailable', disabled=disabled), None
    if 'ORCA TERMINATED NORMALLY' not in out:
        raise ValueError(f'incomplete output for {key}')
    data = json.loads((work/'case.json').read_text())['Molecule']
    obs = matrices(data)
    s, _, dm, spin = obs
    # The output prints the COM origin to six places. Recover the
    # extra digits independently from the nuclear dipole contribution.
    from pyscf.lib.parameters import BOHR
    if data['CoordinateUnits'] != 'Angs':
        raise ValueError('expected Cartesian coordinates in angstroms')
    z = np.array([atom['NuclearCharge'] for atom in data['Atoms']])
    coords = np.array([atom['Coords'] for atom in data['Atoms']])/BOHR
    prop = (work/'case.property.txt').read_text()
    raw = prop.rsplit('&dipoleNucContrib', 1)[1].split('&dipoleTotal')[0]
    nuc = np.array([float(x.split()[1]) for x in raw.splitlines() if len(x.split()) == 2])
    origin = (z @ coords-nuc)/z.sum()
    printed = re.findall(r'Position of electric origin\s+\.\.\.\s+([^\n]+)', out)[-1]
    np.testing.assert_allclose(origin, [float(x) for x in printed.split()], rtol=0., atol=6.e-7)

    def last(prefix):
        return float(re.findall(prefix+r'\s*([+\-0-9.]+)', out)[-1])

    dip = re.findall(r'Total Dipole Moment\s*:\s*([-+.\d]+\s+[-+.\d]+\s+[-+.\d]+)', out)[-1]
    return dict(scf=last(r'Total Energy\s+:'), total=last('FINAL SINGLE POINT ENERGY'),
                ref=last(r'Reference Energy\s+='), corr=last('RI-MP2 CORRELATION ENERGY:'),
                number=float(np.sum(s*dm)), spin=float(np.sum(s*spin)),
                dipole=[float(x) for x in dip.split()], origin=origin.tolist(), disabled=disabled), obs


def options(method, par):
    return {method: par} if par else {}


def diagnostic(name, method, par, exchange=True):
    oo = _Incomplete(scf_reference(name), 'def2-svp-ri', **options(method, par))
    oo.weight_df, oo.exchange = .5, exchange
    return oo


def correction(oo, r):
    if not (oo.uhf and oo.reg.kind == 'kappa'):
        return 0.
    return sum(same_spin(b, e[n:]-e[:n, None], oo.reg.value)[1]
               for b, e, n in zip(r['b'], r['e'], oo.nocc))


def trace(oo):
    number = [np.trace(p) for p in oo._r['p']]
    return (oo.mol.nelectron+oo.weight*sum(number),
            oo.mol.spin+(number[0]-number[1] if oo.uhf else 0.))


def norm(oo, r):
    return max(abs(g[n:, :n]).max(initial=0.) for g, n in zip(r['grad'], oo.nocc))


def check_matrices(name, method, par, row, obs):
    """Reevaluate at exported orbitals, separate from the independent solve."""
    s, cs, den, spin = obs
    oo = diagnostic(name, method, par)
    oo._setup()
    if np.max(abs(oo.s1-s)) > 1.e-7 or len(cs) != len(oo.nocc):
        raise ValueError('unexpected basis or reference')
    c = []
    for x in cs:
        eig, u = np.linalg.eigh(x.T @ oo.s1 @ x)
        if np.max(abs(eig-1)) > 1.e-6:
            raise ValueError('nonorthogonal exported orbitals')
        c.append(x @ (u/np.sqrt(eig)) @ u.T)
    r = oo._evaluate(c)
    full = OOMP2(oo._scf, 'def2-svp-ri', **options(method, par))
    full._setup()
    rho = [(den+spin)*.5, (den-spin)*.5] if oo.uhf else [.5*den]
    error = 0.
    for x, p, n, dm in zip(r['c'], r['p'], oo.nocc, rho):
        d = x.T @ s @ dm @ s @ x
        error = max(error, np.max(abs(d-np.diag(np.arange(len(x.T)) < n)-p)))
    return dict(matrix=error, full=norm(full, full._evaluate(c)), replay=norm(oo, r),
                etot=r['e_tot']+correction(oo, r)-row['total'])


def compare(name, method, par, row):
    oo = solve_incomplete(diagnostic(name, method, par), tol=2.e-9)
    number, spin = trace(oo)
    dip = oo.dipole(unit='AU')-(oo.mol.atom_charges().sum()-number)*np.array(row['origin'])
    return dict(energy=oo.e_tot+correction(oo, oo._r)-row['total'],
                ref=oo.e_ref-row['ref'], number=number-row['number'], spin=spin-row['spin'],
                dipole=np.max(abs(dip-row['dipole'])))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--write', type=Path)
    source.add_argument('--read', type=Path)
    cli.add_argument('--save', type=Path)
    args = cli.parse_args()
    if args.save and not args.read:
        cli.error('--save requires --read')
    data = {} if args.read or args.write else json.loads(PATH.read_text())
    for key, name, method, par, inp in cases():
        if args.write:
            p = args.write/key
            p.mkdir(parents=True, exist_ok=True)
            (p/'case.inp').write_text(inp)
            (p/'case.json.conf').write_text(json.dumps(CONFIG)+'\n')
            continue
        if args.read:
            data[key], obs = extract(args.read, key, inp)
        if 'stopped' in data[key]:
            print(key, data[key]['stopped'])
            continue
        if args.read:
            diff = check_matrices(name, method, par, data[key], obs)
        else:
            diff = compare(name, method, par, data[key])
        print(key, {k: float(v) for k, v in diff.items()}, flush=True)
    if args.save:
        args.save.write_text(json.dumps(data, indent=1)+'\n')


if __name__ == '__main__':
    main()
