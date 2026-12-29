"""Magnetic picture change, ORCA 7 controls and independent p-shell integrals.

python -m benchmarks.magnetic_pc --inputs DIR
# Run ORCA in each directory containing calc.inp, redirecting stdout to calc.out.
python -m benchmarks.magnetic_pc --collect DIR
python -m benchmarks.magnetic_pc

ORCA inputs use P = 10**6 MHz bohr**3 to expose small integral differences.
All references below are divided by P. Every state is a doublet (2S = 1).
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
from scipy import linalg

from electrolites import efg_hfc, magnetic_pc
from electrolites.scalar_rel import ScalarHelper, scalar_relativistic

DATA = Path(__file__).parent / 'data/magnetic_pc_orca7.json'
C_ORCA = 137.0359895
SYSTEMS = {
    'na': [('Na', 0, 0, 0)],
    'nh2': [('N', 0, 0, .1), ('H', .1, 1.6, -.9), ('H', 0, -1.4, -1.)],
    'ph2': [('P', 0, 0, .2), ('H', .4, 2.1, -1.1), ('H', .2, -1.8, -1.3)]
}
ATOMIC = {
    'na': ('Na', 11, [12.]), 'na2': ('Na', 11, [12., 3.]),
    'ga': ('Ga', 31, [120.]), 'ga2': ('Ga', 31, [120., 19.])
}
CASES = ('nr0', 'dkh11', 'dkh22', 'x2c1', 'x2c2')
MOLECULAR = {s: CASES + ('dkh22_gauss', 'x2c2_gauss') for s in SYSTEMS}
MOLECULAR['nh2'] += ('dkh21', 'x2c0')
MOLECULAR['na'] += ('zora1',)


def _options(case):
    tag = case.removesuffix('_gauss')
    return tag[:-1], int(tag[-1]), tag != case


def _basis(label):
    return {s: gto.uncontract(gto.load('cc-pvdz-dk', s)) for s, *_ in SYSTEMS[label]}


def orca_input(label, case, atomic=False):
    method, order, finite = _options(case)
    key = method.upper() if method != 'nr' else ''
    lines = [f'! UHF {key} NoRI NoCOSX VeryTightSCF Bohrs NoAutoStart']
    if atomic:
        lines[0] += ' HCore'
    else:
        lines += ['%scf Thresh 1e-14 TCut 1e-15 TolG 1e-9 TolE 1e-13 '
                  'TolX 1e-9 TolErr 1e-10 MaxIter 256 end']
    if key:
        lines += ['%rel', f' PictureChange {order}']
        if not atomic:
            lines += [f' FiniteNuc {str(finite).lower()}']
        lines += [' OneCenter false']
        if key == 'ZORA':
            lines += [' ModelPot 1,0,0,0']
        lines += ['end']
    if key == 'ZORA':
        lines += ['%method IntAcc 12 end']
    lines += ['%basis']
    if atomic:
        site, z, exponents = ATOMIC[label]
        lines += [f' NewGTO {site}']
        for exponent in exponents:
            lines += [' P 1', f'  1 {exponent} 1.']
        lines += [' end', 'end', f'* xyz {z-1} 2', f'{site} 0 0 0']
    else:
        site = SYSTEMS[label][0][0]
        for sym, basis in _basis(label).items():
            lines += [f' NewGTO {sym}']
            for ell, (exponent, _) in basis:
                lines += [f'  {"SPDFGH"[ell]} 1', f'   1 {exponent:.14f} 1.0000']
            lines += [' end']
        lines += ['end', '* xyz 0 2', *[' '.join(map(str, a)) for a in SYSTEMS[label]]]
    lines += ['*', '%eprnmr', f' Nuclei = all {site} {{aiso, adip, PPP=1000000}}', 'end', '']
    return '\n'.join(lines)


def parse(path, atomic):
    text = path.read_text()
    if not all(x in text for x in ('Program Version 7.0.0 ', 'ORCA TERMINATED NORMALLY',
                                   'P=1000000.0000 MHz.au**3')):
        raise ValueError(f'incomplete or incompatible ORCA output in {path}')
    energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(-[.0-9]+)', text)[1])
    lines = text.split(' Total HFC matrix')[-1].splitlines()[2:5]
    raw = np.asarray([line.split() for line in lines], float) / 1.e6
    if raw.shape != (3, 3):
        raise ValueError(f'expected a 3 by 3 HFC tensor in {path}')
    if atomic:
        iso = np.trace(raw) / 3
        return [energy, iso, np.linalg.eigvalsh(raw)[-1] - iso]
    return [energy, *raw[np.triu_indices(3)]]


def reference(root, collect):
    data = {'program': 'ORCA 7.0.0 UHF, P=1000000 MHz bohr^3, 2S=1',
            'units': 'Energy (Eh) and A/P (bohr^-3)',
            'examples_columns': 'energy, xx, xy, xz, yy, yz, zz',
            'pctrl_columns': 'energy, iso, SD parallel'}
    for part, systems in [('examples', MOLECULAR), ('pctrl', dict.fromkeys(ATOMIC, CASES))]:
        data[part] = {}
        for label, cases in systems.items():
            for case in cases:
                name = label + '_' + case
                directory = root / part / name
                if collect:
                    data[part][name] = parse(directory / 'calc.out', part == 'pctrl')
                else:
                    directory.mkdir(parents=True, exist_ok=True)
                    source = orca_input(label, case, part == 'pctrl')
                    (directory / 'calc.inp').write_text(source)
    if collect:
        DATA.write_text(json.dumps(data, indent=2) + '\n')


def radial(z, exponents, method, order):
    """p_z = N_a z exp(-a r²). Analytic radial integrals in a scalar RKB basis.

    Return E, FC, SD_parallel and a diagnostic with only the traceless
    magnetic LS matrix transposed. The latter is never used by the solver.
    """
    c = C_ORCA
    b = np.asarray(exponents)
    a = b[:, None]
    norm = 2*np.sqrt(b)*(2*b/np.pi)**.75
    ab = norm[:, None]*norm
    d = a+b
    s = ab*np.pi**1.5/(2*d**2.5)
    t = s*5*a*b/d
    v = -z*ab*2*np.pi/(3*d**2)
    w = v*(d+8*a*b/d)
    iso = ab*4*np.pi*(b-a)/(9*d**2)
    sd = ab*8*np.pi*b/(15*d**2) - iso
    zero = np.zeros_like(t)
    if method == 'nr':
        vals, vecs = linalg.eigh(t+v, s)
        r = vecs[:, 0]
        return vals[0], 0., r@(sd+sd.T)@r, r@(sd+sd.T)@r
    free = np.block([[zero, t], [t, -t]])
    pot = linalg.block_diag(v, w/(4*c**2))
    metric = linalg.block_diag(s, t/(2*c**2))
    n = len(b)
    if method == 'x2c':
        # Here a single electron occupies a positive-energy eigenstate.
        # The X, R derivatives drop out of its expectation value.
        vals, vecs = linalg.eigh(free+pot, metric)
        r = vecs[:, n]
        return vals[n], *(2*r[:n]@m@r[n:] for m in (iso, sd, sd.T))
    e, q = linalg.eigh(free, metric)

    def block(m):
        perturb = q.T @ (pot + np.block([[zero, m], [m.T, zero]])) @ q
        h = np.diag(e[n:]) + perturb[n:, n:]
        if order == 2:
            k = perturb[n:, :n]
            part = (k / (e[n:, None]-e[:n])) @ k.T
            h += (part + part.T) / 2
        return h

    vals, vecs = linalg.eigh(block(zero))
    r = vecs[:, 0]
    # The DKH2 matrix is quadratic in the field so this odd part is exact.
    return vals[0], *(r@(block(m) - block(-m))@r/2 for m in (iso, sd, sd.T))


def atomic_values(label, case):
    sym, z, exponents = ATOMIC[label]
    method, order, _ = _options(case)
    mol = gto.M(atom=f'{sym} 0 0 0', charge=z-1, spin=1, verbose=0,
                basis=[[1, [a, 1.]] for a in exponents])
    helper = ScalarHelper(mol, method, light_speed=C_ORCA)
    pz = np.arange(2, mol.nao, 3)
    j = np.ix_(pz, pz)
    e, u = linalg.eigh(helper.get_hcore()[j], mol.intor('int1e_ovlp')[j])
    spin, _ = magnetic_pc.magnetic_operators(helper, 0, picture_change=order)
    vec = np.zeros(mol.nao)
    vec[pz] = u[:, 0]
    tensor = vec @ spin @ vec
    iso = np.trace(tensor)/3
    return np.array([e[0], iso, tensor[2, 2] - iso]), radial(z, exponents, method, order)


def molecular_values(label, case):
    method, order, finite = _options(case)
    xyz = [(s, coord) for s, *coord in SYSTEMS[label]]
    mol = gto.M(atom=xyz, unit='Bohr', spin=1, basis=_basis(label), verbose=0,
                nucmod=gto.mole.dyall_nuc_mod if finite else {})
    opts = dict(potential='nuclear', grid=(450, 110)) if method == 'zora' else {}
    mf = scalar_relativistic(scf.UHF(mol), method, light_speed=C_ORCA, **opts)
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-9
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'{label} {case} failed to converge')
    a = efg_hfc.hfc(mf, atoms=[0], picture_change=order)[0]
    prefactor = efg_hfc._hyperfine_site(mol, 0, None)[2]
    tensor = (a['A'] + a['A'].T) / (2 * prefactor)
    return np.array([mf.e_tot, *tensor[np.triu_indices(3)]])


def compare():
    data = json.loads(DATA.read_text())
    print('Radial controls. Last column uses the transposed SD integral as a diagnostic.')
    print(f'{"case":18s} {"dE":>10s} {"dFC":>10s} {"dSD":>10s} {"dSD(T)":>10s}')
    for name, ref in data['pctrl'].items():
        ours, analytic = atomic_values(*name.split('_'))
        np.testing.assert_allclose(ours, analytic[:3], atol=3.e-8, rtol=1.e-11)
        de, fc, sd = ours - ref
        print(f'{name:18s} {de:10.2e} {fc:10.2e} {sd:10.2e} {analytic[3]-ref[2]:10.2e}')
    print('UHF. Symmetric tensor compared in the input Cartesian frame.')
    print(f'{"case":18s} {"dE":>10s} {"dFC":>10s} {"max|dSD|":>10s}')
    for name, ref in data['examples'].items():
        diff = molecular_values(*name.split('_', 1)) - ref
        iso = (diff[1] + diff[4] + diff[6]) / 3
        diff[[1, 4, 6]] -= iso
        print(f'{name:18s} {diff[0]:10.2e} {iso:10.2e} {abs(diff[1:]).max():10.2e}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--inputs', type=Path)
    flags.add_argument('--collect', type=Path)
    args = parser.parse_args()
    if args.inputs or args.collect:
        reference(args.inputs or args.collect, bool(args.collect))
    else:
        compare()
