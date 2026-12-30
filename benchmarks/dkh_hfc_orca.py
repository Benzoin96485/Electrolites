"""Reproducible SOC0 hyperfine probes and a single p-shell identity.

See docs/M6_DKH_HFC.md. --inputs DIR writes the decks. Run ORCA 7 in
the individual directories and redirect output to calc.out. --collect DIR
prints the new archive or writes it to --output FILE. Run without flags
to compare the committed values. --densities DIR additionally checks
the response matrices from orca_2json.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks import magnetic_pc as ref, magnetic_pc_orientations as frames
from benchmarks import magnetic_pc_sandhoefer as one
from electrolites import dkh_hfc, efg_hfc, magnetic_pc
from electrolites._polar_response import _orbitals
from electrolites.scalar_rel import scalar_relativistic

ARCHIVE = Path(__file__).with_name('data')/'dkh_hfc_orca7.json'
MODELS = {'pmodel': [(1., 2.2), (3., 2.2), (6., 2.2), (12., 2.2)],
          'more': [(.8, 1.55), (2., 1.84), (4., 2.7), (8., 1.4)]}
SYSTEMS = {'pilot': ('base', 'nh2', 'ph2'), 'tight': ('base', 'nh2', 'ph2'),
           'more': ('tilt', 'heh3', 'phf')}
ORDERS = {'pilot': ('nr0', 'dkh11', 'dkh20', 'dkh21', 'dkh22', 'dkh22_gauss'),
          'tight': ('dkh11', 'dkh21', 'dkh22', 'dkh22_gauss'), 'more': ('dkh21', 'dkh22')}
FLAGS = ' SOCType 3\n SOCFlags 1,0,0,0\n SOCMaxCenter 4\n'
CONFIG = {'MOCoefficients': False, 'BasisSet': True, '1elIntegrals': ['S'], 'Densities': ['all']}


def pdeck(zeta, order, r):
    return f"""! UHF DKH2 NoRI NoCOSX VeryTightSCF Bohrs NoAutoStart HCore NoSym
%rel
{FLAGS} PictureChange {order}
 FiniteNuc false
 OneCenter false
end
%scf
 Thresh 1e-14
 TCut 1e-15
end
%basis
 NewGTO F
  P 1
   1 {zeta} 1.0
 end
 NewGTO H
  S 1
   1 200.0 1.0
 end
end
* xyz 9 2
F 0.0 0.0 0.0
H 0.0 0.0 {r}
*
%eprnmr
 Tol 1e-12
 Nuclei = all F {{aorb, PPP=10000}}
end
"""


def deck(system, case, tight):
    if system == 'phf':
        s = frames.deck('phf', case, 'xyz').replace('rho, fgrad, aiso, adip', 'aorb')
    elif system in ('nh2', 'ph2'):
        s = ref.orca_input(system, case)
    else:
        s = one.diagnostic_input(case, system)
    if '%rel' in s:
        s = s.replace('%rel\n', '%rel\n'+FLAGS)
    else:
        s = s.replace('%basis', '%rel\n'+FLAGS+'end\n%basis')
    if tight:
        s = s.replace('%eprnmr\n', '%eprnmr\n Tol 1e-12\n')
    return s.replace('aiso, adip, PPP=', 'aorb, PPP=')


def key(group, zeta, order):
    return f'{group}/z{int(zeta) if group == "pmodel" else zeta}_{order}'


def soc_inputs():
    for group, systems in SYSTEMS.items():
        for system in systems:
            for case in ORDERS[group]:
                yield f'{group}/{system}_{case}', deck(system, case, group != 'pilot')
    for group, models in MODELS.items():
        for zeta, r in models:
            for order in (1, 2):
                yield key(group, zeta, order), pdeck(zeta, order, r)


def inputs():
    for name, text in soc_inputs():
        yield name, text
        group, stem = name.split('/')
        if group != 'pilot':
            yield 'nucorb/'+stem, text.replace('%eprnmr\n', '%eprnmr\n AvoidSOC0Resp true\n')


def property_matrices(path):
    text = (path/'calc.property.txt').read_text()

    def read(key):
        rows, = re.findall('&'+key+r' \[.*\n.*\n\n((?:.*\n){3})', text)
        a = np.array([line.split()[1:] for line in rows.splitlines()], float)
        if a.shape != (3, 3) or not np.all(np.isfinite(a)):
            raise ValueError(f'invalid {key} in {path}')
        return a

    return read('ARaw'), read('orientation')


def axial_density(path, route):
    """One transverse element, independent of printed HFC projections.

    ORCA orders these four functions as pz, px, py, s. A quarter turn
    maps the x-response zy element to minus the y-response zx element.
    """
    data = json.loads((path/'calc.json').read_text())['Molecule']
    prefix = 'psoc0_el' if route == 'SOC0' else 'pnucorb0_spin'
    d = np.stack([data['Densities'][f'{prefix}_{k}.tmp'] for k in range(3)])
    if ([a['ElementLabel'] for a in data['Atoms']] != ['F', 'H'] or d.shape != (3, 4, 4)
            or not np.isfinite(d).all() or abs(d[0, 0, 2]) < 1.e-8
            or not np.allclose(d, -d.swapaxes(-1, -2), rtol=1.e-10, atol=1.e-11)
            or not np.isclose(d[0, 0, 2], -d[1, 0, 1], rtol=1.e-7, atol=0.)):
        raise ValueError(f'bad axial density in {path}')
    return float(d[0, 0, 2])


def parse(path, expected):
    if (path/'calc.inp').read_text() != expected:
        raise ValueError(f'input mismatch in {path}')
    text = (path/'calc.out').read_text()
    lines = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
    energy = re.findall(r'FINAL SINGLE POINT ENERGY\s+([+-]?[0-9]+\.[0-9]+)', text)
    errors = re.findall(r'\|\|err\|\|_max\s*=\s+([0-9.eE+-]+)', text)
    if (lines[:len(expected.splitlines())] != expected.splitlines() or len(energy) != 1
            or 'Program Version 7.0.0 ' not in text or not errors
            or not all(re.search(k+r'\s+\.\.\.\s+0 OFF', text)
                       for k in ('Coulomb-Flag', 'Exchange-Flag', 'DFT-Correlation Flag'))):
        raise ValueError(f'missing or mismatched ORCA output in {path}')
    record = dict(energy=float(energy[0]), residual=float(errors[-1]))
    if 'ORCA TERMINATED NORMALLY' not in text:
        if (path.name not in ('z4.0_1', 'z4.0_2') or path.parent.name not in ('more', 'nucorb')
                or 'Error in Gauss_Jordan!' not in text or 'aborting the run' not in text
                or ' Total HFC matrix' in text or 'ITERATION 127:' not in text):
            raise ValueError(f'incomplete ORCA run in {path}')
        return dict(**record, failed='SCF response', iterations=128)
    site, pref = re.search(r'Nuclei = all (\w+) .*PPP=(\d+)', expected).groups()
    route = 'NucOrb' if 'AvoidSOC0Resp true' in expected else 'SOC0'
    if (('Tol 1e-12' in expected and record['residual'] > 1.e-12)
            or not re.search(rf'Nucleus\s+0{site}\s*: A .*P={pref}\.0000 MHz\.au\*\*3', text)
            or not re.search(r'Treatment of Aorb term\s+:\s+'+route, text, re.I)
            or text.count(' Total HFC matrix') != 1 or '3/  3 done' not in text):
        raise ValueError(f'wrong site or unverified {route} response in {path}')
    rows = text.split(' Total HFC matrix')[1].splitlines()[2:5]
    raw = np.array([row.split() for row in rows], dtype=float)
    if raw.shape != (3, 3) or not np.all(np.isfinite(raw)):
        raise ValueError(f'bad matrix in {path}')
    for label in ('ORB', 'DIA'):
        line, = re.findall(r'^ A\('+label+r'\)\s+(.+)$', text, re.M)
        values, iso = line.split('A(PC) =')
        record[label] = [*map(float, values.split()), float(iso)]
        if len(record[label]) != 4 or not np.isfinite(record[label]).all():
            raise ValueError(f'bad {label} in {path}')
    if abs(raw.trace()/3-record['ORB'][-1]-record['DIA'][-1]) > .000151:
        raise ValueError(f'inconsistent isotropic decomposition in {path}')
    precise, axes = property_matrices(path)
    principal = np.diag(axes.T @ precise @ axes)
    total = np.array(record['ORB'][:3])+record['DIA'][:3]
    if (not np.allclose(axes.T @ axes, np.eye(3), atol=1.e-12, rtol=0.)
            or not np.allclose(precise, raw, atol=5.1e-5, rtol=0.)
            or not np.allclose(principal, total, atol=1.01e-4, rtol=0.)):
        raise ValueError(f'property file disagrees with printed HFC in {path}')
    if path.name.startswith('z'):
        record['x_response_zy'] = axial_density(path, route)
    return dict(**record, raw=precise.tolist())


def archive(root=None):
    decks = dict(inputs())
    digest = hashlib.sha256(json.dumps(decks, sort_keys=True).encode()).hexdigest()
    if root is not None:
        return dict(version='ORCA 7.0.0', inputs=digest, units='Eh, MHz at the input PPP',
                    records={k: parse(root/k, s) for k, s in decks.items()})
    data = json.loads(ARCHIVE.read_text())
    if data['inputs'] != digest or set(data['records']) != set(decks):
        raise ValueError('input set changed since collection')
    return data


def pcheck(data, group, zeta, r):
    """Single-shell prediction from the diagonals of the electric odd block."""
    mol = gto.M(atom=f'F 0 0 0; H 0 0 {r}', spin=1, charge=9, unit='Bohr', verbose=0,
                basis={'F': [[1, [zeta, 1.]]], 'H': [[0, [200., 1.]]]})
    mf = scalar_relativistic(scf.UHF(mol), 'dkh2', light_speed=ref.C_ORCA).run()
    names = [key(group, zeta, i) for i in (1, 2)]
    rows = [data[name] for name in names]
    reverse = [data['nucorb/'+name.split('/')[1]] for name in names]
    # The axial field splits p_z from p_x,p_y. The remote H s function
    # breaks the ideal one-shell assumption. Measure its coefficient
    # and evaluate the full four-function calculation separately.
    occ = abs(mf.mo_coeff[0, :, 0])
    if max(occ[:2]) > 1.e-7 or occ[2] <= occ[3]:
        raise ValueError('expected a p_z dominated sigma orbital')
    c = ref.C_ORCA
    p = np.sqrt(5*zeta)
    e = c*np.sqrt(c**2+p**2)
    a = np.sqrt(.5*(1+c**2/e))
    b = c*a/(e+c**2)
    v, w = (np.diag(mol.intor_symmetric(k)) for k in ('int1e_nuc', 'int1e_pnucp'))
    odd = a*b*(w/p-v*p)
    ratio = (odd[1]+odd[2])/(2*e)
    dz = ratio*a/(b*p)
    dj = ratio*(a*a-p*p*b*b)/(2*a*b*p)
    j = 4*(2*zeta)**1.5/(3*np.sqrt(np.pi))
    z = abs(mol.intor_asymmetric('int1e_pnucxp', 3)[0, 1, 2])
    mixed = 1.e4*(2*b*a*z/p)*(c*(a*a-p*p*b*b)*j/p)/e
    result = dkh_hfc.analyze(mf, [0], g_factors={0: 1.})
    scale = 1.e4/efg_hfc._hyperfine_site(mol, 0, {0: 1.})[2]
    model = float(result['A_mixed'][0, 0, 0]*scale)
    gap = float(np.diff(mf.mo_energy[0, :2])[0])
    values = dict(exponent=zeta, r=r, gap=gap, mixed=mixed, direct=model, h_coeff=float(occ[3]),
                  orbital=float(result['A_orb'][0, 0, 0]*scale),
                  energy=max(abs(row['energy']-mf.e_tot) for row in rows+reverse),
                  soc_model=1+dz, noc_model=1+dj, noc_reversed=1-dj)

    def ratio(pair):
        return pair[1]['x_response_zy']/pair[0]['x_response_zy']

    # Keep the distant s function when comparing the actual density
    # ratios. In PySCF's xyz order the zy element has indices (2, 1).
    first, second = [dkh_hfc.operators(mf.with_x2c, 0, picture_change=i) for i in (1, 2)]
    for name in ('soc', 'noc'):
        d1, d2 = [response_density(mf, op[name], soc=name == 'soc')[0, 2, 1]
                  for op in (first, second)]
        values[name+'_four_ao'] = float(d2/d1)

    if not any('failed' in row for row in reverse):
        values['noc_ratio'] = ratio(reverse)
    if any('failed' in row for row in rows):
        return dict(**values, failed=True)
    values['soc_ratio'] = ratio(rows)
    if 'noc_ratio' in values:
        values['route_difference_mhz'] = max(
            float(abs(np.array(a['raw'])-b['raw']).max()) for a, b in zip(rows, reverse))
    # Compare the change in orbital response at the same scalar reference.
    first, second = [x['ORB'][1] for x in rows]
    return dict(**values, dia=rows[1]['DIA'][1], orbital_1=first, orbital_2=second,
                positive=first*(1+dz)*(1+dj), reversed=first*(1+dz)*(1-dj))


def reference(system, case):
    method, _, finite = ref._options(case)
    if system in ('base', 'tilt', 'heh3'):
        xyz, basis, charge = one._model(system)
        mol = gto.M(atom=xyz, spin=1, unit='Bohr', charge=charge, basis=basis, verbose=0,
                    nucmod=gto.mole.dyall_nuc_mod if finite else {})
        return scalar_relativistic(scf.UHF(mol), method, light_speed=ref.C_ORCA).run()
    if system == 'phf':
        return frames.iron.molecular_scf(case, *frames.model('phf', 'xyz'))
    symbols, coords = zip(*[(s, xyz) for s, *xyz in ref.SYSTEMS[system]])
    return frames.iron.molecular_scf(case, symbols, np.array(coords), 1, ref._basis(system))


def permutation(mol):
    """Map the s, p and d shells of the explicit input decks to PySCF."""
    order = []
    for i in range(mol.nbas):
        for _ in range(mol.bas_nctr(i)):
            first = len(order)
            shell = ((0,), (1, 2, 0), (4, 2, 0, 1, 3))[mol.bas_angular(i)]
            order.extend(first+j for j in shell)
    return np.ix_(order, order)


def response_density(mf, op, *, soc=True):
    """Charge response to SOC or spin response to a nucleus-orbit operator."""
    src, solve = dkh_hfc._response(mf, mf.undo_x2c(), np, 1.e-13, 100)
    u, _ = solve(src(op, soc))
    co, cv = _orbitals(mf, np, one_electron=mf.mol.nelectron == 1)[:2]
    change = sum((1 if soc or s == 0 else -1)*(v @ z @ o.T)
                 for s, (o, v, z) in enumerate(zip(co, cv, u)))
    return change-change.swapaxes(1, 2)


def read_density(path, mf, prefix):
    """Check the exported basis and density before applying the AO permutation."""
    data = json.loads((path/'calc.json').read_text())['Molecule']
    idx = permutation(mf.mol)
    np.testing.assert_allclose(np.asarray(data['S-Matrix'])[idx], mf.get_ovlp(),
                               atol=1.e-11, rtol=0.)

    def read(name):
        return np.array(data['Densities'][name])[idx]

    dm = read('scfp')
    np.testing.assert_allclose(dm, mf.make_rdm1().sum(axis=0), atol=3.e-7, rtol=0.)
    d = -np.stack([read(f'{prefix}_{k}.tmp') for k in range(3)])
    np.testing.assert_allclose(d+d.swapaxes(-1, -2), 0., atol=1.e-10)
    spin = read('scfr')
    np.testing.assert_allclose(spin, mf.make_rdm1()[0]-mf.make_rdm1()[1], atol=3.e-7, rtol=0.)
    return dm, spin, d


def densities(path, reverse_path, mf, op, raw, dia):
    """Separate the printed responses from the choice of magnetic operator."""
    dm, spin, d = read_density(path, mf, 'psoc0_el')
    _, spin_n, dn = read_density(reverse_path, mf, 'pnucorb0_spin')
    np.testing.assert_allclose(spin_n, spin, atol=1.e-10, rtol=0.)
    ref_dm = response_density(mf, op['soc'])
    mixed = np.einsum('abij,ij->ab', op['mixed'], spin)
    orb = np.einsum('aij,bij->ab', d, op['noc'].imag)
    # These probes are all doublets. PPP=1e6. Use the same exported spin
    # and SOC0 densities for all of the operator alternatives.
    result = dict(response_max=float(abs(d-ref_dm).max()),
                  density_max=float(abs(dm-mf.make_rdm1().sum(axis=0)).max()),
                  recontraction=float(abs(raw-orb-mixed).max()))
    precise, axes = property_matrices(path)
    np.testing.assert_allclose(precise/1.e6, raw, atol=1.e-13, rtol=0.)
    projected = np.diag(axes.T @ mixed @ axes)
    result['dia_half_error'] = float(abs(np.array(dia[:3])/1.e6 - .5*projected).max())
    # Hold the exported NucOrb density fixed to probe the SOC operator.
    # The proportionality factor is diagnostic only. It is estimated for
    # each whole tensor after subtracting the independently tested half.
    soc = np.einsum('bij,aij->ab', dn, op['soc'].imag)
    target = property_matrices(reverse_path)[0]/1.e6 - .5*mixed
    ratio = float(np.vdot(soc, target)/np.vdot(soc, soc))
    j_dm = response_density(mf, op['noc'], soc=False)
    result.update(nucorb_response_max=float(abs(dn-j_dm).max()),
                  nucorb_half=float(abs(target-soc).max()), soc_ratio=ratio,
                  soc_ratio_error=float(abs(target-ratio*soc).max()))
    if np.any(mixed):
        first = magnetic_pc.magnetic_operators(mf.with_x2c, 0, picture_change=1)[1]
        reverse = 2*first-op['noc']
        alt = np.einsum('aij,bij->ab', d, reverse.imag)
        reverse_dm = response_density(mf, reverse, soc=False)
        result.update(nucorb_reversed_max=float(abs(dn-reverse_dm).max()),
                      half_mixed=float(abs(raw-orb-.5*mixed).max()),
                      reversed_half=float(abs(raw-alt-.5*mixed).max()),
                      literal_b5_dm=float(abs(d-response_density(
                          mf, 2*op['soc']-dkh_hfc.operators(
                              mf.with_x2c, 0, picture_change=1)['soc'])).max()))
    return result


def compare(data, group, system, case, root=None):
    """Compare in bohr^-3 without rescaling any term to match the archive."""
    name = f'{group}/{system}_{case}'
    row = data[name]
    mf = reference(system, case)
    order = ref._options(case)[1]
    a = dkh_hfc.analyze(mf, [0], picture_change=order, g_factors={0: 1.}, conv_tol=1.e-13)
    fac = efg_hfc._hyperfine_site(mf.mol, 0, {0: 1.})[2]
    orbital, mixed = [a[k][0]/fac for k in ('A_orb', 'A_mixed')]
    raw = np.array(row['raw'])/1.e6
    values = dict(name=name, energy=float(mf.e_tot-row['energy']),
                  difference=float(abs(raw-orbital-mixed).max()),
                  orbital=float(orbital.trace()/3), dia=float(mixed.trace()/3),
                  orca_orb=row['ORB'][-1]/1.e6, orca_dia=row['DIA'][-1]/1.e6)
    reverse = f'nucorb/{system}_{case}'
    values['route_difference'] = float(abs(np.array(data[reverse]['raw'])/1.e6-raw).max())
    if root is not None:
        op = dkh_hfc.operators(mf.with_x2c, 0, picture_change=order)
        values.update(densities(root/name, root/reverse, mf, op, raw, row['DIA']))
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument('--inputs', type=Path)
    actions.add_argument('--collect', type=Path)
    actions.add_argument('--densities', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.inputs is not None:
        for label, text in inputs():
            path = args.inputs/label
            path.mkdir(parents=True, exist_ok=True)
            (path/'calc.inp').write_text(text)
            (path/'calc.json.conf').write_text(json.dumps(CONFIG))
        return
    if args.collect is not None:
        data = json.dumps(archive(args.collect), allow_nan=False, indent=2)
        if args.output is not None:
            args.output.write_text(data+'\n')
        else:
            print(data)
        return
    data = archive(args.densities)['records']
    for group, cases in MODELS.items():
        for zeta, r in cases:
            print(json.dumps(pcheck(data, group, zeta, r)), flush=True)
    for group in ('tight', 'more'):
        for system in SYSTEMS[group]:
            for case in ORDERS[group]:
                print(json.dumps(compare(data, group, system, case, args.densities)), flush=True)


if __name__ == '__main__':
    main()
