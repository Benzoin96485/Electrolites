"""Replay, regenerate or extract the small ORCA 7.0.0 ADFT experiments.

    python -m benchmarks.adft
    python -m benchmarks.adft --fit-backend gpu
    python -m benchmarks.adft --inputs /NEW/reference
    # Run ORCA and orca_2json on the generated decks, then:
    python -m benchmarks.adft --extract /NEW/reference --output /NEW/data.json

Reference discrepancies are reported separately from numerical agreement
with the stationary equations. See docs/M6_ADFT.md.
"""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf

from benchmarks.ormas import BOHR, orbitals
from electrolites import adft, multipole

DATA = Path(__file__).with_name('data')/'adft_orca7.json'
GROUND = ('h', 'he', 'li', 'ne', 'h2', 'water', 'water_x', 'water_l',
          'water_1', 'water_2', 'water_3', 'water_4', 'nh3', 'hf', 'co',
          'oh', 'cation', 'nh2', 'ch2')
SCALED = ('water_h', 'water_c', 'water_a')
RPA = ('h2_r', 'water_r', 'water_3r', 'oh_r', 'cation_r',
       'nh2_r', 'ch2_r', 'ch4_r', 'co_r', 'hf_r')
PROPERTIES = ('water', 'cation', 'nh2')
DISPLACE = ('water', *SCALED, *RPA[:5])
EXCITED = ('h2', *PROPERTIES)
H = .001
FIELD = .002
MP = dict(exx='exact', auxbasis='def2-svp-ri', nw=70, x0=2.5)


def molecule(deck):
    header, *lines = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    atom = [(line.split()[0], [float(y)/BOHR for y in line.split()[1:]])
            for line in lines[:lines.index('*')]]
    return gto.M(atom=atom, unit='Bohr', charge=charge, spin=mult-1,
                 basis='def2-svp', verbose=0)


def variants(name, deck):
    """Generate exact input text for additional single-point checks."""
    yield name, deck
    bare = deck.replace('EnGrad', '')
    if name in DISPLACE:
        before, atoms = bare.split('* xyz ')
        base, _, opt = name.partition('_')
        for h in (-H, H):
            key = f'{base}_{opt}n_{h:+.3f}'
            lines = atoms.splitlines()
            row = lines[2].split()
            row[-1] = f'{float(row[-1])+h*BOHR:.15f}'
            lines[2] = ' '.join(row)
            yield key, before+'* xyz '+'\n'.join(lines)+'\n'
    if name in PROPERTIES:
        for opt, command in (('k', 'Polar 1'), ('b', 'Hyperpol true')):
            block = f'%elprop\n {command}\nend\n'
            yield name+'_n'+opt, bare.replace('%method', block+'%method')
        for i in range(-4, 5):
            field = str(i*FIELD or 0)
            block = (f'%scf\n EField 0,0,{field}\n EFieldOrigin 0,0,0\n'
                     ' TolE 1.e-13\n TolG 1.e-9\n TolRMSP 1.e-10\n TolMaxP 1.e-9\nend\n')
            yield name+'_nF_'+field, bare.replace('%method', block+'%method')
    if name in EXCITED:
        block = '%tddft\n Nroots 4\n TDA false\nend\n'
        yield name+'_nt', bare.replace('%method', block+'%method')
    if name == 'h2':
        yield 'h2_nV', bare.replace('\n%method', ' NumFreq\n%method')


def write_inputs(folder, cases):
    folder.mkdir(parents=True, exist_ok=False)
    for name, row in cases.items():
        for key, deck in variants(name, row['input']):
            path = folder/key
            path.mkdir()
            (path/'calc.inp').write_text(deck)


def _options(row):
    deck = row['input']
    opt = {}
    if 'XFit/' in deck:
        opt['x_basis'] = {k: [[ang, [e, 1.]] for ang, values in enumerate(shells) for e in values]
                          for k, shells in row['exponents'].items()}
    if 'ADFTLmaxAuxJ 2' in deck:
        opt.update(lmax_j=2, lmax_x=1)
    if 'ADFTXAlpha' in deck:
        opt['alpha'] = {int(z): float(x) for z, x in
                        re.findall(r'ADFTXAlpha \[(\d+)\] ([\d.]+)', deck)}
    elif match := re.search(r'ADFT\((\w+)\)', deck):
        opt['alpha'] = match.group(1)
    return opt


def _orbital_blocks(path, mol):
    data = json.loads((path/'calc.json').read_text())['Molecule']['MolecularOrbitals']
    n = mol.nao
    if len(data['MOs']) != n*(1+bool(mol.spin)):
        raise ValueError('expected one or two full orbital sets')
    for i in range(0, len(data['MOs']), n):
        mos = data['MOs'][i:i+n]
        block = dict(OrbitalLabels=data['OrbitalLabels'][:n], MOs=mos)
        c = orbitals(mol, dict(Molecule=dict(MolecularOrbitals=block)))
        occ = np.array([m['Occupancy'] for m in mos])
        e = np.array([m['OrbitalEnergy'] for m in mos])
        yield c, occ, e


def _fixed_orbitals(path, row, is_rpa):
    """Diagnostics on exported orbitals. No independent SCF or orbital shifts."""
    mol = molecule(row['input'])
    blocks = list(_orbital_blocks(path, mol))
    fac = 2 if len(blocks) == 1 else 1
    dens = np.array([(c*(occ/fac)) @ c.T for c, occ, _ in blocks])
    dm = 2*dens[0] if fac == 2 else dens
    mf = adft.ADFT(mol, **_options(row))
    h = mf.get_hcore()
    veff = mf.get_veff(dm=dm)
    out = dict(one_electron=float((h*dm).sum()), coulomb=veff.ecoul)
    if is_rpa:
        # Conventional four-center J and K, unrelated to either RI fit.
        j, k = scf.hf.get_jk(mol, dens)
        e1 = mol.energy_nuc() + out['one_electron']
        out['hf'] = e1 + .5*fac*float((dens*(fac*j.sum(axis=0)-k)).sum())
        ref = (scf.uhf.UHF if mol.spin else scf.hf.RHF)(mol)
        values = [np.array(x) for x in zip(*blocks)]
        ref.mo_coeff, ref.mo_occ, ref.mo_energy = (
            a[0] if fac == 2 else a for a in values)
        from electrolites.rpa import RPA as DirectRPA
        ref.converged = True
        mp = DirectRPA(ref, **MP).run()
        out['quadrature'] = mp.e_corr
        out['plasmon'] = mp.plasmon_energy()
        out['gap'] = min(float(e[occ == 0].min() - e[occ > 0].max())
                         for _, occ, e in blocks)
    else:
        # An independently projected AO density gives the energy. Probe both
        # the chain-rule and unscaled potentials on the exported orbitals.
        out['exchange'] = veff.exc
        c, occ, e = blocks[0]
        vx = np.asarray(veff)-veff.vj
        for label, x in (('variational', vx), ('unscaled', vx/mf.fit.scale)):
            f = c.T @ (h + veff.vj + x) @ c
            out[label+'_max'] = float(abs(f-np.diag(e)).max())
            out[label+'_ov'] = float(abs(f[occ > 0][:, occ == 0]).max())
    return out


def _read(path, deck):
    if (path/'calc.inp').read_text() != deck:
        raise ValueError(f'unexpected input in {path}')
    text = (path/'calc.out').read_text()
    if not all(k in text for k in ('Program Version 7.0.0', 'SCF CONVERGED AFTER',
                                    'ORCA TERMINATED NORMALLY')):
        raise ValueError(f'incomplete reference in {path}')
    return text


def _number(text, label):
    return float(re.findall(re.escape(label)+r'\s*:\s*([-+0-9.eE]+)', text)[-1])


def excitation_output(path, text, triplet=False):
    """Read actual inclusive orbital bounds and full-precision excited energies."""
    if 'ORCA-CIS/TD-DFT FINISHED WITHOUT ERROR' not in text:
        raise ValueError(f'failed excitation solver in {path}')
    windows = [list(map(int, m)) for m in re.findall(
        r'Operator \d+:\s+Orbitals\s+(\d+)\.\.\.\s*(\d+)\s+to\s+(\d+)\.\.\.\s*(\d+)', text)]
    block = (path/'calc.property.txt').read_text().split('$CIS_Energies')[1].split('$End')[0]
    e0 = float(re.search(r'&e0 \[&Type "Double"\]\s+(\S+)', block)[1])
    rows = block.split('&totalEnergy')[1].split('&Mult')[0]
    values = [float(v)-e0 for v in re.findall(r'^\d+\s+(\S+)$', rows, re.M)]
    if len(values) != 4*(1+triplet) or abs(e0-_number(text, 'Total Energy')) > 1e-10:
        raise ValueError(f'inconsistent excitation energies in {path}')
    printed = re.findall(r'(?m)^STATE\s+\d+:\s+E=\s+([\d.]+) au', text)
    if len(printed) != len(values) or max(abs(float(a)-b) for a, b in zip(printed, values)) > 5.1e-7:
        raise ValueError(f'inconsistent printed excitation energies in {path}')
    return dict(windows=windows, excitation=values[-4:])


def frozen_count(mol, windows):
    """Verify the archive contains only a common occupied core cut on each spin."""
    occupied = mol.nelec if mol.spin else mol.nelec[:1]
    ncore = windows[0][0]
    if windows != [[ncore, n-1, n, mol.nao-1] for n in occupied]:
        raise ValueError('unexpected TD orbital window')
    return ncore


def extract(folder):
    cases = {}
    for name in (*GROUND, *SCALED, *RPA):
        path = folder/name
        deck = (path/'calc.inp').read_text()
        outputs = [_read(folder/k, text) for k, text in variants(name, deck)]
        text = outputs.pop(0)
        lines = (path/'calc.engrad').read_text().splitlines()
        n = molecule(deck).natm
        e = _number(text, 'Total Energy')
        if int(lines[3]) != n or abs(float(lines[7])-e) > 1e-10:
            raise ValueError(f'inconsistent engrad in {path}')
        g = np.array(lines[11:11+3*n], float).reshape(n, 3)
        row = dict(input=deck, energy=e, gradient=g.tolist(),
                   one_electron=_number(text, 'One Electron Energy'),
                   coulomb=_number(text, 'ADFT Coulomb'),
                   exchange=_number(text, 'ADFT Exchange'))
        if 'XFit/' in deck:
            # Only H/O exponents used by these particular experiments.
            basis = adft.x_basis_from_output(text)
            row['exponents'] = {k: [[r[1][0] for r in v if r[0] == ang]
                                     for ang in range(3)] for k, v in basis.items()}
        if name in RPA:
            row['reference'] = _number(text, 'RPA-Reference energy')
            row['correlation'] = _number(text, 'RPA-correlation energy')
        if name in (*RPA, *SCALED):
            row['fixed'] = _fixed_orbitals(path, row, name in RPA)
        if name in DISPLACE:
            row['displaced'] = [dict(energy=_number(t, 'Total Energy'),
                                     coulomb=_number(t, 'ADFT Coulomb'))
                                for t in outputs[:2]]
            outputs = outputs[2:]
        if name in PROPERTIES:
            a = outputs[0].split('The raw Cartesian tensor (atomic units):')[1]
            row['polar_zz'] = float(a.splitlines()[3].split()[2])
            row['beta_zzz'] = float(re.findall(r'\( z z z \):\s*([-+0-9.eE]+)', outputs[1])[-1])
            row['field_energies'] = [_number(t, 'Total Energy') for t in outputs[2:]]
        if name == 'h2':
            from benchmarks.rraman import read_hessian
            outputs.pop()
            data = read_hessian(folder/'h2_nV', deck, 'calc.hess')
            row['hessian_upper'] = data['hessian_upper']
        if name in EXCITED:
            row.update(excitation_output(folder/(name+'_nt'), outputs.pop()))
            frozen_count(molecule(deck), row['windows'])
        cases[name] = row
    return cases


def field_derivatives(row, radius=4):
    """Polarizability and first hyperpolarizability from total energies."""
    points = np.arange(-radius, radius+1)
    energies = np.array(row['field_energies'])
    coef = np.linalg.solve(np.vander(points, increasing=True),
                           energies[points+4]-energies[4])
    return tuple(-coef[i]*math.factorial(i)/FIELD**i for i in (2, 3))


def compare(name, row, backend='cpu'):
    """Absolute checks plus signed diagnostics for incompatible printed values."""
    mol = molecule(row['input'])
    opts = dict(fit_backend=backend, **_options(row))

    def solve(m, guess=None):
        mf = adft.ADFT(m, **opts).run(conv_tol=1e-12, conv_tol_grad=2e-9,
                                      max_cycle=100, dm0=guess)
        if not mf.converged:
            raise RuntimeError(f'{name}: SCF failed')
        return mf

    mf = solve(mol)
    if name in RPA:
        mp = mf.RPA(**MP).run()
        e, g = mp.e_tot, mp.gradient()
    else:
        e, g = mf.e_tot, mf.nuc_grad_method().kernel()

    checks = {}
    diagnostics = {}
    if name in GROUND:
        checks['energy'] = e - row['energy'], 2e-8
        checks['gradient'] = abs(g-np.array(row['gradient'])).max(), 1e-6
    if name in SCALED:
        f = row['fixed']
        checks['fixed_exchange'] = f['exchange'] - row['exchange'], 2e-9
        diagnostics.update(delta_energy=e-row['energy'],
                           fov=f['variational_ov'], unscaled_fov=f['unscaled_ov'])
        coords = mol.atom_coords()
        def trial(h):
            x = coords.copy()
            x[1, 2] += h
            return solve(mol.set_geom_(x, unit='Bohr', inplace=False), mf.make_rdm1()).e_tot
        checks['stationary_gradient'] = g[1, 2]-(trial(1e-4)-trial(-1e-4))/2e-4, 3e-8
    if name in RPA:
        # Evaluate the published reference definition on both sets of MOs.
        # Keep the offset of ORCA's reported reference as a diagnostic.
        f = row['fixed']
        checks['fixed_correlation'] = f['quadrature'] - row['correlation'], 1e-9
        checks['fixed_plasmon'] = f['plasmon'] - row['correlation'], 1e-7
        checks['hf'] = mp.e_hf - f['hf'], 5e-7
        checks['correlation'] = mp.e_corr - row['correlation'], 5e-7
        offset = row['reference']-f['hf']
        diagnostics.update(offset=offset, offset_minus_j=offset-row['coulomb'])
    if name in DISPLACE:
        def central(label):
            neg, pos = row['displaced']
            return (pos[label]-neg[label])/(2*H)
        fd = central('energy')
        diagnostics.update(orca_gradient=row['gradient'][1][2], orca_fd=fd,
                           stationary_gradient=g[1, 2])
        if name in RPA:
            diagnostics.update(orca_fd_minus_j=fd-central('coulomb'))
    if name in PROPERTIES:
        a = multipole.polarizability(mf, velocity=False)['dipole_dipole'][2, 2]
        b = multipole.hyperpolarizability(mf)[2, 2, 2]
        afd, bfd = field_derivatives(row)
        checks['field_alpha'] = a-afd, 2e-6
        checks['field_beta'] = b-bfd, 3e-4
        diagnostics.update(orca_alpha=row['polar_zz'], orca_beta=row['beta_zzz'],
                           alpha=a, beta=b, energy_fd_beta=bfd)
    if name in EXCITED:
        # Keep one extra search root. Four alone can stall the unrestricted
        # Davidson solver for the water cation in def2-SVP.
        ncore = frozen_count(mf.mol, row['windows'])
        td = mf.TDDFT(frozen=ncore).run(nstates=5, conv_tol=1e-9, max_cycle=120)
        if not np.all(td.converged):
            raise RuntimeError(f'{name}: excited states did not converge')
        checks['excitation'] = abs(td.e[:4]-row['excitation']).max(), 3e-7
    if name == 'h2':
        calc = mf.Hessian(step=.005, order=2)
        h = calc.kernel().transpose(0, 2, 1, 3).reshape(6, 6)
        ref = np.concatenate(row['hessian_upper'])
        checks['hessian'] = abs(h[np.triu_indices(6)]-ref).max(), 1e-5
    return checks, diagnostics


def replay(cases, backend):
    failures = []
    maxima = {}
    for name, row in cases.items():
        checks, diagnostics = compare(name, row, backend)
        for key, (error, tol) in checks.items():
            maxima[key] = max(maxima.get(key, 0.), abs(error))
            if not abs(error) <= tol:
                failures.append((name, key, float(error), tol))
        if diagnostics:
            print(f'{name:10s}', *(f'{k}={v:.10g}' for k, v in diagnostics.items()))
    print(f'{len(cases)} cases, max absolute errors')
    for k, v in maxima.items():
        print(f'  {k:20s} {v:.3g}')
    if failures:
        raise RuntimeError(f'failed checks {failures}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--inputs', type=Path)
    action.add_argument('--extract', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--fit-backend', choices=['cpu', 'gpu'], default='cpu')
    args = p.parse_args()
    if args.extract:
        if not args.output:
            p.error('use --output FILE with --extract')
        cases = extract(args.extract)
        with args.output.open('x') as f:
            json.dump(cases, f, indent=2)
            f.write('\n')
    elif args.output:
        p.error('--output requires --extract')
    elif args.inputs:
        write_inputs(args.inputs, json.loads(DATA.read_text()))
    else:
        replay(json.loads(DATA.read_text()), args.fit_backend)


if __name__ == '__main__':
    main()
