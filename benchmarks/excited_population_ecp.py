"""Matched ORCA 7 fixed-orbital and Z-vector atomic populations with ECPs."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks import multipole_ecp, utd_population
from benchmarks._orca_property import read_array
from benchmarks.eom_population import _check_printed, _partition
from benchmarks.triplet_grad import dipole
from electrolites import excited_population, stockholder
from electrolites._population import host

DATA = utd_population.DATA.with_name('excited_population_ecp_orca7.npz')
SYSTEMS = {
    'rbh': multipole_ecp.SYSTEMS['rbh'],
    'teh2': (0, 0, multipole_ecp.SYSTEMS['teh2p'][2]),
    'teh2p': multipole_ecp.SYSTEMS['teh2p'],
    'hgh2': (0, 0, 'Hg .12 -.13 .2; H .22 1.45 -.51; H -.36 -1.72 -.36'),
}


def mercury_ecp(rounded):
    """Generate two matched NewECP controls from the PySCF Hg table."""
    from pyscf import gto
    n, terms = gto.basis.load_ecp('def2-svp', 'Hg')
    out = f'%basis\n NewECP Hg\n N_core {n}\n lmax f\n'
    for l, block in terms:
        rows = []
        for power, terms_l in enumerate(block):
            for pair in terms_l:
                if rounded:
                    pair[:] = [round(v, 7) for v in pair]
                rows.append((*pair, power))
        out += f" {'spdf'[l]} {len(rows)}\n"
        for i, (e, c, p) in enumerate(rows):
            out += f' {i+1} {e:.10f} {c:.10f} {p}\n'
    return [n, terms], out+' end\nend\n'


def inputs():
    for name, (charge, spin, atoms) in SYSTEMS.items():
        for mode in ('tda', 'rpa'):
            drivers = ('RHF', 'UHF')
            xyz = atoms.replace('; ', '\n')
            beta = ' OrbWin[1] = 0,-1,-1,-1\n' if spin else ''
            deck = f'''! {drivers[spin]} def2-SVP NoRI NoCOSX NoFrozenCore ExtremeSCF NoSOSCF NoAutoStart NoSym EnGrad KeepDens
%scf
 ConvCheckMode 0
 TolE 5.e-13
 TolG 1.e-10
 TolErr 1.e-10
 TolMaxP 1.e-9
 TolRMSP 1.e-10
 Thresh 1.e-14
 Tcut 1.e-15
 MaxIter 200
end
%tddft
 NRoots 4
 MaxDim 25
 TDA {str(mode == 'tda').lower()}
 IRoot 1
 UPop true
 OrbWin[0] = 0,-1,-1,-1
{beta} ETol 1e-12
 RTol 1e-10
end
%method
 Z_Solver DIIS
 Z_Tol 1e-10
end
* xyz {charge} {spin+1}
{xyz}
*
'''
            yield name+'-'+mode, deck
            if name == 'hgh2' and mode == 'tda':
                for code in ('full', 'rounded'):
                    _, block = mercury_ecp(code == 'rounded')
                    yield f'hgh2-{code}-tda', deck.replace('* xyz', block+'* xyz')


def run(root, task):
    name, deck = task
    folder = root/name
    folder.mkdir(parents=True)
    (folder/'calc.inp').write_text(deck)
    options = dict(MOCoefficients=True, BasisSet=True, Densities=['all'], **{'1elIntegrals': ['S']})
    (folder/'calc.json.conf').write_text(json.dumps(options))
    path = Path(os.environ['ORCA_PATH']).resolve()
    for exe, arg, output in (('orca', 'calc.inp', 'calc.out'), ('orca_2json', 'calc.gbw', 'json.log')):
        with (folder/output).open('w') as f:
            subprocess.run([path/exe, arg], check=True, cwd=folder, stdout=f, stderr=subprocess.STDOUT)
        if exe == 'orca' and 'ORCA TERMINATED NORMALLY' not in (folder/output).read_text():
            raise RuntimeError(f'ORCA failed at {name}')
    print(name, flush=True)


def molecule(name):
    from pyscf import gto
    charge, spin, atoms = SYSTEMS[name.split('-')[0]]
    points = [(s, np.array(c, float)/multipole_ecp.BOHR) for s, *c in
              (row.split() for row in atoms.split(';'))]
    ecp = 'def2-svp'
    if name in ('hgh2-full-tda', 'hgh2-rounded-tda'):
        ecp, _ = mercury_ecp('rounded' in name)
    return gto.M(atom=points, basis='def2-svp', unit='bohr', charge=charge, spin=spin,
                 ecp={points[0][0]: ecp}, verbose=0)


def _matrices(mol, source):
    from benchmarks.eda_ghost_grid import PERM
    atoms = source['Atoms']
    if (source['CoordinateUnits'] != 'Angs' or source['Charge'] != mol.charge
            or source['Multiplicity'] != mol.spin+1
            or source['HFTyp'] != ('UHF' if mol.spin else 'RHF')):
        raise ValueError('check units and spin')
    np.testing.assert_array_equal([a['NuclearCharge'] for a in atoms], mol.atom_charges())
    core = [mol.atom_nelec_core(i) for i in range(mol.natm)]
    np.testing.assert_array_equal([a['ElementNumber'] for a in atoms], mol.atom_charges()+core)
    np.testing.assert_allclose([a['Coords'] for a in atoms],
                               mol.atom_coords()*multipole_ecp.BOHR, atol=1.e-8, rtol=0.)
    labels = source['MolecularOrbitals']['OrbitalLabels']
    if mol.spin and labels[:mol.nao] == labels[mol.nao:]:
        labels = labels[:mol.nao]
    if len(labels) != mol.nao:
        raise ValueError('check orbital labels')
    shells = [(int(re.match(r'\d+', s)[0]), 'spdf'.index(s.split()[1][1])) for s in labels]
    indices, signs = [], []
    for atom, l in sorted(set(shells)):
        ids = np.flatnonzero([s == (atom, l) for s in shells]).reshape(-1, 2*l+1)
        indices.extend(ids[:, PERM[l]].ravel())
        phase = [-1, 1, 1, 1, 1, 1, -1] if l == 3 else [1]*(2*l+1)
        signs.extend(phase*len(ids))
    order = np.ix_(indices, indices)
    phases = np.outer(signs, signs)
    overlap = np.array(source['S-Matrix'])[order]*phases
    np.testing.assert_allclose(overlap, mol.intor_symmetric('int1e_ovlp'), atol=1.e-8, rtol=0.)

    def pair(label):
        tables = source['Densities']
        total = np.asarray(tables[label.format('p')])[order]*phases
        spin = np.asarray(tables[label.format('r')])[order]*phases if mol.spin else 0.
        d = .5*np.stack((total+spin, total-spin))
        np.testing.assert_allclose(d, d.transpose(0, 2, 1), atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(np.einsum('sij,ji->s', d, overlap), mol.nelec, atol=1.e-8, rtol=0.)
        return d

    return overlap, pair


def extract(root, tasks=None, *, make_molecule=molecule):
    rows, arrays = {}, {}
    for name, deck in (inputs() if tasks is None else tasks):
        folder = root/name
        out = (folder/'calc.out').read_text()
        mol = make_molecule(name)
        core = mol.atom_nelec_core(0)
        if ((folder/'calc.inp').read_text() != deck
                or (core and f'replacing {core} core electrons' not in out)
                or not all(x in out for x in ('Program Version 7.0.0', 'ORCA TERMINATED NORMALLY',
                                              'SCF CONVERGED AFTER', 'CONVERGENCE OF RESIDUAL NORM'))):
            raise ValueError(f'incomplete or changed calculation at {name}')
        # ConvCheckMode 0 can stop before every density threshold is met.
        residuals = {label: float(re.search('Last '+label+r'\s*\.\.\.\s+(\S+)', out)[1])
                     for label in ('Energy change', 'MAX-Density change', 'RMS-Density change',
                                   'Orbital Gradient', 'DIIS Error')}
        td_residual = float(re.findall(r'Maximum residual norm\s*:\s*(\S+)', out)[-1])
        if not (np.max(np.abs(list(residuals.values()))) < 1.e-8
                and 0 <= td_residual <= 1.e-10):
            raise ValueError('check final SCF or TD residuals')
        scf_e, omega, root_id = re.search(
            r'E\(SCF\)\s*=\s*(\S+)\s+Eh\s+DE\(CIS\)\s*=\s*(\S+)\s+Eh \(Root\s+(\d+)\)',
            out).groups()
        if root_id != '1':
            raise ValueError('wrong root')
        source = json.loads((folder/'calc.json').read_text())['Molecule']
        s, pair = _matrices(mol, source)
        arrays[name+'_s'] = s
        mode = 'CIS/TDA' if '-tda' in name else 'RPA/TD-DFT'
        for key, label in (('unrelaxed', 'cis{}ur.singlet.iroot0'), ('relaxed', 'cis{}re.singlet.iroot1')):
            section = out.split(f' {key.upper()} {mode} DENSITY POPULATION ANALYSIS')[1]
            if not all('calc.'+label.format(k) in section for k in ('pr' if mol.spin else 'p')):
                raise ValueError('check root density labels')
            d = pair(label)
            _check_printed(mol, section, s, d, source['HFTyp'])
            arrays[name+'_'+key] = d
        mu = np.fromstring(out.rsplit('Total Dipole Moment    :', 1)[1].splitlines()[0], sep=' ')
        # Recover the exact common origin from the nuclear part and
        # check against the center of mass printed to six decimals.
        prop = (folder/'calc.property.txt').read_text().rsplit('_Dipole_Moment', 1)[1]
        nuclear = read_array(prop, 'dipoleNucContrib', 3, 1)
        z = mol.atom_charges()
        origin = (z @ mol.atom_coords()-nuclear)/z.sum()
        line = out.rsplit('Position of electric origin', 1)[1].splitlines()[0]
        np.testing.assert_allclose(origin, np.fromstring(line.split('...')[1], sep=' '),
                                   atol=5.1e-7, rtol=0.)
        aligned = mu + mol.charge*origin
        np.testing.assert_allclose(dipole(mol, arrays[name+'_relaxed'].sum(0)), aligned,
                                   atol=1.e-8, rtol=0.)

        def energy(label):
            return float(re.search(label+r'\s*:\s*(\S+) Eh', out)[1])

        ref = energy('Total Energy')
        np.testing.assert_allclose(ref, float(scf_e), atol=5.1e-10, rtol=0.)
        components = [energy(k) for k in ('Nuclear Repulsion', 'One Electron Energy',
                                          'Two Electron Energy')]
        np.testing.assert_allclose(sum(components), ref, atol=1.e-10, rtol=0.)
        arrays[name+'_ground'] = pair('scf{}')
        rows[name] = dict(input=deck, scf=ref, excitation=float(omega), components=components,
                          scf_checks=residuals, td_residual=td_residual,
                          state=1, dipole=mu.tolist(), origin=origin.tolist())
    arrays['cases'] = json.dumps(rows, sort_keys=True)
    return arrays


def solve(name, gpu=False):
    from pyscf import scf
    from benchmarks.triplet_grad import _polish
    from electrolites.soc_td import _dense

    mol = molecule(name)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('SCF convergence')
    _polish(mf, tol=5.e-13)
    tda = name.endswith('-tda')
    if mol.spin:
        td = utd_population.dense(mf, tda)
    else:
        td = mf.TDA() if tda else mf.TDHF()
        n = mol.nelectron//2
        _dense(td, n, mol.nao-n, tda, 4, np, 1.e-9)
    if gpu:
        td._scf = mf.to_gpu()
    return td


def component_errors(mf, dm, ref):
    """Evaluate the nuclear, one- and two-electron terms with one common density."""
    if not mf.mol.spin:
        dm = dm.sum(0)
    h = mf.get_hcore()
    v = mf.get_veff(mf.mol, dm)
    return np.array([mf.energy_nuc(), np.sum(h*dm), np.sum(v*dm)*.5])-ref


def compare(td, data, name, *, level=5, proatoms='auto'):
    from pyscf.dft import gen_grid, radi

    ref = json.loads(str(data['cases']))[name]
    mf = td._scf
    mol = mf.mol
    d = excited_population.densities(td, relaxed=True)
    errors = dict(scf=abs(float(mf.e_tot)-ref['scf']), excitation=abs(float(td.e[0])-ref['excitation']),
                  root=d['root_residual'], orbital=d['orbital_residual'])
    mu = dipole(mol, d['relaxed'].sum(0))-mol.charge*np.asarray(ref['origin'])
    errors['dipole'] = float(abs(mu-ref['dipole']).max())
    # Explicit common grid. Apply the same fractions to both sets of
    # orbitals. No native excited-state Hirshfeld table is assumed.
    grids = gen_grid.Grids(mol)
    grids.level = level
    grids.radi_method = radi.gauss_chebyshev
    grids.build(with_non0tab=False)
    methods = ('mulliken', 'lowdin', 'hirshfeld')
    for key in ('unrelaxed', 'relaxed'):
        result = excited_population.analyze(td, methods=methods, relaxed=key == 'relaxed',
                                            grids=grids, proatoms=proatoms)
        pair = data[name+'_'+key]
        errors[key+'_density'] = float(abs(host(d[key])-pair).max())
        for method in methods:
            if method == 'hirshfeld':
                h = stockholder.hirshfeld(mf, dm=pair, grids=grids, proatoms=proatoms,
                                         moments=False)
                props = h['charges'], h['spin']
            else:
                props = _partition(mol, data[name+'_s'], pair, method)
            for prop, value in zip(('charges', 'spin'), props):
                errors[f'{key}_{method}_{prop}'] = float(abs(value-result[method][prop]).max())
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', default=5, type=int)
    args = parser.parse_args()
    if args.run_orca:
        for task in inputs():
            run(args.run_orca, task)
    root = args.extract or args.run_orca
    data = extract(root) if root else np.load(DATA)
    if args.write:
        np.savez_compressed(args.write, **data)
        return
    if args.gpu:
        import electrolites
        electrolites.enable('excited_population')
    for key, _ in inputs():
        td = solve(key, gpu=args.gpu)
        if not args.gpu:
            ref = json.loads(str(data['cases']))[key]
            terms = component_errors(td._scf, data[key+'_ground'], ref['components'])
            print(key, 'component errors', terms)
        for model in ('orca7', 'valence_hf'):
            row = compare(td, data, key, level=args.level, proatoms=model)
            print(key, model, json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
