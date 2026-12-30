"""SGS-DFT X-ray lines against stored ORCA 7.0.0 %xes results.

    python -m benchmarks.sgsdft [--gpu] [case ...]
    python -m benchmarks.sgsdft --record DIRECTORY    # parse NAME/calc.out files

Lines are summed over degenerate orbital groups before the comparison.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf

from electrolites import ops, sgsdft

# Conversion factor that ORCA prints with.
ORCA_EV = 27.2113834
DATA = Path(__file__).parent/'data'/'sgsdft_orca7.json'
TABLES = (('VIA TRANSITION ELECTRIC DIPOLE', 'f_length', 0),
          ('VIA TRANSITION VELOCITY DIPOLE', 'f_velocity', 0),
          ('QUADRUPOLE SPECTRUM', 'combined_length', 3),
          ('QUADRUPOLE SPECTRUM (Velocity)', 'combined_velocity', 3),
          ('QUADRUPOLE SPECTRUM (origin adjusted)', 'adjusted', 3),
          ('(Origin Independent, Length)', 'second_length', 3),
          ('(Origin Independent, Velocity)', 'second_velocity', 3),
          ('VIA FULL SEMI-CLASSICAL FORMULATION', 'f_semiclassical', 0))
LINE = re.compile(r'^\s*(\d+)([ab]?)-a\s+->\s+(\d+)([ab]?)-a\s+(.*)$')


def _table(rows, title):
    for text, key, column in TABLES:
        if title.endswith(text+' MOMENTS') or title.endswith(text):
            break
    else:
        return None
    out = {}
    for m in rows:
        first, second = (int(m[1]), m[2]), (int(m[3]), m[4])
        # Emission is printed as partner -> core.
        core, partner = (second, first) if 'EMISSION' in title else (first, second)
        x = [float(v) for v in m[5].split()]
        out.setdefault('energy_ev', []).append(x[0])
        out.setdefault('core', []).append(core[0])
        out.setdefault('partner', []).append(partner[0])
        out.setdefault('spin', []).append('ab'.find(core[1]) if core[1] else 0)
        values = x[3:]
        if key.startswith(('combined', 'adjusted')):
            out.setdefault('f_magnetic', []).append(values[1]*1e-6)
            out.setdefault('f_quadrupole', []).append(values[2]*1e-6)
            out.setdefault('f', []).append(values[3])
        else:
            out.setdefault('f', []).append(values[column])
    return key, out


def parse(path):
    text = path.read_text().splitlines()
    result = dict(energy=[float(x.split()[-1]) for x in text
                          if 'FINAL SINGLE POINT ENERGY' in x][-1])
    origin = [x for x in text if 'Position of electric origin ...' in x][-1]
    result['origin'] = [float(x) for x in re.findall(r'-?\d+\.\d+', origin)]
    for i, line in enumerate(text):
        if 'X-RAY' not in line or 'SPECTRUM' not in line or not text[i-1].startswith('----'):
            continue
        if line.startswith('CALCULATION') or line.startswith('XES/XAS'):
            continue
        rows, j = [], i+2
        while not text[j].startswith('----'):
            j += 1
        j += 1
        while (m := LINE.match(text[j])) or text[j].lstrip().startswith('-1'):
            # Rows with orbital -1 are empty entries.
            rows += [m] if m else []
            j += 1
        title = ' '.join(line.split())
        found = _table(rows, title) if rows else None
        if found:
            kind = ('soc_' if 'SPIN-ORBIT' in title else '')+('xes' if 'EMISSION' in title
                                                              else 'xas')
            key, table = found
            base = result.setdefault(kind, {k: table[k] for k in
                                            ('energy_ev', 'core', 'partner', 'spin')})
            if [base[k] for k in ('core', 'partner', 'spin')] != [
                    table[k] for k in ('core', 'partner', 'spin')]:
                raise ValueError(f'line order changes in {path} {title}')
            base[key] = {k: v for k, v in table.items() if k.startswith('f')}
    return result


def _rixs(path, cores):
    """Core, final orbital and the strength products over the acceptors.

    The files label every core spinor 0, so its energy gives the position.
    """
    rows = [x.split() for x in path.read_text().splitlines()]
    n = int(rows[2][0])
    out, k = [], 3+n
    while rows[k][0] != '-1':
        out.append(dict(core=float(rows[k][4]), donor=int(rows[k][3]),
                        product=[float(f'{float(x[0]):.7e}') for x in rows[k+1:k+1+n]]))
        k += 1+n
    levels = sorted({x['core'] for x in out})
    if len(levels) != len(cores):
        raise ValueError('degenerate core levels cannot be assigned')
    for x in out:
        x['core'] = cores[levels.index(x['core'])]
    return out


def _input(path):
    """Geometry, functional and windows from the ORCA input."""
    text = path.read_text()
    words = text.splitlines()[0].upper().split()
    block = text.split('* xyz')[1].splitlines()
    charge, mult = map(int, block[0].split())

    def ints(key):
        return [int(k) for k in re.search(rf'{key} ([\d,]+)', text)[1].split(',')]
    core, op = ints('CoreOrb'), ints('OrbOp')
    return dict(atom='\n'.join(block[1:block.index('*')]), charge=charge, spin=mult-1,
                xc=next((w for w in words if w in ('PBE', 'PBE0', 'BP86')), 'HF'),
                unrestricted='UKS' in words or 'UHF' in words, x2c='X2C' in words,
                core=[[c for c, s in zip(core, op) if s == k] for k in (0, 1)],
                core_soc=ints('CoreOrbSOC'),
                soc='exact' if 'SOCMaxCenter 4' in text else ['exact', 'onecenter'])


def record(directory):
    cases = {}
    for path in sorted(Path(directory).glob('*/calc.out')):
        if 'ORCA TERMINATED NORMALLY' in path.read_text():
            cases[path.parent.name] = dict(input=_input(path.with_suffix('.inp')),
                                           orca=parse(path))
            if path.with_name('calc.rixssoc').exists():
                cases[path.parent.name]['orca']['rixs_soc'] = _rixs(
                    path.with_name('calc.rixssoc'),
                    cases[path.parent.name]['input']['core_soc'])
    return dict(version='ORCA 7.0.0', basis='def2-SVP',
                units='eV and dimensionless strengths per spin orbital pair', cases=cases)


def reference(case, gpu=False, level=6):
    x = case['input']
    mol = gto.M(atom=x['atom'], basis='def2-svp', charge=x['charge'], spin=x['spin'], verbose=0)
    if gpu:
        from gpu4pyscf import dft as gdft, scf as gscf
        kinds = gscf, gdft
    else:
        kinds = scf, dft
    if x['xc'] == 'HF':
        mf = (kinds[0].UHF if x['unrestricted'] else kinds[0].RHF)(mol)
    else:
        mf = (kinds[1].UKS if x['unrestricted'] else kinds[1].RKS)(mol)
        mf.xc = x['xc']
        mf.grids.level = level
    if x['x2c']:
        # The uncontracted def2-SVP metric can be ill-conditioned in
        # a generalized GPU solve. Use the same orthonormal projection
        # as the other Electrolites scalar-relativistic benchmarks.
        from electrolites.scalar_rel import scalar_relativistic
        mf = scalar_relativistic(mf, method='x2c')
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    if not mf.converged:
        mf = mf.newton() if not gpu else mf
        mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise ArithmeticError('reference did not converge')
    return mf


def _groups(e, tol):
    order = np.argsort(e, kind='stable')
    label = np.empty(len(e), dtype=int)
    label[order] = np.cumsum(np.r_[0, np.diff(e[order]) > tol])
    return label


def compare(ours, orca, energies, spin, restricted=False, tol=2e-5):
    """Largest differences of the energies and of the group sums."""
    n = len(energies)//2
    if spin is None or restricted:
        # Restricted ORCA lines contain both spins.
        label = _groups(energies, tol)
    else:
        label = np.r_[_groups(energies[:n], tol), n+_groups(energies[n:], tol)]

    def position(lines):
        shift = 0 if spin is None else np.asarray(lines['spin'])*n
        return np.asarray(lines['core'])+shift, np.asarray(lines['partner'])+shift

    def collect(lines, values):
        i, p = position(lines)
        out = np.zeros((len(energies), len(energies)))
        np.add.at(out, (label[i], label[p]), values)
        return out
    i, p = position(orca)
    # ORCA omits emission between spinors of the core list.
    known = np.zeros((len(energies), len(energies)), dtype=bool)
    known[label[i], label[p]] = True
    mask = known[tuple(label[k] for k in position(ours))]
    out = dict(energy_ev=np.max(abs((energies[p]-energies[i])*ORCA_EV
                                    - np.asarray(orca['energy_ev']))),
               lines=(int(mask.sum())//(1+restricted), len(i)))
    pairs = [('f_length', 'f_length', 'f'), ('f_velocity', 'f_velocity', 'f'),
             ('f_magnetic', 'combined_length', 'f_magnetic'),
             ('f_quadrupole_length', 'combined_length', 'f_quadrupole'),
             ('f_quadrupole_velocity', 'combined_velocity', 'f_quadrupole'),
             ('f_combined_length', 'combined_length', 'f'),
             ('f_combined_velocity', 'combined_velocity', 'f'),
             ('f_adjusted', 'adjusted', 'f'), ('f_second_length', 'second_length', 'f'),
             ('f_second_velocity', 'second_velocity', 'f'),
             ('f_semiclassical', 'f_semiclassical', 'f')]
    for key, table, column in pairs:
        if key in ours and table in orca:
            out[key] = np.max(abs(collect(ours, ours[key]*mask)
                                  - collect(orca, orca[table][column])))
    if 'adjusted' in orca:
        # The printed adjusted columns follow from opposite signs of the
        # velocity dipole and quadrupole in the origin search.
        e, v = ours['energy'], ours['velocity']
        _, m, q = ops._adjusted(e, -v/e[:, None], v, ours['quadrupole_velocity']/e[:, None, None],
                                ours['angular_momentum'], ours['origin'])
        out['diagnostic_adjusted'] = np.max(abs(
            collect(ours, mask*(ours['f_velocity']+m+q))-collect(orca, orca['adjusted']['f'])))
        # Two ORCA tables of one run should share the velocity dipole.
        total = np.subtract(orca['combined_velocity']['f'], np.add(
            orca['combined_velocity']['f_magnetic'], orca['combined_velocity']['f_quadrupole']))
        out['orca_velocity_tables'] = np.max(abs(total-orca['f_velocity']['f']))
    return out


def _rixs_products(mixed, orca):
    """Relative difference of sum_a |D_ia|^2 |D_ij|^2 summed over degenerate i and j."""
    def strengths(lines):
        d = np.zeros((len(mixed['orbital_energy']),)*2)
        d[lines['core'], lines['partner']] = (abs(lines['dipole'])**2).sum(axis=1)
        return d
    up, down = strengths(mixed['xas']), strengths(mixed['xes'])
    ref = np.array([x['product'] for x in orca])
    ours = np.array([down[x['core'], x['donor']]*up[x['core'], mixed['acceptors']] for x in orca])
    return abs(ref-ours).max()/abs(ref).max()


def run(case, gpu=False):
    mf = reference(case, gpu)
    x, orca = case['input'], case['orca']
    full = 'f_semiclassical' in orca['xes']
    options = dict(origin=orca['origin'], multipoles=full, semiclassical=full)
    core = x['core'] if x['unrestricted'] else x['core'][0]
    free = sgsdft.analyze(mf, core, **options)
    method = x['soc'] if isinstance(x['soc'], str) else tuple(x['soc'])
    mixed = sgsdft.spin_orbit(mf, x['core_soc'], method=method, **options)
    # GPU4PySCF RHF/RKS requires the AO Fock explicitly.
    grad = mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock(dm=mf.make_rdm1()))
    out = dict(energy=mf.e_tot-orca['energy'], gradient=float(abs(grad).max()))
    for kind in ('xes', 'xas'):
        out[kind] = compare(free[kind], orca[kind], free['orbital_energy'], free['spin'],
                            not x['unrestricted'])
        out['soc_'+kind] = compare(mixed[kind], orca['soc_'+kind], mixed['orbital_energy'], None)
    if 'rixs_soc' in orca:
        out['rixs_soc'] = _rixs_products(mixed, orca['rixs_soc'])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases', nargs='*')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--record', metavar='DIRECTORY')
    a = p.parse_args()
    if a.record:
        DATA.write_text(json.dumps(record(a.record), separators=(',', ':'))+'\n')
        return
    data = json.loads(DATA.read_text())['cases']
    for name in a.cases or data:
        out = run(data[name], a.gpu)
        print(f"{name}: dE {out['energy']:.1e} Eh, orbital gradient {out['gradient']:.1e}")
        if 'rixs_soc' in out:
            print(f"  RIXS strength products, relative {out['rixs_soc']:.1e}")
        for kind in ('xes', 'xas', 'soc_xes', 'soc_xas'):
            print(f'  {kind:8s}', ' '.join(f'{k}={v}' if k == 'lines' else f'{k}={v:.1e}'
                                          for k, v in out[kind].items()), flush=True)


if __name__ == '__main__':
    main()
