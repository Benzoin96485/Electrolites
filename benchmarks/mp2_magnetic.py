"""RI-MP2 and double-hybrid magnetic response against stored ORCA 7.0.0 results.

    python -m benchmarks.mp2_magnetic [NAME ...] [--gpu] [--dh]
    python -m benchmarks.mp2_magnetic --write ROOT      ORCA inputs, ROOT/<case>/calc.inp
    python -m benchmarks.mp2_magnetic --extract ROOT    collect ROOT/<case>/calc.*

ORCA itself is not needed for the comparison.
"""
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.epr_response import screened_gauge
from benchmarks.nmr import NH2, WATER
from electrolites import epr_response as epr, mp2_magnetic
from electrolites.dhdft import PARAMETERS

DATA = Path(__file__).with_name('data')/'mp2_magnetic_orca7.json'
DH_DATA = DATA.with_name('mp2_magnetic_dh_orca7.json')
CH2O = """C 0.0 0.0 0.0
O 0.094486306 0.037794523 2.286568609
H 1.776342558 0.0 -1.096041152
H -1.738548035 0.094486306 -1.133835675"""
MOLECULES = dict(water=(WATER, 0), h2co=(CH2O, 0), nh2=(NH2, 1))
# molecule, method, basis, frozen core
MP2_CASES = {
    'water-mp2-ae': ('water', 'MP2', 'def2-TZVP', False),
    'water-mp2-fc': ('water', 'MP2', 'aug-cc-pVDZ', True),
    'water-scs-fc': ('water', 'SCS', 'def2-TZVP', True),
    'h2co-mp2-ae': ('h2co', 'MP2', 'def2-SVP', False),
    'h2co-mp2-fc': ('h2co', 'MP2', 'def2-SVP', True),
    'nh2-mp2-ae': ('nh2', 'MP2', 'def2-SVP', False),
    'nh2-mp2-fc': ('nh2', 'MP2', 'def2-TZVP', True),
    'h2co-mp2-shift': ('h2co', 'MP2', 'def2-SVP', True),
    'nh2-mp2-shift': ('nh2', 'MP2', 'def2-SVP', False),
    'nh2-mp2-spin': ('nh2', 'MP2', 'def2-SVP', False),
    'nh2-mp2-spin-shift': ('nh2', 'MP2', 'def2-SVP', False),
    'nh2-mp2-spin-rot': ('nh2', 'MP2', 'def2-SVP', False),
    'nh2-mp2-nuclear': ('nh2', 'MP2', 'def2-SVP', False),
    'h2co-mp2-nuclear': ('h2co', 'MP2', 'def2-SVP', True),
    'h2co-mp2-nuclear-rot': ('h2co', 'MP2', 'def2-SVP', True),
}


DH_CASES = {
    'water-b2plyp': ('water', 'B2PLYP', 'def2-TZVP', True),
    'h2co-b2plyp': ('h2co', 'B2PLYP', 'def2-SVP', True),
    'h2co-pbe0dh': ('h2co', 'PBE0-DH', 'def2-SVP', True),
    'h2co-wb2plyp': ('h2co', 'WB2PLYP', 'def2-SVP', True),
    'h2co-rsxqidh': ('h2co', 'RSX-QIDH', 'def2-SVP', True),
    'h2co-pr2scan50': ('h2co', 'PR2SCAN50', 'def2-SVP', True),
    'nh2-b2plyp': ('nh2', 'B2PLYP', 'def2-SVP', True),
    'nh2-pbe0dh': ('nh2', 'PBE0-DH', 'def2-SVP', True),
    'nh2-rsxqidh': ('nh2', 'RSX-QIDH', 'def2-SVP', True),
    'nh2-rsx0dh': ('nh2', 'RSX-0DH', 'def2-SVP', True),
    'nh2-wb2plyp': ('nh2', 'WB2PLYP', 'def2-SVP', True),
    'nh2-wb2gpplyp': ('nh2', 'WB2GP-PLYP', 'def2-SVP', True),
    'nh2-wb2gpplyp-native': ('nh2', 'WB2GP-PLYP', 'def2-SVP', True),
}


DH_CASES.update({name+'-shift': settings for name, settings in DH_CASES.items()
                 if name.startswith('h2co-') or name == 'nh2-b2plyp'})
CASES = {**MP2_CASES, **DH_CASES}


def geometry(name):
    atoms, spin = MOLECULES[CASES[name][0]]
    if name.endswith(('-shift', '-rot')):
        rotation = np.array([[-20, 4, 22], [20, -10, 20], [10, 28, 4]])/30
        lines = []
        for line in atoms.splitlines():
            a, *xyz = line.split()
            xyz = np.asarray(xyz, float)
            xyz = xyz+[3., -4., 5.] if name.endswith('-shift') else xyz @ rotation
            lines.append(a+' '+' '.join(f'{x:.10f}' for x in xyz))
        atoms = '\n'.join(lines)
    return atoms, spin


def deck(name):
    molecule, method, basis, frozen = CASES[name]
    atoms, spin = geometry(name)
    ks = method in PARAMETERS
    words = {'MP2': 'RI-MP2', 'SCS': 'RI-SCS-MP2'}.get(method, method)
    if method == 'B2PLYP':
        words = 'LibXC(B2PLYP)'
    words = ('U' if spin else 'R')+('KS ' if ks else 'HF ')+words+(' DefGrid3' if ks else '')
    core = 'FrozenCore' if frozen else 'NoFrozenCore'
    what = 'shift, aiso, adip, aorb, fgrad' if spin else 'shift, fgrad'
    lines = [f'! {words} {core} {basis} {basis}/C VeryTightSCF NoRI NoCOSX NoSym NoAutoStart Bohrs',
             '%maxcore 3000', '%scf TolE 1e-12 TolG 1e-8 TolX 1e-8 ConvForced true end',
             '%mp2 Density relaxed RI true UsePertCanOrbs false FCut 0 end',
             '%method\n Z_Tol 1e-10'+('\n AngularGrid 7\n IntAcc 7\n GridPruning 0\n Z_GridXC 7\n'
                                      ' Z_IntAccXC 7' if ks else '')+'\nend']
    if spin:
        lines.append('%rel\n SOCType 3\n SOCFlags 1,4,3,0\n SOCMaxCenter 4\nend')
    lines.append(f'* xyz 0 {spin+1}\n{atoms}\n*\n%eprnmr\n Ori GIAO\n GIAO_1el giao_1el_analytic\n'
                 ' GIAO_2el giao_2el_analytic\n Tol 1e-10')
    if spin:
        lines.append(' gtensor true\n gtensor_1el2el true')
    lines += [f' Nuclei = all {e} {{ {what} }}' for e in dict.fromkeys(
        a.split()[0] for a in atoms.splitlines())]
    inp = '\n'.join(lines)+'\nend\n'
    if name == 'nh2-wb2gpplyp':
        return inp.replace('%method\n', '%method\n ScalMP2C 0.36\n')
    if '-spin' in name:
        return inp.replace('Ori GIAO', 'Ori CenterOfSpinDens')
    if '-nuclear' in name:
        return inp.replace('Ori GIAO', 'Ori CenterOfNucCharge')
    return inp


def _table(text, rows=3):
    return [[float(x) for x in line.split()[1:]] for line in text.splitlines()[3:3+rows]]


def _rows(text, label, n=1):
    """n lines of three numbers that follow a label."""
    lines = text.split(label, 1)[1].splitlines()
    if n == 1:
        return [float(x) for x in lines[0].split()[:3]]
    return [[float(x) for x in line.split()[-3:]] for line in lines[1:n+1]]


def extract(folder):
    """SCF and relaxed MP2 results: tensors [field, moment], and projections on ORCA's axes."""
    out = (folder/'calc.out').read_text()
    if 'Program Version 7.0.0' not in out or 'ORCA TERMINATED NORMALLY' not in out:
        raise ValueError(f'incomplete calculation in {folder}')
    prop = (folder/'calc.property.txt').read_text()
    result = dict(input=(folder/'calc.inp').read_text())
    if 'DefGrid3 ' in result['input']:
        result['mp2_scale'] = float(re.search(r'Overall scaling of the MP2 energy +\.\.\. +(\S+)',
                                              out)[1])
        for key, label in (('c_os', 'ab'), ('c_ss', 'aa/bb')):
            factor = re.search(rf'Scaling for {label} pairs +\.\.\. +(\S+)', out)
            result[key] = result['mp2_scale']*(float(factor[1]) if factor else 1.)
    if 'Ori GIAO' not in result['input']:
        line = re.findall(r'Position of magnetic origin +\.\.\. +([-\d. ]+)\n', out)[-1]
        result['origin'] = [float(x) for x in line.split()]
    energies = prop.split('$MP2_Energies')[1].split('$End')[0]
    for key, name in (('refEnergy', 'e_scf'), ('corrEnergy', 'e_corr')):
        result[name] = _table(energies.split('&'+key)[1], 1)[0][0]
    for method, name in (('SCF', 'scf'), ('MP2', 'mp2')):
        r = result[name] = {}
        # the last block is that of the relaxed density
        block = prop.split(f'${method}_Chemical_Shift')[-1].split('$End')[0]
        for key, label in (('SDSO', 'dia'), ('SPSO', 'para'), ('STot', 'total')):
            r[label] = [_table(x) for x in block.split(f'&{key} [')[1:]]
        block = prop.split(f'${method}_EFG_Tensor')[-1].split('$End')[0]
        r['efg'] = [_table(x) for x in block.split('&V [')[1:]]
        heading = 'ELECTRONIC G-MATRIX\n'
        blocks = [b for b in out.split(heading)[1:] if re.search(rf'Method +: {method}', b[:200])]
        if not blocks:
            continue
        block = blocks[-1]
        r['g'] = {k: _rows(block, k) for k in ('gRMC', 'gDSO(1el)', 'gDSO(2el)', 'gPSO(1el)',
                                               'gPSO(2el)')}
        r['g']['axes'] = _rows(block, 'Orientation:', 3)
        blocks = out.split('ELECTRIC AND MAGNETIC HYPERFINE STRUCTURE (', 1)[1]
        blocks = [b for b in re.split(r'\nMethod +: ', blocks)[1:] if b.startswith(method)
                  and 'A(FC)' in b]
        r['hfc'] = []
        for block in re.split(r'\n Nucleus +\d+\w+ +: A', blocks[-1])[1:]:
            a = {k: _rows(block, k) for k in ('A(FC)', 'A(SD)', 'A(ORB)', 'A(DIA)')}
            r['hfc'].append(dict(a, axes=_rows(block, 'Orientation:', 3)))
    return result


def reference(name, gpu=False, grid=(120, 770), *, ref=None):
    if ref is not None and deck(name) != ref['input']:
        raise ValueError(f'input and stored reference do not match for {name}')
    molecule, method, basis, frozen = CASES[name]
    atoms, spin = geometry(name)
    mol = gto.M(atom=atoms, unit='bohr', spin=spin, basis=basis, verbose=0)
    scale = {'MP2': (1., 1.), 'SCS': (6/5, 1/3)}.get(method)
    if scale:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    else:
        xc, *scale = PARAMETERS[method]
        if name == 'nh2-wb2gpplyp-native':
            # Unmodified ORCA 7.0.0 keyword. Control calculation only.
            scale = [1., 1.]
        if ref is not None and not np.allclose(scale, [ref['c_os'], ref['c_ss']],
                                               rtol=0., atol=1e-8):
            raise ValueError(f'PT2 scale mismatch for {name}')
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.atom_grid = grid
        mf.grids.prune = None
    if gpu:
        from electrolites import xc_omega
        xc_omega.apply()
        mf = mf.to_gpu()
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    if not mf.converged:
        raise RuntimeError(f'SCF not converged for {name}')
    core = int((mol.atom_charges() > 2).sum()) if frozen else 0
    return mf, dict(c_os=scale[0], c_ss=scale[1], frozen=core, auxbasis=basis+'-ri')


def _largest(a, b):
    return float(np.abs(np.subtract(a, b)).max())


def _origin_diagnostics(mf, dm, result):
    """Independent integration and change of origin for the first H of NH2."""
    from pyscf import dft
    from electrolites import nmr
    mol = mf.mol
    origin, r = result['origin'], mol.atom_coord(1)
    grid = dft.gen_grid.Grids(mol)
    grid.atom_grid, grid.prune = (100, 590), None
    grid.build()
    rho = dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, grid.coords), dm)
    u, v = grid.coords-r, grid.coords-origin
    t = (u.T*(grid.weights*rho/np.linalg.norm(u, axis=1)**3)) @ v
    quad = .5*nmr.PPM*(np.eye(3)*t.trace()-t)
    with mol.with_rinv_origin(r):
        f = 2*np.einsum('xij,ij->x', mol.intor('int1e_iprinv', comp=3), dm)
    delta = np.array([.5, -.3, .2])
    shifted = mp2_magnetic._expectation(mol, dm, np.zeros((3, *dm.shape)), [r], origin+delta)[0][0]
    change = -.5*nmr.PPM*(np.eye(3)*(f@delta)-np.outer(f, delta))
    return dict(quadrature=_largest(quad, result['dia'][1]),
                displacement=_largest(shifted-result['dia'][1], change))


def compare(name, ref, gpu=False):
    """Largest absolute differences: Eh, ppm, a.u. for the EFG and MHz for hyperfine terms."""
    mf, options = reference(name, gpu, ref=ref)
    scf_ref, mp2_ref = ref['scf'], ref['mp2']
    out = {}
    if mf.mol.spin:
        dm = mp2_magnetic.relaxed_density(mf, **options)
    origin = None
    if '-nuclear' in name:
        origin = epr._origin(mf.mol, None, None, 'nuclear')
        out['nuclear_bohr'] = _largest(origin, ref['origin'])
    elif '-spin' in name:
        # Diagnostic only. Compare the centroid of the physical spin density
        # with a componentwise AO modulus as in cc_magnetic_origins.
        for label, d in (('scf', epr._densities(mf)), ('rel', (dm.sum(0), dm[0]-dm[1]))):
            for which, spin in (('spin', d[1]), ('ao_abs', abs(d[1]))):
                p = epr._origin(mf.mol, d[0], spin, 'spin')
                out[f'{label}_{which}_bohr'] = _largest(p, ref['origin'])
                if label == 'scf' and which == 'ao_abs':
                    origin = p
    r = mp2_magnetic.shielding(mf, origin='giao' if origin is None else origin, **options)
    out.update(e_scf=abs(mf.e_tot-ref['e_scf']), e_corr=abs(r['e_corr']-ref['e_corr']))

    def aligned(block):
        dia, para = np.asarray(block['dia']), np.asarray(block['para'])
        if 'total' in block and _largest(block['total'], dia+para) > 1e-8:
            raise ValueError('ORCA shielding parts do not sum to the printed total')
        # ORCA 7.0.0 common-origin SDSO is stored in the reverse index order
        # from SPSO. Keep both raw and aligned differences in this benchmark.
        return dia if origin is None else dia.swapaxes(1, 2), para

    dia, para = aligned(mp2_ref)
    total = dia+para
    scf = sum(aligned(scf_ref))
    corr = total-scf
    out.update(dia=_largest(r['dia'], dia), para=_largest(r['para'], para),
               scf=_largest(r['scf'], scf), corr=_largest(r['corr'], corr),
               total=_largest(r['total'], total), size=float(abs(corr).max()))
    if origin is not None:
        out.update(dia_raw=_largest(r['dia'], mp2_ref['dia']),
                   total_raw=_largest(r['total'], mp2_ref['total']),
                   para_transposed=_largest(r['para'].swapaxes(1, 2), para))
    if name == 'nh2-mp2-spin':
        out.update(_origin_diagnostics(mf, dm.sum(axis=0), r))
    v = mp2_magnetic.efg(mf, **options)
    out['efg'] = _largest([x['V'] for x in v], mp2_ref['efg'])
    if 'g' not in mp2_ref:
        return out
    # Compare using the relaxed spin-orbit mean field.
    a = mp2_magnetic.hyperfine(mf, mean_field='relaxed', **options)
    labels = [('A_iso', 'A(FC)'), ('A_dip', 'A(SD)'), ('A_orb', 'A(ORB)')]
    if 'A(DIA)' in mp2_ref['hfc'][0]:  # older archives lack this column
        for x, gauge in zip(a, mp2_magnetic.hyperfine_gauge(mf, **options).A, strict=True):
            x['A_dia'] = gauge
        labels.append(('A_dia', 'A(DIA)'))
    for key, label in labels:
        diff = []
        for x, y in zip(a, mp2_ref['hfc'], strict=True):
            axes = np.array(y['axes'])
            t = x[key]*np.ones(3) if key == 'A_iso' else np.diag(axes.T @ x[key] @ axes)
            diff.append(_largest(t, y[label]))
        out[key] = max(diff)
    g = mp2_magnetic.g_tensor(mf, 'giao' if origin is None else origin,
                              mean_field='relaxed', **options)
    axes = np.array(mp2_ref['g']['axes'])
    for key, label in (('mass', 'gRMC'), ('gauge_1e', 'gDSO(1el)'), ('soc_1e', 'gPSO(1el)'),
                       ('soc_2e', 'gPSO(2el)')):
        t = np.diag(axes.T @ g.contributions[key] @ axes)
        out['g_'+key] = _largest(t, 1e6*np.array(mp2_ref['g'][label]))
    target = 1e6*np.array(mp2_ref['g']['gDSO(2el)'])
    zeff = screened_gauge(SimpleNamespace(mol=mf.mol, make_rdm1=lambda: dm), origin)
    out['g_full_2e_vs_Zeff'] = _largest(np.diag(axes.T @ g.contributions['gauge_2e'] @ axes),
                                        target)
    out['g_Zeff'] = _largest(np.diag(axes.T @ zeff @ axes), target)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--dh', action='store_true', help='double-hybrid cases')
    parser.add_argument('--write', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    group = DH_CASES if args.dh else MP2_CASES
    if args.data is None:
        args.data = DH_DATA if args.dh else DATA
    if args.write:
        for name in args.names or group:
            (args.write/name).mkdir(parents=True)
            (args.write/name/'calc.inp').write_text(deck(name))
    elif args.extract:
        cases = {name: extract(args.extract/name) for name in group}
        text = json.dumps(cases, indent=1)
        text = re.sub(r'\[\s+(-?[\d.e+-]+),\s+(-?[\d.e+-]+),\s+(-?[\d.e+-]+)\s+\]', r'[\1, \2, \3]', text)
        args.data.write_text(text+'\n')
    else:
        data = json.loads(args.data.read_text())
        for name in args.names or data:
            result = compare(name, data[name], args.gpu)
            print(f'{name:15}', ' '.join(f'{k} {v:.1e}' for k, v in result.items()), flush=True)
