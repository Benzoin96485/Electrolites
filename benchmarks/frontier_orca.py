"""FRONTIER MOLECULAR ORBITAL POPULATION ANALYSIS on ORCA 7 orbitals."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.chelpg_orca import BOHR, SYSTEMS
from benchmarks import population_stationary as metals

DATA = Path(__file__).with_name('data')/'frontier_orca7.json'
CASES = dict(SYSTEMS,
             oxygen=('O -.3 .2 .15; O .22 .51 1.195', 0, 2),
             ch2=('C 0 0 0; H .99 0 .413; H -.99 0 .413', 0, 2),
             nf=('N 0 0 0; F .2 .3 1.22', 0, 2),
             no=('N 0 0 .1; O .11 -.3 1.22', 0, 1),
             nh3p=('N 0 0 .1; H 1 .1 .4; H -.5 .9 .5; H -.5 -.8 .6', 1, 1),
             nitrogen=('N .173 .43 -.13', 0, 3),
             lithium=('Li .1 .2 .3', 0, 1),
             lih=('Li 0 0 0; H 0 0 1.60', 0, 0),
             helium=('He 0 0 0', 0, 0),
             h2plus=('H 0 0 0; H .5 0 .9', 1, 1),
             hn=('N -.1 .2 .3; H .01 .19 1.33', 0, 2),
             waterplus=(SYSTEMS['water'][0], 1, 1),
             fh=('F .27 .2 .3; H .5 .13 1.18', 0, 0))


for _name, (_charge, _mult) in metals.CASES.items():
    CASES[_name] = ('; '.join(metals.geometry(_name).read_text().splitlines()[2:]),
                    _charge, _mult-1)


def metal_cases():
    for name in metals.CASES:
        xyz, charge, spin = CASES[name]
        for method in ('PBE', 'PBE0', 'B3LYP', 'UHF'):
            for basis in ('def2-SVP', 'def2-TZVP'):
                deck = '\n'.join([
                    f'! {method} NoRI NoCOSX NoAutoStart NoSym {basis} VeryTightSCF FMOPop',
                    '%scf MaxIter 400 end', f'*xyz {charge} {spin+1}', *xyz.split('; '), '*', ''])
                yield f'{name}-{method}-{basis}', name, 'UHF', basis, deck


def cases():
    for name, (geom, charge, spin) in CASES.items():
        if name in metals.CASES:
            continue
        bases = ['def2-SVP']
        if name in ('water', 'nh2', 'oxygen', 'co', 'acetate', 'hi', 'ch2', 'fh'):
            bases += ['def2-TZVP']
        if name in ('water', 'nh2', 'oxygen', 'co', 'fh'):
            bases += ['cc-pVDZ', '6-31G*']
        for basis in bases:
            for method in (('UHF', 'ROHF') if spin else ('RHF',)):
                title = f'{name}-{method}-{basis}'.replace('*', 'star')
                deck = '\n'.join([
                    f'! {method} {basis} ExtremeSCF NoRI NoCOSX NoSym NoAutoStart FMOPop',
                    f'*xyz {charge} {spin+1}', *geom.split('; '), '*', ''])
                yield title, name, method, basis, deck


def write(folder, metal=False):
    for tag, *_, deck in (metal_cases() if metal else cases()):
        path = folder/tag
        path.mkdir(parents=True)
        (path/'calc.inp').write_text(deck)


def extract(path, expected, name, method):
    text = (path/'calc.out').read_text()
    if ((path/'calc.inp').read_text() != expected or int((path/'status').read_text())
            or 'Program Version 7.0.0' not in text or 'SCF CONVERGED AFTER' not in text
            or 'ORCA TERMINATED NORMALLY' not in text):
        raise ValueError(f'incomplete job {path}')
    energy = float(re.findall(r'Total Energy\s+:\s+([-0-9.]+) Eh', text)[-1])
    pattern = r'(?:ANALYZING ORBITALS|OPERATOR OP = (\d+)): HOMO=\s*(-?\d+) LUMO=\s*(-?\d+)'
    labels = [x.split()[0] for x in CASES[name][0].split('; ')]
    channels = {}
    for match in re.finditer(pattern, text):
        spin, h, l = match.groups()
        key = {'0': 'alpha', '1': 'beta', None: 'restricted'}[spin]
        values = []
        for line in text[match.end():].splitlines():
            fields = line.split()
            if fields and re.fullmatch(r'\d+-[A-Za-z]+', fields[0]):
                i = len(values)
                if fields[0] != f'{i}-{labels[i]}' or len(fields) != 5:
                    raise ValueError('unexpected output atom')
                values.append([float(x) for x in fields[1:]])
                if len(values) == len(labels):
                    break
        if len(values) != len(labels) or key in channels:
            raise ValueError('incomplete or duplicate native population table')
        channels[key] = dict(indices=[int(h), int(l)], values=values)
    if set(channels) != ({'alpha', 'beta'} if method == 'UHF' else {'restricted'}):
        raise ValueError('wrong native spin channels')
    return dict(energy=energy, channels=channels)


def orbitals(path, name):
    """Read these specific spherical ORCA 7.0.0 orca_2mkl exports."""
    import contextlib
    import io
    from pyscf import gto
    from pyscf.tools import molden

    geom, charge, spin = CASES[name]
    # PySCF warns about the exporter title and the [Pseudo] header.
    with contextlib.redirect_stderr(io.StringIO()):
        m, eps, coeff, occ, *_ = molden.load(str(path/'calc.molden.input'), verbose=0)
    # ORCA includes the primitive normalization in the radial coefficients.
    # Retain the export order, including alternating s,p contractions.
    if m.cart or any(m.bas_angular(i) > 4 for i in range(m.nbas)):
        raise ValueError('expected spherical functions through g')
    m._basis = {key: [[l, *[[a, b/gto.gto_norm(l, a)] for a, b in primitives]]
                      for l, *primitives in shells] for key, shells in m._basis.items()}
    m.charge, m.spin = charge, spin
    if name == 'hi':
        m.ecp = {'I': 'def2-svp'}
    m.build(0, 0)
    m.verbose = 0
    atoms = [x.split() for x in geom.split('; ')]
    if ([x[0] for x in atoms] != m.elements or
            abs(m.atom_coords()*BOHR-np.array([x[1:] for x in atoms], float)).max() > 1.e-7):
        raise ValueError('exported geometry differs')
    c = np.asarray(coeff)
    for i, start in enumerate(m.ao_loc_nr()[:-1]):
        l = m.bas_angular(i)
        # PySCF has already reordered the real harmonics into -l,...,+l.
        for k in range(3, l+1):
            c[..., start+l-k, :] *= -1
            c[..., start+l+k, :] *= -1
    s = m.intor_symmetric('int1e_ovlp')
    gram = abs(c.swapaxes(-1, -2) @ s @ c-np.eye(m.nao)).max()
    if not gram < 1.e-8:
        raise ValueError(f'bad native metric {gram:.3g}')
    return m, c, np.asarray(occ), np.asarray(eps), gram


def scf_state(name, method, basis, start=None):
    from pyscf import scf, gto
    from benchmarks.efg_hfc_grad import TightDIIS

    if start is None:
        geom, charge, spin = CASES[name]
        atoms = []
        for row in geom.split('; '):
            symbol, *r = row.split()
            atoms.append((symbol, np.asarray(r, float)/BOHR))
        m = gto.M(atom=atoms, unit='Bohr', basis=basis, charge=charge, spin=spin,
                  ecp={'I': 'def2-svp'} if name == 'hi' else {}, verbose=0)
        dm = None
    else:
        m, c, f, *_ = start
        if method == 'ROHF':
            c, f = np.stack((c, c)), np.array([f >= 1, f >= 2], float)
        dm = (c*f[..., None, :]) @ c.swapaxes(-1, -2)
    mf = dict(RHF=scf.RHF, ROHF=scf.ROHF, UHF=scf.UHF)[method](m)
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-9
    mf.direct_scf = False
    mf.DIIS = TightDIIS
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError(f'no convergence on {name}, {method}, {basis}')
    return mf


def compare(result, data, *, tetrahedral=False):
    if set(result.channels) != set(data['channels']):
        raise ValueError('channel mismatch')
    error = 0.
    for key, pair in result.channels.items():
        record = data['channels'][key]
        target = np.array(record['values'])
        for k, space in enumerate((pair.homo, pair.lumo)):
            i = record['indices'][k]
            if space is None:
                if i != -1 or np.any(target[:, 2*k:2*k+2] != 0):
                    raise ValueError('missing occupied space')
            else:
                if space.indices.tolist() != [i]:
                    raise ValueError('orbital selection mismatch')
                delta = np.column_stack(space.summed())-target[:, 2*k:2*k+2]
                if tetrahedral:
                    # The central atom is invariant, the four equivalent
                    # peripheral atoms rotate among the t2 components.
                    delta = np.stack((delta[0], delta[1:].sum(axis=0)))
                error = max(error, abs(delta).max())
    return error


def run(name, method, basis, data, path=None, gpu=False, restart=False):
    from electrolites import frontier
    xp = np
    if gpu:
        import cupy as xp
    result = {}
    if path:
        start = orbitals(path, name)
        m, c, f, e, gram = start
        calc = frontier.analyze(m, xp.asarray(c), f, e)
        result.update(imported=compare(calc, data), gram=gram)
        if name in metals.CASES:
            spin = frontier.analyze(m, xp.asarray(c), f, e, convention='spin')
            result.update(gap=[float(min(v[o == 0])-max(v[o == 1])) for v, o in zip(e, f)],
                          spin=compare(spin, data))
        if not restart:
            return result
    seed = start if restart else None
    if name == 'no' and method == 'ROHF':
        from electrolites import rohf_variants
        from pyscf import scf
        # The two pi orbitals share one electron in the native calculation.
        if seed is None:
            mf = scf_state(name, method, basis)
            initial = mf.mo_coeff
            result['integer_energy'] = mf.e_tot-data['energy']
            result['integer_error'] = compare(frontier.kernel(mf), data)
        else:
            mf = scf.ROHF(seed[0])
            initial = seed[1]
        w, u = np.linalg.eigh(initial.T @ mf.get_ovlp() @ initial)
        initial = initial @ (u/np.sqrt(w)) @ u.T
        state = rohf_variants.average_scf(mf, [(2, 1)], mo_coeff=initial, update='rotate',
                                          conv_tol=1.e-12, conv_tol_grad=1.e-9)
        coeff, occ, eps = (state[k] for k in ('mo_coeff', 'mo_occ', 'mo_energy'))
        total = state['e_tot']
    else:
        mf = scf_state(name, method, basis, seed)
        coeff, occ, eps = mf.mo_coeff, mf.mo_occ, mf.mo_energy
        total = mf.e_tot
    calc = frontier.analyze(mf.mol, xp.asarray(coeff), occ, eps)
    if restart:
        src = frontier.analyze(m, xp.asarray(c), f, e, degeneracy=1.e-6)
        dst = frontier.analyze(mf.mol, xp.asarray(coeff), occ, eps,
                               degeneracy=1.e-6)
        worst = 0.
        for key in src.channels:
            for side in ('homo', 'lumo'):
                u = getattr(src.channels[key], side)
                v = getattr(dst.channels[key], side)
                if u is not None or v is not None:
                    if u is None or v is None or len(u.indices) != len(v.indices):
                        raise ValueError('incompatible manifold dimensions')
                    worst = max(worst, abs(np.array(u.summed())-v.summed()).max())
        result.update(subspace=worst)
    result.update(energy=total-data['energy'], scf=compare(calc, data))
    if name in ('methane', 'ammonium'):
        result['groups'] = compare(calc, data, tetrahedral=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--restart', action='store_true')
    parser.add_argument('--metal', action='store_true',
                        help='import-only unrestricted CuCl2 and FeCl4- controls')
    parser.add_argument('--match', default='')
    args = parser.parse_args()
    if args.write:
        return write(args.write, args.metal)
    if args.metal and (not args.read or args.restart):
        parser.error('--metal needs exported ORCA orbitals from --read, without --restart')
    if (args.save and (not args.read or args.match)) or (args.restart and not args.read):
        parser.error('need --read for --restart and a complete --read for --save')
    archive = {} if args.read else json.loads(DATA.read_text())
    for tag, name, method, basis, deck in (metal_cases() if args.metal else cases()):
        if args.match not in tag:
            continue
        path = args.read/tag if args.read else None
        if path:
            archive[tag] = extract(path, deck, name, method)
        delta = run(name, method, basis, archive[tag], path, args.gpu, args.restart)
        print(json.dumps(dict(tag=tag, gpu=args.gpu, **delta), allow_nan=False), flush=True)
        if path and delta['imported'] > 5.01e-7:
            raise ValueError('outside the native population rounding envelope')
        if (delta.get('subspace', 0.) > 5.e-8 or abs(delta.get('energy', 0.)) > 4.e-9
                or delta.get('groups', delta.get('scf', 0.)) > (2.2e-6 if 'groups' in delta else 5.1e-7)):
            raise ValueError('SCF population or energy mismatch')
    if args.save:
        args.save.write_text(json.dumps(archive, indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
