"""Check ORCA 7.0.0 CASSCF SOC two-dipole files against absorption data.

    python -m benchmarks.cas_xray_rixs --run "$SCRATCH/legs" --orca "$ORCA_PATH/orca"
    python -m benchmarks.cas_xray_rixs --collect "$SCRATCH/legs" --output "$SCRATCH/legs.json"

The phase diagnostic uses only two ORCA text files from the same run.
The native spectrum is computed independently, after the diagnostic.
See docs/M4_CAS_XRAY_RIXS.md. No production operators or files are modified.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.data.nist import HARTREE2EV

from benchmarks import cas_xray as bench, cas_xray_e2 as e2


DATA = Path(__file__).with_name('data')/'cas_xray_rixs_orca7.json'
ROTATIONS = ('', '{29,30,37} {31,32,24}', '{31,32,17} {32,33,14}',
             '{29,32,32} {30,33,62}', '{26,27,47} {27,28,29}')


def inputs():
    """Use the archived orbital spaces. Only rotate *within* a given RAS."""
    original = json.loads(bench.DATA.read_text())
    e = json.loads(e2.DATA.read_text())
    decks = {}
    for name in ('ti', 'nh2', 'mno4d', 'mno4'):
        runs = e[name]['runs']
        new = {}
        if name == 'mno4':
            for j, extra in enumerate(ROTATIONS):
                step = 'xas_mos'+(f'_r{j}' if j else '')
                txt = runs['xas_mos']['input'].replace('xas_mos.in.gbw', step+'.in.gbw')
                txt = txt.replace('  DoSOC true', '  TPrint 1e-12\n  DoSOC true')
                new[step] = txt.replace('{4,28,90}', ('{4,28,90} '+extra).rstrip())
        elif name == 'mno4d':
            new['xas_l_edge'] = runs['xas_l_edge']['input']
            new['xas_k_edge'] = runs['xas_k_edge']['input'].replace(
                '  DoSOC true', '  DoSOC true\n  RIXSSOC true\n  Elastic true\n  XASMOs 25')
        else:
            new['xas'] = runs['xas']['input']
            if name == 'ti':
                txt = original['ti']['input']['xas']
                new['xas_l'] = txt.replace('xas.in.gbw', 'xas_l.in.gbw')
        decks[name] = dict(scf=e[name]['scf'], runs={k: dict(input=v) for k, v in new.items()})
    return decks


def absorption(text):
    """Complex Cartesian vector for each (initial, intermediate) state pair."""
    from benchmarks._orca_property import read_array

    spectra = re.findall(r'^\$CASSCF_Absorption_Spectrum\s*\n(.*?)^\$End', text, re.M | re.S)
    blocks = [b for b in spectra
              if re.search(r'&RelCorrection [^\n]*?\] 2 ', b)
              and re.search(r'&Representation [^\n]*?\] "Length"', b)]
    if len(blocks) != 1:
        raise ValueError('expected one length-gauge SOC absorption spectrum')
    block = blocks[0]
    count = re.search(r'&NTrans [^\n]*?\] (\d+)', block)
    if not count or not int(count[1]):
        raise ValueError('missing absorption line count')
    n = int(count[1])
    data = read_array(block, 'ExcitationEnergies', n, 11)
    labels = read_array(block, 'States', n, 4)
    d = data[:, 5::2]+1j*data[:, 6::2]
    if (not np.array_equal(labels, labels.astype(int))
            or np.max(abs(np.sum(abs(d)**2, axis=1)-data[:, 4])) > 1e-7*max(data[:, 4])):
        raise ValueError('invalid SOC transition labels or squared dipole')
    rows = {(i, v): (ev, x) for (i, _, v, _), ev, x in zip(labels.astype(int), data[:, 0], d)}
    if len(rows) != n:
        raise ValueError('duplicate SOC state pair')
    return rows


def factors(a, vectors):
    """Identify the shared absorption index, then change just that factor.

    a[v, A, B] is the Cartesian product after replacing xx by rank one.
    Only use u = D / |D|. Populations and line strengths remain in the
    complementary factor. No dipole projection is possible on a dark line.
    """
    size = np.linalg.norm(vectors, axis=1)
    dark = size == 0.
    u = vectors/np.where(dark, 1., size)[:, None]
    other = np.einsum('va,vab->vb', u.conj(), a)
    actual = u[:, :, None]*other[:, None, :]
    reversed_fit = u.conj()[:, :, None]*np.einsum('va,vab->vb', u, a)[:, None, :]
    changed = u.conj()[:, :, None]*other[:, None, :]
    changed[dark] = a[dark]
    return changed, float(abs(actual-a).max()), float(abs(reversed_fit-a).max()), dark


def diagnose(e, raw, lines):
    """Apply the ORCA-only check before introducing a native spectrum."""
    restored, changed = [], []
    norm = residual = reverse = repeated = real = missing = gap = 0.
    dark_paths = 0
    for i, f, v, tensor in raw:
        try:
            energy, vectors = zip(*(lines[i, k] for k in v))
        except KeyError as exc:
            raise ValueError('missing SOC absorption line') from exc
        gap = max(gap, abs((e[v]-e[i])*HARTREE2EV-energy).max())
        a = bench.rank_one(tensor)
        y, err, rev, dark = factors(a, np.asarray(vectors))
        norm = max(norm, abs(a).max())
        real = max(real, abs((a-tensor)[:, 0, 0].real).max())
        repeated = max(repeated, abs(tensor[:, 0, 0].real-tensor[:, 0, 0].imag).max())
        residual = max(residual, err)
        reverse = max(reverse, rev)
        dark_paths += int(dark.sum())
        missing = max(missing, abs(a[dark]).max(initial=0.))
        restored.append((i, f, v, a))
        changed.append((i, f, v, y))
    if norm <= 0 or not np.isfinite([norm, real, residual, reverse, gap]).all():
        raise ValueError('invalid RIXS data')
    # The printed eV values and PySCF's conversion differ by about one
    # part in 10^7. Require matching state labels and a sub-meV gap check.
    if gap > 1.e-3 or repeated != 0. or max(real, residual) > norm*1.e-6:
        raise ValueError(f'inconsistent absorption and path files, gap {gap:.4g} eV, '
                         f'xx error {real/norm:.3g}, product error {residual/norm:.3g}')
    checks = dict(products=sum(len(a) for *_, a in raw), dark=dark_paths,
                  dark_max=missing/norm, gap_ev=gap, real_xx=real/norm,
                  factor=residual/norm, opposite=reverse/norm)
    return checks, restored, changed


def singlet_projection(text, restored):
    """Independent MnO4 check using the printed singlet 18..20 coefficients.

    All three spin-free transitions have the same norm, and their signed
    Cartesian dipoles are orthogonal. The light-coupled part of a SOC
    state therefore fixes the phase of the absorption vector up to sign.
    """
    text = text[text.rindex('Eigenvectors:'):].split('Timings within')[0]
    coeff = np.zeros((81, 3), complex)
    for line in text.splitlines():
        if line.strip().startswith('STATE'):
            k = int(line.split()[1].split(':')[0])
        match = re.fullmatch(
            r'\s*[\d.]+ +([-\d.]+) +([-\d.]+) +: +\d+ +(18|19|20) +0 +0\s*', line)
        if match:
            x, y, root = match.groups()
            coeff[k, int(root)-18] = complex(float(x), float(y))
    v = restored[0][2]
    c = coeff[v]
    a = np.stack([x for _, _, _, x in restored])
    # For each intermediate, collect the incoming three-vector from
    # every final state and outgoing polarization in a single SVD.
    flat = a.transpose(1, 2, 0, 3).reshape(len(v), 3, -1)
    u, s, vh = np.linalg.svd(flat, full_matrices=False)
    bright = s[:, 0] > 1e-6*s.max()
    if bright.sum() != 9 or np.min(np.linalg.norm(c[bright], axis=1)) < 1e-4:
        raise ValueError('missing bright singlet projections')
    z = u[bright, :, 0]
    c = c[bright]/np.linalg.norm(c[bright], axis=1)[:, None]
    p = (z*z).sum(axis=1)
    q = (c*c).sum(axis=1)
    if np.min(abs(p*q)) < 1.e-6:
        raise ValueError('singlet projection does not determine a phase')
    phase = p*q.conj()/abs(p*q)
    flat[bright] = (phase*s[bright, 0])[:, None, None]*z.conj()[:, :, None]*vh[bright, :1]
    y = flat.reshape(len(v), 3, len(a), 3).transpose(2, 0, 1, 3)
    return (dict(rank=s[:, 1].max()/s.max(), phase_modulus=abs(abs(p)-abs(q)).max()),
            [(i, f, v, t) for (i, f, v, _), t in zip(restored, y)])


def _grid(name, step):
    if name.startswith('mno4'):
        if step == 'xas_l_edge':
            return np.linspace(656., 676., 21), np.linspace(3., 8., 21), .4, .35
        return np.linspace(6529., 6539., 21), np.linspace(654., 677., 47), 1.15, .55
    if name == 'ti' and step == 'xas':
        return np.linspace(4975., 4984., 37), np.linspace(0., 4., 41), .4, .35
    ref = json.loads(bench.DATA.read_text())[name]['rixs']
    loss = np.linspace(0., 100., 201) if name == 'nh2' else np.linspace(0., 4., 41)
    return np.array(ref['incident_ev']), loss, ref['gamma_ev'], .35


def _native(folder, deck, name, step, grid, *, backend='cpu'):
    """Independently solve the same active space from exported SCF orbitals."""
    basis = 'cc-pvdz' if name == 'nh2' else 'def2-svp'
    mol = bench.molecule(deck, basis)
    mo = bench.orbitals(mol, json.loads((folder/'scf.json').read_text()))
    if name == 'ti' and step == 'xas_l':
        ref = dict(input=dict(scf=deck), mo=mo[:, :19])
        model = bench.manifold(ref, name, backend=backend)
    else:
        if name == 'mno4' and '_r' in step:
            # Independent active-space rotation in the native calculation.
            for pair in ROTATIONS[int(step.rsplit('_r', 1)[1])].split():
                i, j, angle = map(int, pair.strip('{}').split(','))
                c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
                mo[:, [i, j]] = mo[:, [i, j]] @ np.array([[c, -s], [s, c]])
        model = e2.manifold(name, dict(scf=deck, mo=mo, basis=basis), step, backend=backend)
    result = e2.cx.couple(model, temperature=300., density='all',
                          initial=2 if mol.spin else 1, somf_device=backend)
    x, y, gamma, width = grid
    out = e2.cx.rixs(result, x, y, gamma_ev=gamma, fwhm_ev=width)
    if result['backend'] != backend or out['backend'] != backend:
        raise RuntimeError(f'expected {backend} spectrum')
    return result, out


def _imaginary(gram):
    return np.linalg.norm(gram.imag)/np.linalg.norm(gram)


def _error(reference, sample):
    if np.shape(reference) != np.shape(sample):
        raise ValueError('different map shapes')
    return abs(reference-sample).max()/abs(reference).max()


def _unbroadened(e, paths, x, gamma):
    return np.array([bench.total(e, paths, w, gamma) for w in x])


def audit(directory, name, step, *, gpu=False):
    folder = directory/name
    config = inputs()[name]
    for task, deck in [('scf', config['scf']), (step, config['runs'][step]['input'])]:
        if (folder/(task+'.inp')).read_text() != deck:
            raise ValueError(f'unexpected input in {name}/{task}')
        text = (folder/(task+'.out')).read_text()
        if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
            raise ValueError(f'incomplete ORCA 7.0.0 job in {name}/{task}')
    lines = absorption((folder/(step+'.property.txt')).read_text())
    path = folder/(step+'.inel.casscf.rixssoc')
    if not path.is_file():
        raise ValueError(f'missing {path.name} after normal termination, check XASMOs')
    e, raw = bench.read_rixs(path)
    info, rest, changed = diagnose(e, raw, lines)
    variants = dict(raw=raw, restored=rest, conjugated=changed)
    if name == 'mno4':
        proj, variants['singlets'] = singlet_projection(text, rest)
        info.update(proj)
    grid = _grid(name, step)
    maps = {k: e2._map(e, paths, *grid) for k, paths in variants.items()}
    gram = {k: bench.paths(e, paths) for k, paths in variants.items() if k != 'raw'}
    result, native = _native(folder, config['scf'], name, step, grid)
    f, v = native['final'], native['intermediate']
    pairs = {(i, j) for i in range(len(result['populations'])) for j in f}
    if (len(raw) != len(pairs) or pairs != {(i, j) for i, j, _, _ in raw}
            or any(not np.array_equal(v, values) for _, _, values, _ in raw)):
        raise ValueError('different intermediate or final states')
    en, d = result['energies'], result['dipoles']
    info['levels_ev'] = float(abs((e-e[0])-(en-en[0])).max()*HARTREE2EV)
    info['peak'] = float(native['total'].max())
    info['map'] = {k: _error(native['total'], m) for k, m in maps.items()}
    products = [(i, j, v, np.sqrt(result['populations'][i])*np.einsum(
        'av,bv->vab', d[:, j, v], d[:, v, i])) for i, j, _, _ in raw]
    # Use one level grouping for both sets, including near-degenerate levels.
    target = bench.paths(e, products)
    info['gram_imag'] = {k: _imaginary(g) for k, g in dict(native=target, **gram).items()}
    info['gram_error'] = {k: _error(target, g) for k, g in gram.items()}
    # Separate the effect of pole positions from the amplitude comparison.
    info['common_poles'] = _error(e2._map(e, products, *grid), maps['conjugated'])
    # A literal sum has one pole per state. The production default
    # groups levels within 1e-10 Eh and uses one common denominator.
    x, y, gamma, width = grid
    individual = e2.cx.rixs(result, x, y, gamma_ev=gamma, fwhm_ev=width, direct='state')
    info['map']['grouping'] = _error(native['total'], individual['total'])
    info['map']['direct_sum'] = _error(individual['total'], e2._map(en, products, *grid))
    if name == 'nh2' or (name == 'ti' and step == 'xas_l'):
        # Same eight incoming energies and level grouping as M4_CAS_XRAY.
        ref = _unbroadened(en, products, x, gamma)
        info['levels'] = {k: _error(ref, _unbroadened(e, paths, x, gamma))
                          for k, paths in variants.items()}
    if gpu:
        _, device = _native(folder, config['scf'], name, step, grid, backend='gpu')
        info['gpu'] = dict(relative_to_cpu=_error(native['total'], device['total']),
                           conjugated=_error(device['total'], maps['conjugated']))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--run', type=Path, help='generate the ORCA files in a fresh directory')
    actions.add_argument('--collect', type=Path, help='read completed jobs and evaluate the maps')
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpu', action='store_true', help='also solve and compare native CUDA maps')
    config = inputs()
    parser.add_argument('--case', choices=config, help='run or collect a single molecular case')
    args = parser.parse_args()
    if args.case:
        config = {args.case: config[args.case]}
    if args.run:
        if not args.orca or args.output or args.gpu:
            parser.error('--run needs --orca. Use --output and --gpu with --collect.')
        e2._run(config, args.run, args.orca)
        return
    if args.orca:
        parser.error('--orca needs --run')
    report = {}
    for name, case in config.items():
        for task in case['runs']:
            key = f'{name}/{task}'
            row = report[key] = audit(args.collect, name, task, gpu=args.gpu)
            print(key, json.dumps(row, allow_nan=False), flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
