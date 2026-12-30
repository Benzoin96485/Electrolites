"""Rebuild and compare ORCA 7 high-spin DLPNO-CCSD(2)F12 controls.

See docs/M5_UDLPNO_CCSD_F12.md. The native parser requires a normal
termination marker even if the process returned zero. Known native BLAS
failures are reported separately, without an energy.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.dlpno.ref_uhf import qro
from electrolites.dlpno.setup import count_frozen_core
from electrolites.udlpno_f12 import UDLPNOCCSDF12

DATA = Path(__file__).parent / 'data'
AUX, CABS = 'cc-pvtz-ri', 'cc-pvdz-f12-optri'
FULL = dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_PAIRS=0., T_CUT_DO_IJ=0., T_CUT_PRE=0.,
            T_CUT_PAIRS_MP2=0., T_CUT_DO_UV=-1., T_CUT_TRACE=0., T_CUT_ENERGY=0.,
            T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0., MIN_PNOS=1, T_CUT_PNO_DIAG_SCALE=1.,
            T_CUT_PNO=0., T_CUT_PNO_MP2=0., S_CUT=1e-11)


def deck(case, kind):
    method = 'DLPNO-CCSD' + ('(T)' if case.get('triples') else '') + '-F12'
    if kind == 'D':
        method += '/D'
    if kind not in ('C', 'D'):
        raise ValueError(kind)
    ref = case['reference'].upper()
    core = '' if case['frozen'] else ' NoFrozenCore'
    lines = [f'! {ref} {method} cc-pVDZ-F12 cc-pVDZ-F12-CABS cc-pVTZ/C VeryTightSCF TightPNO NoRI{core}',
             f"%maxcore {case['maxcore']}"]
    if case['selection'] != 'preset':
        cut = (case.get('singles', '1e-8') + ' TCutPNO 1e-6'
               if case['selection'] == 'cut' else '0 TCutPNO 0')
        lines.append('%mdci TCutDO 0 TCutMKN 0 TCutDOij 0 TCutPairs 0 '
                     f'TCutPNOSingles {cut} STol 1e-11 end')
    lines.extend([f"* xyz 0 {1+case['spin']}", case['atom'].replace('; ', '\n'), '*'])
    return '\n'.join(lines) + '\n'


def parse_native(text, code):
    version = re.search(r'Program Version (7\.[\d.]+)', text)
    if not version:
        raise ValueError('missing ORCA 7 version')

    def get(pattern):
        matches = re.findall(pattern, text, re.M)
        if not matches:
            raise ValueError(f'missing output field {pattern}')
        return float(matches[-1])

    out = dict(version=version[1], exit_code=code,
               pairs=int(get(r'^Number of pairs in F12 [^\n]+\.\.\.\s+(\d+)')))
    for label, key in (('Total Number of PNOs', 'reported_pnos'),
                       ('Number of PNO amplitudes to be optimized', 'reported_amplitudes')):
        if label in text:
            out[key] = int(get('^' + label + r'\s+\.\.\.\s+(\d+)'))
    if 'ORCA TERMINATED NORMALLY' not in text:
        tail = text.rsplit('UHF DLPNO F12 CORRECTION', 1)
        if len(tail) == 2 and all(k in tail[1] for k in (
                'Completing Fock operators', 'BLAS-ERROR', 'INCOMPATIBLE MATRICES OR VECTORS FOUND',
                'ORCA finished by error termination in MDCI')):
            return dict(out, status='blas_error')
        raise RuntimeError('incomplete ORCA control')
    if code != 0 or 'FATAL ERROR' in text:
        raise RuntimeError('inconsistent ORCA termination status')
    ref = get(r'^Uncorrected 0th order energy\s+\.\.\.\s+(-?[\d.]+)')
    f12 = get(r'^F12 correction\s+:\s+(-?[\d.]+)')
    cabs = get(r'^HF basis set correction\s+:\s+(-?[\d.]+)')
    et = get(r'^Triples-Correction\s+(-?[\d.]+)') if 'Triples-Correction ' in text else 0.
    total = get(r'^FINAL SINGLE POINT ENERGY\s+(-?[\d.]+)')
    corr = total - ref - f12 - cabs
    if 'Final correlation energy (without F12)' in text:
        printed = get(r'^Final correlation energy \(without F12\)\s+\.\.\.\s+(-?[\d.]+)')
        if abs(printed - corr) > 3e-9:
            raise ValueError('inconsistent ORCA correlation energy')
        corr = printed
    return dict(out, status='ok', ref=ref, ccsd=round(corr-et, 12), t=et,
                cabs=cabs, f12=f12, tot=total)


def _tokens(text):
    # NoFrozenCore and NoRI were emitted in either order in the controls.
    header, body = text.split('\n', 1)
    return header.replace('NoFrozenCore NoRI', 'NoRI NoFrozenCore').split(), body.split()


def native(folder, case, kind, orca, align=False):
    source, target = folder / 'calc.inp', folder / 'calc.out'
    inp = deck(case, kind)
    if orca:
        folder.mkdir(parents=True, exist_ok=False)
        source.write_text(inp)
        with target.open('w') as out:
            code = subprocess.run([orca, source.name], cwd=folder, stdout=out,
                                  stderr=subprocess.STDOUT, check=False).returncode
        (folder / 'exit_code').write_text(str(code))
    else:
        code = int((folder / 'exit_code').read_text())
    if _tokens(source.read_text()) != _tokens(inp):
        raise ValueError(f'input mismatch in {folder}')
    row = parse_native(target.read_text(), code)
    if orca and align and row['status'] == 'ok':
        shutil.copyfile(folder / 'calc.loc', folder / 'loc.gbw')
        config = {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S']}
        (folder / 'loc.json.conf').write_text(json.dumps(config))
        with (folder / 'loc.out').open('w') as out:
            subprocess.run([orca.parent / 'orca_2json', 'loc.gbw'], cwd=folder,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
    return row


def project(mf, folder, c, cols):
    """Closest DOMO or SOMO frame for the cc-pVDZ-F12 archive only."""
    from benchmarks.adld_did_orbitals import _mos, _order
    src = json.loads((folder / 'loc.json').read_text())['Molecule']
    loc, _ = _mos(src)
    p = _order(mf.mol, src['MolecularOrbitals']['OrbitalLabels'])
    # For C and N the second contracted s and a unit-coefficient
    # primitive interchange radial order in the two libraries.
    for ia, (start, stop) in enumerate(mf.mol.aoslice_by_atom()[:, 2:]):
        if mf.mol.atom_symbol(ia) in ('C', 'N') and stop - start == 30:
            p[start+1], p[start+2] = p[start+2], p[start+1]
    s = mf.get_ovlp()
    np.testing.assert_allclose(np.asarray(src['S-Matrix'])[np.ix_(p, p)], s, atol=1e-8, rtol=0.)
    u, sigma, v = np.linalg.svd(c.T @ s @ loc[p, cols])
    if np.max(abs(sigma - 1.)) > 1e-7:
        raise ValueError('incompatible occupied spaces')
    return c @ u @ v, float(sigma.min())


def parent(case, gpu, model, align=None, somo='paper'):
    basis = json.loads((DATA / 'mp2_f12_orca7.json').read_text())['basis']['D']
    mol = gto.M(atom=case['atom'], spin=case['spin'], basis=basis, verbose=0)
    unrestricted = case['reference'] == 'uhf'
    mf = (scf.UHF if unrestricted else scf.ROHF if mol.spin else scf.RHF)(mol)
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    kwargs = {} if case['selection'] == 'preset' else dict(FULL)
    if case['selection'] == 'cut':
        kwargs.update(T_CUT_PNO=1e-6, T_CUT_PNO_MP2=1e-7)
    if model == 'nev_doublet':
        if mol.spin != 1 or case['selection'] == 'preset':
            raise ValueError('choose an explicit-cut doublet for nev_doublet')
        scale = float(case.get('singles', '1e-8')) / 1e-6
        kwargs.update(cc_convention=model, cc_singles_scale=scale, nev_somo=somo)
    if unrestricted:
        kwargs.update(reference='qro', qro_fock='spin_blocks')
    sigma = []
    if align:
        nc = count_frozen_core(mol) if case['frozen'] else 0
        na, nb = mol.nelec
        c = qro(mf, qro_fock='spin_blocks')[0] if unrestricted else mf.mo_coeff
        parts = []
        for cols in (slice(nc, nb), slice(nb, na)):
            if cols.start < cols.stop:
                v, overlap = project(mf, align, c[:, cols], cols)
                parts.append(v)
                sigma.append(overlap)
        kwargs['c_lmo'] = np.hstack(parts)
    cls = CPUUDLPNO
    if gpu:
        from electrolites.dlpno.uhf import UDLPNO as cls
    s = cls(mf, pno='tight', triples='t0' if case.get('triples') else None,
            auxbasis=AUX, frozen_core=case['frozen'], E_CONVERGENCE=1e-10,
            R_CONVERGENCE=1e-9, MAXITER=150, **kwargs)
    s.kernel()
    return s, sigma


def calculate(s, kind, xf, gpu):
    f = UDLPNOCCSDF12(s, CABS, gamma=.9, approximation=kind, xf_occupied=xf).run()
    if (f.xp is not np) != gpu:
        raise RuntimeError('unexpected F12 contraction backend')
    terms = {k: float(getattr(f, 'e_' + k)) for k in (
        'ref', 't', '2v', 'b', 'xf', 'singles', 'doubles', 'coupling', 'f12',
        'cabs', 'cabs_full', 'obs', 'tot')}
    return dict(terms, ccsd=float(f.e_dlpno), pairs=len(f.pairs), fock_error=float(f.fock_error),
                singles_ranks=[int(s.Xpno[s.pl.ij[i, i]].shape[1]) for i in range(s.n)],
                ranks={f'{i},{j}': int(row['npno']) for (i, j), row in f.domains.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cases', nargs='*', default=['h5_rohf', 'nh2_rohf', 'ch2_uhf'])
    ap.add_argument('--kind', choices=['C', 'D', 'both'], default='D',
                    help='both selects all archived variants of each case')
    ap.add_argument('--model', choices=['default', 'nev_doublet'], default='default')
    ap.add_argument('--somo', choices=['paper', 'removal'], default='paper',
                    help='artificial SOMO diagonal of the nev_doublet parent')
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--native-dir', type=Path, help='fresh ORCA folders or existing controls')
    ap.add_argument('--orca', type=Path, help='absolute executable path, requires --native-dir')
    ap.add_argument('--align', action='store_true', help='use .loc frames from --native-dir')
    ap.add_argument('--native-only', action='store_true')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if (args.orca or args.align) and args.native_dir is None:
        ap.error('--orca and --align require --native-dir')
    if args.orca and not args.orca.is_absolute():
        ap.error('give the absolute path to ORCA')
    if args.somo != 'paper' and args.model != 'nev_doublet':
        ap.error('--somo requires --model nev_doublet')
    archive = json.loads((DATA / 'udlpno_f12_orca7.json').read_text())
    for name in args.cases:
        if name not in archive:
            ap.error(f'unknown case {name}, choose from {", ".join(archive)}')
        if (not args.native_dir and args.kind != 'both'
                and args.kind not in archive[name]['native']):
            ap.error(f'no archived {args.kind} result for {name}, use --native-dir with --orca')
    results = {}
    for name in args.cases:
        case = archive[name]
        solver = None
        for mode in (case['native'] if args.kind == 'both' else [args.kind]):
            path = args.native_dir / f'{name}_{mode}' if args.native_dir else None
            ref = (native(path, case, mode, args.orca, args.align) if path else case['native'][mode])
            row = results[f'{name}_{mode}'] = dict(orca=ref)
            if args.native_only:
                print(name, mode, ref, flush=True)
                continue
            if args.align and ref['status'] != 'ok':
                raise RuntimeError(f'no successful native reference for alignment in {path}')
            if solver is None or args.align:
                solver, sigma = parent(case, args.gpu, args.model, path if args.align else None,
                                       somo=args.somo)
            row['overlap'] = sigma
            for xf in (('active', 'all') if solver.ncore else ('active',)):
                actual = row[xf] = calculate(solver, mode, xf, args.gpu)
                if ref['status'] == 'ok':
                    delta = {k: round((actual[k]-ref[k])*1e6, 6)
                             for k in ('ref', 'ccsd', 't', 'f12', 'cabs', 'tot')}
                    print(name, mode, xf, 'delta (microEh)', delta, flush=True)
                else:
                    print(name, mode, xf, ref['status'], 'local F12', actual['f12'], flush=True)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
