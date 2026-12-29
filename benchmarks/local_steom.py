"""RHF water local STEOM and back-transformed EE comparisons.

By default, recompute the host series and compare with the compact archive.
Use --orca to run independent ORCA controls in a new --scratch subdirectory,
or --collect to parse previous run directories. See docs/M3_LOCAL_STEOM.md.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pyscf
from pyscf import cc, gto, scf
from pyscf.cc import dfccsd, eom_rccsd
from scipy.linalg import eig

from electrolites import bt_eom as bt, local_eom as le, local_steom as local, steom
from electrolites.dlpno.reference_cpu import CPUDLPNO

ATOM = """O 0 0 0
H .015 -.757 .587
H 0 .757 .587"""
AUX = 'def2-svp-ri'
DATA = Path(__file__).parent / 'data' / 'local_steom_orca7.json'


def values(x):
    return np.asarray(x).round(10).tolist()


def _diff(a, b):
    return float(np.max(abs(np.asarray(a)-b)))


def _steom(ref, n=4, **options):
    m = local.prepare(ref, n, conv_tol=1e-9, **options)
    s, t = m.solve(n), m.solve(n, triplet=True)
    out = dict(S=values(s.energies), T=values(t.energies),
               active_S=values(s.active_character), f=values(m.simple_strengths(s)),
               f_dressed=values(m.properties(s).oscillator),
               IH=values(m.solve(n, method='ih-fsmr').energies))
    for k, h, c in (('IP', m.ip, m.singles.ip), ('EA', m.ea, m.singles.ea)):
        out[k] = values(c.energies)
        out[k+'_weights'] = values(c.singles_weight)
        out[k+'_used'] = c.used.tolist()
        out[k+'_sizes'] = [s.size for s in h.steps]
        out[k+'_residuals'] = [float(f'{max(s.full_residual):.5g}') for s in h.steps]
    return out


def _cases():
    variants = ('2', '3', '4', '4auto', '4strict', '4sep', '4blk', '4blkauto',
                '4zero', '4zeroauto', '4less', '4lessblk', '4fit', '4fitblk', '4nodbf', '4drop')
    return [k+v for k in ('DL', 'BT') for v in variants] + [
        'BT4exp', 'EE4', 'EE4sep', 'EE4all', 'EX4', 'EX4all', 'RI4', 'RI4all', 'SW4', 'SW4all',
        'EX4mom', 'EX4momall', 'RI4mom', 'RI4momall', 'EE4mom', 'EE4momall']


def _input(label):
    kind, n, tag = label[:2], label[2], label[3:]
    method = dict(DL='STEOM-DLPNO-CCSD', BT='bt-PNO-STEOM-CCSD',
                  EE='bt-PNO-EOM-CCSD', SW='bt-PNO-EOM-CCSD',
                  EX='EOM-CCSD', RI='EOM-CCSD')[kind]
    core = ' NoFrozenCore' if tag.endswith('all') else ''
    tol = '1e-10' if tag.startswith('blk') else '1e-8'
    opts = [f'NRoots {n}', f'DTol {tol}']
    if kind in ('DL', 'BT'):
        cut = '0.005' if tag in ('', 'blk', 'zero', 'exp') else '0.001'
        vcut = '0.005' if tag.startswith('less') else cut
        wise = 'false' if 'blk' in tag or tag == 'strict' else 'true'
        opts.extend([f'OThresh {cut}', f'VThresh {vcut}'])
        opts.extend(['DoCISNat false', 'NActIP 3', 'NActEA 2'] if tag == 'exp'
                    else ['DoCISNat true'])
        if tag.startswith('fit'):
            opts.append('EASThrs 0')
        elif tag == 'nodbf':
            opts.append('DoDbFilter false')
        elif tag == 'drop':
            opts.append('EASThrs 95')
        opts.extend([f'DoRootWise {wise}', 'DoSimpleDens true'])
    opts.append('DoTriplet true')
    if tag.startswith('mom'):
        opts.extend(['DoLeft true', 'DoTDM true'])
    if kind in ('RI', 'SW'):
        opts.append('TrafoType trafo_ri')
    if kind == 'SW':
        opts.extend(['DoCOSXEOM false', 'DoAOX3e false'])
    if kind not in ('EX', 'RI'):
        pno = '0' if tag.startswith('zero') else '1e-12'
        opts.append('TCutPNO '+('1e-6' if tag == 'sep' else pno))
        opts.extend('TCut'+k+' 1e-12' for k in ('Pairs', 'MKN', 'DO', 'CPAO', 'CMO'))
        opts.extend(['TCutPNOSingles '+pno, 'DLPNOLINEAR true', 'NEWDOMAINS true'])
    block = '\n  '.join(opts)
    return f"""! RHF {method} def2-SVP def2-SVP/C NoAutoStart VeryTightSCF NoSym NoRI{core}
%maxcore 4800
%mdci
  {block}
end
* xyz 0 1
{ATOM}
*
"""


def _extract(label, root):
    case = root / label
    if _input(label).split() != (case / 'test.inp').read_text().split():
        raise ValueError(f'{case} input differs from the requested controls')
    text = (case / 'test.out').read_text()
    if (label.startswith('RI4mom') and 'Program Version 7.0.0' in text
            and 'CCSD with RI integrals and AO-basis K(C) not yet implemented' in text
            and 'ORCA finished by error termination' in text):
        return dict(status='RI with AO-basis K(C) unavailable')
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError(f'{case} did not complete with ORCA 7.0.0')
    n, steom_run = int(label[2]), label[:2] in ('BT', 'DL')

    def numbers(pattern, data=text):
        return [float(x) for x in re.findall(pattern, data)]

    energies = r'IROOT=\s+\d+:\s+([-\d.]+) au'
    out = dict(KR=re.findall(r'K\(R\) Formation\s+\.\.\. (\w+)', text),
               e_corr=numbers(r'E\(CORR\)(?:\(corrected\))?\s+\.\.\.\s+([-\d.]+)')[0])
    if steom_run:
        for spin, sector in (('0', 'S'), ('2', 'T')):
            out[sector] = numbers(energies+r'.*<S\*\*2> =\s+'+spin+r'\.')
        out['active_S'] = numbers(r'Percentage Active Character\s+([\d.]+)')[:n]
        for sec in ('IP', 'EA'):
            data = text.split(f'Final no active {sec} roots:')[0].split('EOM-CCSD RESULTS (RHS)')[-1]
            out[sec] = numbers(energies, data)
            out[sec+'_pct'] = numbers(r'Percentage singles character=\s+([\d.]+)', data)
            if not out[sec] or len(out[sec]) != len(out[sec+'_pct']):
                raise ValueError(f'missing {sec} in {case}')
        out['fake'] = sorted({int(x) for x in numbers(r'Faking convergence for IROOT =\s+(\d+)')})
        out['excluded'] = 'excluding from the STEOM transformation' in text
    else:
        out['S'] = numbers(energies)[:n]
    if (label.startswith('EE4mom') and len(out['S']) == n
            and 'ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC' not in text):
        out['status'] = 'normal termination without length spectrum'
        return out
    table = text.split('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')[-1]
    table = table.split('ABSORPTION SPECTRUM VIA TRANSITION VELOCITY')[0]
    out['f'] = numbers(r'0-1A\s+->\s+\d+-1A\s+\S+\s+\S+\s+\S+\s+([-\d.]+)', table)
    if len(out['S']) != n or len(out['f']) != n or (steom_run and len(out['T']) != n):
        raise ValueError(f'incomplete spectrum in {case}')
    return out


def _external(binary, scratch):
    folder = Path(tempfile.mkdtemp(prefix='local-steom-', dir=scratch))
    print('ORCA work directory', folder, flush=True)
    for label in _cases():
        print(label, flush=True)
        case = folder / label
        case.mkdir()
        (case / 'test.inp').write_text(_input(label))
        with (case / 'test.out').open('w') as log:
            subprocess.run([str(binary.resolve()), 'test.inp'], cwd=case, stdout=log,
                           stderr=subprocess.STDOUT, check=not label.startswith('RI4mom'))
        _extract(label, folder)
    return [folder]


def collect(folders):
    out = {}
    for label in _cases():
        path = [p for p in folders if (p / label / 'test.out').is_file()
                and _input(label).split() == (p / label / 'test.inp').read_text().split()]
        if len(path) != 1:
            raise ValueError(f'expected exactly one matching ORCA case for {label}')
        out[label] = _extract(label, path[0])
    return out


def _dense(ccsd):
    p = le.Problem(ccsd, 'EA')
    x = p.matrix(le.full_space(ccsd, 'EA'))
    e, a = eig(x)
    o, v = ccsd.t1.shape
    out = {}
    order = np.argsort(e.real)
    for k, idx in enumerate(order):
        if .72 < e[idx].real < .83 and abs(e[idx].imag) < 1e-10:
            u = a[:, idx].real
            w = steom._weights(u[None, :v], u[v:].reshape(1, o, v, v), 'EA')[0]
            out[str(k+1)] = values([e[idx].real, w, abs(u[3]), np.linalg.norm(x @ u-e[idx]*u)])
    # Two nearby satellites both draw intensity from the fourth particle
    # direction. Vary only the selected fourth EA eigenvector in S.
    alternatives = {}
    for key in (key for key in out if out[key][2] > .5):
        pick = [0, 1, 9, int(key)-1]
        for threshold in (0., .8):
            model = local.prepare(ccsd, 4, cutoff=0., average='both', min_singles=threshold,
                                  exclusion='omit', charged_solver='dense',
                                  charged_indices={'EA': pick}, conv_tol=1e-9)
            if _diff(model.singles.ea.energies, e[order[pick]].real) > 1e-8:
                raise RuntimeError('selected EA roots differ from dense reference')
            alternatives[key+('_omit' if threshold else '_keep')] = dict(
                S=values(model.solve(4).energies),
                T=values(model.solve(4, triplet=True).energies))
    return out, alternatives


def _reconstruct(mf, core, cut):
    c = mf.mo_coeff[:, int(core):5]
    loc = c @ le.boys(mf.mol, c)
    d = CPUDLPNO(mf, c_lmo=loc, frozen_core=core, triples=None, auxbasis=AUX,
                  ORCA_COMPAT=True, T_CUT_PNO=cut, T_CUT_DO=0., T_CUT_MKN=0.,
                  T_CUT_DO_IJ=0., T_CUT_DO_UV=0., T_CUT_DO_PRE=0., T_CUT_PAIRS=0.,
                  F_CUT=0., T_CUT_CLMO=0., T_CUT_CPAO=0.,
                  R_CONVERGENCE=1e-10, E_CONVERGENCE=1e-11)
    d.kernel()
    return le.back_transform(d)


def _ee(ref):
    x = bt.kernel(ref, 4, properties='fixed_t')
    t = bt.kernel(ref, 4, triplet=True)
    return dict(S=values(x.energies), T=values(t.energies),
                weights=values(x.singles_weight), f=values(x.absorption.f),
                z1=values(x.absorption.singles_residual),
                e_reference=values(ref.e_reference), e_corrected=values(ref.e_corrected))


def run_host():
    mol = gto.M(atom=ATOM, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    out = {}
    for core in (True, False):
        suffix = '' if core else 'all'
        c = dfccsd.DFCCSD(mf, frozen=int(core))
        c.with_df.auxbasis = AUX
        exact = cc.CCSD(mf, frozen=int(core))
        for label, model in (('RI', c), ('EX', exact)):
            model.run(conv_tol=1e-12, conv_tol_normt=1e-10)
            if not model.converged:
                raise RuntimeError('CCSD failed')
            eom = eom_rccsd.EOMEESinglet(model)
            eom.conv_tol = 1e-13
            e, _ = eom.kernel(4)
            if not np.all(eom.converged):
                raise RuntimeError('EE failed')
            out[label+suffix] = dict(S=values(e), e_corr=values(model.e_corr))
            if label == 'EX':
                # Isolate the transition-density convention from errors due
                # to fitting or the DLPNO reference. Use conventional T here.
                y = bt._kernel(model, model.e_tot, 4, False, True, 'auto', 1e-8, 100, 30)
                if _diff(e, y.energies) > 1e-7:
                    raise RuntimeError('conventional EE control failed')
                out[label+suffix]['f'] = values(y.absorption.f)
        full_ref = _reconstruct(mf, core, 0.)
        full = out['EE'+suffix] = _ee(full_ref)
        for name in ('t1', 't2'):
            err = _diff(getattr(full_ref.cc, name), getattr(c, name))
            if err > 1e-7:
                raise RuntimeError(f'full-space {name} limit failed, max error {err}')
        if _diff(full['S'], out['RI'+suffix]['S']) > 1e-7:
            raise RuntimeError('full-space EE limit failed')
        print('EE'+suffix, full['S'], full['f'], flush=True)
        if not core:
            break
        out['dense_EA'], out['alternative_EA'] = _dense(c)
        no = dict(average='both', othresh=.005, vthresh=.005)
        for n in (2, 3, 4):
            out['C'+str(n)] = _steom(c, n, cutoff=0., **no)
        out['explicit'] = _steom(c, cutoff=0., active=(3, 2))
        for label, opts in [('omit', dict(exclusion='omit')), ('project', {}),
                            ('keep', dict(min_singles=0.))]:
            out[label] = _steom(c, cutoff=0., average='both', **opts)
        if abs(out['omit']['EA'][3] - out['dense_EA']['12'][0]) > 1e-8:
            raise RuntimeError('followed satellite differs from full diagonalization')
        out['adapt'] = _steom(c, cutoff=1e-5, target=.005, add=3, **no)
        for cut in (1e-5, 1e-6, 1e-7, 0.):
            k = f'{cut:g}'
            if cut:
                ref = _reconstruct(mf, core, cut)
                out['EE'+k] = _ee(ref)
            else:
                ref = full_ref
            for prefix in ('DL', 'BT'):
                y = out[prefix+k] = _steom(ref, bt=prefix == 'BT', **no)
                if not cut and max(_diff(y[i], out['C4'][i]) for i in ('S', 'T', 'IH', 'f')) > 1e-7:
                    raise RuntimeError('full-space STEOM limit failed')
                print(prefix+k, y['IP_sizes'], y['EA_sizes'], y['S'], flush=True)
    return out


def _check(a, b, name):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError(f'record labels differ in {name}')
        for key in a:
            _check(a[key], b[key], name+'/'+key)
    elif isinstance(a, str) or (isinstance(a, list) and (not a or isinstance(a[0], str))):
        if a != b:
            raise ValueError(f'changed status in {name}')
    else:
        np.testing.assert_allclose(a, b, rtol=0., atol=2e-7, err_msg=name)


def report(host, external):
    print('Maximum deviations from ORCA 7.0.0 in Eh or oscillator units')
    for label, control in [('DL4', 'C4'), ('BT4', 'C4'), ('BT4exp', 'explicit'),
                           ('DL4auto', 'omit'), ('BT4auto', 'omit'), ('EE4', 'EE'),
                           ('EE4all', 'EEall'), ('RI4', 'EE'), ('RI4all', 'EEall'),
                           ('EX4mom', 'EX'), ('EX4momall', 'EXall')]:
        x, y = external[label], host[control]
        print(label, control, {k: _diff(x[k], y[k]) for k in ('S', 'T', 'f') if k in x})
    for label, control in [('DL4fit', '14_keep'), ('BT4strict', '14_omit'),
                           ('BT4auto', '12_omit')]:
        x, y = external[label], host['alternative_EA'][control]
        print(label, control, {k: _diff(x[k], y[k]) for k in ('S', 'T')})


def save(path, host, external):
    # Keep a single case on each line and leave program output in scratch.
    meta = dict(pyscf=pyscf.__version__, orca='7.0.0', atom=ATOM, basis='def2-svp', aux=AUX)

    def block(rows):
        return ',\n'.join(f'    "{k}": '+json.dumps(v, allow_nan=False) for k, v in rows.items())
    path.write_text('{\n  "meta": '+json.dumps(meta)+',\n  "host": {\n'+block(host)+
                    '\n  },\n  "external": {\n'+block(external)+'\n  }\n}\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--orca', type=Path)
    source.add_argument('--collect', nargs='+', type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out and not (args.orca or args.collect):
        parser.error('--out needs new ORCA data, use --orca or --collect')
    stored = json.loads(DATA.read_text()) if not args.out else None
    folders = _external(args.orca, args.scratch) if args.orca else args.collect
    external = collect(folders) if folders else stored['external']
    host = run_host()
    report(host, external)
    if args.out:
        save(args.out, host, external)
    else:
        _check(host, stored['host'], 'host')
        if folders:
            _check(external, stored['external'], 'external')


if __name__ == '__main__':
    main()
