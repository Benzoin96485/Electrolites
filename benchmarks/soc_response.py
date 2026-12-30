"""Compare SOC operators, solvated states and weak triplet lines with ORCA 7.0.0."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist

from electrolites import qdpt, soc_response, soc_td

PATH = Path(__file__).with_name('data')/'soc_response_orca7.json'
#: Charge on Br in the ORCA effective-charge run, see docs/M3_SOC_RESPONSE.md
ZEFF_BR = 30.1
CM = nist.HARTREE2WAVENUMBER


def molecule(deck, basis='def2-svp'):
    return gto.M(atom=deck.split('xyz 0 1')[1].split('*')[0], basis=basis, verbose=0)


def reference(name, deck):
    """Converge the reference and return the constructor of the response object."""
    _, method, kind, tag = name.split('-')
    mol = molecule(deck)
    mf = scf.RHF(mol)
    if method == 'pbe0':
        mf = dft.RKS(mol, xc='pbe0')
        mf.grids.atom_grid, mf.grids.prune = (150, 974), None
    if tag.startswith('cpcm'):
        mf = mf.PCM()
        # Radii in Angstrom and dielectric constants from the ORCA output.
        radii = np.zeros(120)
        radii[[1, 8, 35]] = np.array([1.32, 1.824, 2.22])/nist.BOHR
        mf.with_solvent.set(eps=80.151, lebedev_order=29, radii_table=radii,
                            surface_discretization_method='ISWIG')
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=150)
    return mf


def channels(mf, tda, tag, nroots=4, skip=None):
    """Both spin channels. skip leaves out the singlet that the ORCA run missed."""
    if skip:
        singlets, triplets = channels(mf, tda, tag, nroots+1)
        keep = [i for i in range(nroots+1) if i != skip-1]
        for td, rows in ((singlets, keep), (triplets, range(nroots))):
            td.nstates, td.e, td.converged = nroots, td.e[list(rows)], np.ones(nroots, bool)
            td.xy = [td.xy[i] for i in rows]
        return singlets, triplets
    if not tag.startswith('cpcm'):
        return soc_td._solve_channels(mf, nroots, tda, 'dense', 1e-8, 200, None)[0]
    out = []
    for singlet in (True, False):
        td = mf.TDHF(equilibrium_solvation=tag == 'cpcmTrue')
        if tag == 'cpcmFalse':
            td.with_solvent.eps = 1.3328**2
            td.with_solvent.build()
        td.singlet, td.nstates = singlet, nroots
        o = mf.mol.nelectron//2
        soc_td._dense(td, o, mf.mol.nao-o, tda, nroots, np, 1e-8, use_action=True)
        out.append(td)
    return out


def components(out):
    """Cartesian magnitudes in the normalization of ORCA's reduced tables, cm^-1."""
    ns = nt = 4
    ts = out.soc[ns+1:, :ns+1].reshape(nt, 3, ns+1)
    plus, zero, minus = ts.transpose(1, 0, 2)
    st = np.stack([(plus-minus)/np.sqrt(2.), (plus+minus)/np.sqrt(2.), zero], axis=2)
    tt = np.einsum('iajb,cba->ijc', out.soc[ns+1:, ns+1:].reshape(nt, 3, nt, 3),
                   qdpt._spin(1))/np.sqrt(2.)
    return abs(st.reshape(-1, 3))*CM, abs(tt[np.triu_indices(nt)])*CM


def compare(out, ref):
    st, tt = components(out)
    f = np.array(ref['strengths'])
    trip = out.weights[5:, 1:].sum(axis=0) > .5
    err = abs(out.oscillator_strengths-f)
    return dict(energy=float(abs(out.spin_free[[1, 2, 3, 4, 5, 8, 11, 14]]-ref['energies']).max()),
                st=float(abs(st-abs(np.array(ref['st_cm']))).max()),
                tt=float(abs(tt-abs(np.array(ref['tt_cm']))).max()),
                levels=float(abs(out.levels_cm-ref['levels_cm']).max()),
                strength_triplet=float(err[trip].max()), strength_all=float(err.max()))


def evaluate(names, data):
    built = {}
    for name in names:
        ref = data[name]
        mol, method, kind, tag = name.split('-')
        key = mol, method, kind, tag if tag.startswith('cpcm') else ''
        if key not in built:
            mf = reference(name, ref['input'])
            built[key] = channels(mf, kind == 'tda', tag, skip=ref.get('skipped_singlet'))
        td = built[key]
        method = 'exact' if tag.startswith('cpcm') else tag
        opt = {}
        if tag == 'rijk':
            opt['auxbasis'] = 'def2-universal-jkfit'
        if tag == 'zeff':
            # Fixed numerical controls for these benchmarks. The Br charge
            # was inferred from this same output and is not a prediction.
            opt['zeff'] = {'H': 1., 'C': 3.6, 'S': 13.6, 'O': 5.6}
            if mol == 'hobr':
                opt['zeff']['Br'] = ref['zeff_br']
        row = compare(soc_response.mix(*td, coupling='projected', method=method, **opt), ref)
        print(name, ' '.join(f'{k}={v:.2e}' for k, v in row.items()), flush=True)
        if kind == 'rpa':
            pair = [sum(ref['strengths'][3*i:3*i+3]) for i in (0, 1)]
            mix = [soc_response.mix(*td, coupling=c).oscillator_strengths for c in ('projected', 'response')]
            mix = [[float(m[3*i:3*i+3].sum()) for i in (0, 1)] for m in mix]
            q = soc_response.moments(td[1], [1, 2], max_admixture=1.)
            print('  T1, T2 strengths: ORCA', pair, 'projected', mix[0], 'response SI', mix[1])
            print('  quadratic response: length', q.strengths().sum(axis=1),
                  'velocity', q.strengths('velocity').sum(axis=1))


def gauges(basis_sets):
    """Length and velocity lifetimes of HOBr for one-electron and mean-field SOC."""
    data = json.loads(PATH.read_text())
    for basis in basis_sets:
        mol = molecule(data['hobr-hf-tda-zeff']['input'], basis)
        mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-7, max_cycle=100)
        td = mf.TDHF().set(singlet=False, nstates=2, conv_tol=1e-8, lindep=1e-16, max_cycle=300)
        td.kernel()
        if not np.all(td.converged):
            raise RuntimeError('response did not converge')
        for method in ('1e', 'exact'):
            r = soc_response.moments(td, method=method)
            print(basis, method, r.lifetimes(), r.lifetimes('velocity'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    parser.add_argument('--extract', type=Path, help='directory with one ORCA folder per case')
    parser.add_argument('--gauges', nargs='+', help='basis sets for the length and velocity test')
    args = parser.parse_args()
    if args.extract:
        from .extract_soc_td import extract
        rows = {p.parent.name: extract(p) for p in sorted(args.extract.glob('*/calc.out'))}
        for row_name, row in rows.items():
            if row_name.startswith('hobr') and row_name.endswith('zeff'):
                row['zeff_br'] = ZEFF_BR
            if row_name == 'hobr-hf-rpa-exact':
                # A run with eight roots finds a singlet at 0.353964 Eh here.
                row['skipped_singlet'] = 4
        PATH.write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    elif args.gauges:
        gauges(args.gauges)
    else:
        table = json.loads(PATH.read_text())
        evaluate(args.names or list(table), table)
