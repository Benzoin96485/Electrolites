"""DLPNO-CCSD(T) single points for the spin-crossing workflow's ``refine``
step (SI8), as its ``refine_command``:

    'refine': 'command',
    'refine_command': 'env PYTHONPATH=/path/to/dlpno-gpu/checkout '
                      'python {isc}/refine_dlpno.py {input} {output}',
    'refine_options': {'pno': 'tight', 'triples': 't0'}

The DLPNO code (``electrolites.dlpno``, ``mf.DLPNO_CCSD_T``) lives on the
``dlpno-gpu`` branch; this script imports nothing of ``electrolites.isc``,
so it runs from that checkout, in its own process and on its own GPU
memory.  ``{isc}`` is this file's directory, filled in by the workflow.
When the PNO integrals do not fit on the GPU (Mn(CO)5Br/def2-TZVP, Tight:
21 GB of Qma + Qab), put ``DLPNO_OFFLOAD=1`` in the command's ``env``.

Input JSON (``Workflow._refine_command``): symbols, coords_bohr, charge,
spin (2S), basis, ecp, options.  Options: ``pno`` ('loose' / 'normal' /
'tight' / 'very_tight', default 'tight'), ``triples`` ('t0' / 't1' / None,
default 't0', the semicanonical (T0) of ORCA's DLPNO-CCSD(T); 't1', the
iterative (T), needs far more GPU memory), ``reference`` ('rohf', default,
or 'uhf': the quasi-restricted orbitals of the lowest UHF that
``uhf_ref.lowest_uhf`` finds, ORCA's default for open shells),
``auxbasis`` (correlation fitting basis, the DLPNO default if absent),
``scf_auxbasis`` (the density-fitted SCF's, PySCF's default if absent),
``frozen_core`` (default True), ``conv_tol``, and any DLPNO threshold by
name (``T_CUT_PNO``, ...).  Output JSON:
``energy`` (Eh), ``e_scf``, ``components`` (DLPNO's ``.e``), ``seconds``.

    python refine_dlpno.py IN.json OUT.json
"""
import json
import sys
import time


def main(inp_path, out_path):
    with open(inp_path) as f:
        inp = json.load(f)
    opts = dict(inp.get('options') or {})
    import electrolites
    electrolites.patch_all()
    electrolites.enable('dlpno')
    from pyscf import gto
    import gpu4pyscf.scf

    kw = dict(atom=list(zip(inp['symbols'], inp['coords_bohr'])), unit='Bohr',
              basis=inp['basis'], charge=inp['charge'], spin=inp['spin'], verbose=0)
    if inp.get('ecp'):
        kw['ecp'] = inp['ecp']
    mol = gto.M(**kw)
    t0 = time.time()
    reference = opts.pop('reference', 'rohf').lower()
    scf_aux = opts.pop('scf_auxbasis', None)
    conv_tol = opts.pop('conv_tol', 1e-10)
    if mol.spin and reference == 'uhf':
        from electrolites.dlpno import uhf_ref
        mf = uhf_ref.lowest_uhf(mol)
    else:
        cls = gpu4pyscf.scf.ROHF if mol.spin else gpu4pyscf.scf.RHF
        mf = cls(mol).density_fit(auxbasis=scf_aux)
        mf.conv_tol = conv_tol
        mf.max_cycle = 200
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
    if not mf.converged:
        raise RuntimeError('the SCF reference did not converge')
    t1 = time.time()
    pno = opts.pop('pno', 'tight')
    triples = opts.pop('triples', 't0')
    dl = mf.DLPNO_CCSD_T(pno=pno, triples=triples, **opts)
    e = dl.kernel()
    out = dict(energy=float(e), e_scf=float(mf.e_tot),
               components={k: float(v) for k, v in dl.e.items()
                           if isinstance(v, (int, float))},
               pno=pno, triples=triples, reference=reference,
               seconds_scf=t1 - t0, seconds=time.time() - t0)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
