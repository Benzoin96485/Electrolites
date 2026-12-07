"""The symbolic reduction (``electrolites.mrpt2_sym``) against the
brute-force blocks of ``electrolites.mrpt2_ref``: overlap, CASPT2 and
Dyall H0 blocks (including CASPT2's inter-class couplings; Dyall also
with the 4-E terms folded, ``fold_g4``) and the right-hand side, class
by class, on CASCI references (closed and open shell) with three core,
four active and two virtual orbitals.

    python tests/test_mrpt2_sym.py
"""
import itertools
import time

import numpy as np
from pyscf import gto, scf, mcscf

from electrolites import mrpt2_ref as R
from electrolites import mrpt2_sym as M

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


# The excitation operators of each class, as in mrpt2_ref.class_operators
# (D in two halves).  Free indices: names + space.
c_, a_, v_ = 'c', 'a', 'v'


def ix(name, sp):
    return (name, sp)


def pattern(cls, tag):
    t, u, v = ix('t' + tag, a_), ix('u' + tag, a_), ix('v' + tag, a_)
    i, j = ix('i' + tag, c_), ix('j' + tag, c_)
    a, b = ix('a' + tag, v_), ix('b' + tag, v_)
    return {
        'A': ([M.E(t, i), M.E(u, v)], [t, u, v, i]),
        'B': ([M.E(t, i), M.E(u, j)], [t, u, i, j]),
        'C': ([M.E(a, t), M.E(u, v)], [a, t, u, v]),
        'D1': ([M.E(a, i), M.E(t, u)], [a, i, t, u]),
        'D2': ([M.E(t, i), M.E(a, u)], [t, i, a, u]),
        'E': ([M.E(t, i), M.E(a, j)], [t, i, a, j]),
        'F': ([M.E(a, t), M.E(b, u)], [a, t, b, u]),
        'G': ([M.E(a, i), M.E(b, t)], [a, i, b, t]),
        'H': ([M.E(a, i), M.E(b, j)], [a, i, b, j]),
    }[cls]


def rows(cls, nc, na):
    """Free-index values (subspace-relative) of the brute-force functions
    of a class, in the order of mrpt2_ref.class_operators; D split."""
    ops = R.class_operators(nc, na, NV)[cls[0]]
    off = {'c': 0, 'a': nc, 'v': nc + na}
    _, free = pattern(cls, '')
    out = []
    sel = []
    for k, ((p1, q1), (p2, q2)) in enumerate(ops):
        if cls == 'D1' and k % 2 == 1 or cls == 'D2' and k % 2 == 0:
            continue
        names = {}
        pat, _ = pattern(cls, '')
        for (pp, qq), op in zip(((p1, q1), (p2, q2)), pat):
            names[op[1]] = pp
            names[op[2]] = qq
        out.append(tuple(names[x] - off[x[1]] for x in free))
        sel.append(k)
    return out, np.array(sel)


def symbolic_block(kind, P, Q, data, e0):
    bra, fb = pattern(P, 'b')
    ket, fk = pattern(Q, 'k')
    if kind == 'S':
        terms = M.matrix_element(bra, [], ket)
    elif kind == 'F':
        terms = []
        for fac, ops in M.fock_pieces():
            terms += M.matrix_element(bra, ops, ket, factors=fac)
        terms += M.matrix_element(bra, [], ket, coef=-e0)
    elif kind in ('D', 'Dfold'):
        terms = []
        for sp in 'cv':
            p, q = M.dummy(sp), M.dummy(sp)
            terms += M.matrix_element(bra, [M.E(p, q)], ket,
                                      factors=[('f', (p, q))])
        if kind == 'D':
            terms += M.matrix_element(bra, [('H',)], ket)
        else:       # 4-E ERI terms folded into <E E Y>, <E E Z>
            terms += M.dyall_terms(P, Q)
        terms += M.matrix_element(bra, [], ket, coef=-e0)
    terms = M.simplify(terms)
    return M.evaluate(terms, fb + fk, data), len(terms)


def symbolic_rhs(P, data):
    bra, fb = pattern(P, 'b')
    terms = []
    for c, fac, ops in M.hamiltonian_pieces():
        terms += M.matrix_element(bra, ops, [], coef=c, factors=fac)
    terms = M.simplify(terms)
    return M.evaluate(terms, fb, data), len(terms)


CH4 = """C 0.02 -0.01 0.03
H 0.63 0.62 0.64
H -0.66 -0.61 0.60
H -0.62 0.65 -0.63
H 0.60 -0.64 -0.69"""
NV = 2
SUB = ('A', 'B', 'C', 'D1', 'D2', 'E', 'F', 'G', 'H')

for label, spin, nelecas in (('CH4 CASCI(4,4) singlet', 0, (2, 2)),
                             ('CH4 CASCI(4,4) triplet', 2, (3, 1))):
    print(label)
    mol = gto.M(atom=CH4, basis='sto-3g', spin=spin, verbose=0)
    mf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 4, nelecas)
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    nc, na = mc.ncore, mc.ncas
    assert mol.nao - nc - na == NV
    ref = R.Reference(mol, mc.mo_coeff, mc.ci, nc, na, nelecas)
    # Dyall's active h: core-dressed one-electron integrals
    g = ref.eri
    heff = ref.h1 + 2 * np.einsum('pqii->pq', g[:, :, :nc, :nc]) \
        - np.einsum('piiq->pq', g[:, :nc, :nc, :])
    s = slice(nc, nc + na)
    data = M.ActiveData(nc, na, NV, mc.ci, nelecas, ref.fock, heff[s, s],
                        ref.eri, h1=ref.h1)
    t0 = time.time()
    Sb, Bf, Vb = ref.build('caspt2')
    _, Bd, _ = ref.build('dyall')
    e0d = 2 * np.trace(ref.fock[:nc, :nc]) + data.eH
    print(f'  (brute force {time.time() - t0:.1f} s)')

    def brute(blocks, P, Q):
        rp, sp_ = rows(P, nc, na)
        rq, sq = rows(Q, nc, na)
        if isinstance(blocks, dict) and (P[0], Q[0]) in blocks:
            m = blocks[P[0], Q[0]]
        else:
            m = blocks[P[0]]
        return m[np.ix_(sp_, sq)], rp, rq

    for kind, blocks, e0 in (('S', Sb, 0.), ('F', Bf, ref.e0_fock),
                             ('D', Bd, e0d), ('Dfold', Bd, e0d)):
        worst = 0.
        nterm = 0
        t0 = time.time()
        pairs = [(P, P) for P in SUB] if kind == 'S' else \
            list(itertools.product(SUB, SUB))
        for P, Q in pairs:
            if kind in ('D', 'Dfold') and P[0] != Q[0]:
                continue
            ref_m, rp, rq = brute(blocks, P, Q)
            sym, nt = symbolic_block(kind, P, Q, data, e0)
            nterm += nt
            got = np.array([[sym[p + q] for q in rq] for p in rp])
            err = abs(got - ref_m).max() if got.size else 0.
            worst = max(worst, err)
            if err > 1e-10:
                print(f'     {kind} {P}-{Q}: max err {err:.2e}')
        name = {'S': 'overlap', 'F': 'CASPT2 H0 (incl. couplings)',
                'D': 'Dyall H0',
                'Dfold': 'Dyall H0, 4-E terms folded'}[kind]
        report(f'{name}, all blocks', worst < 1e-10,
               f'{worst:.1e}  ({nterm} terms, {time.time() - t0:.1f} s)')
    worst = 0.
    for P in SUB:
        rp, sp_ = rows(P, nc, na)
        sym, _ = symbolic_rhs(P, data)
        got = np.array([sym[p] for p in rp])
        err = abs(got - Vb[P[0]][sp_]).max()
        worst = max(worst, err)
        if err > 1e-10:
            print(f'     V {P}: max err {err:.2e}')
    report('right-hand side <P|H|0>', worst < 1e-10, f'{worst:.1e}')

print(f'\n{len(fails)} failure(s)' + (': ' + ', '.join(fails) if fails else ''))
raise SystemExit(1 if fails else 0)
