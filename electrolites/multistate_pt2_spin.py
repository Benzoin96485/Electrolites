"""Contracted spin tensors after Hermitian multistate PT2 mixing."""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import block_diag

from electrolites import mrpt2_spin as spin
from electrolites import ms_caspt2_density as ms
from electrolites import qd_nevpt_density as qd
from electrolites._mrpt2_density import _check
from electrolites._mrpt2_interaction import _common, _states, _Table, _table
from electrolites.fic_mrci_transitions import Transition, _interaction
from electrolites.mrpt2_multistate import MSCASPT2, QDNEVPT2

__all__ = ['SpinTensors', 'spin_tensors', 'state_interaction']


@dataclass
class SpinTensors:
    """One-body spin blocks between mixed highest-weight states.

    labels are (spin, root within the spin sector). gram is the overlap
    of the unmixed first-order columns for the two quadratic orders.
    """
    mol: object
    mo_coeff: np.ndarray = field(repr=False)
    e_tot: np.ndarray
    labels: tuple
    order: str
    model: str
    gram: np.ndarray | None
    _numbers: tuple = field(repr=False)
    _data: _Table = field(repr=False)

    def transition(self, i, j):
        """<i|a^dagger a|j> with i,j indexing labels, including frozen pairs."""
        for index in (i, j):
            if (not isinstance(index, (int, np.integer)) or isinstance(index, bool)
                    or not 0 <= index < len(self.labels)):
                raise ValueError('invalid mixed-root index')
        return Transition(self._data.overlaps[i, j], self.labels[i][0], self.labels[j][0],
                          self._data.blocks[i, j].copy(), self.mo_coeff.copy(), self.mol)

    def state_interaction(self, somf_ao, *, shifts=None):
        """Add a real antisymmetric AO SOMF operator to the mixed PT2 energies."""
        states = _states(self.e_tot, self._numbers, self.model, self._data)
        out = _interaction(states, self.mo_coeff, self.mol, self.model, somf_ao, shifts)
        out.metadata.update(all_electron_vectors=False, contracted_spin_tensors=True,
                            diagonal=self.model, density_order=self.order,
                            multistate_roots=self.labels)
        return out


def _inputs(solvers, order, max_memory):
    first = solvers[0]
    for solver in solvers:
        if type(solver) is not type(first):
            raise ValueError('use a common multistate PT2 model across spin sectors')
        if isinstance(solver, MSCASPT2):
            if not solver.converged:
                raise ValueError('solve and converge MSCASPT2 first')
            roots, valid = ms._inputs(solver)
            if (solver.label, solver.zeta) != (first.label, first.zeta):
                raise ValueError('use a common multistate PT2 model across spin sectors')
        elif isinstance(solver, QDNEVPT2):
            roots, valid = qd._inputs(solver)
            if solver.contraction != first.contraction:
                raise ValueError('use a common QD contraction across spin sectors')
        else:
            raise TypeError('use Hermitian QDNEVPT2 or MSCASPT2 results')
        _check(solver, order, max_memory, roots, valid)
    if isinstance(first, QDNEVPT2):
        return first.contraction, 'qd-'+first.contraction+'-nevpt2', False
    return 'fic', first.label.lower(), bool(first.xms or first.zeta is not None)


def _rotate(d, u):
    return np.einsum('ik,ijabpq,jl->klabpq', u, d, u, optimize=True)


def _mixed(raw, zero, order, solvers, norms):
    """Orthonormalize within each spin sector and apply each SI matrix once."""
    blocks = raw.blocks
    metric = raw.overlaps
    gram = None
    v = block_diag(*(solver.si for solver in solvers))
    if order in ('expanded', 'full'):
        gram = metric-np.eye(len(metric))
        if not np.allclose(np.diag(gram), norms, atol=2.e-9, rtol=1.e-7):
            raise ArithmeticError('multistate first-order metric disagrees with amplitude norms')
        if order == 'expanded':
            corr = np.einsum('ik,kjabpq->ijabpq', gram, zero.blocks)
            blocks -= .5*(corr+corr.transpose(1, 0, 3, 2, 5, 4))
            metric = metric-gram
        else:
            off = 0
            for solver in solvers:
                sl = slice(off, off+len(solver.si))
                w, u = np.linalg.eigh(gram[sl, sl])
                if w.min() < -1.e-9:
                    raise ArithmeticError('indefinite multistate first-order metric')
                v[sl, sl] = ((u / np.sqrt(1.+w)) @ u.T) @ solver.si
                off = sl.stop
    out = _Table(v.T @ metric @ v, _rotate(blocks, v))
    if (not np.allclose(out.overlaps, np.eye(len(metric)), atol=1.e-8, rtol=0.)
            or not np.isfinite(out.blocks).all()):
        raise ArithmeticError('invalid multistate tensor normalization')
    return out, gram


def spin_tensors(solvers, *, order='full', max_memory=2000.):
    """Highest-weight one-body elements for one PT2 solution per spin.

    Supply a QDNEVPT2 or MSCASPT2 result, or an iterable of results
    for different spin sectors. Use the same model and Hamiltonian
    throughout. Supports 'reference', 'first', 'expanded' and 'full'.
    max_memory is an additional workspace estimate in MB.
    """
    if isinstance(solvers, (MSCASPT2, QDNEVPT2)):
        solvers = (solvers,)
    else:
        solvers = tuple(solvers)
    if not solvers:
        raise ValueError('at least one multistate PT2 solver is required')
    if any(isinstance(s, MSCASPT2) and s.msmr for s in solvers):
        from electrolites._msmr_spin import assemble
        return assemble(solvers, order, max_memory)
    kind, model, ensemble = _inputs(solvers, order, max_memory)
    pts = [p for solver in solvers for p in solver.pts]
    first = pts[0]
    # Allow extra copies for tensor mixing and quadratic subtraction.
    extra = 16*len(pts)**2*first.mo_coeff.shape[1]**2 * 8.e-6
    if extra >= max_memory:
        raise MemoryError('multistate spin tensor workspace exceeds max_memory')
    dims = spin._check(pts, order, kind, max_memory-extra, interaction=True,
                       ensemble_fock=ensemble)
    s = first.mol.intor_symmetric('int1e_ovlp')
    cols, labels, seen = [], [], set()
    for solver in solvers:
        group = []
        for i, p in enumerate(solver.pts):
            total_spin = spin._highest(p)
            if not i:
                if total_spin in seen:
                    raise ValueError('provide one multistate PT2 calculation per spin')
                seen.add(total_spin)
            labels.append((total_spin, i))
            group.append(spin._column(first, p, s, order, kind))
        flat = np.array([col.ci.ravel() for col in group])
        if not np.allclose(flat @ flat.T, np.eye(len(flat)), atol=1.e-9, rtol=0.):
            raise ValueError('expected orthonormal CAS roots')
        cols.extend(group)
    _common(pts, cols, dims, s)
    raw = _table(cols, dims, first.xp, order, raw=order in ('expanded', 'full'))
    zero = _table(cols, dims, first.xp, 'reference') if order == 'expanded' else None
    out, gram = _mixed(raw, zero, order, solvers, [c.norm for c in cols])
    numbers = tuple(tuple(k+dims['c'] for k in c.ne) for c in cols)
    return _result(first, solvers, labels, order, model, gram, numbers, out)


def _result(first, solvers, labels, order, model, gram, numbers, out):
    if not np.allclose(out.blocks, out.blocks.transpose(1, 0, 3, 2, 5, 4),
                       atol=1.e-7, rtol=0.):
        raise ArithmeticError('mixed spin blocks fail the adjoint check')
    for i, ne in enumerate(numbers):
        for k, count in enumerate(ne):
            traces = out.blocks[i, :, k, k].trace(axis1=1, axis2=2)
            if not np.allclose(traces, count*out.overlaps[i], atol=1.e-7, rtol=0.):
                raise ArithmeticError('mixed spin blocks fail the trace check')
    energies = np.concatenate([solver.e_tot for solver in solvers])
    return SpinTensors(first.mol, first.mo_coeff.copy(), energies, tuple(labels), order,
                       model, gram, numbers, out)


def state_interaction(solvers, somf_ao, *, order='full', shifts=None, max_memory=2000.):
    """Spin-orbit interaction and one-body fields from contracted Hermitian PT2 roots."""
    tensors = spin_tensors(solvers, order=order, max_memory=max_memory)
    return tensors.state_interaction(somf_ao, shifts=shifts)
