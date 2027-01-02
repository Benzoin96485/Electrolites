"""Multilinear programs with perturbed parts and transposes.

Coupled-cluster residuals are sums of products of tensors. A node stores
such a sum as a list of binary contractions. Its parts are

    ''          the value at the ground state
    'x', 'y'    first-order changes in two directions
    'xy'        the mixed second-order change
    'xyz'       the mixed third-order change, for a third direction 'z'

and follow from the product rule, evaluated on demand. Running the list
backwards gives the transpose of the first-order map. Cotangents have the
parts '' and 'x': the second is the change of the transposed map along x.
The same equations therefore serve for the residual, both Jacobian actions
and the higher derivatives. No differentiation step sizes enter.
"""
from math import prod

from ._population import array_module

_SPLIT = {'': (('', ''),), 'x': (('x', ''), ('', 'x')), 'y': (('y', ''), ('', 'y')),
          'xy': (('xy', ''), ('x', 'y'), ('y', 'x'), ('', 'xy')),
          'z': (('z', ''), ('', 'z')),
          'xz': (('xz', ''), ('x', 'z'), ('z', 'x'), ('', 'xz')),
          'yz': (('yz', ''), ('y', 'z'), ('z', 'y'), ('', 'yz')),
          'xyz': (('xyz', ''), ('xy', 'z'), ('xz', 'y'), ('yz', 'x'),
                  ('x', 'yz'), ('y', 'xz'), ('z', 'xy'), ('', 'xyz'))}


def contract(script, a, b):
    """Binary contraction as one (batched) matrix product."""
    args, out = script.split('->')
    x, y = args.split(',')
    both = [c for c in x if c in y]
    batch = [c for c in both if c in out]
    summed = [c for c in both if c not in out]
    left = [c for c in x if c not in y]
    right = [c for c in y if c not in x]
    size = dict(zip(x, a.shape)) | dict(zip(y, b.shape))

    def dims(letters):
        return [size[c] for c in letters]
    a = a.transpose([x.index(c) for c in batch+left+summed])
    b = b.transpose([y.index(c) for c in batch+summed+right])
    a = a.reshape(dims(batch)+[prod(dims(left)), prod(dims(summed))])
    b = b.reshape(dims(batch)+[prod(dims(summed)), prod(dims(right))])
    order = batch+left+right
    c = (a @ b).reshape(dims(order))
    return c.transpose([order.index(c) for c in out])


def _permute(script, a):
    x, out = script.split('->')
    return a.transpose([x.index(c) for c in out])


def _reverse(script):
    x, out = script.split('->')
    return f'{out}->{x}'


def accumulate(store, node, value, part=''):
    parts = store.setdefault(node, {})
    old = parts.get(part)
    parts[part] = value if old is None else old+value


def products(bar, parts):
    """(part of the result, part of the partner, cotangent) of a product."""
    return [(part, q, bar[p]) for part in parts for p, q in _SPLIT[part] if p in bar]


class Leaf:
    """Values assigned from outside. ``None`` is zero."""
    constant = False

    def __init__(self, **parts):
        self.parts = parts

    def get(self, part):
        return self.parts.get(part)


class Constant(Leaf):
    constant = True

    def __init__(self, value):
        self.parts = {'': value}


class Node:
    """sum_n c_n contraction_n. Terms are (c, script, A) or (c, script, A, B)."""
    constant = False

    def __init__(self, program, *terms):
        self.terms, self.parts = terms, {}
        program.append(self)

    def get(self, part):
        if part not in self.parts:
            self.parts[part] = self._evaluate(part)
        return self.parts[part]

    def _evaluate(self, part):
        out = None
        for c, script, *args in self.terms:
            if len(args) == 1:
                a = args[0].get(part)
                values = [] if a is None else [_permute(script, a)]
            else:
                values = []
                for p, q in _SPLIT[part]:
                    a = args[0].get(p)
                    b = None if a is None else args[1].get(q)
                    if b is not None:
                        values.append(contract(script, a, b))
            for v in values:
                if out is None:
                    out = c*v
                else:
                    out = out+c*v if out.dtype != v.dtype else _add(out, c, v)
        return out

    def push(self, bar, bars, parts=('',)):
        """Add the transposed map of ``bar`` to the arguments."""
        for c, script, *args in self.terms:
            if len(args) == 1:
                if not args[0].constant:
                    for p, v in bar.items():
                        accumulate(bars, args[0], c*_permute(_reverse(script), v), p)
                continue
            a, b = args
            xy, out = script.split('->')
            x, y = xy.split(',')
            for part, q, v in products(bar, parts):
                if not a.constant and b.get(q) is not None:
                    accumulate(bars, a, c*contract(f'{out},{y}->{x}', v, b.get(q)), part)
                if not b.constant and a.get(q) is not None:
                    accumulate(bars, b, c*contract(f'{out},{x}->{y}', v, a.get(q)), part)


def _add(out, c, v):
    out += c*v
    return out


class Program(list):
    """Nodes in the order of evaluation."""

    def clear_parts(self, *parts):
        for node in self:
            for p in parts or _SPLIT:
                node.parts.pop(p, None)

    def transpose(self, bars, parts=('',)):
        """Propagate {node: {part: cotangent}} back to the leaves."""
        for node in reversed(self):
            bar = bars.pop(node, None)
            if bar is not None:
                node.push(bar, bars, parts)
        return bars


def add_rows(target, rows, values):
    """target[rows] += values with repeated rows allowed."""
    xp = array_module(target)
    if xp.__name__ == 'numpy':
        for n, row in enumerate(zip(*rows)):
            target[row] += values[n]
    elif target.dtype.kind == 'c':      # not supported by cupy.add.at
        xp.add.at(target.real, rows, values.real)
        if values.dtype.kind == 'c':
            xp.add.at(target.imag, rows, values.imag)
    else:
        xp.add.at(target, rows, values)
