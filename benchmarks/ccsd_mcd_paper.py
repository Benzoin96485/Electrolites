"""Audit the published CCSD resonant and damped curves of Faber et al.

Use the authors' DTU accepted manuscript or the arXiv 2005.06190 PDF.
Only the accepted version has numerical vertical scales.
"""
import argparse
import json
import re

import numpy as np
from pyscf.data.nist import HARTREE2EV

from benchmarks._cc_mcd_sos import broaden


def _sticks(pdf, kind, accepted):
    if kind == 'cyclopropane':
        text = pdf.pages[13 if accepted else 11].extract_text()
        text = text.split('CCSD/aug-cc-pVDZ')[1].split('CAM-B3LYP')[0]
        hits = re.findall(r'(\d\.\d{3}) +\(?[\d.]+\)? +(-?[\d.]+) +(-?[\d.]+)',
                          text.replace('−', '-'))
        terms = np.array(hits, dtype=float)
        expected = 4
    else:
        text = pdf.pages[15 if accepted else 14].extract_text().replace('−', '-')
        hits = re.findall(r'^(\d\.\d{3}) +\(?[\d.]+\)? +(-?[\d.]+)', text, re.M)
        terms = np.array([[w, 0., b] for w, b in hits], dtype=float)
        expected = 10
    if terms.shape != (expected, 3):
        raise ValueError(f'expected {expected} CCSD rows in the {kind} table')
    terms[:, 0] /= HARTREE2EV
    return terms


def _curves(pdf, kind, accepted):
    """Calibrate the energy axis from tick marks and read the zero ordinate."""
    fig = 2 if kind == 'cyclopropane' else 3
    form = pdf.pages[(13 if accepted else 11)+fig]['/Resources']['/XObject'][f'/Im{fig}'].get_object()
    data = form.get_data().decode('latin-1')
    ticks = np.array(re.findall(r'^([\d.]+) 38.016 m\n[\d.]+ 34.516 l', data, re.M), float)
    labels = np.array(re.findall(r'^\((\d+\.\d+)\) Tj ET', data, re.M), float)
    if len(ticks) != len(labels) or len(ticks) < 7:
        raise ValueError('unexpected abscissa tick marks')
    step = np.mean(np.diff(labels))/np.mean(np.diff(ticks))
    origin = float(re.search(r'57.6 ([\d.]+) m\n414.72 [\d.]+ l\n\nS', data)[1])
    scale = 1.
    if accepted:
        yy = np.array(re.findall(r'^57\.6 ([\d.]+) m\n54\.1 [\d.]+ l', data, re.M), float)
        ll = np.array(re.findall(r'^\((\d+)\) Tj', data, re.M), float)
        if len(yy) != len(ll) or len(yy) < 7 or yy[-1] <= origin:
            raise ValueError('missing ordinate tick marks')
        scale = ll[-1]/(yy[-1]-origin)
        if not np.allclose(ll, np.abs(yy-origin)*scale, atol=.0001):
            raise ValueError('unexpected ordinate tick marks')
    paths = data.split(' RG /DeviceRGB cs\n\n')
    for path in paths[1:3]:
        x, y = np.array(re.findall(r'^([\d.]+) ([\d.]+) [ml]$', path.split('\nS\n', 1)[0],
                                   re.M), float).T
        yield (labels[0]+(x-ticks[0])*step)/HARTREE2EV, (y-origin)*scale


def _error(pred, ref):
    return float(np.linalg.norm(pred/np.linalg.norm(pred)-ref/np.linalg.norm(ref)))


def _relative(pred, ref):
    return float(np.linalg.norm(pred-ref)/np.linalg.norm(ref))


def _envelope(terms, w, gamma):
    """Pointwise limits from rounding a transition energy to 0.001 eV.

    No transition can move by more than half the least printed digit.
    Each line may move independently, so this gives bounds, not a fit.
    """
    h = .0005/HARTREE2EV
    lower, upper = np.zeros((2, len(w)))
    for gap, a, b in terms:
        x = gap-w
        # The stationary points of a L' + b L as a function of Omega-w
        # are real roots of this cubic. Check them as well as endpoints.
        roots = np.roots([b, 3*a, b*gamma**2, -a*gamma**2])
        points = [x-h, x+h]
        for value in roots[np.isreal(roots)].real:
            points.append(np.clip(value, x-h, x+h))
        delta = np.stack(points)
        den = delta**2+gamma**2
        signal = -w*gamma/(np.pi*den)*(b+2*delta*a/den)
        lower += signal.min(axis=0)
        upper += signal.max(axis=0)
    return lower, upper


def audit(pdf, kind):
    accepted = 'SUPPLEMENTARY MATERIAL' in pdf.pages[17].extract_text()
    terms = _sticks(pdf, kind, accepted)
    curves = list(_curves(pdf, kind, accepted))
    if len(curves) != 2:
        raise ValueError('expected a pair of damped and resonant curves')
    for title, (w, y) in zip(('damped', 'resonant'), curves):
        gamma = .0045563
        b, a = broaden(terms, w+1j*gamma, include_negative=False)
        # Eqs. 2 and 50-51 using each printed row once.
        pred = -.5*w*(a+b)/np.pi
        valid = w <= terms[:, 0].max()
        row = dict(kind=kind, curve=title, count=len(y), shape=_error(pred, y),
                   through_last_transition=_error(pred[valid], y[valid]),
                   opposite=_error(-pred, y), flip_A=_error(-.5*w*(b-a), y),
                   without_prefactor=_error(-a-b, y))
        if accepted:
            lo, hi = _envelope(terms, w, gamma)
            row.update(relative=_relative(pred, y), window=_relative(pred[valid], y[valid]),
                       full_contraction=_relative(2*np.pi*pred[valid], y[valid]),
                       outside_rounding=_relative(np.clip(y, lo, hi), y),
                       plot_min=float(y.min()), table_min=float(pred.min()))
        yield row


def main():
    from pypdf import PdfReader
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pdf', help='local DTU accepted manuscript or arXiv 2005.06190 PDF')
    pdf = PdfReader(p.parse_args().pdf)
    for kind in ('cyclopropane', 'urea'):
        for row in audit(pdf, kind):
            print(json.dumps(row))


if __name__ == '__main__':
    main()
