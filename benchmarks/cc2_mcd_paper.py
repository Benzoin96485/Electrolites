"""Audit Andersen et al. (2023) from locally supplied article and SI PDFs.

This reads the article's own sticks, vector graphics and numerical tables.
It does not compute the electronic structure of ZnTBP. Printed values are
retained verbatim in memory, including the negative absorption at 0.185 Eh.
"""
import argparse
from collections import Counter
import json
import re

import numpy as np
from pyscf.data.nist import HARTREE2EV
from pyscf.gto.basis import load as load_basis

from benchmarks.cc2_mcd import broaden

WIDTH = .0045563


def _tables(pdf):
    # Parse the two columns of signs independently. The PDF contains spaces
    # as thousands separators in S3 and missing values (en dashes) in S2.
    pages = [p.extract_text().replace('−', '-') for p in pdf.pages]
    coords = '\n'.join(pages[2:4])
    counts = Counter(re.findall(r'^(Zn|C|H|N) +[-.\d]+ +[-.\d]+ +[-.\d]+', coords, re.M))
    line = r'(0\.\d{4}) +\d+\.\d{2} +(0\.\d{4}|1\.\d{4}) +(-?\d+\.\d{4}|–) +(-?\d+\.\d{4}|–)'
    sticks = [tuple(np.nan if v == '–' else float(v) for v in match)
              for match in re.findall(line, pages[4])]
    raw = np.array([[float(v.replace(' ', '')) for v in s.strip().split(' ', 2)]
                    for s in pages[5].splitlines() if re.match(r'^0\.\d{3} ', s)])
    columns = np.asarray(sticks)
    if raw.shape != (25, 3) or columns.shape != (18, 4) or sum(counts.values()) != 61:
        raise ValueError('expected SI pages S3–S6 of DOI 10.1021/acs.jctc.3c00536.s001')
    kept = columns[np.isfinite(columns).all(axis=1)]
    if len(kept) != 13:
        raise ValueError('expected 13 complete rows of Table S2')
    return counts, kept[:, [0, 3, 2]], raw.T


def _figure(pdf):
    """Numerically recover Fig. 2 from vector commands, without rasterization."""
    page = next(p for p in pdf.pages if 'Figure 2: ZnTBP.' in p.extract_text())
    form = page['/Resources']['/XObject']['/Im2'].get_object().get_data().decode('latin-1')
    # Read tick locations, bottom panel x axis shared with top. The first
    # seven vertical marks are 2 to 8 eV. The top four horizontal marks
    # are -10000, -5000, 0, 5000 and the bottom four are 0, 100, 200, 300.
    ticks = np.array(re.findall(r'^([\d.]+) ([\d.]+) m\n[\d.]+ [\d.]+ l\n\nB$', form, re.M),
                     dtype=float)
    if ticks.shape != (22, 2):
        raise ValueError('expected Fig. 2 from the DTU accepted manuscript')
    xt = ticks[:7, 0]
    yt = ticks[7:11, 1]
    ut = ticks[-4:, 1]

    def energies(x):
        return 2+(x-xt[0])/np.mean(np.diff(xt))

    def coordinates(marker, origin, size):
        cmd = r'^1 0 0 1 ([-\d.]+) ([-\d.]+) cm /'+marker+r' Do$'
        x, y = np.cumsum(np.array(re.findall(cmd, form, re.M), float), axis=0).T
        return energies(x), (y-origin)*size

    scale = 5000/np.mean(np.diff(yt))
    photon, mcd = coordinates('M0', yt[2], scale)
    other, absorb = coordinates('M1', ut[0], 100/np.mean(np.diff(ut)))
    if len(photon) != 25 or not np.array_equal(photon, other):
        raise ValueError('expected 25 paired markers in Fig. 2')
    # Isolate the polyline for the low-energy resonant MCD spectrum.
    path = form.split('0.8823529412 RG /DeviceRGB cs', 1)[1].split('\nS\n', 1)[0]
    x, y = np.array(re.findall(r'^([\d.]+) ([\d.]+) [ml]$', path, re.M), float).T
    return photon, mcd, absorb, energies(x), (y-yt[2])*scale


def _size(counts):
    # Lower bound ignoring Zn entirely, freezing the 1s electrons on C,N.
    basis = {a: sum((2*ell+1)*(len(p[0])-1) for ell, *p in load_basis('aug-cc-pvdz', a))
             for a in ('C', 'H', 'N')}
    n = sum(counts[a]*size for a, size in basis.items())
    ne = 4*counts['C']+5*counts['N']+counts['H']
    nv = 2*n-(ne+2*(counts['C']+counts['N']))
    return dict(chn_aos=n, active_spin_occ=ne, spin_vir=nv, t2_real_TB=8*(ne*nv)**2/1.e12)


def _rel(x, ref):
    return float(np.linalg.norm(x-ref)/np.linalg.norm(ref))


def audit(article, si):
    counts, terms, (w, absorb, raw) = _tables(si)
    e, marker, absorption, line, sticks = _figure(article)
    wp = e/HARTREE2EV
    shift = w*HARTREE2EV-e
    factor = np.pi*marker/(wp*raw)
    opt = np.pi*absorption/(wp*absorb)
    table = dict(n=len(w), shift_eV=[shift.min(), shift.max()],
                 mcd_pi_y_over_xS3=[factor.min(), factor.max()],
                 absorption_pi_y_over_xS3_abs=[abs(opt).min(), abs(opt).max()],
                 opposite_abs_sign=w[opt < 0].tolist(),
                 mcd_plot_max_error=abs(marker-wp*raw/(2*np.pi)).max(),
                 absorption_plot_max_error=abs(absorption-wp*abs(absorb)*3/np.pi).max())
    yield dict(atoms=counts, memory=_size(counts), figure2=table)
    # Use a declared overlap interval rather than fitting either set.
    keep = (w >= .145) & (w <= .170)
    bb, aa = broaden(terms, w[keep]+1j*WIDTH, include_negative=False)
    target = raw[keep]
    yield dict(overlap_points=int(sum(keep)), relative_L2=_rel(aa+bb, target),
               flipped_A=_rel(bb-aa, target), flipped_all=_rel(-aa-bb, target),
               without_two=_rel(.5*(aa+bb), target))
    # Positive ordinate prediction versus the opposite sign printed in Eq. (2)
    # when using the signed numbers in Table S2 directly.
    left = (line >= 1.8) & (line <= 4.3)
    wl = (line[left]+np.mean(shift))/HARTREE2EV
    bb, aa = broaden(terms, wl+1j*WIDTH, include_negative=False)
    prediction = line[left]/HARTREE2EV*(aa+bb)/(2*np.pi)
    yield dict(resonant_vertices=int(sum(left)), relative_L2=_rel(prediction, sticks[left]),
               opposite_sign=_rel(-prediction, sticks[left]))


def main():
    from pypdf import PdfReader

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('article', help='DTU accepted manuscript PDF')
    p.add_argument('si', help='ACS supporting information PDF')
    args = p.parse_args()
    for row in audit(PdfReader(args.article), PdfReader(args.si)):
        print(json.dumps(row))


if __name__ == '__main__':
    main()
