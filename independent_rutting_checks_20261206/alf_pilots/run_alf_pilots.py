#!/usr/bin/env python3
"""Exploratory independent FHWA ALF pilots; standard library only."""
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(newline='') as f:
        return list(csv.DictReader(f))


def solve(a, b):
    mat = [list(row) + [v] for row, v in zip(a, b)]
    p = len(b)
    for j in range(p):
        k = max(range(j, p), key=lambda i: abs(mat[i][j]))
        mat[j], mat[k] = mat[k], mat[j]
        for i in range(j+1, p):
            s = mat[i][j] / mat[j][j]
            for q in range(j, p+1):
                mat[i][q] -= s * mat[j][q]
    ans = [0.] * p
    for i in reversed(range(p)):
        ans[i] = (mat[i][-1] - sum(mat[i][j] * ans[j] for j in range(i+1,p))) / mat[i][i]
    return ans


def wls(rows, feature, target):
    xx = [feature(r) for r in rows]
    yy = [target(r) for r in rows]
    p = len(xx[0])
    a = [[sum(r['w'] * x[i] * x[j] for r, x in zip(rows, xx)) for j in range(p)] for i in range(p)]
    b = [sum(r['w'] * x[i] * y for r, x, y in zip(rows, xx, yy)) for i in range(p)]
    beta = solve(a, b)
    return lambda r: sum(x * b for x, b in zip(feature(r), beta))


def family_balanced_mean(rows, f):
    return mean(mean(f(r) for r in rows if r['family'] == g) for g in sorted({r['family'] for r in rows}))


def pilot_2012():
    source = read('fhwa_2012_64C_curves.csv')
    data = [
        dict(lane=r['lane'], family=r['binder_family'], thickness=int(r['thickness_mm']),
             n=int(r['passes']), y=float(r['rut_depth_mm']), a=float(r['a_69_827']),
             b=float(r['b_69_827']), a2=float(r['a_6p9_207'] or r['a_69_827']),
             b2=float(r['b_6p9_207'] or r['b_69_827']))
        for r in source
    ]
    family = sorted({r['family'] for r in data})
    origin = {r['lane']: r['y'] for r in data if r['n'] == 1000}
    print('\n2012 FHWA-HRT-11-045; 64 C; 11 curves and 6 whole binder families')
    for anchored in (False, True):
        for lowstress in (False, True):
            rows = [r.copy() for r in data if r['n'] <= 25000 and (r['n'] > 1000 or not anchored)]
            for r in rows:
                r['w'] = 1 / sum(s['lane'] == r['lane'] for s in rows)
                if r['lane'] in ('9.1','9.2'):
                    r['w'] /= 2
                r['y0'] = origin[r['lane']] if anchored else 1.
                r['X'] = math.log(r['n'] / 1000)
                la, lb = (r['a2'],r['b2']) if lowstress else (r['a'],r['b'])
                r['mechan'] = lb * r['X'] if anchored else (math.log(la) + lb * math.log(r['n']))
            y = lambda r: math.log(r['y'] / r['y0'])
            thick = lambda r: [int(r['thickness']==100), int(r['thickness']==150)]
            base = lambda r: [r['X']] if anchored else thick(r)+[r['X']]
            scores = []
            for g in family:
                tr = [r for r in rows if r['family'] != g]
                te = [r for r in rows if r['family'] == g]
                ref = wls(tr, base, y)
                ext = wls(tr, lambda r: base(r)+[r['mechan']], y)
                offset = wls(tr, thick, lambda r: y(r)-r['mechan']) if not anchored else lambda _: 0.
                direct = lambda r: r['mechan']+offset(r)
                methods = [ref,ext,direct]
                if anchored:
                    methods.insert(0,lambda _:0.)
                mse = [sum(r['w'] * (r['y0']*math.exp(p(r)) - r['y'])**2 for r in te)
                       /sum(r['w'] for r in te) for p in methods]
                scores.append((g,mse))
            print('anchored:', anchored, 'low stress for thick lanes:', lowstress, 'points:',len(rows))
            print('methods:', ('persistence, ' if anchored else '')+'base, added lab term, direct lab')
            print('family-balanced RMSE:', ', '.join(f'{math.sqrt(mean(s[i] for _,s in scores)):.3f}' for i in range(len(scores[0][1]))))
            for g, mse in scores:
                print(g, ', '.join(f'{math.sqrt(v):.3f}' for v in mse))


def pilot_2000():
    source = read('fhwa_2000_58C_raw.csv')
    data = [dict(site=r['site'],family=r['binder_family'],n=int(r['passes']),
                 a=float(r['asphalt_raw_mm']) if r['asphalt_raw_mm'] else None,
                 t=float(r['total_raw_mm']) if r['total_raw_mm'] else None) for r in source]
    by500 = {r['site']:r for r in data if r['n']==500 and r['a'] is not None and r['t'] is not None}
    print('\n2000 FHWA-RD-99-204; directly measured asphalt thickness change; 58 C')
    for n in (500,1000,5000,10000):
        rows = [{**r, 'a0':by500[r['site']]['a'], 't0':by500[r['site']]['t']}
                for r in data if r['n']==n and r['site'] in by500 and r['a'] is not None and r['t'] is not None]
        # At these predefined exact horizons, all included total depths are positive.
        shares = [r['a']/r['t'] for r in rows]
        differences = [r['t']-r['a'] for r in rows]
        families = sorted({r['family'] for r in rows})
        print(f'{n} passes, {len(rows)} paired sites, {len(families)} binders; measured asphalt-share range {min(shares):.0%} to {max(shares):.0%}; total minus asphalt {min(differences):.1f} to {max(differences):.1f} mm')
        if n==500:
            continue
        scores = []
        for g in families:
            tr = [r for r in rows if r['family']!=g]
            te = [r for r in rows if r['family']==g]
            final_donor_share = family_balanced_mean(tr,lambda r:r['a']/r['t'])
            total_growth=math.exp(family_balanced_mean(tr,lambda r:math.log(r['t']/r['t0'])))
            asphalt_growth=math.exp(family_balanced_mean(tr,lambda r:math.log(r['a']/r['a0'])))
            def preds(r):
                return [r['a0'],r['t0']*total_growth*final_donor_share,
                        r['a0']*total_growth, r['a0']*asphalt_growth]
            mse=[mean((preds(r)[i]-r['a'])**2 for r in te) for i in range(4)]
            scores.append((g,mse))
        print('RMSE [asphalt persistence, surface-only donor split, measured origin split, direct asphalt growth]:',
              ', '.join(f'{math.sqrt(mean(v[i] for _,v in scores)):.3f}' for i in range(4)))
        for g, mse in scores:
            print(g, ', '.join(f'{math.sqrt(v):.3f}' for v in mse))


if __name__=='__main__':
    pilot_2012()
    pilot_2000()
