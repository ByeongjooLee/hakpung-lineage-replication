import collections,numpy as np
from sklearn.metrics import adjusted_rand_score as ARI
NPERM=1000
rng=np.random.default_rng(42)
def recur(L, others):
    k = L.max() + 1; rec = np.zeros(k)
    for O in others:
        for c in range(k):
            m = L == c; best = 0.0
            for o in set(O[m].tolist()) - {-1}:
                mo = O == o; best = max(best, (m & mo).sum() / (m | mo).sum())
            rec[c] += best >= 0.5
    return rec / len(others)
def top_n(lab, idx):
    v = lab[idx]; v = v[v != '']
    if len(v) == 0: return '', 0, 0
    a, n = collections.Counter(v.tolist()).most_common(1)[0]; return a, n, len(v)
def perm_p(lab, idx, obs_n):
    known = np.where(lab != '')[0]; m = int((lab[idx] != '').sum())
    if m < 3: return 1.0
    codes = np.unique(lab[known], return_inverse=True)[1]; hit = 0
    for _ in range(NPERM): hit += np.bincount(rng.choice(codes, size=m, replace=False)).max() >= obs_n
    return (hit + 1) / (NPERM + 1)
def bh(ps):
    ps = np.array(ps); o = np.argsort(ps); q = np.empty(len(ps)); prev = 1.0
    for rank, i in enumerate(o[::-1]):
        r_ = len(ps) - rank; prev = min(prev, ps[i] * len(ps) / r_); q[i] = prev
    return q
def pair_rate(labs, grp):
    num = den = 0
    for c in np.unique(grp):
        v = labs[grp == c]; v = v[v != '']; n = len(v)
        if n < 2: continue
        cnt = np.array(list(collections.Counter(v.tolist()).values())); num += (cnt * (cnt - 1) // 2).sum(); den += n * (n - 1) // 2
    return num / max(den, 1)
def cross_rate(grp, st_idx):
    a = b = den = 0
    for c in np.unique(grp):
        i = st_idx[grp == c]; i = i[(uni[i] != '') & (rt[i] != '')]
        if len(i) < 2: continue
        U = uni[i][:, None] == uni[i][None, :]; Rr = rt[i][:, None] == rt[i][None, :]; iu = np.triu_indices(len(i), 1)
        a += int((U[iu] & ~Rr[iu]).sum()); b += int((~U[iu] & Rr[iu]).sum()); den += len(iu[0])
    return a / max(den, 1), b / max(den, 1)
def analyze(runs):
    A = np.array([[ARI(a, b) for b in runs] for a in runs]); rep = int(((A.sum(axis=1) - 1) / (len(runs) - 1)).argmax()); L = runs[rep]
    rec = recur(L, [runs[i] for i in range(len(runs)) if i != rep]); st = np.where(rec >= 0.8)[0]
    rows = []
    for c in st:
        idx = np.where(L == c)[0]; u, un, um = top_n(uni, idx); r_, rn, rm = top_n(rt, idx); a_, an, am = top_n(adv, idx)
        o = idx[rt[idx] != r_] if r_ else idx; u2, un2, um2 = top_n(uni, o)
        rows.append({'n': len(idx), 'n_univ': len(set(uni[idx]) - {''}), 'n_adv': len(set(adv[idx]) - {''}), 'p_univ': perm_p(uni, idx, un), 'p_root': perm_p(rt, idx, rn), 'p_adv': perm_p(adv, idx, an), 'p_uo': perm_p(uni, o, un2) if um2 >= 3 else 1.0})
    if not rows: return {'stable': 0}
    for key in ('p_univ', 'p_root', 'p_adv', 'p_uo'):
        for r, v in zip(rows, bh([r[key] for r in rows])): r['q' + key[1:]] = float(v)
    kinds = collections.Counter(); km_ = collections.Counter()
    for r in rows:
        lin = r['q_root'] < 0.05 or r['q_adv'] < 0.05; uo = r['q_uo'] < 0.05; un_ = r['q_univ'] < 0.05
        kd = 'advisor' if lin and not uo else ('both' if lin and uo else ('univ' if (un_ or uo) else 'cross')); kinds[kd] += 1; km_[kd] += r['n']
    st_idx = np.where(np.isin(L, st))[0]; g = L[st_idx]; res = {}
    for nm, lab in (('same_advisor', adv), ('same_lineage', rt), ('same_univ', uni)):
        obs = pair_rate(lab[st_idx], g); nul = [pair_rate(lab[st_idx][rng.permutation(len(st_idx))], g) for _ in range(300)]
        res[nm] = {'obs': float(obs), 'null': float(np.mean(nul)), 'ratio': float(obs / max(np.mean(nul), 1e-12)), 'p': float((np.sum(np.array(nul) >= obs) + 1) / 301)}
    oa, ob = cross_rate(g, st_idx); nul = np.array([cross_rate(g[rng.permutation(len(g))], st_idx) for _ in range(300)])
    res['same_univ_diff_lineage'] = {'obs': float(oa), 'null': float(nul[:, 0].mean()), 'ratio': float(oa / max(nul[:, 0].mean(), 1e-12)), 'p': float((np.sum(nul[:, 0] >= oa) + 1) / 301)}
    res['diff_univ_same_lineage'] = {'obs': float(ob), 'null': float(nul[:, 1].mean()), 'ratio': float(ob / max(nul[:, 1].mean(), 1e-12)), 'p': float((np.sum(nul[:, 1] >= ob) + 1) / 301)}
    # 실행 20회 전부에서(되풀이 여부와 무관하게) 같은 묶음에 든 쌍의 비율 ÷ 묶인 사람 전체에서의 비율
    allr = collections.defaultdict(list)
    for Lr in runs:
        S = np.where(Lr >= 0)[0]; gS = Lr[S]; one = np.zeros(len(S), dtype=int)
        for nm, lab in (('same_advisor', adv), ('same_lineage', rt), ('same_univ', uni)): allr[nm].append(pair_rate(lab[S], gS) / max(pair_rate(lab[S], one), 1e-12))
        (xa, xb), (ya, yb) = cross_rate(gS, S), cross_rate(one, S); allr['same_univ_diff_lineage'].append(xa / max(ya, 1e-12)); allr['diff_univ_same_lineage'].append(xb / max(yb, 1e-12))
    pall = {k: {'ratio_mean': float(np.mean(v)), 'ratio_min': float(np.min(v)), 'ratio_max': float(np.max(v))} for k, v in allr.items()}
    clustered = float(np.mean([(Lr >= 0).mean() for Lr in runs])); ncl = float(np.mean([Lr.max() + 1 for Lr in runs]))
    return {'stable': int(len(st)), 'members': int(len(st_idx)), 'ari': float(A[np.triu_indices(len(runs), 1)].mean()), 'kinds': dict(kinds), 'kind_members': dict(km_),
            'median_univ': float(np.median([r['n_univ'] for r in rows])), 'median_adv': float(np.median([r['n_adv'] for r in rows])), 'median_n': float(np.median([r['n'] for r in rows])), 'pairs': res, 'pairs_all_runs': pall, 'clustered_share_mean': clustered, 'n_clusters_mean': ncl}

def joint(labels,rel,rows):
 CO=np.zeros(rel.shape)
 for L in labels:
  t=L[:1792][rows];p=L[1792:]
  CO+=(t[:,None]==p[None,:])&(t[:,None]>=0)
 CO/=len(labels)
 return [CO[rel==k].mean()/CO[rel==0].mean() for k in (1,3,6)]
def main(name):
 global adv,uni,rt,rng
 z=np.load(name+'_groups.npz')
 adv,uni,rt=z['adv'],z['uni'],z['rt']
 rng=np.random.default_rng(42)
 r=analyze(list(z['single']))
 r['joint']=joint(z['joint'],z['rel'],z['rows'])
 return r
if __name__=='__main__':
 from pathlib import Path
 import os,json
 os.chdir(Path(__file__).resolve().parent)
 for name in ('ko_sroberta','bge_m3','e5_large'):
  r=main(name)
  assert json.loads(json.dumps(r))==json.loads(Path(name+'.json').read_bytes())
  print(name,r['stable'],r['joint'])
