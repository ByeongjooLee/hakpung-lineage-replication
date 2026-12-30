import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
sys.stdout.reconfigure(encoding='utf-8')
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']          # 검증한 범주 색 1~4 (dataviz validate_palette 통과)
MK = ['o', '^', 's', 'D']                                   # 흑백 인쇄에서도 구별되도록 모양을 함께 쓴다
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#ffffff'
BG_T, BG_P = '#d9d8d2', '#b4b3ab'


def main():
    here=Path(__file__).resolve().parent
    T=here.parent/'data/derived_tables'
    out=here/'rendered'
    out.mkdir(exist_ok=True)
    rd = lambda p: list(csv.DictReader(open(p, encoding='utf-8-sig', newline='')))
    prof = rd(T / 'professors.csv'); th = rd(T / 'theses.csv'); pe = rd(T / 'lineage_professor_edges.csv')
    pids=[r['professor_id'] for r in prof]
    eids=[r['edge_id'] for r in th]
    Y=np.load(here/'coordinates.npy')
    Cp,Ct=Y[:len(pids)],Y[len(pids):]
    check={}
    P = {r['professor_id']: r for r in prof}; E = {r['edge_id']: r for r in th}
    assert set(pids) == set(P) and set(eids) == set(E) and len(pids) == 298 and len(eids) == 1434, (len(pids), len(eids), len(P), len(E))
    cp = dict(zip(pids, Y[:len(pids)])); ct = dict(zip(eids, Y[len(pids):]))
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ['Malgun Gothic', 'NanumGothic']:
        if cand in names: plt.rcParams['font.family'] = cand; break
    plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 9, 'svg.fonttype': 'none'})

    def pid_of(name, uni):
        hit = [p for p in pids if P[p]['name'] == name and uni in P[p]['universities']]; assert len(hit) == 1, (name, hit); return hit[0]

    def theses_of(p): return [e for e in eids if E[e]['advisor_professor_id'] == p]

    def base(ax):
        ax.scatter(Ct[:, 0], Ct[:, 1], s=3, c=BG_T, linewidths=0, zorder=1); ax.scatter(Cp[:, 0], Cp[:, 1], s=14, c=BG_P, linewidths=0, zorder=2)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal'); ax.invert_yaxis()
        for s in ax.spines.values(): s.set_color(GRID); s.set_linewidth(0.8)

    def save(fig, name, rows, head):
        fig.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight', facecolor=SURF); fig.savefig(out / f'{name}.svg', bbox_inches='tight', facecolor=SURF); plt.close(fig)
        with open(out / f'{name}_data.csv', 'w', encoding='utf-8-sig', newline='') as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)

    def r1(v): return round(float(v), 1)
    bgh = [Line2D([], [], marker='o', ls='', ms=2.5, mfc=BG_T, mec='none', label=f'지도 관계 {len(eids):,}건'), Line2D([], [], marker='o', ls='', ms=4.5, mfc=BG_P, mec='none', label=f'교수 {len(pids)}명')]
    box = dict(boxstyle='round,pad=0.15', fc=SURF, ec='none', alpha=0.85)

    # ---------- 그림 A: 최동호와 그가 지도한 논문, 교수가 된 제자
    cd = pid_of('최동호', '고려대'); te = theses_of(cd); xy = np.array([ct[e] for e in te]); c0 = cp[cd]
    sp = [r for r in pe if r['advisor_professor_id'] == cd and r['student_in_analysis_sample'] == '1' and r['student_professor_id'] in cp]
    fig, ax = plt.subplots(figsize=(7.2, 6.2)); base(ax)
    for q in xy: ax.plot([c0[0], q[0]], [c0[1], q[1]], color=C[0], lw=0.5, alpha=0.55, zorder=3)
    ax.scatter(xy[:, 0], xy[:, 1], s=16, c=C[0], edgecolors=SURF, linewidths=0.5, zorder=5)
    for r in sp:
        q = cp[r['student_professor_id']]; ax.plot([c0[0], q[0]], [c0[1], q[1]], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=4)
        ax.scatter([q[0]], [q[1]], s=34, marker='s', c=C[1], edgecolors=INK, linewidths=0.8, zorder=6)
    ax.scatter([c0[0]], [c0[1]], s=150, c=C[0], edgecolors=INK, linewidths=1.4, zorder=7)
    ax.annotate('최동호', c0, xytext=(9, -9), textcoords='offset points', fontsize=10.5, fontweight='bold', color=INK, zorder=8, bbox=box)
    for r in sp:
        if r['student_name'] == '이경수': ax.annotate('이경수', cp[r['student_professor_id']], xytext=(-47, -10), textcoords='offset points', fontsize=9, color=INK, zorder=8, bbox=box)
    dall = (((Ct - c0) ** 2).sum(axis=1)) ** 0.5; down = (((xy - c0) ** 2).sum(axis=1)) ** 0.5
    dsp = np.array([(((cp[r['student_professor_id']] - c0) ** 2).sum()) ** 0.5 for r in sp]); dpr = (((Cp - c0) ** 2).sum(axis=1)) ** 0.5
    h = [Line2D([], [], marker='o', ls='', ms=9, mfc=C[0], mec=INK, mew=1.0, label='최동호(학술지 논문 평균)'),
         Line2D([], [], marker='o', ls='-', lw=0.6, color=C[0], ms=4.5, mfc=C[0], mec=SURF, label=f'최동호가 지도한 박사학위논문 {len(te)}편'),
         Line2D([], [], marker='s', ls=(0, (4, 2)), lw=0.9, color=INK, ms=6, mfc=C[1], mec=INK, label=f'교수가 된 제자 {len(sp)}명(각자의 학술지 논문 평균)')] + bgh
    ax.legend(handles=h, loc='upper left', bbox_to_anchor=(0, -0.02), ncol=2, frameon=False, fontsize=8.5, handletextpad=0.5, columnspacing=1.6)
    save(fig, 'figure6', [['advisor', '최동호', '', '', r1(c0[0]), r1(c0[1])]] + [['thesis', E[e]['student_name'], E[e]['title'], E[e]['year'], r1(ct[e][0]), r1(ct[e][1])] for e in te]
         + [['student_professor', r['student_name'], '', r['year'], r1(cp[r['student_professor_id']][0]), r1(cp[r['student_professor_id']][1])] for r in sp], ['kind', 'name', 'title', 'year', 'x', 'y'])
    check['choi'] = {'theses': len(te), 'student_professors_in_sample': len(sp), 'student_professors_all': sum(1 for r in pe if r['advisor_professor_id'] == cd), 'names': [r['student_name'] for r in sp], 'median_dist_own_theses': r1(np.median(down)), 'median_dist_all_theses': r1(np.median(dall)), 'median_dist_student_professors': r1(np.median(dsp)), 'median_dist_all_professors': r1(np.median(dpr)), 'own_theses_closer_than_all_median': int((down < np.median(dall)).sum())}

    # ---------- 그림 B: 정한숙 계보의 네 교수와 그들이 지도한 논문
    four = [(n, pid_of(n, '고려대')) for n in ('최동호', '송하춘', '김인환', '이남호')]
    fig, ax = plt.subplots(figsize=(7.2, 6.2)); base(ax); rows = []; h = []; cen = {}
    for i, (n, p) in enumerate(four):
        te = theses_of(p); xy = np.array([ct[e] for e in te]); cen[n] = te
        ax.scatter(xy[:, 0], xy[:, 1], s=20, marker=MK[i], c=C[i], edgecolors=SURF, linewidths=0.5, zorder=5)
        ax.scatter([cp[p][0]], [cp[p][1]], s=76, marker=MK[i], c=C[i], edgecolors=INK, linewidths=1.4, zorder=7)
        h.append(Line2D([], [], marker=MK[i], ls='', ms=6.5, mfc=C[i], mec=SURF, label=f'{n} 지도 {len(te)}편'))
        rows.append(['professor', n, '', '', r1(cp[p][0]), r1(cp[p][1])]); rows += [['thesis', n, E[e]['title'], E[e]['year'], r1(ct[e][0]), r1(ct[e][1])] for e in te]
    off = {'최동호': (10, -10), '송하춘': (10, 8), '김인환': (10, 8), '이남호': (10, -14)}
    for n, p in four: ax.annotate(n, cp[p], xytext=off[n], textcoords='offset points', fontsize=10.5, fontweight='bold', color=INK, zorder=8, bbox=box)
    h.append(Line2D([], [], marker='o', ls='', ms=9, mfc='none', mec=INK, mew=1.0, label='큰 기호 = 교수별 연구'))
    ax.legend(handles=h + bgh, loc='upper left', bbox_to_anchor=(0, -0.02), ncol=3, frameon=False, fontsize=8.5, handletextpad=0.4, columnspacing=1.2)
    save(fig, 'figure5', rows, ['kind', 'advisor', 'title', 'year', 'x', 'y'])
    # 2차원에서 네 교수 가운데 어느 교수가 가장 가까운가
    fp = np.array([cp[p] for _, p in four]); tab = {}
    for i, (n, p) in enumerate(four):
        xy = np.array([ct[e] for e in cen[n]]); dd = ((xy[:, None, :] - fp[None, :, :]) ** 2).sum(axis=2) ** 0.5
        tab[n] = {'theses': len(xy), 'nearest_of_four_is_own_advisor': int((dd.argmin(axis=1) == i).sum()), 'mean_dist_to': {four[j][0]: r1(dd[:, j].mean()) for j in range(4)}}
    check['four'] = tab
    json.dump(check, open(out / 'map_check.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(check, ensure_ascii=False, indent=1))


if __name__ == '__main__': main()
