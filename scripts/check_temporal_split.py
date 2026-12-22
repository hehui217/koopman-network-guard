"""时序忠实划分归档的只读独立复算脚本。

从逐窗分数 scores_A.csv / scores_B.csv 与矩阵里的阈值 tau 重算
TP/FP/FN/TN、F1、FPR、Recall、Precision、AUC、AP，并与
temporal_matrix_A.csv / temporal_matrix_B.csv 逐行比对；同时核对
windows.csv 与 data_audit.json 的流量总量，并写出校准段诊断。

不训练模型、不导入项目打分类、不修改任何输入产物。
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

SEEDS = [42, 123, 456, 789, 1024]
RULES = ['gpd1', 'p95']
ROOT = Path(__file__).resolve().parents[1]
R = ROOT / 'results/temporal_split'


def recompute(which, folds, scopes_for):
    sc = pd.read_csv(R / f'scores_{which}.csv')
    mx = pd.read_csv(R / f'temporal_matrix_{which}.csv')
    checked = bad = 0
    max_diff = 0.0
    cal_diag = []
    for seed in SEEDS:
        s = sc[sc.seed == seed]
        for fold in folds:
            for rule in RULES:
                for scope in scopes_for(fold):
                    parts = ['test:' + d for d in ('Thursday', 'Friday')] if scope == 'pooled' else ['test:' + scope]
                    g = s[(s.fold == fold) & (s.part.isin(parts))]
                    row = mx[(mx.seed == seed) & (mx.fold == fold) & (mx.rule == rule) & (mx.scope == scope)].iloc[0]
                    y = (g.label != 'BENIGN').to_numpy()
                    flag = (g.score > float(row.tau)).to_numpy()
                    tn, fp, fn, tp = map(int, confusion_matrix(y, flag, labels=[False, True]).ravel())
                    ok = (tn == int(row.tn) and fp == int(row.fp) and fn == int(row.fn) and tp == int(row.tp))
                    npos = int(y.sum())
                    fpr = fp / max(fp + tn, 1)
                    if npos:
                        f1 = 2 * tp / (2 * tp + fp + fn)
                        rec = tp / (tp + fn)
                        prec = tp / max(tp + fp, 1)
                        auc = float(roc_auc_score(y, g.score))
                        ap = float(average_precision_score(y, g.score))
                    else:
                        # 与 temporal_split.detect 一致：无攻击折的 F1/Recall/Precision/AUC/AP 记为 NaN
                        f1 = rec = prec = auc = ap = float('nan')
                    for name, val in (('f1', f1), ('fpr', fpr), ('recall', rec), ('precision', prec), ('auc', auc), ('ap', ap)):
                        stored = float(getattr(row, name))
                        if np.isnan(val) and np.isnan(stored):
                            continue
                        diff = abs(val - stored)
                        max_diff = max(max_diff, diff)
                        ok = ok and diff < 1e-9
                    checked += 1
                    if not ok:
                        bad += 1
                        print(f'MISMATCH {which} seed={seed} fold={fold} rule={rule} scope={scope} '
                              f'recomputed=({tn},{fp},{fn},{tp}) stored=({int(row.tn)},{int(row.fp)},{int(row.fn)},{int(row.tp)})')
            cal = s[(s.fold == fold) & (s.part == 'calibration')]
            tg = float(mx[(mx.seed == seed) & (mx.fold == fold) & (mx.rule == 'gpd1')].tau.iloc[0])
            tp_ = float(mx[(mx.seed == seed) & (mx.fold == fold) & (mx.rule == 'p95')].tau.iloc[0])
            gb = s[(s.fold == fold) & (s.part == 'test:' + fold)]
            atk = gb[gb.label != 'BENIGN']
            item = dict(fold=fold, seed=seed, cal_n=int(len(cal)),
                        cal_gpd_fpr=float((cal.score > tg).mean()),
                        cal_p95_fpr=float((cal.score > tp_).mean()),
                        cal_median=float(cal.score.median()), cal_max=float(cal.score.max()),
                        test_benign_median=float(gb[gb.label == 'BENIGN'].score.median()),
                        test_benign_n=int((gb.label == 'BENIGN').sum()),
                        attack_n=int(len(atk)),
                        attack_median=float(atk.score.median()) if len(atk) else None,
                        tau_gpd=tg, tau_p95=tp_, ratio=tg / tp_)
            cal_diag.append(item)
    return dict(recomputed_rows=checked, mismatches=bad, max_abs_diff=max_diff), cal_diag


def windows_consistency():
    meta = pd.read_csv(R / 'windows.csv')
    audit = json.loads((R / 'data_audit.json').read_text(encoding='utf8'))
    day = json.loads((R / 'day_summary.json').read_text(encoding='utf8'))
    total_flows = int(meta.flows.sum())
    total_attack = int(meta.attack_flows.sum())
    audit_valid = int(sum(x['rows_valid'] for x in audit))
    audit_attack = int(sum(v for x in audit for k, v in x['labels'].items() if k != 'BENIGN'))
    per_day_ok = all(int(meta[meta.day == d].flows.sum()) == int(day[d]['flows']) for d in day)
    ok = (total_flows == audit_valid and total_attack == audit_attack and per_day_ok)
    return dict(ok=bool(ok), windows=int(len(meta)), flows=total_flows, attack_flows=total_attack,
                audit_rows_valid=audit_valid, audit_attack_flows=audit_attack, per_day_matches_summary=bool(per_day_ok))


def main():
    out_a, diag_a = recompute('A', ['A'], lambda fold: ['pooled', 'Thursday', 'Friday'])
    out_b, diag_b = recompute('B', ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'], lambda fold: [fold])
    wa = windows_consistency()
    va = dict(out_a, calibration_diagnostics=diag_a, windows_consistency=wa)
    vb = dict(out_b, diag=diag_b, windows_consistency=wa)
    (R / 'verification_A.json').write_text(json.dumps(va, indent=1, ensure_ascii=False), encoding='utf8')
    (R / 'verification_B.json').write_text(json.dumps(vb, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps(dict(A=out_a, B=out_b, windows=wa), ensure_ascii=False))
    if out_a['mismatches'] or out_b['mismatches'] or not wa['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
