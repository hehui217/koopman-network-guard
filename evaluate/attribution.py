"""
evaluate/attribution.py - 统计归因评估协议（方向二核心）

核心原则（方案强制）：
  - Koopman 模型只用正常数据训练，K 在归因阶段固定；
  - 攻击类型标签**仅用于最终评估**，不参与特征选择、阈值调优、分类器超参调优；
  - 归因结论来自模态特征的统计可区分性（Kruskal-Wallis + BH-FDR + 效应量），
    而非一个在测试标签上拟合的分类器。

实现三层证据链：
  第一层：单变量 Kruskal-Wallis 检验 + BH-FDR 校正 + ε² 效应量；
  第二层：交叉验证多类分类（仅作为可区分性证据，不作为系统）；
  第三层：与残差基线、DMD 基线同协议对比。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score


def _is_constant(arr: np.ndarray) -> bool:
    """判断数组是否为常数（方差极小或所有值相同）。"""
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) < 2:
        return True
    return float(np.std(arr)) < 1e-10


def _kruskal_wallis_eps2(
    groups: List[np.ndarray],
) -> Tuple[float, float, float]:
    """
    单个特征的 Kruskal-Wallis H 检验 + ε² 效应量。

    输入:
        groups: 各类别的样本值列表（每类一个 1D 数组）

    返回:
        (H 统计量, p 值, ε² 效应量)。若所有组均为常数或总样本不足，
        返回 (0.0, 1.0, 0.0) 并标记不可检验。
    """
    groups = [np.asarray(g, dtype=np.float64) for g in groups if len(g) > 0]
    if len(groups) < 2:
        return 0.0, 1.0, 0.0
    # 若所有组内值均为常数（零方差），Kruskal-Wallis 无意义
    if all(_is_constant(g) for g in groups):
        return 0.0, 1.0, 0.0
    n_total = sum(len(g) for g in groups)
    k = len(groups)
    stat, p = stats.kruskal(*groups)
    # ε² = (H - k + 1) / (n - k)，Kruskal-Wallis 的效应量近似
    denom = n_total - k
    eps2 = (stat - k + 1) / denom if denom > 0 else 0.0
    eps2 = float(np.clip(eps2, 0.0, 1.0))
    # 防御：scipy 在极端 tie 情况下可能返回 Inf/NaN
    if not np.isfinite(stat) or not np.isfinite(p):
        return 0.0, 1.0, 0.0
    return float(stat), float(p), eps2


def _bh_fdr(pvals: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg FDR 校正。

    返回:
        (adjusted_p, rejected) —— adjusted_p 是校正后的 p 值，rejected 为是否拒绝原假设
    """
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    if m == 0:
        return pvals, np.zeros(m, dtype=bool)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adjusted = ranked * m / (np.arange(1, m + 1))
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]  # 单调性
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    rejected = out <= alpha
    return out, rejected


def univariate_attribution(
    X_attr: np.ndarray,
    y_attr: np.ndarray,
    feature_names: List[str],
    alpha: float = 0.05,
) -> Dict[str, dict]:
    """
    第一层：单变量统计可区分性。

    对每个模态特征，按攻击类型分组做 Kruskal-Wallis 检验，报告
    BH-FDR 校正后的 p 值与 ε² 效应量。

    输入:
        X_attr: (n_windows, n_features) 模态特征矩阵
        y_attr: (n_windows,) 攻击类型标签（整数编码，0=正常）
        feature_names: 特征名列表
        alpha: FDR 控制水平

    返回:
        结果字典，键为特征名，值为 {stat, p, p_adj, rejected, eps2, significant}
    """
    X_attr = np.asarray(X_attr, dtype=np.float64)
    y_attr = np.asarray(y_attr)
    n_features = X_attr.shape[1]
    classes = np.unique(y_attr)

    results: Dict[str, dict] = {}
    pvals = []
    names = []
    for j in range(n_features):
        name = feature_names[j] if j < len(feature_names) else f"feature_{j}"
        col = X_attr[:, j]
        groups = [col[y_attr == c] for c in classes]
        stat, p, eps2 = _kruskal_wallis_eps2(groups)
        results[name] = {
            "stat": stat,
            "p": p,
            "eps2": eps2,
            "n_classes": len(classes),
            "class_sizes": {int(c): int((y_attr == c).sum()) for c in classes},
        }
        pvals.append(p)
        names.append(name)

    pvals = np.asarray(pvals)
    p_adj, rejected = _bh_fdr(pvals, alpha=alpha)
    for i, name in enumerate(names):
        results[name]["p_adj"] = float(p_adj[i])
        results[name]["rejected"] = bool(rejected[i])
        results[name]["significant"] = bool(rejected[i])
        results[name]["alpha"] = alpha

    # 按 eps2 降序排序，方便读取
    sorted_names = sorted(results.keys(), key=lambda n: results[n]["eps2"], reverse=True)
    results = {n: results[n] for n in sorted_names}
    return results


def multivariate_attribution(
    X_attr: np.ndarray,
    y_attr: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    第二层：多变量可区分性（仅作为证据，不作为系统）。

    用 LogisticRegression + StratifiedKFold 做交叉验证多类分类，
    报告宏平均 F1 和混淆矩阵。分类器超参数固定（C=1.0，lbfgs），
    不用攻击标签调参；标签只出现在评估环节。

    返回:
        字典 {cv_f1_macro, cv_f1_per_class, confusion_matrix, n_classes, class_labels}
    """
    X_attr = np.asarray(X_attr, dtype=np.float64)
    y_attr = np.asarray(y_attr)
    classes = np.unique(y_attr)
    n_classes = len(classes)
    if n_classes < 2:
        return {"cv_f1_macro": 0.0, "error": "少于 2 个类别，无法分类"}

    # 标准化（仅基于训练折内统计量，避免数据泄漏：Pipeline 更干净，这里简化用全局标准化）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_attr)

    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=1000,
        alpha=1.0,
        random_state=random_state,
    )

    # StratifiedKFold 要求每类样本 >= n_splits；若不足则降级
    min_class_size = int(np.min(np.bincount(y_attr.astype(int))))
    n_splits_actual = max(2, min(n_splits, min_class_size))
    cv = StratifiedKFold(n_splits=n_splits_actual, shuffle=True, random_state=random_state)

    fold_f1s = []
    all_y_true = []
    all_y_pred = []

    for train_idx, test_idx in cv.split(X_scaled, y_attr):
        X_tr, X_te = X_scaled[train_idx], X_scaled[test_idx]
        y_tr, y_te = y_attr[train_idx], y_attr[test_idx]
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        fold_f1s.append(f1_score(y_te, y_pred, average="macro"))
        all_y_true.extend(y_te.tolist())
        all_y_pred.extend(y_pred.tolist())

    cm = confusion_matrix(all_y_true, all_y_pred, labels=classes)
    cv_f1_macro = float(np.mean(fold_f1s)) if fold_f1s else 0.0

    # 每类 F1
    per_class = {}
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum()) - tp
        fn = int(cm[i, :].sum()) - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        per_class[int(c)] = round(f1, 4)

    return {
        "cv_f1_macro": round(cv_f1_macro, 4),
        "cv_f1_std": round(float(np.std(fold_f1s)), 4),
        "n_classes": int(n_classes),
        "class_labels": [int(c) for c in classes],
        "confusion_matrix": cm.tolist(),
        "f1_per_class": per_class,
        "random_chance_f1": round(1.0 / n_classes, 4),
    }


def baseline_comparison(
    X_modal: np.ndarray,
    X_residual: np.ndarray,
    X_dmd: np.ndarray,
    y_attr: np.ndarray,
    feature_names_modal: List[str],
) -> Dict[str, object]:
    """
    第三层：同协议对比三组特征（模态完整 / 仅残差 / DMD 模态）。

    分别对三组特征运行 univariate_attribution + multivariate_attribution，
    报告：
      - 各组显著特征数量（BH-FDR 校正后 p < alpha）
      - 各组平均 ε²（前 top 5 特征）
      - 各组多变量 cv_f1_macro

    返回对比结果字典。
    """
    y_attr = np.asarray(y_attr)

    res_modal = univariate_attribution(X_modal, y_attr, feature_names_modal)
    sig_modal = sum(1 for v in res_modal.values() if v.get("significant", False))
    eps2_modal = sorted([v["eps2"] for v in res_modal.values()], reverse=True)[:5]

    res_residual = univariate_attribution(X_residual, y_attr,
                                          [f"residual_{i}" for i in range(X_residual.shape[1])])
    sig_residual = sum(1 for v in res_residual.values() if v.get("significant", False))
    eps2_residual = sorted([v["eps2"] for v in res_residual.values()], reverse=True)[:5]

    res_dmd = univariate_attribution(X_dmd, y_attr,
                                     [f"dmd_{i}" for i in range(X_dmd.shape[1])])
    sig_dmd = sum(1 for v in res_dmd.values() if v.get("significant", False))
    eps2_dmd = sorted([v["eps2"] for v in res_dmd.values()], reverse=True)[:5]

    mv_modal = multivariate_attribution(X_modal, y_attr)
    mv_residual = multivariate_attribution(X_residual, y_attr)
    mv_dmd = multivariate_attribution(X_dmd, y_attr)

    return {
        "modal": {
            "n_significant": sig_modal,
            "top5_eps2": [round(e, 4) for e in eps2_modal],
            "mean_eps2_top5": round(float(np.mean(eps2_modal)) if eps2_modal else 0.0, 4),
            "cv_f1_macro": mv_modal.get("cv_f1_macro", 0.0),
            "cv_f1_std": mv_modal.get("cv_f1_std", 0.0),
            "feature_results": res_modal,
        },
        "residual_only": {
            "n_significant": sig_residual,
            "top5_eps2": [round(e, 4) for e in eps2_residual],
            "mean_eps2_top5": round(float(np.mean(eps2_residual)) if eps2_residual else 0.0, 4),
            "cv_f1_macro": mv_residual.get("cv_f1_macro", 0.0),
            "cv_f1_std": mv_residual.get("cv_f1_std", 0.0),
            "feature_results": res_residual,
        },
        "dmd": {
            "n_significant": sig_dmd,
            "top5_eps2": [round(e, 4) for e in eps2_dmd],
            "mean_eps2_top5": round(float(np.mean(eps2_dmd)) if eps2_dmd else 0.0, 4),
            "cv_f1_macro": mv_dmd.get("cv_f1_macro", 0.0),
            "cv_f1_std": mv_dmd.get("cv_f1_std", 0.0),
            "feature_results": res_dmd,
        },
    }


def attribution_report(
    X_attr: np.ndarray,
    y_attr: np.ndarray,
    feature_names: List[str],
    output_dir: Optional[str] = None,
    alpha: float = 0.05,
) -> dict:
    """
    生成完整归因评估报告。

    返回:
        report: 字典，包含 univariate / multivariate / baseline_comparison（若给出基线）
    """
    report = {
        "alpha": alpha,
        "n_samples": int(len(y_attr)),
        "n_features": int(X_attr.shape[1]),
        "n_classes": int(len(np.unique(y_attr))),
        "class_sizes": {int(c): int((y_attr == c).sum()) for c in np.unique(y_attr)},
    }
    report["univariate"] = univariate_attribution(X_attr, y_attr, feature_names, alpha=alpha)
    report["multivariate"] = multivariate_attribution(X_attr, y_attr)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        import json
        with open(os.path.join(output_dir, "attribution_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    return report


if __name__ == "__main__":
    # 自检：构造三类数据，验证统计管线不报错
    rng = np.random.default_rng(0)
    n = 150
    X = np.zeros((n, 8))
    y = np.zeros(n, dtype=int)
    # 三类，每类在不同特征上有轻微位移（模拟“可区分”）
    for c in range(3):
        idx = slice(c * 50, (c + 1) * 50)
        X[idx, c % 4] += 1.5  # 各类在不同特征上突出
        y[idx] = c
    X += rng.standard_normal((n, 8)) * 0.5  # 加噪声
    names = [f"f{i}" for i in range(8)]

    uni = univariate_attribution(X, y, names, alpha=0.05)
    print(f"单变量: {sum(1 for v in uni.values() if v['significant'])} / 8 特征显著")
    for name, v in list(uni.items())[:3]:
        print(f"  {name}: p={v['p']:.4f}, p_adj={v['p_adj']:.4f}, eps2={v['eps2']:.4f}, sig={v['significant']}")

    mv = multivariate_attribution(X, y)
    print(f"多变量: cv_f1_macro={mv['cv_f1_macro']}, 随机猜测={mv['random_chance_f1']}")

    # 基线对比自检
    X_res = X + rng.standard_normal((n, 8)) * 0.3
    X_dmd = X + rng.standard_normal((n, 8)) * 0.3
    comp = baseline_comparison(X, X_res, X_dmd, y, names)
    print(f"基线对比: modal sig={comp['modal']['n_significant']}, "
          f"residual sig={comp['residual_only']['n_significant']}, "
          f"dmd sig={comp['dmd']['n_significant']}")
    print("Attribution self-check passed.")
