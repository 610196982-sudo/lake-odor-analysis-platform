# -*- coding: utf-8 -*-
"""
==============================================================================
模块名称：model.py
所属系统：《长三角湖库水体理化特征与嗅味污染多维分析平台 V1.0》
功能描述：统计分析与风险预警模型模块
          —— 提供皮尔逊/斯皮尔曼相关性分析、多元线性回归建模、
             随机森林特征重要性排序、嗅味物质超标风险预测、
             方差分析（ANOVA）及模型评估等功能。
==============================================================================
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any, Tuple
import warnings

# 注意：scipy / scikit-learn 为重型依赖（import 耗时长），已改为按需在函数内
# 惰性导入，以加速 Streamlit Cloud 冷启动（唤醒）。切勿改回模块顶层导入。

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================================
# 全局常量与阈值定义
# ============================================================================

# 嗅味物质超标阈值（ng/L）
# 参考《生活饮用水卫生标准》（GB 5749-2022）及文献报道的感官阈值
ODORANT_THRESHOLDS: dict = {
    "GSM": 10.0,     # 土臭素感官阈值约 4~10 ng/L
    "2-MIB": 10.0,   # 2-甲基异莰醇感官阈值约 5~10 ng/L
}

# 叶绿素a 富营养化阈值（μg/L）
# 参考 OECD 湖泊营养分级标准
CHLA_TROPHIC_THRESHOLDS: dict = {
    "贫营养": 2.5,
    "中营养": 8.0,
    "富营养": 25.0,
    "超富营养": 75.0,
}

# 嗅味风险等级定义
# 每个等级除文字描述外，还给出对应的嗅味物质浓度区间（GSM / 2-MIB）以及
# 典型的水质指标特征（哪些指标偏高/偏低），使风险定级有具体数据支撑、可追溯。
RISK_LEVELS: dict = {
    "🟢 低风险": {
        "描述": "当前水体嗅味物质浓度远低于感官阈值，饮用水口感和气味正常。",
        "建议": "维持常规监测频次，关注水温及营养盐变化趋势。",
        "GSM上限": 4.0,
        "2-MIB上限": 4.0,
        "浓度区间": "GSM / 2-MIB ≤ 4 ng/L",
        "指标特征": [
            "叶绿素a < 8 μg/L（中营养及以下）",
            "总磷 TP < 0.05 mg/L（Ⅲ类及以下）",
            "总氮 TN < 1.0 mg/L（Ⅲ类及以下）",
            "水温 < 20 ℃（不利于藻类大量增殖）",
        ],
    },
    "🟡 中等风险": {
        "描述": "嗅味物质浓度接近感官阈值，部分敏感人群可能察觉异嗅异味。",
        "建议": "建议加密监测频次，排查产嗅藻类可能的增殖区域。",
        "GSM上限": 10.0,
        "2-MIB上限": 10.0,
        "浓度区间": "4 < GSM / 2-MIB ≤ 10 ng/L",
        "指标特征": [
            "叶绿素a 8~25 μg/L（富营养化）",
            "总磷 TP 0.05~0.1 mg/L（Ⅳ类）",
            "总氮 TN 1.0~1.5 mg/L（Ⅳ类）",
            "水温 20~28 ℃（藻类生长活跃）",
        ],
    },
    "🟠 高风险": {
        "描述": "嗅味物质浓度已超过感官阈值，多数用户可察觉明显异嗅异味。",
        "建议": "建议启动水厂应急监测，考虑投加粉末活性炭（PAC）或高锰酸钾预氧化。",
        "GSM上限": 20.0,
        "2-MIB上限": 20.0,
        "浓度区间": "10 < GSM / 2-MIB ≤ 20 ng/L",
        "指标特征": [
            "叶绿素a 25~75 μg/L（超富营养化）",
            "总磷 TP 0.1~0.2 mg/L（Ⅴ类）",
            "总氮 TN 1.5~2.0 mg/L（Ⅴ类）",
            "水温 > 28 ℃（藻华易发）",
        ],
    },
    "🔴 严重风险": {
        "描述": "嗅味物质浓度严重超标，水体散发强烈霉味或土腥味，威胁供水安全。",
        "建议": "必须立即启动深度处理工艺（臭氧-活性炭联用），通知供水部门和监管机构。",
        "GSM上限": float("inf"),
        "2-MIB上限": float("inf"),
        "浓度区间": "GSM / 2-MIB > 20 ng/L",
        "指标特征": [
            "叶绿素a > 75 μg/L（严重藻华）",
            "总磷 TP > 0.2 mg/L（劣Ⅴ类）",
            "总氮 TN > 2.0 mg/L（劣Ⅴ类）",
            "持续高温，溶解氧偏低",
        ],
    },
}

# 风险判定阈值列表（按浓度升序）
RISK_THRESHOLDS: list = [
    (4.0,  "🟢 低风险"),
    (10.0, "🟡 中等风险"),
    (20.0, "🟠 高风险"),
    (float("inf"), "🔴 严重风险"),
]

# 风险分级标准的依据与可信度说明。
# 用于预警页展示，让「标准从何而来、是否可靠」可追溯、可答辩：
# 核心限值 10 ng/L 出自国家强制性标准 GB 5749-2022；4 / 20 ng/L 为工程预警分界。
RISK_STANDARD_SOURCE: dict = {
    "核心依据": "《生活饮用水卫生标准》GB 5749-2022——土臭素（Geosmin/GSM）与 "
                "2-甲基异莰醇（2-MIB）限值均为 10 ng/L（国家强制性标准、法定限值）。",
    "感官阈值": "文献报道的人体嗅觉阈值：土臭素约 4~10 ng/L、2-MIB 约 5~10 ng/L"
                "（存在个体差异，阈值本身为范围而非精确值）。",
    "富营养化分级": "叶绿素a 与营养盐分级参考 OECD 湖泊营养分级及 "
                    "GB 3838-2002《地表水环境质量标准》湖库标准。",
    "分级方式": "以 10 ng/L（国标限值）为「中等/高风险」分界；4 ng/L（感官阈值下限）"
                "为「低/中」分界；20 ng/L（2 倍限值）为「高/严重」分界。",
    "可信度": "10 ng/L 为法定限值，可信度最高；4 ng/L、20 ng/L 为工程预警分界"
              "（非强制限值），用于在超标前留出预警余量。",
    "适用声明": "本平台面向湖库水源预警，将饮用水标准「从严」参考应用；预测浓度由"
                "经验公式/小样本回归估算，存在不确定性，风险等级属参考预警，建议结合实测复核。",
}

# 风险预警模型使用的核心指标（9 项）及其固定顺序。
# 该顺序必须与 predict_odor_risk 的 9 个输入参数（water_temp, ph, do_val,
# turbidity, tn, tp, nh3n, codmn, chl_a）一一对应。训练与预测共用同一顺序，
# 避免 scaler.transform 出现「X has N features, but Scaler is expecting M
# features」的特征数不匹配报错。
_RISK_MODEL_FEATURES: list = [
    "水温", "pH", "DO", "浊度", "TN", "TP", "NH3-N", "CODMn", "叶绿素a",
]


# ============================================================================
# 参数校验辅助函数
# ============================================================================

def _validate_df(df: pd.DataFrame) -> None:
    """校验输入是否为有效且非空的 DataFrame。"""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"输入必须为 pandas DataFrame，当前传入类型为：{type(df)}")
    if df.empty:
        raise ValueError("输入的 DataFrame 不能为空。")


def _validate_numeric_columns(df: pd.DataFrame, columns: List[str]) -> None:
    """校验指定列是否存在且为数值类型。"""
    _validate_df(df)
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"列 '{col}' 在 DataFrame 中不存在。")
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"列 '{col}' 不是数值类型，当前类型为：{df[col].dtype}")


# ============================================================================
# 相关性分析
# ============================================================================

def run_correlation_analysis(
    df: pd.DataFrame,
    target_cols: List[str],
    predictor_cols: Optional[List[str]] = None,
    method: str = "pearson",
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    对目标变量与预测变量执行相关性分析，输出相关系数及显著性检验结果。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    target_cols : List[str]
        目标变量列名列表，如 ['GSM', '2-MIB']。
    predictor_cols : Optional[List[str]]
        预测变量列名列表。若为 None，则自动使用除目标外的所有数值列。
    method : str
        相关系数类型：'pearson'、'spearman' 或 'kendall'。
    alpha : float
        显著性水平阈值，默认 0.05。

    返回
    ----
    pd.DataFrame
        包含相关系数、p 值、显著性标记和样本量的结果表。
    """
    from scipy.stats import pearsonr, spearmanr, kendalltau

    # --- 参数校验 ---
    _validate_df(df)
    valid_methods: set = {"pearson", "spearman", "kendall"}
    if method not in valid_methods:
        raise ValueError(f"method 必须为 {valid_methods} 之一，当前传入：{method}")
    if alpha <= 0 or alpha >= 1:
        raise ValueError(f"alpha 应在 (0, 1) 之间，当前传入：{alpha}")

    # --- 确定预测变量 ---
    if predictor_cols is None:
        exclude_set = set(target_cols)
        predictor_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in exclude_set
        ]

    _validate_numeric_columns(df, target_cols + predictor_cols)

    # --- 执行相关性分析 ---
    results: list = []
    for target in target_cols:
        for predictor in predictor_cols:
            valid_mask = df[target].notna() & df[predictor].notna()
            x = df.loc[valid_mask, predictor].values
            y = df.loc[valid_mask, target].values

            if len(x) < 3:
                continue
            # 跳过常数列，避免 pearsonr 对常量输入报 ConstantInputWarning。
            if np.unique(x).size < 2 or np.unique(y).size < 2:
                continue

            if method == "pearson":
                corr_func = pearsonr
            elif method == "spearman":
                corr_func = spearmanr
            else:
                corr_func = kendalltau

            try:
                corr_coef, p_value = corr_func(x, y)
            except Exception:
                corr_coef, p_value = np.nan, np.nan

            if pd.isna(p_value):
                significance = "—"
            elif p_value < 0.001:
                significance = "***"
            elif p_value < 0.01:
                significance = "**"
            elif p_value < alpha:
                significance = "*"
            else:
                significance = "不显著"

            results.append({
                "目标变量": target,
                "驱动因子": predictor,
                "相关系数": round(float(corr_coef), 4),
                "p值": round(float(p_value), 6) if not pd.isna(p_value) else np.nan,
                "显著性": significance,
                "样本量": int(len(x)),
            })

    result_df: pd.DataFrame = pd.DataFrame(results)
    if not result_df.empty:
        result_df["|相关系数|"] = result_df["相关系数"].abs()
        result_df = result_df.sort_values("|相关系数|", ascending=False).drop(columns=["|相关系数|"])

    return result_df.reset_index(drop=True)


def select_significant_features(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: List[str],
    p_threshold: float = 0.05,
    min_features: int = 2,
) -> Tuple[List[str], List[str]]:
    """
    自动筛选驱动因子，返回 (最终选用因子, 其中真正显著(p<p_threshold)的因子)。

    用于小样本建模前的特征降维：优先取与目标变量显著相关（Pearson，p<p_threshold）
    的因子；显著因子不足 min_features 个时，回退为按 |相关系数| 取前 min_features 个
    （此时返回的第二个列表会短于 min_features，调用方可据此提示"非显著"）。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    target_col : str
        目标变量列名（如 GSM / 2-MIB）。
    predictor_cols : List[str]
        候选驱动因子列名列表。
    p_threshold : float
        显著性阈值，默认 0.05。
    min_features : int
        最少保留的因子数（用于回退），默认 2。

    返回
    ----
    Tuple[List[str], List[str]]
        (最终选用因子, 其中真正显著相关(p<p_threshold)的因子)。
    """
    from scipy.stats import pearsonr

    scored = []
    for c in predictor_cols:
        sub = df[[target_col, c]].dropna()
        if len(sub) < 3:
            continue
        # 跳过常数列（如某湖内某因子恒为定值），否则 pearsonr 会报 ConstantInputWarning。
        if sub[target_col].nunique() < 2 or sub[c].nunique() < 2:
            continue
        r, p = pearsonr(sub[target_col].astype(float), sub[c].astype(float))
        scored.append((c, abs(r), p))

    if not scored:
        return predictor_cols[:min_features], []

    scored.sort(key=lambda x: -x[1])

    significant = [c for c, _, p in scored if p < p_threshold]
    if len(significant) >= min_features:
        return significant, significant

    return [c for c, _, _ in scored[:min_features]], significant


def _prepare_model_data(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """
    准备机器学习模型输入数据：剔除目标变量缺失的行，对预测变量缺失值做中位数填充。

    sklearn 模型无法处理 NaN，直接 dropna 在多指标缺失时会删光所有样本。
    此函数改为：
    1. 仅剔除「目标变量」缺失的行（目标必须有实测值）；
    2. 预测变量缺失值用该列中位数填充，保留全部可用样本。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    target_col : str
        目标变量列名（如 GSM / 2-MIB）。
    predictor_cols : List[str]
        预测变量列名列表。

    返回
    ----
    Tuple[np.ndarray, np.ndarray, int, int]
        (X, y, 样本量, 填充的缺失值个数)。
    """
    sub = df[[target_col] + list(predictor_cols)].copy()
    # 1) 剔除目标变量缺失的行
    sub = sub[sub[target_col].notna()]

    # 2) 预测变量中位数填充
    n_imputed = 0
    for col in predictor_cols:
        if sub[col].isna().any():
            n_imputed += int(sub[col].isna().sum())
            median = sub[col].median()
            if pd.isna(median):  # 整列全空则用 0 兜底
                median = 0.0
            sub[col] = sub[col].fillna(median)

    X = sub[predictor_cols].values.astype(float)
    y = sub[target_col].values.astype(float)
    return X, y, len(sub), n_imputed


# ============================================================================
# 多元线性回归模型
# ============================================================================

def build_linear_regression_model(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: List[str],
    test_size: float = 0.2,
    random_state: int = 42,
    standardize: bool = True,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    构建岭回归（Ridge 线性回归）模型，量化各环境因子对嗅味物质的驱动贡献。

    小样本 + 多共线因子场景下，岭回归通过 L2 正则化抑制回归系数爆炸，
    显著改善交叉验证的稳定性（普通线性回归 R² 可能跌至大幅负值）。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    target_col : str
        目标变量列名。
    predictor_cols : List[str]
        预测变量列名列表。
    test_size : float
        测试集比例，默认 0.2。
    random_state : int
        随机种子。
    standardize : bool
        是否标准化，默认 True。

    返回
    ----
    Dict[str, Any]
        包含模型对象、评估指标、回归系数等信息的字典。
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    _validate_df(df)
    _validate_numeric_columns(df, [target_col] + predictor_cols)
    if test_size <= 0 or test_size >= 1:
        raise ValueError(f"test_size 应在 (0, 1) 之间，当前传入：{test_size}")

    X, y, n_samples, n_imputed = _prepare_model_data(df, target_col, predictor_cols)
    if n_samples < 10:
        raise ValueError(f"有效样本量不足（当前 {n_samples}），至少需要 10 条。")
    if n_imputed:
        print(f"  [信息] 线性回归：对预测变量 {n_imputed} 个缺失值做了中位数填充。")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler() if standardize else None
    if standardize:
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test

    model = Ridge(alpha=alpha)
    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    coefficients = dict(zip(predictor_cols, model.coef_))
    sorted_coefs = sorted(coefficients.items(), key=lambda kv: abs(kv[1]), reverse=True)

    result: Dict[str, Any] = {
        "模型类型": "岭回归（Ridge 线性回归）",
        "目标变量": target_col,
        "预测变量": predictor_cols,
        "正则化强度α": round(alpha, 4),
        "截距": round(float(model.intercept_), 4),
        "回归系数": {k: round(v, 4) for k, v in coefficients.items()},
        "系数排序": [(k, round(v, 4)) for k, v in sorted_coefs],
        "训练集_R2": round(r2_score(y_train, y_train_pred), 4),
        "测试集_R2": round(r2_score(y_test, y_test_pred), 4),
        "训练集_RMSE": round(np.sqrt(mean_squared_error(y_train, y_train_pred)), 4),
        "测试集_RMSE": round(np.sqrt(mean_squared_error(y_test, y_test_pred)), 4),
        "训练集_MAE": round(mean_absolute_error(y_train, y_train_pred), 4),
        "测试集_MAE": round(mean_absolute_error(y_test, y_test_pred), 4),
        "训练样本量": int(len(X_train)),
        "测试样本量": int(len(X_test)),
        "模型对象": model,
        "标准化器": scaler,
    }
    return result


# ============================================================================
# 随机森林特征重要性分析
# ============================================================================

def analyze_feature_importance_rf(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: List[str],
    n_estimators: int = 100,
    random_state: int = 42
) -> pd.DataFrame:
    """
    使用随机森林回归模型评估各环境因子对嗅味物质的重要性。

    随机森林不要求数据正态性，能自动捕捉非线性关系。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    target_col : str
        目标变量列名。
    predictor_cols : List[str]
        预测变量列名列表。
    n_estimators : int
        决策树数量，默认 100。
    random_state : int
        随机种子。

    返回
    ----
    pd.DataFrame
        包含各特征重要性得分和排名的数据框。
    """
    from sklearn.ensemble import RandomForestRegressor

    _validate_df(df)
    _validate_numeric_columns(df, [target_col] + predictor_cols)
    if n_estimators < 10:
        raise ValueError(f"n_estimators 至少为 10，当前传入：{n_estimators}")

    X, y, n_samples, n_imputed = _prepare_model_data(df, target_col, predictor_cols)
    if n_samples < 20:
        raise ValueError(f"有效样本量不足（当前 {n_samples}），至少需要 20 条。")
    if n_imputed:
        print(f"  [信息] 随机森林：对预测变量 {n_imputed} 个缺失值做了中位数填充。")

    rf_model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X, y)

    importance_df = pd.DataFrame({
        "特征名称": predictor_cols,
        "重要性得分": np.round(rf_model.feature_importances_, 4),
    })
    importance_df = importance_df.sort_values("重要性得分", ascending=False).reset_index(drop=True)
    importance_df["排名"] = range(1, len(importance_df) + 1)
    importance_df["累计重要性"] = importance_df["重要性得分"].cumsum().round(4)

    return importance_df


# ============================================================================
# 嗅味物质超标风险预测
# ============================================================================

def predict_odor_risk(
    water_temp: float,
    ph: float,
    do_val: float,
    turbidity: float,
    tn: float,
    tp: float,
    nh3n: float,
    codmn: float,
    chl_a: float,
    odor_type: str = "GSM",
    model: Optional[LinearRegression] = None,
    scaler: Optional[StandardScaler] = None,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    基于输入的水质理化指标预测嗅味物质浓度并评估超标风险等级。

    实现从"理化指标输入 → 浓度预测 → 风险定级 → 处理建议"的完整预警链。

    参数
    ----
    water_temp : float
        水温（℃），合理范围 0~40。
    ph : float
        pH 值，合理范围 4~10.5。
    do_val : float
        溶解氧（mg/L），合理范围 0.1~18。
    turbidity : float
        浊度（NTU），合理范围 0~200。
    tn : float
        总氮（mg/L），合理范围 0.01~10。
    tp : float
        总磷（mg/L），合理范围 0.001~2。
    nh3n : float
        氨氮（mg/L），合理范围 0.005~5。
    codmn : float
        高锰酸盐指数（mg/L），合理范围 0.5~30。
    chl_a : float
        叶绿素a（μg/L），合理范围 0.1~300。
    odor_type : str
        嗅味物质类型，'GSM' 或 '2-MIB'。
    model : Optional[LinearRegression]
        预训练的线性回归模型，为 None 时使用经验公式。
    scaler : Optional[StandardScaler]
        与模型配套的标准化器。
    feature_names : Optional[List[str]]
        模型/标准化器训练时使用的特征列顺序。传入后按此顺序拼装特征，确保与
        scaler 训练时的特征数、顺序严格一致；为 None 时默认使用
        _RISK_MODEL_FEATURES（9 项核心指标）。

    返回
    ----
    Dict[str, Any]
        包含预测浓度、风险等级、风险描述、处理建议的完整字典。
    """
    # --- 参数范围校验 ---
    params_to_validate: dict = {
        "水温": (water_temp, 0.0, 40.0),
        "pH": (ph, 4.0, 10.5),
        "溶解氧": (do_val, 0.1, 18.0),
        "浊度": (turbidity, 0.0, 200.0),
        "TN": (tn, 0.01, 10.0),
        "TP": (tp, 0.001, 2.0),
        "NH3-N": (nh3n, 0.005, 5.0),
        "CODMn": (codmn, 0.5, 30.0),
        "叶绿素a": (chl_a, 0.1, 300.0),
    }

    for param_name, (value, lower, upper) in params_to_validate.items():
        if not isinstance(value, (int, float)):
            raise TypeError(f"{param_name} 必须为数值类型。")
        if value < lower or value > upper:
            raise ValueError(f"{param_name} = {value}，超出合理范围 [{lower}, {upper}]。")

    if odor_type not in ["GSM", "2-MIB"]:
        raise ValueError(f"odor_type 必须为 'GSM' 或 '2-MIB'，当前传入：{odor_type}")

    # --- 预测嗅味物质浓度 ---
    if model is not None:
        # 训练特征名 → 输入值 的映射（与 _RISK_MODEL_FEATURES 一一对应）。
        _feature_values: dict = {
            "水温": water_temp, "pH": ph, "DO": do_val, "浊度": turbidity,
            "TN": tn, "TP": tp, "NH3-N": nh3n, "CODMn": codmn, "叶绿素a": chl_a,
        }
        order: List[str] = feature_names if feature_names is not None else _RISK_MODEL_FEATURES
        _missing = [f for f in order if f not in _feature_values]
        if _missing:
            raise ValueError(
                f"模型包含风险预警输入中不存在的特征 {_missing}，无法对齐。"
                f"请用 {_RISK_MODEL_FEATURES} 中的指标训练模型。"
            )
        features = np.array([[_feature_values[f] for f in order]], dtype=float)
        if scaler is not None:
            features = scaler.transform(features)
        predicted_concentration = float(model.predict(features)[0])
    else:
        # 简易经验公式估算
        # 基于文献中 GSM/2-MIB 与叶绿素a和水温的典型关系
        chl_factor = chl_a * 0.25
        temp_factor = max(0, water_temp - 15) * 0.6
        tp_factor = tp * 30
        base_prediction = chl_factor + temp_factor + tp_factor

        if odor_type == "GSM":
            predicted_concentration = base_prediction * 1.1
        else:
            predicted_concentration = base_prediction * 0.95

        # 加入 ±10% 随机噪声模拟预测不确定性
        np.random.seed(abs(hash(f"{water_temp}{ph}{chl_a}{odor_type}")) % (2**31))
        noise = np.random.normal(0, max(predicted_concentration * 0.1, 0.1))
        predicted_concentration += noise

    predicted_concentration = max(0.01, round(predicted_concentration, 2))

    # --- 判定风险等级 ---
    risk_level: str = "🔴 严重风险"
    risk_info: dict = RISK_LEVELS["🔴 严重风险"]
    for upper_bound, level_name in RISK_THRESHOLDS:
        if predicted_concentration <= upper_bound:
            risk_level = level_name
            risk_info = RISK_LEVELS[level_name]
            break

    result: Dict[str, Any] = {
        "嗅味物质类型": odor_type,
        "预测浓度": predicted_concentration,
        "浓度单位": "ng/L",
        "感官阈值": ODORANT_THRESHOLDS.get(odor_type, 10.0),
        "风险等级": risk_level,
        "风险描述": risk_info["描述"],
        "处理建议": risk_info["建议"],
        "输入参数": {
            "水温": water_temp, "pH": ph, "溶解氧": do_val,
            "浊度": turbidity, "TN": tn, "TP": tp,
            "NH3-N": nh3n, "CODMn": codmn, "叶绿素a": chl_a,
        },
        "预测模型": "经验公式估算" if model is None else "多元线性回归模型",
    }
    return result


def train_risk_model(
    df: pd.DataFrame,
    odor_type: str = "GSM",
) -> Tuple[Optional[LinearRegression], Optional[StandardScaler], List[str]]:
    """
    用固定的 9 项核心指标训练风险预警用的线性回归模型。

    该函数确保训练特征与 predict_odor_risk 的 9 个输入严格对齐，避免「驱动因子
    分析」页面自由选择特征后，其 scaler 特征数与风险预警输入不一致而触发
    「X has N features, but Scaler is expecting M features」报错。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    odor_type : str
        目标嗅味物质，'GSM' 或 '2-MIB'。

    返回
    ----
    Tuple[Optional[LinearRegression], Optional[StandardScaler], List[str]]
        (模型, 标准化器, 实际使用的特征列)。样本/特征不足时返回 (None, None, [])。
    """
    cols: List[str] = [c for c in _RISK_MODEL_FEATURES if c in df.columns]
    if len(cols) < 2:
        return None, None, []
    if odor_type not in df.columns or df[odor_type].isna().all():
        return None, None, []
    try:
        result = build_linear_regression_model(
            df, target_col=odor_type, predictor_cols=cols,
        )
    except Exception as e:  # 样本量不足 / 特征数值异常等
        print(f"  [信息] 风险预警模型训练失败（{e}），改用经验公式。")
        return None, None, []
    return result["模型对象"], result["标准化器"], cols


# ============================================================================
# 风险驱动指标诊断
# ============================================================================

def diagnose_indicators(
    water_temp: float,
    ph: float,
    do_val: float,
    turbidity: float,
    tn: float,
    tp: float,
    nh3n: float,
    codmn: float,
    chl_a: float,
) -> List[Dict[str, Any]]:
    """
    对 9 项水质指标逐一诊断，指出哪些指标偏高/偏低、处于何种水质等级，从而说明
    当前风险等级具体由哪个数据值引起，让预警结果「有据可查、可追溯」。

    各指标参考阈值依据：GB 3838-2002（湖库标准）、GB 5749-2022 感官阈值及
    OECD 营养状态分级（叶绿素a）。

    返回
    ----
    List[Dict[str, Any]]
        每个元素描述一项指标，按「风险驱动强度」从高到低排序，字段：
        - 指标 / 数值 / 单位
        - 状态：'偏高' | '偏低' | '正常'
        - 等级说明：如 'Ⅳ类'、'富营养化'、'严重藻华' 等
        - 说明：该指标当前水平意味着什么
        - 风险驱动：True 表示该指标是当前风险的主要来源
    """
    results: List[Dict[str, Any]] = []

    def _add(name: str, value: float, unit: str, status: str,
             level: str, desc: str, driver: bool) -> None:
        results.append({
            "指标": name, "数值": value, "单位": unit, "状态": status,
            "等级说明": level, "说明": desc, "风险驱动": driver,
        })

    # --- 叶绿素a（产嗅藻类生物量的直接指标，风险首要驱动）---
    if chl_a > 75:
        _add("叶绿素a", chl_a, "μg/L", "偏高", "严重藻华",
             "叶绿素a 远超富营养化上限，藻类大量增殖，是 GSM/2-MIB 的首要来源。", True)
    elif chl_a > 25:
        _add("叶绿素a", chl_a, "μg/L", "偏高", "超富营养化",
             "叶绿素a 偏高，产嗅蓝藻/放线菌增殖活跃，驱动嗅味物质累积。", True)
    elif chl_a > 8:
        _add("叶绿素a", chl_a, "μg/L", "偏高", "富营养化",
             "叶绿素a 处于富营养化水平，具备产嗅风险。", True)
    else:
        _add("叶绿素a", chl_a, "μg/L", "正常", "中营养及以下",
             "叶绿素a 正常，藻类生物量较低。", False)

    # --- 水温（藻类增殖与产嗅速率的关键环境因子）---
    if water_temp > 28:
        _add("水温", water_temp, "℃", "偏高", "藻华易发",
             "水温偏高，藻类代谢与产嗅速率显著加快。", True)
    elif water_temp > 20:
        _add("水温", water_temp, "℃", "偏高", "藻类生长活跃",
             "水温较高，利于藻类增殖。", True)
    else:
        _add("水温", water_temp, "℃", "正常", "不适宜藻类大量增殖",
             "水温正常，不利于藻类大量增殖。", False)

    # --- 总磷 TP（藻类生长的关键限制性营养盐）---
    if tp > 0.2:
        _add("TP", tp, "mg/L", "偏高", "劣Ⅴ类",
             "总磷严重超标，营养盐充足，直接驱动藻华与产嗅。", True)
    elif tp > 0.1:
        _add("TP", tp, "mg/L", "偏高", "Ⅴ类",
             "总磷偏高（Ⅴ类），藻类增殖的营养限制被解除。", True)
    elif tp > 0.05:
        _add("TP", tp, "mg/L", "偏高", "Ⅳ类",
             "总磷偏高（Ⅳ类），富营养化风险上升。", True)
    else:
        _add("TP", tp, "mg/L", "正常", "Ⅲ类及以下",
             "总磷正常，营养盐水平较低。", False)

    # --- 总氮 TN ---
    if tn > 2.0:
        _add("TN", tn, "mg/L", "偏高", "劣Ⅴ类",
             "总氮严重超标，为藻类提供充足氮源。", True)
    elif tn > 1.5:
        _add("TN", tn, "mg/L", "偏高", "Ⅴ类",
             "总氮偏高（Ⅴ类）。", False)
    elif tn > 1.0:
        _add("TN", tn, "mg/L", "偏高", "Ⅳ类",
             "总氮偏高（Ⅳ类）。", False)
    else:
        _add("TN", tn, "mg/L", "正常", "Ⅲ类及以下",
             "总氮正常。", False)

    # --- pH ---
    if ph > 8.5:
        _add("pH", ph, "", "偏高", "偏碱",
             "pH 偏高，反映藻类光合作用旺盛，大量消耗 CO₂。", False)
    elif ph < 6.5:
        _add("pH", ph, "", "偏低", "偏酸",
             "pH 偏低，可能抑制藻类生长。", False)
    else:
        _add("pH", ph, "", "正常", "中性",
             "pH 正常（6.5~8.5）。", False)

    # --- 溶解氧 DO ---
    if do_val < 3:
        _add("溶解氧", do_val, "mg/L", "偏低", "严重缺氧",
             "溶解氧严重偏低，可能与有机物分解/藻类死亡耗氧有关。", False)
    elif do_val < 5:
        _add("溶解氧", do_val, "mg/L", "偏低", "缺氧",
             "溶解氧偏低（低于湖库Ⅲ类标准 5 mg/L）。", False)
    elif do_val > 12:
        _add("溶解氧", do_val, "mg/L", "偏高", "过饱和",
             "溶解氧过饱和，指示藻类光合作用剧烈产氧。", False)
    else:
        _add("溶解氧", do_val, "mg/L", "正常", "适宜",
             "溶解氧正常。", False)

    # --- 浊度 ---
    if turbidity > 50:
        _add("浊度", turbidity, "NTU", "偏高", "显著偏高",
             "浊度显著偏高，水体浑浊，可能伴随大量悬浮藻类/颗粒。", False)
    elif turbidity > 10:
        _add("浊度", turbidity, "NTU", "偏高", "偏高",
             "浊度偏高。", False)
    else:
        _add("浊度", turbidity, "NTU", "正常", "较低",
             "浊度正常。", False)

    # --- 氨氮 NH3-N ---
    if nh3n > 2.0:
        _add("NH3-N", nh3n, "mg/L", "偏高", "显著偏高",
             "氨氮显著偏高，指示外源污染输入。", False)
    elif nh3n > 1.0:
        _add("NH3-N", nh3n, "mg/L", "偏高", "偏高",
             "氨氮偏高（超过湖库Ⅲ类标准 1 mg/L）。", False)
    else:
        _add("NH3-N", nh3n, "mg/L", "正常", "Ⅲ类及以下",
             "氨氮正常。", False)

    # --- 高锰酸盐指数 CODMn ---
    if codmn > 15:
        _add("CODMn", codmn, "mg/L", "偏高", "劣Ⅴ类",
             "高锰酸盐指数严重超标，有机污染负荷高。", False)
    elif codmn > 10:
        _add("CODMn", codmn, "mg/L", "偏高", "Ⅴ类",
             "高锰酸盐指数偏高（Ⅴ类）。", False)
    elif codmn > 6:
        _add("CODMn", codmn, "mg/L", "偏高", "Ⅳ类",
             "高锰酸盐指数偏高（Ⅳ类）。", False)
    else:
        _add("CODMn", codmn, "mg/L", "正常", "Ⅲ类及以下",
             "高锰酸盐指数正常。", False)

    # 风险驱动指标优先、再按状态（偏高 > 偏低 > 正常）排序，直观呈现风险来源。
    _order_map = {"偏高": 0, "偏低": 1, "正常": 2}
    results.sort(key=lambda d: (0 if d["风险驱动"] else 1, _order_map[d["状态"]]))
    return results


# ============================================================================
# 方差分析（ANOVA）
# ============================================================================

def run_anova_analysis(
    df: pd.DataFrame,
    value_col: str,
    group_col: str
) -> Dict[str, Any]:
    """
    执行单因素方差分析（ANOVA），检验不同分组间某指标均值是否存在显著差异。

    同时提供 Kruskal-Wallis 非参数检验作为补充
    （不要求数据满足正态性和方差齐性假设）。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    value_col : str
        待检验的数值变量列名。
    group_col : str
        分组变量列名。

    返回
    ----
    Dict[str, Any]
        包含 F 统计量、p 值、各组描述统计等信息。
    """
    from scipy.stats import f_oneway, kruskal

    _validate_df(df)
    if value_col not in df.columns:
        raise ValueError(f"列 '{value_col}' 在数据中不存在。")
    if group_col not in df.columns:
        raise ValueError(f"列 '{group_col}' 在数据中不存在。")

    groups = df[group_col].unique()
    if len(groups) < 2:
        raise ValueError(f"分组变量至少需要 2 个不同水平，当前只有 {len(groups)} 个。")

    group_data_list: list = []
    group_stats: dict = {}
    excluded_groups: list = []
    for grp_name in groups:
        grp_values = df.loc[df[group_col] == grp_name, value_col].dropna().values
        if len(grp_values) < 3:
            # 样本量不足的分组直接剔除并在结果中注明，避免因个别分组缺数据而整体报错。
            excluded_groups.append({
                "分组": str(grp_name),
                "有效样本量": int(len(grp_values)),
            })
            continue
        group_data_list.append(grp_values)
        group_stats[str(grp_name)] = {
            "样本量": int(len(grp_values)),
            "均值": round(float(np.mean(grp_values)), 3),
            "标准差": round(float(np.std(grp_values, ddof=1)), 3),
            "最小值": round(float(np.min(grp_values)), 3),
            "最大值": round(float(np.max(grp_values)), 3),
        }

    if len(group_data_list) < 2:
        _excl = "、".join(g["分组"] for g in excluded_groups) if excluded_groups else "无"
        raise ValueError(
            f"剔除有效样本量<3 的分组后，剩余 {len(group_data_list)} 个分组（需 ≥2），"
            f"无法进行方差分析。被剔除分组：{_excl}"
        )
    if excluded_groups:
        print(
            "  [信息] 方差分析：已剔除有效样本量<3 的分组："
            + "、".join(g["分组"] for g in excluded_groups)
            + "。"
        )

    f_stat, anova_p = f_oneway(*group_data_list)
    h_stat, kw_p = kruskal(*group_data_list)

    def _sig_label(p: float) -> str:
        if p < 0.001:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < 0.05:
            return "*"
        return "不显著"

    result: Dict[str, Any] = {
        "检验变量": value_col,
        "分组变量": group_col,
        "分组水平": list(group_stats.keys()),
        "ANOVA_F统计量": round(float(f_stat), 4),
        "ANOVA_p值": round(float(anova_p), 6),
        "ANOVA显著性": _sig_label(anova_p),
        "KruskalWallis_H统计量": round(float(h_stat), 4),
        "KruskalWallis_p值": round(float(kw_p), 6),
        "KruskalWallis显著性": _sig_label(kw_p),
        "分组描述统计": group_stats,
        "剔除分组": excluded_groups,
    }
    return result


# ============================================================================
# 模型交叉验证
# ============================================================================

def evaluate_model_cv(
    df: pd.DataFrame,
    target_col: str,
    predictor_cols: List[str],
    cv_folds: int = 5,
    random_state: int = 42,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """
    执行 K 折交叉验证，评估线性回归模型的稳健性和泛化能力。

    参数
    ----
    df : pd.DataFrame
        监测数据集。
    target_col : str
        目标变量列名。
    predictor_cols : List[str]
        预测变量列名列表。
    cv_folds : int
        交叉验证折数，默认 5。
    random_state : int
        随机种子。

    返回
    ----
    Dict[str, Any]
        包含各折 R² 得分、平均 R² 和标准差等信息的字典。
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_score

    _validate_df(df)
    _validate_numeric_columns(df, [target_col] + predictor_cols)

    max_folds = min(20, len(df) // 3)
    if cv_folds < 2 or cv_folds > max_folds:
        raise ValueError(f"cv_folds 应在 [2, {max_folds}] 之间，当前传入：{cv_folds}")

    X, y, n_samples, n_imputed = _prepare_model_data(df, target_col, predictor_cols)
    if n_samples < cv_folds * 3:
        raise ValueError(f"有效样本量不足（{n_samples}）以进行 {cv_folds} 折交叉验证。")
    if n_imputed:
        print(f"  [信息] 交叉验证：对预测变量 {n_imputed} 个缺失值做了中位数填充。")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = Ridge(alpha=alpha)
    r2_scores = cross_val_score(model, X_scaled, y, cv=cv_folds, scoring="r2")
    neg_mse_scores = cross_val_score(model, X_scaled, y, cv=cv_folds, scoring="neg_mean_squared_error")
    rmse_scores = np.sqrt(-neg_mse_scores)

    result: Dict[str, Any] = {
        "模型类型": "岭回归（Ridge）",
        "正则化强度α": round(alpha, 4),
        "交叉验证折数": cv_folds,
        "各折R2得分": [round(float(s), 4) for s in r2_scores],
        "平均R2": round(float(r2_scores.mean()), 4),
        "R2标准差": round(float(r2_scores.std(ddof=1)), 4),
        "各折RMSE": [round(float(s), 4) for s in rmse_scores],
        "平均RMSE": round(float(rmse_scores.mean()), 4),
        "RMSE标准差": round(float(rmse_scores.std(ddof=1)), 4),
        "样本总量": int(n_samples),
    }
    return result


# ============================================================================
# 模块主入口（测试用）
# ============================================================================

if __name__ == "__main__":
    """模块自测代码：测试统计分析和风险预测功能。"""
    print("=" * 60)
    print("《长三角湖库水体理化特征与嗅味污染多维分析平台 V1.0》")
    print("统计分析与风险预警模型模块 - 自测运行")
    print("=" * 60)

    import sys
    sys.path.insert(0, ".")
    from data_mock import generate_full_mock_dataset
    from process_data import clean_dataset, fill_missing_values

    print("\n[1/6] 生成模拟数据...")
    raw_df = generate_full_mock_dataset(samples_per_period=15)
    df = clean_dataset(raw_df)
    df = fill_missing_values(df, strategy="mean")

    print("\n[2/6] 执行相关性分析...")
    corr_result = run_correlation_analysis(df, target_cols=["GSM", "2-MIB"], method="pearson")
    print(f"相关性分析完成，共 {len(corr_result)} 对变量关系。")
    print("Top 5 相关关系：")
    print(corr_result.head().to_string())

    print("\n[3/6] 构建线性回归模型...")
    lr_result = build_linear_regression_model(
        df, target_col="GSM",
        predictor_cols=["水温", "pH", "DO", "浊度", "TN", "TP", "NH3-N", "CODMn", "叶绿素a"],
    )
    print(f"训练集 R² = {lr_result['训练集_R2']}, 测试集 R² = {lr_result['测试集_R2']}")

    print("\n[4/6] 分析特征重要性...")
    importance_df = analyze_feature_importance_rf(
        df, target_col="GSM",
        predictor_cols=["水温", "pH", "DO", "浊度", "TN", "TP", "NH3-N", "CODMn", "叶绿素a"],
    )
    print(importance_df.to_string())

    print("\n[5/6] 执行嗅味物质超标风险预测...")
    risk_result = predict_odor_risk(
        water_temp=26.0, ph=8.2, do_val=5.5, turbidity=25.0,
        tn=2.5, tp=0.15, nh3n=0.35, codmn=6.0, chl_a=45.0, odor_type="GSM",
    )
    print(f"预测浓度：{risk_result['预测浓度']} ng/L → {risk_result['风险等级']}")

    print("\n[6/6] 执行方差分析...")
    anova_result = run_anova_analysis(df, value_col="GSM", group_col="监测时段")
    print(f"ANOVA：F={anova_result['ANOVA_F统计量']}, p={anova_result['ANOVA_p值']} ({anova_result['ANOVA显著性']})")

    print("\n" + "=" * 60)
    print("自测完成！统计分析与风险预警模型模块所有函数均正常运行。")
    print("=" * 60)
