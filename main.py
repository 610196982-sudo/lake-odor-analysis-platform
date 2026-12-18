# -*- coding: utf-8 -*-
"""
==============================================================================
模块名称：main.py
所属系统：《长三角湖库水体理化特征与嗅味污染多维分析平台 V1.0》
功能描述：系统主程序
          —— 基于 Streamlit 框架的 Web 交互界面，整合数据导入、数据清洗、
             时空特征可视化、驱动因子相关性分析、嗅味物质超标风险预警
             等全部功能模块。所有界面元素使用标准中文学术表达。
==============================================================================

启动方式：
    streamlit run main.py

依赖库：
    - streamlit
    - pandas
    - numpy
    - matplotlib
    - seaborn
    - scipy
    - scikit-learn
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# ============================================================================
# Streamlit 页面全局配置
# ============================================================================

st.set_page_config(
    page_title="湖库水体嗅味污染监测-预警平台",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# 导入自定义模块
# ============================================================================

# 确保当前目录在 Python 搜索路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Windows 控制台默认 GBK，含 "↔" 等非 GBK 字符的 print 会抛 UnicodeEncodeError；
# 统一 stdout/stderr 为 UTF-8，避免本地运行与打包 exe 崩溃。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from process_data import (
    load_dataset_from_csv,
    load_dataset_from_excel,
    filter_by_lake,
    filter_by_period,
    aggregate_by_group,
    normalize_columns,
    smart_import,
    DRIVER_COLUMNS,
)
from visualize import (
    plot_temporal_trend,
    plot_gis_map,
    is_plotly_figure,
    is_folium_map,
    folium_map_to_html,
    save_figure,
    figure_to_fullscreen_html,
)
from model import (
    run_correlation_analysis,
    select_significant_features,
    build_linear_regression_model,
    analyze_feature_importance_rf,
    predict_odor_risk,
    train_risk_model,
    run_anova_analysis,
    evaluate_model_cv,
    diagnose_indicators,
    RISK_LEVELS,
    RISK_STANDARD_SOURCE,
)


# ============================================================================
# 会话状态初始化
# ============================================================================

def init_session_state() -> None:
    """
    初始化 Streamlit 会话状态，用于在页面切换间保持数据。
    """
    # 初始化主数据集
    if "main_dataset" not in st.session_state:
        st.session_state["main_dataset"] = None

    # 初始化模型训练结果
    if "trained_model" not in st.session_state:
        st.session_state["trained_model"] = None

    # 初始化标准化器
    if "scaler" not in st.session_state:
        st.session_state["scaler"] = None

    # 初始化数据来源标记
    if "data_source" not in st.session_state:
        st.session_state["data_source"] = "尚未导入数据"

    # 初始化当前页面（用于首页核心功能卡片跳转与侧边栏导航同步）
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "系统首页"


# ============================================================================
# CSS 自定义样式
# ============================================================================

def apply_custom_css() -> None:
    """
    注入自定义 CSS 样式，采用现代科技风格。
    """
    st.markdown(
        """
        <style>
        /* 注：不加载 Google Fonts（国内被墙），直接用系统自带中文字体 */
        html, body, [class*="css"] {
            font-family: 'Microsoft YaHei', 'PingFang SC', 'SimHei', 'Noto Sans SC', sans-serif;
        }

        /* 全局字号整体放大 1.2 倍：所有 rem 单位（含 Streamlit 默认组件与自定义样式）
           统一随根字号缩放，默认 16px → 19.2px，保持紧凑。 */
        html {
            font-size: 120% !important;
        }

        /* 主标题 */
        .main-title {
            font-size: 2.0rem;
            font-weight: 600;
            color: #16425b;
            text-align: center;
            padding: 30px 0 8px 0;
            margin-bottom: 6px;
            letter-spacing: 2px;
        }

        /* 副标题 */
        .sub-title {
            text-align: center;
            color: #64748b;
            font-size: 0.95rem;
            margin-bottom: 30px;
            letter-spacing: 1px;
        }

        /* 首页顶部 Banner 容器（浅蓝绿渐变聚焦） */
        .hero-banner {
            background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
            border: 1px solid #d7e8e6;
            border-radius: 16px;
            padding: 22px 24px 16px 24px;
            margin: 6px 0 22px 0;
            text-align: center;
        }
        .hero-banner .main-title {
            padding: 0 0 6px 0;
            margin-bottom: 2px;
        }
        .hero-banner .sub-title {
            margin-bottom: 0;
        }

        /* 模块标题 */
        .module-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #16425b;
            border-left: 3px solid #0e7490;
            padding-left: 14px;
            margin: 28px 0 14px 0;
        }

        /* 项目背景 */
        .bg-intro {
            background: #f7fbfa;
            border: 1px solid #e3e8e6;
            border-radius: 8px;
            padding: 14px 18px;
            margin: 0 0 14px 0;
            color: #475569;
            line-height: 1.9;
            font-size: 0.9rem;
            text-align: justify;
        }
        .bg-card {
            background: #ffffff;
            border: 1px solid #d7e8e6;
            border-top: 3px solid #0e7490;
            border-radius: 10px;
            padding: 16px 16px;
            min-height: 138px;
            text-align: center;
            box-shadow: 0 2px 6px rgba(14, 116, 144, 0.06);
        }
        .bg-card .bg-icon {
            font-size: 1.5rem;
            margin-bottom: 6px;
        }
        .bg-card .bg-title {
            font-weight: 700;
            color: #16425b;
            font-size: 0.95rem;
            margin-bottom: 6px;
        }
        .bg-card .bg-text {
            color: #64748b;
            font-size: 0.8rem;
            line-height: 1.6;
            text-align: justify;
        }

        /* 技术路线图（分支流程图） */
        .roadmap {
            display: flex;
            flex-direction: column;
            align-items: center;
            margin: 6px 0 0 0;
        }
        .rm-stage-label {
            width: 100%;
            max-width: 900px;
            text-align: center;
            font-weight: 700;
            color: #16425b;
            font-size: 0.88rem;
            letter-spacing: 2px;
            margin: 2px 0 8px 0;
            padding: 4px 0;
            background: #f2f8f7;
            border: 1px solid #e3e8e6;
            border-radius: 6px;
        }
        .rm-row {
            display: flex;
            gap: 12px;
            width: 100%;
            max-width: 900px;
        }
        .rm-box {
            flex: 1 1 0;
            background: #ffffff;
            border: 1px solid #d7e8e6;
            border-top: 3px solid #0e7490;
            border-radius: 10px;
            padding: 12px 16px;
            text-align: center;
            box-shadow: 0 2px 6px rgba(14, 116, 144, 0.05);
        }
        .rm-box.rm-full {
            width: 100%;
            max-width: 900px;
            flex: none;
        }
        .rm-box .rm-title {
            font-weight: 700;
            font-size: 0.9rem;
            margin-bottom: 6px;
            letter-spacing: 1px;
        }
        .rm-box .rm-items {
            color: #475569;
            font-size: 0.8rem;
            line-height: 1.7;
        }
        .rm-arrow {
            color: #9db8b8;
            font-size: 1.1rem;
            line-height: 1.4;
            margin: 0;
        }

        /* 信息框 */
        .info-box {
            background-color: #f2f8f7;
            border: 1px solid #d7e8e6;
            padding: 16px 20px;
            border-radius: 6px;
            margin: 10px 0;
            font-size: 0.92rem;
            line-height: 1.8;
            color: #475569;
        }

        /* 信息提示条（浅青背景 Callout） */
        .info-callout {
            background: #e8f4fb;
            border: 1px solid #cde6f5;
            border-left: 4px solid #0e7490;
            border-radius: 8px;
            padding: 12px 16px;
            margin: 14px 0 4px 0;
            color: #16425b;
            display: flex;
            align-items: flex-start;
            gap: 10px;
            line-height: 1.6;
        }
        .info-callout-icon {
            font-size: 1.1rem;
            line-height: 1.4;
        }

        /* 成功提示框 */
        .success-box {
            background-color: #f0f7f4;
            border: 1px solid #a3cfbb;
            padding: 14px 18px;
            border-radius: 6px;
            margin: 10px 0;
            color: #1e6e3e;
        }

        /* 警告提示框 */
        .warning-box {
            background-color: #fefaf0;
            border: 1px solid #f0c78e;
            padding: 14px 18px;
            border-radius: 6px;
            margin: 10px 0;
            color: #8a6d14;
        }

        /* 错误提示框 */
        .error-box {
            background-color: #fdf5f5;
            border: 1px solid #e0a6a6;
            padding: 14px 18px;
            border-radius: 6px;
            margin: 10px 0;
            color: #a94442;
        }

        /* 数据统计数字卡片 */
        .stat-card {
            background: #ffffff;
            border: 1px solid #e3e8e6;
            border-top: 3px solid #0e7490;
            border-radius: 10px;
            padding: 22px 18px;
            text-align: center;
            color: #16425b;
            min-height: 100px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 2px 6px rgba(14, 116, 144, 0.07);
        }
        .stat-card .stat-value {
            font-size: 2.2rem;
            font-weight: 700;
            letter-spacing: 1px;
            color: #0e7490;
        }
        .stat-card .stat-label {
            font-size: 0.8rem;
            color: #64748b;
            margin-top: 4px;
            letter-spacing: 1px;
        }
        .stat-card .stat-empty {
            color: #9db8b8;
            font-weight: 600;
        }

        /* 核心功能卡片：整卡容器（图标 + 标题 + 说明合成一张卡） */
        [class*="st-key-func_card_"] {
            background: #ffffff;
            border: 1px solid #d7e8e6;
            border-radius: 12px;
            padding: 14px 12px;
            text-align: center;
            display: flex;
            flex-direction: column;
            justify-content: center;
            min-height: 90px;
            box-shadow: 0 2px 6px rgba(14, 116, 144, 0.06);
            transition: all 0.25s ease;
        }
        [class*="st-key-func_card_"]:hover {
            border-color: #0e7490;
            box-shadow: 0 8px 18px rgba(14, 116, 144, 0.18);
            transform: translateY(-3px);
        }
        [class*="st-key-func_card_"] .stButton > button[kind="secondary"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            min-height: auto !important;
            padding: 2px 0 !important;
            font-weight: 600;
            color: #16425b;
        }
        [class*="st-key-func_card_"] .stButton > button[kind="secondary"]:hover {
            transform: none !important;
            box-shadow: none !important;
            border-color: transparent !important;
            color: #0e7490 !important;
        }

        /* 分析流程：水平步骤条 */
        .workflow {
            display: flex;
            align-items: flex-start;
            justify-content: center;
            background: #f7fbfa;
            border: 1px solid #e3e8e6;
            border-radius: 12px;
            padding: 26px 20px 22px 20px;
            margin: 8px 0 0 0;
        }
        .workflow-step {
            position: relative;
            flex: 1 1 0;
            text-align: center;
        }
        .workflow-step .step-num {
            display: inline-block;
            width: 48px;
            height: 48px;
            line-height: 48px;
            border-radius: 50%;
            background: #0e7490;
            color: #fff;
            font-weight: 700;
            font-size: 1.15rem;
            position: relative;
            z-index: 1;
        }
        .workflow-step .step-text {
            margin-top: 10px;
            font-size: 0.85rem;
            color: #16425b;
            font-weight: 600;
        }
        .workflow-step .step-sub {
            font-size: 0.72rem;
            color: #64748b;
            margin-top: 2px;
        }
        .workflow-step::after {
            content: '';
            position: absolute;
            top: 24px;
            left: calc(50% + 28px);
            width: calc(100% - 56px);
            height: 3px;
            background: linear-gradient(90deg, #0e7490, #b7d8e0);
        }
        .workflow-step:last-child::after {
            display: none;
        }

        /* 页脚 */
        .footer {
            text-align: center;
            color: #94a3b8;
            padding: 28px 0;
            border-top: 1px solid #d7e8e6;
            margin-top: 50px;
            font-size: 0.78rem;
            letter-spacing: 1px;
        }

        /* ======== 侧边栏高级样式 ======== */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #e9f4f3 0%, #ffffff 100%);
            border-right: 1px solid #d7e8e6;
        }
        /* 让侧边栏内容纵向撑满，便于把底部版权信息固定在底部 */
        [data-testid="stSidebarContent"] {
            display: flex;
            flex-direction: column;
        }
        [data-testid="stSidebarUserContent"] {
            display: flex;
            flex-direction: column;
            flex: 1;
        }
        [data-testid="stSidebarUserContent"] > div {
            display: flex;
            flex-direction: column;
            flex: 1;
        }
        .sidebar-brand {
            text-align: center;
            padding: 20px 12px 14px 12px;
        }
        .sidebar-brand-icon {
            font-size: 2.2rem;
            margin-bottom: 6px;
        }
        .sidebar-brand-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #16425b;
            margin: 0;
            letter-spacing: 0.5px;
            line-height: 1.4;
        }
        .sidebar-brand-sub {
            font-size: 0.95rem;
            color: #7ea0a8;
            margin: 4px 0 0 0;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .sidebar-divider {
            height: 1px;
            background: linear-gradient(90deg, transparent, #e3e8e6, transparent);
            margin: 6px 12px;
        }

        /* 导航 radio — 全宽一致卡片式 */
        section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
            flex-direction: column !important;
            gap: 3px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] > div > div {
            width: 100% !important;
            flex: 1 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label {
            display: flex !important;
            width: 100% !important;
            padding: 10px 14px !important;
            border-radius: 8px !important;
            font-size: 0.9rem !important;
            color: #475569 !important;
            cursor: pointer !important;
            transition: all 0.15s ease !important;
            box-sizing: border-box !important;
            margin: 0 !important;
        }
        /* 隐藏默认 radio 圆点（圆点是 label 的第一个子 div），只保留文字导航项 */
        section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
            display: none !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background-color: #e6f3f1 !important;
            color: #0e7490 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background-color: #d5efee !important;
            color: #0e7490 !important;
            font-weight: 600 !important;
            box-shadow: inset 4px 0 0 0 #0e7490 !important;
        }

        .sidebar-footer {
            font-size: 0.7rem;
            color: #94a3b8;
            text-align: center;
            line-height: 1.6;
            margin-top: auto;
            padding-top: 18px;
        }
        .sidebar-status {
            background: #e8f5f3;
            border-left: 3px solid #0e7490;
            border-radius: 4px;
            padding: 8px 12px;
            margin-top: 10px;
        }
        .sidebar-status p {
            font-size: 0.72rem;
            color: #0e7490;
            margin: 0;
        }

        /* Streamlit 默认红色 → 亮蓝 */
        :root {
            --primary-color: #0e7490;
        }
        .stButton > button {
            background-color: #0e7490 !important;
            border-color: #0e7490 !important;
            color: #fff !important;
        }
        /* 首页核心功能卡片按钮（默认 secondary 按钮，样式化为白色卡片） */
        .stButton > button[kind="secondary"] {
            background: #ffffff !important;
            border: 1px solid #d7e8e6 !important;
            color: #16425b !important;
            border-radius: 10px;
            min-height: 72px;
            font-weight: 600;
            box-shadow: none;
            transition: all 0.25s ease;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: #0e7490 !important;
            color: #0e7490 !important;
            box-shadow: 0 4px 14px rgba(14, 116, 144, 0.14);
            transform: translateY(-2px);
        }
        .stTextInput > div > div > input:focus,
        .stSelectbox > div > div > div:focus {
            border-color: #0e7490 !important;
            box-shadow: 0 0 0 1px #0e7490 !important;
        }
        input[type="checkbox"]:checked,
        input[type="radio"]:checked {
            accent-color: #0e7490;
        }
        [data-testid="stSlider"] [role="slider"] {
            background-color: #0e7490 !important;
        }
        .stProgress > div > div > div {
            background-color: #0e7490 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# 页面：系统首页
# ============================================================================

def render_home_page() -> None:
    """
    渲染系统首页，科技感数据驾驶舱风格。
    """
    # --- Hero 区域（顶部 Banner） ---
    st.markdown(
        '<div class="hero-banner">'
        '<div class="main-title">湖库水体嗅味污染监测-预警平台</div>'
        '<p class="sub-title">'
        '基于多源环境理化指标 · 驱动因子识别 · 风险智能预警</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    # --- 项目背景 ---
    st.markdown('<div class="module-title">项目背景</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="bg-intro">'
        '长三角地区湖库水系密集，水体富营养化及季节性藻类水华引发的嗅味问题突出。'
        '本项目选取长三角 6 个典型湖库（太湖、淀山湖、玄武湖、长荡湖、南湖、潜明水库）'
        '共 8 个监测断面，按月开展原位监测与实验室检测，系统测定现场理化指标'
        '（水温、pH、溶解氧、电导率、氧化还原电位、浊度）及嗅味物质'
        '（土臭素 GSM、2-甲基异莰醇 2-MIB）、营养盐与藻类指标。'
        '</div>',
        unsafe_allow_html=True,
    )
    bg_cols = st.columns(3)
    bg_items = [
        ("🎯", "研究对象",
         "长三角 6 个典型湖库、8 个监测断面，覆盖浅水风浪湖泊、城市湖泊与深水水库。"),
        ("🧪", "监测体系",
         "现场理化指标 + 实验室嗅味物质（HS-SPME-GC-MS）、营养盐与藻类联合测定。"),
        ("🛡️", "平台目标",
         "揭示嗅味物质时空分布、识别关键驱动因子、对嗅味超标风险分级预警。"),
    ]
    for col, (icon, title, desc) in zip(bg_cols, bg_items):
        with col:
            st.markdown(
                f'<div class="bg-card">'
                f'<div class="bg-icon">{icon}</div>'
                f'<div class="bg-title">{title}</div>'
                f'<div class="bg-text">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # --- 技术路线图 ---
    st.markdown('<div class="module-title">技术路线</div>', unsafe_allow_html=True)

    _rm = []
    _rm.append(
        '<div class="rm-box rm-full" style="border-top-color:#16425b;">'
        '<div class="rm-title" style="color:#16425b;">研究对象</div>'
        '<div class="rm-items">长三角 6 个典型湖库 · 8 个监测断面'
        '（太湖、淀山湖、玄武湖、长荡湖、南湖、潜明水库）</div>'
        '</div>'
    )
    _rm.append('<div class="rm-arrow">▼</div>')

    _rm.append('<div class="rm-stage-label">多源数据采集</div>')
    _rm.append(
        '<div class="rm-row">'
        '<div class="rm-box" style="border-top-color:#66c2a5;">'
        '<div class="rm-title" style="color:#66c2a5;">现场监测</div>'
        '<div class="rm-items">水温 · pH · 溶解氧<br>电导率 · ORP · 浊度</div>'
        '</div>'
        '<div class="rm-box" style="border-top-color:#8da0cb;">'
        '<div class="rm-title" style="color:#8da0cb;">实验室检测</div>'
        '<div class="rm-items">嗅味物质 GSM · 2-MIB<br>营养盐 · 叶绿素a · 藻密度</div>'
        '</div>'
        '<div class="rm-box" style="border-top-color:#fc8d62;">'
        '<div class="rm-title" style="color:#fc8d62;">地理信息</div>'
        '<div class="rm-items">点位经纬度<br>多底图 GIS</div>'
        '</div>'
        '</div>'
    )
    _rm.append('<div class="rm-arrow">▼</div>')

    _rm.append(
        '<div class="rm-box rm-full" style="border-top-color:#0e7490;">'
        '<div class="rm-title" style="color:#0e7490;">数据预处理</div>'
        '<div class="rm-items">低于检出限处理 · 异常值/缺失值处理</div>'
        '</div>'
    )
    _rm.append('<div class="rm-arrow">▼</div>')

    _rm.append('<div class="rm-stage-label">特征分析</div>')
    _rm.append(
        '<div class="rm-row">'
        '<div class="rm-box" style="border-top-color:#e78ac3;">'
        '<div class="rm-title" style="color:#e78ac3;">时空分布特征</div>'
        '<div class="rm-items">GIS 空间分布<br>时间趋势</div>'
        '</div>'
        '<div class="rm-box" style="border-top-color:#a6d854;">'
        '<div class="rm-title" style="color:#a6d854;">驱动因子识别</div>'
        '<div class="rm-items">相关性分析<br>随机森林特征重要性</div>'
        '</div>'
        '</div>'
    )
    _rm.append('<div class="rm-arrow">▼</div>')

    _rm.append(
        '<div class="rm-box rm-full" style="border-top-color:#16425b;">'
        '<div class="rm-title" style="color:#16425b;">建模与风险预警</div>'
        '<div class="rm-items">回归 / 随机森林建模 · SHAP 可解释性 · 嗅味风险分级预警</div>'
        '</div>'
    )
    st.markdown('<div class="roadmap">' + ''.join(_rm) + '</div>', unsafe_allow_html=True)

    # --- 功能模块（可点击跳转） ---
    st.markdown('<div class="module-title">核心功能</div>', unsafe_allow_html=True)

    modules = [
        {"name": "数据导入", "icon": ":material/upload:"},
        {"name": "时空特征可视化", "icon": ":material/map:"},
        {"name": "驱动因子分析", "icon": ":material/analytics:"},
        {"name": "风险预警评估", "icon": ":material/warning:"},
    ]

    cols = st.columns(4)
    for idx, (col, mod) in enumerate(zip(cols, modules)):
        with col:
            with st.container(key=f"func_card_{idx}"):
                if st.button(
                    f"**{mod['name']}**",
                    icon=mod["icon"],
                    key=f"home_nav_{mod['name']}",
                    use_container_width=True,
                ):
                    st.session_state["current_page"] = mod["name"]
                    st.rerun()

    # --- 技术栈 ---
    st.markdown('<div class="module-title">技术架构</div>', unsafe_allow_html=True)
    t1, t2, t3, t4, t5 = st.columns(5)
    tech_items = [
        ("Python 3", "核心语言"),
        ("Streamlit", "Web 交互框架"),
        ("scikit-learn", "机器学习引擎"),
        ("Matplotlib", "科学可视化"),
        ("pandas / numpy", "数据处理层"),
    ]
    for col, (name, desc) in zip([t1, t2, t3, t4, t5], tech_items):
        with col:
            st.markdown(
                f'<div style="text-align:center;padding:10px;">'
                f'<p style="font-weight:600;color:#16425b;margin:0;font-size:0.9rem;">{name}</p>'
                f'<p style="color:#64748b;margin:4px 0 0 0;font-size:0.75rem;">{desc}</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # --- 页脚 ---
    st.markdown(
        '<div class="footer">'
        'Lake Odor Monitoring & Early-warning Platform  ·  Python + Streamlit'
        '</div>',
        unsafe_allow_html=True,
    )


# ============================================================================
# 页面：数据导入
# ============================================================================

def render_data_import_page() -> None:
    """
    渲染数据导入页面。
    """
    st.markdown(
        '<div class="main-title">数据导入</div>',
        unsafe_allow_html=True,
    )

    # --- 上传本地数据文件 ---
    st.markdown('<div class="module-title">步骤一：上传数据文件</div>', unsafe_allow_html=True)

    df = None

    st.markdown(
        '<div class="info-box">'
        '<b>支持的文件格式：</b>'
        'CSV（逗号分隔）、TSV/TXT/DAT（制表符分隔）、Excel（.xlsx/.xls）、JSON'
        '<br><b>自动识别：</b>编码、分隔符、多段数据拆分、低于检出限(＜)解析、'
        '度分秒坐标转换、列名智能映射、点位→湖泊自动归属'
        '</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "拖拽或点击选择数据文件",
        type=None,  # 不限制扩展名
        accept_multiple_files=False,
        help="支持 CSV / TSV / TXT / DAT / Excel / JSON 等，由内容自动识别格式。"
             "系统将自动识别各监测点位所属的湖泊/水库。",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            # 保存到临时文件
            tmp_path = f"_tmp_upload_{uploaded_file.name}"
            with open(tmp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # 万能智能导入（湖泊名称自动识别）
            df = smart_import(tmp_path)
            os.remove(tmp_path)

            st.session_state["main_dataset"] = df
            st.session_state["data_source"] = f"上传文件：{uploaded_file.name}"

            # 显示导入详情
            format_info = ""
            ext = uploaded_file.name.rsplit(".", 1)[-1].upper() if "." in uploaded_file.name else "未知"
            format_info = f"检测格式：{ext}"

            has_odor = (
                "GSM" in df.columns and not df["GSM"].isna().all()
            ) or (
                "2-MIB" in df.columns and not df["2-MIB"].isna().all()
            )

            st.markdown(
                f'<div class="success-box">'
                f'文件导入成功——<b>{uploaded_file.name}</b> | '
                f'{format_info} | 共 <b>{len(df)}</b> 个样品记录，<b>{len(df.columns)}</b> 个字段'
                f'{" | ✅ 含嗅味数据" if has_odor else " | ⚠️ 无嗅味数据（不影响其他分析）"}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # 列映射报告
            with st.expander("查看列名映射详情"):
                st.caption("系统自动识别的指标及其映射关系：")
                mapped_info = []
                expected = ["DO", "pH", "浊度", "TN", "TP", "NH3-N", "CODMn", "叶绿素a", "GSM", "2-MIB", "水温"]
                for col in expected:
                    if col in df.columns:
                        val = "✅ 已识别" if not df[col].isna().all() else "⚠️ 已识别（数据为空）"
                        mapped_info.append({"标准字段": col, "状态": val})
                for col in df.columns:
                    if col not in expected + ["湖泊名称", "采样点位", "监测时段", "采样日期", "经度", "纬度"]:
                        mapped_info.append({"标准字段": col, "状态": "📎 保留原始列"})
                st.dataframe(pd.DataFrame(mapped_info), use_container_width=True)

        except Exception as e:
            st.markdown(
                f'<div class="error-box">文件读取失败：{e}</div>',
                unsafe_allow_html=True,
            )

    # --- 如果已有数据，显示数据预览和清洗选项 ---
    if st.session_state["main_dataset"] is not None:
        df = st.session_state["main_dataset"]

        st.markdown('<div class="module-title">步骤二：数据总览</div>', unsafe_allow_html=True)

        # 数据基本信息
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("📋 样品总数", f"{len(df)} 个")
        with col_b:
            st.metric("📊 样品指标", f"{len(df.columns)} 个")
        with col_c:
            missing_total = int(df.isna().sum().sum())
            st.metric("❓ 缺失值总数", f"{missing_total} 个")

        # 数据表格预览（序号从 1 开始）
        st.markdown("**数据预览（前 10 行）：**")
        preview_df = df.head(10).reset_index(drop=True)
        preview_df.index = preview_df.index + 1
        st.dataframe(preview_df, use_container_width=True)

        # --- 数据验证与概览 ---
        st.markdown('<div class="module-title">步骤三：数据验证</div>', unsafe_allow_html=True)

        st.markdown(
            '<div class="info-box">'
            '<b>实测数据说明：</b>所有数据均为现场实测值，系统不会对原始数据进行任何修改、'
            '剔除或填补操作。以下展示各项指标的数据完整度，供您了解数据质量状况。'
            '</div>',
            unsafe_allow_html=True,
        )

        # 缺失值概览
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        missing_info = []
        for col in numeric_cols:
            n_miss = int(df[col].isna().sum())
            n_total = len(df)
            pct = n_miss / n_total * 100 if n_total > 0 else 0
            missing_info.append({
                "指标": col,
                "有效值": n_total - n_miss,
                "缺失值": n_miss,
                "完整率": f"{100 - pct:.1f}%",
            })
        # 也检查文本列
        for col in df.columns:
            if col not in numeric_cols:
                n_miss = int(df[col].isna().sum())
                n_total = len(df)
                pct = n_miss / n_total * 100 if n_total > 0 else 0
                missing_info.append({
                    "指标": col,
                    "有效值": n_total - n_miss,
                    "缺失值": n_miss,
                    "完整率": f"{100 - pct:.1f}%",
                })

        if missing_info:
            st.markdown("**各字段数据完整度：**")
            st.dataframe(
                pd.DataFrame(missing_info).sort_values("完整率"),
                use_container_width=True,
                hide_index=True,
            )



# ============================================================================
# 页面：时空特征可视化
# ============================================================================

def _render_figure_with_download(fig, file_stem: str) -> None:
    """按对象类型渲染图表，并附对应格式的下载按钮。"""
    if fig is None:
        return
    if is_folium_map(fig):
        st.components.v1.html(folium_map_to_html(fig), height=580, scrolling=False)
        st.download_button(
            label="📥 下载地图（交互式 HTML）",
            data=folium_map_to_html(fig),
            file_name=f"{file_stem}.html",
            mime="text/html",
        )
    elif is_plotly_figure(fig):
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            label="📥 下载图表（交互式 HTML）",
            data=figure_to_fullscreen_html(fig),
            file_name=f"{file_stem}.html",
            mime="text/html",
        )
    else:
        st.pyplot(fig)
        import io as _io
        _buf = _io.BytesIO()
        fig.savefig(_buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
        st.download_button(
            label="📥 下载图表（高清 PNG）",
            data=_buf.getvalue(),
            file_name=f"{file_stem}.png",
            mime="image/png",
        )


def render_visualization_page() -> None:
    """
    渲染时空特征可视化页面。
    """
    st.markdown(
        '<div class="main-title">时空特征可视化</div>',
        unsafe_allow_html=True,
    )

    # 检查是否有可用数据
    df = st.session_state.get("main_dataset")

    if df is None:
        st.markdown(
            '<div class="warning-box">⚠️ <b>暂无可用数据。</b>'
            '请先在「数据导入」页面导入数据。</div>',
            unsafe_allow_html=True,
        )
        return

    # --- 数据筛选控件 ---
    st.markdown('<div class="module-title">数据筛选条件</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        lake_opts = df["湖泊名称"].unique().tolist()
        lakes_all = st.checkbox("全选湖泊", value=True, key="lakes_all")
        if lakes_all:
            selected_lakes = lake_opts
            st.multiselect("选择湖泊", options=lake_opts, default=lake_opts, disabled=True)
        else:
            selected_lakes = st.multiselect("选择湖泊", options=lake_opts, default=lake_opts[:3])
    with col2:
        period_opts = df["监测时段"].unique().tolist() if "监测时段" in df.columns else []
        periods_all = st.checkbox("全选月份", value=True, key="periods_all")
        if periods_all:
            selected_periods = period_opts
            st.multiselect("选择月份", options=period_opts, default=period_opts, disabled=True)
        else:
            selected_periods = st.multiselect("选择月份", options=period_opts, default=period_opts)
    with col3:
        all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        # 优先选有数据的指标，GSM/2-MIB 全空则跳过
        odor_candidates = ["GSM", "2-MIB"]
        has_odor = any(c in all_numeric and not df[c].isna().all() for c in odor_candidates)
        if has_odor:
            default_y = "GSM" if "GSM" in all_numeric and not df["GSM"].isna().all() else "2-MIB"
        else:
            default_y = "叶绿素a" if "叶绿素a" in all_numeric else all_numeric[0]
        y_variable = st.selectbox(
            "选择分析指标",
            options=all_numeric,
            index=all_numeric.index(default_y) if default_y in all_numeric else 0,
        )

    # 应用筛选
    filtered_df = df.copy()
    if selected_lakes:
        filtered_df = filtered_df[filtered_df["湖泊名称"].isin(selected_lakes)]
    if selected_periods and "监测时段" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["监测时段"].isin(selected_periods)]

    if filtered_df.empty:
        st.warning("⚠️ 当前筛选条件下无数据，请调整筛选条件。")
        return

    st.markdown(
        f'<div class="info-box">📌 当前筛选结果：<b>{len(filtered_df)}</b> 个样品记录</div>',
        unsafe_allow_html=True,
    )

    # --- 直接展示两种图表：GIS 空间分布地图 + 时间变化趋势折线图 ---
    odor_options = [c for c in ["2-MIB", "GSM"] if c in filtered_df.columns and not filtered_df[c].isna().all()]

    st.markdown("#### 🗺️ GIS 空间分布地图")
    if not odor_options:
        st.warning("⚠️ 当前数据中无嗅味物质（2-MIB / GSM）数据，无法按嗅味浓度着色。")
    else:
        odor_col = st.selectbox(
            "嗅味指标（用于气泡大小与颜色分级）",
            options=odor_options,
            index=0,
        )
        try:
            fig_gis = plot_gis_map(
                filtered_df,
                odor_col=odor_col,
                title=f"长三角湖库采样断面空间分布与嗅味风险（{odor_col}）",
            )
            _render_figure_with_download(fig_gis, file_stem="GIS空间分布地图")
        except ValueError as e:
            st.warning(f"⚠️ {e}")

    st.markdown("---")

    st.markdown("#### 📈 时间变化趋势折线图")
    fig_trend = plot_temporal_trend(
        filtered_df,
        y_col=y_variable,
        title=f"各湖泊 {y_variable} 的时间变化趋势",
    )
    _render_figure_with_download(fig_trend, file_stem="时间变化趋势折线图")


# ============================================================================
# 页面：驱动因子分析
# ============================================================================

def render_analysis_page() -> None:
    """
    渲染驱动因子分析页面。
    """
    st.markdown(
        '<div class="main-title">驱动因子分析</div>',
        unsafe_allow_html=True,
    )

    df = st.session_state.get("main_dataset")

    if df is None:
        st.markdown(
            '<div class="warning-box">⚠️ <b>暂无可用数据。</b>'
            '请先在「数据导入」页面导入数据。</div>',
            unsafe_allow_html=True,
        )
        return

    # --- 分析类型选择 ---
    analysis_type = st.selectbox(
        "请选择分析类型：",
        options=[
            "皮尔逊相关性分析",
            "多元线性回归建模",
            "随机森林特征重要性排序",
            "交叉验证模型评估",
            "方差分析（ANOVA）",
            "分湖分析（湖间差异）",
        ],
    )

    if analysis_type == "皮尔逊相关性分析":
        st.markdown('<div class="module-title">皮尔逊相关性分析</div>', unsafe_allow_html=True)

        target = st.multiselect(
            "选择目标变量（嗅味物质）",
            options=["GSM", "2-MIB"],
            default=["GSM", "2-MIB"],
        )
        method = st.selectbox(
            "选择相关系数类型",
            options=["pearson", "spearman", "kendall"],
            format_func=lambda x: {
                "pearson": "皮尔逊（Pearson）— 线性相关",
                "spearman": "斯皮尔曼（Spearman）— 秩相关，对异常值不敏感",
                "kendall": "肯德尔（Kendall）— 适合小样本",
            }.get(x, x),
        )

        if st.button("🔍 执行相关性分析", type="primary"):
            if not target:
                st.warning("⚠️ 请至少选择一个目标变量。")
            else:
                with st.spinner("正在计算相关系数..."):
                    driver_cols = [c for c in DRIVER_COLUMNS if c in df.columns]
                    corr_df = run_correlation_analysis(
                        df, target_cols=target, predictor_cols=driver_cols, method=method,
                    )
                st.session_state["corr_df"] = corr_df

        # 结果保存在 session_state 中，勾选“仅显示显著相关”触发重跑时不会丢失
        if "corr_df" in st.session_state:
            corr_df = st.session_state["corr_df"]
            st.markdown(
                f'<div class="success-box">✅ 分析完成！共计算 <b>{len(corr_df)}</b> 对变量关系。</div>',
                unsafe_allow_html=True,
            )

            # 显著性筛选
            sig_only = st.checkbox("仅显示显著相关的结果", value=False, key="sig_only")
            corr_display = corr_df[corr_df["显著性"] != "不显著"] if sig_only else corr_df

            st.dataframe(corr_display, use_container_width=True)

            # 下载结果（下载当前显示的结果）
            csv_data = corr_display.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 下载相关性分析结果（CSV）",
                data=csv_data,
                file_name="相关性分析结果.csv",
                mime="text/csv",
            )

    elif analysis_type == "多元线性回归建模":
        st.markdown('<div class="module-title">多元线性回归建模</div>', unsafe_allow_html=True)

        target_options = ["GSM", "2-MIB"]
        target_col = st.selectbox("选择目标变量", options=target_options)

        all_num = df.select_dtypes(include=[np.number]).columns.tolist()
        predictor_options = [c for c in DRIVER_COLUMNS if c in all_num]

        auto_select = st.checkbox("自动筛选显著驱动因子（相关性 p<0.05）", value=True, key="reg_auto")
        if auto_select:
            predictor_cols, significant = select_significant_features(df, target_col, predictor_options)
            if len(significant) >= 2:
                st.caption(f"已自动筛选出 {len(predictor_cols)} 个显著因子：{'、'.join(predictor_cols)}")
            else:
                st.warning(f"⚠️ 未找到足够显著相关（p<0.05）的因子，已回退为相关性最高的 {len(predictor_cols)} 个：{'、'.join(predictor_cols)}（这些因子并不显著）")
        else:
            predictors_all = st.checkbox("全选驱动因子", value=True, key="pred_all")
            if predictors_all:
                predictor_cols = predictor_options
                st.multiselect("选择驱动因子", options=predictor_options, default=predictor_options, disabled=True)
            else:
                predictor_cols = st.multiselect(
                    "选择驱动因子",
                    options=predictor_options,
                    default=predictor_options[:min(6, len(predictor_options))],
                )

        test_size = st.slider("测试集比例", 0.1, 0.4, 0.2, 0.05)
        alpha = st.slider("岭回归正则化强度 α（越大越抑制过拟合）", 0.1, 10.0, 1.0, 0.1)

        if st.button("📈 构建回归模型", type="primary"):
            if len(predictor_cols) < 2:
                st.warning("⚠️ 请至少选择 2 个驱动因子。")
            else:
                with st.spinner("正在训练岭回归模型..."):
                    result = build_linear_regression_model(
                        df, target_col=target_col, predictor_cols=predictor_cols,
                        test_size=test_size, alpha=alpha,
                    )
                st.session_state["trained_model"] = result["模型对象"]
                st.session_state["scaler"] = result["标准化器"]
                st.session_state["reg_result"] = result

        # 结果展示：保存在 session_state 中，调整滑块/勾选后不会消失
        if "reg_result" in st.session_state:
            result = st.session_state["reg_result"]
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("训练集 R²", f"{result['训练集_R2']:.4f}")
            with col2:
                st.metric("测试集 R²", f"{result['测试集_R2']:.4f}")
            with col3:
                st.metric("测试集 RMSE", f"{result['测试集_RMSE']:.4f}")

            st.markdown("**回归系数排序（按绝对值）：**")
            coef_data = []
            for name, val in result["系数排序"]:
                direction = "↑ 正驱动" if val > 0 else "↓ 负驱动"
                coef_data.append({
                    "变量": name,
                    "回归系数": val,
                    "驱动方向": direction,
                })
            st.dataframe(pd.DataFrame(coef_data), use_container_width=True)

    elif analysis_type == "随机森林特征重要性排序":
        st.markdown('<div class="module-title">随机森林特征重要性排序</div>', unsafe_allow_html=True)

        target_col = st.selectbox("选择目标变量", options=["GSM", "2-MIB"])
        all_num = df.select_dtypes(include=[np.number]).columns.tolist()
        driver_opts = [c for c in DRIVER_COLUMNS if c in all_num]
        rf_all = st.checkbox("全选驱动因子", value=True, key="rf_all")
        if rf_all:
            predictor_cols = driver_opts
            st.multiselect("选择驱动因子", options=driver_opts, default=driver_opts, disabled=True)
        else:
            predictor_cols = st.multiselect(
                "选择驱动因子",
                options=driver_opts,
                default=driver_opts[:min(6, len(driver_opts))],
            )
        n_trees = st.slider("决策树数量", 50, 500, 100, 50)
        st.caption(f"当前决策树数量：**{n_trees}** 棵")

        if st.button("🌲 分析特征重要性", type="primary"):
            if len(predictor_cols) < 2:
                st.warning("⚠️ 请至少选择 2 个驱动因子。")
            else:
                with st.spinner("正在训练随机森林模型..."):
                    importance_df = analyze_feature_importance_rf(
                        df, target_col=target_col,
                        predictor_cols=predictor_cols, n_estimators=n_trees,
                    )
                st.session_state["rf_importance"] = importance_df

        # 结果展示：保存在 session_state 中，调整滑块/勾选后不会消失
        if "rf_importance" in st.session_state:
            importance_df = st.session_state["rf_importance"]
            st.dataframe(importance_df, use_container_width=True)

            # 简易柱状图
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = plt.cm.Reds_r(
                np.linspace(0.3, 0.9, len(importance_df))
            )
            ax.barh(
                importance_df["特征名称"],
                importance_df["重要性得分"],
                color=colors,
                edgecolor="white",
            )
            ax.set_xlabel("重要性得分", fontsize=11)
            ax.set_title(
                f"各环境因子对 {target_col} 的重要性排序（随机森林）",
                fontsize=13,
                fontweight="bold",
            )
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3, axis="x", linestyle="--")
            plt.tight_layout()
            st.pyplot(fig)

    elif analysis_type == "交叉验证模型评估":
        st.markdown('<div class="module-title">交叉验证模型评估</div>', unsafe_allow_html=True)

        target_col = st.selectbox("选择目标变量", options=["GSM", "2-MIB"])
        all_num = df.select_dtypes(include=[np.number]).columns.tolist()
        driver_opts = [c for c in DRIVER_COLUMNS if c in all_num]

        auto_select = st.checkbox("自动筛选显著驱动因子（相关性 p<0.05）", value=True, key="cv_auto")
        if auto_select:
            predictor_cols, significant = select_significant_features(df, target_col, driver_opts)
            if len(significant) >= 2:
                st.caption(f"已自动筛选出 {len(predictor_cols)} 个显著因子：{'、'.join(predictor_cols)}")
            else:
                st.warning(f"⚠️ 未找到足够显著相关（p<0.05）的因子，已回退为相关性最高的 {len(predictor_cols)} 个：{'、'.join(predictor_cols)}（这些因子并不显著）")
        else:
            cv_all = st.checkbox("全选驱动因子", value=True, key="cv_all")
            if cv_all:
                predictor_cols = driver_opts
                st.multiselect("选择驱动因子", options=driver_opts, default=driver_opts, disabled=True)
            else:
                predictor_cols = st.multiselect(
                    "选择驱动因子",
                    options=driver_opts,
                    default=driver_opts[:min(5, len(driver_opts))],
                )

        cv_folds = st.slider("交叉验证折数", 3, 10, 5)
        alpha = st.slider("岭回归正则化强度 α（越大越抑制过拟合）", 0.1, 10.0, 1.0, 0.1)

        if st.button("📉 执行交叉验证", type="primary"):
            if len(predictor_cols) < 2:
                st.warning("⚠️ 请至少选择 2 个驱动因子。")
            else:
                with st.spinner("正在执行交叉验证..."):
                    cv_result = evaluate_model_cv(
                        df, target_col=target_col,
                        predictor_cols=predictor_cols, cv_folds=cv_folds, alpha=alpha,
                    )
                st.session_state["cv_result"] = cv_result
                st.session_state["cv_folds"] = cv_folds

        # 结果展示：保存在 session_state 中，调整滑块/勾选后不会消失
        if "cv_result" in st.session_state:
            cv_result = st.session_state["cv_result"]
            cv_folds = st.session_state["cv_folds"]
            st.metric("平均 R²", f"{cv_result['平均R2']:.4f}")
            st.metric("R² 标准差", f"{cv_result['R2标准差']:.4f}")

            st.markdown("**各折详细结果：**")
            fold_data = pd.DataFrame({
                "折次": list(range(1, cv_folds + 1)),
                "R²": cv_result["各折R2得分"],
                "RMSE": cv_result["各折RMSE"],
            })
            st.dataframe(fold_data, use_container_width=True)

    elif analysis_type == "方差分析（ANOVA）":
        st.markdown('<div class="module-title">方差分析（ANOVA）</div>', unsafe_allow_html=True)

        value_col = st.selectbox(
            "选择检验变量",
            options=["GSM", "2-MIB"],
        )
        group_col = st.selectbox(
            "选择分组变量",
            options=["监测时段", "湖泊名称"],
        )

        if st.button("📋 执行方差分析", type="primary"):
            with st.spinner("正在执行方差分析..."):
                anova_result = run_anova_analysis(df, value_col=value_col, group_col=group_col)
            st.session_state["anova_result"] = anova_result

        # 结果展示：保存在 session_state 中，调整选择后不会消失
        if "anova_result" in st.session_state:
            anova_result = st.session_state["anova_result"]
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**🔹 单因素 ANOVA 结果**")
                st.metric("F 统计量", f"{anova_result['ANOVA_F统计量']:.4f}")
                st.metric("p 值", f"{anova_result['ANOVA_p值']:.6f}")
                st.metric("显著性", anova_result["ANOVA显著性"])
            with col2:
                st.markdown("**🔹 Kruskal-Wallis 检验结果**")
                st.metric("H 统计量", f"{anova_result['KruskalWallis_H统计量']:.4f}")
                st.metric("p 值", f"{anova_result['KruskalWallis_p值']:.6f}")
                st.metric("显著性", anova_result["KruskalWallis显著性"])

            excluded = anova_result.get("剔除分组", [])
            if excluded:
                excl_txt = "、".join(
                    f"{g['分组']}（有效样本 {g['有效样本量']}）" for g in excluded
                )
                st.markdown(
                    f'<div class="warning-box">⚠️ 以下分组有效样本量不足 3，已剔除、不参与检验：'
                    f'<b>{excl_txt}</b></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("**各分组描述统计：**")
            stats_data = []
            for grp, stats in anova_result["分组描述统计"].items():
                stats_data.append({
                    "分组": grp,
                    "样本量": stats["样本量"],
                    "均值": stats["均值"],
                    "标准差": stats["标准差"],
                    "最小值": stats["最小值"],
                    "最大值": stats["最大值"],
                })
            st.dataframe(pd.DataFrame(stats_data), use_container_width=True)

    elif analysis_type == "分湖分析（湖间差异）":
        st.markdown('<div class="module-title">分湖分析（湖间差异）</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="info-box">'
            '将数据按湖泊拆分，分别考察各湖内嗅味物质与环境因子的关系，'
            '用于揭示「同一因子在不同湖泊作用可能不同」的湖间差异。'
            '样本量少的湖泊结果仅作描述性参考。</div>',
            unsafe_allow_html=True,
        )

        lake_names = sorted(df["湖泊名称"].dropna().unique().tolist())
        driver_cols = [c for c in DRIVER_COLUMNS if c in df.columns]
        target_col = st.selectbox("选择目标变量（嗅味物质）", options=["GSM", "2-MIB"])

        lake_counts = {
            lk: int(df.loc[df["湖泊名称"] == lk, target_col].notna().sum())
            for lk in lake_names
        }
        st.caption(
            "各湖有效样本量（" + target_col + " 非空）："
            + "　".join(f"{lk} {lake_counts[lk]} 条" for lk in lake_names)
        )

        # ---------- ① 分湖相关性热力图 ----------
        st.markdown("#### ① 分湖相关性热力图")
        st.caption("每个格子为该湖内「目标变量 × 驱动因子」的 Pearson 相关系数 r；★ 表示 p<0.05。")

        corr_matrix = pd.DataFrame(index=driver_cols, columns=lake_names, dtype=float)
        sig_matrix = pd.DataFrame(index=driver_cols, columns=lake_names, dtype=bool)
        for lk in lake_names:
            cdf = run_correlation_analysis(
                df[df["湖泊名称"] == lk],
                target_cols=[target_col], predictor_cols=driver_cols, method="pearson",
            )
            for _, row in cdf.iterrows():
                drv = row["驱动因子"]
                corr_matrix.loc[drv, lk] = row["相关系数"]
                sig_matrix.loc[drv, lk] = row["显著性"] in ("*", "**", "***")

        corr_matrix["_abs_mean"] = corr_matrix.abs().mean(axis=1)
        corr_matrix = corr_matrix.sort_values("_abs_mean", ascending=False).drop(columns="_abs_mean")
        sig_matrix = sig_matrix.loc[corr_matrix.index]

        fig, ax = plt.subplots(
            figsize=(max(6, 1.7 * len(lake_names)), max(4.5, 0.55 * len(corr_matrix)))
        )
        im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(lake_names))); ax.set_xticklabels(lake_names)
        ax.set_yticks(range(len(corr_matrix))); ax.set_yticklabels(corr_matrix.index)
        for i in range(len(corr_matrix)):
            for j in range(len(lake_names)):
                v = corr_matrix.values[i, j]
                if pd.isna(v):
                    ax.text(j, i, "—", ha="center", va="center", fontsize=9, color="#475569")
                else:
                    star = "★" if sig_matrix.values[i, j] else ""
                    ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=9)
        ax.set_title(f"各湖 {target_col} 与驱动因子的 Pearson 相关系数（★ p<0.05）", fontsize=12)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("r")
        plt.tight_layout()
        st.pyplot(fig)

        # ---------- ② 分湖单因子散点与拟合 ----------
        st.markdown("#### ② 分湖单因子散点与拟合")
        driver_choice = st.selectbox("选择驱动因子（X 轴）", options=driver_cols)

        from scipy.stats import pearsonr as _pearsonr
        n_lakes = len(lake_names)
        ncols = 3
        nrows = int(np.ceil(n_lakes / ncols))
        fig2, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows))
        if n_lakes == 1:
            axes = [axes]
        else:
            axes = np.array(axes).reshape(-1).tolist()
        for i, lk in enumerate(lake_names):
            ax = axes[i]
            sub = df[df["湖泊名称"] == lk][[target_col, driver_choice]].dropna()
            if len(sub) >= 3:
                x = sub[driver_choice].astype(float)
                y = sub[target_col].astype(float)
                r, p = _pearsonr(x, y)
                ax.scatter(x, y, s=28, alpha=0.8, color="#0e7490")
                if x.nunique() > 1:
                    k, b = np.polyfit(x, y, 1)
                    xs = np.linspace(x.min(), x.max(), 50)
                    ax.plot(xs, k * xs + b, color="#16425b", lw=1.5)
                ax.set_title(f"{lk}（n={len(sub)}）", fontsize=10)
                ax.set_xlabel(driver_choice, fontsize=8)
                ax.set_ylabel(target_col, fontsize=8)
                ax.text(0.03, 0.97, f"r={r:.2f}  p={p:.3f}",
                        transform=ax.transAxes, fontsize=8, va="top",
                        bbox=dict(boxstyle="round,pad=0.3", fc="#f2f8f7", ec="none", alpha=0.9))
            else:
                ax.text(0.5, 0.5, f"{lk}\n有效样本不足", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="#94a3b8")
                ax.set_xticks([]); ax.set_yticks([])
            ax.tick_params(labelsize=8)
        for j in range(n_lakes, len(axes)):
            axes[j].axis("off")
        plt.tight_layout()
        st.pyplot(fig2)

        # ---------- ③ 分湖回归建模（仅样本足够的湖） ----------
        st.markdown("#### ③ 分湖回归建模（仅样本足够的湖）")
        MIN_N = 12
        eligible = [lk for lk in lake_names if lake_counts[lk] >= MIN_N]
        too_small = [lk for lk in lake_names if lk not in eligible]
        if too_small:
            st.markdown(
                f'<div class="warning-box">⚠️ 以下湖泊有效样本量不足 <b>{MIN_N}</b>，'
                f'不足以建立可靠回归模型，已跳过：<b>{"、".join(too_small)}</b>。'
                f'可参考上方分湖相关性热力图与散点图。</div>',
                unsafe_allow_html=True,
            )
        if not eligible:
            st.info("当前数据没有样本量足够的湖泊可进行回归建模。")
        else:
            model_rows = []
            for lk in eligible:
                sub = df[df["湖泊名称"] == lk]
                sig, _ = select_significant_features(sub, target_col, driver_cols, min_features=2)
                try:
                    res = build_linear_regression_model(
                        sub, target_col=target_col, predictor_cols=sig,
                        test_size=0.3, alpha=1.0,
                    )
                    model_rows.append({
                        "湖泊": lk,
                        "样本量": lake_counts[lk],
                        "选用因子": "、".join(sig),
                        "训练集R²": round(res["训练集_R2"], 3),
                        "测试集R²": round(res["测试集_R2"], 3),
                    })
                except Exception:
                    model_rows.append({
                        "湖泊": lk,
                        "样本量": lake_counts[lk],
                        "选用因子": "、".join(sig),
                        "训练集R²": np.nan,
                        "测试集R²": np.nan,
                    })
            st.dataframe(pd.DataFrame(model_rows), use_container_width=True)


# ============================================================================
# 参数输入辅助控件：滑块 + 精确值输入框（双向同步）
# ============================================================================

def _param_slider_input(key, label, min_value, max_value, value, step, help_text, fmt=None):
    """参数输入控件：滑块（快速拖动调节）+ 精确输入框（直接键入数值）。

    滑块负责快速调节；右侧输入框显示清晰、可编辑的精确值，解决「数值
    颜色与滑块一致、看不清当前取值」的问题。二者通过 on_change 回调互写
    对方的 session_state 实现双向同步。

    注意：控件不传 value 参数（默认值由 session_state 初始化提供），
    避免 Streamlit 对「widget 默认值与 Session State 重复设置」的告警。

    返回
    ----
    float
        当前参数值（滑块与输入框同步后一致）。
    """
    s_key = f"{key}_slider"
    n_key = f"{key}_number"

    # 首次进入时分别初始化两个控件的默认值
    if s_key not in st.session_state:
        st.session_state[s_key] = value
    if n_key not in st.session_state:
        st.session_state[n_key] = value

    def _sync_from_slider():
        st.session_state[n_key] = st.session_state[s_key]

    def _sync_from_number():
        st.session_state[s_key] = st.session_state[n_key]

    col_slider, col_input = st.columns([3.4, 1])
    with col_slider:
        st.slider(
            label,
            min_value=min_value,
            max_value=max_value,
            step=step,
            format=fmt,
            help=help_text,
            key=s_key,
            on_change=_sync_from_slider,
        )
    with col_input:
        st.number_input(
            "精确值",
            min_value=min_value,
            max_value=max_value,
            step=step,
            format=fmt,
            key=n_key,
            on_change=_sync_from_number,
            label_visibility="collapsed",
        )
    return st.session_state[s_key]


# ============================================================================
# 页面：风险预警评估
# ============================================================================

def render_risk_warning_page() -> None:
    """
    渲染风险预警评估页面。
    """
    st.markdown(
        '<div class="main-title">风险预警评估</div>',
        unsafe_allow_html=True,
    )

    df = st.session_state.get("main_dataset")

    # 检查是否有嗅味物质数据
    has_odor_data = False
    if df is not None:
        gsm_ok = "GSM" in df.columns and not df["GSM"].isna().all()
        mib_ok = "2-MIB" in df.columns and not df["2-MIB"].isna().all()
        has_odor_data = gsm_ok or mib_ok

    if df is None:
        st.markdown(
            '<div class="warning-box">请先在「数据导入」页面导入数据。</div>',
            unsafe_allow_html=True,
        )
        return

    if not has_odor_data:
        st.markdown(
            '<div class="warning-box">'
            '<b>当前数据中尚未包含嗅味物质（GSM / 2-MIB）实测浓度。</b><br><br>'
            '风险预警模型需要嗅味物质数据作为训练目标变量。'
            '待嗅味物质检测数据出具后，更新数据文件即可启用本模块。<br><br>'
            '<b>以下功能当前可用：</b>'
            '<ul>'
            '<li>理化指标相关性分析（「驱动因子分析」页面）</li>'
            '<li>时空特征可视化（「时空特征可视化」页面）</li>'
            '<li>各站点水质指标对比</li>'
            '</ul></div>',
            unsafe_allow_html=True,
        )
        return

    # --- 分级标准与可信度说明（始终可见，便于追溯标准来源、回答"标准可不可靠"） ---
    st.markdown('<div class="module-title">📐 分级标准与可信度</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">'
        f'<b>核心依据：</b>{RISK_STANDARD_SOURCE["核心依据"]}<br>'
        f'<b>分级方式：</b>{RISK_STANDARD_SOURCE["分级方式"]}<br>'
        f'<b>可信度：</b>{RISK_STANDARD_SOURCE["可信度"]}<br>'
        f'<b>适用声明：</b>{RISK_STANDARD_SOURCE["适用声明"]}'
        '</div>',
        unsafe_allow_html=True,
    )

    # --- 参数输入区域 ---
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🌡️ 物理指标**")
        water_temp = _param_slider_input(
            "water_temp", "水温（℃）", 0.0, 40.0, 25.0, 0.5,
            "湖库表层水温，范围 0~40℃。",
        )
        turbidity = _param_slider_input(
            "turbidity", "浊度（NTU）", 0.0, 200.0, 20.0, 1.0,
            "浊度，反映水体中悬浮颗粒物含量。",
        )
        do_val = _param_slider_input(
            "do_val", "溶解氧 DO（mg/L）", 0.1, 18.0, 6.0, 0.1,
            "溶解氧浓度。夏季高温时通常较低。",
        )

    with col2:
        st.markdown("**🧪 化学指标**")
        ph = _param_slider_input(
            "ph", "pH 值", 4.0, 10.5, 7.5, 0.1,
            "水体酸碱度。藻类大量增殖时 pH 可升高至 8.5 以上。",
        )
        tn = _param_slider_input(
            "tn", "总氮 TN（mg/L）", 0.01, 10.0, 1.5, 0.1,
            "总氮浓度，反映水体氮污染水平。",
        )
        tp = _param_slider_input(
            "tp", "总磷 TP（mg/L）", 0.001, 2.0, 0.08, 0.001,
            "总磷浓度。磷通常是淡水湖库藻类生长的限制因子。", fmt="%.3f",
        )

    with col3:
        st.markdown("**🧬 生物与综合指标**")
        nh3n = _param_slider_input(
            "nh3n", "氨氮 NH₃-N（mg/L）", 0.005, 5.0, 0.25, 0.005,
            "氨氮浓度，反映含氮有机物分解程度。", fmt="%.3f",
        )
        codmn = _param_slider_input(
            "codmn", "高锰酸盐指数 CODMn（mg/L）", 0.5, 30.0, 5.0, 0.5,
            "反映水体中有机物污染程度的综合指标。",
        )
        chl_a = _param_slider_input(
            "chl_a", "叶绿素a（μg/L）", 0.1, 300.0, 25.0, 1.0,
            "叶绿素a 浓度，反映浮游植物（藻类）的生物量水平。",
        )

    # --- 预测设置 ---
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        odor_type = st.radio(
            "选择预测的嗅味物质类型",
            options=["GSM", "2-MIB"],
            horizontal=True,
            help="GSM（土臭素）：典型土霉味；2-MIB（2-甲基异莰醇）：典型土腥味。",
        )
    with col_b:
        use_trained_model = st.checkbox(
            "使用数据训练的回归模型进行预测",
            value=False,
            help="勾选后用当前导入数据、基于 9 项核心理化指标训练回归模型进行预测；"
            "否则使用内置经验公式。",
        )

    # --- 执行预测 ---
    if st.button("⚠️ 执行风险预测", type="primary", use_container_width=True):
        with st.spinner("正在计算嗅味物质浓度并评估风险等级..."):
            model = None
            scaler = None
            feature_names = None
            if use_trained_model:
                model, scaler, feature_names = train_risk_model(df, odor_type)
                if model is None:
                    st.warning("⚠️ 当前数据不足以训练回归模型（样本或指标不足），已改用经验公式预测。")

            risk_result = predict_odor_risk(
                water_temp=water_temp,
                ph=ph,
                do_val=do_val,
                turbidity=turbidity,
                tn=tn,
                tp=tp,
                nh3n=nh3n,
                codmn=codmn,
                chl_a=chl_a,
                odor_type=odor_type,
                model=model,
                scaler=scaler,
                feature_names=feature_names,
            )

        # --- 显示预测结果 ---
        st.markdown("---")
        st.markdown('<div class="module-title">预测结果</div>', unsafe_allow_html=True)

        # 风险等级颜色映射
        risk_color_map = {
            "🟢 低风险": "#27ae60",
            "🟡 中等风险": "#f39c12",
            "🟠 高风险": "#e67e22",
            "🔴 严重风险": "#e74c3c",
        }

        risk_color = risk_color_map.get(risk_result["风险等级"], "#333333")

        col_r1, col_r2, col_r3 = st.columns(3)
        with col_r1:
            st.metric(
                label=f"预测 {odor_type} 浓度",
                value=f"{risk_result['预测浓度']} ng/L",
                delta=f"阈值：{risk_result['感官阈值']} ng/L",
            )
        with col_r2:
            st.markdown(
                f'<div style="background-color:{risk_color};border-radius:10px;'
                f'padding:20px;text-align:center;color:white;">'
                f'<p style="font-size:0.9rem;margin:0;">风险等级</p>'
                f'<p style="font-size:1.8rem;margin:5px 0;font-weight:bold;">'
                f'{risk_result["风险等级"]}</p></div>',
                unsafe_allow_html=True,
            )
        with col_r3:
            st.markdown(
                f'<div style="background-color:#f7f9fc;border-radius:10px;'
                f'padding:15px;border:1px solid #d5dbdb;">'
                f'<p style="font-weight:bold;color:#1a5276;margin:0;">📋 处理建议</p>'
                f'<p style="font-size:0.85rem;margin-top:8px;line-height:1.6;">'
                f'{risk_result["处理建议"]}</p></div>',
                unsafe_allow_html=True,
            )

        # 详细风险描述
        st.markdown("**📝 风险详细描述：**")
        st.info(risk_result["风险描述"])

        # 风险驱动指标诊断：逐项说明各指标偏高/偏低，直观展示风险由哪个数据值引起
        diagnosis = diagnose_indicators(
            water_temp=water_temp, ph=ph, do_val=do_val, turbidity=turbidity,
            tn=tn, tp=tp, nh3n=nh3n, codmn=codmn, chl_a=chl_a,
        )
        st.markdown("---")
        st.markdown('<div class="module-title">🔍 风险驱动指标诊断</div>', unsafe_allow_html=True)
        st.markdown(
            '<p style="color:#666;font-size:0.85rem;margin-bottom:10px;">'
            '以下逐项说明各水质指标当前水平：<span style="color:#e74c3c;font-weight:bold;">红色为偏高</span>、'
            '<span style="color:#2980b9;font-weight:bold;">蓝色为偏低</span>、'
            '<span style="color:#27ae60;font-weight:bold;">绿色为正常</span>；'
            '带 ⚠️ 标记的指标是本次风险的主要来源。</p>',
            unsafe_allow_html=True,
        )

        _status_color_map = {"偏高": "#e74c3c", "偏低": "#2980b9", "正常": "#27ae60"}
        diag_cols = st.columns(3)
        for idx, item in enumerate(diagnosis):
            color = _status_color_map.get(item["状态"], "#333333")
            driver_mark = " ⚠️" if item["风险驱动"] else ""
            with diag_cols[idx % 3]:
                st.markdown(
                    f'<div style="border-left:4px solid {color};padding:8px 10px;'
                    f'margin:6px 0;background-color:#fafafa;border-radius:4px;">'
                    f'<b>{item["指标"]}</b> '
                    f'<span style="color:{color};font-weight:bold;">{item["状态"]}</span>'
                    f'{driver_mark}<br>'
                    f'<span style="font-size:0.85rem;color:#333;">'
                    f'数值：{item["数值"]} {item["单位"]}（{item["等级说明"]}）</span><br>'
                    f'<span style="font-size:0.8rem;color:#666;">{item["说明"]}</span></div>',
                    unsafe_allow_html=True,
                )

        # 输入参数回顾
        with st.expander("📋 查看本次预测的输入参数"):
            input_params = risk_result["输入参数"]
            params_df = pd.DataFrame({
                "参数名称": list(input_params.keys()),
                "输入值": list(input_params.values()),
                "单位": ["℃", "—", "mg/L", "NTU", "mg/L", "mg/L", "mg/L", "mg/L", "μg/L"],
            })
            st.dataframe(params_df, use_container_width=True)

        # 嗅味风险等级说明
        with st.expander("📖 嗅味风险等级划分标准（完整依据）"):
            st.markdown(
                '<p style="color:#666;font-size:0.85rem;">'
                f'<b>感官阈值：</b>{RISK_STANDARD_SOURCE["感官阈值"]}<br>'
                f'<b>富营养化分级：</b>{RISK_STANDARD_SOURCE["富营养化分级"]}<br>'
                f'<b>可信度：</b>{RISK_STANDARD_SOURCE["可信度"]}<br>'
                '以下每个风险等级均对应明确的嗅味物质浓度区间与典型水质指标特征，'
                '便于对照判断风险由哪项数据偏高/偏低引起。</p>',
                unsafe_allow_html=True,
            )
            for level_name, level_info in RISK_LEVELS.items():
                level_color = risk_color_map.get(level_name, "#333")
                features_html = "".join(
                    f'<li>{f}</li>' for f in level_info.get("指标特征", [])
                )
                st.markdown(
                    f'<div style="border-left:5px solid {level_color};'
                    f'padding:10px;margin:8px 0;background-color:#fafafa;">'
                    f'<b>{level_name}</b>：{level_info["描述"]}<br>'
                    f'<span style="font-weight:bold;color:{level_color};">'
                    f'浓度区间：{level_info.get("浓度区间", "—")}</span><br>'
                    f'<span style="color:#333;">典型指标特征：</span>'
                    f'<ul style="margin:4px 0 0 18px;font-size:0.85rem;color:#444;">'
                    f'{features_html}</ul>'
                    f'<i>建议：{level_info["建议"]}</i></div>',
                    unsafe_allow_html=True,
                )


# ============================================================================
# 主程序入口
# ============================================================================

def main() -> None:
    """
    系统主入口函数。
    初始化会话状态、渲染自定义样式、创建侧边栏导航，
    根据用户选择切换到对应的功能页面。
    """
    # --- 初始化 ---
    init_session_state()
    apply_custom_css()

    # --- 侧边栏导航 ---
    with st.sidebar:
        # 品牌标识区
        st.markdown(
            """
            <div class="sidebar-brand">
            <div class="sidebar-brand-icon"></div>
            <p class="sidebar-brand-title">湖库水体嗅味污染监测-预警平台</p>
            <p class="sidebar-brand-sub">Lake Odor Monitoring & Early-warning Platform</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)

        # 导航菜单
        _nav_pages = [
            "系统首页",
            "数据导入",
            "时空特征可视化",
            "驱动因子分析",
            "风险预警评估",
        ]
        page = st.radio(
            "导航",
            options=_nav_pages,
            index=_nav_pages.index(st.session_state["current_page"]),
            label_visibility="collapsed",
        )
        # 同步侧边栏选择到会话状态，供首页核心功能卡片跳转使用
        st.session_state["current_page"] = page

        st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)

        # 显示当前数据状态
        if st.session_state["main_dataset"] is not None:
            st.markdown(
                f'<div class="sidebar-status">'
                f'<p>✅ 数据已加载<br>'
                f'{st.session_state["data_source"]}</p></div>',
                unsafe_allow_html=True,
            )

        # 侧边栏底部信息（固定在底部）
        st.markdown(
            '<p class="sidebar-footer">'
            '© 2026 湖库水体嗅味污染<br>监测-预警平台<br>'
            '基于实测数据的溯源解析</p>',
            unsafe_allow_html=True,
        )

    # --- 根据导航选择渲染对应页面 ---
    if page == "系统首页":
        render_home_page()
    elif page == "数据导入":
        render_data_import_page()
    elif page == "时空特征可视化":
        render_visualization_page()
    elif page == "驱动因子分析":
        render_analysis_page()
    elif page == "风险预警评估":
        render_risk_warning_page()


# ============================================================================
# 运行时入口
# ============================================================================

if __name__ == "__main__":
    main()
