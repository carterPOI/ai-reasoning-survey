# -*- coding: utf-8 -*-
"""生成论文所需全部插图（中文标注）。输出到 paper/figures/。"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bench

ROOT = bench.ROOT
FIG = os.path.join(ROOT, 'paper', 'figures')
os.makedirs(FIG, exist_ok=True)

for f in ['Arial Unicode MS', 'Heiti TC', 'PingFang SC', 'STHeiti', 'Songti SC', 'Hiragino Sans GB']:
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams['font.family'] = f
        break
    except Exception:
        continue
plt.rcParams['axes.unicode_minus'] = False


def load(name):
    with open(os.path.join(ROOT, 'results', name), encoding='utf-8') as fh:
        return json.load(fh)


def fig1_timeline():
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 3.6)
    ax.axis('off')
    stages = [
        ('1956—1985', '符号推理', '逻辑理论机 / 归结原理 / 专家系统', '#4C72B0'),
        ('1986—2016', '神经推理', '反向传播 / 循环网络 / 注意力机制', '#55A868'),
        ('2017—2022', '预训练与提示', 'Transformer / 预训练大模型 / 提示学习', '#C44E52'),
        ('2022—2023', '大模型推理', '思维链 / 自一致投票 / 自我检验', '#8172B3'),
        ('2023—至今', '检索增强与幻觉抑制', '检索增强生成 / 引用核查 / 过程奖励', '#CC8B3C'),
    ]
    for i, (span, name, items, c) in enumerate(stages):
        x = i + 0.06
        ax.add_patch(FancyBboxPatch((x, 1.05), 0.88, 1.75,
                                    boxstyle='round,pad=0.03', fc=c, alpha=0.9, ec='none'))
        ax.text(x + 0.44, 2.62, span, ha='center', va='center', color='white',
                fontsize=11, alpha=0.9)
        ax.text(x + 0.44, 2.22, name, ha='center', va='center', color='white',
                fontsize=12, fontweight='bold')
        for j, kw in enumerate(items.split(' / ')):
            ax.text(x + 0.44, 1.86 - j * 0.25, kw, ha='center', va='center',
                    color='white', fontsize=9.5)
        if i:
            ax.annotate('', xy=(x - 0.005, 1.92), xytext=(x - 0.075, 1.92),
                        arrowprops=dict(arrowstyle='->', lw=1.6, color='#475569'))
    ax.annotate('', xy=(4.98, 0.65), xytext=(0.1, 0.65),
                arrowprops=dict(arrowstyle='->', lw=1.6, color='#555'))
    ax.text(2.5, 0.35, '技术演进方向（示意，非严格按年份比例）',
            ha='center', fontsize=10, color='#555')
    ax.text(2.5, 3.15, '图1  "符号推理—神经推理—大模型推理—检索增强与幻觉抑制" 技术演进脉络',
            ha='center', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig1_timeline.png'), dpi=200)
    plt.close(fig)


def fig2_framework():
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0.2, 12.0)
    ax.set_ylim(0, 10)
    ax.axis('off')
    rows = [
        ('推理承担者', '人工形式化规则\n（规则 + 推理机）', '模型参数\n（训练得到的权重）',
         '上下文提示\n（思维链、采样、自检）', '外部知识 + 模型\n（检索增强生成）'),
        ('正确性来源', '规则完备即严格正确', '统计拟合，无保证', '多次采样与过程检查',
         '证据溯源与检索核验'),
        ('可解释性', '高：每一步可追溯', '低：隐式分布式表示', '中：文字化推理链可读',
         '高：可指向具体资料'),
        ('主要短板', '规则获取成本高\n开放场景难覆盖', '外推差\n推理不稳定', '幻觉\n推理链不可保证正确',
         '检索质量决定上限\n证据冲突难处理'),
        ('代表工作', '逻辑理论家、归结原理\n专家系统', '反向传播、循环网络\n注意力机制',
         '思维链、自一致投票\n自我检验', '检索增强生成、引用核查\n自反思检索'),
    ]
    cols = ['符号推理', '神经推理', '大模型推理', '检索增强']
    cx = [2.35, 5.15, 7.95, 10.55]
    top = 8.4
    ax.text(6.1, 9.6, '图2  统一分类框架：四个维度看四代推理技术', ha='center',
            fontsize=14, fontweight='bold')
    for j, (name, x) in enumerate(zip(cols, cx)):
        ax.add_patch(FancyBboxPatch((x - 1.15, top - 0.7), 2.3, 0.75,
                                    boxstyle='round,pad=0.12', fc='#37474F', ec='none'))
        ax.text(x, top - 0.32, name, ha='center', va='center', color='white',
                fontsize=11, fontweight='bold')
    rh = 1.42
    for i, row in enumerate(rows):
        y = top - 1.1 - i * rh
        ax.add_patch(FancyBboxPatch((0.35, y - rh + 0.25), 1.38, rh - 0.35,
                                    boxstyle='round,pad=0.08', fc='#ECEFF1', ec='none'))
        ax.text(1.04, y - rh / 2 + 0.28, row[0], ha='center', va='center',
                fontsize=10, fontweight='bold', color='#263238')
        for j, txt in enumerate(row[1:]):
            fc = '#E3F2FD' if i % 2 == 0 else '#F1F8E9'
            ax.add_patch(FancyBboxPatch((cx[j] - 1.2, y - rh + 0.25), 2.4, rh - 0.35,
                                        boxstyle='round,pad=0.08', fc=fc, ec='none'))
            ax.text(cx[j], y - rh / 2 + 0.28, txt, ha='center', va='center', fontsize=8.6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig2_framework.png'), dpi=200)
    plt.close(fig)


def fig3_radar():
    labels = ['推理准确率', '可解释性', '可验证性', '成本可控', '开放场景适应']
    data = {
        '符号推理': [95, 95, 98, 90, 20],
        '神经推理': [55, 25, 30, 85, 45],
        '大模型推理': [78, 55, 45, 40, 78],
        '检索增强': [92, 80, 82, 55, 72],
    }
    n = len(labels)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    ang += ang[:1]
    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    colors = ['#4C72B0', '#55A868', '#C44E52', '#CC8B3C']
    for (k, v), c in zip(data.items(), colors):
        vals = v + v[:1]
        ax.plot(ang, vals, color=c, lw=2, label=k)
        ax.fill(ang, vals, color=c, alpha=0.10)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=8)
    ax.set_title('图3  四代推理技术的综合对比（百分制，作者按文献与实验结果评分）',
                 fontsize=11, pad=26)
    ax.legend(loc='upper right', bbox_to_anchor=(1.28, 1.14), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig3_radar.png'), dpi=200)
    plt.close(fig)


def fig4_length():
    e2 = load('e2_neural.json')
    ks = sorted(int(k) for k in e2['acc_by_length'])
    accs = [e2['acc_by_length'][str(k)] for k in ks]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, accs, 'o-', color='#C44E52', lw=2.2, ms=8)
    ax.axvspan(1.7, 3.3, color='#CFD8DC', alpha=0.6)
    ax.text(2.5, 0.12, '训练长度', ha='center', fontsize=9, color='#37474F')
    for k, a in zip(ks, accs):
        ax.annotate(f'{a:.3f}', (k, a), textcoords='offset points',
                    xytext=(0, 10), ha='center', fontsize=9)
    ax.set_xticks(ks)
    ax.set_xlabel('参与相加的操作数个数')
    ax.set_ylabel('精确匹配准确率')
    ax.set_ylim(0, 1.08)
    ax.set_title('图4  神经推理的长度泛化：训练在 2~3 个数，测到 6 个数')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig4_length_gen.png'), dpi=200)
    plt.close(fig)


def fig5_prompting():
    e3 = load('e3_llm.json')['summary']['strategies']
    names = {'direct': '直接回答', 'cot': '链式思考', 'sc': '自一致投票', 'selfcheck': '自我检验'}
    order = ['direct', 'cot', 'sc', 'selfcheck']
    x = np.arange(len(order))
    tot = [e3[s]['acc'] for s in order]
    lg = [e3[s]['acc_logic'] for s in order]
    ar = [e3[s]['acc_arith'] for s in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.25
    ax.bar(x - w, tot, w, label='总体', color='#4C72B0')
    ax.bar(x, lg, w, label='逻辑推导', color='#8172B3')
    ax.bar(x + w, ar, w, label='多步算术', color='#55A868')
    for xi, v in zip(x, tot):
        ax.text(xi - w, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([names[s] for s in order])
    ax.set_ylabel('准确率')
    ax.set_ylim(0, 1.15)
    ax.set_title('图5  同一批题上不同提示策略的准确率（大模型推理）')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig5_prompting.png'), dpi=200)
    plt.close(fig)


def fig6_rag():
    e4 = load('e4_rag.json')['summary']
    order = ['none', 'rag', 'rag_cite', 'rag_selfcheck']
    names = {'none': '不检索', 'rag': '检索增强', 'rag_cite': '检索+引用核查',
             'rag_selfcheck': '检索+自检拒答'}
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    w = 0.26
    acc = [e4[s]['fact_acc_in_kb'] for s in order]
    hal = [e4[s]['hallucination_rate'] for s in order]
    ref = [e4[s]['refuse_rate_out_kb'] for s in order]
    ax.bar(x - w, acc, w, label='库内题正确率', color='#55A868')
    ax.bar(x, hal, w, label='幻觉率', color='#C44E52')
    ax.bar(x + w, ref, w, label='库外题正确拒答率', color='#4C72B0')
    for xi, v in zip(x, acc):
        ax.text(xi - w, v + 0.02, f'{v:.2f}', ha='center', fontsize=8.5)
    for xi, v in zip(x, hal):
        ax.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=8.5)
    for xi, v in zip(x, ref):
        ax.text(xi + w, v + 0.02, f'{v:.2f}', ha='center', fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([names[s] for s in order])
    ax.set_ylabel('比例')
    ax.set_ylim(0, 1.18)
    ax.set_title('图6  检索增强与幻觉抑制的消融结果')
    ax.legend(ncol=3, fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig6_rag.png'), dpi=200)
    plt.close(fig)


def fig7_summary():
    e1 = load('e1_symbolic.json')['summary']
    e2 = load('e2_neural.json')
    e3 = load('e3_llm.json')['summary']['strategies']
    e4 = load('e4_rag.json')['summary']
    labels = ['符号推理\n(规则完整)', '神经推理\n(训练长度内)', '大模型推理\n(自一致投票)',
              '检索增强\n(检索+引用核查)']
    accs = [e1['acc_complete'], e2['acc_by_length']['3'], e3['sc']['acc'], e4['rag_cite']['overall_acc']]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#4C72B0', '#55A868', '#C44E52', '#CC8B3C']
    bars = ax.bar(labels, accs, color=colors, width=0.55)
    for b, v in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.2f}', ha='center', fontsize=10)
    ax.set_ylabel('在各自适用条件下的准确率')
    ax.set_ylim(0, 1.15)
    ax.set_title('图7  四类方法在各自“最佳条件”下的表现（说明：条件不同，仅作定性对照）')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig7_summary.png'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    fig1_timeline()
    fig2_framework()
    fig3_radar()
    fig4_length()
    fig5_prompting()
    fig6_rag()
    fig7_summary()
    print('\n'.join(sorted(os.listdir(FIG))))
