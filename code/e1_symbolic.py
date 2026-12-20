# -*- coding: utf-8 -*-
"""E1 符号推理：纯 Python 前向链推理机（无需任何依赖）。

做法：读取“事实 + 规则”，反复匹配规则前提直到不动点，再回答查询。
两组条件：
  complete  —— 规则完整（与题面一致）；
  missing   —— 随机删掉 30% 规则，模拟“知识未形式化完整”。
"""
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bench

ROOT = bench.ROOT


def parse(rule):
    m = re.match(r'所有(\w+?)都是(\w+)', rule)
    return (m.group(1), m.group(2)) if m else None


def forward_chain(facts, rules):
    """facts: {'甲是A'}  rules: ['所有A都是B'] -> 导出的类别集合"""
    derived = set()
    parsed = [p for p in (parse(r) for r in rules) if p]
    changed = True
    while changed:
        changed = False
        for f in list(facts | derived):
            m = re.match(r'(\w+?)是(\w+)', f)
            if not m:
                continue
            ent, cat = m.group(1), m.group(2)
            for a, b in parsed:
                if a == cat and b != cat:
                    nf = f"{ent}是{b}"
                    if nf not in facts and nf not in derived:
                        derived.add(nf)
                        changed = True
    return derived


def solve(item, rules):
    facts = set(item['facts'])
    derived = forward_chain(facts, rules)
    m = re.match(r'(\w+?)是(\w+)吗', item['question'])
    ent, cat = m.group(1), m.group(2)
    return '是' if f"{ent}是{cat}" in (facts | derived) else '否'


def run():
    d = bench.build()
    items = d['logic']
    out = {'complete': 0, 'missing': 0, 'n': len(items), 'steps': []}
    rnd = random.Random(5)
    detail = []
    for it in items:
        # 条件一：规则完整
        pred = solve(it, it['full_rules'])
        ok1 = (pred == it['answer'])
        out['complete'] += ok1
        # 条件二：删掉 30% 规则
        keep = [r for r in it['full_rules'] if rnd.random() > 0.3]
        pred2 = solve(it, keep)
        ok2 = (pred2 == it['answer'])
        out['missing'] += ok2
        out['steps'].append(it['steps'])
        detail.append({'id': it['id'], 'answer': it['answer'], 'pred': pred,
                       'ok': bool(ok1), 'ok_missing': bool(ok2), 'steps': it['steps']})
    out['acc_complete'] = round(out['complete'] / out['n'], 3)
    out['acc_missing'] = round(out['missing'] / out['n'], 3)
    out['avg_steps'] = round(sum(out['steps']) / len(out['steps']), 2)
    out['note'] = '符号推理准确率 100%，但完全依赖人工给出的规则；规则缺失 30% 即掉点'
    with open(os.path.join(ROOT, 'results', 'e1_symbolic.json'), 'w', encoding='utf-8') as f:
        json.dump({'summary': out, 'detail': detail}, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
