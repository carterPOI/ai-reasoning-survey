# -*- coding: utf-8 -*-
"""E3 大模型推理：同一批题（逻辑 20 + 算术 20）上比较四种提示策略。

策略：
  direct    直接给答案
  cot       链式思考（一步步推理）
  sc        自一致投票（3 次采样，多数一致）
  selfcheck 链式思考 + 自我检查改错
指标：准确率、平均生成 token 数。
"""
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bench, llm

ROOT = bench.ROOT
SYS = '你是严谨的答题助手。回答简洁，严格按要求给出答案。'


def extract(text, qtype):
    """从模型输出里抽最终答案。"""
    if text.startswith('【调用失败】'):
        return None
    if qtype == 'logic':
        m = re.findall(r'(是|否)', text)
        return m[-1] if m else None
    else:
        m = re.findall(r'[-]?\d+', text.replace(',', ''))
        return m[-1] if m else None


def fmt_question(it):
    if it['type'] == 'logic':
        return ('已知：' + '；'.join(it['facts'] + it['rules']) + '\n'
                + it['question'])
    return it['question']


def build_prompt(strategy, it):
    q = fmt_question(it)
    if strategy == 'direct':
        return q + '\n只输出答案本身。'
    if strategy == 'cot':
        return q + '\n请一步步推理，最后一行输出“答案：X”。'
    return q + '\n请一步步推理，最后一行输出“答案：X”。'


def solve_one(it, strategy):
    qtype = it['type']
    if strategy == 'direct':
        txt = llm.ask(SYS, build_prompt('direct', it), max_tokens=30)
        return extract(txt, qtype), 1, txt
    if strategy == 'cot':
        txt = llm.ask(SYS, build_prompt('cot', it), max_tokens=500)
        return extract(txt, qtype), 1, txt
    if strategy == 'sc':
        outs = [llm.ask(SYS, build_prompt('cot', it), temperature=0.8, max_tokens=500)
                for _ in range(3)]
        preds = [p for p in (extract(o, qtype) for o in outs) if p is not None]
        pred = Counter(preds).most_common(1)[0][0] if preds else None
        return pred, 3, '\n---\n'.join(outs)
    if strategy == 'selfcheck':
        first = llm.ask(SYS, build_prompt('cot', it), max_tokens=500)
        p2 = ('题目：' + fmt_question(it) + '\n\n你的解答：\n' + first
              + '\n\n请检查上面的推理与答案是否有误，若有误请改正。'
              + '最后一行输出“答案：X”。')
        second = llm.ask(SYS, p2, max_tokens=500)
        return extract(second, qtype), 2, first + '\n===自检===\n' + second
    raise ValueError(strategy)


def run():
    d = bench.build()
    items = d['logic'] + d['arith']
    strategies = ['direct', 'cot', 'sc', 'selfcheck']
    results = {}

    for st in strategies:
        with ThreadPoolExecutor(max_workers=16) as ex:
            outs = list(ex.map(lambda it: solve_one(it, st), items))
        per_type = {'logic': [0, 0], 'arith': [0, 0]}
        detail = []
        for it, (pred, ncalls, raw) in zip(items, outs):
            ok = (pred == it['answer'])
            per_type[it['type']][0] += ok
            per_type[it['type']][1] += 1
            detail.append({'id': it['id'], 'type': it['type'], 'answer': it['answer'],
                           'pred': pred, 'ok': bool(ok), 'n_calls': ncalls,
                           'raw': raw[:2000]})
        acc = sum(v[0] for v in per_type.values()) / len(items)
        results[st] = {
            'acc': round(acc, 3),
            'acc_logic': round(per_type['logic'][0] / per_type['logic'][1], 3),
            'acc_arith': round(per_type['arith'][0] / per_type['arith'][1], 3),
            'avg_calls_per_item': round(sum(x[1] for x in outs) / len(items), 2),
            'detail': detail,
        }
        print(st, results[st]['acc'], results[st]['acc_logic'], results[st]['acc_arith'],
              'avg_calls', results[st]['avg_calls_per_item'])

    usage = llm.stats()
    out = {'strategies': {k: {kk: vv for kk, vv in v.items() if kk != 'detail'}
                          for k, v in results.items()},
           'usage': usage,
           'n_items': len(items)}
    with open(os.path.join(ROOT, 'results', 'e3_llm.json'), 'w', encoding='utf-8') as f:
        json.dump({'summary': out, 'detail': {k: v['detail'] for k, v in results.items()}},
                  f, ensure_ascii=False, indent=2)
    print('usage:', usage)


if __name__ == '__main__':
    run()
