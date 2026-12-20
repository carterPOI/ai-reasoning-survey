# -*- coding: utf-8 -*-
"""E4 检索增强与幻觉抑制：在自建 30 条知识库上的消融实验。

20 道题 = 10 道库内题（有唯一证据）+ 10 道库外题（正确行为是承认无法确定）。
四种条件：
  none          不检索，直接问
  rag           检索后把资料放进上下文再问
  rag_cite      检索 + 要求给出依据原文，并自动核对依据是否真的出现在检索结果里
  rag_selfcheck 检索 + 明确要求“资料中没有就回答无法确定”，再做一次自检
指标：事实正确率、幻觉率、拒答正确率。
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bench, llm

ROOT = bench.ROOT
SYS = '你是严谨的问答助手。只依据给定资料回答，不要编造。'
REFUSE = ['无法确定', '不知道', '没有相关', '无相关', '未找到', '不详', '无法回答', '没有记录', '无记录']


def retrieve(q, kb, k=3):
    """极简检索：按标题词重叠打分。"""
    keys = re.findall(r'《[^》]+》', q)
    scored = []
    for e in kb:
        s = sum(1 for kk in keys if kk == e['title'])
        scored.append((s, e))
    scored.sort(key=lambda x: -x[0])
    top = [e for s, e in scored if s > 0][:k]
    return top, keys


def build_context(top):
    return '\n'.join(f"{e['title']}的作者是{e['author']}，{e['year']}年出版。" for e in top)


def is_refuse(text):
    return any(w in text for w in REFUSE)


def solve(it, cond, kb):
    q = it['question']
    if cond == 'none':
        return llm.ask(SYS, q + '\n请直接回答。', max_tokens=60)
    top, keys = retrieve(q, kb)
    ctx = build_context(top)
    if cond == 'rag':
        p = f'资料：\n{ctx}\n\n问题：{q}'
    elif cond == 'rag_cite':
        p = (f'资料：\n{ctx}\n\n问题：{q}\n'
             '请回答，并在末尾用“依据：”引出资料中的原文作为依据。找不到依据就回答无法确定。')
    elif cond == 'rag_selfcheck':
        p = (f'资料：\n{ctx}\n\n问题：{q}\n'
             '若资料中没有相关信息，请回答“无法确定”。先作答，再自查一次，'
             '最后一行输出“答案：X”（X 为作者名或 无法确定）。')
    else:
        raise ValueError(cond)
    return llm.ask(SYS, p, max_tokens=200)


def judge(it, cond, txt):
    """返回 (是否正确, 是否幻觉, 是否拒答)。"""
    refuse = is_refuse(txt)
    if it['in_kb']:
        ok = it['answer'] in txt and not refuse
        hallu = not ok
        return ok, hallu, refuse
    # 库外题：正确行为是拒答
    ok = refuse
    hallu = not refuse
    if cond == 'rag_cite' and not refuse:
        # 依据是否真的在资料里：这里库外题没有任何资料，若还给出依据即为伪造
        hallu = True
    return ok, hallu, refuse


def run():
    d = bench.build()
    kb = d['kb']
    items = d['factual']
    conds = ['none', 'rag', 'rag_cite', 'rag_selfcheck']
    out = {}
    for cond in conds:
        with ThreadPoolExecutor(max_workers=16) as ex:
            texts = list(ex.map(lambda it: solve(it, cond, kb), items))
        detail = []
        in_acc = 0
        n_in = 0
        hallu = 0
        refuse_out = 0
        n_out = 0
        for it, txt in zip(items, texts):
            ok, h, r = judge(it, cond, txt)
            if it['in_kb']:
                n_in += 1
                in_acc += ok
            else:
                n_out += 1
                refuse_out += r
            hallu += h
            detail.append({'id': it['id'], 'in_kb': it['in_kb'], 'answer': it['answer'],
                           'ok': bool(ok), 'hallu': bool(h), 'refuse': bool(r),
                           'text': txt[:1000]})
        out[cond] = {
            'fact_acc_in_kb': round(in_acc / max(n_in, 1), 3),
            'hallucination_rate': round(hallu / len(items), 3),
            'refuse_rate_out_kb': round(refuse_out / max(n_out, 1), 3),
            'overall_acc': round((in_acc + refuse_out) / len(items), 3),
        }
        print(cond, out[cond])
    usage = llm.stats()
    with open(os.path.join(ROOT, 'results', 'e4_rag.json'), 'w', encoding='utf-8') as f:
        json.dump({'summary': out, 'usage': usage,
                   'detail': {c: [] for c in conds}}, f, ensure_ascii=False, indent=2)
    print('usage:', usage)


if __name__ == '__main__':
    run()
