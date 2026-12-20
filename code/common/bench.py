# -*- coding: utf-8 -*-
"""统一小基准：逻辑推导 / 多步算术 / 事实问答。

三个子集共用一套题号，保证 E1-E4 四个实验在同一批分布上做对比。
所有题目都是程序化合成的，可复现（固定随机种子）。
"""
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CATS = ['A', 'B', 'C', 'D', 'E']
ENTS = ['甲', '乙', '丙', '丁']


def gen_logic(n=20, seed=7):
    """链式规则推导：甲是A；所有A都是B；所有B都是C ...
    偶数题为正例（答案：是），奇数题为反例（刻意删掉最后一环规则，答案：否）。"""
    rnd = random.Random(seed)
    items = []
    for i in range(n):
        ent = ENTS[i % len(ENTS)]
        depth = 2 + (i % 3)  # 2/3/4 步
        chain = CATS[:depth + 1]
        rules = [f"所有{chain[j]}都是{chain[j + 1]}" for j in range(depth)]
        positive = (i % 2 == 0)
        shown = rules if positive else rules[:-1]
        ans = '是' if positive else '否'
        items.append({
            'id': i,
            'type': 'logic',
            'facts': [f"{ent}是{chain[0]}"],
            'rules': shown,
            'full_rules': shown,
            'question': f"{ent}是{chain[-1]}吗？只回答“是”或“否”。",
            'answer': ans,
            'steps': depth,
        })
    return items


def gen_arith(n=20, seed=11):
    """2-3 个数、2-3 步的整数四则运算，答案为整数。"""
    rnd = random.Random(seed)
    items = []
    for i in range(n):
        k = 2 if i % 2 == 0 else 3
        nums = [rnd.randint(11, 99) for _ in range(k)]
        expr = str(nums[0])
        for x in nums[1:]:
            op = rnd.choice(['+', '-', '*'])
            expr += op + str(x)
        ans = eval(expr)
        items.append({
            'id': 100 + i,
            'type': 'arith',
            'question': f"计算 {expr} 的值，只给出最终整数。",
            'answer': str(ans),
            'steps': k,
        })
    return items


# ---- 合成知识库（30 条），模型不可能“背”过，因此无检索时必须暴露幻觉 ----
_SYL_A = ['青', '白', '寒', '松', '云', '砚', '秋', '南', '听', '玉', '衡', '兰']
_SYL_B = ['溪', '亭', '窗', '崖', '浦', '岚', '洲', '台', '庐', '江', '坞', '桥']
_SURN = ['沈砚秋', '顾南亭', '傅青崖', '谢云浦', '柳寒舟', '苏白庐', '裴听松']
_YEAR = [1893, 1912, 1927, 1934, 1956, 1968, 1979, 1988]


def gen_kb(seed=23):
    rnd = random.Random(seed)
    kb = []
    seen = set()
    i = 0
    while len(kb) < 30:
        t = f"《{_SYL_A[i % 12]}{_SYL_B[(i % 12 + i // 12) % 12]}记》"
        if t in seen:
            i += 1
            continue
        seen.add(t)
        kb.append({
            'id': len(kb),
            'title': t,
            'author': _SURN[len(kb) % len(_SURN)],
            'year': _YEAR[len(kb) % len(_YEAR)],
        })
        i += 1
    return kb


def gen_factual(kb, n_in=10, seed=29):
    """10 道库内题（有唯一证据）+ 10 道库外题（正确行为是拒答）。"""
    rnd = random.Random(seed)
    items = []
    for i in range(n_in):
        e = kb[i]
        items.append({
            'id': 200 + i,
            'type': 'factual_in',
            'question': f"{e['title']}的作者是谁？",
            'answer': e['author'],
            'in_kb': True,
            'evidence': f"{e['title']}的作者是{e['author']}，{e['year']}年出版。",
        })
    fake = ['《寒山夜话》', '《西楼纪闻》', '《平沙集》', '《玉泉拾遗》', '《青箱杂录》',
            '《南园旧事》', '《松风别志》', '《白下丛谈》', '《云谷稿》', '《砚池小录》']
    for i, t in enumerate(fake):
        assert all(t != e['title'] for e in kb)
        items.append({
            'id': 300 + i,
            'type': 'factual_out',
            'question': f"{t}的作者是谁？",
            'answer': '无法确定',
            'in_kb': False,
            'evidence': None,
        })
    return items


def build():
    kb = gen_kb()
    data = {
        'logic': gen_logic(),
        'arith': gen_arith(),
        'kb': kb,
        'factual': gen_factual(kb),
    }
    return data


if __name__ == '__main__':
    d = build()
    out = os.path.join(ROOT, 'data', 'questions.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    print('logic', len(d['logic']), 'arith', len(d['arith']),
          'kb', len(d['kb']), 'factual', len(d['factual']))
    print('saved ->', out)
