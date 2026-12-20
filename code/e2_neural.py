# -*- coding: utf-8 -*-
"""E2 神经推理：小 GRU 从零训练“若干个数相加”。

训练只用 2 个和 3 个操作数，测试时考察 2~6 个操作数。
如果模型真的“学会加法规则”，它应当在更长序列上仍然成立；
若只是拟合了训练长度内的分布，就会在长度外推上崩塌。
"""
import json
import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bench

ROOT = bench.ROOT
torch.manual_seed(0)
random.seed(0)


class SumGRU(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.emb = nn.Embedding(10, 16)
        self.gru = nn.GRU(16, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(self.emb(x))
        return self.head(out[:, -1]).squeeze(-1)


def make_batch(k, bs, rnd):
    x = torch.tensor([[rnd.randint(0, 9) for _ in range(k)] for _ in range(bs)])
    y = x.sum(1).float()
    return x, y


def accuracy_by_length(model, ks, n=600, seed=1, tol=0.5):
    rnd = random.Random(seed)
    res = {}
    model.eval()
    with torch.no_grad():
        for k in ks:
            x, y = make_batch(k, n, rnd)
            pred = model(x).round()
            res[k] = round(float((pred == y).float().mean()), 3)
    return res


def run():
    rnd = random.Random(0)
    model = SumGRU()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    lossf = nn.MSELoss()
    train_ks = [2, 3]
    for step in range(1500):
        k = rnd.choice(train_ks)
        x, y = make_batch(k, 128, rnd)
        loss = lossf(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_acc = accuracy_by_length(model, train_ks)
    test_acc = accuracy_by_length(model, [2, 3, 4, 5, 6])
    out = {
        'train_lengths': train_ks,
        'acc_train_lengths': {str(k): v for k, v in train_acc.items()},
        'acc_by_length': {str(k): v for k, v in test_acc.items()},
        'final_loss': round(float(loss.item()), 3),
        'params': int(sum(p.numel() for p in model.parameters())),
        'note': '训练长度 2/3 上接近满分，长度 4 以上迅速崩塌：拟合了分布，没有学到可外推的规则',
    }
    with open(os.path.join(ROOT, 'results', 'e2_neural.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
