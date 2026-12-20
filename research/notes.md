# 文献脉络速记（论文第 2 章的底稿）

## 一、符号推理（1956—1980s 中期）

- 逻辑理论机（Newell, Shaw & Simon, 1957）：用启发式规则自动证明《数学原理》定理，机器推理的起点。
- 归结原理（Robinson, 1965）：一阶逻辑定理证明的统一符号演算，给机器推理以严格形式基础。
- 专家系统 MYCIN（Shortliffe & Buchanan, 1975；Davis et al., 1977）：产生式规则 + 可追溯的解释链；对不确定推理做了早期建模。
- 共同短板：知识获取瓶颈、脆弱性（超出规则范围即失效）、组合爆炸。

## 二、神经推理（1986—2016）

- 反向传播（Rumelhart, Hinton & Williams, 1986）：参数可自动学习，隐式推理成为可能。
- 张量积变量绑定（Smolensky, 1990）：分布式表示能否承载符号结构，神经符号研究的源头。
- 反馈网络的图灵完备性（Siegelmann & Sontag, 1995）：理论上的计算能力上限。
- LSTM（Hochreiter & Schmidhuber, 1997）、注意力（Bahdanau et al., 2015）、深度学习（LeCun et al., 2015）。
- 短板：学到的是分布内相关性，外推能力差（本文实验 2 用长度泛化直接演示）。

## 三、大模型推理（2017—2023）

- Transformer（Vaswani et al., 2017）→ 预训练 + 上下文学习（Brown et al., 2020）。
- 思维链（Wei et al., 2022）、零样本思维链（Kojima et al., 2022）、自一致投票（Wang et al., 2023）、
  思维树（Yao et al., 2023）、最少到最多提示（Zhou et al., 2023）、ReAct（Yao et al., 2023）、
  Reflexion（Shinn et al., 2023）、Self-Refine（Madaan et al., 2023）。
- 可验证路线：检验器训练（Cobbe et al., 2021）、过程奖励（Lightman et al., 2024）、
  程序辅助（Gao et al., 2023；Chen et al., 2023）、工具调用（Schick et al., 2023）。
- 争议与局限：涌现能力的争议（Wei et al., 2022 与 Schaeffer et al., 2023）；组合性与规划能力的失败
  （Dziri et al., 2023；Valmeekam et al., 2023）；自我纠错收益有限（Huang et al., 2024）。

## 四、检索增强与幻觉抑制（2020—至今）

- 检索增强生成（Lewis et al., 2020）、REALM（Guu et al., 2020）、DPR（Karpukhin et al., 2020）、
  RETRO（Borgeaud et al., 2022）。
- 自反思与纠正：Self-RAG（Asai et al., 2024）、CRAG（Yan et al., 2024）。
- 幻觉：综述（Ji et al., 2023；Huang et al., 2023）、检测（Manakul et al., 2023）、
  链式验证（Dhuliawala et al., 2024）、长文本事实性（Min et al., 2024）、
  自动化评测（Es et al., 2024；Gao et al., 2023）。
- 知识与冲突：知识存储机制（Allen-Zhu & Li, 2024）、知识冲突（Xu et al., 2024）。

## 五、融合方向

- 神经符号第三波（Garcez & Lamb, 2023）、稳健智能的路线主张（Marcus, 2020）、
  Logic-LM（Pan et al., 2023）、AlphaGeometry（Trinh et al., 2024）、FunSearch（Romera-Paredes et al., 2024）。

## 六、本文实验与文献的对应关系

| 实验 | 对应文献判断 |
|---|---|
| 实验1 符号推理（规则完备 1.00 / 缺失三成 0.60） | 符号推理严格但依赖知识形式化 |
| 实验2 神经推理（长度 2~3 训练，长度 6 掉到 0.13） | 分布拟合 ≠ 规则外推（Dziri et al., 2023 同类观察） |
| 实验3 提示策略（0.33 → 0.93 → 0.98 → 0.88） | 提示提升显著但有天花板；自我检验收益有限（Huang et al., 2024） |
| 实验4 检索增强（幻觉率 1.00 → 0.15 → 0.00） | 检索解决“有无依据”，验证机制解决“是否承认不知道” |
