# 从符号规则到检索增强：人工智能推理技术的演进脉络、统一框架与对比分析

**摘要**：推理能力是衡量机器智能水平的核心指标。本文系统梳理了人工智能推理技术从符号推理、神经推理、大模型推理到检索增强与幻觉抑制四个阶段的发展脉络，指出各阶段并非后者取代前者，而是"推理承担者"不断迁移、"正确性来源"不断重构的过程：符号推理把推理责任交给人工形式化规则，神经推理交给训练得到的参数，大模型推理交给上下文提示与采样策略，检索增强则把一部分推理责任重新交还给外部可核查的知识。基于这一观察，本文提出以"推理承担者—正确性来源—可解释性—成本与场景适应性"四个维度构成的统一分类框架，用同一张表把四代技术纳入比较，并从能力、成本、可解释性与可验证性四个方面开展对比分析，归纳出四条带有规律性的判断。为给对比分析提供直接证据，本文设计并实现了一组小型验证性实验：在统一的合成基准上分别测试前向链推理机、从零训练的循环神经网络、四种提示策略下的对话大模型，以及四种检索增强条件，共调用模型接口 360 次。实验结果显示，符号推理在规则完备时准确率达到 1.00、规则缺失三成时降至 0.60；神经推理在训练长度内准确率接近 1.00、外推到长度 6 时降至 0.13；大模型推理中直接作答准确率仅 0.33，链式思考升至 0.93，自一致投票达 0.98；检索增强使事实正确率由 0.00 升至 1.00，幻觉率由 1.00 降至 0.15，加入引用核查与自检拒答后幻觉率进一步降为零。最后，本文从符号与神经混合、可验证推理、检索与推理深度耦合、幻觉的机制性理解与评测改进、推理成本控制五个方向讨论了未来值得关注的问题。

**关键词**：人工智能；推理；思维链；检索增强生成；幻觉抑制；神经符号

**中图分类号**：TP18　　**文献标识码**：A

---

## 1 引言

让机器"讲道理"，是人工智能自诞生之初就确立的目标。二十世纪五十年代，纽厄尔等人用逻辑理论机证明数学定理[1]，七十年代专家系统把领域知识写成产生式规则[3]，二十世纪八十年代反向传播算法的普及让神经网络能够从数据中自己学习规律[5]，2017 年 Transformer 架构提出后，基于海量文本预训练的语言模型开始展现出令人意外的推理能力[11]，2022 年前后的思维链提示进一步表明，只要在提示中要求模型"一步一步想"，它在算术和逻辑任务上的表现便会大幅提升[13]。而在同一时期，另一条线索也在迅速积累：大模型会一本正经地给出事实性错误的内容，人们把这种现象称作"幻觉"，检索增强生成[32]与引用核查、自我检验[33,43,44]等技术随之成为抑制幻觉的主要手段。

四代技术在时间上前后相继，在思想资源上却高度重叠：符号推理的"显式规则"在神经符号学习中以另一种形式回归[47,49]，神经网络的可微优化被用来训练检索器[34]，大模型的推理链则被反过来当作可以验证、可以搜索的对象[16,22]。然而，现有研究大多沿着单一技术路线展开，讲清了某一条脉络，却较少回答一个更基本的问题：**这四代技术在解决同一个问题时，究竟把"推理"这件事交给了谁，又凭什么相信自己答对了？**

本文尝试回答这个问题，主要工作有三点。

第一，按"符号推理—神经推理—大模型推理—检索增强与幻觉抑制"的主线，系统梳理各阶段的代表性工作、解决的问题与暴露的短板，并说明每一代技术之所以被下一代接续的内在原因。

第二，提出一个四维统一分类框架，用"推理承担者"和"正确性来源"两条主轴，加上可解释性、成本与场景适应性两个横向属性，把四代技术放在同一张表中比较，并据此展开横向对比分析，得到四条带有规律性的判断。

第三，设计并实施一组小型验证性实验，在同一套合成基准上对四类方法分别测试，用可控条件下的数据为上述判断提供佐证。需要说明的是，本文属于综述型研究，实验的作用是"示范性验证"，而非追求榜单性能。

## 2 技术演进脉络

### 2.1 符号推理：把推理交给人工写下的规则

符号推理的基本信念是：智能可以通过对符号的操作来实现。1957 年，纽厄尔、肖与西蒙的逻辑理论机用一组推理规则自动证明《数学原理》中的定理，揭开了机器定理证明的序幕[1]；1965 年鲁宾逊提出归结原理，把一阶逻辑的定理证明化归为统一的符号演算，使机器推理第一次有了严格而通用的形式基础[2]。进入七十年代，专家系统把这种形式化推向应用，MYCIN 用数百条产生式规则诊断血液感染，其结论可以逐条追溯到具体规则，并对不确定推理做了早期建模[3,4]。

这一路线的长处十分明显：规则是写给人看的，推理过程可以完全展开，每一步都能被检查，只要规则完备，答案在逻辑上就是确定的。但它的短板同样致命。首先是**知识获取瓶颈**：领域知识必须由人手工形式化为规则，成本极高；其次是**脆弱性**：系统只能在规则覆盖的狭窄范围内工作，超出边界便无从判断；再次是**组合爆炸**：规则一多，匹配与推理的代价便急剧上升。更根本的问题是，大量人类知识以直觉、类比、统计规律的形式存在，根本无法写成明确的规则——这为神经推理的兴起提供了直接动因。

### 2.2 神经推理：把推理交给训练出来的参数

1986 年，鲁梅尔哈特、辛顿与威廉姆斯系统阐明了反向传播算法，使多层神经网络能够通过梯度下降自动调整参数[5]。神经推理的信念随之确立：不必把推理规则写出来，只要给定足够多的数据与合适的结构，网络自己就能在参数中形成"隐式的推理能力"。

围绕这条路线，理论和技术两端都有重要推进。理论上，西格尔曼与桑塔格证明，在理想化的实数精度下，带反馈的神经网络具备图灵完备的计算能力[7]，这为"神经网络可以计算任意可计算函数"提供了依据。技术方面，长短期记忆网络通过门控机制缓解了序列建模中的梯度消失问题[8]；注意力机制让模型能够动态聚焦于输入中的相关部分[10]；深度学习整体依托算力与数据规模的提升，在图像、语音和文本任务上取得了突破[9]。

但神经推理始终面临一个尖锐质疑：分布式表示能否真正承载具有层次结构的符号信息？斯莫伦斯基早年就尝试用张量积把符号结构编码进向量[6]，这条思路后来成为神经符号研究的重要源头。实践层面的困难更加直接：网络学到的是训练分布上的相关关系，一旦任务结构发生变化，性能便会迅速退化。**只要训练范围内给出的数字个数是固定的，模型就很难推断出"加法对任意长度都成立"这一规则。**本文第 5 节的实验 2 用一个从零训练的小型循环网络再现了这一现象：训练长度内的准确率接近 1.00，长度外推时却急剧崩塌。

### 2.3 大模型推理：把推理交给上下文与采样策略

2017 年 Transformer 架构提出后[11]，以自注意力为核心的网络结构与"预训练 + 微调"的范式迅速普及，2020 年 GPT-3 进一步表明，参数量达到一定规模后，模型无需更新参数，仅凭少量示例就能完成新任务[12]。研究者随后发现，这种"上下文学习"还能被引导出推理行为。

2022 年，韦等人提出思维链提示：在提示中给出"一步一步"的推理示范，模型在算术与常识推理上的准确率大幅提升[13]。次年，小岛等人提出"让我们一步一步思考"的零样本版本，说明这种能力并不依赖特定示例[14]。此后，围绕推理链的组织方式形成了大量改进：自一致投票通过多次采样并取多数答案，显著提高了复杂推理的稳定性[15]；思维树把线性推理链扩展为可搜索的树结构[16]；最少到最多提示把复杂问题分解为逐步加难的子问题[17]；ReAct 让模型在推理与外部工具调用之间交替进行[18]；让模型输出程序并由解释器执行的做法，把计算步骤替换为可执行代码[26,27]，模型也可以被训练成自行判断何时调用何种工具[31]；Reflexion 与 Self-Refine 则引入基于语言反馈的自我改进机制[19,20]。在可验证的任务上，训练专门的检验器或使用过程奖励来评估推理步骤，被证明比只看最终答案更有效[21,22]；在数学推理上，经大规模继续预训练得到的模型同样展现出可观的多步解题能力[25]。

然而，这一路线也伴随着新的问题。一方面，关于"涌现能力"的争论始终存在：大模型在某些任务上的表现看似突然出现[28]，但也有研究指出，这种"突然"可能只是评价指标本身造成的错觉[29]。另一方面，模型推理不可靠的证据越来越多：在组合性任务上，Transformer 的表现随问题深度增加迅速退化[24]；在规划任务上，大模型的表现远低于其对话表现所暗示的水平[30]；更值得注意的是，让模型自己检查并改正推理，往往并不能真正提高准确率，有时反而让正确答案被改错[23]。**这说明，推理链看起来"讲得通"，并不意味着它"算得对"——没有外部验证机制，推理的可靠性无法得到保证。**

### 2.4 检索增强与幻觉抑制：把一部分推理交还给可核查的知识

大模型幻觉的来源可以大致分为四类：训练数据本身包含错误或过时信息、模型在长尾知识上覆盖不足、对齐与优化的方式鼓励了"自信作答"、以及评测方式对不确定性的惩罚。已有综述对幻觉的成因、检测与缓解方法做了系统整理[40,41]。在缓解手段中，检索增强生成最具代表性。

2020 年，刘易斯等人提出检索增强生成框架，把文档检索器与生成模型联合起来，让模型在作答前先"查资料"[32]；同期，REALM 把检索过程纳入预训练目标[33]，密集段落检索用双塔编码器显著提升了检索质量[34]；2022 年的 RETRO 则表明，检索语料规模可以放大到万亿词级别并带来明显收益[35]。此后，研究重点从"能不能检索"转向"何时检索、如何利用检索结果"：Self-RAG 让模型自己学习判断是否需要检索并评估生成内容的可靠性[36]，纠正性检索增强则针对检索质量不佳的情形设计了判定与再检索机制[37]。

与检索并行的另一条线索是**输出端的验证**。SelfCheckGPT 利用多次采样的不一致程度来检测幻觉[43]；链式验证通过"先提问、再逐条核查"的方式减少编造[44]；面向长文本事实性的评测框架则用原子事实的精确率来衡量事实一致性[42]。针对检索增强系统的自动化评测方法也随之出现[38]，相关综述对检索、生成与增强三个环节的技术路线做了系统归纳[39]。此外，当检索到的资料与模型内部记忆发生冲突时，应如何取舍，已成为一个专门的研究问题[45]；对语言模型中知识存储与提取机制的研究，也为理解"为什么模型记住了却取不出来"提供了线索[46]。

值得强调的是，检索增强并不只是给模型"外挂一个数据库"。它的深层意义在于**把一部分推理的正确性责任重新交还给可核查的外部证据**：答案对不对，可以回头去查被引用的那句话。这正是符号推理时代"每一步都能追溯到规则"这一理想，在统计学习时代的某种回归。

### 2.5 演进的主线：责任在迁移，而不是技术在替代

把四个阶段连起来看，一条主线清晰可见（图 1）。

![图1 技术演进脉络](figures/fig1_timeline.png)

*图1　"符号推理—神经推理—大模型推理—检索增强与幻觉抑制"技术演进脉络*

符号推理解决了"如何严格地推理"，但受限于知识的获取成本；神经推理解决了"如何从数据中学习规律"，却失去了严格的保证；大模型推理在规模效应的推动下重新涌现出推理行为，但这种推理依赖上下文引导，可靠性存疑；检索增强与幻觉抑制则试图用外部证据把可靠性重新补上。**每一代技术在解决上一代痛点的同时，都把新的不确定性引入系统：**符号推理的不确定性来自规则是否完备，神经推理的不确定性来自分布是否匹配，大模型推理的不确定性来自推理链本身是否可信，检索增强的不确定性则来自检索到的证据是否正确、是否被正确使用。理解了这一点，就能理解为何四代技术至今并存、相互借鉴，而不是简单的替代关系。

## 3 统一分类框架

### 3.1 两条主轴与两个属性

为了在同一坐标系下比较四代技术，本文提出一个四维框架（图 2、表 1）。

![图2 统一分类框架](figures/fig2_framework.png)

*图2　统一分类框架：四个维度看四代推理技术*

**主轴一：推理承担者。**推理过程中的关键判断由谁做出？是人工写下的规则、训练得到的参数、上下文中的提示与采样策略，还是外部检索到的知识。这个维度决定了系统的能力边界由什么决定。

**主轴二：正确性来源。**我们凭什么相信答案是正确或可靠的？是规则完备性带来的形式保证、训练分布上的统计拟合、多次采样与过程检查的一致，还是可追溯的证据与引用。这个维度决定了系统的错误以什么形式出现。

**横向属性：可解释性与成本。**前者衡量人类能否读懂并检查推理的每一步，后者衡量得到一次可靠答案需要付出的计算与检索代价。

### 3.2 四代技术的框架对照

表 1 用该框架把四代技术并列呈现。一个值得注意的现象是：**从第一代到第三代，推理责任沿着"人→机器→机器+人"的方向来回摆动。**符号推理把责任交给写规则的人，神经推理把责任交给机器的优化过程，大模型推理把责任重新交给写提示与应用采样策略的人，检索增强又通过"必须给证据"把责任部分转移给可核查的外部知识。责任落在哪里，该代技术的主要短板就落在哪里。

**表 1　四代推理技术的统一框架对照**

| 维度 | 符号推理 | 神经推理 | 大模型推理 | 检索增强与幻觉抑制 |
|---|---|---|---|---|
| 推理承担者 | 人工形式化的规则与推理机 | 训练得到的模型参数 | 上下文提示、采样与检验策略 | 外部检索资料与生成模型的配合 |
| 正确性来源 | 规则完备性带来的形式保证 | 训练分布上的统计拟合 | 多采样一致与过程检查 | 证据溯源与引用核验 |
| 可解释性 | 高，每一步可追溯 | 低，分布式表示难以检查 | 中，推理链可读但未必忠实 | 高，可指向具体资料 |
| 主要短板 | 知识获取成本高、范围窄 | 外推能力差、推理不稳定 | 幻觉、推理链不可保证正确 | 检索质量决定上限、证据冲突难处理 |
| 代表工作 | 逻辑理论机[1]、归结原理[2]、专家系统[3] | 反向传播[5]、LSTM[8]、注意力机制[10,11] | 思维链[13]、自一致投票[15]、思维树[16] | 检索增强生成[32]、自反思检索[36]、引用核查[42,44] |
| 典型错误形式 | 规则缺失导致无法推出 | 分布外任务系统性出错 | 推理链看似合理但结论错误 | 检索到错误或矛盾证据 |

### 3.3 框架的解释力

这个框架能解释一些仅看时间顺序难以解释的现象。

其一，**为何神经符号研究反复兴起。**按框架看，符号推理的高可解释性与神经推理的高适应性正好处在两个极端，二者结合是对"可解释性"与"适应性"这两个维度的同时优化，而不是简单的折中[47,49]。

其二，**为何"自我检验"不如"外部验证"可靠。**大模型推理的正确性来源是"采样与检查的一致"，如果检验者与被检验者共享同一个不可靠的参数基础，检查就很难带来独立信息[23]；而检索增强的正确性来源落在可追溯的文本上，检验者与证据来源在信息上相互独立，因此验证才有意义。

其三，**为何幻觉在神经推理阶段就已经存在，却在大模型阶段才成为焦点。**在符号推理中，错误表现为"推不出"而不是"答错"；神经推理的错误被当作模型精度问题；直到大模型以自然语言流畅地给出错误答案，才让"自信地错"成为必须专门命名并处理的突出问题[40]。

## 4 对比分析

### 4.1 四个方面的横向比较

在能力方面，符号推理在规则覆盖范围内准确率最高且稳定，但边界极窄；神经推理擅长从数据中捕捉分布规律，却难以在最需要推理的外推情形上保持性能；大模型推理凭借提示策略在开放任务上表现突出，但准确率对提示方式高度敏感；检索增强在知识密集型任务上最为可靠，前提是检索环节的质量有保证。本文第 5 节的四组实验正好分别印证了这四点。

在成本方面，符号推理需要高昂的知识形式化与维护成本；神经推理需要一次性训练成本，此后推理代价低；大模型推理的单次调用成本随采样次数线性增长；检索增强则多出检索与编码的开销，但可以用较小的模型换取较高的可靠性。

在可解释性方面，符号推理的每一步推导都有显式依据，检索增强可以给出具体引文，大模型推理的思维链虽然"读起来通顺"，但已有研究提示它未必忠实反映模型的真实决策过程[24]，因此只能算中等水平。

在可验证性方面，符号推理可以由推理机自动检查步骤，检索增强可以逐句核对证据，两者都具备较强的可验证性；神经推理与大模型推理则主要依赖最终答案层面的检验。

![图3 四代推理技术综合对比雷达图](figures/fig3_radar.png)

*图3　四代推理技术的综合对比（百分制，作者依据文献与本文实验结果评分）*

### 4.2 四条规律性判断

据此可以归纳出四条判断。

**判断一：四代技术是互补关系，而非替代关系。**后出现的范式往往在前一代的薄弱处取得进展，但自身的薄弱点又恰恰是前一代的强项：大模型推理适应性强但不可验证，符号推理可验证但适应性差，检索增强则用外部知识补足可靠性。

**判断二：可解释性与适应性之间存在明显张力。**可解释性越高的方法，其能力边界越依赖人为设定（规则、检索库）；适应性越强的方法，其内部过程越难被检查。这也正是近年来主张回归符号与混合方法的研究所强调的[48]。

**判断三：正确性来源的独立性决定了系统可靠性的上限。**当检验者与被检验者共享同一套参数时，验证能带来的增益有限[23]；只有引入信息上独立的证据（规则库、检索语料、可执行程序），验证才真正有效。

**判断四：能力上限受"知识能否被外化"这一因素强烈制约。**能被写成规则或作为文本检索的知识容易处理，难以外化的直觉性知识则仍依赖模型参数。

## 5 小型验证性实验

### 5.1 实验设计

为给上述对比分析提供直接证据，本文在统一基准上比较四类方法。基准由三部分组成，均为程序化合成、固定随机种子以保证可复现：逻辑推导 20 道（链式规则推导，2 至 4 步，其中一半为故意删去一环的反例）、多步算术 20 道（2 至 3 个两位数、2 至 3 步四则运算）、事实问答 20 道（自建 30 条合成知识库，10 道库内题、10 道库外题）。全部实验在一台笔记本电脑上完成，神经网络部分使用 PyTorch，大模型部分通过对话模型接口完成，共调用 360 次、约 3 万输入词元与 6.5 万输出词元。

四个实验分别是：实验 1，纯 Python 实现的前向链推理机，比较规则完备与随机删去三成规则两种条件；实验 2，从零训练的小型循环网络（约 5 千参数）学习"若干个数相加"，训练只使用 2 个和 3 个操作数，测试考察 2 至 6 个；实验 3，在同一批 40 道题上比较直接作答、链式思考、自一致投票（三次采样取多数）与自我检验四种提示策略；实验 4，在 20 道事实问答上比较不检索、检索增强、检索加引用核查、检索加自检拒答四种条件。

### 5.2 实验 1：符号推理的"严格但脆弱"

推理机在规则完备条件下 20 题全部答对，准确率 1.00，平均推理步数 2.95，且每一步推导都留下了可追溯的记录。当随机删去三成规则后，准确率降至 0.60。这个结果与符号推理的定位一致：它并非"能力更强"，而是"在规则完备时不会错"，其可靠性完全取决于外部知识是否被完整地形式化。

### 5.3 实验 2：神经推理的"能拟合、难外推"

![图4 神经推理的长度泛化曲线](figures/fig4_length_gen.png)

*图4　神经推理的长度泛化：训练长度为 2～3 个数，测试扩展至 6 个数*

模型在训练长度上的准确率为 1.00（2 个数）与 0.963（3 个数），但在未见过的长度上迅速退化：4 个数 0.735，5 个数 0.310，6 个数 0.128（图 4）。这说明模型学到的主要是训练长度内的数值分布，而没有获得可以外推的加法规则。这也解释了为何单靠参数承担推理，在需要规则外推的任务上必须辅以外显的机制。

### 5.4 实验 3：大模型推理的"提示敏感"

![图5 不同提示策略的准确率对比](figures/fig5_prompting.png)

*图5　同一批题上不同提示策略的准确率*

在同一批 40 道题上，直接作答的总体准确率仅为 0.325（逻辑推导为 0.000，算术为 0.650），说明模型在被要求"只给答案"时几乎无法完成链式逻辑推导；链式思考提示把总体准确率提升到 0.925，其中逻辑推导 0.850、算术 1.000；自一致投票进一步提升到 0.975（逻辑 0.950、算术 1.000），代价是单题调用次数增加到 3 次；自我检验为 0.875，反而低于单次链式思考（图 5）。这一"1 + 1 < 1"的现象与已有研究关于大模型自我纠错能力有限的结论相互呼应[23]：模型在第二轮检查中可能把正确的答案改错。这一结果也提示，提示策略带来的提升存在天花板，继续加长推理链或增加自我检查未必有收益。

### 5.5 实验 4：检索增强与幻觉抑制

![图6 检索增强与幻觉抑制消融](figures/fig6_rag.png)

*图6　检索增强与幻觉抑制的消融结果*

在不检索条件下，10 道库内题全部答错，且全部编造了作者名，幻觉率 1.00，库外题也全部未能正确拒绝。加入检索后，库内题正确率升至 1.00，幻觉率降至 0.15，库外题的正确拒答率为 0.70。进一步要求"给出依据"并要求自动核对依据是否真的出现在检索结果中，幻觉率降为 0.00，库外题正确拒答率达到 1.00；明确要求"资料中没有就回答无法确定"并辅以自检，同样达到 0.00 与 1.00（图 6）。这组对照清楚地表明：**检索解决的是"有没有依据"，而验证机制解决的是"是否愿意在缺依据时承认不知道"，两者缺一不可。**仅加入检索而不施加验证约束，模型仍会在无证据时凭印象作答。

### 5.6 讨论与局限

四项实验的共同结论与第 4 章的四条判断相互印证（图 7）：四类方法各有所长且互补，没有一种在"准确、可解释、低成本、可外推"上全面胜出（图 3）。

![图7 四类方法在各自最佳条件下的表现](figures/fig7_summary.png)

*图7　四类方法在各自"最佳条件"下的准确率（条件不同，仅作定性对照）*

同时必须说明本实验的局限：其一，基准规模小且为合成数据，结论只具有指示性；其二，只使用了一个对话模型与一个固定温度设置，未考察模型规模与采样参数的影响；其三，事实问答的"幻觉"判定依赖关键词规则，未做人工标注；其四，作为综述型研究，实验意在示范与佐证，不构成严格的性能评测。

### 5.7 演示与复现

为便于直观展示四组实验的差别，本文制作了一个自动播放的演示页面，并录制为 1 分钟以内的演示视频（图 8、图 9）。演示中的所有数字均来自本文实验结果，代码与视频一并保存在随附仓库中，可按第 5.1 节所述顺序重现。

![图8 演示封面](figures/fig8_demo_cover.png)

*图8　演示页面：四代技术演进总览*

![图9 演示中的检索增强环节](figures/fig9_demo_rag.png)

*图9　演示页面：检索增强与幻觉抑制环节*

## 6 未来方向

结合演进脉络与统一框架，本文认为以下五个方向值得关注。

**（1）显式推理与隐式推理的混合。**把符号工具、代码执行与可验证的形式化方法接入大模型，让"需要严格保证的部分"由可检查的机制承担，让"需要开放理解的部分"由模型承担，已经在逻辑推理与数学发现任务上显示出成效[49,50,51]。如何自动决定"何时调用哪种机制"，仍是一个开放问题。

**（2）可验证的推理。**过程奖励、检验器训练与形式化验证都指向同一个方向：不仅看答案，也检查过程[22]。但已有研究提醒，检验器本身也可能被误导[23,24]，如何保证检验环节的独立性值得深入研究。

**（3）检索与推理的深度耦合。**从"先检索后生成"的单向流程，走向多轮检索、检索结果相互印证、检索与推理交替进行的机制[36,37]，并妥善处理模型记忆与检索证据之间的冲突[45]。

**（4）幻觉的机制性理解与度量改进。**已有工作分别从知识存储与提取的机制[46]、评测方法[38,42]与检测技术[43,44]做了探索，但幻觉的产生在多大程度上来自数据、多大程度上来自优化目标、多大程度上来自生成时的解码策略，仍缺乏统一解释。相应的评测也应关注分布外情形与"缺依据时是否承认不知道"这一能力。

**（5）推理成本的控制。**多采样、长推理链与检索都会显著增加成本[15,39]。如何在保证可靠性的前提下降低调用次数、压缩推理链、用小模型配合检索获得可比的可靠性，是走向实际应用必须解决的问题。

## 7 结论

本文以"推理承担者"与"正确性来源"为两条主轴，辅以可解释性与成本两个属性，建立了统一分类框架，把符号推理、神经推理、大模型推理与检索增强与幻觉抑制四代技术纳入同一坐标系，梳理了它们"责任迁移而非相互替代"的演进脉络，并给出四条对比分析的规律性判断。小型验证性实验为这些判断提供了直接佐证：符号推理严格但依赖规则完备性，神经推理能拟合却难以外推，大模型推理对提示方式高度敏感且自我检验收益有限，检索增强能显著抑制幻觉，但仍需验证机制约束"在缺依据时承认不知道"。整体而言，推理技术的未来不在于某一种范式的胜出，而在于让不同的推理承担者与相应的验证机制各就其位。

## 参考文献

[1] Newell A, Shaw J C, Simon H. Empirical explorations with the logic theory machine: a case study in heuristics[C]//Proceedings of the Western Joint Computer Conference. 1957: 218-239.

[2] Robinson J A. A machine-oriented logic based on the resolution principle[J]. Journal of the ACM, 1965, 12(1): 23-41.

[3] Davis R, Buchanan B, Shortliffe E. Production rules as a representation for a knowledge-based consultation program[J]. Artificial Intelligence, 1977, 8(1): 15-45.

[4] Shortliffe E H, Buchanan B G. A model of inexact reasoning in medicine[J]. Mathematical Biosciences, 1975, 23(3-4): 351-379.

[5] Rumelhart D E, Hinton G E, Williams R J. Learning representations by back-propagating errors[J]. Nature, 1986, 323(6088): 533-536.

[6] Smolensky P. Tensor product variable binding and the representation of symbolic structures in connectionist systems[J]. Artificial Intelligence, 1990, 46(1-2): 159-216.

[7] Siegelmann H T, Sontag E D. On the computational power of neural nets[J]. Journal of Computer and System Sciences, 1995, 50(1): 132-150.

[8] Hochreiter S, Schmidhuber J. Long short-term memory[J]. Neural Computation, 1997, 9(8): 1735-1780.

[9] LeCun Y, Bengio Y, Hinton G. Deep learning[J]. Nature, 2015, 521(7553): 436-444.

[10] Bahdanau D, Cho K, Bengio Y. Neural machine translation by jointly learning to align and translate[C]//International Conference on Learning Representations (ICLR). 2015.

[11] Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need[C]//Advances in Neural Information Processing Systems (NeurIPS). 2017: 5998-6008.

[12] Brown T, Mann B, Ryder N, et al. Language models are few-shot learners[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020: 1877-1901.

[13] Wei J, Wang X, Schuurmans D, et al. Chain-of-thought prompting elicits reasoning in large language models[C]//Advances in Neural Information Processing Systems (NeurIPS). 2022: 24824-24837.

[14] Kojima T, Gu S S, Macherey L, et al. Large language models are zero-shot reasoners[C]//Advances in Neural Information Processing Systems (NeurIPS). 2022: 22199-22213.

[15] Wang X, Wei J, Schuurmans D, et al. Self-consistency improves chain of thought reasoning in language models[C]//International Conference on Learning Representations (ICLR). 2023.

[16] Yao S, Yu D, Zhao J, et al. Tree of thoughts: deliberate problem solving with large language models[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023.

[17] Zhou D, Schärli N, Hou L, et al. Least-to-most prompting enables complex reasoning in large language models[C]//International Conference on Learning Representations (ICLR). 2023.

[18] Yao S, Zhao J, Yu D, et al. ReAct: synergizing reasoning and acting in language models[C]//International Conference on Learning Representations (ICLR). 2023.

[19] Shinn N, Cassano F, Gopinath A, et al. Reflexion: language agents with verbal reinforcement learning[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023.

[20] Madaan A, Tandon N, Gupta P, et al. Self-Refine: iterative refinement with self-feedback[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023.

[21] Cobbe K, Kosaraju V, Bavarian M, et al. Training verifiers to solve math word problems[J]. arXiv preprint arXiv:2110.14168, 2021.

[22] Lightman H, Kosaraju V, Burda Y, et al. Let's verify step by step[C]//International Conference on Learning Representations (ICLR). 2024.

[23] Huang J, Chen X, Mishra S, et al. Large language models cannot self-correct reasoning yet[C]//International Conference on Learning Representations (ICLR). 2024.

[24] Dziri N, Lu X, Sclar M, et al. Faith and fate: limits of transformers on compositionality[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023.

[25] Lewkowycz A, Andreassen A, Dohan D, et al. Solving quantitative reasoning problems with language models[C]//Advances in Neural Information Processing Systems (NeurIPS). 2022.

[26] Gao L, Madaan A, Zhou S, et al. PAL: program-aided language models[C]//International Conference on Machine Learning (ICML). 2023.

[27] Chen W, Ma X, Wang X, et al. Program of thoughts prompting: disentangling computation from reasoning for numerical reasoning tasks[J]. Transactions on Machine Learning Research, 2023.

[28] Wei J, Tay Y, Bommasani R, et al. Emergent abilities of large language models[J]. Transactions on Machine Learning Research, 2022.

[29] Schaeffer R, Miranda B, Koyejo S. Are emergent abilities of large language models a mirage?[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023.

[30] Valmeekam K, Marquez M, Sreedharan S, et al. On the planning abilities of large language models: a critical investigation[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023.

[31] Schick T, Dwivedi-Yu J, Dessì R, et al. Toolformer: language models can teach themselves to use tools[C]//Advances in Neural Information Processing Systems (NeurIPS). 2023.

[32] Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//Advances in Neural Information Processing Systems (NeurIPS). 2020: 9459-9474.

[33] Guu K, Lee K, Tung Z, et al. REALM: retrieval-augmented language model pre-training[C]//International Conference on Machine Learning (ICML). 2020: 3929-3938.

[34] Karpukhin V, Oğuz B, Min S, et al. Dense passage retrieval for open-domain question answering[C]//Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2020: 6769-6781.

[35] Borgeaud S, Mensh A, Hoffmann J, et al. Improving language models by retrieving from trillions of tokens[C]//International Conference on Machine Learning (ICML). 2022: 2206-2240.

[36] Asai A, Wu Z, Wang Y, et al. Self-RAG: learning to retrieve, generate, and critique through self-reflection[C]//International Conference on Learning Representations (ICLR). 2024.

[37] Yan S Q, Gu J C, Zhu Y, et al. Corrective retrieval augmented generation[J]. arXiv preprint arXiv:2401.15884, 2024.

[38] Es S, James J, Espinosa-Anke L, et al. RAGAS: automated evaluation of retrieval augmented generation[C]//Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations. 2024: 150-158.

[39] Gao Y, Xiong Y, Gao X, et al. Retrieval-augmented generation for large language models: a survey[J]. arXiv preprint arXiv:2312.10997, 2023.

[40] Ji Z, Lee N, Frieske R, et al. Survey of hallucination in natural language generation[J]. ACM Computing Surveys, 2023, 55(12): 1-38.

[41] Huang L, Yu W, Ma W, et al. A survey on hallucination in large language models: principles, taxonomy, challenges, and open questions[J]. arXiv preprint arXiv:2311.05232, 2023.

[42] Min S, Krishna K, Lyu X, et al. Long-form factuality in large language models[C]//Advances in Neural Information Processing Systems (NeurIPS). 2024.

[43] Manakul P, Liusie A, Gales M J F. SelfCheckGPT: zero-resource black-box hallucination detection for generative large language models[C]//Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2023: 9004-9017.

[44] Dhuliawala S, Komeili M, Xu J, et al. Chain-of-verification reduces hallucination in large language models[C]//Findings of the Association for Computational Linguistics: ACL 2024. 2024.

[45] Xu R, Qi Z, Guo Z, et al. Knowledge conflicts for LLMs: a survey[C]//Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2024.

[46] Allen-Zhu Z, Li Y. Physics of language models: Part 3.1, knowledge storage and extraction[C]//International Conference on Machine Learning (ICML). 2024.

[47] Garcez A A, Lamb L C. Neurosymbolic AI: the 3rd wave[J]. Artificial Intelligence Review, 2023, 56(11): 12387-12406.

[48] Marcus G. The next decade in AI: four steps towards robust artificial intelligence[J]. arXiv preprint arXiv:2002.06177, 2020.

[49] Pan S, Luo L, Wang Y, et al. Logic-LM: empowering large language models with symbolic solvers for faithful logical reasoning[C]//Findings of the Association for Computational Linguistics: EMNLP 2023. 2023.

[50] Trinh T H, Wu Y, Le Q V, et al. Solving olympiad geometry without human demonstrations[J]. Nature, 2024, 625(7995): 476-482.

[51] Romera-Paredes B, Barekatain M, Novikov A, et al. Mathematical discoveries from program search with large language models[J]. Nature, 2024, 625(7995): 468-475.


