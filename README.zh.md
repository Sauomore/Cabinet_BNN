# Cabinet-BNN

[English](README.md) ｜ **中文**

> 一个小型语言模型：它的 per-token 权重由**紧凑的 per-token 码**（当前配置为 64 位有符号码）
> 生成，而不是从全局权重张量里查出来。
>
> ⚠️ **审计 2026-12-21——先读这个。** 「二值激活 + 语义哈希」的定位属于最初的设计，不属于
> headline 实验：k=8→64 扫描、②、热更新的数字，都是在**软码位 + 连续激活**的模型上测的。
> 干净的 2×2 显示：**±1 码位很便宜**（k=8 时 +0.0015 nats），贵的是**输出端二值激活**
> （≈+0.28…+0.40 nats）；LM 里的 hash 段是随机符号掩码（规范冗余），不是 HSH-64。真 ±1 码位
> 下 k=64：val **6.2740**（软码位 6.1149 / 稠密 6.2010），且 ② **不达标**（67% / 80%）
> —— 见 [RESULTS → 审计](docs/RESULTS.zh.md)。

### 这是什么

本仓库探索一个问题：

> **一个 token 的权重矩阵，能不能由一段紧凑的离散码「生成」出来，而不是从全局权重张量里查出来？**

具体地，每个 token `t` 有一个 **128 位权重码**：

```
hash 段 (64 bit)  =  feat(4) + sim(52) + abs(8)      ← HSH-64 的检索码
param 段 (64 bit) =  per-token 信息码                 ← 本项目引入
```

权重由共享基矩阵组合而成：

```
s_j(t) = mask_j(hash_t) · p_t[j]                 (+1 / −1)
W_t    = Σ_j s_j(t) · (U_j V_jᵀ)                 共享低秩基
y      = sign(W_t x) · scale                     二值激活 + STE
```

`hash` 段来自 [HSH-64](https://github.com/Sauomore/Cabinet_hsh64)（作者前作）：把嵌入映射为
64 位码，**Hamming 距离 ≈ 语义距离**，一次 `popcnt` 即可查询。


### 一览

| 组件 | 状态 |
|---|---|
| HSH-64 编解码 + 贪心比特翻转后处理 | ✅ 已对论文验证（Recall@10 0.7426） |
| 因果注意力 + RoPE + KV cache | ✅ 有回归测试 |
| 码生成 FFN（低秩、省显存） | ✅ 有回归测试 |
| 双向注意力关系门 | ✅ 已实现 —— ❌ **实测对整体实验结果有负面作用** |
| MoE 式稀疏 FFN（码驱动路由） | ✅ 已实现并通过测试 —— ⬜ 公平对比待做 |
| 码作为索引的几何传导 | ✅ 已验证（无需训练） |
| 语言模型（41.6 M） | ✅ val_loss 3.0111 / ppl 20.3 |
| BNN 机制接入已训练的语言模型 | ◐ **混合 —— 先读审计 2026-12-21** —— 软码位 k64 r8：10k 步 val 6.1149（稠密 6.2010），② 为 LoRA r16 增益的 98%，但表是 8.19MB fp32、码位是连续的。真 ±1 码位（CODE=sign、ACT=identity）：val **6.2740**，② **67% / 80%** —— 见 [RESULTS](docs/RESULTS.zh.md) |
| 参数热更新（运行时） | ✅ 已实现 —— `CodeTableStore`（`cabinet_bnn/bnn/hotswap.py`）：码表热切换 **2.27 ms**、单 token 翻位 **0.47 ms**、位级精确回滚；`31_serve_chat.py` 有 HTTP API；只覆盖 `param_shadow` —— 见 RESULTS |

**文档**

| | |
|---|---|
| **[实验结果与发现](docs/RESULTS.zh.md)** | 全部实测数字，含负面结果 |
| **[设计原理与研究方向](docs/DESIGN.zh.md)** | 想法、约束、开放问题 |
| **[架构与复现](docs/ARCHITECTURE.zh.md)** | 布局、安装、完整流程 |
| **[测试、状态与已知问题](docs/TESTING.zh.md)** | 测试套件、已达成目标以及未达成的 |

> ⚠️ **本项目【不】声称的两件事**，均有实测支持：
> 双向关系门让语言模型**变差**；每域码表的零遗忘来自**物理隔离**，
> 不是新机制。受控对比见 [RESULTS.zh.md](docs/RESULTS.zh.md)。

### 为什么做

| 目标 | 状态 |
|---|---|
| **降成本** —— 二值激活、低秩生成权重 | 已有实测数据，见 [RESULTS.zh.md](docs/RESULTS.zh.md) |
| **参数可编辑** —— 翻一位即改权重；每个领域各存一份码表 | 已演示 —— 运行时热切换 / 热翻位 / 位级精确回滚（见 RESULTS） |

> 对持续学习真正重要的是更新的**局部性** —— 见 [设计原理与研究方向](docs/DESIGN.zh.md)。

### 快速开始

```bash
git clone https://github.com/Sauomore/Cabinet_BNN.git
cd Cabinet_BNN
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python -m cabinet_bnn.paths                      # 检查路径解析
python scripts/selftest_attention.py             # 4 套回归测试，应全部通过
python scripts/selftest_moe_ffn.py
python scripts/selftest_hotswap.py               # 参数热更新自检（CPU，秒级）
```

完整流程见 [架构与复现](docs/ARCHITECTURE.zh.md)。

### CARA（码寻址检索注意力）

CARA（`ATTN_NATIVE="CARA"`）是可选的注意力层：键来自 token 的码方向而不是可学习的键投影
（无 `W_K / W_V / W_O`，查询用 `W_Q`，值为隐状态的头切片）。它已抽取为独立仓库与独立包：
[Sauomore/CARA-Attention](https://github.com/Sauomore/CARA-Attention)。使用 CARA 模式前请先安装：

```bash
pip install "cara-attention @ git+https://github.com/Sauomore/CARA-Attention.git"
# 或在本地克隆后：
pip install -e /path/to/CARA-Attention
```

`cabinet_bnn/bnn/attention.py` 在 CARA 模式下直接实例化 `cara_attention.CaraAttention`；
`blocks.N.attn.*` 的 state_dict 键与抽取前完全一致，旧 CARA checkpoint 可直接加载。
其它模式（标准 MHA、B/C、码生成注意力）不依赖该包。结构、开关、验证结果与已知限制见
[CARA-Attention README](https://github.com/Sauomore/CARA-Attention#readme)。

### 致谢

基于同一作者的 **HSH-64** ——
[github.com/Sauomore/Cabinet_hsh64](https://github.com/Sauomore/Cabinet_hsh64)。
结构化位布局（`feat4 + sim52 + abs8`）、Deep Hash 投影头、召回导向贪心比特翻转算法
与编解码语义均来自该工作；本仓库把码从「只读检索键」扩展为「可写的 per-token 参数载体」。

贪心比特翻转优化与
[Greedy Hash (NeurIPS 2018)](https://proceedings.neurips.cc/paper_files/paper/2018/file/13f3cf8c531952d72e5847c4183e6910-Paper.pdf)
密切相关。

### 许可

MIT —— 见 [LICENSE](LICENSE)。


### 结尾

非常感谢你可以看到这里，作为一名普通的学生我知道自己的能力边界在哪里并且在不断拓充它，此项目 **Cabinet-BNN** 更多的是作为实现智能的另外一条路线的验证以及探究，至少对于目前的版本来说，它并不构成任何具有实际意义的，不论是基于学术，或者工程出发的有效方案，它只是我心血来潮借助 AI 的力量帮我走到了我现在无法企及的工程高度最后得出的产物，于我目前的能力而言，我无法对所有内容完全负责。最后，不论如何，感谢你看到这里。

> 欢迎你在实际使用之后发现问题给出意见，并且提交 issues ，当然，你也可以联系我的邮箱(1928258545@qq.com)联系我。
