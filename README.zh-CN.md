# Machine Learning Dojo

> **Standing on the shoulders of giants.**  
> [English](README.md) · **简体中文** · [在线免安装工作台 (GitHub Pages)](https://yuze-li2026.github.io/machine-learning-dojo/)

面向具备基础数学与编程能力学习者的开源机器学习实操工作台：以 **39 项经典论文与权威教材**为理论源头，在 **6 组真实公开基准数据源**上用纯 Python / NumPy 手写 **15 个核心算法模块**，并基于开源可视化组件实时渲染模型内部计算过程。

[![Live Demo](https://img.shields.io/badge/Live%20Workbench-GitHub%20Pages%20(Pyodide)-0f766e.svg)](https://yuze-li2026.github.io/machine-learning-dojo/)
[![CI](https://github.com/Yuze-Li2026/machine-learning-dojo/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuze-Li2026/machine-learning-dojo/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Yuze-Li2026/machine-learning-dojo?color=9a3412)](https://github.com/Yuze-Li2026/machine-learning-dojo/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-1b3b6f.svg)](LICENSE)
[![Provenance Policy](https://img.shields.io/badge/Provenance-Zero%20AI%20Fabrication-0f766e.svg)](CONTENT_POLICY.md)
[![Curriculum: 15 Units](https://img.shields.io/badge/Curriculum-6%20Stages%20%C2%B7%2015%20Units-9a3412.svg)](#六阶段递进式课程体系-6-stages--15-progressive-units)

**在线免安装体验（GitHub Pages · 浏览器内 Pyodide WebAssembly 运行 Python/NumPy）：**  
https://yuze-li2026.github.io/machine-learning-dojo/

<p align="center">
  <img src="docs/images/curriculum-architecture.svg" alt="Machine Learning Dojo 6-Stage 15-Unit Architecture" width="100%" />
</p>

## 真实内部计算可视化一览

以下四张图板直接由本仓库纯 NumPy 参考实现在真实数据集（Efron Diabetes、UCI/NIST Digits、Tiny Shakespeare）上运行产生的数值张量绘制：

<p align="center">
  <img src="docs/images/real-traces-gallery.svg" alt="Real Computation Traces from Pure-NumPy Reference Runs" width="100%" />
</p>

---

## 核心原则与架构 (Design Principles)

1. **一手权威溯源与自动化门禁（`verify-provenance` / `check-links`）**
   - 不内置 AI 撰写的伪教材文本。全部 **39 项**经典论文、权威开源教材与开源参考实现登记在 [`registry/provenance.json`](registry/provenance.json)，自动化检查各单元至少声明两条开放获取来源，验证登记结构与引用关系；`python dojo.py check-links` 单独巡检外链可达性。自动化检查无法确认文献内容与推导正确性，也不能独立证明上游数据来源真实性。
   - 全部 **6 组真实公开数据集**（7 个来自登记上游的文件，模型可能使用划分或子集）登记在 [`datasets/MANIFEST.json`](datasets/MANIFEST.json) 并附带 **SHA-256** 完整性校验。详见 [`CONTENT_POLICY.md`](CONTENT_POLICY.md)。
2. **递进式单元结构**
   - 每个任务单元包含：真实业务背景、交互式数据集探索分析（EDA 统计与 Pearson 相关性热力图）、一手参考文献章节锚点、KaTeX 核心公式、推导要点、复杂度与数值边界、概念自检、自动化数学校验（中心差分梯度检查、KKT 最优性、EM 单调性、Shapley 效率公理等）以及消融研究问题。
3. **基于真实计算轨迹的开源可视化**
   - 依托 **Apache ECharts**、**KaTeX** 与 **SVG DAG**，15 套图表直接读取学习者 Python / NumPy 代码在真实数据集上输出的张量、梯度、树结构与概率分布，并配套实验参数记录表（支持导出 Markdown 报告）、逐行代码 Diff 对比与浅色/深色双主题。
4. **双执行引擎与终端 CLI**
   - **本地可信代码子进程（`npm run dev` / `start-dojo.bat` / `start-dojo.sh`）**：独立子进程执行、25 秒超时保护、原生 NumPy 计算；不是操作系统安全沙箱。
   - **零安装静态 Web 模式（GitHub Pages）**：在无本地后端时自动切换至浏览器 **Pyodide WebAssembly** Worker 运行同一套 Python / NumPy 评测框架与原始数据集。
   - **Rustlings 风格终端 CLI（`dojo.py`）** 与 **自动化回归及变异测试套件（`tests/test_dojo_suite.py`）**。

---

## 六阶段递进式课程体系 (6 Stages · 15 Progressive Units)

| # | 阶段 | 任务单元 | 公开数据集（登记范围） | 核心一手权威出处 | 内部计算可视化 |
|---|---|---|---|---|---|
| 01 | Stage I | **线性回归、特征尺度与梯度下降** | Efron Diabetes (`n=442`) | CS229 §1, ISLP Ch.3, MML §9.2, Distill (Goh 2017) | 2D 损失等高面 + GD 轨迹 + 条件数对比 |
| 02 | Stage I | **正则化与坐标下降（Ridge & Lasso）** | Efron Diabetes (`n=442`) | Hoerl & Kennard (1970), Tibshirani (1996), Efron (2004), ESL §3.4, ISLP §6.2 | 复现 Efron Fig.1 系数路径 + 5 折 CV 曲线 |
| 03 | Stage I | **逻辑回归、MLE 与临床风险阈值** | UCI Breast Cancer ID 17 (`n=569`) | Cox (1958), CS229 §2.1, ISLP §4.3, PRML §4.3 | 2D 概率曲面 + ROC + 实时 FN/FP 混淆矩阵 |
| 04 | Stage I | **概率生成模型：朴素贝叶斯与 LDA** | UCI Wine ID 109 (`n=178`) | Fisher (1936), CS229 §4–5, ISLP §4.4, PRML §4.2 | LDA 线性 vs NB 二次边界 + 收缩 NLL + 13×13 Σ |
| 05 | Stage II | **CART 决策树与不纯度递归分裂** | UCI Wine ID 109 (`n=178`) | Breiman et al. (1984), ISLP §8.1, ESL §9.2 | CART 决策树拓扑图 + 轴平行划分边界 |
| 06 | Stage II | **随机森林与梯度提升树（GBDT）** | UCI Red Wine Quality ID 186 (`n=1,599`) | Breiman (2001), Friedman (2001), ESL Ch.10 & 15 | RF vs GBDT 逐阶段 RMSE + 伪残差衰减 + 特征增益 |
| 07 | Stage II | **支持向量机（SVM）与核技巧** | UCI Breast Cancer ID 17 (`n=569`) | Cortes & Vapnik (1995), CS229 §6, PRML §7.1, ESL §12 | 最大间隔决策面 + 支持向量 + 36×36 RBF Gram |
| 08 | Stage III | **PCA 奇异值分解与 K-Means++** | UCI/NIST Digits ID 80 (`n=1,797`) | Pearson (1901), Lloyd (1982), MML Ch.10, CS229 §11/13 | 8×8 特征数字 + 低秩重构对比 + 质心轨迹 |
| 09 | Stage IV | **自动微分引擎、反向传播与 MLP** | UCI/NIST Digits ID 80 (`n=1,797`) | Rumelhart et al. (1986), Karpathy `micrograd`, Goodfellow DL §6.5 | Autograd SVG DAG (`val`/`grad`) + 8×8 感受野 |
| 10 | Stage IV | **现代优化器：Momentum / RMSProp / Adam** | Efron Diabetes + UCI Digits | Polyak (1964), Kingma & Ba (2015), SGDR (2017), Goh (2017) | 病态二次曲面四优化器轨迹 + MLP 收敛 + Cosine LR |
| 11 | Stage IV | **二维卷积、最大池化与 CNN 反向传播** | UCI/NIST Digits (`8×8` 图像) | LeCun et al. (1998), Goodfellow DL Ch.9, d2l.ai Ch.7 | 3×3 卷积核 + 6×6 ReLU 特征图 + 3×3 Pool 图 |
| 12 | Stage V | **Transformer 完整块（MHA + Pre-LN + GELU）** | UCI/NIST Digits (`8×8` 行块) | Vaswani (2017), Ba (2016), Hendrycks (2016), Xiong (2020) | 4 头注意力 + 1/√d_k 熵坍缩 + 8 层 Pre-LN/Post-LN |
| 13 | Stage VI | **高斯混合模型（GMM）与 EM 算法** | UCI Wine ID 109 (`n=178`) | Dempster-Laird-Rubin (1977), CS229 §12, PRML Ch.9, MML Ch.11 | EM 对数似然单调上升 + 软聚类不确定性 + BIC |
| 14 | Stage VI | **温度缩放校准、ECE 与 Shapley 归因** | UCI Breast Cancer ID 17 (`n=569`) | Guo et al. (ICML 2017), Lundberg & Lee (SHAP 2017), Breiman (2001) | 校准前后可靠性图 + 温度 NLL 曲线 + 个案 Shapley |
| 15 | Stage VI | **收官实战：Micro-GPT 自回归训练与解码** | Tiny Shakespeare (`1.11M chars`) | Bengio (2003), Radford (GPT-2 2019), Karpathy `nanoGPT` | 困惑度收敛 + 字符因果注意力 + 温度/Top-k 生成 |

---

## 学习方式

阅读[学习指南](docs/LEARNING_GUIDE.md)，按数学先修知识选择单元，用原文阅读、独立实现、运行评测与对照实验完成闭环。参考实现与测试通过仅代表工具的验证，不代表个人掌握或科研成果。本仓库工具与文档可能包含 AI 辅助编写内容；理论以所引用的原始资料为准，结论以自己的实际实验为准。

## 数据范围

数据登记表记录具体下载文件。Digits 为 scikit-learn 打包的 1,797 样本子集，不是 UCI 完整训练与测试集；乳腺癌数据加载时重编码标签，使恶性为正类；Shakespeare 加载器提供最多 40,000 个 16 字符窗口及原文本。各单元可能对数据划分或抽样，应记录实际实验范围。医疗相关例子仅供教学，不能作为临床决策依据。

## Quick Start

### 环境要求
- CI 基准环境：**Python 3.11** + **NumPy**（仅此一项 Python 依赖），以及 **Node.js 22**。其他环境未覆盖完整 CI。

### 方式一：本地交互式 Web 工作台（推荐）

```bash
python -m pip install -r requirements.txt
npm ci
npm run dev
```

随后浏览器打开 `http://localhost:5173`。本地模式与 CLI 会以当前用户权限执行 Python，请仅运行可信代码，勿将原生执行服务暴露给其他机器，也不要用于评测陌生人的提交。在线浏览器模式不需要本地执行服务；使用静态 Pages 可以避免接触本地原生 API。浏览器执行不是通用安全沙箱，代码可以使用 Worker 中的浏览器能力。本地开发模式（包括切换到浏览器运行时）只运行可信代码。原生服务仅接收会话认证代理的请求，最多同时执行两个任务。Windows 用户也可直接双击 `start-dojo.bat`，macOS / Linux 用户可执行 `./start-dojo.sh`。

### 方式二：构建零安装静态版（GitHub Pages / Pyodide WASM）

```bash
npm run build
```

产物输出至 `dist/`，仓库内置 [`.github/workflows/pages.yml`](.github/workflows/pages.yml) 可一键部署至 GitHub Pages。

### 方式三：终端 CLI 与完整验证套件

```bash
python dojo.py list
python dojo.py info 01
python dojo.py init 01
python dojo.py test 01
python dojo.py check-links
npm run verify
```

---

## 适用人群与学习场景

- 具备基础线性代数、微积分、概率论与 Python 编程能力，希望**不依赖黑盒框架、从零推导出手写实现**机器学习与现代 Transformer / Micro-GPT 核心模块的同学。
- 正在自学 **Stanford CS229**、**ISLP / ESLII**、**Bishop PRML**、**Goodfellow Deep Learning** 或 **Karpathy `micrograd` / `nanoGPT`**，需要配套真实数据集与自动化数学校验实验台的自学者。
- 高校机器学习课程助教或授课教师，需要开箱即用的浏览器端（Pyodide WebAssembly）或本地纯 NumPy 实验平台。

---

## 关联开源 CS & AI 自学体系

本项目与以下开源自学仓库构成从**数学基础 → 算法数据结构 → 统计学习 → 现代机器学习与大模型核心**的完整路线：

| 学习阶段 | 开源仓库 | 核心内容与形态 |
|---|---|---|
| 数学基础 | [discrete-mathematics](https://github.com/Yuze-Li2026/discrete-mathematics)（[在线阅读](https://yuze-li2026.github.io/discrete-mathematics/)） | MIT 6.042J 离散数学 25 讲中文讲义、速查表、Python 校验与在线阅读器 |
| 数学基础 | [linear-algebra-map](https://github.com/Yuze-Li2026/linear-algebra-map)（[交互图谱](https://yuze-li2026.github.io/linear-algebra-map/)） | MIT 18.06（Gilbert Strang）线性代数 30 篇 Obsidian 知识图谱与交互式 DAG |
| 算法与数据结构 | [algorithm-atlas](https://github.com/Yuze-Li2026/algorithm-atlas)（[网页版](https://yuze-li2026.github.io/algorithm-atlas/)） | 交互式算法与数据结构知识图谱（12 分支、135 知识点、间隔复习、Web / Android / Windows） |
| 统计学习 | [stat-learning-numpy](https://github.com/Yuze-Li2026/stat-learning-numpy)（[在线图鉴](https://yuze-li2026.github.io/stat-learning-numpy/)） | 李航《统计学习方法》（第 2 版）19 章纯 NumPy 复现、59 张实测图与测试套件 |
| 现代 ML 与 LLM | **machine-learning-dojo**（[在线工作台](https://yuze-li2026.github.io/machine-learning-dojo/)） | 15 个递进式纯 NumPy 实操单元（线性回归至 Micro-GPT）与实时内部计算可视化 |

---

## 开源协议与归属 (License & Attribution)

- 本项目原创软件代码采用 **MIT License**（见 [`LICENSE`](LICENSE)）。
- 全部公开数据集、经典论文与开源依赖库的完整归属与协议详见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) 与 [`registry/provenance.json`](registry/provenance.json)。
