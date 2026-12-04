# CASG SDK

**Coverage-Aware Structured Grading** —— 面向 LLM 主观题评分的分布感知校准工具包。

CASG 把主观题评分建模为一条可复用的四环节管线，对外暴露为干净的 Python 库与命令行工具：

1. **要点分解**：把题目拆解为可独立评分的要点量规
2. **要点覆盖评估**：逐要点判定 `full` / `partial` / `missing` 并给出覆盖率
3. **加权计分**：在给定题目权重下按幂函数宽大公式计算总分
4. **α\* 校准**：在分布目标下用连续优化求解最优宽大指数 α\*

SDK 不绑定任何 LLM 厂商，只要 OpenAI 兼容的 `/chat/completions` 端点即可接入；也内置离线
Mock 客户端用于测试与演示，全流程可断网运行。

---

## 安装

```bash
# 本地安装（开发）
pip install -e .

# 仅核心（离线计分 / 校准）
pip install numpy scipy

# 需要在线调用 LLM 时追加
pip install "casg-grading[llm]"
```

要求 Python 3.9 及以上，核心依赖 numpy 与 scipy。

---

## 快速开始

### Python API

```python
from casg import CASG, OpenAIChatClient, load_questions, load_answers, load_human_scores

client = OpenAIChatClient(model="deepseek-v4-flash", base_url="https://api.deepseek.com/v1")
casg = CASG(client=client, max_workers=4)

questions = load_questions("questions.json")      # 题目 + 量规
answers = load_answers("answers.jsonl")           # 学生作答
human = load_human_scores("human_scores.json")    # 人工评分基线

# 已有量规时跳过分解；否则 casg.decompose(questions) 先生成
evaluations = casg.evaluate(questions, answers)              # 环节②
report = casg.calibrate_and_score(evaluations, questions, human)  # 环节③+④

print(report.calibration.alpha_star, report.scores)
```

若题目尚未带量规，用 `casg.run(...)` 一键跑通全流程：

```python
questions, evaluations, report = casg.run(questions, answers, human)
```

### 命令行

```bash
# 环节①：要点分解
casg decompose --questions questions.json --out rubrics.json

# 环节②：覆盖评估
casg evaluate --questions rubrics.json --answers answers.jsonl --out evaluations.json

# 环节④：α* 校准
casg calibrate --questions rubrics.json --evaluations evaluations.json \
               --human human_scores.json --loss pdsigma01 --out calibration.json

# 环节③：用指定 α 计分
casg score --questions rubrics.json --evaluations evaluations.json \
           --alpha 0.825 --out scores.json

# 端到端
casg run --questions questions.json --answers answers.jsonl \
         --human human_scores.json --outdir out/
```

离线试跑（不联网，使用固定 Mock 响应）：

```bash
casg run --questions examples/data/questions.json \
         --answers examples/data/answers.jsonl \
         --human examples/data/human_scores.json \
         --outdir out/ --offline --mock examples/data/mock_eval.json
```

---

## 输入文件格式

SDK 的输入由三类数据构成，均可用 JSON 承载。所有读取器对字段别名保持宽容，写出器统一输出规范化结构。

### 1. 题目与量规 `questions.json`

题目文本、满分与要点量规。`keypoints` 可留空，由环节①自动生成。

```json
[
  {
    "question_id": "Q1",
    "question_text": "简述数据库索引的作用与代价。",
    "max_score": 100,
    "keypoints": [
      {
        "keypoint_id": "1",
        "name": "加速查询",
        "max_score": 50,
        "description": "索引能加快数据检索的效率",
        "reference_answer": "索引借助 B+ 树等数据结构减少磁盘 I/O，从而加快查询",
        "subpoints": [
          {"subpoint_id": "1.1", "text": "借助 B+ 树等数据结构组织数据"},
          {"subpoint_id": "1.2", "text": "减少磁盘 I/O"},
          {"subpoint_id": "1.3", "text": "加快查询速度"}
        ]
      },
      {
        "keypoint_id": "2",
        "name": "写入代价",
        "max_score": 50,
        "description": "索引带来的额外开销",
        "reference_answer": "索引占用存储空间，并增加插入、更新、删除的维护开销",
        "subpoints": [
          {"subpoint_id": "2.1", "text": "占用额外存储空间"},
          {"subpoint_id": "2.2", "text": "插入、更新、删除的维护开销"}
        ]
      }
    ]
  }
]
```

字段说明：

| 字段 | 必填 | 说明 |
|---|---|---|
| `question_id` | 是 | 题目唯一标识 |
| `question_text` | 是 | 题干 |
| `max_score` | 否 | 题目满分，默认 100 |
| `keypoints[].keypoint_id` | 是 | 评分点在该题内的唯一标识 |
| `keypoints[].name` | 否 | 评分点名称 |
| `keypoints[].max_score` | 否 | 评分点满分，题目内各评分点之和应等于题目满分 |
| `keypoints[].description` | 否 | 评分要点，判断学生是否涉及该主题 |
| `keypoints[].reference_answer` | 否 | 详细答案，判断学生是否全面准确 |
| `keypoints[].subpoints[].subpoint_id` | 否 | 子点标识，建议形如 `"1.1"`（评分点序号.子点序号） |
| `keypoints[].subpoints[].text` | 否 | 子点描述，即评分点内部的具体细节 |

**三层量规结构（论文 §3.2）**：量规按 `题目 -> 评分点 -> 子点` 三层组织。子点是覆盖评估的最小单位，
覆盖比例 `coverage_ratio = 被覆盖子点数 / 子点总数`。子点一经分解即在评估前固定，对同一题目的所有
学生答案保持一致。当某个评分点未给出 `subpoints` 时，该评分点退化为两层评估，覆盖率由模型自报。

兼容别名：`id` / `kp_id`（评分点标识）、`kp_name`（名称）、`kp_score`（满分）、`desc`（评分要点）、
`answer`（详细答案）、`subpoints` / `sub_points`（子点列表，元素可为字符串或对象）、
`subpoint_id` / `id`（子点标识）、`text` / `desc`（子点描述）、题目级 `text`（题干）。
整体也可包裹为 `{"questions": [...]}`。

### 2. 学生答案 `answers.jsonl`

每行一条作答记录，便于流式读取与大规模数据。

```jsonl
{"question_id": "Q1", "student_id": "S01", "answer_text": "索引通过 B+ 树……"}
{"question_id": "Q1", "student_id": "S02", "answer_text": "索引可以让查询更快……"}
```

也可用 `answers.json`，支持两种写法：

```json
[
  {"question_id": "Q1", "student_id": "S01", "answer_text": "……"}
]
```

```json
{"Q1": {"S01": "……", "S02": "……"}}
```

字段说明：

| 字段 | 必填 | 说明 |
|---|---|---|
| `question_id` | 是 | 关联的题目 |
| `student_id` | 是 | 学生唯一标识 |
| `answer_text` | 是 | 作答文本，兼容别名 `answer` |

### 3. 人工评分基线 `human_scores.json`

人工评分的整卷总分，作为分布对齐与一致性评估的参照。两种写法：

```json
{"S01": 90.0, "S02": 74.0, "S03": 58.0, "S04": 40.0}
```

```json
[
  {"student_id": "S01", "score": 90.0},
  {"student_id": "S02", "score": 74.0}
]
```

字段说明：

| 字段 | 必填 | 说明 |
|---|---|---|
| `student_id` | 是 | 学生唯一标识 |
| `score` | 是 | 人工总分，兼容别名 `human_score`、`human_total_100` |

映射写法的键即学生标识。整体也可包裹为 `{"scores": ...}` 或 `{"students": [...]}`。

### 4. 题目权重 `question_weights.json`（可选）

缺省为等权，权重之和为 1.0。

```json
{"Q1": 0.5, "Q2": 0.5}
```

---

## 输出文件格式

| 产物 | 结构 | 说明 |
|---|---|---|
| `evaluations.json` | `{"<qid>": {"<sid>": {"keypoints": [...]}}}` | 逐要点覆盖评估 |
| `scores.json` | `{"<sid>": 总分}` | 整卷 CASG 分数 |
| `report.json` | 见下 | 汇总：分数、α、指标、校准结果、告警 |
| `rubrics.json` | `questions.json` 同构 | 生成或补齐后的量规 |

`report.json` 示例：

```json
{
  "scores": {"S01": 90.2, "S02": 76.5},
  "alpha": 0.825,
  "metrics": {"P": 0.20, "D": 0.30, "sigma": 10.1, "pearson_r": 0.94,
              "qwk_10": 0.90, "mae": 7.2},
  "calibration": {
    "alpha_star": 0.825,
    "loss": 0.4375,
    "loss_name": "pdsigma01",
    "targets": {"P": 0.20, "D": 0.30, "sigma": 10.0},
    "sweep": [{"alpha": 0.0, "loss": 1.20, "...": "..."}]
  },
  "warnings": []
}
```

---

## 方法管线与配置

### 三层量规与四环节

量规按三层组织：**题目 -> 评分点 -> 子点**。评分点带满分，子点是覆盖评估的最小单位。

* 环节① `casg.decompose`：生成三层量规，每道题的评分点与子点分解在评估前固定；
* 环节② `casg.evaluate`：逐子点判定覆盖，按 `被覆盖子点数 / 子点总数` 得到覆盖比例，并汇总为
  `full` / `partial` / `missing`；
* 环节③ `casg.scoring.compute_scores`：按幂函数宽大公式计算总分；
* 环节④ `casg.optimize.calibrate_alpha`：在分布目标下连续求解 α\*。

### 计分公式（环节③）

对每个评分点，给定其覆盖比例、宽大指数 α、质量乘子 θ 与保底系数：

| 状态 | 得分 |
|---|---|
| `full` | `max_score × θ_H` |
| `partial` | `max_score × coverage_ratio^α × θ_M` |
| `missing` | `max_score × missing_factor × θ_L` |

整卷总分 = `Σ_q 题目得分 × weight[q]`。默认 θ = (1, 1, 1)，`missing_factor` = 0.05。

```python
from casg import ScoringParams
params = ScoringParams(alpha=0.825, theta=(1.0, 1.0, 1.0), missing_factor=0.05)
```

### 分布目标与损失（环节④）

损失把分布指标与目标的偏差聚合为标量。论文正式式为相对偏差式 `pdsigma01`：

```
L = |P − 0.20| / 0.20 + |D − 0.30| / 0.30 + 0.1 × |σ − 10| / 10
```

内置损失族：`equal`、`pdsigma01`、`prio_P`、`prio_D`、`prio_sigma`。α\* 在 `[0, 2]` 内用有界 Brent 法连续求解。

```python
from casg import DistributionTargets
casg = CASG(client=client, targets=DistributionTargets(P=0.20, D=0.30, sigma=10.0))
result = casg.calibrate(evaluations, questions, human, loss="pdsigma01",
                        alpha_bounds=(0.0, 2.0))
```

自定义损失支持字典或函数两种形式：

```python
loss = {"name": "custom", "terms": [
    {"metric": "P", "target": 0.20, "weight": 1.0, "mode": "relative"},
    {"metric": "sigma", "target": 10.0, "weight": 0.2, "mode": "relative"},
]}
result = casg.calibrate(evaluations, questions, human, loss=loss)

def my_loss(m):                      # m 为指标字典
    return abs(m["P"] - 0.2) / 0.2 + abs(m["mae"] - 5.0) / 5.0
result = casg.calibrate(evaluations, questions, human, loss=my_loss)
```

损失也可外置为 JSON 配置，便于在不改代码的前提下并行比较多组权重。内置配置在 `casg/loss_configs/`，
随包安装，`relative` 与 `absolute` 两套口径分列：

```python
from casg import builtin_config_path, load_loss_config

loss = load_loss_config(builtin_config_path("pdsigma01"))
result = casg.calibrate(evaluations, questions, human, loss=loss)

# 或直接传路径，calibrate 会自动识别 .json 后缀
result = casg.calibrate(evaluations, questions, human,
                        loss="path/to/my_loss.json")
```

配置文件格式与上面的字典形式一致，可另带 `label` 字段用于说明，读取时忽略：

```json
{
  "name": "pdsigma01",
  "label": "相对偏差，sigma 权重 0.1",
  "terms": [
    {"metric": "P", "weight": 1.0, "target": 0.20, "deviation": "relative"},
    {"metric": "D", "weight": 1.0, "target": 0.30, "deviation": "relative"},
    {"metric": "sigma", "weight": 0.1, "target": 10.0, "deviation": "relative"}
  ]
}
```

---

## LLM 配置

### 在线

```python
from casg import OpenAIChatClient

client = OpenAIChatClient(
    model="deepseek-v4-flash",
    api_key="...",                              # 缺省读环境变量 CASG_API_KEY
    base_url="https://api.deepseek.com/v1",
    temperature=0.15,
    max_tokens=4096,
)
```

### 离线与自定义

任何实现 `complete(system, user) -> str` 的对象都可作为客户端注入：

```python
from casg import MockLLMClient
client = MockLLMClient(response='{"keypoints": [...]}')
```

---

## 自定义要点分解与覆盖评估

要点分解可提供参考作答，提升量规质量：

```python
refs = {"Q1": ["满分作答 1", "满分作答 2"]}
questions = casg.decompose(questions, reference_answers=refs)
```

若评分点已由外部确定、只缺子点层，用 `decompose_subpoints` 仅补子点，保留评分点的
`keypoint_id` / `name` / `max_score` / `description` / `reference_answer` 不变：

```python
questions = casg.decompose_subpoints(questions)   # 为每个评分点补上 subpoints
```

提示词模板位于 `casg/prompts.py`，可直接替换其中的 `DECOMPOSE_SYSTEM_PROMPT`、
`SUBSPLIT_SYSTEM_PROMPT` 与 `EVALUATE_SYSTEM_PROMPT`，无需改动流程代码。

---

## 目录结构

```
.
├── pyproject.toml
├── README.md
├── LICENSE
├── casg/
│   ├── schema.py          # 数据契约
│   ├── io.py              # 输入/输出读写与校验
│   ├── llm.py             # LLM 客户端抽象（在线 / Mock）
│   ├── prompts.py         # 提示词模板
│   ├── decompose.py       # 环节① 要点分解
│   ├── evaluate.py        # 环节② 覆盖评估
│   ├── scoring.py         # 环节③ 加权计分
│   ├── metrics.py         # 分布与一致性指标
│   ├── losses.py          # 损失函数与配置加载
│   ├── optimize.py        # 环节④ α* 校准
│   ├── pipeline.py        # 门面与端到端编排
│   ├── cli.py             # 命令行入口
│   └── loss_configs/      # 随包发布的损失配置（JSON）
├── examples/
│   ├── data/              # 示例输入
│   └── run_demo.py        # 离线端到端演示
└── tests/
    └── test_core.py       # 单元测试
```

---

## 测试

```bash
python -m pytest tests/ -q       # 需 pytest
python tests/test_core.py        # 或直接运行
python examples/run_demo.py      # 离线端到端演示
```

---

## 与论文的对应

| 论文环节 | SDK 实现 |
|---|---|
| 要点分解 | `casg.decompose` |
| 要点覆盖评估 | `casg.evaluate` |
| 幂函数宽大与加权总分 | `casg.scoring.compute_scores` |
| 分布目标损失 | `casg.losses` |
| α\* 连续优化 | `casg.optimize.calibrate_alpha` |
| 评估指标 | `casg.metrics.compute_metrics` |

---

## 复现论文数值

论文报告的每一个数值都由本仓库的计算路径产生，计算过程不依赖任何未公开的代码。评分输入为题目、
量规与人工评分基线，按 `questions.json`、`answers.jsonl`、`human_scores.json` 三类文件组织，
由 `casg run` 端到端跑通，或按四个环节逐步执行。

学生作答与由此产生的结果文件不随本仓库分发，原因见论文的 Data availability 声明。研究者如持有
同类数据，可依上述格式组织后直接运行，得到与论文同一口径的指标：分布指标 `P`、`D`、`sigma` 由
`casg.metrics` 计算，一致性指标 `QWK10`、`MAE`、`Pearson r` 以人工评分为参照，`alpha*` 由
`casg.optimize.calibrate_alpha` 在给定损失下求得。

论文使用的主要配置：

| 数据集 | 题目数 | 学生数 | 拟合 `alpha*` |
|---|---|---|---|
| 知识图谱 B2，开发集 | 16 | 37 | 0.8246 |
| 知识图谱 B1，跨班迁移 | 16 | 35 | 0.5846 |
| 食品工程原理 A1，跨专业 | 5 | 39 | 0 |

---

## 许可证

Apache License 2.0，见 `LICENSE`。
