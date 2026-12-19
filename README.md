# 基于 BERT 的校园后勤智能报修系统

> 自然语言处理课程设计复刻项目：输入一句报修描述，系统用 BERT 多任务模型自动识别 **报修地点、故障设施、报修分类和紧急程度**，经人工确认后生成工单并持久化，同时提供最近报修记录与统计概览。

![界面截图](docs/screenshot-submitted.png)

## 功能特性

- **智能提取**：`POST /api/extract`，一次推理同时完成 3 个任务
  - 命名实体识别（NER）：`B-LOC / I-LOC` 提取报修地点，`B-FAC / I-FAC` 提取故障设施（5 标签 BIO 体系）
  - 报修分类：水管维修、电力维修、木工维修、电梯维修、暖通维修、网络维修、保洁卫生、其他报修（8 类，返回全部类别置信度与 Top3）
  - 紧急程度：紧急 / 普通 / 不急（3 级，返回各类别置信度）
- **人工修正与提交**：地点、设施、分类、紧急程度均可修改，可补充报修人/联系方式；提交后生成 8 位唯一工单号，状态为“待处理”，持久化到 `data/tickets.json`
- **最近工单查询**：展示最近 20 条报修记录（地点、分类·设施、紧急程度、时间、状态），支持手动刷新
- **统计概览**：总报修数 + 报修分类分布柱状图 + 紧急程度分布柱状图
- **前端交互**：原生 HTML5 + CSS3 + ES6 JavaScript，深色双栏布局、响应式（≤768px 自动变为单栏），支持“快速示例”、Ctrl+Enter 提取、置信度展示、输入长度 128 字限制、轻提示（toast）
- **工程化**：FastAPI 参数校验、线程安全的 JSON 工单存储、模型懒加载/预热、完整 pytest 单元与接口测试（41 项）

## 技术栈

| 层次 | 技术 |
| --- | --- |
| 前端 | HTML5 + CSS3 + 原生 JavaScript（Fetch API），无前端构建步骤 |
| 后端 | Python 3.13 + FastAPI 0.168 + Uvicorn 0.58 + Pydantic 2 |
| 模型 | PyTorch 2.7.1 + HuggingFace Transformers 4.57.3，共享编码器 `bert-base-chinese` + NER/分类/紧急程度三任务头 |
| 数据 | 484 条模板化合成数据，JSON/JSONL 格式，BIO 字符级标注 |
| 存储 | 本地 JSON 文件（工单、统计） |
| 测试 | pytest 9.2 + httpx/TestClient |

系统数据流：前端输入文本 → `POST /api/extract` → BERT 多任务推理 → 返回结构化字段与置信度 → 用户修正 → `POST /api/submit` → 工单写入 `data/tickets.json` → 右侧记录与统计刷新。

## 项目结构

```text
campus-repair-bert/
├── src/
│   ├── app.py              # FastAPI 接口与工单存储
│   ├── config.py           # 路径、标签、超参数、默认配置
│   ├── data_generator.py   # 484 条报修数据生成、划分与统计
│   ├── knowledge_base.py   # 76 栋建筑、58 种设施、76 个模板
│   ├── dataset.py          # RepairDataset、BIO 对齐、collate
│   ├── model.py            # CampusRepairModel（共享编码器 + 三任务头）
│   ├── train.py            # 训练、早停/最优保存、评估
│   ├── metrics.py          # NER token/macro-F1、分类指标
│   └── inference.py        # 模型推理、BIO 解码、字段置信度
├── web/frontend/           # index.html / style.css / app.js
├── tests/                  # 41 项单元与接口测试
├── data/                   # train/val/test.json(l)、数据统计
├── reports/                # 训练指标、测试指标、测试集预测明细
├── models/repair-bert/     # 训练产物（model.pt 通过 Release 分发）
├── scripts/download_model.py  # 从 GitHub Release 下载 model.pt
├── download_base.py        # 下载 bert-base-chinese 基础模型
├── docs/                   # 界面截图
├── requirements.txt
├── pytest.ini
└── README.md
```

## 实验环境

### 本机实测环境（按本机配置）

| 项目 | 配置 |
| --- | --- |
| 操作系统 | Windows 11 (10.0.26300) |
| CPU | Intel Core i7-13650HX |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8 GB，本次使用 CPU 训练） |
| Python | 3.13.5 |
| 虚拟环境 | `.venv`（`.venv/Scripts/python.exe`） |
| 深度学习框架 | torch 2.7.1+cpu，transformers 4.57.3，huggingface-hub 0.36.0，tokenizers 0.22.1 |
| Web 框架 | fastapi 0.168.3，uvicorn 0.58.0，pydantic 2.12.5 |
| 其他依赖 | httpx 0.28.1，python-multipart 0.0.37，pytest 9.2.0，numpy 2.3.2，scikit-learn 1.7.2 |

> 原参考报告的环境是 Linux + WSL2 + RTX 4090 + Python 3.12；本项目按“实验环境配置就按照这台电脑来”的要求，重新配置为本机 Windows + Python 3.13 + torch CPU 环境。整个 8 轮训练在本机 CPU 上约 4 分钟完成。
> 若有 NVIDIA GPU 且想使用 CUDA：安装对应 CUDA 版 PyTorch（如 `pip install torch --index-url https://download.pytorch.org/whl/cu128`），训练时加 `--device cuda` 即可，代码会自动选择设备。

### 从零配置

```powershell
# 1. 创建并激活虚拟环境（Windows PowerShell）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 安装依赖（国内网络可加 -i https://pypi.tuna.tsinghua.edu.cn/simple）
pip install -r requirements.txt

# 3. 运行测试（可选，确认环境正常）
python -m pytest
```

## 快速开始

```powershell
# 1. 克隆仓库
git clone https://github.com/InfiniteX117/campus-repair-bert.git
cd campus-repair-bert
```

### 获取模型（二选一）

**方式 A：直接下载已训练好的 `model.pt`（推荐，仓库不提交 392 MB 权重）**

```powershell
python scripts/download_model.py
```

脚本会从 GitHub Release `v1.0.0` 下载 `model.pt` 到 `models/repair-bert/model.pt`；`config.json`、分词器、`model_meta.json` 已随仓库提交。Release 地址：`https://github.com/InfiniteX117/campus-repair-bert/releases`。

**方式 B：本地重新训练**

```powershell
# 下载 bert-base-chinese 到 models/base/bert-base-chinese（默认走 hf-mirror.com）
python download_base.py

# 若需要重新生成数据（仓库已提交 data/，可跳过）
python -m src.data_generator

# 全量训练（CPU 约 4 分钟；GPU 加 --device cuda）
python -m src.train --device cpu
```

训练完成后指标写入 `reports/train_metrics.json`、`reports/test_metrics.json`、`reports/test_predictions.json`，模型写入 `models/repair-bert/`。

### 启动服务

```powershell
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

打开浏览器访问：<http://127.0.0.1:8000> 。接口文档（Swagger UI）：<http://127.0.0.1:8000/docs> 。

健康检查：

```powershell
curl http://127.0.0.1:8000/api/health
# {"status":"ok","model_loaded":true,"model_error":null}
```

> 若 `model_loaded=false`，通常是 `models/repair-bert/model.pt` 尚未下载/训练；请先完成上面的“获取模型”。服务仍可启动，提交工单与查询接口可用，但 `/api/extract` 返回 503。

## 界面演示

| 智能识别（`6号宿舍134室的空调坏了`） | 提交成功与工单结果 |
| --- | --- |
| ![识别结果](docs/screenshot-recognize.png) | ![提交成功](docs/screenshot-submitted.png) |

## API 说明

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查：`status`、`model_loaded`、`model_error` |
| GET | `/api/examples` | 快速示例文本列表 |
| POST | `/api/extract` | 智能提取地点、设施、分类、紧急程度及置信度；`{"text": "..."}`，1–128 字 |
| POST | `/api/submit` | 提交工单，返回工单对象与 `message` |
| GET | `/api/tickets?limit=20` | 最近工单，按时间倒序，`limit` 1–100 |
| GET | `/api/stats` | 统计数据：`total`、`by_category`、`by_severity` |

### `POST /api/extract`

请求：

```json
{ "text": "6号宿舍134室的空调坏了" }
```

响应（节选）：

```json
{
  "text": "6号宿舍134室的空调坏了",
  "location": "6号宿舍134室",
  "facility": "空调",
  "location_confidence": 0.9933,
  "facility_confidence": 0.9637,
  "category": "暖通维修",
  "category_key": "hvac",
  "category_confidence": 0.6295,
  "category_top3": [
    {"key": "hvac", "label": "暖通维修", "confidence": 0.6295},
    {"key": "carpentry", "label": "木工维修", "confidence": 0.1013},
    {"key": "plumbing", "label": "水管维修", "confidence": 0.0797}
  ],
  "severity": "普通",
  "severity_key": "normal",
  "severity_confidence": 0.8859,
  "severity_top3": [
    {"key": "normal", "label": "普通", "confidence": 0.8859},
    {"key": "low", "label": "不急", "confidence": 0.0633},
    {"key": "urgent", "label": "紧急", "confidence": 0.0508}
  ],
  "all_categories": [],
  "all_severities": [],
  "entities": [
    {"type": "LOC", "text": "6号宿舍134室", "start": 0, "end": 8, "confidence": 0.9933},
    {"type": "FAC", "text": "空调", "start": 9, "end": 11, "confidence": 0.9637}
  ]
}
```

> 上例置信度为本机实测值；为节省篇幅，`all_categories` / `all_severities` 在示例中留空，实际接口返回全部类别的置信度列表。

### `POST /api/submit`

请求：

```json
{
  "text": "6号宿舍134室的空调坏了",
  "location": "6号宿舍134室",
  "facility": "空调",
  "category": "暖通维修",
  "severity": "普通",
  "reporter": "张同学",
  "phone": "13800000000"
}
```

响应：

```json
{
  "id": "ec183458",
  "text": "6号宿舍134室的空调坏了",
  "location": "6号宿舍134室",
  "facility": "空调",
  "category": "暖通维修",
  "severity": "普通",
  "reporter": "张同学",
  "phone": "13800000000",
  "status": "pending",
  "created_at": "2026-12-19 13:32:15",
  "message": "报修提交成功！"
}
```

`/api/tickets?limit=20` 返回工单数组（最新在前）；`/api/stats` 返回：

```json
{
  "total": 1,
  "by_category": {"水管维修": 0, "电力维修": 0, "木工维修": 0, "暖通维修": 1, "网络维修": 0, "保洁卫生": 0, "电梯维修": 0, "其他报修": 0},
  "by_severity": {"紧急": 0, "普通": 1, "不急": 0}
}
```

## 数据集

数据由 `src/data_generator.py` 按固定随机种子（默认 42）生成，共 **484 条**，按分层随机划分为 **387 / 48 / 49**（训练/验证/测试），以 JSON 和 JSONL 两种格式保存。

| 分类 | 总数 |
| --- | ---: |
| 水管维修（plumbing） | 98 |
| 电力维修（electrical） | 115 |
| 木工维修（carpentry） | 89 |
| 电梯维修（elevator） | 37 |
| 暖通维修（hvac） | 62 |
| 网络维修（network） | 51 |
| 保洁卫生（cleaning） | 32 |
| 其他报修（other） | 0 |

- 紧急程度分布：普通 247、不急 100、紧急 137
- 知识库：76 栋建筑（宿舍楼、教学楼、食堂、图书馆、实验室、行政楼、体育场馆 7 组）、58 种设施（8 组）、76 个报修模板
- 标注格式：`tokens` 为逐字符列表，`bio` 为对应的 5 类 BIO 标签；每条样本带 `category`、`severity`、`id`
- “其他报修”在原始报告的数据统计中就是 0 条，本项目保留该类别（模型输出仍包含该类别）但不生成该类别训练样本，因此模型无法学到该类，实际使用中可在页面上手动切换为“其他报修”

## 模型与训练

**架构**（`src/model.py`）：共享编码器 `bert-base-chinese` → 三任务并行头

- NER 头：编码器逐 token 输出 → 256 维全连接 + GELU + Dropout(0.3) → 5 类 BIO 分类
- 报修分类头：`pooler_output` → 256 维全连接 + GELU + Dropout(0.3) → 8 类
- 紧急程度头：`pooler_output` → 256 维全连接 + GELU + Dropout(0.3) → 3 类
- 总损失：`1.0 × NER 交叉熵 + 0.5 × 分类交叉熵 + 0.5 × 紧急程度交叉熵`

**超参数**（`src/config.py` 中 `DEFAULT_TRAIN_CONFIG`，与参考报告一致）：

| 参数 | 取值 |
| --- | --- |
| 预训练模型 | bert-base-chinese |
| 最大长度 max_len | 128 |
| batch_size | 8 |
| epochs | 8 |
| learning_rate | 2e-5 |
| 优化器 | AdamW，weight_decay=0.01 |
| 学习率调度 | 线性 warmup（10%）+ 线性衰减 |
| 损失权重 | NER 1.0 / 分类 0.5 / 紧急程度 0.5 |
| Dropout | 0.3 |
| 分类层隐藏维度 | 256 |
| 随机种子 | 42 |
| 模型选择 | 验证集三个任务 macro-F1 的均值最高者 |

**本机实测结果**（测试集 49 条，`reports/test_metrics.json`）：

| 任务 | 指标 | 本机结果 | 参考报告 |
| --- | --- | ---: | ---: |
| NER | token 准确率 / macro-F1 | **100.00% / 100.00%** | 97.64% / 78.24% |
| 报修分类 | 准确率 / macro-F1 | **95.92% / 82.37%** | 100% / 100% |
| 紧急程度 | 准确率 / macro-F1 | **100.00% / 100.00%** | 97.96% / 98.40% |
| 字段级 | 地点 / 设施 / 分类 / 紧急程度 / 全对 | **100% / 100% / 95.92% / 100% / 95.92%** | — |

说明：

- 第 8 轮验证集最优（NER 1.0 / 分类 0.9583 / 紧急程度 1.0），最佳模型已保存。
- 测试集仅 2 条分类错误，均为“电梯指示灯有点暗”类模板描述：数据生成器把“电梯”标为设施且其分类为“电梯维修”，但文本中包含“灯”字，模型判为“电力维修”，属于模板措辞歧义；其余 47 条全对。
- 由于“其他报修”在测试集中支持数为 0，标准 macro-F1 计算中该类 F1 记为 0，所以分类 macro-F1 为 82.37%，而实际有样本的 7 个类别 macro-F1 约 94.1%。这与参考报告声称分类 100% 的统计口径不完全一致，本项目按标准口径如实记录。
- 结果与参考报告存在差异，原因是本项目的合成数据由自己的数据生成器按报告口径重建（原实验代码/数据未提供），且随机种子、划分与运行环境不同；功能与接口与报告一致。

## 运行测试

```powershell
python -m pytest -q
# 41 passed
```

测试覆盖：数据生成与分层划分一致性、模型前向与损失、指标计算、BIO 解码与推理字段、FastAPI 各接口（提取、提交、列表、统计、参数校验、持久化）等。

## 已知限制

- 训练数据为模板化合成语料，真实用户的口语化/多故障描述可能识别不准确；可在真实语料上继续微调。
- “其他报修”类别没有训练样本，模型无法预测该类，需要人工在页面上修改分类。
- 个别模板存在“设施=电梯、文本含指示灯的灯”这类措辞歧义，导致测试集中 2 条样本误判为“电力维修”。
- 模型权重 `model.pt`（约 392 MB）超过 GitHub 普通文件限制，因此不提交到 Git 仓库，放在 GitHub Release；仓库保留模型配置、分词器和 `model_meta.json`。
- 本项目为课程设计单机演示系统，没有登录认证、权限控制、并发数据库等生产特性；工单以 JSON 文件本地持久化。

## 参考

- 原始课程设计文档：《基于BERT的校园后勤智能报修系统》（本仓库为其功能复刻实现）
- HuggingFace `bert-base-chinese`：<https://huggingface.co/bert-base-chinese>
- 国内镜像：<https://hf-mirror.com>
