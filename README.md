# NewsClassifier

面向低资源场景的大语言模型辅助中文新闻短文本分类与轻量化部署研究。
课程《文本分析与挖掘》2026/2027(1) 期末综合实验。

**本仓库只公开代码与实验产物，不公开课程文档。**研究方案（V3.0 定稿）、选题汇报书、
PPT、实验报告与演示视频属于课程提交材料，统一放在本地 `docs/` 目录并被 `.gitignore`
拦截，不进入版本库。

本 README 自带足够的研究设计摘要以便复现；所有实验数字以 `results/` 下的实际产物为准。

## 研究设计摘要（公开版）

| 项目 | 内容 |
| --- | --- |
| 任务 | 中文新闻短文本五分类（科技 / 财经 / 体育 / 教育 / 娱乐） |
| 语料 | THUCNews 历史新闻，受控低资源基准（非当代新闻生产系统） |
| 输入 | 标题 + 清洗后首句导语 |
| 学生模型 | 字级 TextCNN（参数量 ≤ 5000 万，CPU 离线推理） |
| 传统基线 | TF-IDF（词 1-2gram）+ LinearSVC |
| 大模型辅助 | 年代感知数据增强 + 独立真实迁移集的硬伪标签/软标签 |
| 核心对照 | M1 原始 → M2a/M2b_eq/M2b 合成（含探索性等量消融）→ M2c 等量真实 → M3a 教师硬伪标签 → M3b 教师软标签 → M3c 真实标签 Oracle |
| 研究问题 | RQ1 合成数据能否改善低资源短文本分类，与等量真实标注差多少；RQ2 教师软标签相对硬伪标签与真实标签的增益；RQ3 精度—模型体积—CPU 开销的权衡 |

## 当前进度（2026-12-16）

| 阶段 | 状态 |
| --- | --- |
| 数据提取 / 开发样本池 / 隔离清单 | 已完成 |
| 全量 EDA 统计 + 5 张图 | 已完成 |
| 24 格难度定标（TF-IDF + LinearSVC） | 已完成 |
| 捷径特征诊断 | 已完成 |
| 正式数据划分 + SHA-256 隔离证明 | 已完成 |
| 共享词表与 OOV 审计 | 已完成（字级 4,346 项，测试集标题+首句 OOV 0.042%） |
| 字级/词级学生模型预实验 | 已完成（3 种子：字级 86.87%±1.12 ≥ SVM 82.86%，门槛通过） |
| 正式生成（era/normal 各 1,000）/ Domain Gap / 教师选型与迁移标注 | 已完成（12/9，累计 API 支出约 $1.6） |
| 九组实验矩阵 × 5 种子 + 配对检验 | 已完成（重跑逐行零漂移，见 `results/metrics/`） |
| 误差分析 / ONNX+INT8 部署测量（含全测试集精度） | 已完成（INT8 −0.04pp、4.0× 压缩、2.2× 加速） |
| Flask 后端 + 三个核心页 + 完整研究附录（真实数据快照与实时推理） | 已完成（`/api/health` 五面板全 True） |
| 部署候选基准 M3b / D1（ONNX+INT8，全测试集精度） | 已完成（M3b INT8 90.24%、D1 INT8 90.76%，均 0.76 MB；见 `results/deployment/deployment_candidates.json`） |
| D1 全数据部署扩展（M3b + 1,000 额外真实，5 种子） | 已完成（单种子均值 91.02%，5 种子投票 92.56%；无 oracle、无测试集泄漏） |
| 网页演示示例活体校验（真实 `/api/predict` 路径） | 已完成（5 个示例芯片 + 5 条备用，M3b/D1 全部判对，置信度 ≥ 0.97） |
| 最终报告 / PPT / 演示视频 / 自评表 | 进行中（交付物制作，无实验缺口） |

## 部署模型选择与演示示例（2026-12-16）

正式九组矩阵是**冻结的低资源研究结果**，不在测试集上调参。网页"觉得傻"的根因是演示默认模型
原先停在最弱的增强组 M2b，而非任务书主线终点 M3b。本次只在**部署侧**改进，不改动任何正式对照：

| 部署候选 |  checkpoint | 全测试集 INT8 精度 | INT8 体积 | INT8 平均延迟 | 定位 |
| --- | --- | --- | --- | --- | --- |
| M2b | seed42 | 87.32% | 0.76 MB | 0.56 ms | 原 RQ3 基准对象，`deployment.json` 保留它以与第一阶段 PPT 第 11 页一致 |
| **M3b** | seed42 | **90.24%** | 0.76 MB | 0.57 ms | **演示默认**；主线 M1→M2b→M3b 终点，教师软标签 |
| **D1** | seed45 | **90.76%** | 0.76 MB | 0.68 ms | 全数据部署扩展（见下），精度最高的单模型 |

三者架构/词表/参数量（788,741）完全相同，体积与速度一致，差别只在精度。D1 的 5 种子**投票集成
92.56% / 概率平均 92.36%** 作为部署指标记录在 `results/deployment/d1_extension.json`；线上单模型
演示用的是按**验证集**选出的 seed45（不是按测试集挑种子）。

**D1 是什么**：`training/train_deployment_extension.py`，= M3b 配方（250 真实 + 1,000 年代合成 +
1,000 教师软标签迁移）再并入 M2c 的 1,000 条额外真实对照，共 3,250 条。架构、词表、优化器、预算、
早停、冻结 λ 全部与正式组一致；**不读 oracle 真标签、不读测试集**（已断言训练/测试 id 交集为空）。
因为它消耗了额外真实对照集，D1 **不是低资源研究结果**，不能与 M1/M2b 当作同一研究对照比较，仅作部署产物。

**复现**：

```powershell
python -X utf8 -W ignore training\train_deployment_extension.py        # 训练 D1（5 种子，约 16 min）
python -X utf8 -W ignore evaluation\benchmark.py --group M3b           # 导出 ONNX/INT8 + 延迟
python -X utf8 -W ignore evaluation\deploy_accuracy.py --group M3b     # 全测试集精度
python -X utf8 -W ignore evaluation\benchmark.py --group D1
python -X utf8 -W ignore evaluation\deploy_accuracy.py --group D1
```

**现场演示（示例已逐条经真实 `/api/predict` 校验，M3b 与 D1 均判对，置信度 ≥ 0.97）**：
双击 `启动新闻分类系统.bat` → 浏览器自动打开 `http://127.0.0.1:8080/demo.html`
（端口被占用时会自动改用后续端口，以启动窗口显示的地址为准）。

网页只保留三个核心功能：

- **实时分类**：输入一段新闻，或点击示例新闻后点“开始分类”，查看类别和五类概率。
  演示页固定使用 M3b，不放模型选择、Top-K 和三组对比；这些高级操作留在“研究附录”的完整分类页。
- **实验对比**：直接展示大模型辅助训练前后的主线 M1 → M2b → M3b：
  Accuracy 85.47% → 86.42% → 89.06%，Macro-F1 0.855 → 0.864 → 0.891。
- **部署评估**：直接展示 M2b 量化前后的 FP32 → INT8：
  Accuracy 87.36% → 87.32%，模型大小 3.079 MB → 0.761 MB，平均延迟 1.28 ms → 0.56 ms。

后端启用推理时默认进入“真实模型”；若浏览器此前保存过“离线预览”偏好，先点右上角切回
“真实模型”，状态显示 `API · 真实模型` 才是在线模型输出。点击示例新闻只会填入文本，
还需要点“开始分类”。原五个完整页面统一收进“研究附录”，留作答辩备查。

下表前 5 条是演示页的示例芯片；后 5 条可手动输入备用。

| 类别 | 标题 + 首句导语 |
| --- | --- |
| 科技 | 国产数字电视芯片通过技术鉴定 / 科研人员近日完成新一代数字信号处理芯片的测试，新方案有望降低终端设备的功耗并提高运算效率。 |
| 财经 | 央行上调存款准备金率 / 中国人民银行宣布上调金融机构存款准备金率0.5个百分点，预计冻结银行体系资金约1500亿元。 |
| 体育 | 姚明率队客场取胜 / 休斯敦火箭队客场挑战对手，姚明全场砍下28分10个篮板，帮助球队以98比90赢得比赛。 |
| 教育 | 教育部部署招生工作 / 教育部下发通知要求各地规范高校招生秩序，严格招生计划管理，确保录取工作公平公正。 |
| 娱乐 | 周杰伦新专辑销量破百万 / 歌手周杰伦的最新专辑上市以来销量突破百万张，唱片公司举办庆功宴，众多艺人到场祝贺。 |
| 科技 | 国产杀毒软件通过国际认证 / 国内安全厂商研发的新一代反病毒引擎近日通过国际权威机构测评，查杀率与响应速度达到行业领先水平。 |
| 财经 | 沪深股市放量上涨 / 沪深股市今日放量上涨，成交量较前一交易日明显增加，市场分析人士认为当前资金面较为宽松。 |
| 体育 | 国足公布集训名单 / 中国足协公布新一期国家队集训名单，多名联赛表现出色的球员入选，球队将备战世界杯预选赛。 |
| 教育 | 高校公布招生新方案 / 学校近日发布本科招生计划，将调整专业设置并增加实践教学课程，进一步完善人才培养机制。 |
| 娱乐 | 新片亮相电影节 / 青年导演携主演出席电影展映活动，影片将于近期上映，主创团队介绍了拍摄过程。 |

> 输入请用"标题 + 首句导语"的历史新闻文体（模型域）。当代新闻/域外文本仍会被强制归入五类之一，
> 这是 V3.0 明确列为"本次不做"的拒识与当代泛化局限，演示时不要拿这类文本当作正确性承诺。
> 典型错例见 `results/metrics/error_analysis.json`（30 条），供报告"错误案例分析"使用。

## 环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

已在 Windows 11 / Python 3.12.10 / CPU 验证。`requirements.txt` 记录了实测版本。
第一阶段的基础设施与单元测试**不调用任何外部 API**：`llm/client.py` 只有在同时满足
「`.env` 中存在密钥」与「环境变量 `LLM_ALLOW_PAID=1`」时才会构造真实 HTTP 传输，
否则一律回落到确定性的离线 MockTransport。真实连通性探测见
`scripts/check_llm_connection.py`（最多 8 次调用，不产出可引用实验值）。

模型 id 可用免费元数据接口校验：`python -X utf8 scripts/probe_models.py --check qwen3.8-flash qwen3.8-max`。

## 运行时权重与数据

- 运行时模型权重已随仓库提交到 `checkpoints/`：9 个 `.pt` 与 6 个 `.onnx`，合计约 39 MB。
  新克隆可直接用于网页推理、ONNX/INT8 部署和演示校验。
- 训练与评估数据不写入 Git 历史，统一由数据发布附件提供：
  [data-v1](https://github.com/rin692144-jpg/NewsClassifier/releases/tag/data-v1)。
  - `THUCNews.zip`（1.56 GB）：原始语料，放到仓库的 `data/raw/THUCNews.zip`。
  - `NewsClassifier_data_nonraw_v1.zip`（44.6 MiB）：`data/` 下除 `raw/` 外的辅助数据
    （`dev/`、`manifests/`、`processed/`、`augmented/`、`transfer/`、`llm_cache/`），
    解压到仓库根目录即可与现有 `data/` 合并。
  - 两个文件的 SHA-256：
    - `THUCNews.zip`: `8d6aef71c4431ba27c217a00adb2be7a78f8aa44f3c0bcb99d57a9026bcf163c`
    - `NewsClassifier_data_nonraw_v1.zip`: `01a57ee10b22fded0e4d4b3674b75d7958f67bd9ca17b4c4c95aad0d6b53066b`

## 第一阶段复现命令（按顺序）

```powershell
# 1. 建立全量索引 + 开发样本池 + 隔离清单（约 25s，不解压 ZIP）
python -X utf8 scripts\extract_dataset.py

# 2. 全量/抽样 EDA 统计与 5 张图（约 16s）
python -X utf8 -W ignore scripts\explore_dataset.py

# 3. 24 格难度定标矩阵（约 30s）
python -X utf8 -W ignore scripts\task_calibration.py

# 4. 捷径特征诊断（约 30s）
python -X utf8 -W ignore scripts\shortcut_diagnosis.py

# 5. 冻结正式数据划分：250/500/2500/1000/1000 + SHA-256 + 互斥断言（约 24s）
python -X utf8 -W ignore scripts\prepare_dataset.py --dry-run      # 先小样本自检
python -X utf8 -W ignore scripts\prepare_dataset.py --catset easy5

# 6. 共享字符/词词表 + OOV 审计（约 28s，只用训练侧资源）
python -X utf8 -W ignore scripts\build_vocab.py

# 7. 学生模型预实验：3 种子 x {字级, 词级} TextCNN + SVM 参照（约 265s）
python -X utf8 -W ignore scripts\pilot_student_model.py --smoke    # 先烟雾测试
python -X utf8 -W ignore scripts\pilot_student_model.py

# 8. 逐字段落重叠审计（整篇 Jaccard 抓不到模板段落泄漏）
python -X utf8 -W ignore scripts\audit_split_overlap.py

# 9. 年代边界与三级现代词表（由语料自身导出，非手拍）
python -X utf8 -W ignore scripts\build_era_lexicon.py

# 10. 类别线索词表（对数几率显著性，只用有标签训练侧）
python -X utf8 -W ignore scripts\build_category_cues.py

# 11. 推送前隐私/体积自检（公开仓库每次 push 前必须通过）
python -X utf8 scripts\pre_push_check.py

# 12. 自动化测试（115 项通过、1 项按设计跳过）
python -X utf8 -W ignore -m pytest tests -q
```

每一步都会向 `results/logs/run_log.jsonl` 追加记录（命令、耗时、异常），机器绝对路径写入前统一改写为项目相对路径。

第 5-7 步只在开发侧数据上运行，**正式测试集从不参与预实验**：预实验评估集取自 reserve 池，其 id 记录在 `data/manifests/pilot_eval_ids.json`，并被 `prepare_dataset.py` 自动纳入后续划分的排除集合。

## 关键产物

| 文件 | 内容 |
| --- | --- |
| `data/manifests/full_index.csv` | 836,075 篇文档的 sample_id / 类别 / ZIP 读取键 / 字节数 |
| `data/dev/dev_pool.jsonl` | 7,600 篇开发样本（含解析字段与 dev_split） |
| `data/manifests/pilot_ids.json` | 已被探针/预实验使用的 sample_id；**正式测试集必须与其不相交** |
| `data/manifests/extraction_log.json` | 抽取口径、种子、过滤规则、解析说明 |
| `results/eda/dataset_summary.csv` | 全部 EDA 指标（scope / n / seed / 口径） |
| `results/eda/fig01..fig07_*.png` | 类别、长度、年代词、来源指纹、重复、定标、捷径诊断 |
| `results/calibration/task_calibration.csv` | 24 格定标矩阵（含 CI、逐类 F1、词表规模） |
| `results/eda/shortcut_diagnosis.csv` | 7 种特征视图 × 2 类别集合的捷径诊断 |
| `data/manifests/split_v1.json` | 正式划分：规模、抽样口径、逐类去重统计、隔离证明 |
| `data/manifests/sha256sums.txt` | 六个子集的 SHA-256；测试集若被改动可立即检出 |
| `data/manifests/pilot_eval_ids.json` | 预实验评估集 id，后续划分必须排除 |
| `results/eda/vocab_oov_stats.csv` | 字级/词级词表在 5 个子集 × 4 种视图上的 OOV 与长度分布 |
| `results/pilot/pilot_student_model.csv` | 学生模型预实验逐种子结果（参数量、OOV、截断率、最优 epoch） |
| `results/pilot/fig08_pilot_student.png` | 字级 vs 词级 vs SVM 对比、验证曲线、混淆矩阵 |
| `results/augmentation/formal_quality_report.json` | 正式生成质量：采纳/剔除/泄漏排除与原因直方图 |
| `results/teacher/transfer_labeling_report.json` | 迁移集 1,000 条教师标注：熵、one-hot 占比、自一致性、成本 |
| `results/metrics/experiments.csv` + `summary.json` + `runs.jsonl` | 九组 × 5 种子的正式结果、配对检验、逐 epoch 训练历史 |
| `results/metrics/error_analysis.json` | 逐类误差、成对混淆与 30 个典型错例 |
| `results/deployment/deployment.json` | FP32/ONNX/INT8 体积、延迟、吞吐与全测试集精度 |

## 数据与隔离约定（V3.0 s3）

- 原始 ZIP 只读；所有解析在内存中完成，不落盘解压。
- `__MACOSX/`、`._*`（macOS AppleDouble）、非 `.txt`、目录均被过滤。
- ZIP 条目未置 UTF-8 标志时按 `cp437 -> utf-8` 还原中文目录名。
- 开发侧切分顺序为**带种子的随机排列**；THUCNews 文件编号近似爬取时间序，
  按 sample_id 字典序切分会退化为时间切分（已修复并在日志中记录）。
- 文本清洗：NFKC 归一 + 署名行剔除 + 首行来源/日期/记者子句剥离；
  **标题不做清洗**，标题中的来源标记只统计不删除。
- 正式测试集抽样时必须排除 `pilot_ids.json` 中的全部 id。

## 公开仓库与隐私约定

本仓库为**公开**仓库，遵循以下硬性规则（由 `scripts/pre_push_check.py` 强制校验）：

| 类别 | 处理 |
| --- | --- |
| API Key / `.env` | 永不提交；只提交 `.env.example`（值为空） |
| 姓名 / 学号 / 班级 | 代码与产物中不出现；含这些字样的文件名被 `.gitignore` 拦截 |
| `docs/` 整个目录 | 忽略——研究方案文档、汇报书、PPT、报告、视频、自评表均不公开 |
| `*.docx` / `*.pptx` | 由用户级 `core.excludesfile` 全局忽略 |
| THUCNews ZIP（1.5 GB）与解压文本 | 忽略；索引与统计可由脚本从 ZIP 重建 |
| `full_index.csv`(76 MB) / `dev_pool.jsonl`(66 MB) / `probe_archive/` | 忽略；均为可再生产物，且接近 GitHub 100 MB 单文件上限 |
| `checkpoints/*.pt`、`checkpoints/*.onnx` | 运行时模型权重，随仓库提交（约 39 MB）；其余权重格式继续忽略 |
| 运行日志中的机器绝对路径 | `utils/runlog.py` 写入前统一改写为项目相对路径 |

提交产物保留**可复现的统计结果**（CSV/JSON/PNG）、运行时模型权重与源码；原始语料和训练数据
通过数据 Release 附件单独提供，不写入 Git 历史。

> 注意：本机的 `~/.gitignore_global` 含一条 `.gitignore` 规则，会连带忽略仓库自身的
> `.gitignore` 文件。因此本仓库的 `.gitignore` 是用 `git add -f .gitignore` 强制纳入版本
> 控制的；在新机器上克隆后无需额外处理，但若要新增忽略规则请编辑仓库内的 `.gitignore`。

## 网络与推送

本仓库的 git 远端为 `https://github.com/rin692144-jpg/NewsClassifier`。
推送失败（`Failed to connect to github.com:443`）通常是本机代理状态与 git 配置不匹配：

```powershell
# 情况 A：本机代理在跑，但 git 连不上 -> 走代理
git config --local http.proxy  http://127.0.0.1:7890
git config --local https.proxy http://127.0.0.1:7890

# 情况 B：代理已关闭，仍报连接失败 -> 取消代理直连
git config --local --unset http.proxy
git config --local --unset https.proxy
```

判断方法：`Test-NetConnection 127.0.0.1 -Port 7890 -InformationLevel Quiet`。
两种情况都出现过，因此 README 记录在此；当前配置为**直连**。

## 表示层与数据完整性约定

- **TF-IDF 表示只能经 `utils/tfidf.py` 构造。**`TfidfVectorizer(analyzer=<callable>)`
  会静默忽略 `ngram_range`（只发一条 UserWarning）并退化为 unigram；若 callable 返回
  字符串，特征会进一步退化成逐字符。`make_vectorizer()` 固定使用
  `analyzer="word", token_pattern=r"\S+"`，并由 `assert_ngrams_active()` 在运行时校验
  词表确实含 2-gram；`tests/test_tfidf_ngrams.py` 含"错误写法必须被抓到"的回归用例。
- **切分顺序必须是带种子的随机排列。**THUCNews 文件编号近似爬取（时间）顺序，按
  sample_id 字典序切分会退化为时间切分，实测把全文基线从 93.87% 压低到 76.87%。
- **整篇相似度去重不足以防止泄漏。**模板公告之间整体 Jaccard 约 0.6 即可双双通过，
  却共享 60–80 字符原文。`utils/overlap.py` 以定长窗口哈希直接度量"两篇至少共享 N 个
  连续字符"，`prepare_dataset.py` 据此从**非测试侧**剔除并从 reserve 补齐，
  `audit_split_overlap.py` 复核残留为 0；线上提示词守卫与离线审计共用同一实现。
- **迁移集文本文件不含任何标签字段**，真值仅存于 `data/transfer/transfer_labels.json`，
  只允许实验 M3c 读取；`tests/test_data_isolation.py` 以 AST 检查各脚本不得引用该文件。
- **截断响应不得入缓存。**`finish_reason == "length"` 的响应一律跳过缓存，
  否则每次重试都会重放同一个坏 JSON，故障被永久化。

## 目录结构

```
configs/          base.yaml：路径、种子、类别、采样与定标参数的唯一来源
scripts/          数据与 LLM 管线（提取 / EDA / 定标 / 捷径诊断 / 生成 / 教师标注 / 推送自检）
llm/              LLM 客户端（缓存/重试/限流/计费/测试集隔离双闸）与提示词
models/  training/  字级/词级 TextCNN 与训练循环、蒸馏损失、实验矩阵
evaluation/        指标与配对检验、产物→API 载荷、部署基准与全量精度
web/               Flask 后端 + 原生前端（离线快照与实时推理）
utils/            配置加载、运行日志、文本清洗、绘图字体
data/{raw,dev,manifests,processed,augmented,transfer}   全部忽略，可重建
results/{eda,calibration,metrics,deployment,logs}       实际产物，入库
```

目录按阶段创建，不预建空壳；第一至四阶段产物均已入库，剩余工作仅为交付物制作（报告 / 视频 / 自评表）。
