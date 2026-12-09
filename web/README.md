# NewsClassifier · Research Studio

> 前端原型 v1.0 | 对应 NewsClassifier V3.0 研究方案
>
> **当前是可交互的纯前端，不是已经训练并部署的新闻分类模型。所有演示模式数值、概率、图表和案例均为占位示例，不能写入实验报告作为实测结果。**

## 1. 项目说明

本原型面向低资源中文新闻短文本分类研究，采用统一的蓝紫色科研仪表盘风格：固定侧栏、浅色卡片、渐变指标卡、交互图表与自适应布局。导航包含实时分类、数据诊断、实验对比、部署评估四页。保留 V3.0 的五类新闻和七组正式实验编号，推理后端计划使用本地 TextCNN。

本版本特意不依赖任何外部 CDN、字体库、框架、在线图片或大模型接口。图表使用原生 SVG / CSS，后续可根据 V3.0 需要替换为本地 ECharts。前端代码不读取训练集、测试集或模型权重，不包含 API Key，不负责训练、量化和真实推理。

## 2. 如何运行

### 方式 A：直接打开

1. 将 ZIP **完整解压**（不要在压缩软件内直接打开 HTML）。
2. 双击 `index.html`，建议使用 Chrome 或 Edge。
3. 通过左侧导航访问四个页面。默认是演示模式。

### 方式 B：本地 HTTP 预览（推荐）

在 Windows PowerShell 或 VS Code 终端中，进入解压后的 `NewsClassifier_frontend` 目录：

```powershell
python -m http.server 8000 --bind 127.0.0.1
```

打开浏览器，访问：

```text
http://127.0.0.1:8000/index.html
```

按 Ctrl+C 停止服务。此服务仅提供静态文件；它不是 Flask 推理后端。若 8000 端口被占用，可改成 8001。无需 pip 安装任何依赖即可预览。

## 3. 功能说明

| 页面 | 功能 |
|---|---|
| 实时新闻分类 | 新闻输入、500 字符限制及计数、五类模拟示例、TextCNN 实验模型选择、Top-1/3/5、概率条形图和环形图、推理详情、M1/M2b/M3b 同文本对比、清空 |
| 数据探索与诊断 | 全量文档数、开发样本池、近重复组、类别分布、文本长度分布、年代信号、来源指纹、24 格任务难度定标（Easy5 / Hard5、Accuracy / Macro-F1 切换）、Domain Gap AUC、CSV 导出 |
| 实验结果对比 | 七组实验汇总、性能对比、排序、模型训练曲线切换、混淆矩阵（计数或行比例）、配对检验与典型正确/错误案例、CSV 导出 |
| 轻量化部署评估 | FP32 与 INT8 指标对照、延迟折线/柱状切换、资源占用、部署流程、资产和运行环境表、CSV 导出 |

五类新闻：科技（Technology）、财经（Finance）、体育（Sports）、教育（Education）、娱乐（Entertainment）。

实验编号严格沿用 V3.0：

- M0：TF-IDF + LinearSVC。
- M1：原始真实数据的 TextCNN 基线。
- M2b：年代感知合成增强。
- M2c：等量额外真实数据对照。
- M3a：教师硬伪标签。
- M3b：教师软标签。
- M3c：迁移集真实标签参考（Oracle，不是理论上限）。

分类页默认支持六个 TextCNN 组。M0 只在对比页展示；LinearSVC 的 decision score 不等于概率，除非后端另行实现且说明概率校准。

## 4. 文件结构

```text
NewsClassifier_frontend/
├── index.html                  # 默认入口（实时分类）
├── classify.html               # 实时分类
├── dataset.html                # 数据诊断
├── comparison.html             # 实验对比
├── deployment.html             # 部署评估
├── README.md                   # 本说明
├── API_CONTRACT.md             # 后端接口规范及字段示例
├── TEST_NOTES.md               # 已验证内容和环境限制
└── static/
    ├── css/
    │   └── style.css           # 所有页面的共享设计系统
    └── js/
        ├── config.js           # API 基础地址
        ├── demo-data.js        # 独立的演示数据
        └── app.js              # 页面渲染、图表、交互和请求适配
```

## 5. 演示数据与真实数据隔离

右上角提供两种模式：

- **演示模式**（默认）：使用 `demo-data.js` 中的独立示例数据。分类按钮是确定性的关键词与散列规则模拟，不加载任何神经网络；延迟、权重大小等数值不是计时结果。部分示例数字借用了此前讨论中的数量级以展示合理布局，但仍统一标记为演示，不构成经过审计的实测记录。
- **真实接口**：读取本地 API。不会自动回退为演示结果；接口未连接或请求失败时，显示待测及错误信息。固定类别映射、计划样本数等研究设计信息可继续显示。

真实接口模式下的预测请求需要通过 HTTP 服务打开网页。模式偏好尽量保存在浏览器 localStorage；不同 `file://` 页面之间的持久化行为取决于浏览器，推荐用本地 HTTP 预览。

CSV 导出文件名和 `data_mode` 字段都会标记 demo 或 live，防止将演示 CSV 误作实验产物。

## 6. 后续如何对接实验代码

推荐先把这个目录作为 `web_preview/` 保存到现有 GitHub 工程，确认视觉设计后再合并到 V3.0 的 `web/`。如果仓库已经存在 `web/`，不要直接覆盖，先备份并合并。

1. 在 `web/app.py` 中创建 Flask 服务，按原目录部署 HTML 与 `static/` 文件。
2. 将 `static/js/config.js` 的 `NC_API_BASE` 设置为后端路径（默认 `/api`，推荐同源）。
3. 实现 `/api/predict`、`/api/dataset`、`/api/comparison`、`/api/deployment`。
4. 后端读取真实的模型权重、词表、类别映射和 EDA/评估产物，按 `API_CONTRACT.md` 转换为 JSON。
5. 切换到真实接口模式，检查输入清洗、类别顺序、概率归一化、延迟口径、真实数据来源及缺失指标。
6. 正式演示或录制视频时使用真实接口模式，不能将演示数据当作结果。若尚未完成实验，保持“待测”。

不需要上传 `.env`、原始数据或 API Key 到前端。前端的 JS 会直接被浏览器读取，任何密钥都不应写入其中。

## 7. 设计与维护

- 修改主题色：`static/css/style.css` 的 `:root`。
- 修改页面布局：`static/js/app.js` 的 `renderClassify()`、`renderDataset()`、`renderComparison()`、`renderDeployment()`。
- 修改演示值：`static/js/demo-data.js`（只影响演示模式）。
- 修改后端地址：`static/js/config.js`。
- 新增指标时尽量先修改后端 JSON，再扩展页面映射；不要把实验数值硬编码到 HTML。
- 图表标题、坐标轴、指标采用英语，页面导航和操作提示采用中文。
- 界面不依赖网络资源；支持桌面端和窄屏自适应。

## 8. 当前版本边界

本原型未包含 Flask 后端、真实模型权重、正式测试结果、ONNX 导出/量化、ECharts 第三方库，也未连接用户的 GitHub 仓库。接口规范为本次前端设计提出的约定，待实际训练代码及产物确定后可能需要适配。

测试情况见 `TEST_NOTES.md`。
