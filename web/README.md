# NewsClassifier · Web 界面

当前界面由本地 Flask 服务提供，已接入训练好的 TextCNN 和实验结果。浏览器不直接加载模型权重；实时分类通过 `/api/predict` 调用本地后端。

## 启动

普通使用推荐在仓库根目录双击 `启动新闻分类系统.bat`。它会检查依赖、启用本地推理、选择空闲端口，并自动打开 `/demo.html`。

开发时也可以手动启动（PowerShell，仓库根目录）：

```powershell
$env:NC_ENABLE_INFERENCE = "1"
python -X utf8 web/app.py --port 8080
```

不设置 `NC_ENABLE_INFERENCE=1` 时，`/api/predict` 会返回不可用，不会返回模拟结果。

## 页面

| 页面 | 用途 |
|---|---|
| `demo.html` | **演示入口**：输入、示例新闻、开始分类、结果、三组模型对比；模型和 Top-K 收在“高级设置” |
| `index.html` | 研究概览：研究问题、任务设定、九组实验和当前模块就绪状态 |
| `classify.html` | 完整分类页：保留指标卡、模型选择、Top-K、概率图、对比和说明 |
| `dataset.html` | 数据诊断：语料分布、长度、来源指纹、任务难度与数据隔离 |
| `comparison.html` | 实验对比：整体指标、训练曲线、混淆矩阵、显著性检验和案例 |
| `deployment.html` | 部署评估：FP32 / INT8 精度、体积、延迟和资源占用 |

原五个研究看板仍从侧栏“开始演示”下方的导航进入，适合答辩问答，不建议在短演示中逐页走完。

## 运行模式

- **真实模型**：当 `/api/health` 返回 `predict_ready: true` 且浏览器没有保存过模式偏好时，演示页和分类页默认进入此模式。分类调用本机 TextCNN，接口失败时显示错误，不回退为规则结果。
- **离线预览**：使用 `static/js/demo-data.js` 的本地快照。分类按钮按关键词规则估算，不运行模型；不显示虚假的实测延迟或模型大小。其余看板显示已记录的实验数据快照。
- 模式偏好保存在浏览器 `localStorage`。如果此前选择过“离线预览”，演示前请点右上角切回“真实模型”，确认状态为 `API · 真实模型`。

CSV 导出的 `data_mode` 仍标记为 `demo` 或 `live`，避免混淆。

## 文件结构

```text
web/
├── app.py                    # Flask 页面与 JSON API
├── inference.py              # 本地 TextCNN 推理
├── templates/                # 各页面外壳
├── static/css/style.css      # 共享样式与演示页样式
├── static/js/config.js       # API 基础地址
├── static/js/demo-data.js    # 实验结果快照与离线示例
└── static/js/app.js          # 页面渲染、交互、图表和模式切换
```

## 边界

- 实时推理只需要仓库中的 `checkpoints/`；完整研究看板还使用数据清单和辅助数据，可从 GitHub Release `data-v1` 获取辅助数据包，解压到仓库根目录。原始 `THUCNews.zip` 只在重新训练或重建语料时需要。
- 模型只做五类新闻分类，不含拒识；演示应使用历史新闻文体，不能把任意当代文本当作正确性承诺。
- 前端不保存 API Key，也不依赖外部 CDN、字体、在线图片或大模型接口。
