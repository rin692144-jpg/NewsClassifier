# 后端接口约定 · V1

这些是供后续 Flask 集成使用的**建议合同**，不是已经实现的后端。所有示例响应都仅用于说明 JSON 结构。真实接口不得返回演示 fixtures。

## 一、统一约定

默认基础地址：`/api`（在 `static/js/config.js` 中配置）。推荐页面与 API 同源。
响应使用 `application/json; charset=utf-8`，缺失数值使用 `null` 或省略字段，不用 0 伪装缺失。错误返回相应的 HTTP 状态码。
浮点分类指标用 0–1，单位由前端统一显示；所有时间单位 ms，存储/内存单位 MB（后端注明 MB 或 MiB 的测量口径）。正式实验须注明种子、样本规模和配置版本。

固定类别顺序：

```json
["Technology", "Finance", "Sports", "Education", "Entertainment"]
```

前端标签要求采用这五个英文 ID（训练时可使用中文或整数，后端应负责映射）。

## 二、POST /api/predict

请求：

```json
{
  "text": "新闻标题与首句导语",
  "model": "M2b",
  "top_k": 5
}
```

前端为绘制环形图固定请求完整五类概率，再按界面 Top-K 展示。响应格式如下，数值只用于接口示例：

```json
{
  "model": "M2b",
  "probabilities": [
    {"label": "Technology", "probability": 0.70},
    {"label": "Finance", "probability": 0.10},
    {"label": "Sports", "probability": 0.10},
    {"label": "Education", "probability": 0.05},
    {"label": "Entertainment", "probability": 0.05}
  ],
  "latency_ms": 2.1,
  "model_size_mb": 4.0,
  "params": 1047813,
  "runtime": "CPU · PyTorch"
}
```

`probabilities` 必须包含完整且不重复的五类、非负概率、总和约为 1；前端会校验模型 ID、概率范围和归一化。`latency_ms` 应由后端实际计时，并明确是否包含预处理。不要在训练未完成时返回假的分类结果。未部署模型应返回 404/503；非法输入返回 400。后端仍须独立校验空文本、长度和模型白名单。

## 三、GET /api/dataset

顶层对象字段（均可按实际进度逐步提供）：

| 字段 | 类型/结构 |
|---|---|
| total_documents | integer |
| dev_pool | integer |
| duplicate_groups | integer |
| domain_auc | number 0–1，控制版 AUC |
| categories | `[{label: string, count: integer}]`，明确统计范围 |
| length_histogram | `{labels: string[], counts: number[]}` |
| length_stats | `{mean: number, median: number, p95: number}` |
| temporal | `{ratio: number, labels: string[], counts: number[], note: string}` |
| source | `{source_only: number, before: number, after: number}` |
| calibration | 见下方结构 |
| domain_gap | `{ordinary_raw: number, ordinary_controlled: number, era_raw: number, era_controlled: number}` |
| findings | `string[]`，来自实际研究观察 |

定标矩阵按“输入形式 × 每类训练样本数”排列，Easy5、Hard5 各一组 4×3 矩阵；示例空值表示尚未完成：

```json
{
  "calibration": {
    "inputs": ["Title", "Title + Lead", "Title + Head128", "Full Text"],
    "sizes": [50, 100, 250],
    "Easy5": {
      "accuracy": [[null,null,null],[null,null,null],[null,null,null],[null,null,null]],
      "macro_f1": [[null,null,null],[null,null,null],[null,null,null],[null,null,null]]
    },
    "Hard5": {
      "accuracy": [[null,null,null],[null,null,null],[null,null,null],[null,null,null]],
      "macro_f1": [[null,null,null],[null,null,null],[null,null,null],[null,null,null]]
    }
  }
}
```

数组长度和顺序须与 labels / sizes 对齐。历史年代词命中数与现代年代词命中数的比较口径由后端 `temporal.note` 明示；不要将词命中比误写为语料真实年份比例。

## 四、GET /api/comparison

```json
{
  "results": [
    {"id":"M1", "n":250, "accuracy":null, "macro_f1":null, "std":null, "params":null, "runs":null}
  ],
  "curves": {
    "M1": [
      {"epoch":1, "train_loss":null, "val_loss":null, "val_f1":null}
    ]
  },
  "matrices": {},
  "significance": [
    {"pair":"M1 vs M2b","p":null,"delta_f1":null,"note":"待完成配对正确性检验"}
  ],
  "cases": []
}
```

- `results`：M0、M1、M2b、M2c、M3a、M3b、M3c。`std` 表示跨种子的 Macro-F1 标准差；`runs` 为已完成次数。未完成组可省略。`n` 为实际训练样本数，省略时界面显示 V3.0 拟定样本数。
- `curves`：以模型 ID 为键，记录选定、明确注明的种子或聚合口径。
- `matrices`：以模型 ID 为键，5×5 非负整数计数矩阵，行真实类别、列预测类别，顺序遵守固定标签。缺失时省略键，不使用全零矩阵占位。
- `significance`：`p` 是 McNemar 配对正确性检验 p 值，`delta_f1` 是后者减前者的 Macro-F1 差值（0–1 单位）。`note` 说明种子/聚合、检验口径和置信区间等。McNemar p 值不直接证明 Macro-F1 差异显著。
- `cases`：`[{text:string,truth:string,predicted:string,model:string,note:string}]`。选择获准展示的真实案例，包含正确和错误预测。正式测试前不得泄漏测试文本。

## 五、GET /api/deployment

```json
{
  "model": "M2b",
  "params": null,
  "fp32": {
    "accuracy": null, "macro_f1": null, "size_mb": null,
    "avg_ms": null, "p95_ms": null, "memory_mb": null
  },
  "int8": {
    "accuracy": null, "macro_f1": null, "size_mb": null,
    "avg_ms": null, "p95_ms": null, "memory_mb": null
  },
  "latency": {
    "batches": [1,4,8,16,32], "fp32": [], "int8": []
  },
  "resources": {
    "times": [], "fp32_memory": [], "int8_memory": [],
    "fp32_cpu": [], "int8_cpu": []
  },
  "assets": [
    {"item":"checkpoint","file":"model.pt","size":"—","status":"待测"}
  ]
}
```

所有性能指标均来自统一的实测环境；资源采样时间 `times` 单位秒、CPU 占用采用 0–100 的百分数。若量化失败，保留真实 FP32 数据与空 INT8 数据，不虚构量化收益。

## 六、Flask 集成提示

如果你选择保留此 ZIP 中的静态文件布局（HTML 与 `app.py` 同级），可参考以下**仅静态页面路由**。请在现有项目中新增或合并，不要用它覆盖真实训练逻辑。

```python
from pathlib import Path
from flask import Flask, send_from_directory

WEB_DIR = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(WEB_DIR / "static"))

@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")

@app.get("/<page>.html")
def html_page(page):
    if page not in {"index", "classify", "dataset", "comparison", "deployment"}:
        return "", 404
    return send_from_directory(WEB_DIR, f"{page}.html")

# TODO: 实现四个 /api/... 接口，并读取真实实验产物。
# 上面的路由不会执行模型推理。

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
```

正式采用 V3.0 的 Flask `templates/` 布局时，可以把 HTML 文件移入该目录，改用 `render_template`，保持静态资源路径 `/static/`，或通过 `url_for('static', filename=...)` 生成路径。若使用跨域 API，需要在后端配置严格的 CORS 白名单；推荐同源以减少复杂性。
