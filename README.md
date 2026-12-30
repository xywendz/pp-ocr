# PP-OCR 图文识别 API

基于 PP-DocLayout-M 与 PP-OCRv6 Medium 的本地 HTTP 服务，提供：

- 文档方向矫正：识别前自动判断旋转角度并矫正，结果坐标仍映射回原图
- 文字识别：输出文字、置信度、文本框和多边形坐标
- 图片/图形区域检测：输出图片、图表等区域坐标
- 区域坐标嵌入：将图片区域信息关联到识别文字
- 阅读顺序整理：按行聚类后从左到右排序，同一视觉行的多个 OCR 片段合并为一条文本，适配旋转矫正后的图片
- 文本排版清洗：去掉识别文本和排版结果中的多余换行、连续空格与空白字符，保留标点后的原文换行与英文单词间距
- Web 页面：上传图片、查看叠加框、文字表格、区域表格、排版文本和原始 JSON
- 实时流式接口：手机端只传清晰关键帧，WebSocket 全内存收发、允许丢帧、只处理最新帧（演示页 `/stream`）

运行时推理统一使用 ONNX Runtime，不依赖 PaddlePaddle。

## 目录结构

```text
app/                 FastAPI 应用与 Web 页面
scripts/             模型下载脚本
models/              本地模型目录（首次准备后生成）
requirements.txt     运行时依赖
requirements-build.txt 模型准备依赖（与运行时一致）
```

## 环境要求

- 支持 Python 3.10 和 3.14；当前项目已在 Python 3.14 下验证
- 不需要 PaddlePaddle / paddle2onnx，也不需要做模型转换
- 推荐 8 GB 以上内存
- CPU 可运行；如有 ONNX Runtime GPU 环境，可配置 `ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`

所有 Python 依赖下载默认使用清华镜像：

```bash
-i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 安装

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

## 准备模型

四个模型都直接从 ModelScope 下载现成 ONNX，不需要 PaddlePaddle，也不需要本地转换。

其中 PP-DocLayout-M ONNX 来自 ModelScope 的 `hzkitty/KittyDoc` 模型仓。已验证其输入输出与本项目一致：

- 输入：`image`、`scale_factor`
- 输出：检测框和数量
- 标签：与官方 PP-DocLayout-M 的 23 类一致

推荐一键准备：

```powershell
cd d:\doit\pp-ocr
powershell -ExecutionPolicy Bypass -File scripts/prepare_models.ps1
```

手动准备也可以：

```powershell
cd d:\doit\pp-ocr
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-build.txt
python scripts/download_models.py --models-dir ./models
python scripts/verify_setup.py
```

`verify_setup.py` 会加载并预热四个模型，输出 `ready=True` 即表示环境正常。

准备完成后模型目录应为：

```text
models/
  orientation/
    inference.onnx
    inference.yml
  layout/
    inference.onnx
    inference.yml
    config.json
  ocr/
    det/
      inference.onnx
      inference.yml
    rec/
      inference.onnx
      inference.yml
      keys.txt
```

模型来源：

- `PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx`：文档方向分类
- `hzkitty/KittyDoc`：PP-DocLayout-M ONNX
- `PaddlePaddle/PP-DocLayout-M`：版面类别与预处理配置
- `PaddlePaddle/PP-OCRv6_medium_det_onnx`
- `PaddlePaddle/PP-OCRv6_medium_rec_onnx`

## 启动服务

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

也可以直接运行脚本（含 IDE 中调试 `app/main.py`），会读取 `APP_HOST` / `APP_PORT`：

```bash
python app/main.py
```

打开：

- Web 页面：<http://127.0.0.1:8000/>
- 实时关键帧演示页：<http://127.0.0.1:8000/stream>（需 HTTPS 或 localhost 才能调用相机；页面只展示取景与清晰度提示，由用户手动点击“上传当前帧”发送，不做自动连续推帧）
- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

## API

### 综合识别

```bash
curl -X POST http://127.0.0.1:8000/v1/analyze \
  -F "file=@test.png" \
  -F "region_types=image,chart,header_image,footer_image" \
  -F "layout_threshold=0.5" \
  -F "ocr_threshold=0.5" \
  -F "include_text=true" \
  -F "text_in_region=annotate" \
  -F "region_association=hybrid" \
  -F "return_markdown=true" \
  -F "enable_orientation=false"
```

`enable_orientation` 支持 `true` / `false`，不传则沿用 `ENABLE_ORIENTATION_CORRECTION`。手机等固定方向场景传 `false` 可跳过方向分类模型，降低单次请求耗时与 CPU 压力；返回结果的 `orientation.correction` 为 `disabled`，坐标仍对应原图。`/v1/layout` 和 `/v1/ocr` 也支持该参数。

### 只检测区域

```bash
curl -X POST http://127.0.0.1:8000/v1/layout -F "file=@test.png"
```

### 只识别文字

```bash
curl -X POST http://127.0.0.1:8000/v1/ocr -F "file=@test.png"
```

`/v1/ocr` 默认同时返回图片/图形区域坐标（`regions`，字段同 `/v1/layout`），并附带 `layout_ms` 耗时；不需要区域坐标时传 `include_regions=false` 可跳过版面检测、只做 OCR。区域筛选与阈值参数：`region_types`（默认 `image,chart,header_image,footer_image`）、`layout_threshold`（默认 0.5）。

### OCR 耗时统计

每次 OCR 识别（`/v1/ocr`、`/v1/analyze` 的文字识别以及 WebSocket 关键帧）都会：

- 在返回的 `timings_ms` 中给出 `orientation_ms` / `layout_ms` / `ocr_ms` / `total_ms`（流式为 `latency_ms` 的 `queue` / `decode` / `orientation` / `layout` / `ocr` / `total`）；
- 输出 INFO 请求日志，包含 `request_id`、模式、图片尺寸、文本数量与各阶段耗时（WebSocket 帧为 `conn_id`、`frame_id`）；
- 累计线程安全的 OCR 耗时统计（次数、总耗时、平均、最小、最大、最近一次）。

查询累计统计：

```bash
curl http://127.0.0.1:8000/v1/stats
```

返回示例：

```json
{
  "ocr": {
    "count": 12,
    "total_ms": 1834.5,
    "avg_ms": 152.88,
    "min_ms": 98.2,
    "max_ms": 210.4,
    "last_ms": 145.6
  }
}
```

WebSocket 的 `stats` / 心跳消息中也会附带同样的 `ocr` 统计。日志级别由 `LOG_LEVEL` 控制，设为 `info` 即可看到每次请求日志。

### 实时关键帧流（WebSocket）

连接 `ws://127.0.0.1:8000/v1/stream/ocr`，连接成功后服务端发送 `hello`，随后客户端发送**二进制帧**：
32 字节大端帧头 + JPEG 字节，不落盘、不做 base64 编码。

| 偏移 | 长度 | 字段 | 说明 |
|---|---|---|---|
| 0 | 2B | magic | `PO` (`0x504F`) |
| 2 | 1B | version | `1` |
| 3 | 1B | flags | bit0 JPEG 必置 1；bit1-2 模式（0 OCR / 2 综合 / 4 版面）；bit3 强制开启方向矫正；bit4 强制关闭方向矫正（优先级 bit4 > bit3 > config > 全局） |
| 4 | 8B | frame_id | uint64 客户端递增帧号 |
| 12 | 8B | capture_ts_ms | uint64 采集时间戳（毫秒） |
| 20 | 2B | quality_score | uint16 清晰度分 0–1000 |
| 22 | 4B | jpeg_len | uint32 JPEG 长度 |
| 26 | 6B | reserved | 保留 |

服务端回推 JSON（text 消息）：`type=result`，包含 `frame_id`、`capture_ts_ms`、`latency_ms`（queue / decode / orientation / layout / ocr / total）、`data`（与对应 HTTP 接口一致）和 `stats`（含 `dropped_frames`）。

每连接只有一个待处理槽位：新帧直接覆盖未开始的旧帧，推理中若已出现更新帧则抑制过期结果，保证低延迟而非全量处理。客户端应丢弃 `frame_id` 小于已展示帧的迟到结果。控制消息（text JSON）：

```json
{"type":"config","config":{"mode":"ocr","enable_orientation":false,"ocr_threshold":0.5}}
{"type":"ping"}
```

`/stream` 演示页默认关闭方向矫正，并在每帧头置 bit4；需要矫正时勾选页面上的"启用方向矫正"即可。全局默认仍可通过 `.env` 的 `ENABLE_ORIENTATION_CORRECTION=false` 关闭。演示页只在点击“上传当前帧”时发送一帧（预览循环仅更新清晰度/稳定性提示，不自动上传）；页面右侧的"上传关键帧"列表会保留最近 24 张已发送的关键帧缩略图（含帧号、时间、大小、耗时与状态：识别中 / 已识别 / 已跳过(丢帧) / 失败），点击缩略图查看大图，点击"结果"切换该帧的识别内容。

`mode` 支持 `ocr` / `analyze` / `layout`，另支持 `layout_threshold`、`return_markdown`。心跳按 `WS_PING_INTERVAL` 推送 `stats`。Python 端可直接复用 `app.services.frame_pipeline.pack_frame` 组帧。

## 主要配置

`.env.example` 是本地运行与 Docker 共用的唯一默认配置源（随仓库提交）。本地运行复制为 `.env` 后按需修改（`app/config.py` 读取 `.env`）；Docker 部署直接修改 `.env.example`，`docker-compose.yml` 通过 `env_file` 加载并仅覆盖容器内的 `MODELS_DIR=/app/models`。下表按 `.env.example` 说明：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `MODELS_DIR` | `./models` | 模型目录 |
| `AUTH_TOKEN` | 空（不启用） | 简单接口鉴权 Token；设置后 `/v1/*` 需携带 token |
| `STRICT_MODEL_LOAD` | `true` | 模型加载失败时是否终止启动 |
| `ONNX_PROVIDERS` | `CPUExecutionProvider` | ONNX Runtime providers |
| `ORT_INTRA_OP_NUM_THREADS` | `0` | ONNX Runtime intra-op 线程数，`0` 为自动；作为环境变量导出时必须为非负整数（不能用 `-1`） |
| `ORT_INTER_OP_NUM_THREADS` | `0` | ONNX Runtime inter-op 线程数，同上 |
| `MAX_UPLOAD_SIZE_MB` | `20` | 上传图片大小限制 |
| `DEFAULT_REGION_TYPES` | `image,chart,header_image,footer_image` | 默认区域类型 |
| `LAYOUT_BBOX_SCALE_MODE` | `auto` | 版面框坐标模式；如坐标偏小可尝试 `resized` |
| `OCR_LIMIT_SIDE_LEN` | `960` | OCR 检测长边；图片小、标点细或括号容易漏识别时建议调到 `1280` 或 `1600`，会更慢但更准 |
| `ENABLE_ORIENTATION_CORRECTION` | `true` | 识别前是否自动矫正图片方向 |
| `ORIENTATION_THRESHOLD` | `0.3` | 方向分类置信度阈值；低于阈值不矫正 |
| `WS_MAX_FRAME_BYTES` | `3145728` | WebSocket 单帧 JPEG 大小上限（字节） |
| `WS_MAX_CONNECTIONS` | `10` | 最大并发 WebSocket 连接数 |
| `WS_WORKERS` | `1` | 推理线程数（建议不超过 2；多 Worker 需相应调小 `ORT_INTRA_OP_NUM_THREADS`） |
| `WS_PING_INTERVAL` | `15` | WebSocket 统计心跳间隔（秒） |
| `WS_STALE_RESULT_DROP` | `true` | 有更新帧等待时是否抑制过期结果 |

无论是否执行旋转矫正，API 返回的 `bbox` 和 `polygon` 都会映射回用户上传的原图坐标系，Web 页面叠加框也会直接对应原图。

## 接口鉴权（Auth Token）

在 `.env`（本地运行）或 `.env.example`（Docker 部署）中设置 `AUTH_TOKEN` 后即启用简单鉴权，留空则不启用：

- HTTP 接口 `/v1/analyze`、`/v1/layout`、`/v1/ocr`：请求头带 `Authorization: Bearer <token>`，或 `X-Auth-Token: <token>`；缺失或错误返回 `401`。
- WebSocket `/v1/stream/ocr`：浏览器无法自定义请求头，使用 `ws://host/v1/stream/ocr?token=<token>`；非浏览器客户端也可带 `Authorization: Bearer <token>` 请求头；鉴权失败在握手阶段以 `1008` 关闭。
- Web 页面（`/` 与 `/stream`）右上角提供 Auth Token 输入框，点击「保存」后写入浏览器 `localStorage`（键名 `pp_ocr_auth_token`），后续请求自动带上；点击「清除」删除本地 token。页面、静态资源、`/health`、`/ready` 与只读统计接口 `/v1/stats` 保持公开，便于设置 token、容器健康检查与监控采集。

```bash
curl -X POST http://127.0.0.1:8000/v1/analyze \
  -H "Authorization: Bearer your-token" \
  -F "file=@test.png"
```

该机制仅用于内网/演示场景的简单访问控制，token 明文存储于浏览器 `localStorage`，不替代 HTTPS 与正式认证。

## Docker

推荐用 Compose 启动（构建时会自动下载模型到镜像 `/app/models`，首次启动由命名卷 `models` 继承，无需在宿主机单独准备模型）：

```bash
docker compose up -d --build
docker compose logs -f
docker compose ps
```

停止并清理：

```bash
docker compose down          # 停止并删除容器，保留 models 卷
docker compose down -v       # 同时删除 models 卷（镜像更新模型后可重建）
```

默认访问 <http://127.0.0.1:8000/>；健康检查通过 `/ready` 判断模型是否加载完成。

容器运行配置直接修改 `.env.example`（与本地运行共用同一默认配置源，由 `env_file` 加载），仅 `MODELS_DIR` 由 `docker-compose.yml` 覆盖为 `/app/models`，请勿把 `APP_HOST` / `APP_PORT` 改成宿主机路径。若需调整宿主机映射端口或构建时的 pip 镜像源，在项目根目录 `.env`（见「主要配置」）中设置 `APP_PORT` / `PIP_INDEX_URL`，容器内服务端口仍固定为 8000；该 `.env` 不会注入容器，仅用于 Compose 插值。

若想复用宿主机已准备好的 `./models`，在 `docker-compose.yml` 中把 `models:/app/models` 改为 `./models:/app/models`（需先按上文准备模型，否则空目录会覆盖镜像内模型）。

也可以直接使用 Docker CLI：

```bash
docker build -t pp-ocr-api .
docker run --rm -p 8000:8000 pp-ocr-api
```

## 测试

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-dev.txt
pytest -q
```
