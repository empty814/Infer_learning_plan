# apeman-qwen3-omni 服务代码梳理

本文回答三个问题：服务怎么启动、一次请求怎么完成、它与场控系统是什么关系。配套查看[服务流程图](./apeman-qwen3-omni服务流程图.html)。

核查时间：2026-09-07。代码目录：`/Users/lhz/Documents/speech_project/apeman-qwen3-omni`；分支 `master`，commit `50580cb9c703c4e8b6a32d0fcf4b84c290c8990b`。本次读取全部 12 个 Git 跟踪文件；开始检查时工作区干净。以下是本地代码事实，不是生产配置审计。

## 先给结论

- **这是模型推理的部署包装，不是场控业务服务。** 它准备模型文件后直接执行 `vllm serve`，没有自建的聊天路由、VAD、ASR 编排、话轮状态机、五标签解析或 TTS 控制代码。
- **有两条独立 HTTP 路径。** 推理请求访问 `8080/v1/chat/completions`；指标代理监听 `26666`，内部访问 `127.0.0.1:8080/metrics`，不经过模型生成。
- **模型由启动环境中的 `MODEL_TAG` 选择。** 仓库固定模型名与组名，但没有写出当前生产 tag；上传脚本里的示例 tag 不等于生产 tag。
- **场控语义在模型与调用方，不在这层包装里。** 若部署场控 checkpoint，返回的仍是模型文本。谁组织教师状态、解析标签、停止 TTS，必须查看上游入口和业务客户端，不能从本仓库推定。

## 1. 从哪些文件开始读？

| 文件 | 职责 | 阅读时注意 |
|---|---|---|
| [saber.yml](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/saber.yml:7) | 构建阶段调用 `docker-env/build.sh`，声明 Docker 构建产物 | 没有在这里声明运行时如何调用 `start.sh` |
| [build.sh](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/docker-env/build.sh:7) | 设置本地依赖路径、安装依赖 | 固定 `uv==0.9.17`、`vllm==0.14.1` |
| [requirements.txt](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/docker-env/requirements.txt:1) | 补充依赖 | `qwen-omni-utils`、`modelscope` 未固定版本；FastAPI 固定为 `0.136.3`，但仓库没有自建 FastAPI 应用 |
| [start.sh](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/docker-env/start.sh:15) | 检查 tag、准备模型、启动指标代理和 vLLM | 这是核心启动逻辑 |
| [metrics_proxy.py](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/docker-env/metrics_proxy.py:5) | 将 GET 请求转发到 vLLM 指标端点 | 不是推理网关 |
| [vllm-log-config.json](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/vllm-log-config.json:11) | 设置 vLLM 日志格式、级别和 stdout 输出 | 日志配置不等于监控采集配置 |
| [upload_model.sh](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/upload_model.sh:2) | 把指定目录上传到模型仓库 | 独立发布工具，不是启动脚本的一部分 |
| [client_demo.py](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/client_demo.py:10)、[client.sh](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/client.sh:1) | 图片 URL＋音频 URL＋文本的同步调用示例 | 不是真实课堂业务 Payload |
| [client_demo_wav_audio.py](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/client_demo_wav_audio.py:7) | 把本地 WAV 转为 data URL 后同步调用 | 依赖仓库旁的 `received_audio.wav`，本次目录中没有这个文件 |
| [client_demo_stream.py](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/client_demo_stream.py:39) | 读取 SSE 增量响应 | 流式的是输出文本，不是输入音频 |

## 2. 服务怎么启动？

构建与运行是两个阶段。构建脚本设置 `PYTHONUSERBASE=<仓库>/local`，把其 `bin` 加进 PATH，再安装 vLLM 及补充依赖。构建平台如何把产物部署、注入环境变量并调用启动脚本，未包含在当前 YAML 中。

启动脚本的顺序是：

1. 切换到仓库根目录，恢复本地 Python 依赖路径。
2. 检查 `MODEL_TAG`。没有设置或为空时打印错误，`exit 1`，后续服务不启动。
3. 如果工作目录没有 `aic`，下载这个模型管理工具并赋予执行权限。
4. 执行 `aic model prepare`，使用固定的模型名 `apeman-qwen3-omni`、组名 `ailab-speech` 和环境中的 tag，将模型准备到 `resources/model`。
5. 后台启动 `metrics_proxy.py`。
6. 设置 `VLLM_LOGGING_CONFIG_PATH`，通过 `exec vllm serve` 替换启动 shell，监听 `8080`。

证据：[start.sh:15](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/docker-env/start.sh:15)。脚本使用 `set -e`，模型准备命令失败会中止这条启动路径；但后台代理没有就绪等待、重启或存活检查。代理开始监听时，vLLM 可能还没加载完模型。

### 哪些启动参数会影响行为？

| 参数 | 当前脚本设置 | 能得出的结论 |
|---|---|---|
| 模型目录 | `resources/model` | 实际权重取决于准备下来的 tag，不能只凭项目名确认 checkpoint |
| 监听端口 | `8080` | 这是 vLLM 端口，不是指标代理端口 |
| 张量并行 | `--tensor_parallel_size 2` | 配置了两个张量并行分片；GPU 型号、实际资源配置不在仓库中 |
| 生成配置 | `--generation-config auto`，覆盖配置 `temperature: 0` | 启动时设置该生成配置；不能据此认定调用方永远无法覆盖采样参数 |
| 请求与输出日志 | 同时启用，`--max-log-len 1000000` | 请求内容与生成结果有进入日志的风险，需结合实际日志验证和治理 |
| HTTP 日志 | `--uvicorn-log-level warning` | 不代表模型请求与输出日志也关闭 |

### 模型上传和服务启动有什么关系？

`upload_model.sh` 把硬编码的本地目录，以示例 tag `qwen3-omni-sft` 上传到同一模型名和组名下。`start.sh` 则读取外部 `MODEL_TAG` 准备模型。两者的关联是模型仓库中的“名称＋组＋tag”，不是脚本之间的自动调用。

因此，上传完成不等于已部署；切换 tag 也不是这个脚本提供的运行中热更新。当前代码只展示启动时按 tag 准备模型，发布、重启和回滚流程仍要查部署平台。

## 3. 一次推理请求怎么完成？

客户端先构造完整 `messages`，POST 到 `/v1/chat/completions`。路由实现、请求校验、多模态加载、模型调度与生成由安装的 vLLM 及模型相关组件承担，当前仓库不包含这些内部实现，不能把它们写成本仓库的自定义处理步骤。

这里能够从 Demo 核对的是请求与响应的使用方式：

| 项目 | 代码中的形式 |
|---|---|
| Prompt 与历史 | 由客户端放在 `messages` 中，示例只有通用 system 和当前 user 输入 |
| 文本 | `content` 中的 `type: text` |
| 图片 | `type: image_url`，示例使用远程 URL |
| 音频 | `type: audio_url`，示例使用远程 URL 或 `data:audio/wav;base64,...` |
| 同步输出 | 客户端读取 `choices[0].message.content` |
| 流式输出 | 客户端逐行读 SSE 的 `data:`，解析 `choices[0].delta.content`，遇到 `[DONE]` 结束 |

本地 WAV 示例是在请求前把整个文件读入并转为 base64；流式 Demo 也是一次性提交完整 `messages`。代码没有持续上传 PCM chunk、服务器侧切轮或监听 WebSocket 的实现，也没有生成音频的调用示例。

### 两个 `stream=True` 分别做什么？

- Payload 中的 `"stream": true`：请求服务以流式形式返回生成结果。
- `requests.post(..., stream=True)`：客户端以流式方式读取 HTTP 响应，随后使用 `iter_lines()` 消费 SSE。

这两个开关都不表示输入音频变成实时连续流。相关代码见 [client_demo_stream.py:12](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/client_demo_stream.py:12)。

Demo 调用 `raise_for_status()` 检查 HTTP 错误，但没有配置请求 timeout 或重试；SSE 中无法解析的 JSON 行被跳过。它适合说明接口，不应被当作完整的生产容错实现。

## 4. 指标代理做了什么？

监控请求访问 `0.0.0.0:26666` → 代理请求 `http://127.0.0.1:8080/metrics` → 将内容回传。代码没有指定实际采集方是谁，也没有定义业务层指标。

[MetricsHandler.do_GET](/Users/lhz/Documents/speech_project/apeman-qwen3-omni/docker-env/metrics_proxy.py:6) 的具体规则：

- 不检查请求路径，任何 GET 都读取同一个 `/metrics`；不是只有访问 `26666/metrics` 才触发。
- 成功时返回 `200`、上游 Content-Type 和完整响应体；没有自己解析或重命名指标。
- 异常时返回 `502`，响应体为异常字符串。
- 使用标准 `HTTPServer`，没有显式并发实现；访问上游时未传 timeout。
- 重写 `log_message` 为空实现，不输出默认访问日志。

这意味着指标代理能连接不代表模型已就绪。它先于 vLLM 启动，早期抓取可能得到 `502`；它自身退出后，启动脚本也没有提供自动拉起逻辑。此处是代码路径推断，不是线上故障记录。

## 5. 放回场控系统，该怎么理解？

| 层 | 本仓库能证明什么 | 不能据此证明什么 |
|---|---|---|
| 模型推理服务 | 按 tag 准备模型，以 vLLM 提供聊天接口 | 当前生产是否使用某个 Conductor tag、具体训练 run 是什么 |
| 场控输入组织 | Demo 由客户端提供 system/user messages | 真实题目、教师状态、历史和音频如何拼接，当前轮怎么切 |
| 场控标签 | 本地包装没有五标签校验和动作映射代码 | 模型一定只输出五标签、非法输出如何兜底 |
| 业务动作 | Demo 仅打印模型文本 | 谁停止 TTS、取消 LLM、返回 msgType、调用旧场控 fallback |
| 流式 Controller | 未检出 SemanticVadController 或 WebSocket 双工处理 | 研发 Controller 已部署到这个服务 |

此前场控文档中的 `apeman-qwen3-omni-conductor` 可以与这类推理包装联系起来理解，但当前仓库没有以该服务名定义调用拓扑，也没有证明“唯一调用者”。不要把外部文档的业务关系写成本仓库直接确认的事实。

**2026-09-08 补充上游证据：** 在 `apeman-streaming-speech` 的 `ae2b00bf` 快照中，已确认 `DuplexTask` 的音频累计、规则判断与新旧预测选择，以及 `LlmTurnTakingServiceImpl` 的 messages 构造、标签解析和可配置的默认 1 秒超时。因此上表的“本仓库不能证明”仍成立，但不再是整个交接资料的未知项。默认入口 Prompt 为理由＋标签，不能据历史 label-only 模型名推定实际输出约束。详见 [入口代码梳理](./apeman-streaming-speech入口服务代码梳理.md)；生产配置与客户端 TTS/LLM 执行仍待核实，这些逻辑不属于本推理服务。

同理，训练仓库的 `qwen3-omni-sft-*` 档案与此处通用模型名有关联线索，但还需要 `run_id → checkpoint → MODEL_TAG → 部署实例` 的准确映射才能做线上溯源。

## 6. 接手时最值得先确认什么？

| 优先级 | 代码现象 | 接手动作 |
|---|---|---|
| 高 | 启动和上传脚本含硬编码模型仓库凭据；启动脚本开启 `set -x`，凭据又用于命令行参数 | 轮换凭据、改用安全注入，排查历史日志暴露；本文不复制凭据值 |
| 高 | 启用请求与输出日志，长度上限很大 | 核实音频 data URL、学生信息和 Prompt 的脱敏、访问权限、留存策略 |
| 高 | 本地启动命令没有显式 API key 配置；指标代理监听所有接口 | 核对网关、网络隔离和鉴权。不能直接断言生产无鉴权 |
| 中 | 指标代理缺 timeout、路径限制和进程监督 | 确认监控超时、探针和异常恢复机制由谁提供 |
| 中 | 构建 YAML 没有描述运行启动、生产 tag 或资源配置 | 获取部署入口、环境变量、实例/GPU 配置及回滚操作 |
| 中 | 部分依赖未固定版本，缺少本地 vLLM 实现和运行环境 | 保存镜像/依赖清单；排查时同时对齐服务 commit、vLLM 版本与模型 tag |
| 中 | Demo 无 timeout/重试，本地 WAV 示例缺输入文件 | 补齐真实请求样例与测试输入，再进行受控联调 |

先定位问题所在层：启动失败看 `MODEL_TAG → aic prepare → vLLM`；HTTP 请求失败看 `8080` 与 Payload；指标失败看 `26666 → 8080/metrics`；模型结果对但动作不对，则回到上游入口和客户端排查。

## 7. 本次验证与边界

- Shell：`start.sh`、`build.sh`、`upload_model.sh`、`client.sh` 的 `bash -n` 通过。
- Python：所有本地 `.py` 文件的 AST 语法解析通过。
- 指标代理：用 mock 替换网络请求，验证 `/metrics` 和任意路径 GET 都转发到同一上游并返回 `200`；上游异常返回 `502`，三项通过。
- 未安装依赖、下载或上传模型，未启动 vLLM、监听端口或调用生产服务。上述检查不等于 GPU 推理、真实模型兼容性或端到端验收。
- 服务源代码未修改。文档中的风险是待处理项，不表示本次已经修复。
