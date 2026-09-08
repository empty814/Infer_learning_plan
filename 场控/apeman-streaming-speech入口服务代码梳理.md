# apeman-streaming-speech：场控入口如何工作

> 核查日期：2026-09-08；仓库：`/Users/lhz/Documents/speech_project/apeman-streaming-speech`；commit：`ae2b00bf`。范围为 `AITutorCnDuplex` 路由及关联 VAD、ASR、Turn Taking、协议生成代码，不是全仓逐文件审计。仅静态核查，未运行服务测试、请求生产接口或修改服务代码。

## 先给结论

**入口做什么？** 它不是 Conductor 的透明代理。`DuplexTask` 管教师状态、VAD 片段、用户话轮、识别调用、打断规则与控制事件；Conductor 只提供一个模型判断来源。

**哪些边界已经确认？** VAD 通过依赖组件接入；多人声 ASR 由入口管理请求和缓存，通过外部 RPC 识别；大模型请求包含音频、教师状态和上下文，没有直接拼入 ASR 转写或 speaker 标签。

**为什么模型判对仍可能不停播？** 入口会叠加规则与状态，再返回 `msgType`；播放和取消最终由业务侧执行。片段结束路径若确认打断，会先发 `11`、更新内部教师状态，再预测是否提交。五标签语义图不能代替实际执行流程。

配套：[服务关系与入口执行图](./场控服务关系与决策流程图.html#runtime-heading) · [入门指南](./场控系统接手入门指南.md) · [模型推理服务代码梳理](./apeman-qwen3-omni服务代码梳理.md)。

## 1. 从服务名到实现类

| 层次 | 代码中的对应物 | 含义 |
|---|---|---|
| 部署入口 | `docker-env/apeman-cn-voice-input-intra.rc` | 把同一个 streaming-speech server JAR 配置成该 serviceName/context-path |
| 业务路由 | `app=AITutorCnDuplex` | 请求参数，不是 Java 类名 |
| 会话实现 | `SpeechScorer → new DuplexTask(...)` | `AriesCnDuplex` 等路由也可复用该实现，不代表各 app 配置相同 |
| 父类 | `K2End2EndEchoTask → K2StreamingTaskByVad` | 承接识别队列、音频读取、VAD 状态与片段处理 |

证据：[启动配置](/Users/lhz/Documents/speech_project/apeman-streaming-speech/docker-env/apeman-cn-voice-input-intra.rc:5)、[路由](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/SpeechScorer.java:277)。交接资料中的“唯一调用者”不能仅凭这个路由证明。

## 2. 音频片段和当前轮分别怎么形成？

### 2.1 片段：VAD 与停顿规则

父类连续读取音频，调用 VAD decoder，更新 `SpeechState`，并驱动识别与片段结束处理。`silence4StopInMilli` 构造默认值为 2000 ms，可由请求覆盖；噪声条件下还有基于文本不再变化的判停策略，不能把所有结束都归于单一静音阈值。流结束也是独立分支。

`VadServiceImpl` 负责句柄池、选择 `kVadService` / `fireRedVadService`、解码和释放。默认选择 KVad；若选择 FireRed 却没有对应 bean，会抛错，并非自动退回 KVad。底层实现来自 `apeman-asr-commons-vad` 依赖，本次未展开其源码，不由此推断生产 checkpoint。

证据：[连续音频处理](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/echo/K2StreamingTaskByVad.java:318)、[VAD 选择](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/service/impl/VadServiceImpl.java:53)。

### 2.2 话轮：userMsgId 与事件历史

`getTurnTakingPrediction` 会向前检查当前话轮的事件，必要时扩大本次音频起点。`getStartMilliOfCurrentTurn4TT` 遇到其他 `userMsgId` 或 BACK_CHANNEL 时停止，不无条件拼接整个会话。当前轮 ASR 文本另从句子事件中累计；不能把文本累计和模型音频累计混为同一份输入。

| 返回事件 | userMsgId 是否推进 | 含义 |
|---|---|---|
| `13` TURN_SWITCH | 是 | 提交这一轮 |
| `2` TIMEOUT_MSG | 是 | 满足超时分支 |
| `15` IGNORE | 有条件 | 启用忽略且本轮没有先前 `14`，才推进 |
| `14` TURN_KEEP | 否 | 后续片段可继续属于当前轮 |
| `11/12` 打断／附和 | 否 | 但 BACK_CHANNEL 会阻止后续音频累计越过该边界 |

例如“我觉得答案是……三十六”：前段返回 `14` 后，后段仍可累计前段音频。若已发 `13` 或触发其他边界，才不能按同一轮理解。超时分支要求已检测到语音起点、启用超时且尾静音达到阈值；不要把它直接当作“学生从未开口时的沉默干预需求”已经实现。

证据：[音频范围计算](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:522)、[超时](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:643)、[事件与轮次推进](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:672)。

## 3. ASR 在哪里执行，结果给谁？

`K2End2EndEchoTask` 根据 app 动态配置 `canAppUseSpike` 选择识别服务；不能把 Spike 写成所有请求的无条件默认。`DuplexTask` 只有同时满足 `useMultiSpeaker=true` 和 `isUseSpike()` 才建立多人声状态。

`SpikeServiceImpl` 的普通及多人声路径使用 RPC 客户端。多人声短音频请求携带当前 PCM、上下文和 cache entries，调用 `sync_asr_multiturn`；返回文本、说话人置信度和 token logprob，并更新缓存。长音频另有 ASR Hub 分支。未配置多人声客户端时返回空结果，不是代码保证回退到普通 ASR。

识别结果用于回传业务侧、入口打断规则及部分旧 Turn Taking 辅助检查；`speakerInfos` / `speakerLogProbs` 会填入双工响应。它们没有被当前 `LlmTurnTakingServiceImpl` 直接拼进 LLM messages。普通 / 多人声是分流，不是两级必经串联。

证据：[识别服务选择](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/echo/K2End2EndEchoTask.java:76)、[多人声初始化条件](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:103)、[多人声请求](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/service/impl/speechprocess/SpikeServiceImpl.java:384)。

## 4. 一次 Conductor 请求里有什么？

`LlmTurnTakingServiceImpl` 按以下顺序构造消息：

1. system：动态 Prompt；没有覆盖时用代码默认 Prompt。
2. user：从教学上下文提取题目、标准答案、知识要点，缺失填“无”。
3. 历史：以前记录的 user 多模态消息和 assistant 原始文本。
4. 当前 user：教师 SPEAKING/LISTENING 状态、教师文本，以及 WAV base64 `audio_url`。

教师是否在说由 `!aiState.isFinishCurrentMsg()` 计算，不是 Conductor 自行检测客户端是否播完。`LlmTurnTakingContext` 对已记录的相同教师消息去重，当前文本写“（无）”；失败未记录历史时不推进消费游标。历史最多保留 4 条交互，连续 IGNORE 最多保留 2 条，这里的交互次数不等于 `userMsgId` 轮数。

默认输出约定为 `<rsn>一句话理由</rsn>[标签]`。入口正则提取首个合法五标签和理由；纯标签也能解析。**这不是严格验证“全文只能包含一个标签”**，也不保证状态与标签相容。非空输出即使没有合法标签仍会记录历史，然后返回 null 触发旧路径。

请求设置 `temperature=0`、`topP=1`、`topK=20`、`maxToken=256`、`stream=false`。URL 来自 `llm-turn-taking.url`；专用 HTTP 客户端的 call/connect/write/read timeout 默认均为 1 秒，可配置。历史 v0.4 的 label-only 说明与这里的默认 Prompt 是不同证据，需要按实际生产组合核对。

证据：[请求、解析与历史裁剪](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/service/impl/speechprocess/LlmTurnTakingServiceImpl.java:44)、[教师文本消费](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/service/impl/speechprocess/LlmTurnTakingContext.java:24)、[专用超时](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/configure/LlmProxyConfiguration.java:19)。

## 5. 从模型标签到事件，中间还有什么？

### 5.1 流式更新可提前检查打断

老师未结束且符合状态约束时，ASR 文本增长可触发打断检查；普通模型检查有约 500 ms 的节流条件，字数规则和关键词另有分支。`irMode` 默认 `mix`：先检查规则，规则判不打断时可直接返回；`rule` 模式直接采用规则结果，关键词也可影响结果。不能把每次检查都等同于一次 Conductor 请求。

### 5.2 片段结束时：先预测，必要时打断后再预测

`whenASpeechSegmentDetected` 准备最终片段并发送识别文本。若输入流已结束，直接发送 `13`，不经过本分支的模型预测。否则：

1. 调用 `getTurnTakingPrediction`，得到预测及“是否来自 LLM”的标志。
2. 若老师还在说，结合字数、关键词、`irMode` 和预测判断打断。这里预测已经发生，规则可以覆盖结果，并不代表本次调用被省去。
3. 不打断：发 `12`。打断：发 `11`，将内部教师状态设为已结束，再调用一次预测。
4. 老师已结束（自然结束或刚被打断）时，按下表生成事件。

| 条件（老师已结束） | 事件 |
|---|---|
| 预测为 `[S.SPEAK]` | `13`，提交 |
| 预测为 `[IGNORE]` 且 `enableSpeechIgnore=true` | `15`，忽略 |
| 其余结果 | `14`，继续听 |

模型参与打断判断时，LLM 路径仅 `[S.LISTEN]` 表示有效打断；旧模型分支采用“不是 `[C.SPEAK]`”的判断。老师说话时的 `[IGNORE]` 不等于无条件返回 `15`，仍经过打断逻辑。`11` 也不等于客户端已经停播，入口只发事件并改变自身状态。

证据：[流式更新检查](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:418)、[规则与模型](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:486)、[片段结束主路径](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:767)、[协议常量](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexResponse.java:9)。

## 6. 回退能保证什么，不能保证什么？

`enableLlmTurnTaking` 构造默认 false。关闭时直接走旧模型；开启但 URL 空、响应空、解析不到标签或调用异常/超时时，也进入旧 Turn Taking。旧路径使用 `ApemanTurnTakePyCnRpcClient` 发 Thrift `generate` 请求，并非 `SemanticVadController`。交接资料将其关联至 `apeman-turn-take-v2`，生产客户端目标和模型版本仍需配置确认。

旧路径还有自己的规则：老师说话时可能调用 Spike 做无语音复核；IGNORE 可根据 uncertainty 调整。旧调用同样可能失败并返回 null，不能把“有 fallback”写成“必然成功”或“无延迟”。

证据：[新旧调用选择](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/speech/k2/duplex/DuplexTask.java:540)、[旧模型调用与修正](/Users/lhz/Documents/speech_project/apeman-streaming-speech/apeman-streaming-speech-server/src/main/java/com/yuanfudao/apeman/streamingspeech/server/service/impl/speechprocess/TurnTakingServiceImpl.java:145)。

## 7. 接手时还必须查哪些实况？

- 部署实例是否运行本 commit；各 app 的 `enableLlmTurnTaking`、`enableSpeechIgnore`、`irMode`、Spike 路由和多人声开关。
- 实际 LLM URL、动态 Prompt、timeout、模型 tag/checkpoint 与旧模型 RPC 目标；不能用代码默认值代替生产值。
- 同一请求的音频起止、userMsgId、教师状态、规则结果、两次预测、fallback 与发出的事件；区分“模型错”与“规则覆盖/状态错误”。
- 客户端收到 `11/13/14/15` 后的播放取消、文本缓存、上下文更新和过期消息处理；该仓库不能完成客户端验收。
- 实际延迟、错误率、fallback 比例、业务案例复测。代码支持超时事件，不证明等待、沉默干预等需求已经验收。

本次所读主链未经过 `SemanticVadController`，相关代码搜索也未找到该名称；保留独立研发路线，不推断全生产不存在其他部署。训练代码和业务推进资料不因本次入口核查而变更状态。
