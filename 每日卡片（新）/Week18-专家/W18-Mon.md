# Week 18 · 周一（9.22）：vLLM整体架构走读

> 预计时间：60分钟｜类型：源码阅读

## 快速回顾（5分钟）
**Q：Triton开发的"黄金法则"是哪4条？**

> (1)先正确后快速——永远先验证正确性；(2)先profile后优化——用数据说话；(3)减少数据搬运——fuse操作、减少HBM访问是最有效的优化；(4)match hardware——让计算和访存模式匹配GPU硬件特性（合并访问、Tensor Core对齐）。

---

## 精读材料（25分钟）
- vLLM源码入口：`vllm/entrypoints/openai/api_server.py`
- GitHub: https://github.com/vllm-project/vllm
- **只读以下路径**：api_server.py → 找到AsyncLLMEngine的创建、找到/v1/completions路由 → 跟踪到LLMEngine.step()的调用链（不需要深入每个函数内部，理解模块结构即可）
- 关键类的文件位置：LLMEngine（llm_engine.py）、Scheduler（core/scheduler.py）、Worker（worker/worker.py）、ModelRunner（worker/model_runner.py）

---

## 核心知识点（15分钟）

- **AsyncLLMEngine**：异步包装层，维护请求队列，后台循环调用engine_step()驱动推理
- **LLMEngine**：核心引擎，持有Scheduler和Worker列表，每次step()执行：schedule→execute_model→process_outputs三步
- **Scheduler**：管理三个队列(waiting/running/swapped)，决定每步哪些请求做prefill、哪些做decode
- **Worker/ModelRunner**：Worker管理GPU设备，ModelRunner负责构建输入tensor并调用模型前向传播
- **请求生命周期**：`add_request()` → waiting队列 → 被schedule选中 → prefill → running队列 → 逐token decode → 完成

---

## 小任务（10分钟）
用文字描述一次HTTP请求的完整处理路径（箭头连接）：

```
HTTP POST /v1/completions → ___ → ___ → LLMEngine.step():
  → ___.schedule() → ___.execute_model() → ___.process_outputs()
  → 返回结果
```

> 参考：HTTP请求 → api_server.py handler → AsyncLLMEngine.generate() → 后台循环调用 → LLMEngine.step(): Scheduler.schedule() → Worker.execute_model() → process_outputs() → 流式返回token

---

## 自测（5分钟）
**问题1**：AsyncLLMEngine和LLMEngine的关系是什么？为什么需要两层？

> AsyncLLMEngine是LLMEngine的异步包装层。LLMEngine本身是同步的，而HTTP Server需要异步处理多个并发请求。AsyncLLMEngine通过后台asyncio循环不断调用engine.step()，并通过asyncio.Event通知各等待中的请求有新输出。这种设计分离了调度逻辑（同步、易测试）和并发管理（异步、高吞吐）。

**问题2**：vLLM的一次step()操作包含哪三个主要阶段？

> (1) Schedule阶段：Scheduler根据当前GPU资源决定哪些序列执行，输出SchedulerOutputs；(2) Execute阶段：将调度结果发给Worker，Worker调用ModelRunner执行模型前向传播，得到采样结果；(3) Process阶段：处理模型输出（新token），更新序列状态，判断是否结束，将完成的请求从running队列移除。

---

## 明日预告
明天深入vLLM Scheduler的_schedule_default()方法，理解三个队列的调度优先级和资源判断逻辑
