# Week 19 · 周五（10.3）：代码贡献准备 - 开源PR流程与本地开发环境

> 预计时间：60分钟｜类型：工程实践

## 快速回顾（5分钟）
**Q：用3句话概括你对LLM推理系统的理解。**

> (1)LLM推理的核心挑战是decode阶段的memory-bound问题——每生成一个token都需要读取全部模型权重和KV cache，计算量小但访存量大，GPU利用率低。(2)解决方案分三层：算子层（FlashAttention/量化减少访存）、调度层（Continuous Batching/PagedAttention提高GPU利用率和显存效率）、分布式层（TP/PP通过并行扩展容量和吞吐）。(3)vLLM和SGLang代表两种工程哲学但核心架构趋同：Scheduler决策+Worker执行+Paged KV Cache+Prefix Caching+Chunked Prefill，区别在于每个组件的具体实现策略和优化侧重点。

---

## 精读材料（20分钟）
- vLLM贡献指南：[CONTRIBUTING.md](https://github.com/vllm-project/vllm/blob/main/CONTRIBUTING.md)
- SGLang贡献指南：[CONTRIBUTING.md](https://github.com/sgl-project/sglang/blob/main/CONTRIBUTING.md)
- GitHub Issues页面：筛选`good first issue`标签
- **关注**：开发环境搭建流程、CI检查项（lint/test）、PR规范

---

## 核心知识点（15分钟）

- **标准贡献流程**：Fork → Branch（git checkout -b fix/xxx）→ Commit（conventional commits）→ Push → PR（关联Issue，描述清楚改了什么/为什么/如何测试）
- **本地开发环境**：`pip install -e ".[dev]"`（editable mode，修改源码即时生效）
- **CI检查项**：代码格式（ruff/black）、类型检查（mypy）、单元测试（pytest）、集成测试
- **Good First Issue类型**：文档修正、小bug修复、新模型支持（按模板添加）、测试补充
- **PR被reject的常见原因**：没关联Issue就做大改动、代码风格不合规、无测试、PR太大（应拆分）、破坏向后兼容性、描述不清楚

---

## 小任务（10分钟）
搭建vLLM开发环境（如有条件），或模拟PR流程（文字描述）：

```bash
# Fork并克隆
git clone https://github.com/YOUR_USERNAME/vllm.git
cd vllm

# 创建开发环境
conda create -n vllm-dev python=3.10
conda activate vllm-dev
pip install -e ".[dev]"  # editable mode，源码修改即时生效

# 验证lint工具
ruff check .
mypy vllm/core/scheduler.py

# 创建feature branch
git checkout -b fix/scheduler-comment-typo

# 运行相关测试
pytest tests/core/test_scheduler.py -v

# 写符合规范的commit message
git commit -m "fix: correct typo in scheduler docstring"
```

了解测试目录结构：
- `tests/core/`：Scheduler和BlockManager单元测试
- `tests/worker/`：ModelRunner测试
- `tests/spec_decode/`：Speculative Decoding测试

---

## 自测（5分钟）
**问题1**：为什么要用`pip install -e`而不是普通install？

> `-e`是editable mode（开发模式），安装后Python import直接指向源码目录而不是复制到site-packages。这样修改源码后不需要重新install就能生效，适合开发迭代。对于vLLM这样有C++/CUDA extension的项目，-e模式下Python代码即时生效但C++代码仍需重新编译。

**问题2**：如果想给vLLM添加一个新模型的支持，大概需要做什么？

> (1)在`vllm/model_executor/models/`下创建新模型文件，实现模型类（继承nn.Module）；(2)实现`forward()`方法接受vLLM标准输入（input_ids, positions, kv_caches, attn_metadata）；(3)在模型registry中注册；(4)确保attention层使用vLLM的PagedAttention（替换HuggingFace的标准attention）；(5)添加权重加载逻辑（从HuggingFace checkpoint映射到vLLM格式）；(6)添加测试验证输出正确性。vLLM有详细的模型添加模板文档。

---

## 明日预告
明天是本周的综合实操日：闭卷回顾调度和分布式并行的核心概念（专家阶段上半部分），完成速查表整理，3小时综合复习

