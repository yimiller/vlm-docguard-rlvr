# 魔搭免费实例（0元成本）榨干 GPU 全流程实操手册 (`MODEL_SCOPE_RUNBOOK.md`)

本手册对应你的三个魔搭（ModelScope）免费实例，目标：**把 96h53m 的 AMD 192G 和 26h22m 的 NVIDIA 24G 配额变成 13 组真实消融实验 + 1 套线上压测数据**，同时 0 浪费、不爆盘、不掉线。

---

## 0. 先看全局：三个魔搭免费实例的「零浪费调度图」

```text
[魔搭 CPU 8C32G (或本地)]                 [魔搭 AMD 192G (ROCm 7.2) 96h53m]              [魔搭 NVIDIA 24G (CUDA) 26h22m]
长期有效 / 0 GPU 消耗                      Tier 1 (~22h, 核心必跑)                       自动发现全部 ckpt 评测
  ├─ 00_env_check.sh 自检                  Tier 2 (~21h, 审稿人消融/误差条)                AWQ-INT4 量化导出
  ├─ 10 项单测                              Tier 3 (~4h + 可选 32B ~20h)                  vLLM 并发 1/4/8/16/32 压测
  ├─ 生成 SFT/DPO/GRPO/Test 全量数据        └─ 06_run_rocm_gpu_queue.sh 一键挂机            07_run_cuda24g_queue.sh 一键挂机
  └─ 落盘 /mnt/workspace 跨实例共享 ──────────────► 消费数据                                     └─ 出表/出图/归因报告 → 回填 README
```

> **铁律**：所有云上操作顺序固定为 **自检 → 冒烟 5 步 → tmux 挂队列 → 每跑完 push 魔搭备份 → 立刻关实例**。

---

## 0.1 魔搭实例通用开局（每次切实例都先做这 4 步）

```bash
cd /mnt/workspace
git clone https://github.com/yimiller/vlm-docguard-rlvr.git || \
  git clone https://ghfast.top/https://github.com/yimiller/vlm-docguard-rlvr.git
cd vlm-docguard-rlvr

bash scripts/00_env_check.sh | tee env_check_$(date +%m%d_%H%M).log
pip install -e . --quiet
```

检查 `00_env_check.sh` 输出中的 4 处关键信息：
1. `rocm-smi` / `nvidia-smi` 认出 192G 或 24G 卡；
2. `torch.cuda.is_available()` 为 `True`（ROCm 下也为 True）；
3. `Matmul smoke test: OK`；
4. `/mnt/workspace` 可写 + 剩余容量。

> **验证跨实例共享**：CPU 实例 `echo ok > /mnt/workspace/persist_test.txt`，切到 AMD 实例后 `cat /mnt/workspace/persist_test.txt` 看到 `ok` 即证明数据无需重传。若看不到，把 `data/processed/` 打包上传魔搭数据集仓库后再在 GPU 实例下载。

---

## 1. 阶段一：CPU 免费实例造数据（0 GPU 配额，约 10~20 分钟）

```bash
cd /mnt/workspace/vlm-docguard-rlvr
bash scripts/01_prepare_data_cpu.sh
```

产物在 `data/processed/`：
- `sft_train.jsonl` / `sft_val.jsonl`（3k / 200）
- `dpo_train.jsonl`（hard-negative 偏好对 2k）+ `dpo_train_random.jsonl`（随机负样本消融对照）
- `grpo_train.jsonl` / `grpo_val.jsonl`（1.8k / 100）
- `test_eval.jsonl`（400 条，40% OOD + 真实 CORD-v2 小票）
- `images/` 图片目录

跑完 `du -sh data/processed`，然后关闭 CPU 实例。

---

## 2. 阶段二：AMD 192G (ROCm 7.2) 榨干 96 小时——三层队列挂机

### 2.1 环境与 5 步冒烟（先 10 分钟，确认能跑再挂机）

```bash
cd /mnt/workspace/vlm-docguard-rlvr
pip install "ms-swift>=3.3.0" swanlab -U
swanlab login
export MODELSCOPE_API_TOKEN="你的魔搭SDK Token"   # 用于每个实验自动备份+清盘

# 冒烟：确认 ROCm SDPA、显存余量、4D Reward 插件输出正常
SMOKE_TEST=1 MODE=full bash scripts/02_train_sft_rocm192g.sh
SMOKE_TEST=1 ABLATION=full_4d bash scripts/04_train_grpo_rocm192g.sh
rm -rf outputs/smoke_*
```

**若 DPO 或 GRPO 冒烟 OOM**：
- DPO：`BATCH=2 GRAD_ACC=16`；
- GRPO：`USE_VLLM=false BATCH=4 GRAD_ACC=8`（单卡 192G 用 PyTorch 原生批量生成）。

### 2.2 正式挂机：三层队列按优先级吃满 96h

```bash
tmux new -s docguard

# Tier 1 核心 6 组（~22h）：LoRA-SFT / Full-SFT / DPO-HardNeg / GRPO-noGIoU / GRPO-noLen / GRPO-4D
TIER=1 bash scripts/06_run_rocm_gpu_queue.sh

# Tier 2 深度 3 组（~21h）：DPO-RandomNeg 对照 / GRPO G=16 / GRPO seed=123 误差条
TIER=2 bash scripts/06_run_rocm_gpu_queue.sh

# Tier 3 容量与路由（~4h，或加 ENABLE_32B=1 再 +20h）：3B Full-SFT+GRPO / 32B LoRA-SFT+GRPO
TIER=3 ENABLE_32B=0 bash scripts/06_run_rocm_gpu_queue.sh
```

队列脚本已内置：
- **断点续跑**：每个实验成功后写 `.done` 标记，重复执行自动跳过；
- **耗时记录**：`outputs/rocm_queue_times.log` 记录每组真实耗时；
- **自动备份清盘**：每跑完一组自动把最新 checkpoint 通过魔搭内网上传到 `fanyib/Qwen2.5-VL-7B-DocGuard-*` 私有库，成功后删除本地 `v*/` 权重，只保留 `.done`；
- **配额保护**：如果某组意外 OOM/报错，队列会记录 `!!! FAILED` 并停下，避免继续烧卡时；修复后重跑同一条命令即可从失败点续跑。

**时间预算**：Tier 1 (22h) + Tier 2 (21h) + Tier 3 (4h) ≈ **47h**，相对 96h 配额留出约 **49h 缓冲**（够你调试 OOM、改超参、补跑失败实验、或开启 32B LoRA 多跑 20h）。这就是“榨干”但不浪费的正确姿势。

**全部跑完，立刻在魔搭控制台点「关闭」AMD 实例。**

---

## 3. 阶段三：NVIDIA 24G (CUDA) 榨干 26 小时——自动评测 + 量化 + 并发压测

1. 启动 **NVIDIA 24G CUDA 实例**，进入 `/mnt/workspace/vlm-docguard-rlvr`（若切实例后本地权重已被清盘，只剩 `.done`，用 `modelscope download` 把需要评测的 checkpoint 拉回来，或直接挂载魔搭仓库目录）。
2. 一键队列（自动发现全部已存在 ckpt → 评测 → AWQ 导出 → vLLM 并发 1/4/8/16/32 压测 → 重画帕累托图）：
   ```bash
   bash scripts/07_run_cuda24g_queue.sh
   # 可选：加 RUN_BF16_SWEEP=1 再测一组 BF16 并发基线对比
   RUN_BF16_SWEEP=1 bash scripts/07_run_cuda24g_queue.sh
   ```
3. 产物：
   - `outputs/eval_summary.json` + `outputs/results_table.md`（Markdown + LaTeX 三线表）
   - `assets/ablation_results.png` / `.pdf`（双栏消融 + 抗幻觉帕累托图）
   - `outputs/autopsy_*.md`（每个模型的 Bad-Case 根因归因报告）
   - `outputs/vllm_bench_awq_c*.json`（并发 1/4/8/16/32 的 QPS、P50/P95 TTFT、TPOT）
4. 把真实数字、SwanLab 公开链接、ModelScope 权重链接填回 `README.md` 并 `git push`。
5. **关闭 NVIDIA 24G 实例！**

---

## 4. 13 组实验速查表（写进简历/技术报告直接用）

| Tier | 实验 | 配置 | 验证的论点 |
| :---: | :--- | :--- | :--- |
| 0 | Base | Qwen2.5-VL-7B-Instruct | 基线格式合规率、OCR F1、幻觉框率 |
| 1 | Exp 1a | 7B LoRA-SFT | 低秩微调在细粒度 OCR + 坐标定位上的上限 |
| 1 | Exp 1b | 7B Full-SFT | 全参放开 Merger+LLM 相比 LoRA 的跨模态增益 |
| 1 | Exp 2a | 7B Full-DPO (HardNeg) | 硬负样本离线偏好对齐上限 |
| 1 | Exp 3a | 7B GRPO 去 Smooth-GIoU | 无空间定位奖励时无依据幻觉显著上升 |
| 1 | Exp 3b | 7B GRPO 去 Length-Reg | 无长度/复读正则会思考坍缩或复读刷分 |
| 1 | Exp 3c | **7B Full-GRPO 4D-RLVR** | **主实验：F1、IoU@0.5、幻觉率 Pareto 最优** |
| 2 | Exp 2b | 7B DPO RandomNeg | 证明结构化硬负样本比随机负样本强 |
| 2 | Exp 3d | 7B GRPO G=16 | 组大小对组内方差与收敛的影响 |
| 2 | Exp 3e | 7B GRPO seed=123 | 多种子稳定性/误差条 |
| 3 | Exp 1c/3f | 3B Full-SFT+GRPO | 小模型高吞吐初筛 vs 7B 兜底路由成本曲线 |
| 3 | Exp 1d/3g | 32B LoRA-SFT+GRPO（可选） | 3B→7B→32B 容量 Scaling 曲线 |
| 3 | Exp 4 | 7B AWQ-INT4 + vLLM | 24G 线上 QPS/TTFT/TPOT 与 BF16 精度保留率 |

---

## 5. 配额与数据安全提醒

- GitHub PAT 发过聊天框的请立即吊销；魔搭 Token 只放环境变量，别提交进仓库；
- 每次跑完大实验立刻 `push_to_modelscope.py` 备份再清本地盘，防止免费工作盘写满导致训练中断；
- 96h AMD 配额不要一次排满 96h：留 30~50h 给 OOM 重跑和调参，才是真正的“榨干”而不是“烧干”。
