# 魔搭免费实例（0元成本）全流程实操手册 (`MODEL_SCOPE_RUNBOOK.md`)

本手册严格对应你的三个魔搭（ModelScope）免费实例资源，确保 **不浪费 1 分钟 GPU 配额、不写爆免费工作盘、网页断开不中断训练**。

---

## 0. 开跑前：先花 5 分钟清理你现有的 GitHub 主页

登录 GitHub 网页端（`github.com/yimiller`），在 **Settings -> Danger Zone -> Change repository visibility -> Make private** 中，将以下拉低资深算法人设的入门/无关仓库**设为 Private（隐藏）**：
- `sft-demo` / `dpo-demo` / `grpo-demo`（0.5B 入门 Notebook，务必隐藏！）
- `Python` / `transformers`（没有任何个人 PR 提交的空 Fork，隐藏或删除）
- `hello` / `fun-skills`（可保留或精简，置顶 Pinned 只留本旗舰项目 `vlm-docguard-rlvr` 和你最硬的 1~2 个工程仓库）

然后在 GitHub 新建公开仓库 `vlm-docguard-rlvr`，在本地 `D:\software\opencode\ccf\i\vlm-docguard-rlvr` 执行：
```powershell
git init
git add .
git commit -m "feat: initial release of VLM-DocGuard-RLVR multimodal post-training suite"
git branch -M main
git remote add origin https://github.com/yimiller/vlm-docguard-rlvr.git
git push -u origin main
```

---

## 1. 阶段一：启动魔搭「CPU 环境（8核 32GB，长期有效）」—— 构造全量数据

> **消耗 GPU 额度：0 分钟**

1. 启动你的 **CPU 免费实例**，打开 Terminal，进入持久化目录 `/mnt/workspace`：
   ```bash
   cd /mnt/workspace
   git clone https://github.com/yimiller/vlm-docguard-rlvr.git
   cd vlm-docguard-rlvr
   ```
2. 一键跑完单元测试 + 构建全量数据集（含自动拉取 `CORD-v2` 真实小票并注入水印/篡改证据框 + 多场景 ID/OOD 测试集）：
   ```bash
   bash scripts/01_prepare_data_cpu.sh
   ```
3. 确认 `/mnt/workspace/vlm-docguard-rlvr/data/processed/` 下生成了 `sft_train.jsonl`、`dpo_train.jsonl`、`grpo_train.jsonl`、`test_eval.jsonl` 以及 `images/` 图片目录（因为魔搭的 `/mnt/workspace` 在切换 CPU / AMD GPU / NVIDIA GPU 实例时是**同一个挂载云盘**，切实例后数据直接就在，不用重复下载！）。
4. 关闭 CPU 实例。

---

## 2. 阶段二：启动魔搭「AMD GPU 环境（192G 显存，ROCm 7.2）」—— 全参数训练

> **预计消耗额度：约 20 ~ 32 小时（你剩余 96 小时 53 分，极其充裕）**

1. 启动 **AMD GPU 192G 实例**，打开 Terminal：
   ```bash
   cd /mnt/workspace/vlm-docguard-rlvr
   pip install -e .
   pip install swanlab -U
   swanlab login   # 填入你的 SwanLab API Key，保留公开训练曲线链接贴到简历/README！
   ```
2. **先跑 3 分钟冒烟测试（5 个 step）**，确认 ROCm `sdpa` 注意力、192G 显存占用与 4D Reward 插件完全正常：
   ```bash
   SMOKE_TEST=1 MODE=full bash scripts/02_train_sft_rocm192g.sh
   SMOKE_TEST=1 ABLATION=full_4d bash scripts/04_train_grpo_rocm192g.sh
   rm -rf outputs/smoke_*
   ```
3. **开启 `tmux` 后台防断连运行正式实验**（每训完一个模型，立刻用 `push_to_modelscope.py` 内网秒传到你的魔搭账号 `fanyib` 下备份，防本地磁盘满）：
   ```bash
   tmux new -s docguard
   export MODELSCOPE_API_TOKEN="你的魔搭SDK_Token"

   # Exp 1a: LoRA-SFT 对比基线 (~1.5h)
   MODE=lora bash scripts/02_train_sft_rocm192g.sh

   # Exp 1b: 7B 全参数 SFT 冷启动 (~2.5h)
   MODE=full bash scripts/02_train_sft_rocm192g.sh
   SFT_BEST="$(ls -td outputs/sft_full/v*/checkpoint-* | head -n 1)"
   python scripts/push_to_modelscope.py --checkpoint-dir "${SFT_BEST}" --repo-id fanyib/Qwen2.5-VL-7B-DocGuard-SFT --private

   # Exp 2: 7B 全参数 DPO (~2.5h)
   SFT_CKPT="${SFT_BEST}" bash scripts/03_train_dpo_rocm192g.sh
   DPO_BEST="$(ls -td outputs/dpo_full/v*/checkpoint-* | head -n 1)"
   python scripts/push_to_modelscope.py --checkpoint-dir "${DPO_BEST}" --repo-id fanyib/Qwen2.5-VL-7B-DocGuard-DPO --private

   # Exp 3a (消融实验：去掉 Smooth-GIoU 视觉定位奖励, ~6h)
   SFT_CKPT="${SFT_BEST}" ABLATION=no_giou bash scripts/04_train_grpo_rocm192g.sh
   GRPO_NOGIOU_BEST="$(ls -td outputs/grpo_no_giou/v*/checkpoint-* | head -n 1)"
   python scripts/push_to_modelscope.py --checkpoint-dir "${GRPO_NOGIOU_BEST}" --repo-id fanyib/Qwen2.5-VL-7B-DocGuard-GRPO-NoGIoU --private --delete-local

   # Exp 3b (主实验：完整 4D-RLVR 全参数 GRPO, ~6h)
   SFT_CKPT="${SFT_BEST}" ABLATION=full_4d bash scripts/04_train_grpo_rocm192g.sh
   GRPO_BEST="$(ls -td outputs/grpo_full_4d/v*/checkpoint-* | head -n 1)"
   python scripts/push_to_modelscope.py --checkpoint-dir "${GRPO_BEST}" --repo-id fanyib/Qwen2.5-VL-7B-DocGuard-RLVR
   ```
4. **训练全部完成后，立刻回到魔搭控制台点击「关闭」停止 AMD 192G 实例！**

---

## 3. 阶段三：启动魔搭「NVIDIA GPU 环境（24G CUDA）」—— 评测、AWQ量化与 `vLLM` 压测

> **预计消耗额度：约 3 ~ 5 小时（你剩余 26 小时 22 分）**

1. 启动 **NVIDIA 24G CUDA 实例**，进入 `/mnt/workspace/vlm-docguard-rlvr`：
   ```bash
   CKPT_LORA_SFT=outputs/sft_lora_merged \
   CKPT_FULL_SFT="$(ls -td outputs/sft_full/v*/checkpoint-* | head -n 1)" \
   CKPT_FULL_DPO="$(ls -td outputs/dpo_full/v*/checkpoint-* | head -n 1)" \
   CKPT_GRPO_NOGIOU="fanyib/Qwen2.5-VL-7B-DocGuard-GRPO-NoGIoU" \
   CKPT_FULL_GRPO="$(ls -td outputs/grpo_full_4d/v*/checkpoint-* | head -n 1)" \
   RUN_AWQ_EXPORT=1 \
   bash scripts/05_eval_and_vllm_cuda24g.sh
   ```
2. 拉起 `vLLM` 服务测出真实线上并发 QPS 与首字延迟 TTFT：
   ```bash
   # 终端 1：启动 AWQ-INT4 量化后模型（24G 显存轻松高并发）
   vllm serve outputs/grpo_full_awq_int4 --served-model-name docguard-7b-awq --max-model-len 4096 --port 8000

   # 终端 2：执行 8 并发流式压测
   python -m docguard.eval.benchmark_vllm \
     --base-url http://127.0.0.1:8000/v1 \
     --model docguard-7b-awq \
     --dataset data/processed/test_eval.jsonl \
     --concurrency 8 \
     --report-json outputs/vllm_bench_awq.json
   ```
3. 将自动生成的真实指标表 `outputs/results_table.md`、帕累托对比图 `assets/ablation_results.png`、Bad Case 归因报告 `outputs/autopsy_*.md` 和你的 **SwanLab 公开实验面板链接 + ModelScope 开源模型链接** 填回 `README.md`，`git push` 上线！
4. **记得关闭 NVIDIA 24G 实例！**
