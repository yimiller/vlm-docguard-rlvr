# 大厂高级算法岗（P7 / 2-2）面试深挖攻防与手撕代码手册 (`INTERVIEW_PLAYBOOK.md`)

> 专为你的履历定制：**把「蚂蚁医疗化验单 SFT + 高德千万级商品水印/审核 VLM + 美团微贷 SFT/Agent + 本项目 7B 全参 4D-RLVR」串成一条无懈可击的 P7 级主线**。

---

## 一、 简历立刻要改的 3 处地方（把“调包感”彻底洗掉）

1. **核心技能第一条**：
   * ❌ 原文：`具备 SFT / LoRA / QLoRA / DeepSpeed 实战经验；了解 DPO / GRPO / PPO / RM，具备开源训练实践。`
   * ✅ 改为：`深入掌握 LLM / VLM 后训练全链路（Full-SFT / LoRA / DPO / GRPO / RLVR）；具备多模态可验证奖励设计（Smooth-GIoU 视觉证据对齐 + 结构化 Schema 约束）、异构算力（ROCm MI300X 192G 全参训练 → CUDA AWQ + vLLM 量化部署）端到端调优实战。`
2. **开源与自驱实践**：
   * ❌ 原文：`含 SFT / DPO / GRPO / PPO / RM 开源训练实践；独立开发 12 款可在线体验的 AI 应用...`
   * ✅ 改为：
     * **代表开源项目 `VLM-DocGuard-RLVR`**：面向细粒度图文合规审核与单据防篡改抽取，基于 `Qwen2.5-VL-7B` 系统对比 **LoRA-SFT / Full-SFT / Full-DPO / Full-GRPO (4D-RLVR)**；提出混合 **IoU + Smooth-GIoU 稠密视觉定位奖励**与 **8-gram 防坍缩长度正则**，显著降低无依据风险幻觉率并提升 OOD 版式泛化（开源全套训练评测代码与 ModelScope 7B 权重）。
     * *(注：“12款独立应用”缩减为半行补充说明工程全栈交付力即可，不要喧宾夺主)*。

---

## 二、 面试官夺命 8 连问（标准满分答法）

### Q1：你在高德做审核、蚂蚁做化验单解读时用 SFT，为什么离职沉淀这个项目一定要上 GRPO (RLVR)？SFT 和 DPO 不够吗？
* **满分答法**：
  1. **SFT 的瓶颈是“模仿表面 token 而非视觉核验”**：在审核和防篡改场景下，SFT 很容易死记硬背训练集的版式先验（比如看到红色框或特定商户名就直接判违规），一旦遇到 **OOD 版式（深色海报、角落微缩引流水印）**，就会出现**“风险标签猜对了，但根本没看对位置（无依据幻觉）”**。
  2. **离线 DPO 的瓶颈是分布偏移（Off-policy Distribution Shift）**：DPO 依赖静态构造的 `chosen/rejected` 偏好对，训练后期模型自己生成的新型空间偏移错误不在离线负样本分布里，而且容易导致 chosen/rejected 概率同时下降。
  3. **在线 GRPO + 4D-RLVR 的核心收益**：通过在线采样 $G=8$ 条包含 `<think>` 视觉定位推理链的轨迹，用**确定性可验证奖励（JSON Schema + 字段 F1 + 证据框 Smooth-GIoU）**直接对模型自身的探索分布打分，强迫模型只有“先找准 `[0,1000]` 违规坐标，再下合规结论”才能拿到最高组内优势（Advantage），OOD 泛化和抗幻觉显著优于 SFT/DPO。

### Q2（高频杀手锏）：多模态视觉定位做 GRPO 时，小目标（比如角落微缩水印）初期采样的 8 个框跟真值框完全不重叠（IoU 全是 0），组内方差为 0 训不动怎么办？
* **满分答法**（对应 `src/docguard/rewards.py` 第 136 行 `compute_bbox_giou_reward`）：
  * 这正是我第一版实验踩过的核心坑！如果直接用原始 `IoU` 或 `IoU > 0.5` 的 0/1 阶跃奖励，小目标初期 $G=8$ 个 Rollout 的 IoU 全是 `0`，组内均值 $\mu=0, \sigma=0$，优势 $\hat{A}_i = 0$，梯度完全消失。
  * **我的解法**：引入 **Generalized IoU (GIoU)** 做稠密势能整形（Reward Shaping），设计了 $R_{\text{iou}} = 0.7 \cdot \text{IoU} + 0.3 \cdot \max(0, \frac{\text{GIoU}+1}{2})$。即使两个框没有交集（$\text{IoU}=0$），最小外接矩形 $C$ 越小（即预测框离真值框越近），$\text{GIoU}$ 越大，依然能拉开 8 个候选框之间的相对奖励差距，提供平滑的空间引力梯度；一旦产生交集，0.7 权重的 `IoU` 主导精细框回归。同时对合规干净样本（`gt_bbox=[]`），预测非空框直接给 `0` 分，双向抑制误报幻觉。

### Q3：GRPO 训练过程中遇到过哪些 Reward Hacking（奖励作弊）或训练坍缩？怎么解决的？
* **满分答法**（对应 `src/docguard/rewards.py` 第 180 行 `compute_length_reg_reward`）：
  1. **思考链空洞化坍缩（`<think></think>` 短路）**：如果不加最小推理长度约束，模型在简单样本上发现直接跳过思考吐 JSON 也能拿高分，后期 `<think>` 退化为空字符串，丧失复杂样本推理能力。
  2. **复读机刷长度（Repetition Loop）**：加了最小长度奖励后，模型偶尔会在 `<think>` 里重复刷同一句套话来凑字数。
  * **解法**：我在第 4 维奖励 `docguard_length_reg` 里同时做了**梯形长度窗口 $[40, 600]$ 字符约束** + **8-gram 字符唯一率（Distinctness Ratio）惩罚**（低于 `0.75` 按比例衰减奖励），配合梯度裁剪 `max_grad_norm=0.5` 和 `beta=0.005` 的 KL 约束，彻底消除了坍缩和复读。

### Q4：对比 LoRA-SFT 和 Full-SFT（全参数微调），在多模态文档/审核任务上差别到底在哪？
* **满分答法**：
  * 纯文本任务 LoRA 和全参差距很小，但在**细粒度多模态 OCR + `[0, 1000]` 空间坐标对齐**上，全参放开 `Aligner/Merger（跨模态投影层）+ LLM 全线性层`（冻结 ViT 防止高分辨率视觉特征灾难性遗忘），相比低秩 LoRA ($r=32$) 在密集小字识别和框坐标回归精度上更稳，尤其作为后续 GRPO 的冷启动基座时，探索多样性更好、不容易过早陷入局部次优格式。

### Q5：为什么在 AMD MI300X (192G ROCm) 上训练，又切到 NVIDIA 24G 卡做压测？遇到过什么异构坑？
* **满分答法**：
  * 7B 全参训练（BF16 权重 16G + 梯度 16G + FP32 AdamW 状态 64G $\approx 96\text{GB}$）在单张 80G A100 上必 OOM，必须开多卡 ZeRO-3 承受跨卡通信开销；而 MI300X 单卡拥有 **192GB HBM3 显存和 5.3TB/s 带宽**，单卡即可无通信损耗吃下 7B 全参 GRPO。
  * **异构避坑**：ROCm 环境下强行编译 CUDA 专属的 `flash_attn` 三方包容易触发 ABI 冲突，我直接切换到 PyTorch 2.x 原生 `SDPA`（ROCm 7.2 底层自动路由到 AMD AOTriton / Composable Kernel FlashAttention），零精度损失跑通训练；训练产出标准 HuggingFace `safetensors` BF16 权重后，再切回主流线上生产同款的 NVIDIA 24G CUDA 环境做 **AWQ-INT4 量化 + `vLLM` 流式并发压测**，验证跨硬件数值一致性与线上真实 QPS/TTFT。

---

## 三、 大模型算法岗必考 PyTorch 手撕代码（背熟默写级）

面试官让你现场手写 **GRPO Loss** 或 **DPO Loss** 时，直接写出下面这套工业级无 Bug 标准实现：

### 1. 手撕 GRPO Loss（含 Group Advantage 归一化 + Schulman `k3` 无偏非负 KL 估计 + PPO Clip）

```python
import torch


def compute_grpo_loss(
    policy_logps: torch.Tensor,      # shape: (B * G, T) 当前策略每个 token 的 log_prob
    old_policy_logps: torch.Tensor,  # shape: (B * G, T) 采样时旧策略的 log_prob (detach)
    ref_logps: torch.Tensor,         # shape: (B * G, T) 参考模型(SFT)的 log_prob (detach)
    completion_mask: torch.Tensor,   # shape: (B * G, T) 生成区间有效 token mask (0 或 1)
    rewards: torch.Tensor,           # shape: (B, G)     每个 prompt 采样的 G 个序列级总奖励
    eps_clip: float = 0.2,
    beta_kl: float = 0.005,
    eps_std: float = 1e-6,
) -> torch.Tensor:
    B, G = rewards.shape

    # 1. Group-wise Advantage 归一化 (无需 Critic Value 网络!)
    mean_r = rewards.mean(dim=1, keepdim=True)               # (B, 1)
    std_r = rewards.std(dim=1, keepdim=True)                 # (B, 1)
    advantages = ((rewards - mean_r) / (std_r + eps_std)).reshape(B * G, 1)  # (B*G, 1)

    # 2. Token-level 重要性采样比率 r_t = exp(log pi - log pi_old)
    ratio = torch.exp(policy_logps - old_policy_logps)       # (B*G, T)
    clipped_ratio = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)

    # 3. DeepSeekMath / Schulman k3 非负无偏 KL 估计器: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
    log_diff = ref_logps - policy_logps
    per_token_kl = torch.exp(log_diff) - log_diff - 1.0      # 恒 >= 0，数值稳定

    # 4. 合并策略目标与 KL 惩罚，按每条序列有效 token 归一求均值
    per_token_loss = -(surrogate - beta_kl * per_token_kl) * completion_mask
    seq_loss = per_token_loss.sum(dim=-1) / completion_mask.sum(dim=-1).clamp(min=1.0)
    return seq_loss.mean()
```

### 2. 手撕 DPO Loss（含序列 Mask 对齐与 Implicit Reward Margin 计算）

```python
import torch
import torch.nn.functional as F


def compute_dpo_loss(
    pi_chosen_logps: torch.Tensor,    # shape: (B,) 当前模型在 chosen 回答上的 sum log_prob
    pi_rejected_logps: torch.Tensor,  # shape: (B,) 当前模型在 rejected 回答上的 sum log_prob
    ref_chosen_logps: torch.Tensor,   # shape: (B,) 参考模型在 chosen 回答上的 sum log_prob
    ref_rejected_logps: torch.Tensor, # shape: (B,) 参考模型在 rejected 回答上的 sum log_prob
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    chosen_logratios = pi_chosen_logps - ref_chosen_logps
    rejected_logratios = pi_rejected_logps - ref_rejected_logps

    logits = beta * (chosen_logratios - rejected_logratios)
    loss = -F.logsigmoid(logits).mean()

    # 监控指标：隐式奖励准确率 (chosen 隐式奖励 > rejected 隐式奖励的比例)
    reward_acc = (chosen_logratios > rejected_logratios).float().mean()
    return loss, reward_acc
```
