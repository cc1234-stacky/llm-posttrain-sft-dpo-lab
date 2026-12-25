# RL / MDP / PPO / DPO 数学推导与面试高频手撕手册

> 本手册配合本仓库真实 RTX 4060 GPU `SFT → DPO` 实验编写，聚焦大模型后训练与机器人强化学习面试最常追问的完整推导链路。

---

## 1. 马尔可夫决策过程（MDP）与贝尔曼方程

定义五元组 $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$：
- 状态 $s_t \in \mathcal{S}$，动作 $a_t \in \mathcal{A}$，转移概率 $P(s_{t+1} \mid s_t, a_t)$，奖励 $r_t = R(s_t, a_t)$，折扣因子 $\gamma \in [0, 1)$。
- 策略 $\pi(a \mid s)$，回报 $G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}$。

### 值函数与贝尔曼期望方程
$$V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s] = \sum_{a} \pi(a\mid s)\left[R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V^\pi(s')\right]$$
$$Q^\pi(s, a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a] = R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V^\pi(s')$$
- 优势函数（Advantage）：$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$，度量“当前动作比策略平均水平好多少”，满足 $\mathbb{E}_{a \sim \pi}[A^\pi(s, a)] = 0$。

### 贝尔曼最优方程
$$V^*(s) = \max_a \left[R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V^*(s')\right]$$
在 LLM 对话生成中：状态 $s_t = (x, y_{<t})$（prompt + 已生成 token），动作 $a_t = y_t$（下一个 token），转移确定性拼接，$R$ 通常只在 EOS 处给出（稀疏奖励）。

---

## 2. 策略梯度定理（Policy Gradient Theorem）与 REINFORCE

目标函数：$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)] = \int p_\theta(\tau) R(\tau)\,d\tau$。

### Log-Derivative Trick 推导
$$\nabla_\theta J(\theta) = \int \nabla_\theta p_\theta(\tau) R(\tau)\,d\tau = \int p_\theta(\tau) \nabla_\theta \log p_\theta(\tau) R(\tau)\,d\tau = \mathbb{E}_{\tau \sim \pi_\theta}\left[\nabla_\theta \log p_\theta(\tau) R(\tau)\right]$$
展开轨迹概率 $p_\theta(\tau) = \rho_0(s_0)\prod_t \pi_\theta(a_t \mid s_t) P(s_{t+1} \mid s_t, a_t)$：
环境转移 $P(s_{t+1}\mid s_t, a_t)$ 与 $\theta$ 无关，取对数求梯度后直接消去：
$$\nabla_\theta \log p_\theta(\tau) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

### 引入基线 $b(s_t)$ 降方差（无偏性证明）
因为 $\mathbb{E}_{a_t \sim \pi_\theta}\left[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, b(s_t)\right] = b(s_t) \sum_{a_t} \nabla_\theta \pi_\theta(a_t \mid s_t) = b(s_t)\nabla_\theta(1) = 0$，减去任意只依赖 $s_t$ 的基线 $b(s_t)$（通常选 $V_\phi(s_t)$）不改变期望但大幅降低梯度方差：
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) A^{\pi_\theta}(s_t, a_t)\right]$$

---

## 3. 广义优势估计（GAE, $\lambda$-Return）

定义单步 TD 残差：
$$\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$$
定义 $k$ 步优势估计：
$$\hat{A}_t^{(k)} = \sum_{l=0}^{k-1} \gamma^l \delta_{t+l}^V$$
对所有 $k$ 步估计做几何加权平均（权重 $(1-\lambda)\lambda^{k-1}$），化简得到 **GAE**：
$$\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}^V = \delta_t^V + \gamma\lambda \hat{A}_{t+1}^{\text{GAE}(\gamma,\lambda)}$$
- $\lambda = 0$：退化为 $\delta_t^V$（低方差、高偏差）。
- $\lambda = 1$：退化为蒙特卡洛 $G_t - V(s_t)$（无偏、高方差）。
- 工程常用：$\gamma = 0.99 \sim 1.0,\ \lambda = 0.95$。

---

## 4. 从 TRPO 到 PPO Clipped Surrogate

重要性采样比率：$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$。

TRPO 在 KL 信赖域 $\mathbb{E}[D_{\text{KL}}(\pi_{\theta_{\text{old}}} \| \pi_\theta)] \le \delta$ 下最大化代理目标，但二阶 Fisher 共轭梯度实现复杂。PPO 用一阶裁剪目标直接约束更新步长：
$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$
- 当 $\hat{A}_t > 0$（好动作）：若 $r_t(\theta) > 1+\epsilon$，梯度被裁剪为 0，防止策略过度拉高该动作概率。
- 当 $\hat{A}_t < 0$（坏动作）：若 $r_t(\theta) < 1-\epsilon$，梯度被裁剪为 0，防止过度压低。
- **RLHF-PPO 的 4 模型显存开销**：Actor（可训）、Critic（可训）、Reference（冻结，算 KL 惩罚）、Reward Model（冻结，打分）。这正是显存受限场景优先考虑 DPO/GRPO 的工程原因。

---

## 5. DPO（Direct Preference Optimization）完整推导

### 第 1 步：KL 正则化 RLHF 目标
$$\max_{\pi_\theta} \ \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot|x)}\big[r(x,y)\big] - \beta\, \mathbb{D}_{\text{KL}}\big(\pi_\theta(y|x)\,\|\,\pi_{\text{ref}}(y|x)\big)$$

### 第 2 步：推导闭式最优策略 $\pi^*$
将目标函数写成负 KL 形式（固定 $x$）：
$$\mathbb{E}_{y\sim \pi}\left[\log \frac{\pi(y|x)}{\pi_{\text{ref}}(y|x)\exp\left(\frac{1}{\beta}r(x,y)\right)}\right] = \mathbb{D}_{\text{KL}}\big(\pi(y|x)\,\|\,\pi^*(y|x)\big) - \log Z(x)$$
其中配分函数 $Z(x) = \sum_y \pi_{\text{ref}}(y|x)\exp\left(\frac{1}{\beta}r(x,y)\right)$ 与策略 $\pi$ 无关。因此全局最小化 KL 当且仅当：
$$\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$

### 第 3 步：反解奖励函数（隐式奖励）
两边取对数并移项：
$$r(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$

### 第 4 步：代入 Bradley-Terry 偏好模型，消去 $Z(x)$
Bradley-Terry 假设偏好概率为：
$$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)$$
代入 $r(x, y_w) - r(x, y_l)$ 时，**同一 prompt $x$ 对应的配分函数项 $\beta \log Z(x)$ 精确相消！**
$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)}$$

### 第 5 步：最大似然得到 DPO 损失函数
$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)\sim \mathcal{D}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$
定义隐式奖励 $\hat{r}_\theta(x,y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$，则：
$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\,\mathbb{E}\Big[\underbrace{\sigma(\hat{r}_\theta(x,y_l) - \hat{r}_\theta(x,y_w))}_{\text{错误排序越大，权重越高}}\big(\nabla_\theta \log \pi_\theta(y_w|x) - \nabla_\theta \log \pi_\theta(y_l|x)\big)\Big]$$

---

## 6. DPO vs PPO vs GRPO 横向对比

| 维度 | PPO (RLHF) | DPO | GRPO |
| :--- | :--- | :--- | :--- |
| 所需模型数 | 4（Actor/Critic/Ref/RM） | 2（LoRA 下共享底座 = 1） | 2 + 可验证奖励函数/RM |
| 在线/离线 | On-policy 在线采样 | Off-policy 离线偏好对 | On-policy 组采样 |
| 优势基线 | 独立 Critic 网络 | 无需 Critic（直接比对 $y_w, y_l$） | 同 prompt 组内奖励均值/标准差 |
| 常见痛点 | 超参敏感、显存高、训练不稳 | 长度偏差、分布偏移、双降（likelihood displacement） | 依赖可验证 reward（数学/代码） |

---

## 7. 面试高频追问快答

1. **为什么 DPO 训练中 `chosen` 和 `rejected` 的 log-prob 有时会同时下降？**
   - 梯度只约束差值 $\hat{r}(y_w) - \hat{r}(y_l)$；当两者词元高度相似时，压低 $y_l$ 会连带把 $y_w$ 一起压低（likelihood displacement）。工程缓解：降低 lr、加小权重 NLL/SFT 正则项（RPO）、提升偏好对区分度。
2. **为什么本实验用 SFT → 合并权重 → LoRA DPO？**
   - 先让模型学会三段式格式与领域术语（减小初始 KL 偏移），再在其上用 PEFT LoRA 做 DPO，`ref_model=None` 可复用合并后的 SFT 底座，显存开销极低且参考分布严格为 $\pi_{\text{SFT}}$。
3. **DPO 里的 $\beta$ 怎么选？**
   - $\beta$ 控制偏离 $\pi_{\text{ref}}$ 的惩罚强度：$\beta$ 过小容易过度偏离参考分布、产生胡言乱语/长度爆炸；$\beta$ 过大更新保守、对齐收益弱。工程常从 `0.1` 起步，结合 `rewards/margins` 与 eval bad case 调节。
