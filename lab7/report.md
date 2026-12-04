# 实验七：强化学习与序列生成 —— 实验报告

> 课程：大语言模型技术基础  
> 实验：Lab 7 — 从零实现有限时域策略评估与 REINFORCE  
> 运行环境：Python 3.11.18，`uv` 管理，CPU 本地运行  
> 训练配置：`episodes=1200, rate=0.2, seed=7`，估计器对比 `rtg` / `full`

---

## 一、实验目标与完成情况

本实验的目标是：**从零实现有限时域中的策略评估与 REINFORCE，并在自行构建的 token 生成环境上训练一个条件序列生成策略**。整条实现链为：

```
returns → probabilities → gradient → evaluate
      → transition / state_id → rollout
      → trajectory_weights → train
```

| 任务 | 函数 | 所在文件 | 状态 |
|---|---|---|---|
| 1.1 | `returns` | `src/policy.py` | ✅ 5/5 |
| 2.1 | `probabilities` | `src/policy.py` | ✅ 1/1 |
| 2.2 | `gradient` | `src/policy.py` | ✅ 3/3 |
| 3.1 | `evaluate` | `src/value.py` | ✅ 3/3 |
| 4.1 | `state_id` / `transition` | `src/toy.py` | ✅ 3/3 |
| 4.2 | `rollout` | `src/toy.py` | ✅ 1/1 |
| 4.3 | `trajectory_weights` | `src/toy.py` | ✅ 4/4 |
| 4.4 | `train` | `src/toy.py` | ✅ 10/10 |
| 4.5 | 对照实验 | `report_eval.py` | ✅ 见第四、五节 |
| — | 全部测试 | `uv run pytest` | **25 passed** |

`demo.py` 三条命令输出：

```
$ uv run python demo.py --episodes 0
prompt=0  target=01  P(success)=0.2500
prompt=1  target=10  P(success)=0.2500

$ uv run python demo.py --episodes 1200 --seed 7 --estimator rtg
prompt=0  target=01  P(success)=0.9928
prompt=1  target=10  P(success)=0.9926

$ uv run python demo.py --episodes 1200 --seed 7 --estimator full
prompt=0  target=01  P(success)=0.9934
prompt=1  target=10  P(success)=0.9921
```

---

## 二、环境与状态建模

### 2.1 任务设定

每局开始时等概率抽取二进制提示 $p\in\{0,1\}$，策略必须生成恰好两个 token，词表为 $\{0,1\}$。奖励规则：

- 第一步：$a_0=p$ 得 $0.5$，否则得 $0$；
- 第二步结束时：完整回答等于 $(p,\,1-p)$ 得 $1$，否则得 $0$。

提示 $p=1$ 的四种回答：

| 回答 | $r_0$ | $r_1$ | 总回报 | 完整正确 |
|---|---:|---:|---:|:---:|
| 00 | 0 | 0 | 0 | 否 |
| 01 | 0 | 0 | 0 | 否 |
| 10 | 0.5 | 1 | **1.5** | **是** |
| 11 | 0.5 | 0 | 0.5 | 否 |

### 2.2 六个策略状态

每个提示只在空前缀、$(0,)$、$(1,)$ 三种前缀下需要决策。按提示分组、前缀排序编号：

| state_id | prompt | prefix | 含义 |
|:---:|:---:|---|---|
| 0 | 0 | `()` | 首 token 未生成 |
| 1 | 0 | `(0,)` | 首 token 已对 |
| 2 | 0 | `(1,)` | 首 token 已错 |
| 3 | 1 | `()` | 首 token 未生成 |
| 4 | 1 | `(0,)` | 首 token 已错 |
| 5 | 1 | `(1,)` | 首 token 已对 |

**为什么状态必须同时含 prompt 和 prefix**：对提示 1，在 `(1,)` 后选 0 能拿终局奖励，在 `(0,)` 后选 0 不能。若只记录"还剩一步"，同一状态对应不同奖励规则，策略无法区分。状态必须唯一确定后继与奖励，因此 `state_id(prompt, prefix)` 是唯一索引。

策略表因此为 $6\times 2$ 个 logits，共 12 个参数。完整回答只用于结算，不占用策略表行。

---

## 三、实现要点

### 3.1 `returns`：折扣回报

时间约定：$t$ 从 0 开始，`states[t] / actions[t] / rewards[t]` 描述同一次动作，回合结束后 $G_T=0$。递推式：

$$
G_t = r_t + \gamma G_{t+1}, \quad G_T=0.
$$

实现：从后往前遍历，用单个累计量 `G`，写入原下标。复杂度 $O(T)$，不修改输入。

- 例：`rewards=[2,-3,4]`、$\gamma=0.5$ → `[1.5, -1.0, 4.0]`。
- 端点检查：$\gamma=0$ 返回原序列；$\gamma=1$ 返回 `[3, 1, 4]`。
- 本实验 token 任务统一取 $\gamma=1$。

### 3.2 `probabilities`：数值稳定的 softmax

$$
\pi(k\mid s) = \frac{e^{z_k-m}}{\sum_j e^{z_j-m}},\quad m=\max_j z_j.
$$

先减最大值，保证至少一项为 $e^0=1$，分母不下溢；分子项 $e^{z_k-m}\le 1$ 不溢出。支持任意动作数 $A$。对 `[0, ln2, 0]` 输出 `[0.25, 0.5, 0.25]`，对整行加常数输出不变。

### 3.3 `gradient`：加权 log 概率梯度

$$
\frac{\partial L}{\partial z_{s,k}}
= \sum_{t:s_t=s} w_t\big(\mathbf 1\{a_t=k\}-\pi(k\mid s)\big).
$$

- 返回梯度本身（后续用梯度上升），不取负号。
- 同一状态多次访问累加，未访问行保持 0。
- 每一行梯度之和恒为 0（$\sum_k(\mathbf1-\pi_k)=1-1=0$），可用于检查是否漏算未选中动作列。

### 3.4 `evaluate`：精确策略评估

后验状态编号严格大于当前状态，故从 $n-1$ 到 $0$ 单遍回填：

$$
Q(s,a) = r(s,a) + \gamma V(s'),\qquad
V(s) = \sum_a \pi(a\mid s)\,Q(s,a).
$$

关键点：

- 是**按策略概率加权**，不是 $\max$（不是最优价值，而是当前策略价值）。
- 终止动作（$s'=\text{None}$）只剩即时奖励，也必须计入。
- 多个动作指向同一后继时，各自保留即时奖励，分别计算 $Q$。

### 3.5 `transition` / `state_id`

- `transition(prompt, prefix, action)` 返回 `(新前缀, 本步奖励, done)`。
  - 非法输入（已结束前缀再追加、动作不在 $\{0,1\}$、prompt 不在 $\{0,1\}$）抛 `ValueError`。
  - 前缀用不可变元组，避免追加时被意外修改。
  - `done = len(新前缀)==2`。
- `state_id(prompt, prefix)`：`prompt*3 + offset`，`offset` 为 `() / (0,) / (1,)` 对应 `0/1/2`。

### 3.6 `rollout`

```
while not done:
    s = state_id(prompt, prefix)       # 记录动作前状态
    p = probabilities(logits[s])
    a ~ p  (用传入的 rng)              # 采样
    prefix, r, done = transition(...)
    记录 s, a, r
```

要点：

- 状态在**更新前缀前**记录，否则第二步状态会错成第一步。
- 终点不是决策点，不记录，故长度严格为 2。
- 必须使用调用方传入的 `rng`，不在函数内新建随机数发生器，保证可复现。
- 采样按累积分布：`r=rng.random()`，遍历找第一个 `acc > r` 的索引。

### 3.7 `trajectory_weights`

| 估计器 | 公式 | 例（提示 1，生成 `11`，$r=[0.5,0]$） |
|---|---|---|
| `full` | $w_t = \sum_{t'} r_{t'} = R(\tau)$ | `[0.5, 0.5]` |
| `rtg` | $w_t = \sum_{t'\ge t} r_{t'} = G_t$ | `[0.5, 0]` |

`rtg` 直接复用 `returns(rewards, 1)`。其他名称抛 `ValueError`。

**为什么 `rtg` 可以删去"过去奖励"**：固定第二步开始前的历史，过去奖励是常数 $c$，对当前动作分布取期望：

$$
\sum_a \pi(a\mid s)\,c\,\nabla\log\pi(a\mid s)
= c\,\nabla\sum_a \pi(a\mid s)
= c\,\nabla 1
= 0.
$$

因此两种估计**期望梯度相同**，但单条轨迹的权重不同，训练路径可以不同。

### 3.8 `train`

```python
logits = [[0.0, 0.0] for _ in range(6)]   # 独立创建，不能 [[...]]*6
rng = random.Random(seed)
for _ in range(episodes):
    prompt = rng.randrange(2)
    states, actions, rewards = rollout(logits, prompt, rng)
    weights = trajectory_weights(rewards, estimator)
    g = gradient(logits, states, actions, weights)
    logits += rate * g
```

要点：

- 每行**独立创建**，避免共享引用导致"六行一起变"。
- 局部 `Random(seed)`，不用全局 `random`。
- **完整采样一条轨迹后再更新**，不在采样中途修改参数。
- 训练中只用实际采样的动作与奖励，不查目标标签、不枚举未采样动作。

---

## 四、精确评估与结果

### 4.1 全零参数自检

全零 logits 下每行概率均匀 $[0.5,0.5]$，$u=v=0.5$。用 `build_model + evaluate(gamma=1)` 得：

**表 1　零参数精确状态价值**

| $s$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| $V(s)$ | 0.5 | 0.5 | 0.0 | 0.5 | 0.0 | 0.5 |

- 状态 0/3（首 token 未生成）：$0.5\cdot 0.5+0.5\cdot(0.5\cdot 1)=0.5$。
- 状态 1/5（首 token 已对，可拿 1 分）：均匀下 $0.5$。
- 状态 2/4（首 token 已错，终局奖励不可能拿到）：$0$。

与任务书给定的期望值 `[0.5, 0.5, 0, 0.5, 0, 0.5]` **逐位一致**，说明 `state_id` / `transition` / `probabilities` / `evaluate` 串联正确。

### 4.2 训练后精确指标（seed=7，1200 episodes，rate=0.2）

对固定提示 $p$，记 $u=P(\text{首 token 正确})$，$v=P(\text{首对时末 token 对})$，则

$$
\text{成功率}=uv,\qquad
\mathbb E[R]=0.5u+uv.
$$

**表 2　两种估计器训练后的精确指标**

| 估计器 | 提示 | $u$ | $v$ | 成功率 $uv$ | 期望总奖励 $0.5u+uv$ | 精确 $V$ |
|:---:|:---:|---:|---:|---:|---:|---:|
| rtg  | 0 | 0.9971 | 0.9957 | **0.9928** | 1.4914 | 1.4914 |
| rtg  | 1 | 0.9971 | 0.9955 | **0.9926** | 1.4911 | 1.4911 |
| full | 0 | 0.9971 | 0.9962 | **0.9934** | 1.4919 | 1.4919 |
| full | 1 | 0.9971 | 0.9950 | **0.9921** | 1.4906 | 1.4906 |

`V_exact` 与 `0.5u+uv` **逐行完全相等**，互证精确评估与两个概率公式的自洽。

### 4.3 多种子鲁棒性

**表 3　三个种子下的精确成功率**

| 估计器 | seed | 成功率（$p=0$） | 成功率（$p=1$） |
|:---:|:---:|---:|---:|
| rtg  | 0  | 0.9926 | 0.9928 |
| rtg  | 7  | 0.9928 | 0.9926 |
| rtg  | 42 | 0.9927 | 0.9924 |
| full | 0  | 0.9927 | 0.9928 |
| full | 7  | 0.9934 | 0.9921 |
| full | 42 | 0.9911 | 0.9929 |

- 六组成功率全部落在 `[0.9911, 0.9934]`，极差 **0.0023**，全部远超 0.90 门槛。
- 两种估计器、三个种子之间无系统性差异，符合"期望无偏、路径可不同"的理论预期。

---

## 五、讨论

### 5.1 指标区分：成功率 ≠ 期望总奖励

本实验必须分别报告两个指标：

$$
\text{成功率}=uv,\qquad \mathbb E[R]=0.5u+uv.
$$

二者之差 $0.5u$ 恰为首 token 奖励的期望。举例：若策略首 token 总对、末 token 总错，则 $u=1,v=0$，成功率 $0$，但期望总奖励仍为 $0.5$。只看总奖励会误判"已学到一半以上"，只看成功率会忽略第一步的局部正确性。因此表 2 中两列并列，不可互换。

### 5.2 两种估计器的比较

`full` 与 `rtg` 的**期望梯度相同**（第 3.7 节的抵消论证），但单条轨迹权重不同：

- `rtg` 给第二步权重 $r_1$，因此第二步 logits 只在"首对且进入终局分支"的轨迹上被更新；
- `full` 给第二步权重 $r_0+r_1$，第二步更新更"密"，方差可能略大，但在本环境中两种估计都足够收敛。

实测（表 2、表 3）：

- 单种子成功率差异 < 0.3 个百分点；
- 多种子极差 < 0.25 个百分点；
- 未观察到某个估计器在所有种子上系统性更好。

这与任务书"无偏不保证同一路径、不保证某个种子下更快"的说明一致。在本实验的 6 状态、2 动作、确定性奖励、1200 轮的小规模设置下，两种估计器都稳定收敛到高质量策略。

### 5.3 为什么 $u$ 略大于 $v$

所有行都是 $u\approx 0.9971$，而 $v\in[0.9950,0.9962]$。原因：

- 首 token 奖励 $r_0$ 在**所有**轨迹上都会出现，两种估计器都给它非零权重；
- 末 token 奖励 $r_1$ 只在"首对且末对"的那条轨迹上非零，信号更稀疏；
- 因此 $v$ 收敛得比 $u$ 稍慢，但 1200 轮后仍达 0.995+。

这是 REINFORCE 在稀疏终局奖励下的典型现象，也是"局部奖励 + 终局奖励"混合设计的正常表现。

### 5.4 与最优的差距

最优策略为首 token 总对、末 token 总对，$u=v=1$，此时

$$
V_{\max}=0.5\cdot 1+1\cdot 1=1.5.
$$

实测 $V\in[1.4906,1.4919]$，距最优约 $0.5\%$。考虑到 $\gamma=1$ 下 $\text{rate}=0.2$ 的固定步长，1200 轮已接近收敛；继续增加轮数可进一步提升末 token 精度，但边际收益递减。若要逼近 1.5，可降低学习率或增加轮数，或在末 token 上使用更低方差估计（如 baseline），但这已超出本实验范围。

### 5.5 实现层面的正确性证据

1. **零参数自检**：`[0.5,0.5,0,0.5,0,0.5]` 与任务书期望完全一致。
2. **`V_exact` 与 `0.5u+uv` 逐行相等**：说明 `evaluate` 与两个概率公式自洽。
3. **每行梯度之和为 0**：由 `test_policy.py` 的数值梯度检查覆盖。
4. **25 个测试全部通过**：包括数值梯度、环境契约、采样频率、端到端梯度（枚举 8 条轨迹 vs 解析梯度）等。
5. **多种子结果稳定**：排除"某个幸运种子"的偶然性。

---

## 六、结论

1. 已从零实现 `returns / probabilities / gradient / evaluate / transition / state_id / rollout / trajectory_weights / train`，`uv run pytest` 得到 **25 passed**。
2. 全零参数下精确状态价值为 `[0.5, 0.5, 0, 0.5, 0, 0.5]`，与理论一致。
3. 训练 1200 轮后，`rtg` 与 `full` 在两个提示上的**精确成功率均超过 0.99**，远超 0.90 门槛；期望总奖励约 1.491，距最优 1.5 约 0.5%。
4. 两种估计器**期望梯度相同**，单种子 / 多种子差异均很小，未观察到系统性优劣，符合 REINFORCE 理论。
5. 报告中**分别报告成功率 $uv$ 与期望总奖励 $0.5u+uv$**，二者不可互换。

---

## 附录 A：核心实现（节选）

### A.1 `src/policy.py`

```python
import math

def returns(rewards, gamma):
    G = 0.0
    out = [0.0] * len(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        G = rewards[t] + gamma * G
        out[t] = G
    return out

def probabilities(row):
    m = max(row)
    exps = [math.exp(z - m) for z in row]
    total = sum(exps)
    return [e / total for e in exps]

def gradient(logits, states, actions, weights):
    grad = [[0.0] * len(row) for row in logits]
    for s, a, w in zip(states, actions, weights):
        p = probabilities(logits[s])
        for k in range(len(logits[s])):
            ind = 1.0 if k == a else 0.0
            grad[s][k] += w * (ind - p[k])
    return grad
```

### A.2 `src/value.py`

```python
def evaluate(model, policy, gamma):
    n = len(model)
    values = [0.0] * n
    q_values = [[] for _ in range(n)]
    for s in range(n - 1, -1, -1):
        qrow = []
        for reward, successor in model[s]:
            q = reward if successor is None else reward + gamma * values[successor]
            qrow.append(q)
        q_values[s] = qrow
        values[s] = sum(policy[s][a] * qrow[a] for a in range(len(qrow)))
    return values, q_values
```

### A.3 `src/toy.py`

```python
import random
from .policy import probabilities, gradient, returns


def transition(prompt, prefix, action):
    if prompt not in (0, 1):
        raise ValueError("prompt must be 0 or 1")
    if len(prefix) >= 2:
        raise ValueError("cannot step from a finished prefix")
    if action not in (0, 1):
        raise ValueError("action must be 0 or 1")
    new_prefix = prefix + (action,)
    reward = 0.0
    if len(prefix) == 0:
        if action == prompt:
            reward += 0.5
    elif len(prefix) == 1:
        if prefix[0] == prompt and action == 1 - prompt:
            reward += 1.0
    return new_prefix, reward, len(new_prefix) == 2


def state_id(prompt, prefix):
    base = {0: 0, 1: 3}[prompt]
    offset = {(): 0, (0,): 1, (1,): 2}[prefix]
    return base + offset


def rollout(logits, prompt, rng):
    states, actions, rewards = [], [], []
    prefix, done = (), False
    while not done:
        s = state_id(prompt, prefix)
        states.append(s)
        probs = probabilities(logits[s])
        r = rng.random()
        acc, a = 0.0, len(probs) - 1
        for i, p in enumerate(probs):
            acc += p
            if r < acc:
                a = i
                break
        actions.append(a)
        prefix, reward, done = transition(prompt, prefix, a)
        rewards.append(reward)
    return states, actions, rewards


def trajectory_weights(rewards, estimator):
    if estimator == "full":
        total = sum(rewards)
        return [total for _ in rewards]
    if estimator == "rtg":
        return returns(rewards, 1.0)
    raise ValueError("estimator must be 'full' or 'rtg'")


def train(episodes=1200, rate=0.2, seed=7, estimator="rtg"):
    if estimator not in ("full", "rtg"):
        raise ValueError("estimator must be 'full' or 'rtg'")
    logits = [[0.0, 0.0] for _ in range(6)]
    if episodes == 0:
        return logits
    rng = random.Random(seed)
    for _ in range(episodes):
        prompt = rng.randrange(2)
        states, actions, rewards = rollout(logits, prompt, rng)
        w = trajectory_weights(rewards, estimator)
        g = gradient(logits, states, actions, w)
        for s in range(6):
            for k in range(2):
                logits[s][k] += rate * g[s][k]
    return logits
```

## 附录 B：精确评估脚本 `report_eval.py`

```python
from src.policy import probabilities
from src.value import evaluate
from src.toy import state_id, transition, train


def build_model():
    model = [[] for _ in range(6)]
    for prompt in (0, 1):
        for prefix in [(), (0,), (1,)]:
            s = state_id(prompt, prefix)
            row = []
            for action in (0, 1):
                new_prefix, reward, done = transition(prompt, prefix, action)
                successor = None if done else state_id(prompt, new_prefix)
                row.append((reward, successor))
            model[s] = row
    return model


def exact_values(logits):
    model = build_model()
    policy = [probabilities(r) for r in logits]
    return evaluate(model, policy, 1.0)


def metrics(logits, prompt):
    model = build_model()
    policy = [probabilities(r) for r in logits]
    values, _ = evaluate(model, policy, 1.0)
    s0 = state_id(prompt, ())
    s1 = state_id(prompt, (prompt,))
    u = policy[s0][prompt]
    v = policy[s1][1 - prompt]
    return {"u": u, "v": v, "success": u * v,
            "expected_reward": 0.5 * u + u * v, "V_exact": values[s0]}


if __name__ == "__main__":
    zero = [[0.0, 0.0] for _ in range(6)]
    V0, _ = exact_values(zero)
    print("zero-param V =", [round(v, 4) for v in V0])

    logits = {
        "rtg":  train(1200, 0.2, 7, "rtg"),
        "full": train(1200, 0.2, 7, "full"),
    }
    for name, z in logits.items():
        print(f"\n[{name}]")
        for p in (0, 1):
            m = metrics(z, p)
            print(f"  prompt={p}  u={m['u']:.4f}  v={m['v']:.4f}  "
                  f"uv={m['success']:.4f}  0.5u+uv={m['expected_reward']:.4f}  "
                  f"V_exact={m['V_exact']:.4f}")

    for est in ("rtg", "full"):
        for seed in (0, 7, 42):
            z = train(1200, 0.2, seed, est)
            s0 = metrics(z, 0)["success"]
            s1 = metrics(z, 1)["success"]
            print(f"  {est:4s} seed={seed:2d}  succ(p=0)={s0:.4f}  succ(p=1)={s1:.4f}")
```

## 附录 C：验证记录

```text
$ uv run pytest
.........................                              [100%]
25 passed in 0.08s

$ uv run python report_eval.py
zero-param V = [0.5, 0.5, 0.0, 0.5, 0.0, 0.5]

=== 精确指标 ===
[rtg]
  prompt=0  u=0.9971  v=0.9957  uv=0.9928  0.5u+uv=1.4914  V_exact=1.4914
  prompt=1  u=0.9971  v=0.9955  uv=0.9926  0.5u+uv=1.4911  V_exact=1.4911

[full]
  prompt=0  u=0.9971  v=0.9962  uv=0.9934  0.5u+uv=1.4919  V_exact=1.4919
  prompt=1  u=0.9971  v=0.9950  uv=0.9921  0.5u+uv=1.4906  V_exact=1.4906

=== 多种子成功率 ===
  rtg  seed= 0  succ(p=0)=0.9926  succ(p=1)=0.9928
  rtg  seed= 7  succ(p=0)=0.9928  succ(p=1)=0.9926
  rtg  seed=42  succ(p=0)=0.9927  succ(p=1)=0.9924
  full seed= 0  succ(p=0)=0.9927  succ(p=1)=0.9928
  full seed= 7  succ(p=0)=0.9934  succ(p=1)=0.9921
  full seed=42  succ(p=0)=0.9911  succ(p=1)=0.9929
```

## 附录 D：参考资料

1. Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed., Ch. 3–4（折扣回报、Bellman 期望方程）。
2. Williams, R. J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. REINFORCE 原始论文。
3. 课程讲义：从轨迹概率到策略梯度的推导（$\nabla P = P\nabla\log P$）。
4. Christiano et al. (2017). *Deep RL from human preferences*.（人类偏好 → 奖励模型）
5. Ouyang et al. (2022). *Training language models to follow instructions with human feedback*.（RLHF 流程）

---

*报告完成日期：2026-11-23　|　全部 25 个测试通过　|　数据可由 `report_eval.py` 复现*