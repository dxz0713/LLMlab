from src.policy import probabilities
from src.value import evaluate
from src.toy import state_id, transition, train


def build_model():
    """按 state_id 顺序构造 6 状态环境模型。"""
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
    """返回 (V, Q)，gamma=1。"""
    model = build_model()
    policy = [probabilities(row) for row in logits]
    return evaluate(model, policy, 1.0)


def metrics(logits, prompt):
    """给定提示的 u、v、成功率、期望总奖励、精确 V。"""
    model = build_model()
    policy = [probabilities(row) for row in logits]
    values, _ = evaluate(model, policy, 1.0)

    s0 = state_id(prompt, ())            # 空前缀
    s1 = state_id(prompt, (prompt,))     # 首 token 正确的前缀
    u = policy[s0][prompt]
    v = policy[s1][1 - prompt]

    return {
        "u": u,
        "v": v,
        "success": u * v,
        "expected_reward": 0.5 * u + u * v,
        "V_exact": values[s0],
    }


if __name__ == "__main__":
    # 1) 全零参数，检查六个状态价值
    zero = [[0.0, 0.0] for _ in range(6)]
    V0, _ = exact_values(zero)
    print("zero-param V =", [round(v, 4) for v in V0])
    # 期望输出: [0.5, 0.5, 0.0, 0.5, 0.0, 0.5]

    # 2) 训练两种估计器
    logits = {
        "rtg":  train(episodes=1200, rate=0.2, seed=7, estimator="rtg"),
        "full": train(episodes=1200, rate=0.2, seed=7, estimator="full"),
    }

    print("\n=== 精确指标 ===")
    for name, z in logits.items():
        print(f"\n[{name}]")
        for p in (0, 1):
            m = metrics(z, p)
            print(
                f"  prompt={p}  u={m['u']:.4f}  v={m['v']:.4f}  "
                f"uv={m['success']:.4f}  0.5u+uv={m['expected_reward']:.4f}  "
                f"V_exact={m['V_exact']:.4f}"
            )

    # 3) 三个种子，检验鲁棒性（可选，用于报告讨论）
    print("\n=== 多种子成功率 ===")
    for est in ("rtg", "full"):
        for seed in (0, 7, 42):
            z = train(episodes=1200, rate=0.2, seed=seed, estimator=est)
            s0 = metrics(z, 0)["success"]
            s1 = metrics(z, 1)["success"]
            print(f"  {est:4s} seed={seed:2d}  succ(p=0)={s0:.4f}  succ(p=1)={s1:.4f}")