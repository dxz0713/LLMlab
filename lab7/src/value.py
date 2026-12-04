"""Exact evaluation of finite acyclic decision processes."""


def evaluate(model, policy, gamma):
    """Return V and Q in state order. None denotes termination."""
    n = len(model)
    values = [0.0] * n
    q_values = [[] for s in range(n)]

    for s in range(n - 1, -1, -1):
        qrow = []
        for a, (reward, successor) in enumerate(model[s]):
            if successor is None:
                q = reward
            else:
                q = reward + gamma * values[successor]
            qrow.append(q)

        q_values[s] = qrow
        values[s] = sum(policy[s][a] * qrow[a] for a in range(len(qrow)))

    return values, q_values
