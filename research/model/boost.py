"""Gradient boosting with regularized Newton updates."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Node:
    feature: int = -1
    threshold: float = 0.
    left: int = -1
    right: int = -1
    value: float = 0.


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35., 35.)))


def tree_value(tree, row):
    node = tree[0]
    while node.feature >= 0:
        node = tree[node.left if row[node.feature] <= node.threshold else node.right]
    return node.value


def predict(trees, x, offset=0.):
    return float(sigmoid(offset + sum(tree_value(tree, x) for tree in trees)))


def train(x, y, offset=0., rounds=12, depth=2, learning_rate=.1,
          min_leaf=8, penalty=3.):
    """Use sorted candidate splits, shallow trees and deterministic tie breaking."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (x.ndim != 2 or not len(x) or y.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isin(y, [0, 1]).all()
            or penalty <= 0 or rounds < 1 or depth < 0 or min_leaf < 1):
        raise ValueError("Invalid training set or parameters")
    z = np.broadcast_to(offset, y.shape).astype(float).copy()
    if not np.isfinite(z).all():
        raise ValueError("Invalid initial log odds")
    ensemble = []
    for _ in range(rounds):
        p = sigmoid(z)
        grad, hess = y - p, p * (1 - p)
        tree = []

        def grow(ids, level):
            g, h = grad[ids].sum(), hess[ids].sum()
            index = len(tree)
            tree.append(Node(value=float(learning_rate * g / (h + penalty))))
            if level == depth or len(ids) < 2 * min_leaf:
                return index
            best, split = 1e-10, None
            for j in range(x.shape[1]):
                order = ids[np.argsort(x[ids, j], kind="stable")]
                col = x[order, j]
                k = np.arange(min_leaf - 1, len(ids) - min_leaf)
                k = k[col[k] < col[k+1]]
                if not k.size:
                    continue
                a, b = np.cumsum(grad[order])[k], np.cumsum(hess[order])[k]
                gain = a*a/(b + penalty) + (g-a)**2/(h-b + penalty) - g*g/(h + penalty)
                m = int(np.argmax(gain))
                if gain[m] > best:
                    best = gain[m]
                    cut = k[m]+1
                    threshold = col[cut-1] + (col[cut] - col[cut-1])/2
                    split = j, float(threshold), order[:cut], order[cut:]
            if split:
                j, threshold, left, right = split
                tree[index] = Node(j, threshold, grow(left, level+1), grow(right, level+1))
            return index

        grow(np.arange(len(y)), 0)
        z += np.array([tree_value(tree, row) for row in x])
        ensemble.append(tree)
    return ensemble
