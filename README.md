# OEC · Ordered Evidence Calibration

OEC ranks the next item from a short history of item IDs. It tracks **which occurrence of a candidate** each ordered transition reaches. Two matches can point to one occurrence or to two separate occurrences, even when the pair counts and time gaps are identical.

OEC（有序证据校准）用于短历史序列的下一项推荐。以查询 `A → B` 和候选 `C` 为例，训练记录 `A → B → C` 中的两条匹配边指向同一次 `C`。若匹配来自 `A → X → C` 和 `D → B → C`，两条边的间隔和权重保持不变，却指向两次不同的出现。OEC 保留这种差异，学习它对排序的影响。

## Quick start · 快速使用

Copy [oec.py](oec.py) next to your Python script or run the example from the repository directory. Use Python 3.10+ with NumPy and SciPy. The model runs on CPU.

```bash
python -m pip install numpy scipy
```

```python
from oec import OEC

# Each row is a training sequence, oldest item first.
sequences = [
    [0, 1, 2, 3], [4, 1, 2, 3], [5, 0, 2, 3], [0, 1, 2, 6],
    [1, 2, 3, 4], [5, 2, 3, 4], [0, 2, 3, 4], [2, 3, 4, 5],
    [6, 3, 4, 5], [1, 3, 4, 5], [3, 4, 5, 6], [2, 4, 5, 6],
]
histories = [row[:-1] for row in sequences]
targets = [row[-1] for row in sequences]

model = OEC(seed=2026).fit(histories, targets, n_items=7)
queries = [[0, 1, 2], [3, 4]]
print(model.recommend(queries, k=3))
print(model.recommend(queries, k=3, exclude_seen=True))
```

The example uses synthetic records. Each output row lists the top three item IDs for one query, in descending score order. The first call keeps previously seen items eligible. The second excludes them.

示例可直接运行，无需下载数据。每个训练序列的末项是监督目标，前面的物品构成历史。返回矩阵的每一行对应一条查询，按得分从高到低列出物品编号。默认保留历史物品，设置 `exclude_seen=True` 可在排序时屏蔽它们。

## Input and output · 输入与输出

- `fit(histories, targets, n_items)` expects training records only. Map real items to integers from `0` to `n_items - 1`. Use the same mapping for queries. Each target must be absent from its history.
- A history contains **1–10 distinct items**, oldest first. Use variable-length lists or a 2D integer array. Only left padding with `n_items` is supported. Item `0` is a real item.
- Identical histories share a fold. Fitting needs at least three distinct histories and at least one out-of-fold example with a retrieved target and a competing candidate.
- `recommend(histories, k=20, exclude_seen=False)` returns an integer array of shape `(number_of_queries, k)`. Choose a positive `k` that fits every eligible catalog. Ties favor the smaller item ID.
- `model.n_calibration_` counts training rows whose targets were retrieved. Inspect the learned weights with `dict(zip(model.feature_names, model.coef_))`.

真实数据需先统一映射为从零开始的连续编号。历史按时间升序排列，每行 1 至 10 个互异物品，训练目标不能在该行历史中重复出现。变长列表可直接传入。若使用矩阵，左侧填充值为 `n_items`。训练只传入训练集，验证和测试目标均不参与建表或拟合。

## How it works · 核心算法

1. **Index ordered transitions.** For each training record, append its target to its history. Index each destination occurrence by its record and position. A match from query age $d$ to an occurrence $e$ at training gap $g$ contributes $a_{de}=1/(d\sqrt{g})$. The most recent query item has age one.
2. **Aggregate by occurrence.** For one candidate, let $z_e=\sum_d a_{de}$, $Z=\sum_e z_e$ and $\phi(x)=x\log(1+x)$. The three features capture joint support within an occurrence, support across occurrences, and the effective number of supporting occurrences.

$$
U=\sum_e\phi(z_e)-\sum_{d,e}\phi(a_{de}),\qquad
V=\phi(Z)-\sum_e\phi(z_e),\qquad
K_{\mathrm{eff}}=\frac{Z^2}{\sum_e z_e^2}.
$$

3. **Calibrate scores.** Concatenate 15 base statistics with $\log(1+U)$, $\log(1+V)$ and $\log K_{\mathrm{eff}}$. All three event features are zero when $Z=0$. Grouped three-fold cross-fitting builds each training shortlist from the other folds. The union uses up to 48 ordered, 32 normalized, 16 reverse and 24 two-hop candidates. Only naturally retrieved targets enter the regularized conditional softmax loss. L-BFGS-B fits the 18 linear coefficients.
4. **Rank the catalog.** Rebuild the index from all training rows, freeze the coefficients and score every catalog item in batches. The shortlist is used only during calibration.

默认参数为 `OEC(seed=2026, rho=1e-3, c=5, batch_size=128)`。其中 `seed` 控制三折划分，`rho` 控制 L2 正则强度，`c` 为非零物品频次中位数的收缩倍数，`batch_size` 控制每批查询数量。校准时按相同历史分组，推理时使用全部训练记录重建索引。推理不受训练短名单限制。
