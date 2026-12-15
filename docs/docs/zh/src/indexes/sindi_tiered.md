# SINDI Tiered（实验性）

`sindi_tiered` 是一次构建、常驻内存的非负稀疏向量内积索引，支持 `Build` 和单条查询的 `KnnSearch`，可以按文档 ID 过滤。当前版本不支持增量更新、范围搜索或持久化。已有 SINDI 索引的布局保持不变。

## 配置示例

```json
{
  "dtype": "sparse",
  "metric_type": "ip",
  "dim": 1024,
  "index_param": {
    "head_size": 20506,
    "middle_end": 262144,
    "window_size": 8192,
    "min_weight": 0.038,
    "tail_threshold": 0.045
  }
}
```

将构建配置传给 `vsag::Factory::CreateIndex("sindi_tiered", build_json)`。以下检索配置限制候选数和过滤回调次数。

```json
{"sindi_tiered": {"n_candidate": 1800, "filter_callback_limit": 200000}}
```

## 布局和使用条件

每个词项的文档按权重降序排列。前 `head_size` 条倒排用于产生候选，随后到第 `middle_end` 条的倒排用于在窗口内累加分数。其余贡献存入短正排。查询线程只为通过过滤并入围的文档累加短正排中的贡献，返回近似距离 `1 - 内积`。整个过程无需后台读取线程和磁盘精排。

- 示例列出了构建默认值。要求 `0 < head_size < middle_end`，`window_size` 可取 4096 或 8192。`min_weight` 用于所有倒排，`tail_threshold` 用于头部以外的倒排，且须大于等于 `min_weight`。两者都是绝对阈值，需与文档权重的数值范围匹配。小规模实验可降低两道排名分界以覆盖三段。
- 文档标签必须唯一，每行的词项 ID 可乱序但不能重复。权重必须为非负有限值。文档权重在构建时保留 12 位小数的二进制定点精度，最大为 65535/4096，舍入为零的项会被丢弃。空查询或无词项匹配的查询返回空结果。
- 索引最多容纳 2^25 份文档，每段倒排偏移使用 32 位，短正排最多容纳 4096 种词项。若超出短正排词表上限，请增大 `middle_end`。构建时需要与输入量成正比的额外空间。
- `n_candidate` 默认为 1800，实际候选数上限至少为 `k`。`filter_callback_limit` 默认值 0 表示不限次数，指定正数可能使返回结果少于 `k`。过滤回调接收外部文档标签。
