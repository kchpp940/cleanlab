"""
Cleanlab Datalab 修复建议模块

本模块提供数据质量检测结果的主动修复建议功能。

## 概述

在运行 `Datalab.find_issues()` 进行数据质量检测后，
可以通过 `Datalab.get_recommendations()` 获取可执行的修复建议。

## 使用示例

    >>> from cleanlab import Datalab
    >>> from cleanlab.datalab.recommendations import RecommendationType, RecommendationPriority
    >>>
    >>> lab = Datalab(data=your_data, label_name="label")
    >>> lab.find_issues(pred_probs=pred_probs, features=features)
    >>>
    >>> # 获取所有修复建议
    >>> all_recommendations = lab.get_recommendations()
    >>>
    >>> # 查看摘要
    >>> print(all_recommendations.summary)
    >>>
    >>> # 转换为 DataFrame
    >>> df = all_recommendations.to_dataframe()
    >>>
    >>> # 获取高优先级建议
    >>> high_priority = all_recommendations.get_high_priority()
    >>>
    >>> # 获取特定类型的建议
    >>> label_recommendations = lab.get_recommendations("label")

## 返回对象说明

### AllRecommendations

`Datalab.get_recommendations()` 返回一个 `AllRecommendations` 对象，包含：

- **get(issue_type=None)**: 获取所有或特定类型的建议
- **to_dataframe(issue_type=None, ensure_columns=True)**: 转换为 DataFrame
- **summary**: 返回各类型建议的统计摘要
- **get_high_priority()**: 返回所有高优先级建议，按置信度降序排列

### IssueRecommendations

特定问题类型的建议集合，包含：

- **recommendations**: `SampleRecommendation` 对象列表
- **summary**: 该类型建议的统计摘要
- **to_dataframe(ensure_columns=True)**: 转换为 DataFrame
- **get_by_priority(priority)**: 按优先级过滤建议
- **get_high_priority()**: 获取高优先级建议

### SampleRecommendation

单个样本的修复建议，包含：

- **example_index**: 样本索引
- **issue_type**: 问题类型 (label, outlier, near_duplicate, data_valuation)
- **recommendation_type**: 建议类型 (见 RecommendationType)
- **priority**: 优先级 (见 RecommendationPriority)
- **confidence**: 建议置信度 (0.0-1.0)
- **details**: 详细信息字典
- **suggested_action**: 建议操作文本描述

## DataFrame 列说明

无论是否有数据，`to_dataframe()` 方法都会返回包含以下基础列的 DataFrame：

| 列名 | 类型 | 说明 |
|------|------|------|
| example_index | int | 样本索引 |
| issue_type | str | 问题类型 |
| recommendation_type | str | 建议类型 |
| priority | str | 优先级 |
| confidence | float | 置信度 (0.0-1.0) |
| suggested_action | str | 建议操作文本 |

根据问题类型不同，还可能包含以下额外列：

### 标签问题 (label) 额外列：
- given_label: 原始标签
- predicted_label: 模型预测标签
- given_label_name: 原始标签名称（如果有 class_names）
- predicted_label_name: 预测标签名称（如果有 class_names）

### 离群值 (outlier) 额外列：
- nearest_neighbor_index: 最近邻样本索引
- distance_to_nearest_neighbor: 到最近邻的距离

### 近重复样本 (near_duplicate) 额外列：
- near_duplicate_indices: 近重复样本索引列表
- distance_to_nearest_duplicate: 到最近重复样本的距离

### 低价值样本 (data_valuation) 额外列：
- valuation_score: 数据估值分数

## 空结果行为

当没有检测到问题时：

1. **AllRecommendations.summary** 返回各问题类型的统计，所有计数为 0
2. **AllRecommendations.to_dataframe()** 返回空 DataFrame，但包含所有基础列
3. **AllRecommendations.get_high_priority()** 返回空列表
4. **IssueRecommendations.recommendations** 返回空列表
5. **IssueRecommendations.to_dataframe()** 返回空 DataFrame，包含所有基础列

这确保了代码在处理空结果时的一致性和稳定性。

## 建议类型 (RecommendationType)

| 枚举值 | 值 | 说明 |
|--------|-----|------|
| LABEL_CORRECTION | "label_correction" | 标签修正建议 |
| REMOVE_SAMPLE | "remove_sample" | 建议移除样本 |
| DOWNWEIGHT_SAMPLE | "downweight_sample" | 建议降低样本权重 |
| MERGE_DUPLICATES | "merge_duplicates" | 建议合并重复样本 |
| REVIEW_PRIORITY | "review_priority" | 建议优先复核 |

## 优先级 (RecommendationPriority)

| 枚举值 | 值 | 默认分数阈值 | 说明 |
|--------|-----|-------------|------|
| HIGH | "high" | ≤ 0.1-0.3 | 高优先级，应优先处理 |
| MEDIUM | "medium" | ≤ 0.4-0.6 | 中优先级 |
| LOW | "low" | 其他 | 低优先级 |

阈值根据问题类型略有不同：
- label: HIGH ≤ 0.3, MEDIUM ≤ 0.6
- outlier: HIGH ≤ 0.2, MEDIUM ≤ 0.5
- near_duplicate: HIGH ≤ 0.1, MEDIUM ≤ 0.4
- data_valuation: HIGH ≤ 0.3, MEDIUM ≤ 0.5

## 各问题类型的建议详情

### 标签问题 (label)

当检测到标签可能错误时，生成以下建议：
- **recommendation_type**: `LABEL_CORRECTION`
- **details 包含**:
  - given_label: 原始标签
  - predicted_label: 模型预测的标签
  - given_label_name: 原始标签名称（可选）
  - predicted_label_name: 预测标签名称（可选）
- **suggested_action**: 包含当前标签和建议标签的文本

### 离群值 (outlier)

当检测到样本可能是离群值时，生成以下建议：
- **recommendation_type**: `REMOVE_SAMPLE`
- **details 包含**:
  - nearest_neighbor_index: 最近邻样本索引
  - distance_to_nearest_neighbor: 到最近邻的距离
- **suggested_action**: 建议移除或复核样本

### 近重复样本 (near_duplicate)

当检测到样本可能有近重复时，生成以下建议：
- **recommendation_type**: `MERGE_DUPLICATES`
- **details 包含**:
  - near_duplicate_indices: 近重复样本索引列表
  - distance_to_nearest_duplicate: 到最近重复样本的距离
- **suggested_action**: 建议合并或复核重复样本组

注意：每组近重复样本只会生成一条建议，避免重复处理。

### 低价值样本 (data_valuation)

当检测到样本可能是低价值时，生成以下建议：
- **recommendation_type**: `REVIEW_PRIORITY`
- **details 包含**:
  - valuation_score: 数据估值分数
- **suggested_action**: 建议复核低价值样本

注意：低价值样本建议按估值分数升序排列（分数越低越重要）。

## 公共 API 入口

可以通过两种方式访问本模块的类：

1. 通过 `cleanlab.recommendations`（推荐，处理可选依赖）:
   >>> import cleanlab
   >>> cleanlab.recommendations.AllRecommendations
   >>> cleanlab.recommendations.RecommendationType
   >>> cleanlab.recommendations.RecommendationPriority

2. 直接从 `cleanlab.datalab.recommendations` 导入:
   >>> from cleanlab.datalab.recommendations import (
   ...     AllRecommendations,
   ...     RecommendationType,
   ...     RecommendationPriority,
   ... )

注意：第二种方式如果缺少 Datalab 依赖会直接抛出 ImportError。
"""

from __future__ import annotations

from cleanlab.datalab.internal.recommendations import (
    AllRecommendations as _AllRecommendations,
    IssueRecommendations as _IssueRecommendations,
    SampleRecommendation as _SampleRecommendation,
    RecommendationType as _RecommendationType,
    RecommendationPriority as _RecommendationPriority,
)

AllRecommendations = _AllRecommendations
IssueRecommendations = _IssueRecommendations
SampleRecommendation = _SampleRecommendation
RecommendationType = _RecommendationType
RecommendationPriority = _RecommendationPriority

__all__ = [
    "AllRecommendations",
    "IssueRecommendations",
    "SampleRecommendation",
    "RecommendationType",
    "RecommendationPriority",
]
