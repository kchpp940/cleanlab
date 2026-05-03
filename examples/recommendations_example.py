"""
Cleanlab 主动修复建议功能示例

这个示例展示了如何使用 cleanlab 的主动修复建议功能，
在运行数据质量检测后获取可执行的修复建议。

依赖条件：
- Python 3.10+
- cleanlab (包含 Datalab 依赖: `pip install 'cleanlab[datalab]'`)
- scikit-learn
- numpy
- pandas

运行方式：
1. 安装依赖：
   pip install cleanlab[datalab] scikit-learn numpy pandas

2. 或者在开发模式下运行：
   pip install -e ".[datalab]"
   python examples/recommendations_example.py
"""

from __future__ import annotations

import sys

try:
    import cleanlab
except ImportError:
    print("错误：未找到 cleanlab 模块。")
    print("请安装 cleanlab: pip install cleanlab[datalab]")
    print("或者在开发模式下: pip install -e '.[datalab]'")
    sys.exit(1)

try:
    import numpy as np
    from sklearn.neighbors import NearestNeighbors
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
except ImportError as e:
    print(f"错误：缺少依赖: {e}")
    print("请安装: pip install scikit-learn numpy pandas")
    sys.exit(1)


def main():
    print("=" * 70)
    print("Cleanlab 主动修复建议功能示例")
    print("=" * 70)

    np.random.seed(42)
    N = 100
    K = 3

    X = np.vstack([
        np.random.normal(-1, 0.3, (30, 2)),
        np.random.normal(0, 0.3, (40, 2)),
        np.random.normal(1, 0.3, (30, 2)),
    ])

    y = np.array([0]*30 + [1]*40 + [2]*30)

    y[0] = 2
    y[1] = 2
    y[29] = 1

    print("\n1. 数据准备")
    print(f"   - 样本数量: {N}")
    print(f"   - 类别数量: {K}")
    print(f"   - 故意标记错误的样本: 0, 1, 29")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    clf = LogisticRegression(random_state=42)
    clf.fit(X_train, y_train)
    pred_probs = clf.predict_proba(X)

    lab = cleanlab.Datalab(data={"X": X.tolist(), "label": y}, label_name="label")

    knn = NearestNeighbors(n_neighbors=10, metric="euclidean").fit(X)
    knn_graph = knn.kneighbors_graph(mode="distance")

    print("\n2. 运行数据质量检测 (find_issues)")
    lab.find_issues(
        pred_probs=pred_probs,
        features=X,
        knn_graph=knn_graph
    )

    print("   检测完成!")

    print("\n3. 获取修复建议 (get_recommendations)")
    all_recommendations = lab.get_recommendations()

    print("\n4. 修复建议摘要")
    summary = all_recommendations.summary
    for issue_type, stats in summary.items():
        print(f"\n   {issue_type.upper()}:")
        for key, value in stats.items():
            print(f"      - {key}: {value}")

    print("\n5. 修复建议详情 (DataFrame)")
    df = all_recommendations.to_dataframe()
    if not df.empty:
        print(df)
    else:
        print("   (无修复建议)")

    print("\n6. 高优先级建议")
    high_priority = all_recommendations.get_high_priority()
    if high_priority:
        for rec in high_priority:
            print(f"\n   示例 {rec.example_index}:")
            print(f"      问题类型: {rec.issue_type}")
            print(f"      建议类型: {rec.recommendation_type.value}")
            print(f"      优先级: {rec.priority.value}")
            print(f"      置信度: {rec.confidence:.2f}")
            print(f"      建议操作: {rec.suggested_action}")
            if rec.details:
                print(f"      详细信息: {rec.details}")
    else:
        print("   (无高优先级建议)")

    print("\n7. 标签问题建议")
    label_recs = lab.get_recommendations("label")
    label_df = label_recs.to_dataframe()
    if not label_df.empty:
        print(label_df)
    else:
        print("   (无标签问题建议)")

    print("\n8. 公共 API 示例")
    print(f"   - cleanlab.recommendations.AllRecommendations: {cleanlab.recommendations.AllRecommendations}")
    print(f"   - cleanlab.recommendations.RecommendationType.LABEL_CORRECTION: {cleanlab.recommendations.RecommendationType.LABEL_CORRECTION.value}")
    print(f"   - cleanlab.recommendations.RecommendationPriority.HIGH: {cleanlab.recommendations.RecommendationPriority.HIGH.value}")
    
    print("\n   也可以从 datalab 子包导入:")
    from cleanlab.datalab.recommendations import RecommendationType, RecommendationPriority
    print(f"   - from cleanlab.datalab.recommendations import RecommendationType")
    print(f"   - RecommendationType.REMOVE_SAMPLE: {RecommendationType.REMOVE_SAMPLE.value}")
    print(f"   - RecommendationPriority.MEDIUM: {RecommendationPriority.MEDIUM.value}")

    print("\n" + "=" * 70)
    print("示例完成!")
    print("=" * 70)
    
    print("\n总结:")
    print("- 使用 lab.get_recommendations() 获取所有修复建议")
    print("- 使用 lab.get_recommendations('label') 获取特定类型的建议")
    print("- 使用 all_recommendations.to_dataframe() 转换为 DataFrame 分析")
    print("- 使用 all_recommendations.get_high_priority() 获取高优先级建议")
    print("- 使用 all_recommendations.summary 查看建议摘要")


if __name__ == "__main__":
    main()
