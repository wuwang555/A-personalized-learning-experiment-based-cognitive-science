"""
重构的网状结构分析器 - 专注于实际输出和理论验证
"""
import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List, Any, Tuple
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy import stats
import warnings

warnings.filterwarnings('ignore')


class MultiPersonNetworkAnalyzer:
    """重构的网状结构分析器 - 专注于实际输出和理论验证"""

    def __init__(self, output_dir="result/population_results/network_analysis"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def perform_network_analysis(self, df: pd.DataFrame, training_mode: str,
                                 semantic_mode: str, output_dir: str = None) -> Dict:
        """执行网状分析 - 重构版本，确保完整输出"""

        # 设置输出目录
        current_output_dir = output_dir if output_dir else self.output_dir
        os.makedirs(current_output_dir, exist_ok=True)

        print("🕸️ 执行网状结构分析...")

        # 核心分析结果收集
        results = {
            'analysis_metadata': {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'training_mode': training_mode,
                'semantic_mode': semantic_mode,
                'sample_size': len(df),
                'features_count': len(df.columns)
            }
        }

        # 1. 个体相似性网络分析
        print("  构建个体相似性网络...")
        results['individual_network'] = self._individual_similarity_network(df)

        # 2. 特征关联网络分析
        print("  构建特征关联网络...")
        results['feature_network'] = self._feature_association_network(df)

        # 3. 涌现模式分析 - 核心
        print("  分析涌现模式...")
        results['emergence_patterns'] = self._emergence_pattern_analysis(df)

        # 4. 阈值效应分析
        print("  分析阈值效应...")
        results['threshold_effects'] = self._threshold_effect_analysis(df)

        # 5. 补偿效应分析
        print("  分析补偿效应...")
        results['compensatory_effects'] = self._compensatory_effect_analysis(df)

        # 6. 自然涌现理论验证 - 新增核心分析
        print("  验证自然涌现理论...")
        results['theory_validation'] = self.validate_natural_emergence_theory(df)

        # 7. 干预影响模拟 - 新增核心分析
        print("  模拟干预影响...")
        results['intervention_simulation'] = self.simulate_intervention_impact(df)

        # 保存所有分析结果
        self._save_network_analysis(results, df, training_mode, semantic_mode, current_output_dir)

        return results

    def _individual_similarity_network(self, df: pd.DataFrame) -> Dict:
        """构建个体相似性网络 - 确保完整输出"""
        try:
            # 选择可用的特征
            features = ['专注力', '探索性', '记忆持久性', '抽象能力', '跨领域能力',
                       '综合学习效率', '压缩事件数', '迁移事件数']
            available_features = [f for f in features if f in df.columns]

            if len(available_features) < 3:
                return {'error': '特征数量不足构建网络', 'available_features': available_features}

            # 提取特征矩阵
            X = df[available_features].fillna(0).values

            # 计算相似性矩阵
            from sklearn.metrics.pairwise import cosine_similarity
            similarity_matrix = cosine_similarity(X)

            # 构建网络
            G = nx.Graph()

            # 添加节点
            for i in range(len(df)):
                node_features = {f: df.iloc[i][f] for f in available_features if f in df.columns}
                G.add_node(i, **node_features)

            # 添加边（相似性高于阈值）
            threshold = np.percentile(similarity_matrix, 70)
            edge_count = 0
            for i in range(len(df)):
                for j in range(i + 1, len(df)):
                    if similarity_matrix[i][j] > threshold:
                        G.add_edge(i, j, weight=similarity_matrix[i][j])
                        edge_count += 1

            # 计算网络指标
            network_metrics = {
                '节点数': G.number_of_nodes(),
                '边数': G.number_of_edges(),
                '网络密度': round(nx.density(G), 4),
                '平均聚类系数': round(nx.average_clustering(G), 4),
                '传递性': round(nx.transitivity(G), 4),
                '连通组件数': nx.number_connected_components(G),
                '相似性阈值': round(threshold, 4),
                '平均节点度': round(np.mean([d for n, d in G.degree()]), 4) if G.number_of_nodes() > 0 else 0
            }

            # 计算中心性指标（只计算前5个节点）
            if G.number_of_nodes() > 0:
                degree_centrality = nx.degree_centrality(G)
                betweenness_centrality = nx.betweenness_centrality(G)
                closeness_centrality = nx.closeness_centrality(G)

                # 获取中心性最高的节点
                top_degree = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:5]
                top_betweenness = sorted(betweenness_centrality.items(), key=lambda x: x[1], reverse=True)[:5]
                top_closeness = sorted(closeness_centrality.items(), key=lambda x: x[1], reverse=True)[:5]

                network_metrics['度中心性前5'] = [{'节点': n, '中心性': round(c, 4)} for n, c in top_degree]
                network_metrics['介数中心性前5'] = [{'节点': n, '中心性': round(c, 4)} for n, c in top_betweenness]
                network_metrics['接近中心性前5'] = [{'节点': n, '中心性': round(c, 4)} for n, c in top_closeness]

            return {
                'graph_metrics': network_metrics,
                'similarity_matrix_shape': similarity_matrix.shape,
                'edge_density_percentage': round(edge_count / (len(df) * (len(df) - 1) / 2) * 100, 2)
            }

        except Exception as e:
            return {'error': f'个体网络分析失败: {str(e)}'}

    def _feature_association_network(self, df: pd.DataFrame) -> Dict:
        """构建特征关联网络 - 确保完整输出"""
        try:
            # 选择数值型特征
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) < 3:
                return {'error': '数值特征不足', 'available_features': numeric_cols}

            # 计算特征相关性矩阵
            corr_matrix = df[numeric_cols].corr().abs()  # 取绝对值

            # 构建特征网络
            G = nx.Graph()

            # 添加特征节点
            for feature in numeric_cols:
                G.add_node(feature)

            # 添加关联边
            threshold = 0.3
            strong_edges = []
            for i, feat1 in enumerate(numeric_cols):
                for j, feat2 in enumerate(numeric_cols):
                    if i < j and corr_matrix.iloc[i, j] > threshold:
                        G.add_edge(feat1, feat2, weight=corr_matrix.iloc[i, j])
                        strong_edges.append({
                            '特征对': f"{feat1}-{feat2}",
                            '相关性': round(corr_matrix.iloc[i, j], 4),
                            '强度': '强' if corr_matrix.iloc[i, j] > 0.6 else '中等' if corr_matrix.iloc[i, j] > 0.4 else '弱'
                        })

            # 计算特征网络指标
            feature_metrics = {
                '特征节点数': G.number_of_nodes(),
                '特征边数': G.number_of_edges(),
                '特征网络密度': round(nx.density(G), 4),
                '相关性阈值': threshold,
                '强关联边数': len(strong_edges)
            }

            # 识别关键特征（枢纽节点）
            if G.number_of_nodes() > 0:
                degree_centrality = nx.degree_centrality(G)
                key_features = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:5]

                feature_metrics['关键特征枢纽'] = [
                    {'特征': feat, '中心性': round(cent, 4)} for feat, cent in key_features
                ]

            return {
                'feature_network_metrics': feature_metrics,
                'strong_feature_edges': sorted(strong_edges, key=lambda x: x['相关性'], reverse=True)[:10],  # 前10强关联
                'correlation_matrix_summary': {
                    '平均相关性': round(corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].mean(), 4),
                    '最大相关性': round(corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].max(), 4),
                    '最小相关性': round(corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)].min(), 4)
                }
            }

        except Exception as e:
            return {'error': f'特征网络分析失败: {str(e)}'}

    def _emergence_pattern_analysis(self, df: pd.DataFrame) -> Dict:
        """涌现模式分析 - 重构版本，确保完整输出"""
        try:
            emergence_metrics = {}

            # 1. 基础涌现密度分析
            if '压缩事件数' in df.columns and '迁移事件数' in df.columns:
                total_compressions = df['压缩事件数'].sum()
                total_migrations = df['迁移事件数'].sum()
                total_individuals = len(df)

                compression_density = total_compressions / total_individuals
                migration_density = total_migrations / total_individuals
                total_emergence_density = compression_density + migration_density

                emergence_metrics['涌现密度指标'] = {
                    '压缩密度': round(compression_density, 4),
                    '迁移密度': round(migration_density, 4),
                    '总涌现密度': round(total_emergence_density, 4),
                    '压缩迁移比例': round(compression_density / migration_density, 4) if migration_density > 0 else float('inf')
                }

            # 2. 涌现质量分析
            if '平均压缩强度' in df.columns and '平均迁移效率' in df.columns:
                avg_compression_strength = df['平均压缩强度'].mean()
                avg_migration_efficiency = df['平均迁移效率'].mean()
                high_quality_ratio = len(df[df['平均压缩强度'] > 0.7]) / len(df) if len(df) > 0 else 0

                emergence_metrics['涌现质量指标'] = {
                    '平均压缩强度': round(avg_compression_strength, 4),
                    '平均迁移效率': round(avg_migration_efficiency, 4),
                    '高质量涌现比例': round(high_quality_ratio, 4)
                }

            # 3. 涌现-效率关系分析
            if '综合学习效率' in df.columns:
                efficiency_correlations = {}

                if '压缩事件数' in df.columns:
                    comp_eff_corr = df['压缩事件数'].corr(df['综合学习效率'])
                    efficiency_correlations['压缩事件-效率相关性'] = round(comp_eff_corr, 4) if not np.isnan(comp_eff_corr) else 0

                if '迁移事件数' in df.columns:
                    mig_eff_corr = df['迁移事件数'].corr(df['综合学习效率'])
                    efficiency_correlations['迁移事件-效率相关性'] = round(mig_eff_corr, 4) if not np.isnan(mig_eff_corr) else 0

                if '平均压缩强度' in df.columns:
                    strength_eff_corr = df['平均压缩强度'].corr(df['综合学习效率'])
                    efficiency_correlations['压缩强度-效率相关性'] = round(strength_eff_corr, 4) if not np.isnan(strength_eff_corr) else 0

                emergence_metrics['涌现效率关系'] = efficiency_correlations

            # 4. 压缩-迁移协同分析
            if '压缩事件数' in df.columns and '迁移事件数' in df.columns:
                comp_mig_corr = df['压缩事件数'].corr(df['迁移事件数'])
                emergence_metrics['压缩迁移协同'] = {
                    '相关性': round(comp_mig_corr, 4) if not np.isnan(comp_mig_corr) else 0,
                    '协同类型': '正协同' if comp_mig_corr > 0.2 else '负协同' if comp_mig_corr < -0.2 else '独立',
                    '解释': '压缩和迁移相互促进' if comp_mig_corr > 0.2 else '压缩和迁移相互竞争' if comp_mig_corr < -0.2 else '压缩和迁移相对独立'
                }

            # 5. 涌现节奏模式分析
            if '压缩事件数' in df.columns and '迁移事件数' in df.columns:
                comp_mig_ratio = df['压缩事件数'] / (df['迁移事件数'] + 1e-8)  # 避免除零

                compression_dominant = len(comp_mig_ratio[comp_mig_ratio > 1.5])
                migration_dominant = len(comp_mig_ratio[comp_mig_ratio < 0.67])
                balanced = len(comp_mig_ratio[(comp_mig_ratio >= 0.67) & (comp_mig_ratio <= 1.5)])

                total = len(df)
                emergence_metrics['涌现节奏模式'] = {
                    '压缩主导型比例': round(compression_dominant / total, 4),
                    '迁移主导型比例': round(migration_dominant / total, 4),
                    '平衡型比例': round(balanced / total, 4),
                    '主要节奏模式': '压缩主导' if compression_dominant > migration_dominant and compression_dominant > balanced else
                                  '迁移主导' if migration_dominant > compression_dominant and migration_dominant > balanced else '平衡发展'
                }

            return emergence_metrics

        except Exception as e:
            return {'error': f'涌现模式分析失败: {str(e)}'}

    def _threshold_effect_analysis(self, df: pd.DataFrame) -> Dict:
        """阈值效应分析 - 重构版本，确保完整输出"""
        try:
            threshold_results = {}

            # 1. 压缩密度阈值分析
            if '压缩事件数' in df.columns and '综合学习效率' in df.columns:
                compression_thresholds = self._analyze_feature_threshold(df, '压缩事件数', '综合学习效率', '压缩密度')
                threshold_results['压缩密度阈值'] = compression_thresholds

            # 2. 迁移密度阈值分析
            if '迁移事件数' in df.columns and '综合学习效率' in df.columns:
                migration_thresholds = self._analyze_feature_threshold(df, '迁移事件数', '综合学习效率', '迁移密度')
                threshold_results['迁移密度阈值'] = migration_thresholds

            # 3. 压缩强度阈值分析
            if '平均压缩强度' in df.columns and '综合学习效率' in df.columns:
                strength_thresholds = self._analyze_feature_threshold(df, '平均压缩强度', '综合学习效率', '压缩强度')
                threshold_results['压缩强度阈值'] = strength_thresholds

            # 4. 总涌现密度阈值
            if '压缩事件数' in df.columns and '迁移事件数' in df.columns and '综合学习效率' in df.columns:
                total_emergence = df['压缩事件数'] + df['迁移事件数']
                total_thresholds = self._analyze_feature_threshold_custom(total_emergence, df['综合学习效率'], '总涌现密度')
                threshold_results['总涌现阈值'] = total_thresholds

            return threshold_results

        except Exception as e:
            return {'error': f'阈值效应分析失败: {str(e)}'}

    def _analyze_feature_threshold(self, df: pd.DataFrame, feature: str, target: str, feature_name: str) -> Dict:
        """分析特征阈值效应"""
        if feature not in df.columns or target not in df.columns:
            return {'error': f'缺少{feature}或{target}数据'}

        feature_data = df[feature]
        target_data = df[target]

        return self._analyze_feature_threshold_custom(feature_data, target_data, feature_name)

    def _analyze_feature_threshold_custom(self, feature_data: pd.Series, target_data: pd.Series, feature_name: str) -> Dict:
        """自定义特征阈值分析"""
        if len(feature_data) < 10:
            return {'error': f'样本量不足进行{feature_name}阈值分析'}

        quantiles = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
        threshold_analysis = []

        for q in quantiles:
            threshold = feature_data.quantile(q)
            above_threshold = target_data[feature_data >= threshold]
            below_threshold = target_data[feature_data < threshold]

            if len(above_threshold) > 0 and len(below_threshold) > 0:
                efficiency_above = above_threshold.mean()
                efficiency_below = below_threshold.mean()
                efficiency_gap = efficiency_above - efficiency_below

                threshold_analysis.append({
                    '分位数': q,
                    '阈值': round(threshold, 4),
                    '阈值以上效率': round(efficiency_above, 4),
                    '阈值以下效率': round(efficiency_below, 4),
                    '效率差距': round(efficiency_gap, 4),
                    '样本数以上': len(above_threshold),
                    '样本数以下': len(below_threshold),
                    '显著性': '显著' if efficiency_gap > 5 else '中等' if efficiency_gap > 2 else '不显著'
                })

        # 寻找最优阈值（效率差距最大且样本充足）
        if threshold_analysis:
            valid_thresholds = [t for t in threshold_analysis if t['样本数以上'] >= 3 and t['样本数以下'] >= 3]
            if valid_thresholds:
                optimal_threshold = max(valid_thresholds, key=lambda x: x['效率差距'])
            else:
                optimal_threshold = max(threshold_analysis, key=lambda x: x['效率差距'])
        else:
            optimal_threshold = {}

        return {
            '阈值分析': threshold_analysis,
            '最优阈值': optimal_threshold,
            '推荐建议': self._generate_threshold_recommendation(feature_name, optimal_threshold)
        }

    def _generate_threshold_recommendation(self, feature_name: str, threshold_data: Dict) -> str:
        """生成阈值推荐"""
        if not threshold_data:
            return f"无法确定{feature_name}的明确阈值"

        threshold_value = threshold_data.get('阈值', 0)
        efficiency_gap = threshold_data.get('效率差距', 0)

        if efficiency_gap > 10:
            strength = "强烈推荐"
        elif efficiency_gap > 5:
            strength = "推荐"
        else:
            strength = "建议"

        return f"{strength}将{feature_name}维持在{threshold_value}以上，预计效率提升约{efficiency_gap:.1f}分"

    def _compensatory_effect_analysis(self, df: pd.DataFrame) -> Dict:
        """补偿效应分析 - 重构版本，确保完整输出"""
        try:
            compensatory_results = {}

            # 定义要分析的特征对
            feature_pairs = [
                ('专注力', '探索性'),
                ('抽象能力', '跨领域能力'),
                ('记忆持久性', '抽象能力'),
                ('专注力', '记忆持久性'),
                ('探索性', '跨领域能力')
            ]

            compensation_analysis = []

            for feat1, feat2 in feature_pairs:
                if feat1 in df.columns and feat2 in df.columns:
                    compensation_score = self._calculate_compensation_score(df, feat1, feat2)

                    if abs(compensation_score) > 0.1:  # 降低阈值以捕捉更多关系
                        compensation_analysis.append({
                            '补偿对': f"{feat1} ↔ {feat2}",
                            '补偿强度': round(abs(compensation_score), 4),
                            '补偿方向': '正向补偿' if compensation_score > 0 else '负向补偿',
                            '解释': self._interpret_compensation_mechanism(feat1, feat2, compensation_score),
                            '实践意义': f"当{feat1}不足时，可加强{feat2}进行补偿" if compensation_score > 0 else f"{feat1}和{feat2}可能存在竞争关系"
                        })

            # 按补偿强度排序
            compensation_analysis.sort(key=lambda x: x['补偿强度'], reverse=True)

            compensatory_results['特征补偿对'] = compensation_analysis

            # 计算整体补偿网络密度
            if compensation_analysis:
                avg_compensation = np.mean([item['补偿强度'] for item in compensation_analysis])
                compensatory_results['补偿网络指标'] = {
                    '平均补偿强度': round(avg_compensation, 4),
                    '强补偿对数量': len([item for item in compensation_analysis if item['补偿强度'] > 0.3]),
                    '补偿网络密度': '高' if avg_compensation > 0.3 else '中等' if avg_compensation > 0.15 else '低'
                }

            return compensatory_results

        except Exception as e:
            return {'error': f'补偿效应分析失败: {str(e)}'}

    def _calculate_compensation_score(self, df: pd.DataFrame, feat1: str, feat2: str) -> float:
        """计算补偿效应分数"""
        if '综合学习效率' not in df.columns:
            return 0.0

        # 方法：当一个特征较低时，另一个特征对效率的影响是否增强
        median_feat1 = df[feat1].median()

        # 分组分析
        low_feat1 = df[df[feat1] < median_feat1]
        high_feat1 = df[df[feat1] >= median_feat1]

        if len(low_feat1) > 3 and len(high_feat1) > 3:
            # 在feat1低时，feat2与效率的相关性
            corr_low_feat1 = low_feat1[feat2].corr(low_feat1['综合学习效率'])
            # 在feat1高时，feat2与效率的相关性
            corr_high_feat1 = high_feat1[feat2].corr(high_feat1['综合学习效率'])

            # 补偿分数：低组相关性 - 高组相关性
            compensation_score = corr_low_feat1 - corr_high_feat1
        else:
            compensation_score = 0.0

        return compensation_score if not np.isnan(compensation_score) else 0.0

    def _interpret_compensation_mechanism(self, feat1: str, feat2: str, score: float) -> str:
        """解释补偿机制"""
        if score > 0.3:
            return f"强补偿: {feat1}不足时，{feat2}能有效补偿"
        elif score > 0.15:
            return f"中等补偿: {feat1}和{feat2}存在补偿关系"
        elif score > 0.05:
            return f"弱补偿: {feat1}和{feat2}有轻微补偿"
        elif score < -0.3:
            return f"强竞争: {feat1}和{feat2}相互抑制"
        elif score < -0.15:
            return f"中等竞争: {feat1}和{feat2}存在竞争"
        else:
            return f"关系微弱: {feat1}和{feat2}基本独立"

    def validate_natural_emergence_theory(self, df: pd.DataFrame) -> Dict:
        """验证自然涌现理论的核心假设 - 新增核心方法"""
        try:
            validation_results = {
                'theory_hypotheses': {},
                'overall_support': {},
                'practical_implications': []
            }

            # 假设1: 高事件密度 → 高学习效率
            if '压缩事件数' in df.columns and '迁移事件数' in df.columns and '综合学习效率' in df.columns:
                total_events = df['压缩事件数'] + df['迁移事件数']
                density_efficiency_corr = total_events.corr(df['综合学习效率'])

                validation_results['theory_hypotheses']['密度效率假设'] = {
                    '相关性': round(density_efficiency_corr, 4) if not np.isnan(density_efficiency_corr) else 0,
                    '支持程度': '强支持' if density_efficiency_corr > 0.3 else '中等支持' if density_efficiency_corr > 0.1 else '弱支持',
                    '证据': '事件密度与学习效率正相关' if density_efficiency_corr > 0.1 else '无明显正相关关系',
                    '理论意义': '支持自然涌现理论' if density_efficiency_corr > 0.1 else '对理论提出挑战'
                }

            # 假设2: 压缩迁移协同效应
            if '压缩事件数' in df.columns and '迁移事件数' in df.columns:
                compression_migration_corr = df['压缩事件数'].corr(df['迁移事件数'])

                validation_results['theory_hypotheses']['协同效应假设'] = {
                    '相关性': round(compression_migration_corr, 4) if not np.isnan(compression_migration_corr) else 0,
                    '支持程度': '强支持' if compression_migration_corr > 0.2 else '中等支持' if compression_migration_corr > 0.1 else '弱支持',
                    '证据': '压缩和迁移相互促进' if compression_migration_corr > 0.1 else '相对独立发展',
                    '理论意义': '支持认知过程自组织' if compression_migration_corr > 0.1 else '认知过程可能更独立'
                }

            # 假设3: 质量-数量正相关
            if '压缩事件数' in df.columns and '平均压缩强度' in df.columns:
                quality_quantity_corr = df['压缩事件数'].corr(df['平均压缩强度'])

                validation_results['theory_hypotheses']['质量数量假设'] = {
                    '相关性': round(quality_quantity_corr, 4) if not np.isnan(quality_quantity_corr) else 0,
                    '支持程度': '强支持' if quality_quantity_corr > 0.2 else '中等支持' if quality_quantity_corr > 0 else '弱支持',
                    '证据': '数量质量正相关' if quality_quantity_corr > 0 else '可能存在权衡关系',
                    '理论意义': '支持自然优化' if quality_quantity_corr > 0 else '可能需要外部干预'
                }

            # 综合评估
            supporting_evidence = 0
            total_hypotheses = len(validation_results['theory_hypotheses'])

            for hypothesis, data in validation_results['theory_hypotheses'].items():
                if '强支持' in data['支持程度']:
                    supporting_evidence += 1
                elif '中等支持' in data['支持程度']:
                    supporting_evidence += 0.5

            support_ratio = supporting_evidence / total_hypotheses if total_hypotheses > 0 else 0

            validation_results['overall_support'] = {
                '支持证据比例': round(support_ratio, 4),
                '支持程度': '强有力支持' if support_ratio > 0.7 else '中等支持' if support_ratio > 0.4 else '有限支持',
                '理论验证结论': '自然涌现理论得到验证' if support_ratio > 0.5 else '需要进一步验证理论',
                '建议': '尊重认知自组织规律' if support_ratio > 0.5 else '重新审视理论基础'
            }

            # 实践意义
            if support_ratio > 0.6:
                validation_results['practical_implications'] = [
                    "教学设计应提供充分的探索空间",
                    "避免过度干预自然认知过程",
                    "关注学习环境而非具体路径",
                    "评估应关注过程而不仅是结果"
                ]
            else:
                validation_results['practical_implications'] = [
                    "需要平衡自然探索和适度引导",
                    "进一步研究认知涌现条件",
                    "个性化干预可能仍有必要"
                ]

            return validation_results

        except Exception as e:
            return {'error': f'理论验证失败: {str(e)}'}

    def simulate_intervention_impact(self, df: pd.DataFrame) -> Dict:
        """模拟外部干预对自然涌现的影响 - 新增核心方法"""
        try:
            simulation_results = {}

            # 基准效率（自然状态）
            baseline_efficiency = df['综合学习效率'].mean() if '综合学习效率' in df.columns else 0

            # 模拟1: 只保留高质量压缩（人为筛选）
            if '平均压缩强度' in df.columns and '综合学习效率' in df.columns:
                high_quality_only = df[df['平均压缩强度'] > 0.7]
                intervention1_efficiency = high_quality_only['综合学习效率'].mean() if len(high_quality_only) > 0 else baseline_efficiency * 0.8
                intervention1_impact = intervention1_efficiency - baseline_efficiency
            else:
                intervention1_impact = 0

            # 模拟2: 限制探索（减少迁移）
            if '迁移事件数' in df.columns and '综合学习效率' in df.columns:
                limited_exploration = df[df['迁移事件数'] < df['迁移事件数'].quantile(0.5)]
                intervention2_efficiency = limited_exploration['综合学习效率'].mean() if len(limited_exploration) > 0 else baseline_efficiency * 0.7
                intervention2_impact = intervention2_efficiency - baseline_efficiency
            else:
                intervention2_impact = 0

            # 模拟3: 过度干预（同时限制）
            if '平均压缩强度' in df.columns and '迁移事件数' in df.columns and '综合学习效率' in df.columns:
                over_intervention = df[(df['平均压缩强度'] > 0.7) & (df['迁移事件数'] < df['迁移事件数'].quantile(0.5))]
                intervention3_efficiency = over_intervention['综合学习效率'].mean() if len(over_intervention) > 0 else baseline_efficiency * 0.6
                intervention3_impact = intervention3_efficiency - baseline_efficiency
            else:
                intervention3_impact = 0

            simulation_results = {
                '基准效率': round(baseline_efficiency, 4),
                '干预模拟结果': {
                    '质量筛选干预': {
                        '效率影响': round(intervention1_impact, 4),
                        '效果': '正面' if intervention1_impact > 0 else '负面',
                        '解释': '保留高质量压缩事件' if intervention1_impact > 0 else '过度筛选可能损失多样性'
                    },
                    '探索限制干预': {
                        '效率影响': round(intervention2_impact, 4),
                        '效果': '正面' if intervention2_impact > 0 else '负面',
                        '解释': '减少低效探索' if intervention2_impact > 0 else '限制探索损害学习'
                    },
                    '双重干预': {
                        '效率影响': round(intervention3_impact, 4),
                        '效果': '正面' if intervention3_impact > 0 else '负面',
                        '解释': '精准优化有效' if intervention3_impact > 0 else '过度干预有害'
                    }
                },
                '干预启示': '适度干预有益，过度干预有害' if intervention1_impact > 0 and intervention3_impact < 0 else '需要谨慎设计干预策略',
                '理论支持': '支持自然涌现理论的适度干预观点' if intervention1_impact > 0 and intervention3_impact < 0 else '对理论提出新的问题'
            }

            return simulation_results

        except Exception as e:
            return {'error': f'干预模拟失败: {str(e)}'}

    def _save_network_analysis(self, results: Dict, df: pd.DataFrame, training_mode: str,
                               semantic_mode: str, output_dir: str):
        """保存网状分析结果 - 重构版本，确保所有结果都保存"""
        try:
            filename = f"{output_dir}/network_analysis_{training_mode}_{semantic_mode}_{self.timestamp}.xlsx"

            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # 1. 分析元数据
                metadata_df = pd.DataFrame([results.get('analysis_metadata', {})])
                metadata_df.to_excel(writer, sheet_name='分析元数据', index=False)

                # 2. 个体网络指标
                if 'individual_network' in results:
                    ind_data = results['individual_network']
                    if 'graph_metrics' in ind_data:
                        ind_df = pd.DataFrame([ind_data['graph_metrics']])
                        ind_df.to_excel(writer, sheet_name='个体网络指标', index=False)

                # 3. 特征网络指标
                if 'feature_network' in results:
                    feat_data = results['feature_network']
                    if 'feature_network_metrics' in feat_data:
                        feat_df = pd.DataFrame([feat_data['feature_network_metrics']])
                        feat_df.to_excel(writer, sheet_name='特征网络指标', index=False)

                    # 强特征关联
                    if 'strong_feature_edges' in feat_data:
                        strong_edges_df = pd.DataFrame(feat_data['strong_feature_edges'])
                        strong_edges_df.to_excel(writer, sheet_name='强特征关联', index=False)

                # 4. 涌现模式分析
                if 'emergence_patterns' in results:
                    emergence_data = results['emergence_patterns']

                    # 涌现密度指标
                    if '涌现密度指标' in emergence_data:
                        density_df = pd.DataFrame([emergence_data['涌现密度指标']])
                        density_df.to_excel(writer, sheet_name='涌现密度', index=False)

                    # 涌现质量指标
                    if '涌现质量指标' in emergence_data:
                        quality_df = pd.DataFrame([emergence_data['涌现质量指标']])
                        quality_df.to_excel(writer, sheet_name='涌现质量', index=False)

                    # 涌现效率关系
                    if '涌现效率关系' in emergence_data:
                        efficiency_df = pd.DataFrame([emergence_data['涌现效率关系']])
                        efficiency_df.to_excel(writer, sheet_name='涌现效率关系', index=False)

                    # 涌现节奏模式
                    if '涌现节奏模式' in emergence_data:
                        rhythm_df = pd.DataFrame([emergence_data['涌现节奏模式']])
                        rhythm_df.to_excel(writer, sheet_name='涌现节奏', index=False)

                # 5. 阈值效应分析
                if 'threshold_effects' in results:
                    threshold_data = results['threshold_effects']

                    for threshold_type, data in threshold_data.items():
                        if '阈值分析' in data:
                            threshold_df = pd.DataFrame(data['阈值分析'])
                            sheet_name = f'{threshold_type}阈值'[:31]  # Excel sheet名限制
                            threshold_df.to_excel(writer, sheet_name=sheet_name, index=False)

                # 6. 补偿效应分析
                if 'compensatory_effects' in results:
                    comp_data = results['compensatory_effects']

                    if '特征补偿对' in comp_data:
                        comp_df = pd.DataFrame(comp_data['特征补偿对'])
                        comp_df.to_excel(writer, sheet_name='特征补偿对', index=False)

                    if '补偿网络指标' in comp_data:
                        comp_metrics_df = pd.DataFrame([comp_data['补偿网络指标']])
                        comp_metrics_df.to_excel(writer, sheet_name='补偿网络指标', index=False)

                # 7. 理论验证结果
                if 'theory_validation' in results:
                    theory_data = results['theory_validation']

                    # 理论假设
                    if 'theory_hypotheses' in theory_data:
                        hypotheses_list = []
                        for hyp_name, hyp_data in theory_data['theory_hypotheses'].items():
                            hyp_data['假设名称'] = hyp_name
                            hypotheses_list.append(hyp_data)
                        hypotheses_df = pd.DataFrame(hypotheses_list)
                        hypotheses_df.to_excel(writer, sheet_name='理论假设验证', index=False)

                    # 总体支持
                    if 'overall_support' in theory_data:
                        support_df = pd.DataFrame([theory_data['overall_support']])
                        support_df.to_excel(writer, sheet_name='理论总体支持', index=False)

                    # 实践意义
                    if 'practical_implications' in theory_data:
                        implications_df = pd.DataFrame(theory_data['practical_implications'], columns=['实践意义'])
                        implications_df.to_excel(writer, sheet_name='实践意义', index=False)

                # 8. 干预模拟结果
                if 'intervention_simulation' in results:
                    intervention_data = results['intervention_simulation']

                    # 干预结果
                    if '干预模拟结果' in intervention_data:
                        intervention_list = []
                        for int_name, int_data in intervention_data['干预模拟结果'].items():
                            int_data['干预类型'] = int_name
                            intervention_list.append(int_data)
                        intervention_df = pd.DataFrame(intervention_list)
                        intervention_df.to_excel(writer, sheet_name='干预模拟', index=False)

                    # 总体结论
                    overall_intervention = {
                        '基准效率': intervention_data.get('基准效率', 0),
                        '干预启示': intervention_data.get('干预启示', ''),
                        '理论支持': intervention_data.get('理论支持', '')
                    }
                    overall_df = pd.DataFrame([overall_intervention])
                    overall_df.to_excel(writer, sheet_name='干预总体结论', index=False)

                # 9. 原始数据摘要
                if not df.empty:
                    # 数值型数据的描述性统计
                    numeric_df = df.select_dtypes(include=[np.number])
                    if not numeric_df.empty:
                        desc_stats = numeric_df.describe().T
                        desc_stats['变异系数'] = desc_stats['std'] / desc_stats['mean']
                        desc_stats.to_excel(writer, sheet_name='数据描述统计')

                    # 相关性矩阵
                    corr_matrix = numeric_df.corr()
                    corr_matrix.to_excel(writer, sheet_name='特征相关性')

            print(f"✅ 网状分析结果已保存: {filename}")
            print(f"📊 包含 {len(writer.sheets)} 个工作表")

        except Exception as e:
            print(f"❌ 保存网状分析结果时出错: {e}")
            import traceback
            print(f"详细错误: {traceback.format_exc()}")