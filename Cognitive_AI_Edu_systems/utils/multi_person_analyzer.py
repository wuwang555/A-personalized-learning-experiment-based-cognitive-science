import pandas as pd
import numpy as np
from typing import List, Dict, Any
import os
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from statsmodels.formula.api import ols
import statsmodels.api as sm

class MultiPersonAnalyzer:
    """多人测试统计分析器"""

    def __init__(self, output_dir="population_results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.population_results = []
        self.cluster_analysis = {}

    def add_population_results(self, population_results: List[Dict]):
        """添加人群结果"""
        self.population_results.extend(population_results)

    def analyze_population_performance(self, training_mode: str, semantic_mode: str):
        """分析人群表现 - 修复返回值版本"""
        if not self.population_results:
            print("⚠️ 没有人群结果数据")
            return pd.DataFrame(), {}, {}, {}  # 🆕 返回4个空值

        print(f"📊 开始分析{len(self.population_results)}人的{training_mode}模式表现...")

        # 提取关键指标
        performance_data = []
        for i, result in enumerate(self.population_results):
            individual_data = self._extract_individual_metrics(result, i)
            performance_data.append(individual_data)

        # 创建DataFrame
        df = pd.DataFrame(performance_data)

        # 聚类分析
        cluster_results = self._perform_cluster_analysis(df)

        # 🆕 修复：确保返回4个值
        try:
            results = self.enhanced_population_analysis(df, cluster_results, training_mode, semantic_mode)
            if len(results) == 4:
                return results
            else:
                print(f"⚠️ 增强分析返回了 {len(results)} 个值，期望4个")
                return df, cluster_results, {}, {}
        except Exception as e:
            print(f"❌ 增强分析失败: {e}")
            # 返回基础分析结果
            return df, cluster_results, {}, {}

    def _extract_individual_metrics(self, result: Dict, individual_id: int) -> Dict:
        """提取个体关键指标 - 修复版本"""
        profile = result['profile']
        training_result = result['result']

        # 基础学习特征
        metrics = {
            '个体ID': individual_id,
            '专注力': profile.get('focus_strength', 0.5),
            '探索性': profile.get('exploration_tendency', 0.5),
            '记忆持久性': profile.get('memory_persistence', 0.5),
            '抽象能力': profile.get('abstraction_ability', 0.5),
            '跨领域能力': profile.get('cross_domain_facility', 0.5),
        }

        # 训练结果指标
        if 'improvement' in training_result:
            metrics['能耗改善率'] = training_result['improvement']
        elif 'final_energy' in training_result and 'energy_history' in training_result:
            initial_energy = training_result['energy_history'][0] if training_result['energy_history'] else 1
            final_energy = training_result['final_energy']
            metrics['能耗改善率'] = (initial_energy - final_energy) / initial_energy * 100

        # 压缩相关指标 - 🆕 修复高质量压缩数的计算
        compression_history = training_result.get('compression_history', [])
        metrics['压缩事件数'] = len(compression_history)

        # 🆕 修复：正确计算平均压缩强度
        compression_strengths = [c.get('compression_strength', 0) for c in compression_history if
                                 c.get('compression_strength')]
        metrics['平均压缩强度'] = np.mean(compression_strengths) if compression_strengths else 0

        # 🆕 修复：高质量压缩的标准应该是强度 > 0.6
        metrics['高质量压缩数'] = len([c for c in compression_history if c.get('compression_strength', 0) > 0.6])

        # 迁移相关指标
        migration_history = training_result.get('migration_history', [])
        metrics['迁移事件数'] = len(migration_history)

        # 🆕 修复：迁移类型数的计算
        unique_migrations = len(set(
            (m.get('principle_node', ''), m.get('from_node', ''), m.get('to_node', ''))
            for m in migration_history
            if m.get('principle_node') and m.get('from_node') and m.get('to_node')
        ))
        metrics['迁移类型数'] = unique_migrations

        # 🆕 修复：平均迁移效率的计算
        migration_efficiencies = [m.get('efficiency', 0) for m in migration_history if m.get('efficiency')]
        metrics['平均迁移效率'] = np.mean(migration_efficiencies) if migration_efficiencies else 0

        # 计算综合学习效率得分
        metrics['综合学习效率'] = self._calculate_comprehensive_efficiency(metrics)

        # 🆕 添加数据验证
        if not self._validate_metrics_data(metrics):
            print(f"⚠️ 用户{individual_id}的数据验证失败，可能需要检查训练过程")

        return metrics

    def _calculate_comprehensive_efficiency(self, metrics: Dict) -> float:
        """修复版本的综合学习效率得分计算"""

        # 1. 能耗改善 (40%) - 最重要的指标
        energy_improvement = metrics.get('能耗改善率', 0)
        energy_score = min(energy_improvement / 50.0, 1.0) * 40  # 最大40分

        # 2. 压缩质量 (30%) - 修复计算逻辑
        compression_events = metrics.get('压缩事件数', 0)
        avg_compression_strength = metrics.get('平均压缩强度', 0)
        high_quality_compressions = metrics.get('高质量压缩数', 0)

        # 🆕 修复：使用高质量压缩比例而不是原始数量
        if compression_events > 0:
            compression_quality = (high_quality_compressions / compression_events) * avg_compression_strength
        else:
            compression_quality = 0
        compression_score = min(compression_quality, 1.0) * 30

        # 3. 迁移效率 (20%) - 修复计算逻辑
        migration_events = metrics.get('迁移事件数', 0)
        migration_types = metrics.get('迁移类型数', 0)
        avg_migration_efficiency = metrics.get('平均迁移效率', 0)

        # 🆕 修复：考虑迁移多样性和效率的平衡
        if migration_events > 0:
            migration_diversity = migration_types / migration_events  # 多样性比例
            migration_quality = migration_diversity * avg_migration_efficiency
        else:
            migration_quality = 0
        migration_score = min(migration_quality, 1.0) * 20

        # 4. 学习风格适应性 (10%) - 专注与探索的平衡
        focus = metrics.get('专注力', 0.5)
        exploration = metrics.get('探索性', 0.5)
        # 平衡得分：越接近0.5（平衡）得分越高
        balance_score = 1.0 - abs(focus - exploration) * 2
        style_score = max(0, balance_score) * 10

        total_score = energy_score + compression_score + migration_score + style_score

        # 🆕 调试输出
        print(
            f"  效率计算: 能耗{energy_score:.1f} + 压缩{compression_score:.1f} + 迁移{migration_score:.1f} + 风格{style_score:.1f} = {total_score:.1f}")
        print(
            f"    压缩: 事件{compression_events}, 高质量{high_quality_compressions}, 强度{avg_compression_strength:.3f}")
        print(f"    迁移: 事件{migration_events}, 类型{migration_types}, 效率{avg_migration_efficiency:.3f}")

        return total_score

    def _perform_cluster_analysis(self, df: pd.DataFrame) -> Dict:
        """执行聚类分析"""
        # 选择特征列
        feature_columns = ['专注力', '探索性', '抽象能力', '能耗改善率', '高质量压缩数', '迁移类型数', '综合学习效率']
        features = df[feature_columns].fillna(0)

        # 标准化特征
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        # 确定最佳聚类数（2-4个）
        n_clusters = min(4, max(2, len(df) // 3))

        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features_scaled)

        df['学习类型'] = cluster_labels

        # 分析每个簇的特征
        cluster_analysis = {}
        for cluster_id in range(n_clusters):
            cluster_data = df[df['学习类型'] == cluster_id]
            cluster_center = kmeans.cluster_centers_[cluster_id]

            cluster_analysis[cluster_id] = {
                'size': len(cluster_data),
                'center_features': dict(zip(feature_columns, cluster_center)),
                'avg_efficiency': cluster_data['综合学习效率'].mean(),
                'learning_type': self._classify_learning_type(cluster_center),
                'members': cluster_data['个体ID'].tolist()
            }

        return cluster_analysis

    def _classify_learning_type(self, cluster_center: np.ndarray) -> str:
        """根据簇中心特征分类学习类型"""
        # 假设特征顺序: ['专注力', '探索性', '抽象能力', '能耗改善率', '高质量压缩数', '迁移类型数', '综合学习效率']
        focus, exploration, abstraction, energy_improvement, compression, migration, overall = cluster_center

        if focus > 0.5 and exploration < 0:
            return "深度专注型"
        elif exploration > 0.5 and focus < 0:
            return "广泛探索型"
        elif abstraction > 0.5:
            return "抽象思维型"
        elif compression > migration:
            return "概念整合型"
        elif migration > compression:
            return "迁移应用型"
        elif energy_improvement > 0:
            return "高效学习型"
        else:
            return "平衡发展型"

    def _save_population_analysis(self, df: pd.DataFrame, cluster_results: Dict,
                                  training_mode: str, semantic_mode: str):
        """保存人群分析结果"""
        filename = f"{self.output_dir}/population_{training_mode}_{semantic_mode}_{self.timestamp}.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 1. 个体表现总表
            df.to_excel(writer, sheet_name='个体表现总表', index=False)

            # 2. 聚类分析结果
            cluster_data = []
            for cluster_id, analysis in cluster_results.items():
                cluster_data.append({
                    '学习类型ID': cluster_id,
                    '学习类型名称': analysis['learning_type'],
                    '人数': analysis['size'],
                    '平均学习效率': round(analysis['avg_efficiency'], 1),
                    '典型专注力': round(analysis['center_features']['专注力'], 2),
                    '典型探索性': round(analysis['center_features']['探索性'], 2),
                    '典型抽象能力': round(analysis['center_features']['抽象能力'], 2),
                    '成员ID': ', '.join(map(str, analysis['members']))
                })

            pd.DataFrame(cluster_data).to_excel(writer, sheet_name='学习类型聚类', index=False)

            # 3. 压缩质量对比
            compression_stats = self._analyze_compression_quality(df)
            pd.DataFrame(compression_stats).to_excel(writer, sheet_name='压缩质量对比', index=False)

            # 4. 迁移效率分析
            migration_stats = self._analyze_migration_efficiency(df)
            pd.DataFrame(migration_stats).to_excel(writer, sheet_name='迁移效率分析', index=False)

            # 5. 学习风格与效果相关性
            correlation_analysis = self._analyze_correlations(df)
            pd.DataFrame(correlation_analysis).to_excel(writer, sheet_name='相关性分析', index=False)

        print(f"✅ 人群分析结果已保存: {filename}")

    def _analyze_compression_quality(self, df: pd.DataFrame) -> List[Dict]:
        """分析压缩质量对比 - 修复版本"""
        stats = []

        # 按学习类型分组分析
        if '学习类型' in df.columns:
            for cluster_id in df['学习类型'].unique():
                cluster_data = df[df['学习类型'] == cluster_id]

                total_compressions = cluster_data['压缩事件数'].sum()
                high_quality_compressions = cluster_data['高质量压缩数'].sum()

                # 🆕 修复：正确计算高质量压缩比例
                if total_compressions > 0:
                    high_quality_ratio = high_quality_compressions / total_compressions * 100
                else:
                    high_quality_ratio = 0

                # 🆕 修复：压缩效率得分计算
                avg_compression_strength = cluster_data['平均压缩强度'].mean()
                compression_efficiency = high_quality_ratio * avg_compression_strength / 100

                stats.append({
                    '分组': f'学习类型{cluster_id}',
                    '平均压缩事件数': round(cluster_data['压缩事件数'].mean(), 1),
                    '平均压缩强度': round(cluster_data['平均压缩强度'].mean(), 3),
                    '高质量压缩比例': round(high_quality_ratio, 1),
                    '压缩效率得分': round(compression_efficiency, 1)  # 现在是0-1范围的得分
                })

        # 总体统计
        total_compressions_all = df['压缩事件数'].sum()
        high_quality_compressions_all = df['高质量压缩数'].sum()

        if total_compressions_all > 0:
            high_quality_ratio_all = high_quality_compressions_all / total_compressions_all * 100
        else:
            high_quality_ratio_all = 0

        avg_compression_strength_all = df['平均压缩强度'].mean()
        compression_efficiency_all = high_quality_ratio_all * avg_compression_strength_all / 100

        stats.append({
            '分组': '全体平均',
            '平均压缩事件数': round(df['压缩事件数'].mean(), 1),
            '平均压缩强度': round(df['平均压缩强度'].mean(), 3),
            '高质量压缩比例': round(high_quality_ratio_all, 1),
            '压缩效率得分': round(compression_efficiency_all, 1)
        })

        return stats

    def _analyze_migration_efficiency(self, df: pd.DataFrame) -> List[Dict]:
        """分析迁移效率 - 修复版本"""
        stats = []

        if '学习类型' in df.columns:
            for cluster_id in df['学习类型'].unique():
                cluster_data = df[df['学习类型'] == cluster_id]

                migration_events = cluster_data['迁移事件数'].sum()
                migration_types = cluster_data['迁移类型数'].sum()

                # 🆕 修复：迁移多样性得分计算
                if migration_events > 0:
                    migration_diversity = migration_types / migration_events * 100
                else:
                    migration_diversity = 0

                stats.append({
                    '分组': f'学习类型{cluster_id}',
                    '平均迁移事件数': round(cluster_data['迁移事件数'].mean(), 1),
                    '平均迁移类型数': round(cluster_data['迁移类型数'].mean(), 1),
                    '平均迁移效率': round(cluster_data['平均迁移效率'].mean(), 3),
                    '迁移多样性得分': round(migration_diversity, 1)
                })

        # 总体统计
        migration_events_all = df['迁移事件数'].sum()
        migration_types_all = df['迁移类型数'].sum()

        if migration_events_all > 0:
            migration_diversity_all = migration_types_all / migration_events_all * 100
        else:
            migration_diversity_all = 0

        stats.append({
            '分组': '全体平均',
            '平均迁移事件数': round(df['迁移事件数'].mean(), 1),
            '平均迁移类型数': round(df['迁移类型数'].mean(), 1),
            '平均迁移效率': round(df['平均迁移效率'].mean(), 3),
            '迁移多样性得分': round(migration_diversity_all, 1)
        })

        return stats

    def _analyze_correlations(self, df: pd.DataFrame) -> List[Dict]:
        """分析学习风格与效果的相关性"""
        correlations = []

        # 计算各特征与学习效率的相关性
        features = ['专注力', '探索性', '记忆持久性', '抽象能力', '跨领域能力']
        target = '综合学习效率'

        for feature in features:
            if feature in df.columns and target in df.columns:
                correlation = df[feature].corr(df[target])
                correlations.append({
                    '学习特征': feature,
                    '与学习效率相关性': round(correlation, 3),
                    '相关性强度': '强' if abs(correlation) > 0.5 else '中等' if abs(correlation) > 0.3 else '弱',
                    '影响方向': '正相关' if correlation > 0 else '负相关'
                })

        return correlations

    def _generate_population_visualizations(self, df: pd.DataFrame, cluster_results: Dict,
                                            training_mode: str, semantic_mode: str):
        """生成人群可视化图表"""
        try:
            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
            plt.rcParams['axes.unicode_minus'] = False

            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'{training_mode}模式 - {semantic_mode}语义人群分析', fontsize=16)

            # 1. 学习效率分布
            axes[0, 0].hist(df['综合学习效率'], bins=10, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, 0].set_title('学习效率分布')
            axes[0, 0].set_xlabel('综合学习效率得分')
            axes[0, 0].set_ylabel('人数')

            # 2. 学习类型分布
            if '学习类型' in df.columns:
                type_counts = df['学习类型'].value_counts().sort_index()
                axes[0, 1].pie(type_counts.values, labels=[f'类型{i}' for i in type_counts.index],
                               autopct='%1.1f%%', startangle=90)
                axes[0, 1].set_title('学习类型分布')

            # 3. 特征相关性热力图
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            correlation_matrix = df[numeric_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                        ax=axes[1, 0], fmt='.2f')
            axes[1, 0].set_title('特征相关性热力图')

            # 4. 压缩 vs 迁移散点图
            axes[1, 1].scatter(df['高质量压缩数'], df['迁移类型数'],
                               c=df['综合学习效率'] if '综合学习效率' in df.columns else 'blue',
                               alpha=0.6, cmap='viridis')
            axes[1, 1].set_xlabel('高质量压缩数')
            axes[1, 1].set_ylabel('迁移类型数')
            axes[1, 1].set_title('压缩能力 vs 迁移能力')
            if '综合学习效率' in df.columns:
                plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])

            plt.tight_layout()
            plt.savefig(
                f"{self.output_dir}/population_visualization_{training_mode}_{semantic_mode}_{self.timestamp}.png",
                dpi=300, bbox_inches='tight')
            plt.close()

            print(f"📈 人群可视化图表已保存")

        except Exception as e:
            print(f"⚠️ 生成可视化时出错: {e}")

    #聚类分组相关性
    def analyze_cluster_correlations(self, df: pd.DataFrame) -> Dict:
        """分析每个聚类内部的特征相关性"""
        cluster_correlations = {}

        if '学习类型' not in df.columns:
            return cluster_correlations

        features = ['专注力', '探索性', '记忆持久性', '抽象能力', '跨领域能力']
        target = '综合学习效率'

        for cluster_id in sorted(df['学习类型'].unique()):
            cluster_data = df[df['学习类型'] == cluster_id]

            if len(cluster_data) < 3:  # 至少需要3个样本
                continue

            correlations = {}
            for feature in features:
                if feature in cluster_data.columns and target in cluster_data.columns:
                    correlation = cluster_data[feature].corr(cluster_data[target])
                    correlations[feature] = {
                        '相关系数': round(correlation, 3),
                        '相关性强度': '强' if abs(correlation) > 0.5 else '中等' if abs(correlation) > 0.3 else '弱',
                        '影响方向': '正相关' if correlation > 0 else '负相关',
                        '样本数量': len(cluster_data)
                    }

            cluster_correlations[f'学习类型{cluster_id}'] = correlations

        return cluster_correlations

    #方差分析
    def perform_anova_analysis(self, df: pd.DataFrame) -> Dict:
        """执行多因素方差分析"""
        if '学习类型' not in df.columns:
            return {}

        try:
            # 单因素方差分析：学习类型对学习效率的影响
            groups = [df[df['学习类型'] == i]['综合学习效率'].values
                      for i in sorted(df['学习类型'].unique())
                      if len(df[df['学习类型'] == i]) >= 2]

            if len(groups) >= 2:
                f_stat, p_value = stats.f_oneway(*groups)
                anova_result = {
                    'F统计量': round(f_stat, 3),
                    'P值': round(p_value, 5),
                    '显著性': '显著' if p_value < 0.05 else '不显著'
                }
            else:
                anova_result = {'错误': '分组样本不足'}

            # 多因素方差分析：各学习特征对学习效率的影响
            formula = '综合学习效率 ~ 专注力 + 探索性 + 记忆持久性 + 抽象能力 + 跨领域能力'
            model = ols(formula, data=df).fit()
            anova_table = sm.stats.anova_lm(model, typ=2)

            # 格式化结果
            factor_anova = {}
            for factor in anova_table.index:
                factor_anova[factor] = {
                    'F值': round(anova_table.loc[factor, 'F'], 3),
                    'P值': round(anova_table.loc[factor, 'PR(>F)'], 5),
                    '显著性': '显著' if anova_table.loc[factor, 'PR(>F)'] < 0.05 else '不显著'
                }

            return {
                '学习类型方差分析': anova_result,
                '多因素方差分析': factor_anova
            }

        except Exception as e:
            print(f"方差分析出错: {e}")
            return {'错误': str(e)}

    def enhanced_population_analysis(self, df: pd.DataFrame, cluster_results: Dict,
                                     training_mode: str, semantic_mode: str):
        """增强的人群分析 - 确保返回4个值"""

        # 原有的分析
        self._save_population_analysis(df, cluster_results, training_mode, semantic_mode)
        self._generate_population_visualizations(df, cluster_results, training_mode, semantic_mode)

        # 🆕 新增分析
        print("\n📊 增强分析结果:")
        print("=" * 50)

        # 1. 总体相关性
        print("\n🔍 总体相关性分析:")
        correlation_analysis = self._analyze_correlations(df)
        for corr in correlation_analysis:
            print(f"  {corr['学习特征']}: {corr['与学习效率相关性']} ({corr['相关性强度']}, {corr['影响方向']})")

        # 2. 聚类内相关性
        print("\n🎯 各学习类型内部相关性:")
        cluster_correlations = self.analyze_cluster_correlations(df)
        for cluster, correlations in cluster_correlations.items():
            print(f"\n  {cluster}:")
            for feature, corr_info in correlations.items():
                print(f"    {feature}: {corr_info['相关系数']} ({corr_info['相关性强度']}, {corr_info['影响方向']})")

        # 3. 方差分析
        print("\n📈 方差分析结果:")
        anova_results = self.perform_anova_analysis(df)

        if '学习类型方差分析' in anova_results:
            anova = anova_results['学习类型方差分析']
            print(
                f"  学习类型影响: F={anova.get('F统计量', 'N/A')}, p={anova.get('P值', 'N/A')} ({anova.get('显著性', 'N/A')})")

        if '多因素方差分析' in anova_results:
            print("  各因素影响:")
            for factor, stats in anova_results['多因素方差分析'].items():
                if factor != 'Residual':
                    print(f"    {factor}: F={stats['F值']}, p={stats['P值']} ({stats['显著性']})")

        # 保存增强分析结果
        self._save_enhanced_analysis(df, cluster_correlations, anova_results,
                                     training_mode, semantic_mode)

        # 🆕 确保返回4个值
        return df, cluster_results, cluster_correlations, anova_results

    def _save_enhanced_analysis(self, df: pd.DataFrame, cluster_correlations: Dict,
                                anova_results: Dict, training_mode: str, semantic_mode: str):
        """保存增强分析结果"""
        filename = f"{self.output_dir}/enhanced_analysis_{training_mode}_{semantic_mode}_{self.timestamp}.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 1. 聚类相关性
            cluster_corr_data = []
            for cluster, correlations in cluster_correlations.items():
                for feature, corr_info in correlations.items():
                    cluster_corr_data.append({
                        '学习类型': cluster,
                        '学习特征': feature,
                        '相关系数': corr_info['相关系数'],
                        '相关性强度': corr_info['相关性强度'],
                        '影响方向': corr_info['影响方向'],
                        '样本数量': corr_info['样本数量']
                    })

            if cluster_corr_data:
                pd.DataFrame(cluster_corr_data).to_excel(writer, sheet_name='聚类相关性', index=False)

            # 2. 方差分析结果
            anova_data = []
            if '学习类型方差分析' in anova_results:
                anova = anova_results['学习类型方差分析']
                anova_data.append({
                    '分析类型': '学习类型方差分析',
                    '统计量': f"F={anova.get('F统计量', 'N/A')}",
                    'P值': anova.get('P值', 'N/A'),
                    '显著性': anova.get('显著性', 'N/A')
                })

            if '多因素方差分析' in anova_results:
                for factor, stats in anova_results['多因素方差分析'].items():
                    if factor != 'Residual':
                        anova_data.append({
                            '分析类型': f'因素分析-{factor}',
                            '统计量': f"F={stats['F值']}",
                            'P值': stats['P值'],
                            '显著性': stats['显著性']
                        })

            if anova_data:
                pd.DataFrame(anova_data).to_excel(writer, sheet_name='方差分析', index=False)

            # 3. 学习类型对比
            if '学习类型' in df.columns:
                type_comparison = df.groupby('学习类型').agg({
                    '综合学习效率': ['mean', 'std', 'count'],
                    '专注力': 'mean',
                    '探索性': 'mean',
                    '记忆持久性': 'mean',
                    '抽象能力': 'mean',
                    '跨领域能力': 'mean'
                }).round(3)

                type_comparison.to_excel(writer, sheet_name='学习类型对比')

        print(f"✅ 增强分析结果已保存: {filename}")

    # 在 multi_person_analyzer.py 中添加兼容性方法
    def analyze_population_performance_compatible(self, training_mode: str, semantic_mode: str):
        """兼容性方法 - 确保返回2个值用于旧代码"""
        results = self.analyze_population_performance(training_mode, semantic_mode)

        if len(results) == 4:
            # 只返回前2个值用于兼容
            df, cluster_results, _, _ = results
            return df, cluster_results
        elif len(results) == 2:
            return results
        else:
            print(f"❌ 意外的返回值数量: {len(results)}")
            return pd.DataFrame(), {}

    def _validate_metrics_data(self, metrics: Dict) -> bool:
        """验证指标数据的合理性"""
        # 检查压缩数据
        compression_events = metrics.get('压缩事件数', 0)
        if compression_events > 10000:  # 压缩事件数不应过多
            print(f"⚠️ 警告: 压缩事件数异常高: {compression_events}")
            return False

        # 检查迁移数据
        migration_events = metrics.get('迁移事件数', 0)
        if migration_events > 20000:  # 迁移事件数不应过多
            print(f"⚠️ 警告: 迁移事件数异常高: {migration_events}")
            return False

        # 检查压缩强度范围
        compression_strength = metrics.get('平均压缩强度', 0)
        if not (0 <= compression_strength <= 1):
            print(f"⚠️ 警告: 压缩强度超出范围: {compression_strength}")
            return False

        # 检查迁移效率范围
        migration_efficiency = metrics.get('平均迁移效率', 0)
        if not (0 <= migration_efficiency <= 1):
            print(f"⚠️ 警告: 迁移效率超出范围: {migration_efficiency}")
            return False

        return True

