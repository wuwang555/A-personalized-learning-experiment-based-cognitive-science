import pandas as pd
import numpy as np
from typing import List, Dict, Any
import os
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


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
        """分析人群表现"""
        if not self.population_results:
            print("⚠️ 没有人群结果数据")
            return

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

        # 保存分析结果
        self._save_population_analysis(df, cluster_results, training_mode, semantic_mode)

        # 生成可视化
        self._generate_population_visualizations(df, cluster_results, training_mode, semantic_mode)

        return df, cluster_results

    def _extract_individual_metrics(self, result: Dict, individual_id: int) -> Dict:
        """提取个体关键指标"""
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

        # 压缩相关指标
        compression_history = training_result.get('compression_history', [])
        metrics['压缩事件数'] = len(compression_history)
        metrics['平均压缩强度'] = np.mean(
            [c.get('compression_strength', 0) for c in compression_history]) if compression_history else 0
        metrics['高质量压缩数'] = len([c for c in compression_history if c.get('compression_strength', 0) > 0.6])

        # 迁移相关指标
        migration_history = training_result.get('migration_history', [])
        metrics['迁移事件数'] = len(migration_history)
        unique_migrations = len(set((m.get('principle_node', ''), m.get('from_node', ''), m.get('to_node', ''))
                                    for m in migration_history))
        metrics['迁移类型数'] = unique_migrations
        metrics['平均迁移效率'] = np.mean(
            [m.get('efficiency', 0) for m in migration_history]) if migration_history else 0

        # 计算综合学习效率得分
        metrics['综合学习效率'] = self._calculate_comprehensive_efficiency(metrics)

        return metrics

    def _calculate_comprehensive_efficiency(self, metrics: Dict) -> float:
        """计算综合学习效率得分"""
        # 能耗改善权重最高
        energy_score = min(metrics.get('能耗改善率', 0) / 50.0, 1.0) * 0.4

        # 压缩质量
        compression_score = min(metrics.get('高质量压缩数', 0) / 10.0, 1.0) * 0.3

        # 迁移多样性
        migration_score = min(metrics.get('迁移类型数', 0) / 8.0, 1.0) * 0.2

        # 学习风格适应性（探索性与专注力的平衡）
        focus = metrics.get('专注力', 0.5)
        exploration = metrics.get('探索性', 0.5)
        style_balance = 1.0 - abs(focus - exploration)  # 越平衡得分越高
        style_score = style_balance * 0.1

        return (energy_score + compression_score + migration_score + style_score) * 100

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
        """分析压缩质量对比"""
        stats = []

        # 按学习类型分组分析
        if '学习类型' in df.columns:
            for cluster_id in df['学习类型'].unique():
                cluster_data = df[df['学习类型'] == cluster_id]

                stats.append({
                    '分组': f'学习类型{cluster_id}',
                    '平均压缩事件数': round(cluster_data['压缩事件数'].mean(), 1),
                    '平均压缩强度': round(cluster_data['平均压缩强度'].mean(), 3),
                    '高质量压缩比例': round(cluster_data['高质量压缩数'].sum() / cluster_data['压缩事件数'].sum() * 100,
                                            1) if cluster_data['压缩事件数'].sum() > 0 else 0,
                    '压缩效率得分': round(
                        cluster_data['高质量压缩数'].mean() / max(cluster_data['压缩事件数'].mean(), 1) * 100, 1)
                })

        # 总体统计
        stats.append({
            '分组': '全体平均',
            '平均压缩事件数': round(df['压缩事件数'].mean(), 1),
            '平均压缩强度': round(df['平均压缩强度'].mean(), 3),
            '高质量压缩比例': round(df['高质量压缩数'].sum() / df['压缩事件数'].sum() * 100, 1) if df[
                                                                                                       '压缩事件数'].sum() > 0 else 0,
            '压缩效率得分': round(df['高质量压缩数'].mean() / max(df['压缩事件数'].mean(), 1) * 100, 1)
        })

        return stats

    def _analyze_migration_efficiency(self, df: pd.DataFrame) -> List[Dict]:
        """分析迁移效率"""
        stats = []

        if '学习类型' in df.columns:
            for cluster_id in df['学习类型'].unique():
                cluster_data = df[df['学习类型'] == cluster_id]

                stats.append({
                    '分组': f'学习类型{cluster_id}',
                    '平均迁移事件数': round(cluster_data['迁移事件数'].mean(), 1),
                    '平均迁移类型数': round(cluster_data['迁移类型数'].mean(), 1),
                    '平均迁移效率': round(cluster_data['平均迁移效率'].mean(), 3),
                    '迁移多样性得分': round(
                        cluster_data['迁移类型数'].mean() / max(cluster_data['迁移事件数'].mean(), 1) * 100, 1)
                })

        # 总体统计
        stats.append({
            '分组': '全体平均',
            '平均迁移事件数': round(df['迁移事件数'].mean(), 1),
            '平均迁移类型数': round(df['迁移类型数'].mean(), 1),
            '平均迁移效率': round(df['平均迁移效率'].mean(), 3),
            '迁移多样性得分': round(df['迁移类型数'].mean() / max(df['迁移事件数'].mean(), 1) * 100, 1)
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