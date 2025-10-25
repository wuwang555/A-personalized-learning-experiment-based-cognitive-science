import pandas as pd
import numpy as np
import json
from typing import Dict, List, Any
import os
from datetime import datetime


class CognitiveDataSaver:
    """认知数据保存器 - 优雅的存储方案"""

    def __init__(self, output_dir="cognitive_results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def save_comprehensive_results(self, trainer, graph, concept_list,
                                   compression_ranking, migration_ranking):
        """保存综合结果"""
        base_filename = f"cognitive_analysis_{self.timestamp}"

        # 1. 保存原始压缩事件表
        self._save_compression_events(trainer, base_filename)

        # 2. 保存压缩共现矩阵
        self._save_compression_matrix(trainer, concept_list, base_filename)

        # 3. 保存迁移类型表
        self._save_migration_types(trainer, base_filename)

        # 4. 保存网络状态矩阵
        self._save_network_state(graph, concept_list, base_filename)

        # 5. 保存学习路径建议
        self._save_learning_paths(compression_ranking, migration_ranking, base_filename)

        print(f"✅ 数据已保存到目录: {self.output_dir}")
        print(f"📁 文件名前缀: {base_filename}")

    def _save_compression_events(self, trainer, base_filename):
        """保存原始压缩事件表"""
        compression_data = []

        for event in trainer.compression_history:
            if isinstance(event, dict) and 'center' in event:
                compression_data.append({
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'iteration': event.get('iteration', 0),
                    'center_concept': event['center'],
                    'related_concepts': ', '.join(event.get('related_nodes', [])),
                    'compression_strength': event.get('compression_strength', 0),
                    'cohesion': event.get('cohesion', 0),
                    'energy_sync': event.get('energy_sync', 0),
                    'compression_score': event.get('compression_score', 0),
                    'cluster_type': event.get('cluster_type', 'unknown'),
                    'global_energy': event.get('global_energy', 0)
                })

        if compression_data:
            df = pd.DataFrame(compression_data)
            filename = f"{self.output_dir}/{base_filename}_compression_events.xlsx"
            df.to_excel(filename, index=False, sheet_name='压缩事件明细')
            print(f"📊 压缩事件表: {len(compression_data)} 条记录")

    def _save_compression_matrix(self, trainer, concept_list, base_filename):
        """保存压缩共现矩阵 - 优雅的矩阵形式"""
        # 初始化44x44矩阵
        n_concepts = len(concept_list)
        compression_matrix = np.zeros((n_concepts, n_concepts))
        concept_to_index = {concept: i for i, concept in enumerate(concept_list)}

        # 统计共现次数
        for event in trainer.compression_history:
            if isinstance(event, dict) and 'center' in event:
                center = event['center']
                related_nodes = event.get('related_nodes', [])

                if center in concept_to_index:
                    center_idx = concept_to_index[center]
                    # 自身压缩次数（对角线）
                    compression_matrix[center_idx][center_idx] += 1

                    # 与其他概念的共现次数
                    for related in related_nodes:
                        if related in concept_to_index:
                            related_idx = concept_to_index[related]
                            compression_matrix[center_idx][related_idx] += 1
                            compression_matrix[related_idx][center_idx] += 1

        # 创建DataFrame
        df_matrix = pd.DataFrame(
            compression_matrix,
            index=concept_list,
            columns=concept_list
        )

        # 保存矩阵
        filename = f"{self.output_dir}/{base_filename}_compression_matrix.xlsx"
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            df_matrix.to_excel(writer, sheet_name='压缩共现矩阵')

            # 添加统计信息sheet
            stats_data = []
            for i, concept in enumerate(concept_list):
                total_compressions = compression_matrix[i][i]  # 对角线值
                strong_connections = np.sum(compression_matrix[i] > 0) - 1  # 排除自身

                stats_data.append({
                    '概念': concept,
                    '总压缩次数': total_compressions,
                    '强关联概念数': strong_connections,
                    '平均共现强度': np.mean(compression_matrix[i][compression_matrix[i] > 0]) if np.any(
                        compression_matrix[i] > 0) else 0
                })

            pd.DataFrame(stats_data).to_excel(writer, sheet_name='压缩统计', index=False)

        print(f"🔢 压缩矩阵: {n_concepts}x{n_concepts} 概念矩阵")

    def _save_migration_types(self, trainer, base_filename):
        """保存迁移类型表 - 基于统计模式"""
        migration_data = []

        if hasattr(trainer, 'migration_types'):
            for key, data in trainer.migration_types.items():
                if data['count'] >= 1:  # 只保存出现过的迁移
                    avg_efficiency = data['total_efficiency'] / data['count']
                    avg_domain_span = data['total_domain_span'] / data['count']
                    avg_quality = data['total_principle_quality'] / data['count']

                    migration_data.append({
                        'principle_node': data['principle_node'],
                        'from_node': data['from_node'],
                        'to_node': data['to_node'],
                        'occurrence_count': data['count'],
                        'avg_efficiency': avg_efficiency,
                        'avg_domain_span': avg_domain_span,
                        'avg_principle_quality': avg_quality,
                        'first_detection': data['first_detection'],
                        'last_detection': data['last_detection'],
                        'duration_iterations': data['last_detection'] - data['first_detection'],
                        'sample_path': ' → '.join(data.get('sample_path', [])),
                        'stability_score': self._calculate_stability_score(data)
                    })

        if migration_data:
            df = pd.DataFrame(migration_data)
            filename = f"{self.output_dir}/{base_filename}_migration_types.xlsx"

            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # 主要数据表
                df.to_excel(writer, sheet_name='迁移类型统计', index=False)

                # 迁移质量分析表
                quality_analysis = []
                for migration in migration_data:
                    quality_indicators = []
                    if migration['occurrence_count'] >= 5:
                        quality_indicators.append("高频")
                    if migration['avg_efficiency'] > 0.6:
                        quality_indicators.append("高效")
                    if migration['avg_domain_span'] > 2.0:
                        quality_indicators.append("宽跨度")
                    if migration['duration_iterations'] > 1000:
                        quality_indicators.append("持续")

                    quality_analysis.append({
                        '迁移模式': f"{migration['principle_node']} → {migration['to_node']}",
                        '综合质量': ', '.join(quality_indicators) if quality_indicators else '标准',
                        '教学价值评分': self._calculate_teaching_value(migration)
                    })

                pd.DataFrame(quality_analysis).to_excel(writer, sheet_name='迁移质量分析', index=False)

            print(f"🌉 迁移类型表: {len(migration_data)} 种迁移模式")

    def _save_network_state(self, graph, concept_list, base_filename):
        """保存网络状态矩阵 - 认知能耗关系"""
        n_concepts = len(concept_list)
        energy_matrix = np.full((n_concepts, n_concepts), np.nan)  # 用NaN表示无连接
        concept_to_index = {concept: i for i, concept in enumerate(concept_list)}

        # 填充能耗矩阵
        for i, concept1 in enumerate(concept_list):
            for j, concept2 in enumerate(concept_list):
                if i == j:
                    energy_matrix[i][j] = 0  # 自身连接能耗为0
                elif graph.has_edge(concept1, concept2):
                    energy_matrix[i][j] = graph[concept1][concept2]['weight']

        # 创建DataFrame
        df_energy = pd.DataFrame(
            energy_matrix,
            index=concept_list,
            columns=concept_list
        )

        filename = f"{self.output_dir}/{base_filename}_network_energy.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            df_energy.to_excel(writer, sheet_name='认知能耗矩阵')

            # 添加连接强度分析
            connection_stats = []
            for concept in concept_list:
                if concept in concept_to_index:
                    idx = concept_to_index[concept]
                    connections = energy_matrix[idx]
                    valid_connections = connections[~np.isnan(connections)]

                    if len(valid_connections) > 0:
                        connection_stats.append({
                            '概念': concept,
                            '连接数量': len(valid_connections),
                            '平均认知能耗': np.mean(valid_connections),
                            '最强连接能耗': np.min(valid_connections),
                            '最弱连接能耗': np.max(valid_connections),
                            '连接稳定性': np.std(valid_connections)
                        })

            pd.DataFrame(connection_stats).to_excel(writer, sheet_name='连接统计', index=False)

        print(f"🕸️  网络状态矩阵: {n_concepts}x{n_concepts} 能耗矩阵")

    def _save_learning_paths(self, compression_ranking, migration_ranking, base_filename):
        """保存学习路径建议"""
        learning_data = []

        # 核心知识集群
        for i, (concept, score, count, cohesion, diversity, type_diversity, strength) in enumerate(
                compression_ranking[:15]):
            learning_data.append({
                '类型': '核心知识集群',
                '排名': i + 1,
                '概念': concept,
                '压缩质量得分': score,
                '出现次数': count,
                '内聚性': cohesion,
                '压缩强度': strength,
                '教学优先级': '高' if i < 5 else '中' if i < 10 else '低'
            })

        # 原理迁移桥梁
        if migration_ranking:
            for i, (principle, score, freq, efficiency, domain_span, duration) in enumerate(migration_ranking[:10]):
                learning_data.append({
                    '类型': '原理迁移桥梁',
                    '排名': i + 1,
                    '概念': principle,
                    '迁移频率': freq,
                    '平均效率': efficiency,
                    '领域跨度': domain_span,
                    '教学价值': '极高' if efficiency > 0.7 else '高' if efficiency > 0.5 else '中'
                })

        if learning_data:
            df = pd.DataFrame(learning_data)
            filename = f"{self.output_dir}/{base_filename}_learning_paths.xlsx"
            df.to_excel(filename, index=False, sheet_name='学习路径建议')
            print(f"📚 学习路径表: {len(learning_data)} 条建议")

    def _calculate_stability_score(self, migration_data):
        """计算迁移稳定性得分"""
        count = migration_data['count']
        duration = migration_data['last_detection'] - migration_data['first_detection']

        if count == 0:
            return 0

        frequency_stability = min(1.0, count / 10)  # 出现次数稳定性
        time_stability = min(1.0, duration / 5000)  # 时间持续性

        return 0.6 * frequency_stability + 0.4 * time_stability

    def _calculate_teaching_value(self, migration):
        """计算迁移的教学价值"""
        efficiency_score = migration['avg_efficiency'] * 40
        frequency_score = min(migration['occurrence_count'] * 3, 30)
        span_score = migration['avg_domain_span'] * 10
        stability_score = migration['stability_score'] * 20

        return efficiency_score + frequency_score + span_score + stability_score