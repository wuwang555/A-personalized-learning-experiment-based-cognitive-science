from typing import Dict, List



class EfficiencyAdvisor:
    """效率分析器 - 负责学习效率评估和建议"""

    def __init__(self, saving_config=None):
        self.saving_config = saving_config or {}

    def calculate_efficiency_score(self, improvement: float, compression_count: int, migration_diversity: int) -> float:
        """计算学习效率综合评分"""
        improvement_score = min(100, improvement * 3)  # 改善百分比权重
        compression_score = min(30, compression_count * 0.3)  # 压缩事件权重
        migration_score = min(20, migration_diversity * 2)  # 迁移多样性权重

        return improvement_score + compression_score + migration_score

    def generate_efficiency_tips(self, trainer, graph) -> List[Dict]:
        """生成学习效率建议"""
        tips = []

        if hasattr(trainer, 'energy_history') and trainer.energy_history:
            final_energy = trainer.energy_history[-1]
            initial_energy = trainer.energy_history[0]
            improvement = (initial_energy - final_energy) / initial_energy * 100

            # 整体学习评估
            if improvement > 40:
                tips.append({
                    '建议类型': '整体学习评估',
                    '具体建议': f'认知效率大幅提升{improvement:.1f}%，学习效果优秀',
                    '实施方法': '继续保持当前学习节奏，可挑战更高难度',
                    '预期效果': '能够快速掌握复杂概念间的联系'
                })
            elif improvement > 25:
                tips.append({
                    '建议类型': '整体学习评估',
                    '具体建议': f'认知效率良好提升{improvement:.1f}%，学习效果良好',
                    '实施方法': '按计划继续学习，适时复习巩固',
                    '预期效果': '能够建立稳定的知识网络'
                })
            elif improvement > 15:
                tips.append({
                    '建议类型': '整体学习评估',
                    '具体建议': f'认知效率有所提升{improvement:.1f}%，需要加强学习',
                    '实施方法': '增加练习时间，注重概念理解',
                    '预期效果': '能够掌握核心概念和应用'
                })
            else:
                tips.append({
                    '建议类型': '整体学习评估',
                    '具体建议': f'认知效率提升有限{improvement:.1f}%，需要调整学习方法',
                    '实施方法': '重新梳理基础概念，加强练习',
                    '预期效果': '建立更扎实的知识基础'
                })

        # 网络连接分析
        if hasattr(graph, 'edges'):
            strong_connections = sum(1 for u, v in graph.edges() if graph[u][v]['weight'] < 1.0)
            total_connections = graph.number_of_edges()

            if total_connections > 0:
                strong_ratio = strong_connections / total_connections

                if strong_ratio > 0.7:
                    tips.append({
                        '建议类型': '知识网络质量',
                        '具体建议': '知识网络连接紧密，概念关联良好',
                        '实施方法': '利用现有网络进行创造性思考和问题解决',
                        '预期效果': '能够灵活应用知识解决复杂问题'
                    })
                elif strong_ratio > 0.5:
                    tips.append({
                        '建议类型': '知识网络质量',
                        '具体建议': '知识网络结构合理，有进一步优化空间',
                        '实施方法': '加强薄弱环节的概念连接',
                        '预期效果': '构建更完善的知识体系'
                    })
                else:
                    tips.append({
                        '建议类型': '知识网络质量',
                        '具体建议': '知识网络连接较为稀疏，需要加强概念联系',
                        '实施方法': '多进行概念联想和跨领域思考练习',
                        '预期效果': '建立更紧密的知识网络'
                    })

        # 基于压缩和迁移事件的分析
        compression_count = len(getattr(trainer, 'compression_history', []))
        migration_count = len(getattr(trainer, 'migration_history', []))

        if compression_count > 50:
            tips.append({
                '建议类型': '概念整合能力',
                '具体建议': '概念整合能力很强，能够有效组织知识',
                '实施方法': '继续深化概念间的联系，构建知识体系',
                '预期效果': '形成系统化的知识结构'
            })

        if migration_count > 20:
            tips.append({
                '建议类型': '迁移应用能力',
                '具体建议': '迁移应用能力良好，能够跨领域应用知识',
                '实施方法': '探索更多领域的应用可能性',
                '预期效果': '成为跨领域的知识应用专家'
            })

        return tips

    def analyze_compression_stability(self, all_results: dict) -> float:
        """分析概念压缩的稳定性"""
        top_concepts_sets = []

        for mode, results in all_results.items():
            if 'compression_ranking' in results and results['compression_ranking']:
                top_concepts = set(concept for concept, *_ in results['compression_ranking'][:3])
                top_concepts_sets.append(top_concepts)

        if len(top_concepts_sets) < 2:
            return 0.0

        # 计算概念集合的重合度
        total_similarity = 0
        count = 0

        for i in range(len(top_concepts_sets)):
            for j in range(i + 1, len(top_concepts_sets)):
                intersection = len(top_concepts_sets[i] & top_concepts_sets[j])
                union = len(top_concepts_sets[i] | top_concepts_sets[j])
                if union > 0:
                    similarity = intersection / union * 100
                    total_similarity += similarity
                    count += 1

        return total_similarity / count if count > 0 else 0.0

    def find_common_concepts(self, all_results: dict, min_appearance: int = 2) -> List[str]:
        """找出在多个模式中都出现的核心概念"""
        concept_appearance = {}

        for mode, results in all_results.items():
            if 'compression_ranking' in results and results['compression_ranking']:
                # 取前5个概念
                top_concepts = [concept for concept, *_ in results['compression_ranking'][:5]]
                for concept in top_concepts:
                    concept_appearance[concept] = concept_appearance.get(concept, 0) + 1

        # 返回出现次数达到阈值的概念
        return [concept for concept, count in concept_appearance.items() if count >= min_appearance]

    