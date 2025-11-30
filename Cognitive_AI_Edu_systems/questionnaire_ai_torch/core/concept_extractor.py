"""
概念提取器
从用户的概念描述中提取认知结构信息
"""

import re
import jieba
import numpy as np
from typing import Dict, List, Any, Tuple
from collections import Counter


class ConceptExtractor:
    """概念理解分析器"""

    def __init__(self):
        # 初始化专业术语词典
        self.technical_terms = self._load_technical_terms()
        self.relation_indicators = ['关系', '联系', '关联', '影响', '导致', '包含', '属于', '分为', '包括']

    def extract_concept_understanding(self, concept_descriptions: Dict[str, str]) -> Dict[str, Dict]:
        """
        从概念描述中提取理解水平

        Args:
            concept_descriptions: 概念描述字典 {概念名: 用户描述}

        Returns:
            概念理解分析结果
        """
        analysis_results = {}

        for concept, description in concept_descriptions.items():
            if not description or len(description.strip()) < 10:
                # 描述过短，跳过详细分析
                analysis_results[concept] = {
                    'understanding_level': 0.3,  # 默认较低理解
                    'structure_complexity': 0.2,
                    'application_score': 0.2,
                    'key_terms': [],
                    'user_definition': description,
                    'analysis_confidence': 0.2  # 添加置信度字段
                }
                continue

            # 分析各个维度
            understanding_level = self._analyze_understanding_depth(description)
            structure_complexity = self._analyze_concept_structure(description)
            application_score = self._analyze_application_ability(description)
            key_terms = self._extract_key_terms(description)
            analysis_confidence = self._calculate_analysis_confidence(description)

            analysis_results[concept] = {
                'understanding_level': understanding_level,
                'structure_complexity': structure_complexity,
                'application_score': application_score,
                'key_terms': key_terms,
                'user_definition': description,
                'analysis_confidence': analysis_confidence
            }

        return analysis_results

    def _analyze_understanding_depth(self, text: str) -> float:
        """分析理解深度"""
        depth_indicators = []

        # 1. 文本长度指标 (归一化到0-1)
        word_count = len(jieba.lcut(text))
        length_score = min(1.0, word_count / 200)  # 假设200词为充分描述
        depth_indicators.append(length_score * 0.3)

        # 2. 专业术语使用
        technical_score = self._count_technical_terms(text)
        depth_indicators.append(technical_score * 0.3)

        # 3. 解释完整性
        completeness_score = self._measure_explanation_completeness(text)
        depth_indicators.append(completeness_score * 0.4)

        return min(1.0, sum(depth_indicators))

    def _count_technical_terms(self, text: str) -> float:
        """统计专业术语使用"""
        words = jieba.lcut(text)
        technical_count = sum(1 for word in words if word in self.technical_terms)

        # 归一化到0-1
        if len(words) == 0:
            return 0.0
        return min(1.0, technical_count / len(words) * 10)  # 乘以系数放大差异

    def _measure_explanation_completeness(self, text: str) -> float:
        """测量解释完整性"""
        completeness_indicators = 0
        total_indicators = 4

        # 检查是否包含定义
        if any(word in text for word in ['是', '指', '定义', '概念']):
            completeness_indicators += 1

        # 检查是否包含特征
        if any(word in text for word in ['特征', '特点', '性质', '属性']):
            completeness_indicators += 1

        # 检查是否包含应用
        if any(word in text for word in ['应用', '用于', '场景', '例子']):
            completeness_indicators += 1

        # 检查是否包含关系
        if any(indicator in text for indicator in self.relation_indicators):
            completeness_indicators += 1

        return completeness_indicators / total_indicators

    def _analyze_concept_structure(self, text: str) -> float:
        """分析概念结构复杂度"""
        structure_score = 0.0

        # 1. 概念关系数量
        relation_count = sum(1 for indicator in self.relation_indicators if indicator in text)
        structure_score += min(1.0, relation_count / 3) * 0.4

        # 2. 层次结构指示词
        hierarchy_indicators = ['层次', '级别', '分类', '分为', '包含', '子类']
        hierarchy_count = sum(1 for indicator in hierarchy_indicators if indicator in text)
        structure_score += min(1.0, hierarchy_count / 2) * 0.3

        # 3. 连接词使用
        connective_words = ['而且', '并且', '此外', '另外', '同时', '不仅', '还']
        connective_count = sum(1 for word in connective_words if word in text)
        structure_score += min(1.0, connective_count / 3) * 0.3

        return min(1.0, structure_score)

    def _analyze_application_ability(self, text: str) -> float:
        """分析应用能力"""
        application_indicators = 0
        total_indicators = 3

        # 检查具体应用场景
        if any(word in text for word in ['应用', '用于', '场景', '实例', '例子']):
            application_indicators += 1

        # 检查实际问题解决
        if any(word in text for word in ['解决', '处理', '优化', '改进', '设计']):
            application_indicators += 1

        # 检查跨领域应用
        if any(word in text for word in ['领域', '学科', '交叉', '结合', '整合']):
            application_indicators += 1

        return application_indicators / total_indicators

    def _extract_key_terms(self, text: str) -> List[str]:
        """提取关键术语"""
        words = jieba.lcut(text)

        # 过滤停用词和短词
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}
        filtered_words = [word for word in words if len(word) > 1 and word not in stop_words]

        # 统计词频
        word_freq = Counter(filtered_words)

        # 返回前5个高频词
        return [word for word, _ in word_freq.most_common(5)]

    def _calculate_analysis_confidence(self, text: str) -> float:
        """计算分析置信度"""
        confidence_indicators = []

        # 文本长度置信度
        word_count = len(jieba.lcut(text))
        length_confidence = min(1.0, word_count / 100)
        confidence_indicators.append(length_confidence)

        # 术语使用置信度
        technical_confidence = self._count_technical_terms(text)
        confidence_indicators.append(technical_confidence)

        # 结构完整性置信度
        structure_confidence = self._measure_explanation_completeness(text)
        confidence_indicators.append(structure_confidence)

        return round(np.mean(confidence_indicators), 3)

    def _load_technical_terms(self) -> set:
        """加载专业术语词典"""
        # 这里可以扩展为从文件加载专业术语
        base_terms = {
            '算法', '数据结构', '机器学习', '深度学习', '神经网络', '编程', '代码',
            '函数', '变量', '类', '对象', '继承', '多态', '封装', '抽象',
            '数据库', 'SQL', '查询', '索引', '事务', '并发', '网络', '协议',
            'TCP', 'IP', 'HTTP', 'API', '接口', '架构', '设计模式', '优化',
            '复杂度', '时间复杂度', '空间复杂度', '递归', '迭代', '分治', '动态规划'
        }
        return base_terms

    def generate_concept_network(self, concept_analysis: Dict[str, Dict]) -> Dict[str, Any]:
        """生成概念网络关系"""
        network = {
            'nodes': [],
            'edges': [],
            'clusters': []
        }

        for concept, analysis in concept_analysis.items():
            # 添加节点
            network['nodes'].append({
                'id': concept,
                'understanding_level': analysis['understanding_level'],
                'key_terms': analysis['key_terms']
            })

            # 基于共同关键词创建边
            for other_concept, other_analysis in concept_analysis.items():
                if concept != other_concept:
                    common_terms = set(analysis['key_terms']) & set(other_analysis['key_terms'])
                    if common_terms:
                        network['edges'].append({
                            'source': concept,
                            'target': other_concept,
                            'weight': len(common_terms),
                            'common_terms': list(common_terms)
                        })

        return network


# 测试函数
def test_concept_extractor():
    """测试概念提取器"""
    extractor = ConceptExtractor()

    sample_descriptions = {
        "机器学习": "机器学习是人工智能的一个分支，它让计算机通过数据学习模式，而不需要显式编程。主要包括监督学习、无监督学习和强化学习。在图像识别、自然语言处理等领域有广泛应用。",
        "算法": "算法是解决问题的一系列明确步骤。好的算法应该具有正确性和效率。常见算法包括排序算法、搜索算法等。",
        "编程": "写代码实现功能"
    }

    results = extractor.extract_concept_understanding(sample_descriptions)

    print("=== 概念理解分析结果 ===")
    for concept, analysis in results.items():
        print(f"\n概念: {concept}")
        print(f"  理解水平: {analysis['understanding_level']:.3f}")
        print(f"  结构复杂度: {analysis['structure_complexity']:.3f}")
        print(f"  应用能力: {analysis['application_score']:.3f}")
        print(f"  关键术语: {analysis['key_terms']}")
        print(f"  分析置信度: {analysis.get('analysis_confidence', 0.0):.3f}")  # 修复：使用get方法避免KeyError


if __name__ == "__main__":
    test_concept_extractor()