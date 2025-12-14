# chinese_semantic_analyzer.py
"""
中文语义分析服务 - 用于增强现有的问卷系统
"""

import jieba
import numpy as np
from typing import Dict, List, Set
from config.core_config.chinese_semantic import (
    CHINESE_META_STRUCTURE_MAP,
    CHINESE_META_SEMANTICS,
    CHINESE_SEMANTIC_ENHANCEMENT,
    CHINESE_SEMANTIC_RELATIONS
)


class ChineseSemanticService:
    """中文语义分析服务 - 轻量级，只用于增强相似度计算"""

    def __init__(self):
        # 中文元概念映射
        self.meta_structure = CHINESE_META_STRUCTURE_MAP
        self.meta_semantics = CHINESE_META_SEMANTICS
        self.semantic_enhancement = CHINESE_SEMANTIC_ENHANCEMENT
        self.semantic_relations = CHINESE_SEMANTIC_RELATIONS

        # 初始化中文元概念集合
        self._init_meta_concepts()
        print(f"✅ 中文语义服务初始化: {len(self.all_meta_concepts)}个元概念")

    def _init_meta_concepts(self):
        """初始化中文元概念集合"""
        self.all_meta_concepts = set()
        for category, data in self.meta_structure.items():
            if 'concepts' in data:
                self.all_meta_concepts.update(data['concepts'])

    def extract_meta_concepts(self, text: str) -> Set[str]:
        """从文本中提取中文元概念"""
        if not text:
            return set()

        # 简单匹配：直接查找文本中包含的元概念
        found_concepts = set()
        for concept in self.all_meta_concepts:
            if concept in text:
                found_concepts.add(concept)

        # 分词增强：对较长的文本进行分词匹配
        if len(text) > 20:
            words = jieba.lcut(text)
            for word in words:
                if word in self.all_meta_concepts and word not in found_concepts:
                    found_concepts.add(word)

        return found_concepts

    def calculate_chinese_meta_similarity(self, text1: str, text2: str) -> float:
        """基于中文元概念计算文本相似度"""
        if not text1 or not text2:
            return 0.0

        # 提取元概念
        meta1 = self.extract_meta_concepts(text1)
        meta2 = self.extract_meta_concepts(text2)

        if not meta1 and not meta2:
            return 0.0

        # 计算Jaccard相似度
        intersection = len(meta1.intersection(meta2))
        union = len(meta1.union(meta2))

        if union == 0:
            return 0.0

        return intersection / union

    def enhance_concept_similarity(self, concept1: str, concept2: str, base_similarity: float) -> float:
        """基于中文元概念增强概念相似度"""
        # 检查概念名称是否包含中文元概念
        meta_sim = self.calculate_chinese_meta_similarity(concept1, concept2)

        # 如果有元概念相似度，则增强基础相似度
        if meta_sim > 0:
            # 轻度增强：基础相似度 + 元概念相似度的30%
            enhanced = base_similarity + (meta_sim * 0.3)
            return min(1.0, enhanced)

        return base_similarity

    def analyze_text_semantic_features(self, text: str) -> Dict:
        """分析文本的语义特征（简化的）"""
        features = {
            'meta_concepts': list(self.extract_meta_concepts(text)),
            'meta_count': 0,
            'semantic_patterns': [],
            'abstraction_hint': '未知'
        }

        features['meta_count'] = len(features['meta_concepts'])

        # 简单的语义模式检测
        if features['meta_count'] >= 3:
            features['semantic_patterns'].append('多维度思考')

        # 检查抽象词汇
        abstract_indicators = ['原理', '理论', '抽象', '系统', '模型', '框架']
        if any(indicator in text for indicator in abstract_indicators):
            features['semantic_patterns'].append('抽象思维')
            features['abstraction_hint'] = '抽象'

        # 检查具体词汇
        concrete_indicators = ['例子', '实例', '具体', '操作', '步骤', '实现']
        if any(indicator in text for indicator in concrete_indicators):
            if '抽象' not in features['abstraction_hint']:
                features['abstraction_hint'] = '具体'

        return features

