"""
基于用户语义网络片段的参数推断器 - 集成语义概念映射器
增强版：使用深层语义分析替代表面关键词匹配
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict
import jieba
import re

class UserNetworkAnalyzer:
    """用户网络分析器 - 集成语义概念映射器"""

    def __init__(self, system_semantic_network, concept_mapper=None):
        """
        初始化用户网络分析器 - 增强错误处理
        """
        if system_semantic_network is None or len(system_semantic_network.concept_definitions) == 0:
            print("❌ 系统语义网络为空或无效")
            self.system_network = None
            self.network_graph = nx.Graph()
        else:
            self.system_network = system_semantic_network
            if hasattr(system_semantic_network, 'semantic_network'):
                self.network_graph = system_semantic_network.semantic_network
            else:
                self.network_graph = nx.Graph()

        # 🆕 集成概念映射器
        self.concept_mapper = concept_mapper

        # 用户网络
        self.user_network = nx.Graph()

        # 🆕 增强：用户理解质量跟踪
        self.concept_understanding_quality = {}
        self.semantic_richness_scores = {}
        self.cognitive_patterns = defaultdict(list)

        # 🆕 新增：参数调整历史
        self.parameter_adjustment_history = []

        # 🆕 检查组件状态
        mapper_status = "已集成" if concept_mapper else "未集成"
        network_status = f"{len(self.network_graph)}个节点" if hasattr(self.network_graph, '__len__') else "未知"

        print(f"✅ 用户网络分析器初始化完成 - 语义映射器: {mapper_status}, 网络: {network_status}")

    def analyze_concept_response(self, target_concept: str, description: str) -> Dict:
        """分析单个概念回答并更新用户网络 - 在概念理解阶段使用语义相似度"""
        if not description or len(description.strip()) < 5:
            return self._get_empty_analysis_result(target_concept)

        print(f"🔍 分析用户对 '{target_concept}' 的理解...")

        # 🆕 第一步：动态扩展语义网络
        self._expand_semantic_network_based_on_description(target_concept, description)

        # 🆕 第二步：使用语义相似度提取相关概念
        extracted_concepts = []
        if self.concept_mapper:
            extracted_concepts = self.concept_mapper.extract_concepts_from_text(
                description,
                target_concept,
                threshold=0.25,  # 🆕 概念描述阶段使用正常阈值
                top_k=10,
                mode="concept_description"  # 🆕 指定为概念描述模式
            )
            mentioned_concepts = [concept for concept, score in extracted_concepts]

            print(f"   通过语义分析找到 {len(mentioned_concepts)} 个相关概念")

            # 记录语义丰富度
            self.semantic_richness_scores[target_concept] = {
                'extracted_count': len(extracted_concepts),
                'avg_similarity': np.mean([score for _, score in extracted_concepts]) if extracted_concepts else 0,
                'top_concepts': extracted_concepts[:3],
                'semantic_density': self._calculate_semantic_density(extracted_concepts)  # 🆕 添加语义密度
            }
        else:
            # 回退到关键词匹配
            mentioned_concepts = self._extract_mentioned_concepts_legacy(description)
            print(f"   通过关键词匹配找到 {len(mentioned_concepts)} 个相关概念")

        # 2. 在用户网络中建立连接
        connection_analysis = self._build_user_network_connections(
            target_concept, mentioned_concepts, description, extracted_concepts
        )

        # 🆕 3. 评估理解质量（增强版）
        understanding_quality = self._assess_understanding_quality_enhanced(
            target_concept, description, mentioned_concepts, extracted_concepts
        )
        self.concept_understanding_quality[target_concept] = understanding_quality

        # 4. 分析当前用户网络特征
        network_features = self._analyze_network_features_enhanced()

        # 🆕 5. 检测认知模式
        cognitive_patterns = self._detect_cognitive_patterns(target_concept, description, mentioned_concepts)

        # 6. 基于特征推断参数调整
        parameter_adjustments = self._infer_parameter_adjustments_enhanced(
            network_features, understanding_quality, cognitive_patterns
        )
        # 🆕 验证调整格式
        parameter_adjustments = self._validate_parameter_adjustments(parameter_adjustments)
        # 🆕 记录调整历史
        self.parameter_adjustment_history.append({
            'concept': target_concept,
            'adjustments': parameter_adjustments,
            'timestamp': len(self.parameter_adjustment_history)
        })

        return {
            'mentioned_concepts': mentioned_concepts,
            'extracted_concepts_details': extracted_concepts,  # 🆕 新增详细信息
            'network_features': network_features,
            'parameter_adjustments': parameter_adjustments,
            'understanding_quality': understanding_quality,
            'semantic_richness': self.semantic_richness_scores.get(target_concept, {}),
            'cognitive_patterns': cognitive_patterns,  # 🆕 新增认知模式
            'connection_analysis': connection_analysis  # 🆕 新增连接分析
        }

    def _expand_semantic_network_based_on_description(self, target_concept: str, description: str):
        """🆕 基于用户描述动态扩展语义网络 - 修复定义问题"""
        try:
            # 从描述中提取可能的新概念
            words = jieba.cut(description)
            potential_new_concepts = []

            for word in words:
                if len(word) > 1 and self._looks_like_concept(word):
                    # 🆕 检查是否已经在网络中
                    if word not in self.system_network.concept_definitions:
                        potential_new_concepts.append(word)

            # 🆕 添加新概念到网络（带定义）
            new_concepts_added = []
            for concept in potential_new_concepts[:3]:  # 限制数量
                if concept not in self.system_network.concept_definitions:
                    # 🆕 生成合理的定义
                    definition = self._generate_dynamic_concept_definition(concept, description, target_concept)
                    self.system_network.add_concept_definition(concept, definition, "dynamic")
                    new_concepts_added.append(concept)

            if new_concepts_added:
                # 🆕 重新构建网络以包含新概念
                self.system_network.build_comprehensive_network()
                print(f"   🌱 动态添加 {len(new_concepts_added)} 个新概念: {new_concepts_added}")

        except Exception as e:
            print(f"   ⚠️  网络扩展失败: {e}")

    def _generate_dynamic_concept_definition(self, concept: str, description: str, target_concept: str) -> str:
        """🆕 为动态发现的概念生成定义"""
        # 基于上下文生成定义
        definition_templates = {
            '提取': '从复杂信息中抽取出关键要素的过程；是信息处理和知识发现的重要步骤',
            '特征': '事物或现象的显著属性和特点；用于区分和识别不同对象的关键信息',
            '细节': '构成整体的具体组成部分；在分析和理解中提供具体信息',
            '实例': '具体的例子或个案；用于说明一般原理或规则的具体表现',
            '原理': '事物运作的基本规律和理论依据；解释现象为什么会发生的根本原因'
        }

        if concept in definition_templates:
            return definition_templates[concept]
        else:
            return f"与{target_concept}相关的概念：{concept}；在描述中提到的相关要素"

    def _looks_like_concept(self, word: str) -> bool:
        """🆕 判断词语是否像概念"""
        # 排除常见动词、形容词等
        non_concept_words = {'进行', '通过', '使用', '实现', '可以', '需要', '应该', '能够'}
        return (len(word) >= 2 and
                word not in non_concept_words and
                not word.endswith('的') and
                not word.endswith('了'))

    def _build_user_network_connections(self, target_concept: str, mentioned_concepts: List[str],
                                        description: str, extracted_concepts: List[Tuple[str, float]]) -> Dict:
        """🆕 构建用户网络连接 - 修复版本"""
        connection_analysis = {
            'new_connections': 0,
            'strengthened_connections': 0,
            'connection_strengths': [],
            'domain_crossings': 0
        }

        target_domain = self._get_concept_domain(target_concept)

        for mentioned_concept in mentioned_concepts:
            # ✅ 修复：使用正确的概念存在性检查
            if mentioned_concept in self.system_network.concept_definitions:
                # 🆕 计算连接强度（考虑语义相似度）
                connection_strength = self._calculate_connection_strength_enhanced(
                    target_concept, mentioned_concept, description, extracted_concepts
                )

                # 检查是否为新连接
                is_new_connection = not self.user_network.has_edge(target_concept, mentioned_concept)

                self.user_network.add_edge(
                    target_concept, mentioned_concept,
                    weight=connection_strength,
                    type='user_established',
                    semantic_strength=connection_strength
                )

                # 更新连接分析
                if is_new_connection:
                    connection_analysis['new_connections'] += 1
                else:
                    connection_analysis['strengthened_connections'] += 1

                connection_analysis['connection_strengths'].append(connection_strength)

                # 🆕 检查跨领域连接
                mentioned_domain = self._get_concept_domain(mentioned_concept)
                if mentioned_domain != target_domain:
                    connection_analysis['domain_crossings'] += 1

        return connection_analysis

    def _calculate_connection_strength_enhanced(self, concept1: str, concept2: str,
                                              description: str, extracted_concepts: List[Tuple[str, float]]) -> float:
        """
        🆕 计算用户建立的连接强度 - 增强版
        """
        base_strength = 0.3

        # 🆕 1. 系统网络连接强度
        system_strength = 0.0
        if self._concepts_connected(concept1, concept2):
            system_strength = self._get_connection_strength(concept1, concept2)
            base_strength = 1.0 - system_strength  # 系统能耗低 → 用户连接强
        else:
            base_strength = 0.3  # 默认新连接强度

        # 🆕 2. 语义相似度增强
        semantic_boost = 0.0
        for extracted_concept, similarity in extracted_concepts:
            if extracted_concept == concept2:
                semantic_boost = similarity * 0.3  # 语义相似度贡献
                break

        # 🆕 3. 上下文增强
        context_boost = self._calculate_context_boost_enhanced(concept1, concept2, description)

        # 🆕 4. 综合计算
        final_strength = base_strength + semantic_boost + context_boost

        # 限制在合理范围内
        return max(0.1, min(0.95, final_strength))

    def _calculate_context_boost_enhanced(self, concept1: str, concept2: str, description: str) -> float:
        """
        🆕 基于描述上下文计算连接增强 - 增强版
        """
        boost = 0.0

        # 1. 解释性连接词
        explanation_indicators = ['因为', '所以', '因此', '由于', '通过', '基于', '依据', '根据']
        explanation_count = sum(1 for indicator in explanation_indicators if indicator in description)
        boost += min(0.2, explanation_count * 0.05)

        # 2. 示例性连接词
        example_indicators = ['例如', '比如', '举例', '实际', '案例', '场景']
        example_count = sum(1 for indicator in example_indicators if indicator in description)
        boost += min(0.15, example_count * 0.04)

        # 3. 比较性连接词
        comparison_indicators = ['相比', '对比', '类似', '不同于', '相似', '区别']
        comparison_count = sum(1 for indicator in comparison_indicators if indicator in description)
        boost += min(0.1, comparison_count * 0.03)

        # 4. 描述长度和质量
        word_count = len(description.split())
        if word_count > 50:
            boost += min(0.1, (word_count - 50) * 0.002)

        # 5. 结构完整性
        structure_indicators = ['首先', '其次', '最后', '一方面', '另一方面']
        structure_count = sum(1 for indicator in structure_indicators if indicator in description)
        boost += min(0.1, structure_count * 0.03)

        return boost

    def _assess_understanding_quality_enhanced(self, target_concept: str, description: str,
                                             mentioned_concepts: List[str],
                                             extracted_concepts: List[Tuple[str, float]]) -> Dict:
        """
        🆕 评估概念理解质量 - 增强版
        """
        quality_metrics = {}

        # 1. 描述长度
        word_count = len(description.split())
        quality_metrics['description_length'] = min(1.0, word_count / 120)  # 120词为理想长度

        # 2. 概念关联数量和质量
        concept_count = len(mentioned_concepts)
        quality_metrics['concept_associations'] = min(1.0, concept_count / 8)

        # 🆕 3. 语义丰富度（使用概念映射器结果）
        if extracted_concepts:
            avg_similarity = np.mean([score for _, score in extracted_concepts])
            quality_metrics['semantic_richness'] = min(1.0, len(extracted_concepts) / 12)
            quality_metrics['concept_relevance'] = avg_similarity
            quality_metrics['high_quality_connections'] = len([c for c, s in extracted_concepts if s > 0.6]) / 5
        else:
            quality_metrics['semantic_richness'] = min(1.0, concept_count / 8)
            quality_metrics['concept_relevance'] = 0.5
            quality_metrics['high_quality_connections'] = 0.0

        # 🆕 4. 结构完整性检查（增强）
        structure_indicators = {
            'definition': ['是', '指', '定义', '概念', '含义'],
            'explanation': ['因为', '所以', '因此', '由于', '通过'],
            'example': ['例如', '比如', '举例', '实际', '场景'],
            'application': ['应用', '使用', '解决', '实现', '场景']
        }

        structure_scores = {}
        for aspect, indicators in structure_indicators.items():
            score = sum(1 for indicator in indicators if indicator in description)
            structure_scores[aspect] = min(1.0, score / 2)  # 每个方面最多2个指标

        quality_metrics['structural_quality'] = np.mean(list(structure_scores.values()))
        quality_metrics['structure_breakdown'] = structure_scores

        # 🆕 5. 认知深度指标
        depth_indicators = ['原理', '机制', '本质', '基础', '核心', '内在']
        depth_score = sum(1 for indicator in depth_indicators if indicator in description)
        quality_metrics['cognitive_depth'] = min(1.0, depth_score / 3)

        # 🆕 6. 跨领域思维
        if mentioned_concepts:
            domains = [self._get_concept_domain(concept) for concept in mentioned_concepts]
            unique_domains = len(set(domains))
            quality_metrics['cross_domain_thinking'] = min(1.0, unique_domains / 4)
        else:
            quality_metrics['cross_domain_thinking'] = 0.0

        # 🆕 综合质量分数（动态权重）
        weights = self._calculate_dynamic_weights(quality_metrics, target_concept)

        total_quality = 0.0
        for metric, value in quality_metrics.items():
            if metric in weights:
                total_quality += value * weights[metric]

        quality_metrics['overall_quality'] = min(1.0, total_quality)
        quality_metrics['quality_level'] = self._map_quality_level(quality_metrics['overall_quality'])

        return quality_metrics

    def _calculate_dynamic_weights(self, quality_metrics: Dict, target_concept: str) -> Dict:
        """
        🆕 计算动态权重 - 基于概念类型调整评估重点
        """
        # 基础权重
        base_weights = {
            'description_length': 0.15,
            'concept_associations': 0.20,
            'semantic_richness': 0.18,
            'concept_relevance': 0.12,
            'structural_quality': 0.15,
            'cognitive_depth': 0.10,
            'cross_domain_thinking': 0.10
        }

        # 🆕 基于概念类型调整权重
        concept_type = self._classify_concept_type(target_concept)

        if concept_type == 'principle':
            # 原理类概念：重视认知深度和结构质量
            base_weights['cognitive_depth'] += 0.05
            base_weights['structural_quality'] += 0.05
            base_weights['concept_associations'] -= 0.05
        elif concept_type == 'technical':
            # 技术类概念：重视概念关联和相关性
            base_weights['concept_associations'] += 0.05
            base_weights['concept_relevance'] += 0.05
        elif concept_type == 'application':
            # 应用类概念：重视跨领域思维
            base_weights['cross_domain_thinking'] += 0.05
            base_weights['semantic_richness'] += 0.05

        # 归一化权重
        total_weight = sum(base_weights.values())
        normalized_weights = {k: v/total_weight for k, v in base_weights.items()}

        return normalized_weights

    def _classify_concept_type(self, concept: str) -> str:
        """🆕 分类概念类型"""
        principle_indicators = ['原理', '理论', '基础', '方法', '思维', '逻辑', '优化', '抽象', '归纳']
        technical_indicators = ['算法', '编程', '代码', '实现', '技术', '系统', '数据结构', '网络']
        application_indicators = ['应用', '实践', '案例', '场景', '项目', '解决', '使用', '操作']

        concept_lower = concept.lower()

        if any(indicator in concept_lower for indicator in principle_indicators):
            return 'principle'
        elif any(indicator in concept_lower for indicator in technical_indicators):
            return 'technical'
        elif any(indicator in concept_lower for indicator in application_indicators):
            return 'application'
        else:
            return 'technical'  # 默认

    def _map_quality_level(self, quality_score: float) -> str:
        """映射质量等级"""
        if quality_score >= 0.8:
            return 'excellent'
        elif quality_score >= 0.7:
            return 'good'
        elif quality_score >= 0.5:
            return 'fair'
        elif quality_score >= 0.3:
            return 'basic'
        else:
            return 'poor'

    def _calculate_semantic_density(self, extracted_concepts: List[Tuple[str, float]]) -> float:
        """🆕 计算语义密度"""
        if not extracted_concepts:
            return 0.0

        # 基于提取概念的数量和平均相似度计算密度
        count_factor = min(1.0, len(extracted_concepts) / 10)
        similarity_factor = np.mean([score for _, score in extracted_concepts])

        return (count_factor * 0.6 + similarity_factor * 0.4)

    def _detect_cognitive_patterns(self, target_concept: str, description: str,
                                 mentioned_concepts: List[str]) -> Dict:
        """
        🆕 检测认知模式
        """
        patterns = {
            'deep_focus': False,
            'broad_exploration': False,
            'practical_orientation': False,
            'theoretical_orientation': False,
            'cross_domain_integration': False
        }

        # 1. 深度聚焦模式：提到少量但高度相关的概念
        if len(mentioned_concepts) <= 4 and self.semantic_richness_scores.get(target_concept, {}).get('avg_similarity', 0) > 0.7:
            patterns['deep_focus'] = True

        # 2. 广度探索模式：提到大量相关概念
        if len(mentioned_concepts) >= 8:
            patterns['broad_exploration'] = True

        # 3. 实践导向：包含应用相关词汇
        application_indicators = ['应用', '使用', '实践', '案例', '场景', '解决']
        if any(indicator in description for indicator in application_indicators):
            patterns['practical_orientation'] = True

        # 4. 理论导向：包含原理相关词汇
        theory_indicators = ['原理', '理论', '机制', '本质', '基础']
        if any(indicator in description for indicator in theory_indicators):
            patterns['theoretical_orientation'] = True

        # 5. 跨领域整合：涉及多个领域的概念
        if mentioned_concepts:
            domains = [self._get_concept_domain(concept) for concept in mentioned_concepts]
            unique_domains = len(set(domains))
            if unique_domains >= 3:
                patterns['cross_domain_integration'] = True

        # 记录模式
        active_patterns = [pattern for pattern, active in patterns.items() if active]
        if active_patterns:
            self.cognitive_patterns[target_concept].extend(active_patterns)

        return patterns

    def _infer_parameter_adjustments_enhanced(self, network_features: Dict,
                                              understanding_quality: Dict,
                                              cognitive_patterns: Dict) -> Dict:
        """
        🆕 基于网络特征和理解质量推断参数调整 - 修复调整幅度
        """
        adjustments = {
            'focus_strength': 0.0,
            'exploration_tendency': 0.0,
            'memory_persistence': 0.0,
            'abstraction_ability': 0.0,
            'cross_domain_facility': 0.0
        }

        # 🆕 限制每个调整源的幅度
        # 1. 基于网络特征的调整（限制在0.1以内）
        network_adjustments = {
            'focus_strength': network_features.get('density', 0.3) * 0.1,
            'memory_persistence': network_features.get('average_strength', 0.5) * 0.08,
            'cross_domain_facility': network_features.get('cross_domain_ratio', 0.2) * 0.15,
            'exploration_tendency': network_features.get('cross_domain_ratio', 0.2) * 0.12,
            'abstraction_ability': network_features.get('clustering_coefficient', 0.4) * 0.1
        }

        # 2. 基于理解质量的调整（限制在0.05以内）
        overall_quality = understanding_quality.get('overall_quality', 0.5)
        quality_adjustments = {}
        if overall_quality > 0.7:
            quality_adjustments = {'abstraction_ability': 0.03, 'cross_domain_facility': 0.02}
        elif overall_quality < 0.4:
            quality_adjustments = {'focus_strength': 0.03, 'exploration_tendency': -0.02}

        # 3. 基于认知模式的调整（限制在0.02以内）
        pattern_adjustments = {}
        if cognitive_patterns.get('deep_focus'):
            pattern_adjustments['focus_strength'] = 0.02
        if cognitive_patterns.get('broad_exploration'):
            pattern_adjustments['exploration_tendency'] = 0.02
        if cognitive_patterns.get('cross_domain_integration'):
            pattern_adjustments['cross_domain_facility'] = 0.02

        # 🆕 合并所有调整，确保每个参数总调整不超过0.1
        for param in adjustments:
            total = (network_adjustments.get(param, 0) +
                     quality_adjustments.get(param, 0) +
                     pattern_adjustments.get(param, 0))
            adjustments[param] = max(-0.08, min(0.08, total))  # 进一步限制单个调整

        return adjustments

    def _get_average_semantic_richness(self) -> float:
        """🆕 获取平均语义丰富度"""
        if not self.semantic_richness_scores:
            return 0.5
        richness_scores = [data.get('semantic_density', 0) for data in self.semantic_richness_scores.values()]
        return np.mean(richness_scores) if richness_scores else 0.5

    def _analyze_network_features_enhanced(self) -> Dict:
        """🆕 分析用户网络特征 - 增强版"""
        if len(self.user_network.nodes()) == 0:
            return self._get_default_features()

        features = {}

        # 基础网络指标
        features['node_count'] = self.user_network.number_of_nodes()
        features['edge_count'] = self.user_network.number_of_edges()

        # 1. 网络密度
        features['density'] = nx.density(self.user_network)

        # 2. 平均连接强度
        if self.user_network.number_of_edges() > 0:
            strengths = [data.get('semantic_strength', data['weight'])
                        for _, _, data in self.user_network.edges(data=True)]
            features['average_strength'] = np.mean(strengths)
            features['strength_variance'] = np.var(strengths) if len(strengths) > 1 else 0.0
        else:
            features['average_strength'] = 0.5
            features['strength_variance'] = 0.0

        # 3. 跨领域连接比例
        features['cross_domain_ratio'] = self._calculate_cross_domain_ratio_enhanced()

        # 4. 聚类系数
        try:
            features['clustering_coefficient'] = nx.average_clustering(self.user_network, weight='weight')
        except:
            features['clustering_coefficient'] = 0.0

        # 5. 中心性分析
        if len(self.user_network.nodes()) > 1:
            degree_centrality = nx.degree_centrality(self.user_network)
            features['centrality_variance'] = np.var(list(degree_centrality.values()))
            features['max_centrality'] = max(degree_centrality.values()) if degree_centrality else 0.0
        else:
            features['centrality_variance'] = 0.0
            features['max_centrality'] = 0.0

        # 6. 网络成熟度
        features['network_maturity'] = self._calculate_network_maturity_enhanced(features)

        return features

    def _calculate_cross_domain_ratio_enhanced(self) -> float:
        """🆕 计算跨领域连接比例 - 增强版"""
        cross_domain_count = 0
        total_connections = 0

        for u, v in self.user_network.edges():
            domain_u = self._get_concept_domain(u)
            domain_v = self._get_concept_domain(v)

            if domain_u != domain_v:
                cross_domain_count += 1
            total_connections += 1

        return cross_domain_count / total_connections if total_connections > 0 else 0.0

    def _calculate_network_maturity_enhanced(self, features: Dict) -> float:
        """🆕 计算网络成熟度综合指标 - 增强版"""
        weights = {
            'density': 0.12,
            'average_strength': 0.18,
            'cross_domain_ratio': 0.16,
            'clustering_coefficient': 0.14,
            'centrality_variance': 0.10,
            'node_count': 0.15,
            'strength_variance': 0.08,
            'edge_count': 0.07
        }

        maturity = 0.0

        for feature, weight in weights.items():
            value = features.get(feature, 0)

            # 对特征进行归一化处理
            if feature == 'node_count':
                normalized_value = min(1.0, value / 15)  # 15个节点为成熟
            elif feature == 'edge_count':
                normalized_value = min(1.0, value / 25)  # 25条边为成熟
            elif feature == 'centrality_variance':
                # 适度的中心性方差表示有重点但不极端
                normalized_value = 1.0 - abs(value - 0.15)  # 理想方差约为0.15
            elif feature == 'strength_variance':
                # 适度的强度方差表示连接质量有差异但不极端
                normalized_value = 1.0 - min(1.0, abs(value - 0.1) * 3)
            else:
                normalized_value = value

            maturity += normalized_value * weight

        return min(1.0, maturity)

    def _get_concept_domain(self, concept: str) -> str:
        """获取概念领域"""
        try:
            if hasattr(self.system_network, 'get_domain'):
                return self.system_network.get_domain(concept)
        except:
            pass

        # 回退方法
        return "other"

    # ========== 兼容性方法 ==========

    def _extract_mentioned_concepts_legacy(self, description: str) -> Set[str]:
        """从描述中提取提到的概念 - 传统方法（兼容性）"""
        mentioned = set()
        words = jieba.cut(description)

        for word in words:
            if len(word) > 1:
                if hasattr(self.network_graph, 'has_node') and self.network_graph.has_node(word):
                    mentioned.add(word)
                elif word in self.network_graph:
                    mentioned.add(word)

        return mentioned

    def _get_default_features(self) -> Dict:
        """获取默认网络特征"""
        return {
            'density': 0.3,
            'average_strength': 0.5,
            'cross_domain_ratio': 0.2,
            'clustering_coefficient': 0.4,
            'centrality_variance': 0.1,
            'node_count': 0,
            'edge_count': 0,
            'network_maturity': 0.1,
            'strength_variance': 0.0,
            'max_centrality': 0.0
        }

    def _concepts_connected(self, concept1: str, concept2: str) -> bool:
        """检查概念是否连接"""
        try:
            network = self.system_network.semantic_network
            return (concept1 in network and concept2 in network[concept1])
        except:
            return False

    def _get_connection_strength(self, concept1: str, concept2: str) -> float:
        """获取连接强度"""
        try:
            network = self.system_network.semantic_network
            if concept1 in network and concept2 in network[concept1]:
                return network[concept1][concept2]
        except:
            pass
        return 0.0

    def _get_empty_analysis_result(self, target_concept: str) -> Dict:
        """获取空的分析结果"""
        return {
            'mentioned_concepts': [],
            'extracted_concepts_details': [],
            'network_features': self._get_default_features(),
            'parameter_adjustments': {
                'focus_strength': 0.0,
                'exploration_tendency': 0.0,
                'memory_persistence': 0.0,
                'abstraction_ability': 0.0,
                'cross_domain_facility': 0.0
            },
            'understanding_quality': {
                'overall_quality': 0.1,
                'quality_level': 'poor'
            },
            'semantic_richness': {},
            'cognitive_patterns': {},
            'connection_analysis': {
                'new_connections': 0,
                'strengthened_connections': 0,
                'connection_strengths': [],
                'domain_crossings': 0
            }
        }

    def get_analysis_summary(self) -> Dict:
        """🆕 获取分析摘要"""
        return {
            'total_concepts_analyzed': len(self.concept_understanding_quality),
            'average_understanding_quality': self._get_average_understanding_quality(),
            'network_size': self.user_network.number_of_nodes(),
            'network_density': nx.density(self.user_network) if self.user_network.number_of_nodes() > 0 else 0,
            'predominant_cognitive_patterns': self._get_predominant_patterns(),
            'parameter_trend': self._get_parameter_trend(),
            'semantic_richness_overview': self._get_semantic_richness_overview()
        }

    def _get_average_understanding_quality(self) -> float:
        """获取平均理解质量"""
        if not self.concept_understanding_quality:
            return 0.0
        qualities = [data['overall_quality'] for data in self.concept_understanding_quality.values()]
        return np.mean(qualities) if qualities else 0.0

    def _get_predominant_patterns(self) -> List[str]:
        """获取主要认知模式"""
        all_patterns = []
        for patterns in self.cognitive_patterns.values():
            all_patterns.extend(patterns)

        if not all_patterns:
            return []

        from collections import Counter
        pattern_counts = Counter(all_patterns)
        return [pattern for pattern, count in pattern_counts.most_common(3)]

    def _get_parameter_trend(self) -> Dict:
        """获取参数趋势"""
        if len(self.parameter_adjustment_history) < 2:
            return {'trend': 'insufficient_data'}

        recent_adjustments = self.parameter_adjustment_history[-5:]  # 最近5次

        trends = {}
        for param in ['focus_strength', 'exploration_tendency', 'abstraction_ability']:
            values = [adj['adjustments'].get(param, 0) for adj in recent_adjustments]
            if len(values) >= 2:
                trend = 'increasing' if values[-1] > values[0] else 'decreasing' if values[-1] < values[0] else 'stable'
                trends[param] = trend

        return trends

    def _get_semantic_richness_overview(self) -> Dict:
        """获取语义丰富度概览"""
        if not self.semantic_richness_scores:
            return {'average_richness': 0, 'rich_concepts': []}

        avg_richness = np.mean([data.get('semantic_density', 0) for data in self.semantic_richness_scores.values()])

        # 找出语义丰富度高的概念
        rich_concepts = []
        for concept, data in self.semantic_richness_scores.items():
            if data.get('semantic_density', 0) > 0.7:
                rich_concepts.append(concept)

        return {
            'average_richness': avg_richness,
            'rich_concepts': rich_concepts[:5]  # 前5个
        }

    def _validate_parameter_adjustments(self, adjustments: Dict) -> Dict:
        """🆕 验证参数调整格式"""
        valid_adjustments = {}
        expected_params = ['focus_strength', 'exploration_tendency', 'memory_persistence',
                           'abstraction_ability', 'cross_domain_facility']

        for param in expected_params:
            if param in adjustments:
                value = adjustments[param]
                # 确保是数值类型
                if isinstance(value, (int, float)):
                    valid_adjustments[param] = value
                else:
                    print(f"⚠️ 参数 {param} 类型错误: {type(value)}，使用默认值0")
                    valid_adjustments[param] = 0.0
            else:
                valid_adjustments[param] = 0.0

        return valid_adjustments

    def get_final_parameters(self, baseline_parameters: Dict) -> Dict:
        """
        🆕 获取最终参数 - 彻底修复字典相加问题
        """
        if not baseline_parameters:
            return self._get_default_parameters()

        # 🆕 深度拷贝基准参数，避免引用问题
        import copy
        final_parameters = copy.deepcopy(baseline_parameters)

        # 🆕 初始化调整总和
        total_adjustments = {
            'focus_strength': 0.0,
            'exploration_tendency': 0.0,
            'memory_persistence': 0.0,
            'abstraction_ability': 0.0,
            'cross_domain_facility': 0.0
        }

        # 🆕 安全地累加所有调整
        for adjustment_record in self.parameter_adjustment_history:
            adjustments = adjustment_record.get('adjustments', {})

            # 🆕 确保adjustments是字典且包含正确的键
            if isinstance(adjustments, dict):
                for param in total_adjustments.keys():
                    if param in adjustments:
                        adjustment_value = adjustments[param]
                        # 🆕 确保调整值是数值类型
                        if isinstance(adjustment_value, (int, float)):
                            total_adjustments[param] += adjustment_value
                        else:
                            print(f"⚠️ 参数 {param} 的调整值类型错误: {type(adjustment_value)}")

        # 🆕 应用调整，限制总调整幅度
        for param in final_parameters:
            max_total_adjustment = 0.2  # 限制总调整不超过0.2
            adjusted_value = total_adjustments[param]
            limited_adjustment = max(-max_total_adjustment, min(max_total_adjustment, adjusted_value))
            final_parameters[param] += limited_adjustment

        # 🆕 确保参数在合理范围内
        for param in final_parameters:
            final_parameters[param] = max(0.2, min(0.8, final_parameters[param]))

        print(f"🔧 最终参数计算: 基准={baseline_parameters}, 调整={total_adjustments}, 最终={final_parameters}")
        return final_parameters

    def _get_default_parameters(self) -> Dict:
        """🆕 获取默认参数"""
        return {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

    def _calculate_final_feature_adjustments(self, network_features: Dict) -> Dict:
        """🆕 计算基于网络特征的最终调整"""
        adjustments = {
            'focus_strength': 0.0,
            'exploration_tendency': 0.0,
            'memory_persistence': 0.0,
            'abstraction_ability': 0.0,
            'cross_domain_facility': 0.0
        }

        # 1. 基于网络密度的调整
        density = network_features.get('density', 0.3)
        adjustments['focus_strength'] += (density - 0.3) * 0.4

        # 2. 基于跨领域比例的调整
        cross_domain_ratio = network_features.get('cross_domain_ratio', 0.2)
        adjustments['cross_domain_facility'] += cross_domain_ratio * 0.5
        adjustments['exploration_tendency'] += cross_domain_ratio * 0.3

        # 3. 基于平均连接强度的调整
        avg_strength = network_features.get('average_strength', 0.5)
        adjustments['memory_persistence'] += (avg_strength - 0.5) * 0.6

        # 4. 基于聚类系数的调整
        clustering = network_features.get('clustering_coefficient', 0.4)
        adjustments['abstraction_ability'] += clustering * 0.4

        # 5. 基于网络成熟度的调整
        maturity = network_features.get('network_maturity', 0.1)
        if maturity > 0.6:
            # 成熟网络：增强抽象和跨领域能力
            adjustments['abstraction_ability'] += 0.08
            adjustments['cross_domain_facility'] += 0.06
        elif maturity < 0.3:
            # 不成熟网络：加强专注
            adjustments['focus_strength'] += 0.05

        return adjustments

    def get_comprehensive_analysis_data(self) -> Dict:
        """🆕 获取完整的分析数据 - 用于传递给训练系统"""
        try:
            # 获取基础摘要
            summary = self.get_analysis_summary()

            # 🆕 获取网络特征
            network_features = self._analyze_network_features_enhanced()

            # 🆕 获取用户网络数据
            user_network_data = self._get_user_network_data()

            # 🆕 获取概念理解详情
            concept_details = self._get_concept_understanding_details()

            # 🆕 获取认知模式统计
            pattern_stats = self._get_cognitive_pattern_statistics()

            # 🆕 获取语义网络特征
            semantic_features = self._get_semantic_network_features()

            return {
                'summary': summary,
                'network_features': network_features,
                'user_network': user_network_data,
                'concept_understanding': concept_details,
                'cognitive_patterns': pattern_stats,
                'semantic_features': semantic_features,
                'parameter_history': self._get_parameter_history_summary(),
                'analysis_metadata': {
                    'total_analyses': len(self.parameter_adjustment_history),
                    'data_quality': self._assess_data_quality(),
                    'timestamp': len(self.concept_understanding_quality)
                }
            }
        except Exception as e:
            print(f"⚠️ 获取完整分析数据失败: {e}")
            return self._get_empty_comprehensive_data()

    def _get_user_network_data(self) -> Dict:
        """🆕 获取用户网络数据"""
        if len(self.user_network.nodes()) == 0:
            return {'nodes': [], 'edges': [], 'network_structure': 'empty'}

        try:
            # 节点数据
            nodes = []
            for node in self.user_network.nodes():
                node_data = {
                    'concept': node,
                    'domain': self._get_concept_domain(node),
                    'understanding_quality': self.concept_understanding_quality.get(node, {}).get('overall_quality',
                                                                                                  0.5),
                    'centrality': self._calculate_node_centrality_for_network_data(node),
                    'semantic_richness': self.semantic_richness_scores.get(node, {}).get('semantic_density', 0)
                }
                nodes.append(node_data)

            # 边数据
            edges = []
            for u, v, data in self.user_network.edges(data=True):
                edge_data = {
                    'source': u,
                    'target': v,
                    'weight': data.get('weight', 0.5),
                    'semantic_strength': data.get('semantic_strength', 0.5),
                    'connection_type': data.get('type', 'user_established')
                }
                edges.append(edge_data)

            # 网络结构特征
            structure_features = {
                'connected_components': self._calculate_connected_components(),
                'average_shortest_path': self._calculate_average_shortest_path(),
                'network_diameter': self._calculate_network_diameter(),
                'assortativity': self._calculate_assortativity()
            }

            return {
                'nodes': nodes,
                'edges': edges,
                'network_structure': structure_features,
                'node_count': len(nodes),
                'edge_count': len(edges)
            }
        except Exception as e:
            print(f"⚠️ 获取用户网络数据失败: {e}")
            return {'nodes': [], 'edges': [], 'network_structure': 'error'}

    def _calculate_node_centrality_for_network_data(self, node: str) -> float:
        """🆕 为网络数据计算节点中心性（避免重复）"""
        try:
            if len(self.user_network.nodes()) <= 1:
                return 0.0
            degree_centrality = nx.degree_centrality(self.user_network)
            return degree_centrality.get(node, 0.0)
        except:
            return 0.0

    def _calculate_connected_components(self) -> int:
        """🆕 计算连通组件数量"""
        try:
            return nx.number_connected_components(self.user_network)
        except:
            return 0

    def _calculate_assortativity(self) -> float:
        """🆕 计算同配性系数"""
        try:
            if len(self.user_network.nodes()) <= 1:
                return 0.0
            return nx.degree_assortativity_coefficient(self.user_network)
        except:
            return 0.0

    def _get_concept_understanding_details(self) -> Dict:
        """🆕 获取概念理解详情"""
        details = {}

        for concept, quality_data in self.concept_understanding_quality.items():
            details[concept] = {
                'overall_quality': quality_data.get('overall_quality', 0.5),
                'quality_level': quality_data.get('quality_level', 'basic'),
                'structural_breakdown': quality_data.get('structure_breakdown', {}),
                'semantic_richness': self.semantic_richness_scores.get(concept, {}),
                'cognitive_depth': quality_data.get('cognitive_depth', 0),
                'cross_domain_score': quality_data.get('cross_domain_thinking', 0)
            }

        return details

    def _get_cognitive_pattern_statistics(self) -> Dict:
        """🆕 获取认知模式统计"""
        all_patterns = []
        for concept_patterns in self.cognitive_patterns.values():
            all_patterns.extend(concept_patterns)

        if not all_patterns:
            return {
                'total_patterns': 0,
                'pattern_frequency': {},
                'dominant_patterns': [],
                'pattern_diversity': 0
            }

        from collections import Counter
        pattern_counts = Counter(all_patterns)

        return {
            'total_patterns': len(all_patterns),
            'pattern_frequency': dict(pattern_counts),
            'dominant_patterns': [pattern for pattern, count in pattern_counts.most_common(3)],
            'pattern_diversity': len(pattern_counts) / len(all_patterns) if all_patterns else 0
        }

    def _get_semantic_network_features(self) -> Dict:
        """🆕 获取语义网络特征"""
        if not hasattr(self, 'system_network') or self.system_network is None:
            return {'system_network_available': False}

        try:
            system_network = self.system_network.semantic_network if hasattr(self.system_network,
                                                                             'semantic_network') else self.system_network

            return {
                'system_network_available': True,
                'system_node_count': len(system_network.nodes()) if hasattr(system_network, 'nodes') else 0,
                'system_edge_count': len(system_network.edges()) if hasattr(system_network, 'edges') else 0,
                'concept_definitions_count': len(self.system_network.concept_definitions) if hasattr(
                    self.system_network, 'concept_definitions') else 0,
                'network_coverage': self._calculate_network_coverage()
            }
        except Exception as e:
            print(f"⚠️ 获取语义网络特征失败: {e}")
            return {'system_network_available': False, 'error': str(e)}

    def _calculate_network_coverage(self) -> float:
        """🆕 计算网络覆盖率（用户网络覆盖系统网络的比例）"""
        if not hasattr(self, 'system_network') or self.system_network is None:
            return 0.0

        try:
            system_nodes = set(self.system_network.concept_definitions.keys())
            user_nodes = set(self.user_network.nodes())

            if not system_nodes:
                return 0.0

            common_nodes = system_nodes.intersection(user_nodes)
            return len(common_nodes) / len(system_nodes)
        except:
            return 0.0

    def _calculate_average_shortest_path(self) -> float:
        """🆕 计算平均最短路径长度"""
        try:
            if len(self.user_network.nodes()) < 2:
                return 0.0

            # 只考虑连通组件
            connected_components = list(nx.connected_components(self.user_network))
            if not connected_components:
                return 0.0

            # 计算最大连通组件的平均最短路径
            largest_component = max(connected_components, key=len)
            subgraph = self.user_network.subgraph(largest_component)

            if len(subgraph) < 2:
                return 0.0

            return nx.average_shortest_path_length(subgraph)
        except:
            return 0.0

    def _calculate_network_diameter(self) -> float:
        """🆕 计算网络直径"""
        try:
            if len(self.user_network.nodes()) < 2:
                return 0.0

            connected_components = list(nx.connected_components(self.user_network))
            if not connected_components:
                return 0.0

            largest_component = max(connected_components, key=len)
            subgraph = self.user_network.subgraph(largest_component)

            if len(subgraph) < 2:
                return 0.0

            return nx.diameter(subgraph)
        except:
            return 0.0

    def _get_parameter_history_summary(self) -> Dict:
        """🆕 获取参数调整历史摘要"""
        if not self.parameter_adjustment_history:
            return {'total_adjustments': 0, 'recent_trend': 'no_data'}

        recent_history = self.parameter_adjustment_history[-5:]  # 最近5次调整

        # 计算每个参数的趋势
        param_trends = {}
        for param in ['focus_strength', 'exploration_tendency', 'abstraction_ability']:
            values = [adj['adjustments'].get(param, 0) for adj in recent_history]
            if len(values) >= 2:
                if values[-1] > values[0]:
                    trend = 'increasing'
                elif values[-1] < values[0]:
                    trend = 'decreasing'
                else:
                    trend = 'stable'
                param_trends[param] = trend

        return {
            'total_adjustments': len(self.parameter_adjustment_history),
            'recent_adjustments': len(recent_history),
            'parameter_trends': param_trends,
            'adjustment_stability': self._calculate_adjustment_stability()
        }

    def _calculate_adjustment_stability(self) -> float:
        """🆕 计算调整稳定性"""
        if len(self.parameter_adjustment_history) < 2:
            return 1.0  # 没有足够数据时认为是稳定的

        recent_adjustments = self.parameter_adjustment_history[-5:]

        stability_scores = []
        for param in ['focus_strength', 'exploration_tendency', 'abstraction_ability']:
            values = [adj['adjustments'].get(param, 0) for adj in recent_adjustments]
            if len(values) >= 2:
                variance = np.var(values)
                # 方差越小越稳定
                stability = 1.0 / (1.0 + variance * 10)  # 缩放因子
                stability_scores.append(stability)

        return np.mean(stability_scores) if stability_scores else 1.0

    def _assess_data_quality(self) -> Dict:
        """🆕 评估数据质量"""
        total_concepts = len(self.concept_understanding_quality)

        if total_concepts == 0:
            return {'quality_score': 0, 'issues': ['no_data'], 'recommendation': 'need_more_analysis'}

        # 计算质量分数
        quality_scores = [data.get('overall_quality', 0) for data in self.concept_understanding_quality.values()]
        avg_quality = np.mean(quality_scores) if quality_scores else 0

        # 检查问题
        issues = []
        if total_concepts < 3:
            issues.append('few_concepts')
        if avg_quality < 0.4:
            issues.append('low_understanding_quality')
        if len(self.user_network.nodes()) < 5:
            issues.append('small_network')

        # 质量评分
        quality_score = avg_quality * 0.6 + (min(1.0, total_concepts / 8)) * 0.4

        # 建议
        if quality_score < 0.5:
            recommendation = 'need_more_detailed_analysis'
        elif quality_score < 0.7:
            recommendation = 'moderate_quality_ok'
        else:
            recommendation = 'high_quality_good'

        return {
            'quality_score': quality_score,
            'issues': issues,
            'recommendation': recommendation,
            'concepts_analyzed': total_concepts,
            'average_quality': avg_quality
        }

    def _get_empty_comprehensive_data(self) -> Dict:
        """🆕 获取空的完整数据"""
        return {
            'summary': {
                'total_concepts_analyzed': 0,
                'average_understanding_quality': 0,
                'network_size': 0,
                'network_density': 0,
                'predominant_cognitive_patterns': [],
                'parameter_trend': {'trend': 'insufficient_data'},
                'semantic_richness_overview': {'average_richness': 0, 'rich_concepts': []}
            },
            'network_features': self._get_default_features(),
            'user_network': {'nodes': [], 'edges': [], 'network_structure': 'empty'},
            'concept_understanding': {},
            'cognitive_patterns': {
                'total_patterns': 0,
                'pattern_frequency': {},
                'dominant_patterns': [],
                'pattern_diversity': 0
            },
            'semantic_features': {'system_network_available': False},
            'parameter_history': {'total_adjustments': 0, 'recent_trend': 'no_data'},
            'analysis_metadata': {
                'total_analyses': 0,
                'data_quality': {'quality_score': 0, 'issues': ['no_data'], 'recommendation': 'need_more_analysis'},
                'timestamp': 0
            }
        }


# 测试函数
def test_enhanced_user_network_analyzer():
    """测试增强版用户网络分析器 - 更新版本"""
    try:
        from core.semantic_network import EnhancedSemanticConceptNetwork
        from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper

        print("🧪 测试增强版用户网络分析器...")

        # 初始化组件
        semantic_network = EnhancedSemanticConceptNetwork()
        semantic_network.build_comprehensive_network()

        concept_mapper = SemanticConceptMapper(semantic_network)
        analyzer = UserNetworkAnalyzer(semantic_network, concept_mapper)

        # 测试用例
        test_cases = [
            {
                'concept': '机器学习',
                'description': '机器学习是一种让计算机通过数据自动学习的方法，例如通过训练数据来识别模式。它包括监督学习、无监督学习和强化学习等不同类型。'
            },
            {
                'concept': '算法',
                'description': '算法是解决问题的步骤序列，比如排序算法可以整理数据，搜索算法可以查找信息。算法的效率很重要，可以通过时间复杂度和空间复杂度来衡量。'
            }
        ]

        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{'=' * 50}")
            print(f"测试 {i}: {test_case['concept']}")
            print(f"{'=' * 50}")

            result = analyzer.analyze_concept_response(
                test_case['concept'],
                test_case['description']
            )

            # 显示关键结果
            print(
                f"理解质量: {result['understanding_quality']['overall_quality']:.3f} ({result['understanding_quality']['quality_level']})")
            print(f"关联概念: {len(result['mentioned_concepts'])}个")
            print(f"认知模式: {[k for k, v in result['cognitive_patterns'].items() if v]}")
            print(f"参数调整: {result['parameter_adjustments']}")

        # 🆕 测试新方法
        print(f"\n📊 完整分析数据测试:")
        comprehensive_data = analyzer.get_comprehensive_analysis_data()

        print(f"  数据质量: {comprehensive_data['analysis_metadata']['data_quality']['quality_score']:.3f}")
        print(f"  分析概念: {comprehensive_data['summary']['total_concepts_analyzed']}个")
        print(f"  网络规模: {comprehensive_data['network_features']['node_count']}节点")
        print(f"  网络密度: {comprehensive_data['network_features']['density']:.3f}")
        print(f"  认知模式: {comprehensive_data['cognitive_patterns']['dominant_patterns']}")

        # 显示总体分析
        print(f"\n📊 总体分析摘要:")
        summary = analyzer.get_analysis_summary()
        for key, value in summary.items():
            print(f"  {key}: {value}")

        print("\n✅ 增强版用户网络分析器测试完成！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_enhanced_user_network_analyzer()