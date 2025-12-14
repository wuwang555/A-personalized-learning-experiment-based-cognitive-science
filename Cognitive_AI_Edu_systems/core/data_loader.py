import jieba
import networkx as nx
import math
from typing import List, Dict
from config.core_config.semantic_config import SEMANTIC_SIMILARITY_CONFIG,SEMANTIC_CONFIG,META_STRUCTURE_MAP
from config.core_config.chinese_semantic import CHINESE_SEMANTIC_RELATIONS,CHINESE_SEMANTIC_ENHANCEMENT,CHINESE_META_SEMANTICS,CHINESE_CONCEPT_HIERARCHY,CHINESE_META_STRUCTURE_MAP
from config.core_config.concept_definitions import CORE_CONCEPT_DEFINITIONS,CONCEPT_DOMAINS
class CognitiveGraphDataset:
    def __init__(self, semantic_mode=None):
        self.concept_definitions = CORE_CONCEPT_DEFINITIONS
        self.concept_keywords = {}
        self.meta_structure_map = META_STRUCTURE_MAP

        self.chinese_meta_structure_map = CHINESE_META_STRUCTURE_MAP
        self.chinese_meta_semantics = CHINESE_META_SEMANTICS

        # 新增中文语义配置
        self.chinese_concept_hierarchy = CHINESE_CONCEPT_HIERARCHY
        self.chinese_semantic_relations = CHINESE_SEMANTIC_RELATIONS
        self.chinese_semantic_enhancement = CHINESE_SEMANTIC_ENHANCEMENT

        # 语义模式配置
        self.semantic_config = SEMANTIC_CONFIG.copy()
        if semantic_mode:
            self.semantic_config['semantic_mode'] = semantic_mode

        self.similarity_config = SEMANTIC_SIMILARITY_CONFIG

        # 新增缓存
        self.meta_feature_cache = {}
        self.keyword_cache = {}
        self._keyword_cache = {}
        self._similarity_cache = {}
        self._meta_feature_cache = {}
        print(f"初始化语义模式: {self.semantic_config['semantic_mode']}")

    def set_semantic_mode(self, mode: str):
        """动态设置语义模式"""
        valid_modes = ['english', 'chinese', 'hybrid', 'adaptive']
        if mode in valid_modes:
            self.semantic_config['semantic_mode'] = mode
            print(f"语义模式已切换为: {mode}")
        else:
            print(f"无效的语义模式: {mode}，保持当前模式: {self.semantic_config['semantic_mode']}")

    def _extract_chinese_meta_features_enhanced(self, concept: str) -> Dict:
        """增强的中文元特征提取"""
        meta_vector = {}

        # 基础中文元特征提取
        for category, data in self.chinese_meta_structure_map.items():
            chinese_concepts = data['concepts']
            score = 0.0

            # 检查概念名称中的中文元概念
            for chinese_concept in chinese_concepts:
                if chinese_concept in concept:
                    score = max(score, 1.0)

            # 检查概念定义中的中文元概念
            if concept in self.concept_definitions:
                definition = self.concept_definitions[concept]
                for chinese_concept in chinese_concepts:
                    if chinese_concept in definition:
                        score = max(score, 0.7)

            # 考虑语义深度
            if concept in self.chinese_meta_semantics:
                semantic_desc = self.chinese_meta_semantics[concept]
                for chinese_concept in chinese_concepts:
                    if chinese_concept in semantic_desc:
                        score = max(score, 0.3)

            meta_vector[category] = score

        # 添加中文语义增强特征
        if concept in self.concept_definitions:
            semantic_features = self._extract_chinese_semantic_features(concept, self.concept_definitions[concept])
            meta_vector.update(semantic_features)

        return meta_vector



    def extract_meta_features(self, concept: str) -> Dict:
        """增强的元特征提取 - 支持多语义模式"""
        semantic_mode = self.semantic_config['semantic_mode']

        if semantic_mode == 'english':
            return self._extract_english_meta_features(concept)
        elif semantic_mode == 'chinese':
            return self._extract_chinese_meta_features_enhanced(concept)
        elif semantic_mode in ['hybrid', 'adaptive']:
            return self._extract_hybrid_meta_features(concept)
        else:
            return self._extract_english_meta_features(concept)

    def _extract_english_meta_features(self, concept: str) -> Dict:
        """提取英文元结构特征"""
        meta_vector = {}
        for meta, concepts in self.meta_structure_map.items():
            score = 0.0
            for related in concepts:
                if related in concept:
                    score = max(score, 1.0)  # 直接匹配
                elif concept in self.concept_definitions:
                    definition = self.concept_definitions[concept]
                    if related in definition:
                        score = max(score, 0.5)  # 定义中包含
            meta_vector[meta] = score
        return meta_vector

    def _extract_chinese_meta_features(self, concept: str) -> Dict:
        """提取中文元结构特征"""
        meta_vector = {}

        # 获取所有中文元概念类别
        for category, data in self.chinese_meta_structure_map.items():
            chinese_concepts = data['concepts']
            score = 0.0

            # 检查概念名称中的中文元概念
            for chinese_concept in chinese_concepts:
                if chinese_concept in concept:
                    score = max(score, 1.0)  # 概念名称直接包含

            # 检查概念定义中的中文元概念
            if concept in self.concept_definitions:
                definition = self.concept_definitions[concept]
                for chinese_concept in chinese_concepts:
                    if chinese_concept in definition:
                        score = max(score, 0.7)  # 定义中包含

            # 考虑语义深度 - 如果概念在语义解释中出现，增加分数
            if concept in self.chinese_meta_semantics:
                semantic_desc = self.chinese_meta_semantics[concept]
                for chinese_concept in chinese_concepts:
                    if chinese_concept in semantic_desc:
                        score = max(score, 0.3)  # 语义解释关联

            meta_vector[category] = score

        return meta_vector

    def _extract_hybrid_meta_features(self, concept: str) -> Dict:
        """提取混合元结构特征"""
        english_features = self._extract_english_meta_features(concept)
        chinese_features = self._extract_chinese_meta_features(concept)

        # 合并特征，使用配置的权重
        weights = self.semantic_config['meta_feature_weights']
        hybrid_features = {}

        # 合并所有可能的元概念类别
        all_categories = set(english_features.keys()) | set(chinese_features.keys())

        for category in all_categories:
            english_score = english_features.get(category, 0.0)
            chinese_score = chinese_features.get(category, 0.0)

            # 加权合并
            hybrid_score = (english_score * weights['english'] +
                            chinese_score * weights['chinese'])
            hybrid_features[category] = hybrid_score

        return hybrid_features

    def load_concepts(self, concept_list: List[str]) -> Dict:
        """加载概念列表 - 增强版本"""
        loaded_concepts = {}
        for concept in concept_list:
            if concept in self.concept_definitions:
                # 提取关键词和元结构特征
                keywords = self.extract_keywords(self.concept_definitions[concept])
                meta_features = self.extract_meta_features(concept)

                loaded_concepts[concept] = {
                    'definition': self.concept_definitions[concept],
                    'keywords': keywords,
                    'meta_features': meta_features,
                    'domain': self.get_concept_domain(concept)
                }
        print(f"已加载 {len(loaded_concepts)} 个概念，包含元结构特征")
        return loaded_concepts

    def calculate_concept_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """统一的概念相似度计算入口"""
        semantic_mode = self.semantic_config['semantic_mode']
        similarity_method = self.semantic_config['similarity_method']

        if similarity_method == 'adaptive':
            return self._calculate_adaptive_similarity(concept1_data, concept2_data)
        elif similarity_method == 'semantic_only':
            return self._calculate_semantic_similarity(concept1_data, concept2_data)
        elif similarity_method == 'meta_only':
            return self._calculate_meta_similarity(concept1_data, concept2_data)
        else:  # enhanced 或默认
            return self._calculate_semantic_similarity(concept1_data, concept2_data)

    def _calculate_enhanced_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """增强的相似度计算 - 结合多种方法"""
        # 1. 关键词相似度
        keyword_sim = self._calculate_keyword_similarity(concept1_data, concept2_data)

        # 2. 元结构相似度
        meta_sim = self._calculate_meta_similarity(concept1_data, concept2_data)

        # 3. 领域相似度
        domain_sim = self._calculate_domain_similarity(concept1_data, concept2_data)

        # 4. 语义深度相似度（新增）
        semantic_depth_sim = self._calculate_semantic_depth_similarity(concept1_data, concept2_data)

        # 使用配置的权重组合
        weights = self.similarity_config['enhanced_weights']
        combined_sim = (keyword_sim * weights['keyword_similarity'] +
                        meta_sim * weights['meta_structure_similarity'] +
                        domain_sim * weights['domain_similarity'] +
                        semantic_depth_sim * weights['semantic_depth_similarity'])

        # 中文元概念增强
        if self.similarity_config['chinese_meta_boost']['enabled']:
            chinese_boost = self._calculate_chinese_meta_boost(concept1_data, concept2_data)
            if chinese_boost > 0:
                combined_sim = min(1.0, combined_sim * chinese_boost)

        return min(1.0, combined_sim)

    def _calculate_chinese_meta_boost(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算中文元概念相似度增强因子"""
        concept1 = list(concept1_data.keys())[0] if concept1_data else ""
        concept2 = list(concept2_data.keys())[0] if concept2_data else ""

        boost = 1.0  # 默认无增强

        # 检查是否都是中文元概念
        if (concept1 in self.chinese_meta_semantics and
                concept2 in self.chinese_meta_semantics):

            # 简单的语义关联检查
            semantic1 = self.chinese_meta_semantics[concept1]
            semantic2 = self.chinese_meta_semantics[concept2]

            # 计算语义描述的重叠度
            words1 = set(jieba.cut(semantic1))
            words2 = set(jieba.cut(semantic2))

            if words1 and words2:
                overlap = len(words1.intersection(words2)) / len(words1.union(words2))
                if overlap > 0.1:  # 有显著重叠
                    boost = self.similarity_config['chinese_meta_boost']['boost_factor']

        return boost

    def _calculate_semantic_depth_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算语义深度相似度 - 基于概念定义的复杂性"""
        # 这里可以进一步扩展，比如使用概念定义的深度、抽象程度等
        # 暂时返回基础值，后续可以完善
        return 0.5

    # 保留原有的相似度计算方法作为基础
    def _calculate_keyword_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算关键词相似度（Jaccard相似度[citation:1]）"""
        keywords1 = set(concept1_data.get('keywords', []))
        keywords2 = set(concept2_data.get('keywords', []))

        if not keywords1 or not keywords2:
            return 0.0

        # 计算Jaccard相似系数[citation:1]
        intersection = len(keywords1.intersection(keywords2))
        union = len(keywords1.union(keywords2))

        return intersection / union if union > 0 else 0.0

    def _calculate_semantic_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """
        计算概念间的语义相似度（基于元结构和关键词）

        参数:
            concept1_data: 概念1的数据，包含关键词和元特征
            concept2_data: 概念2的数据，包含关键词和元特征

        返回:
            float: 语义相似度得分 (0-1)
        """
        try:
            # 1. 元结构相似度计算 (基于余弦相似度[citation:5])
            meta_sim = self._calculate_meta_similarity(concept1_data, concept2_data)

            # 2. 关键词相似度计算 (基于Jaccard系数[citation:1])
            keyword_sim = self._calculate_keyword_similarity(concept1_data, concept2_data)

            # 3. 领域相似度计算
            domain_sim = self._calculate_domain_similarity(concept1_data, concept2_data)

            # 4. 动态权重调整（基于概念特性）
            weights = self._get_dynamic_weights(concept1_data, concept2_data)

            # 5. 加权综合相似度
            combined_sim = (weights['meta'] * meta_sim +
                            weights['keyword'] * keyword_sim +
                            weights['domain'] * domain_sim)

            # 6. 应用非线性变换增强区分度
            final_similarity = self._apply_nonlinear_scaling(combined_sim)

            return min(1.0, max(0.0, final_similarity))

        except Exception as e:
            print(f"语义相似度计算错误: {e}")
            return 0.0

    def _calculate_meta_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算元结构相似度（余弦相似度[citation:5]）"""
        meta1 = concept1_data['meta_features']
        meta2 = concept2_data['meta_features']

        # 获取所有元结构类别
        all_categories = set(meta1.keys()) | set(meta2.keys())
        if not all_categories:
            return 0.0

        # 构建特征向量
        vec1 = [meta1.get(cat, 0.0) for cat in all_categories]
        vec2 = [meta2.get(cat, 0.0) for cat in all_categories]

        # 计算余弦相似度[citation:5]
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _calculate_domain_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算领域相似度"""
        domain1 = concept1_data['domain']
        domain2 = concept2_data['domain']

        if domain1 == domain2:
            return 1.0
        elif domain1 == "principles" or domain2 == "principles":
            return 0.6  # 原理节点与各领域都有一定相似性
        else:
            # 可以在这里添加更复杂的领域关系逻辑
            return 0.2

    def _apply_nonlinear_scaling(self, similarity: float) -> float:
        """应用非线性变换增强相似度区分度"""
        # 使用指数函数增强高相似度值的区分度
        if similarity > 0.8:
            return similarity ** 0.9  # 轻微压缩高值区域
        elif similarity < 0.3:
            return similarity ** 1.1  # 扩展低值区域
        else:
            return similarity

    def build_initial_graph(self, concepts: Dict) -> nx.Graph:
        """保守优化：只添加相似度计算缓存"""
        G = nx.Graph()
        concept_names = list(concepts.keys())

        # 添加节点（原有逻辑）
        for concept in concept_names:
            G.add_node(concept,
                       definition=concepts[concept]['definition'],
                       domain=concepts[concept]['domain'],
                       meta_features=concepts[concept]['meta_features'])

        # 添加边（完全图）- 唯一优化：缓存相似度计算
        edge_count = 0
        similarity_cache = {}  # 本地缓存，不改变类状态

        for i, concept1 in enumerate(concept_names):
            for concept2 in concept_names[i + 1:]:
                # 缓存相似度计算
                cache_key = (concept1, concept2)
                if cache_key not in similarity_cache:
                    similarity = self.calculate_concept_similarity(
                        concepts[concept1], concepts[concept2]
                    )
                    similarity_cache[cache_key] = similarity
                else:
                    similarity = similarity_cache[cache_key]

                if similarity > 0.05:  # 保持原有阈值
                    # 保持原有能量计算逻辑
                    energy = 2.0 - similarity * 1.5
                    energy = max(0.3, min(2.0, energy))

                    G.add_edge(concept1, concept2,
                               weight=energy,
                               original_weight=energy,
                               similarity=similarity,
                               connection_type=self._determine_connection_type(
                                   concepts[concept1]['domain'],
                                   concepts[concept2]['domain']
                               ))
                    edge_count += 1

        print(f"构建增强完全图: {G.number_of_nodes()}节点, {edge_count}条边")
        return G

    def _calculate_energy_from_similarity(self, similarity: float) -> float:
        """根据相似度计算认知能耗"""
        # 相似度越高，认知能耗越低（权重越小）
        # similarity: 0-1, energy: 0.3-2.0
        energy = 2.0 - similarity * 1.5
        return max(0.3, min(2.0, energy))

    def _determine_connection_type(self, domain1: str, domain2: str) -> str:
        """确定连接类型"""
        if domain1 == domain2:
            return "intra_domain"
        elif domain1 == "principles" or domain2 == "principles":
            return "principle_bridge"
        else:
            return "cross_domain"

    def extract_keywords(self, text: str, top_k: int = 8) -> List[str]:
        """优化版本：添加缓存机制"""
        # 生成缓存键
        cache_key = f"{hash(text)}_{top_k}"

        # 检查缓存
        if hasattr(self, '_keyword_cache') and cache_key in self.keyword_cache:
            return self._keyword_cache[cache_key]

        # 原有逻辑保持不变
        words = jieba.cut(text)
        stop_words = {'的', '是', '在', '和', '与', '或', '等', '这个', '那个', '一种',
                      '研究', '包括', '通过', '给定', '任何', '两个', '某种', '一个',
                      '各种', '不同', '重要', '主要', '基本', '具有', '进行', ',', ';', '.'}

        filtered_words = [
            word for word in words
            if len(word) > 1 and word not in stop_words
        ]

        # 统计词频
        word_freq = {}
        for word in filtered_words:
            word_freq[word] = word_freq.get(word, 0) + 1

        # 动态提取领域特定词权重提升
        domain_boost_words = self._extract_domain_keywords()
        for word in domain_boost_words:
            if word in word_freq:
                word_freq[word] = word_freq[word] * 1.5

        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        result = [word for word, freq in sorted_words[:top_k]]

        # 初始化缓存并存储结果
        if not hasattr(self, '_keyword_cache'):
            self._keyword_cache = {}
        if len(self._keyword_cache) > 1000:  # 限制缓存大小
            self._keyword_cache.clear()
        self._keyword_cache[cache_key] = result

        return result

    def _extract_domain_keywords(self) -> set:
        """从概念定义中提取领域关键词"""
        try:
            domain_keywords = set()

            # 从概念定义中提取高频专业词汇
            all_definitions = " ".join(self.concept_definitions.values())
            words = jieba.cut(all_definitions)

            # 过滤停用词后的词汇统计
            word_freq = {}
            for word in words:
                if len(word) > 1 and word not in self._get_stop_words():
                    word_freq[word] = word_freq.get(word, 0) + 1

            # 选择高频词作为领域关键词
            sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
            for word, freq in sorted_words[:50]:  # 取前50个高频词
                if freq > 5:  # 降低频率阈值
                    domain_keywords.add(word)

            # 添加一些固定的核心领域词作为回退
            core_domain_words = {
                '算法', '数据', '网络', '系统', '模型', '学习', '分析', '设计',
                '原理', '技术', '开发', '应用', '计算', '编程', '优化', '处理',
                '数学', '物理', '认知', '记忆', '神经', '智能'
            }
            domain_keywords.update(core_domain_words)

            return domain_keywords

        except Exception as e:
            print(f"⚠️ 领域关键词提取失败，使用回退关键词: {e}")
            # 回退到硬编码的关键词
            return {'认知', '记忆', '学习', '神经', '智能', '网络', '算法', '数据'}

    def _get_stop_words(self) -> set:
        """获取停用词表"""
        return {'的', '是', '在', '和', '与', '或', '等', '这个', '那个', '一种',
                '研究', '包括', '通过', '给定', '任何', '两个', '某种', '一个',
                '各种', '不同', '重要', '主要', '基本', '具有', '进行'}

    def get_concept_domain(self, concept: str) -> str:
        """获取概念领域"""
        for domain, concepts in CONCEPT_DOMAINS.items():
            if concept in concepts:
                return domain
        return "other"

    def _get_dynamic_weights(self, concept1_data: Dict, concept2_data: Dict) -> Dict[str, float]:
        """根据概念特性动态调整权重"""
        # 基础权重配置
        base_weights = {'meta': 0.5, 'keyword': 0.3, 'domain': 0.2}

        # 如果概念抽象程度高，增加元结构权重
        abstraction_level = self._estimate_abstraction_level(concept1_data, concept2_data)
        if abstraction_level > 0.7:
            base_weights['meta'] = 0.7
            base_weights['keyword'] = 0.2
            base_weights['domain'] = 0.1
        elif abstraction_level < 0.3:
            base_weights['meta'] = 0.3
            base_weights['keyword'] = 0.5
            base_weights['domain'] = 0.2

        return base_weights

    def _estimate_abstraction_level(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """估计概念的抽象程度"""
        # 基于元结构特征数量和质量估计抽象程度
        meta1 = concept1_data['meta_features']
        meta2 = concept2_data['meta_features']

        # 计算平均元结构强度
        avg_strength = (sum(meta1.values()) / len(meta1) + sum(meta2.values()) / len(meta2)) / 2

        return min(1.0, avg_strength * 1.5)

    def _calculate_adaptive_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """
        自适应相似度计算，根据概念特性选择最佳方法

        参数:
            concept1_data: 概念1的数据
            concept2_data: 概念2的数据

        返回:
            float: 自适应相似度得分
        """
        # 1. 分析概念特性
        characteristics = self._analyze_concept_characteristics(concept1_data, concept2_data)

        # 2. 根据特性选择相似度计算方法
        method = self._select_similarity_method(characteristics)

        # 3. 使用选定方法计算相似度
        if method == "semantic_enhanced":
            similarity = self._calculate_semantic_similarity(concept1_data, concept2_data)
        elif method == "meta_focused":
            similarity = self._calculate_meta_focused_similarity(concept1_data, concept2_data)
        elif method == "domain_aware":
            similarity = self._calculate_domain_aware_similarity(concept1_data, concept2_data)
        else:
            similarity = self._calculate_hybrid_similarity(concept1_data, concept2_data)

        # 4. 应用置信度校准
        calibrated_similarity = self._apply_confidence_calibration(similarity, characteristics)

        return calibrated_similarity

    def _analyze_concept_characteristics(self, concept1_data: Dict, concept2_data: Dict) -> Dict:
        """分析概念对的特性"""
        domain1 = concept1_data['domain']
        domain2 = concept2_data['domain']

        # 计算跨领域程度
        cross_domain = 1.0 if domain1 != domain2 else 0.0

        # 估计抽象程度
        abstraction = self._estimate_abstraction_level(concept1_data, concept2_data)

        # 分析元结构丰富度
        meta_richness = (len(concept1_data['meta_features']) +
                         len(concept2_data['meta_features'])) / 2 / 10  # 归一化

        # 关键词重叠度
        keywords1 = set(concept1_data.get('keywords', []))
        keywords2 = set(concept2_data.get('keywords', []))
        keyword_overlap = len(keywords1.intersection(keywords2)) / max(len(keywords1.union(keywords2)), 1)

        return {
            'cross_domain': cross_domain,
            'abstraction': abstraction,
            'meta_richness': meta_richness,
            'keyword_overlap': keyword_overlap,
            'domain_similarity': 1.0 if domain1 == domain2 else 0.3
        }

    def _select_similarity_method(self, characteristics: Dict) -> str:
        """根据概念特性选择相似度计算方法"""
        cross_domain = characteristics['cross_domain']
        abstraction = characteristics['abstraction']
        meta_richness = characteristics['meta_richness']
        keyword_overlap = characteristics['keyword_overlap']

        if cross_domain > 0.5 and abstraction > 0.6:
            return "meta_focused"  # 跨领域高抽象概念，侧重元结构
        elif meta_richness > 0.7:
            return "meta_focused"  # 元结构丰富的概念
        elif keyword_overlap > 0.3:
            return "semantic_enhanced"  # 关键词重叠度较高
        elif cross_domain > 0.7:
            return "domain_aware"  # 强跨领域概念
        else:
            return "hybrid"  # 默认混合方法

    def _calculate_meta_focused_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """元结构聚焦的相似度计算"""
        meta_sim = self._calculate_meta_similarity(concept1_data, concept2_data)
        domain_sim = self._calculate_domain_similarity(concept1_data, concept2_data)

        # 对于元结构聚焦的方法，给元结构更高权重
        return 0.8 * meta_sim + 0.2 * domain_sim

    def _calculate_domain_aware_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """领域感知的相似度计算"""
        domain_sim = self._calculate_domain_similarity(concept1_data, concept2_data)
        meta_sim = self._calculate_meta_similarity(concept1_data, concept2_data)
        keyword_sim = self._calculate_keyword_similarity(concept1_data, concept2_data)

        # 调整权重以强调领域关系
        return 0.5 * domain_sim + 0.3 * meta_sim + 0.2 * keyword_sim

    def _calculate_hybrid_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """混合相似度计算方法"""
        return self._calculate_semantic_similarity(concept1_data, concept2_data)

    def _apply_confidence_calibration(self, similarity: float, characteristics: Dict) -> float:
        """应用置信度校准"""
        base_similarity = similarity

        # 根据元结构丰富度调整置信度
        meta_richness = characteristics['meta_richness']
        if meta_richness < 0.2:
            # 元结构信息不足，降低置信度
            base_similarity *= 0.8

        # 根据关键词重叠度调整
        keyword_overlap = characteristics['keyword_overlap']
        if keyword_overlap < 0.1:
            # 关键词重叠度很低，适当降低相似度
            base_similarity *= 0.9

        return min(1.0, max(0.0, base_similarity))

    def _extract_chinese_semantic_features(self, concept: str, definition: str) -> Dict:
        """提取中文语义特征"""
        semantic_features = {}

        # 1. 概念抽象层次分析
        abstraction_level = self._analyze_chinese_abstraction_level(concept, definition)
        semantic_features['abstraction_level'] = abstraction_level

        # 2. 语义关系密度分析
        relation_density = self._analyze_semantic_relation_density(definition)
        semantic_features['relation_density'] = relation_density

        # 3. 认知特征匹配
        cognitive_match = self._analyze_cognitive_feature_match(concept, definition)
        semantic_features['cognitive_match'] = cognitive_match

        # 4. 教育领域相关性
        education_relevance = self._analyze_education_relevance(concept, definition)
        semantic_features['education_relevance'] = education_relevance

        return semantic_features

# 标注：下面这个函里面的内容可以扩展
    def _analyze_chinese_abstraction_level(self, concept: str, definition: str) -> float:
        """改进的中文概念抽象层次分析"""
        concept_abstraction = 0.0

        # 1. 基于预定义概念层次的基础抽象度
        for level, examples in self.chinese_concept_hierarchy.items():
            if concept in examples:
                if level == '具体概念':
                    concept_abstraction = 0.2
                elif level == '一般概念':
                    concept_abstraction = 0.5
                elif level == '抽象概念':
                    concept_abstraction = 0.8
                elif level == '元概念':
                    concept_abstraction = 1.0
                break

        # 2. 基于定义文本的抽象度分析
        if definition:
            words = list(jieba.cut(definition))

            # 抽象词汇识别
            abstract_indicators = {
                '原理', '理论', '方法', '系统', '结构', '过程', '机制',
                '概念', '思想', '模型', '框架', '范式', '认知', '思维',
                '本质', '规律', '关系', '变化', '存在', '意识'
            }

            # 具体词汇识别（降低抽象度）
            concrete_indicators = {
                '操作', '步骤', '实例', '例子', '具体', '实际', '应用',
                '实现', '执行', '计算', '测量', '观察', '实验'
            }

            abstract_count = sum(1 for word in words if word in abstract_indicators)
            concrete_count = sum(1 for word in words if word in concrete_indicators)

            # 计算基于词汇的抽象度
            total_indicators = abstract_count + concrete_count
            if total_indicators > 0:
                word_based_abstraction = abstract_count / total_indicators
            else:
                word_based_abstraction = 0.5

            # 3. 基于定义长度的调整（长定义往往更抽象）
            length_factor = min(1.0, len(definition) / 200)  # 归一化到0-1

            # 4. 综合计算最终抽象度
            if concept_abstraction > 0:  # 如果在预定义层次中找到
                final_abstraction = (
                        concept_abstraction * 0.6 +
                        word_based_abstraction * 0.3 +
                        length_factor * 0.1
                )
            else:  # 如果不在预定义层次中
                final_abstraction = (
                        word_based_abstraction * 0.7 +
                        length_factor * 0.3
                )

            return min(1.0, max(0.0, final_abstraction))

        return concept_abstraction  # 如果没有定义，返回基于名称的抽象度

    def _analyze_semantic_relation_density(self, definition: str) -> float:
        """分析语义关系密度"""
        total_relations = 0
        for relation_type, markers in self.chinese_semantic_relations.items():
            for marker in markers:
                if marker in definition:
                    total_relations += 1

        # 基于文本长度的归一化
        words = list(jieba.cut(definition))
        relation_density = total_relations / max(1, len(words) / 10)
        return min(1.0, relation_density * 0.5)

    def _analyze_cognitive_feature_match(self, concept: str, definition: str) -> float:
        """分析认知特征匹配度"""
        match_score = 0.0

        # 确保 chinese_semantic_enhancement 存在且包含 cognitive_keywords
        if hasattr(self, 'chinese_semantic_enhancement') and self.chinese_semantic_enhancement:
            cognitive_keywords = self.chinese_semantic_enhancement.get('cognitive_keywords', {})
            for category, keywords in cognitive_keywords.items():
                for keyword in keywords:
                    if keyword in definition:
                        match_score += 0.1
                    if keyword == concept:
                        match_score += 0.3
        else:
            # 回退到硬编码的关键词
            fallback_keywords = ['抽象', '归纳', '演绎', '推理', '分析', '综合', '概括',
                                 '记忆', '理解', '应用', '评价', '创造', '迁移']
            for keyword in fallback_keywords:
                if keyword in definition:
                    match_score += 0.1
                if keyword == concept:
                    match_score += 0.3

        return min(1.0, match_score)

    def _analyze_education_relevance(self, concept: str, definition: str) -> float:
        """分析教育领域相关性"""
        relevance_score = 0.0

        if hasattr(self, 'chinese_semantic_enhancement') and self.chinese_semantic_enhancement:
            education_terms = self.chinese_semantic_enhancement.get('education_terms', {})
            for category, terms in education_terms.items():
                for term in terms:
                    if term in definition:
                        relevance_score += 0.15
                    if term == concept:
                        relevance_score += 0.4
        else:
            # 回退到硬编码的教育术语
            fallback_terms = ['启发式', '探究式', '合作学习', '项目学习', '翻转课堂',
                              '行为主义', '认知主义', '建构主义', '知识', '技能', '过程']
            for term in fallback_terms:
                if term in definition:
                    relevance_score += 0.15
                if term == concept:
                    relevance_score += 0.4

        return min(1.0, relevance_score)

    def _analyze_metacognitive_features(self, definition: str) -> Dict:
        """分析元认知特征"""
        metacognitive_scores = {}
        words = jieba.cut(definition)
        word_list = list(words)

        if hasattr(self, 'chinese_semantic_enhancement') and self.chinese_semantic_enhancement:
            metacognitive_terms = self.chinese_semantic_enhancement.get('metacognitive_terms', {})
            for category, processes in metacognitive_terms.items():
                process_score = 0.0
                for process in processes:
                    if any(word in process for word in word_list):
                        process_score += 0.2
                metacognitive_scores[f'metacognitive_{category}'] = min(1.0, process_score)
        else:
            # 回退到硬编码的元认知术语
            fallback_processes = ['目标设定', '策略选择', '时间管理', '过程检查',
                                  '进度评估', '效果判断', '经验总结', '方法改变']
            process_score = 0.0
            for process in fallback_processes:
                if any(word in process for word in word_list):
                    process_score += 0.2
            metacognitive_scores['metacognitive_general'] = min(1.0, process_score)

        return metacognitive_scores

    def _enhance_chinese_meta_features(self, concept: str) -> Dict:
        """增强的中文元特征提取"""
        basic_meta_features = self._extract_chinese_meta_features(concept)

        if concept in self.concept_definitions:
            definition = self.concept_definitions[concept]
            semantic_features = self._extract_chinese_semantic_features(concept, definition)

            # 合并基础元特征和语义特征
            for key, value in semantic_features.items():
                if key in basic_meta_features:
                    basic_meta_features[key] = max(basic_meta_features[key], value)
                else:
                    basic_meta_features[key] = value

        return basic_meta_features

    def _calculate_chinese_semantic_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算中文语义相似度"""
        concept1 = list(concept1_data.keys())[0] if concept1_data else ""
        concept2 = list(concept2_data.keys())[0] if concept2_data else ""

        # 1. 基础语义相似度
        semantic_sim = self._calculate_basic_chinese_similarity(concept1_data, concept2_data)

        # 2. 文化语义相似度
        cultural_sim = self._calculate_cultural_semantic_similarity(concept1, concept2)

        # 3. 教育语义相似度
        education_sim = self._calculate_education_semantic_similarity(concept1_data, concept2_data)

        # 4. 认知层次相似度
        cognitive_sim = self._calculate_cognitive_level_similarity(concept1_data, concept2_data)

        # 加权综合
        weights = {
            'semantic': 0.4,
            'cultural': 0.2,
            'education': 0.25,
            'cognitive': 0.15
        }

        total_similarity = (
                weights['semantic'] * semantic_sim +
                weights['cultural'] * cultural_sim +
                weights['education'] * education_sim +
                weights['cognitive'] * cognitive_sim
        )

        return min(1.0, total_similarity)

    def _calculate_basic_chinese_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算基础中文语义相似度"""
        # 使用词向量或语义网络计算相似度
        concept1 = list(concept1_data.keys())[0] if concept1_data else ""
        concept2 = list(concept2_data.keys())[0] if concept2_data else ""

        # 简单的字符串相似度作为基础
        if len(concept1) == 0 or len(concept2) == 0:
            return 0.0

        # 共同字符比例
        common_chars = set(concept1) & set(concept2)
        char_similarity = len(common_chars) / max(len(set(concept1)), len(set(concept2)))

        # 定义相似度
        def1 = concept1_data.get(concept1, {}).get('definition', '')
        def2 = concept2_data.get(concept2, {}).get('definition', '')

        if def1 and def2:
            # 使用Jaccard相似度计算定义相似度
            words1 = set(jieba.cut(def1))
            words2 = set(jieba.cut(def2))

            if words1 and words2:
                definition_similarity = len(words1 & words2) / len(words1 | words2)
            else:
                definition_similarity = 0.0
        else:
            definition_similarity = 0.0

        return 0.3 * char_similarity + 0.7 * definition_similarity

# 标注：下面这个内容可以扩展（自定义）
    def _calculate_cultural_semantic_similarity(self, concept1: str, concept2: str) -> float:
        """计算文化语义相似度"""
        # 中文特有的文化语义关联
        cultural_groups = {
            '传统价值观': ['仁', '义', '礼', '智', '信', '忠', '孝', '悌'],
            '自然哲学': ['道', '德', '阴阳', '五行', '气', '理', '性', '命'],
            '学习方法': ['学', '思', '问', '辨', '行', '习', '悟', '修']
        }

        same_group = False
        for group, concepts in cultural_groups.items():
            if concept1 in concepts and concept2 in concepts:
                same_group = True
                break

        return 0.8 if same_group else 0.2

# 标注：下面这个内容可以扩展
    def _calculate_education_semantic_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算教育语义相似度"""
        concept1 = list(concept1_data.keys())[0] if concept1_data else ""
        concept2 = list(concept2_data.keys())[0] if concept2_data else ""

        # 检查是否属于同一教育领域
        education_domains = {
            '认知领域': ['记忆', '理解', '应用', '分析', '评价', '创造'],
            '情感领域': ['接受', '反应', '评价', '组织', '内化'],
            '技能领域': ['模仿', '操作', '精确', '衔接', '自然化']
        }

        same_domain = False
        for domain, concepts in education_domains.items():
            if concept1 in concepts and concept2 in concepts:
                same_domain = True
                break

        return 0.7 if same_domain else 0.3

    def _calculate_cognitive_level_similarity(self, concept1_data: Dict, concept2_data: Dict) -> float:
        """计算认知层次相似度"""
        # 获取概念的抽象层次
        level1 = concept1_data.get('semantic_features', {}).get('abstraction_level', 0.5)
        level2 = concept2_data.get('semantic_features', {}).get('abstraction_level', 0.5)

        # 抽象层次越接近，相似度越高
        level_diff = abs(level1 - level2)
        return max(0.0, 1.0 - level_diff * 2)

    def _enhance_migration_similarity(self, concept1: str, concept2: str, base_similarity: float) -> float:
        """基于中文元结构增强迁移相似度"""
        # 检查概念是否共享中文元概念
        shared_meta_concepts = self._find_shared_meta_concepts(concept1, concept2)

        if shared_meta_concepts:
            # 如果有共享的元概念，显著提升相似度
            meta_boost = len(shared_meta_concepts) * 0.15
            enhanced_similarity = min(1.0, base_similarity + meta_boost)
            return enhanced_similarity

        # 检查概念定义中是否包含相同的中文元概念
        definition_meta_overlap = self._check_definition_meta_overlap(concept1, concept2)
        if definition_meta_overlap > 0:
            definition_boost = definition_meta_overlap * 0.1
            enhanced_similarity = min(1.0, base_similarity + definition_boost)
            return enhanced_similarity

        return base_similarity

    def _find_shared_meta_concepts(self, concept1: str, concept2: str) -> List[str]:
        """查找两个概念共享的中文元概念"""
        shared_concepts = []

        # 检查概念名称中直接包含的中文元概念
        for category, data in self.chinese_meta_structure_map.items():
            meta_concepts = data['concepts']
            concept1_metas = [mc for mc in meta_concepts if mc in concept1]
            concept2_metas = [mc for mc in meta_concepts if mc in concept2]

            shared = set(concept1_metas) & set(concept2_metas)
            shared_concepts.extend(list(shared))

        return shared_concepts

    def _check_definition_meta_overlap(self, concept1: str, concept2: str) -> float:
        """检查概念定义中的中文元概念重叠度"""
        if concept1 not in self.concept_definitions or concept2 not in self.concept_definitions:
            return 0.0

        def1 = self.concept_definitions[concept1]
        def2 = self.concept_definitions[concept2]

        # 提取定义中的中文元概念
        def1_metas = self._extract_meta_concepts_from_text(def1)
        def2_metas = self._extract_meta_concepts_from_text(def2)

        if not def1_metas or not def2_metas:
            return 0.0

        # 计算Jaccard相似度
        intersection = len(set(def1_metas) & set(def2_metas))
        union = len(set(def1_metas) | set(def2_metas))

        return intersection / union if union > 0 else 0.0

    def _extract_meta_concepts_from_text(self, text: str) -> List[str]:
        """从文本中提取中文元概念"""
        found_metas = []

        for category, data in self.chinese_meta_structure_map.items():
            meta_concepts = data['concepts']
            for meta_concept in meta_concepts:
                if meta_concept in text:
                    found_metas.append(meta_concept)

        return found_metas
