"""
语义概念映射器 - 基于用户描述提取相关概念
集成 model.py 和 semantic_network.py 的相似度计算能力
"""

import jieba
import numpy as np
from typing import List, Dict, Tuple, Set, Optional
from collections import defaultdict
import re


class SemanticConceptMapper:
    """语义概念映射器 - 复用现有相似度计算能力"""

    def __init__(self, semantic_network, energy_model=None):
        """
        初始化语义概念映射器

        Args:
            semantic_network: EnhancedSemanticConceptNetwork 实例
            energy_model: EnergyMinimizationModel 实例（可选）
        """
        self.semantic_network = semantic_network
        self.energy_model = energy_model

        # 概念缓存
        self.concept_definitions = semantic_network.concept_definitions
        self.concept_keywords = getattr(semantic_network, 'concept_keywords', {})
        # 🆕 确保概念定义文本映射存在
        self.concept_definition_texts = {}
        for concept, data in self.concept_definitions.items():
            self.concept_definition_texts[concept] = data['definition']

        print(f"✅ 语义概念映射器准备就绪: {len(self.concept_definition_texts)}个概念")
        # 构建概念到定义的映射
        self._build_concept_definition_map()

        # 初始化分词器
        self._initialize_tokenizer()

        print(f"✅ 语义概念映射器初始化完成，包含 {len(self.concept_definitions)} 个概念")

    def _build_concept_definition_map(self):
        """构建概念定义映射"""
        self.concept_definition_texts = {}
        for concept, data in self.concept_definitions.items():
            self.concept_definition_texts[concept] = data['definition']

    def _initialize_tokenizer(self):
        """初始化分词器"""
        # 确保 jieba 已加载用户词典（如果有）
        try:
            # 添加概念名称到用户词典以提高分词准确性
            for concept in self.concept_definitions.keys():
                jieba.add_word(concept)
        except:
            pass

    def extract_concepts_from_text(self, text: str, target_concept: str = None,
                                   top_k: int = 8, threshold: float = 0.3,
                                   mode: str = "normal"):
        """从文本中提取相关概念 - 支持不同模式和动态top_k"""
        if not self.concept_definition_texts:
            print("⚠️ 概念定义库为空，无法进行语义分析")
            return []

        print(f"🔍 分析文本: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        print(f"   模式: {mode}, 基础阈值: {threshold}")

        # 🆕 根据模式调整阈值和top_k
        adjusted_threshold, dynamic_top_k = self._get_mode_adjustments(threshold, top_k, mode, text)

        concept_number = len(self.concept_definition_texts)
        print(f"   总概念数: {concept_number}, 动态top_k: {dynamic_top_k}, 调整阈值: {adjusted_threshold}")

        # 1. 文本预处理
        processed_text = self._preprocess_text(text)

        # 2. 计算与所有概念的语义相似度
        concept_similarities = []

        all_concepts = list(self.concept_definition_texts.keys())

        # 🆕 智能调试输出
        debug_info = self._setup_debug_info(mode, concept_number)

        for i, concept in enumerate(all_concepts):
            try:
                # 🆕 智能调试：只在需要时输出
                should_debug = self._should_debug_output(i, concept, debug_info)

                if should_debug:
                    print(f"   [{i + 1}] 计算概念 '{concept}' 的相似度...")

                similarity = self._calculate_text_concept_similarity_with_mode(
                    processed_text, concept, target_concept, mode
                )

                # 🆕 智能调试输出：只显示有意义的相似度
                if should_debug and similarity > debug_info['min_similarity_to_show']:
                    print(f"   [{i + 1}] 概念 '{concept}' 相似度: {similarity:.3f}")

                if similarity >= adjusted_threshold:
                    concept_similarities.append((concept, similarity))

            except Exception as e:
                if debug_info['show_errors'] and i < debug_info['max_error_display']:
                    print(f"   ❌ 概念 '{concept}' 相似度计算失败: {e}")
                continue

        # 3. 排序并返回
        concept_similarities.sort(key=lambda x: x[1], reverse=True)
        result = concept_similarities[:dynamic_top_k]

        # 🆕 详细的结果统计
        self._display_extraction_summary(result, mode, adjusted_threshold, dynamic_top_k)

        return result

    def _get_mode_adjustments(self, threshold: float, top_k: int, mode: str, text: str) -> tuple:
        """🆕 根据模式获取阈值和top_k的调整值"""
        mode_adjustments = {
            "learning_goal": {
                "threshold": 0.12,
                "top_k_base": 10,
                "text_length_bonus": lambda length: min(18, 12 + (length // 30))  # 每30字符增加1个top_k
            },
            "concept_description": {
                "threshold": 0.20,
                "top_k_base": 8,
                "text_length_bonus": lambda length: min(15, 10 + (length // 50))
            },
            "follow_up": {
                "threshold": 0.2,
                "top_k_base": 8,
                "text_length_bonus": lambda length: min(12, 8 + (length // 40))
            },
            "normal": {
                "threshold": 0.3,
                "top_k_base": 8,
                "text_length_bonus": lambda length: min(12, 8 + (length // 60))
            }
        }

        adjustment = mode_adjustments.get(mode, mode_adjustments["normal"])
        adjusted_threshold = adjustment["threshold"]

        # 动态计算top_k
        text_length = len(text)
        dynamic_top_k = adjustment["top_k_base"] + adjustment["text_length_bonus"](text_length)

        return adjusted_threshold, dynamic_top_k

    def _setup_debug_info(self, mode: str, total_concepts: int) -> dict:
        """🆕 设置调试信息"""
        debug_configs = {
            "learning_goal": {
                "enabled": True,
                "max_concepts_to_show": 30,
                "min_similarity_to_show": 0.05,
                "show_errors": True,
                "max_error_display": 30
            },
            "concept_description": {
                "enabled": False,
                "max_concepts_to_show": 10,
                "min_similarity_to_show": 0.1,
                "show_errors": False,
                "max_error_display": 5
            },
            "normal": {
                "enabled": False,
                "max_concepts_to_show": 5,
                "min_similarity_to_show": 0.2,
                "show_errors": False,
                "max_error_display": 3
            }
        }

        return debug_configs.get(mode, debug_configs["normal"])

    def _should_debug_output(self, index: int, concept: str, debug_info: dict) -> bool:
        """🆕 判断是否应该输出调试信息"""
        if not debug_info["enabled"]:
            return False

        # 显示前N个概念
        if index < debug_info["max_concepts_to_show"]:
            return True

        # 每隔20个概念显示一个（用于监控进度）
        if index % 20 == 0:
            return True

        return False

    def _display_extraction_summary(self, result: list, mode: str, threshold: float, top_k: int):
        """🆕 显示提取结果摘要"""
        print(f"✅ 提取完成: 找到 {len(result)} 个相关概念")
        print(f"   模式: {mode}, 阈值: {threshold}, 返回: {top_k}个")

        if result:
            scores = [score for _, score in result]
            avg_similarity = np.mean(scores)
            max_similarity = max(scores)
            min_similarity = min(scores)

            print(f"   统计: 平均{avg_similarity:.3f}, 最高{max_similarity:.3f}, 最低{min_similarity:.3f}")

            # 显示前5个概念
            top_concepts = [f"{concept}({score:.3f})" for concept, score in result[:5]]
            print(f"   前5个概念: {', '.join(top_concepts)}")

            # 🆕 质量评估
            high_quality = len([s for s in scores if s > 0.7])
            medium_quality = len([s for s in scores if 0.4 <= s <= 0.7])

            if high_quality > 0:
                print(f"   🎯 高质量匹配: {high_quality}个")
            if medium_quality > 0:
                print(f"   📊 中等质量匹配: {medium_quality}个")
        else:
            print("   ⚠️ 未找到相关概念，建议降低阈值或检查概念库")

    def _get_adjusted_threshold(self, base_threshold: float, mode: str) -> float:
        """🆕 根据模式调整阈值"""
        threshold_adjustments = {
            "learning_goal": 0.15,  # 学习目标阶段：宽松匹配
            "concept_description": 0.25,  # 概念描述阶段：正常匹配
            "follow_up": 0.2,  # 追问阶段：中等匹配
            "normal": 0.3  # 默认：严格匹配
        }
        return threshold_adjustments.get(mode, base_threshold)

    def _calculate_text_concept_similarity_with_mode(self, text: str, concept: str,
                                                     target_concept: str = None,
                                                     mode: str = "normal") -> float:
        """🆕 根据模式调整的相似度计算"""
        try:
            if concept not in self.concept_definition_texts:
                return 0.0

            concept_definition = self.concept_definition_texts[concept]

            # 🆕 学习目标阶段：优先名称直接匹配
            if mode == "learning_goal":
                # 首先检查概念名称是否直接出现在文本中
                if concept in text:
                    return 0.8  # 直接匹配给予高置信度

                # 检查概念名称的关键词是否出现在文本中
                concept_words = set(jieba.cut(concept))
                text_words = set(jieba.cut(text))

                # 移除停用词
                stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都'}
                concept_words = concept_words - stop_words
                text_words = text_words - stop_words

                # 如果有显著重叠，给予中等置信度
                intersection = len(concept_words.intersection(text_words))
                if intersection >= 1 and len(concept_words) > 0:
                    name_similarity = intersection / len(concept_words)
                    if name_similarity > 0.3:
                        return 0.6  # 名称关键词匹配

            # 🆕 原有的定义相似度计算（对所有模式都适用）
            definition_aspects = concept_definition.split('；')
            if len(definition_aspects) == 1:
                definition_aspects = concept_definition.split(';')

            max_similarity = 0.0

            for aspect in definition_aspects:
                aspect = aspect.strip()
                if not aspect:
                    continue

                aspect_similarity = self._calculate_aspect_similarity_enhanced(text, aspect)
                if aspect_similarity > max_similarity:
                    max_similarity = aspect_similarity

            # 🆕 网络连接增强（如果相关）
            network_boost = 0.0
            if target_concept and self._concepts_connected(target_concept, concept):
                connection_strength = self._get_connection_strength(target_concept, concept)
                network_boost = connection_strength * 0.2

            final_similarity = min(1.0, max_similarity + network_boost)

            # 🆕 学习目标阶段：对定义相似度进行适度增强
            if mode == "learning_goal" and final_similarity > 0.1:
                final_similarity = min(1.0, final_similarity * 1.3)

            return final_similarity

        except Exception as e:
            return 0.0

    def extract_concept_names_from_text(self, text: str, top_k: int = 8) -> List[Tuple[str, float]]:
        """
        🆕 从文本中提取概念名称（直接匹配，不依赖语义相似度）
        用于学习目标收集阶段
        """
        if not self.concept_definition_texts:
            return []

        print(f"🔍 概念名称匹配: '{text}'")

        # 获取所有概念名称
        all_concept_names = list(self.concept_definition_texts.keys())

        # 简单的名称匹配（基于字符串包含）
        matched_concepts = []

        for concept_name in all_concept_names:
            score = self._calculate_name_match_score(concept_name, text)
            if score > 0:
                matched_concepts.append((concept_name, score))

        # 按匹配分数排序
        matched_concepts.sort(key=lambda x: x[1], reverse=True)
        result = matched_concepts[:top_k]

        print(f"✅ 概念名称匹配完成: 找到 {len(result)} 个概念")
        return result

    def _calculate_name_match_score(self, concept_name: str, text: str) -> float:
        """计算概念名称与文本的匹配分数"""

        # 1. 完全匹配
        if concept_name in text:
            return 1.0

        # 2. 分词后部分匹配
        concept_words = set(jieba.cut(concept_name))
        text_words = set(jieba.cut(text))

        # 移除停用词
        stop_words = {'的', '是', '在', '和', '与', '及', '等', '我', '想', '学习', '了解', '掌握'}
        concept_words = concept_words - stop_words
        text_words = text_words - stop_words

        if not concept_words:
            return 0.0

        # 计算重叠比例
        intersection = len(concept_words.intersection(text_words))
        overlap_ratio = intersection / len(concept_words)

        # 3. 子串匹配（处理复合概念）
        substring_match = 0.0
        for word in concept_words:
            if len(word) > 1 and word in text:
                substring_match += 0.3

        # 综合分数
        total_score = overlap_ratio * 0.7 + substring_match * 0.3
        return min(1.0, total_score)

    def _preprocess_text(self, text: str) -> str:
        """文本预处理"""
        # 移除标点符号，保留中文字符和数字
        cleaned_text = re.sub(r'[^\w\u4e00-\u9fff]', ' ', text)
        # 合并多个空格
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text)
        return cleaned_text.strip()

    def _calculate_text_concept_similarity(self, text: str, concept: str, target_concept: str = None) -> float:
        """🆕 计算文本与概念的语义相似度 - 更加宽容的匹配"""
        try:
            # 🆕 简化输出，减少调试信息
            if concept not in self.concept_definition_texts:
                return 0.0

            concept_definition = self.concept_definition_texts[concept]

            # 🆕 处理多重解释：匹配任意一个方面即可
            definition_aspects = concept_definition.split('；')
            if len(definition_aspects) == 1:
                definition_aspects = concept_definition.split(';')

            max_similarity = 0.0

            for aspect in definition_aspects:
                aspect = aspect.strip()
                if not aspect:
                    continue

                # 🆕 计算该方面定义与用户描述的相似度
                aspect_similarity = self._calculate_aspect_similarity_enhanced(text, aspect)

                if aspect_similarity > max_similarity:
                    max_similarity = aspect_similarity

            # 🆕 网络连接增强（如果相关）
            network_boost = 0.0
            if target_concept and self._concepts_connected(target_concept, concept):
                network_boost = self._get_connection_strength(target_concept, concept) * 0.3

            final_similarity = min(1.0, max_similarity + network_boost)
            return final_similarity

        except Exception as e:
            return 0.0

    def _calculate_aspect_similarity_enhanced(self, text: str, aspect: str) -> float:
        """🆕 改进的方面相似度计算 - 更智能的匹配"""
        try:
            # 使用相同的分词方法
            text_words = set(jieba.cut(text))
            aspect_words = set(jieba.cut(aspect))

            # 🆕 更智能的停用词处理
            stop_words = {
                '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
                '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好'
            }

            # 🆕 保留技术相关的重要连接词
            important_connectors = {'通过', '基于', '使用', '包括', '涉及', '应用', '原理', '方法', '技术'}
            stop_words = stop_words - important_connectors

            text_words = text_words - stop_words
            aspect_words = aspect_words - stop_words

            if not aspect_words:
                return 0.0

            intersection = len(text_words.intersection(aspect_words))

            # 🆕 改进的相似度计算：考虑多种因素
            if len(aspect_words) > 0:
                base_similarity = intersection / len(aspect_words)
            else:
                base_similarity = 0.0

            # 🆕 重叠比例奖励
            text_word_count = len(text_words)
            if text_word_count > 0:
                overlap_ratio = intersection / text_word_count
                overlap_bonus = min(0.15, overlap_ratio * 0.3)
            else:
                overlap_ratio = 0.0
                overlap_bonus = 0.0

            # 🆕 核心词奖励（降低门槛）
            core_word_bonus = 0.0
            if intersection >= 1:  # 匹配1个词就给奖励
                core_word_bonus = 0.08

            # 🆕 长文本奖励（如果用户描述详细）
            text_length_bonus = 0.0
            if len(text) > 30:  # 文本较长，说明描述详细
                text_length_bonus = 0.05

            final_similarity = base_similarity + overlap_bonus + core_word_bonus + text_length_bonus
            return min(1.0, final_similarity)

        except Exception as e:
            return 0.0

    def _calculate_keyword_similarity(self, text: str, concept: str) -> float:
        """计算关键词重叠相似度"""
        try:
            # 提取文本关键词
            text_keywords = self._extract_text_keywords(text)

            # 获取概念关键词
            concept_keywords = set(self.concept_keywords.get(concept, []))
            if not concept_keywords:
                # 如果概念没有预定义关键词，从定义中提取
                concept_definition = self.concept_definition_texts.get(concept, "")
                concept_keywords = set(self._extract_keywords_from_text(concept_definition))

            # Jaccard相似度
            if text_keywords and concept_keywords:
                intersection = len(text_keywords.intersection(concept_keywords))
                union = len(text_keywords.union(concept_keywords))
                similarity = intersection / union if union > 0 else 0.0
            else:
                similarity = 0.0

            return similarity

        except Exception as e:
            print(f"⚠️ 关键词相似度计算错误: {e}")
            return 0.0

    def _extract_text_keywords(self, text: str) -> Set[str]:
        """从文本中提取关键词 - 修复版本"""
        try:
            print(f"    正在提取文本关键词: '{text}'")

            # 🆕 直接使用jieba分词，不依赖semantic_network的方法
            words = jieba.cut(text)

            # 🆕 更宽松的过滤条件
            filtered_words = [
                word for word in words
                if len(word) > 1  # 只保留长度>1的词
            ]

            result = set(filtered_words)
            print(f"    提取到关键词: {result}")
            return result

        except Exception as e:
            print(f"    ❌ 关键词提取失败: {e}")
            # 最简单的回退：直接按字符分割
            words = [word for word in text if len(word.strip()) > 1]
            result = set(words)
            print(f"    回退关键词: {result}")
            return result

    def _extract_keywords_from_text(self, text: str) -> List[str]:
        """从文本中提取关键词（基础版本）"""
        if not text:
            return []

        try:
            words = jieba.cut(text)
            # 过滤：长度>1，且不是停用词
            filtered_words = []
            for word in words:
                if len(word) > 1 and self._is_meaningful_word(word):
                    filtered_words.append(word)
            return filtered_words
        except:
            return []

    def _is_meaningful_word(self, word: str) -> bool:
        """判断是否为有意义的词"""
        # 简单的停用词过滤
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很',
                      '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '那'}
        return word not in stop_words

    def _calculate_definition_based_similarity(self, text: str, concept: str) -> float:
        """🆕 基于定义文本计算相似度 - 支持多重解释"""
        try:
            if concept not in self.concept_definition_texts:
                return 0.0

            concept_definition = self.concept_definition_texts[concept]

            # 🆕 处理多重解释：按分号分割不同方面的定义
            definition_aspects = concept_definition.split('；')
            if len(definition_aspects) == 1:
                definition_aspects = concept_definition.split(';')

            max_similarity = 0.0
            best_aspect = ""

            for aspect in definition_aspects:
                aspect = aspect.strip()
                if not aspect:
                    continue

                # 计算该方面定义与用户描述的相似度
                aspect_similarity = self._calculate_aspect_similarity(text, aspect)

                if aspect_similarity > max_similarity:
                    max_similarity = aspect_similarity
                    best_aspect = aspect

            print(f"   最佳匹配方面: '{best_aspect}' (相似度: {max_similarity:.3f})")
            return max_similarity

        except Exception as e:
            print(f"    ❌ 定义相似度计算失败: {e}")
            return 0.0

    def _calculate_aspect_similarity(self, text: str, aspect: str) -> float:
        """🆕 计算单个方面定义与文本的相似度"""
        try:
            # 使用相同的分词方法
            text_words = set(jieba.cut(text))
            aspect_words = set(jieba.cut(aspect))

            # 🆕 移除停用词
            stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个'}
            text_words = text_words - stop_words
            aspect_words = aspect_words - stop_words

            intersection = len(text_words.intersection(aspect_words))
            union = len(text_words.union(aspect_words))

            similarity = intersection / union if union > 0 else 0.0
            return similarity

        except Exception as e:
            print(f"    ❌ 方面相似度计算失败: {e}")
            return 0.0

    def _concepts_connected(self, concept1: str, concept2: str) -> bool:
        """检查两个概念是否在语义网络中连接"""
        try:
            network = self.semantic_network.semantic_network
            return (concept1 in network and concept2 in network[concept1])
        except:
            return False

    def _get_connection_strength(self, concept1: str, concept2: str) -> float:
        """获取语义网络中的连接强度"""
        try:
            network = self.semantic_network.semantic_network
            if concept1 in network and concept2 in network[concept1]:
                return network[concept1][concept2]
        except:
            pass
        return 0.0

    def suggest_learning_path(self, extracted_concepts: List[Tuple[str, float]]) -> Dict:
        """
        基于提取的概念建议学习路径

        Args:
            extracted_concepts: 提取的概念列表，包含相似度得分

        Returns:
            Dict: 学习路径建议
        """
        if not extracted_concepts:
            return self._get_default_learning_path()

        print(f"🎯 基于 {len(extracted_concepts)} 个概念生成学习路径...")

        # 分析领域分布
        domain_counts = defaultdict(int)
        domain_scores = defaultdict(float)

        for concept, score in extracted_concepts:
            domain = self._get_concept_domain(concept)
            domain_counts[domain] += 1
            domain_scores[domain] += score

        # 确定主要领域（基于数量和得分）
        main_domain = None
        if domain_counts:
            # 计算每个领域的平均得分
            domain_avg_scores = {}
            for domain in domain_counts:
                domain_avg_scores[domain] = domain_scores[domain] / domain_counts[domain]

            # 选择数量最多且得分较高的领域
            main_domain = max(domain_avg_scores.items(), key=lambda x: (domain_counts[x[0]], x[1]))[0]

        # 推荐相关概念
        recommended_concepts = self._get_domain_concepts(main_domain, 12)

        # 找出先修概念
        prerequisite_concepts = self._find_prerequisites(extracted_concepts)

        # 找出跨领域连接
        cross_domain_links = self._find_cross_domain_links(extracted_concepts, main_domain)

        learning_path = {
            'main_domain': main_domain,
            'recommended_concepts': recommended_concepts,
            'prerequisite_concepts': prerequisite_concepts,
            'cross_domain_links': cross_domain_links,
            'domain_analysis': dict(domain_counts)
        }

        print(f"✅ 学习路径生成完成 - 主要领域: {self._get_domain_name(main_domain)}")
        return learning_path

    def _get_default_learning_path(self) -> Dict:
        """获取默认学习路径（当没有提取到概念时）"""
        return {
            'main_domain': 'other',
            'recommended_concepts': ['机器学习', '算法', '神经网络', '数据结构', '编程', '人工智能'],
            'prerequisite_concepts': [],
            'cross_domain_links': [],
            'domain_analysis': {}
        }

    def _get_concept_domain(self, concept: str) -> str:
        """获取概念所属领域"""
        try:
            # 使用语义网络的领域获取方法
            if hasattr(self.semantic_network, 'get_domain'):
                return self.semantic_network.get_domain(concept)
        except:
            pass

        # 回退方法：基于概念定义的关键词判断
        definition = self.concept_definition_texts.get(concept, "").lower()

        math_keywords = ['数学', '微积分', '代数', '几何', '概率', '统计']
        cs_keywords = ['程序', '算法', '数据', '网络', '系统', '软件', '编程', '计算机']
        ai_keywords = ['学习', '智能', '神经', '识别', '处理', '人工智能']
        engineering_keywords = ['工程', '控制', '设计', '制造', '嵌入式']
        principle_keywords = ['原理', '理论', '思维', '方法', '基础', '逻辑', '优化', '抽象']

        if any(keyword in definition for keyword in math_keywords):
            return "math"
        elif any(keyword in definition for keyword in cs_keywords):
            return "cs"
        elif any(keyword in definition for keyword in ai_keywords):
            return "ai"
        elif any(keyword in definition for keyword in engineering_keywords):
            return "engineering"
        elif any(keyword in definition for keyword in principle_keywords):
            return "principles"
        else:
            return "other"

    def _get_domain_name(self, domain: str) -> str:
        """获取领域名称"""
        domain_names = {
            'math': '数学基础',
            'cs': '计算机科学',
            'ai': '人工智能',
            'engineering': '工程应用',
            'principles': '核心原理',
            'cognitive_science': '认知科学',
            'professional_practice': '专业实践',
            'general_education': '通识教育',
            'other': '综合学习'
        }
        return domain_names.get(domain, domain)

    def _get_domain_concepts(self, domain: str, limit: int = 10) -> List[str]:
        """获取指定领域的概念"""
        domain_concepts = []
        for concept in self.concept_definitions.keys():
            if self._get_concept_domain(concept) == domain:
                domain_concepts.append(concept)
            if len(domain_concepts) >= limit:
                break
        return domain_concepts

    def _find_prerequisites(self, extracted_concepts: List[Tuple[str, float]]) -> List[str]:
        """找出先修概念"""
        prerequisites = set()
        high_score_concepts = [concept for concept, score in extracted_concepts if score > 0.6]

        for concept in high_score_concepts[:4]:  # 只处理前4个高分概念
            try:
                # 查找连接强度高的邻居作为先修
                neighbors = self._get_concept_neighbors(concept)
                for neighbor, strength in neighbors[:3]:  # 取前3个强连接邻居
                    if neighbor not in [c for c, s in extracted_concepts] and strength > 0.5:
                        prerequisites.add(neighbor)
            except:
                pass

        return list(prerequisites)[:6]  # 限制数量

    def _get_concept_neighbors(self, concept: str) -> List[Tuple[str, float]]:
        """获取概念的邻居及其连接强度"""
        try:
            network = self.semantic_network.semantic_network
            if concept in network:
                neighbors = []
                for neighbor, strength in network[concept].items():
                    neighbors.append((neighbor, strength))
                # 按连接强度排序
                neighbors.sort(key=lambda x: x[1], reverse=True)
                return neighbors
        except:
            pass
        return []

    def _find_cross_domain_links(self, extracted_concepts: List[Tuple[str, float]], main_domain: str) -> List[Dict]:
        """找出跨领域连接"""
        cross_links = []

        for concept, score in extracted_concepts[:5]:  # 处理前5个概念
            concept_domain = self._get_concept_domain(concept)
            if concept_domain != main_domain:
                # 找到连接两个领域的桥梁概念
                bridge_concepts = self._find_bridge_concepts(concept, main_domain)
                if bridge_concepts:
                    cross_links.append({
                        'from_domain': concept_domain,
                        'to_domain': main_domain,
                        'bridge_concepts': bridge_concepts,
                        'source_concept': concept
                    })

        return cross_links[:3]  # 最多返回3个跨领域连接

    def _find_bridge_concepts(self, concept: str, target_domain: str) -> List[str]:
        """找到桥梁概念（连接源概念和目标领域的概念）"""
        try:
            bridges = []
            # 查找概念的邻居中属于目标领域的概念
            neighbors = self._get_concept_neighbors(concept)
            for neighbor, strength in neighbors:
                if self._get_concept_domain(neighbor) == target_domain and strength > 0.4:
                    bridges.append(neighbor)
            return bridges[:2]  # 返回前2个桥梁概念
        except:
            return []

    def analyze_learning_goals(self, goal_text: str) -> Dict:
        """
        分析学习目标文本并生成完整报告

        Args:
            goal_text: 学习目标描述文本

        Returns:
            Dict: 包含概念提取和学习路径的完整报告
        """
        print("=" * 50)
        print("🎯 学习目标分析")
        print("=" * 50)

        # 1. 提取相关概念
        extracted_concepts = self.extract_concepts_from_text(goal_text, top_k=10)

        # 2. 生成学习路径
        learning_path = self.suggest_learning_path(extracted_concepts)

        # 3. 生成分析报告
        report = {
            'goal_text': goal_text,
            'extracted_concepts': extracted_concepts,
            'learning_path': learning_path,
            'analysis_summary': self._generate_analysis_summary(extracted_concepts, learning_path)
        }

        return report

    def _generate_analysis_summary(self, extracted_concepts: List[Tuple[str, float]], learning_path: Dict) -> Dict:
        """生成分析摘要"""
        total_concepts = len(extracted_concepts)
        avg_similarity = np.mean([score for _, score in extracted_concepts]) if extracted_concepts else 0

        # 概念理解深度分析
        high_confidence = len([c for c, s in extracted_concepts if s > 0.7])
        medium_confidence = len([c for c, s in extracted_concepts if 0.4 <= s <= 0.7])
        low_confidence = len([c for c, s in extracted_concepts if s < 0.4])

        return {
            'total_extracted_concepts': total_concepts,
            'average_similarity': avg_similarity,
            'understanding_depth': {
                'high_confidence': high_confidence,
                'medium_confidence': medium_confidence,
                'low_confidence': low_confidence
            },
            'main_domain': learning_path['main_domain'],
            'domain_name': self._get_domain_name(learning_path['main_domain']),
            'recommended_concept_count': len(learning_path['recommended_concepts']),
            'prerequisite_count': len(learning_path['prerequisite_concepts']),
            'cross_domain_count': len(learning_path['cross_domain_links'])
        }


# 测试函数
def test_semantic_concept_mapper():
    """测试语义概念映射器"""
    try:
        from core.semantic_network import EnhancedSemanticConceptNetwork

        print("🧪 测试语义概念映射器...")

        # 初始化语义网络
        semantic_network = EnhancedSemanticConceptNetwork()
        semantic_network.build_comprehensive_network()

        # 初始化映射器
        mapper = SemanticConceptMapper(semantic_network)

        # 测试文本
        test_texts = [
            "我想学习机器学习算法和神经网络",
            "编程和数据结构的基础知识",
            "数学原理在人工智能中的应用",
            "计算机系统和软件工程"
        ]

        for i, text in enumerate(test_texts, 1):
            print(f"\n{'=' * 40}")
            print(f"测试 {i}: {text}")
            print(f"{'=' * 40}")

            # 提取概念
            concepts = mapper.extract_concepts_from_text(text)
            print(f"提取的概念: {concepts}")

            # 分析学习目标
            report = mapper.analyze_learning_goals(text)
            summary = report['analysis_summary']

            print(f"主要领域: {summary['domain_name']}")
            print(f"推荐学习概念: {len(report['learning_path']['recommended_concepts'])}个")
            print(f"先修概念: {report['learning_path']['prerequisite_concepts']}")

        print("\n✅ 测试完成！")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_semantic_concept_mapper()