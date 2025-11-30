"""
增强版问卷系统 - 集成语义概念映射器和用户网络分析器
深层语义分析替代表面关键词匹配
"""

import networkx as nx
import time
from typing import Dict, List, Optional
import numpy as np
from collections import defaultdict
# 🆕 导入新的语义概念映射器和用户网络分析器
from questionnaire_ai_torch.core.semantic_concept_mapper import SemanticConceptMapper
from questionnaire_ai_torch.analyzers.user_network_analyzer import UserNetworkAnalyzer

# 原有导入保持不变
from questionnaire_ai_torch.utils.dynamic_concept_selector import DynamicConceptSelector
from questionnaire_ai_torch.utils.follow_up_engine import FollowUpEngine
from questionnaire_ai_torch.utils.realtime_network_updater import RealtimeNetworkUpdater
from core.semantic_network import EnhancedSemanticConceptNetwork
from questionnaire_ai_torch.data.question_bank import QUESTION_BANK, ANSWER_MAPPING_RULES


class EnhancedQuestionnaire:
    """增强版问卷系统 - 集成语义概念映射器和用户网络分析器"""

    def __init__(self):
        # 1. 首先初始化语义网络
        self.semantic_network = EnhancedSemanticConceptNetwork()

        # 2. 立即构建语义网络
        self._initialize_semantic_network()

        # 3. 只有在网络构建完成后才初始化依赖网络的组件
        if self.semantic_network and len(self.semantic_network.concept_definitions) > 0:
            try:
                # 🆕 初始化语义概念映射器
                self.concept_mapper = SemanticConceptMapper(self.semantic_network)

                # 🆕 使用增强的用户网络分析器
                self.user_network_analyzer = UserNetworkAnalyzer(
                    self.semantic_network, self.concept_mapper
                )

                # 其他依赖网络的组件
                self.concept_selector = DynamicConceptSelector(self.semantic_network)
                self.network_updater = RealtimeNetworkUpdater(self.semantic_network)

                print(f"✅ 语义分析组件初始化完成 - {len(self.semantic_network.concept_definitions)}个概念")

            except Exception as e:
                print(f"⚠️ 组件初始化失败: {e}")
                self._initialize_fallback_components()
        else:
            print("❌ 语义网络构建失败，使用回退组件")
            self._initialize_fallback_components()

        # 不依赖网络的组件
        self.follow_up_engine = FollowUpEngine()
        self.residual_calibrator = ResidualCalibrator()

        # 用户状态跟踪
        self.user_responses = {
            'learning_style_choices': {},
            'learning_goals': {},
            'concept_descriptions': {},
            'follow_up_answers': {},
            'user_info': {}
        }

        self.current_concepts = []
        self.concept_index = 0
        self.baseline_parameters = None

        # 🆕 新增：分析统计
        self.analysis_statistics = {
            'total_concepts_analyzed': 0,
            'average_understanding_quality': 0.0,
            'semantic_richness_trend': [],
            'cognitive_patterns_frequency': defaultdict(int)
        }

        # 🆕 概念收集器
        self.concept_collector = {
            'learning_goal': set(),
            'concept_descriptions': set(),
            'follow_up': set(),
            'all_concepts': set()
        }

    def collect_concepts_from_analysis(self, analysis_result, stage):
        """从分析结果中收集概念"""
        if not analysis_result:
            return

        concepts_to_collect = []

        # 从语义丰富度中提取概念
        semantic_richness = analysis_result.get('semantic_richness', {})
        if semantic_richness.get('top_concepts'):
            concepts_to_collect.extend([concept for concept, score in semantic_richness['top_concepts']])

        # 从提到的概念中提取
        mentioned_concepts = analysis_result.get('mentioned_concepts', [])
        concepts_to_collect.extend(mentioned_concepts)

        # 收集概念
        for concept in concepts_to_collect:
            if concept and isinstance(concept, str):
                self.concept_collector[stage].add(concept)
                self.concept_collector['all_concepts'].add(concept)

        if concepts_to_collect:
            print(f"   📥 分析阶段概念收集: {len(concepts_to_collect)} 个概念")

    def get_all_collected_concepts(self):
        """获取所有收集的概念"""
        all_concepts = list(self.concept_collector['all_concepts'])

        # 显示收集统计
        print(f"📊 问卷内部概念收集统计:")
        print(f"   学习目标: {len(self.concept_collector['learning_goal'])} 个概念")
        print(f"   概念描述: {len(self.concept_collector['concept_descriptions'])} 个概念")
        print(f"   追问: {len(self.concept_collector['follow_up'])} 个概念")
        print(f"   总计: {len(all_concepts)} 个概念")

        return all_concepts

    def reset_concept_collector(self):
        """重置概念收集器"""
        self.concept_collector = {
            'learning_goal': set(),
            'concept_descriptions': set(),
            'follow_up': set(),
            'all_concepts': set()
        }

    def _initialize_fallback_components(self):
        """🎯 初始化回退组件"""
        self.concept_mapper = None
        self.user_network_analyzer = None
        self.concept_selector = None
        self.network_updater = None
        print("⚠️ 使用回退组件，语义分析功能受限")

    def _initialize_semantic_network(self):
        """🎯 初始化语义网络 - 增强错误处理"""
        print("正在构建语义网络...")
        try:
            # 确保网络构建成功
            self.semantic_network.build_comprehensive_network()

            # 检查网络是否真的构建成功
            if len(self.semantic_network.concept_definitions) == 0:
                print("⚠️ 网络构建后概念数量为0，使用回退概念")
                self._add_fallback_concepts()
            else:
                print(f"✅ 语义网络构建完成! 包含 {len(self.semantic_network.concept_definitions)} 个概念")

        except Exception as e:
            print(f"❌ 语义网络构建失败: {e}")
            self._add_fallback_concepts()

    def _add_fallback_concepts(self):
        """🎯 添加回退概念确保网络不为空"""
        try:
            # 硬编码的核心概念
            fallback_concepts = {
                '机器学习': '通过算法让计算机从数据中学习模式的技术',
                '算法': '解决问题的明确步骤和规则序列',
                '神经网络': '模仿人脑神经元结构的计算模型',
                '数据结构': '计算机中组织和存储数据的方式',
                '编程': '编写计算机程序的过程',
                '人工智能': '让机器模拟人类智能行为的技术',
                '深度学习': '基于多层神经网络的机器学习方法',
                '监督学习': '从标注数据中学习输入输出映射的机器学习方法'
            }

            for concept, definition in fallback_concepts.items():
                self.semantic_network.add_concept_definition(concept, definition, "fallback")

            # 重新构建网络
            self.semantic_network.build_comprehensive_network()
            print(f"✅ 回退概念添加完成: {len(fallback_concepts)}个概念")

        except Exception as e:
            print(f"❌ 回退概念添加失败: {e}")

    def run_enhanced_questionnaire(self) -> Dict:
        """运行增强版问卷 - 集成深层语义分析"""
        print("=" * 60)
        print("           🧠 智能增强问卷模式")
        print("=" * 60)
        print("本问卷使用深层语义分析技术，能够理解您描述背后的概念网络")
        print("而不仅仅是表面关键词匹配")

        try:
            # 🆕 阶段1: 选择题建立基准参数
            self._collect_learning_style_choices()

            # 🆕 阶段2: 收集学习目标（使用概念映射器）
            self._collect_learning_goals_enhanced()

            # 🆕 阶段3: 动态概念评估（使用用户网络分析器）
            self._conduct_dynamic_concept_assessment_enhanced()

            # 阶段4: 生成个性化报告
            final_report = self._generate_personalized_report_enhanced()

            return final_report

        except KeyboardInterrupt:
            print("\n\n问卷已中断")
            return None
        except Exception as e:
            print(f"\n问卷执行出错: {e}")
            import traceback
            traceback.print_exc()
            return None


    def _collect_learning_style_choices(self):
        """收集学习风格选择题并建立基准参数"""
        print("\n📝 第一步：学习风格选择题")
        print("-" * 30)
        print("请回答以下问题，帮助我们建立个性化基准：\n")

        learning_style_questions = QUESTION_BANK['learning_style']
        baseline = {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.5,
            'abstraction_ability': 0.5,
            'cross_domain_facility': 0.5
        }

        # 收集所有学习风格问题
        for category, questions in learning_style_questions.items():
            print(f"\n--- {self._get_category_name(category)} ---")

            for question in questions:
                answer = self._ask_single_choice_question(question)
                self.user_responses['learning_style_choices'][question['id']] = answer

        # 🆕 应用映射规则计算基准参数
        for question_id, answer in self.user_responses['learning_style_choices'].items():
            if question_id in ANSWER_MAPPING_RULES:
                mapping = ANSWER_MAPPING_RULES[question_id].get(answer, {})
                for param, value in mapping.items():
                    baseline[param] = baseline.get(param, 0.5) + value * 0.1

        # 归一化到合理范围
        for param in baseline:
            baseline[param] = max(0.1, min(0.9, baseline[param]))

        # 🆕 设置基准参数到残差校准器
        self.baseline_parameters = baseline
        self.residual_calibrator.set_baseline(baseline)

        print(f"\n✅ 基准参数已建立:")
        for param, value in baseline.items():
            print(f"   {param}: {value:.3f}")

    def _collect_learning_goals_enhanced(self):
        """🆕 收集学习目标 - 添加概念收集"""
        print("\n🎯 第二步：学习目标评估")
        print("-" * 30)

        # 收集基本信息
        self.user_responses['user_info']['background'] = input("您的专业背景是？ ")
        self.user_responses['user_info']['experience_level'] = self._ask_experience_level()

        # 使用宽松模式分析学习目标
        learning_goal = input("您的学习目标是什么？请详细描述： ")
        self.user_responses['user_info']['learning_goal'] = learning_goal

        # 🆕 使用宽松模式分析学习目标
        print("\n🔍 深度分析您的学习目标...")
        if self.concept_mapper:
            # 使用学习目标模式，降低阈值
            extracted_concepts = self.concept_mapper.extract_concepts_from_text(
                learning_goal,
                top_k=20,  # 🆕 增加提取数量
                threshold=0.12,  # 🆕 降低阈值以获取更多概念
                mode="learning_goal"
            )

            # 🆕 收集学习目标阶段的概念
            for concept, score in extracted_concepts:
                self.concept_collector['learning_goal'].add(concept)
                self.concept_collector['all_concepts'].add(concept)

            print(f"📥 学习目标概念收集: {len(extracted_concepts)} 个概念")

            # 保存分析结果
            self.user_responses['learning_goals'] = {
                'extracted_concepts': extracted_concepts,
                'goal_text': learning_goal,
                'extraction_method': 'semantic_analysis'
            }

            # 🆕 基于分析结果动态选择概念 - 但保留所有概念用于训练
            learning_goals_data = {
                'goal_description': learning_goal,
                'experience_level': self.user_responses['user_info']['experience_level'],
                'background': self.user_responses['user_info']['background'],
                'extracted_concepts': extracted_concepts
            }

            # 🆕 动态选择概念用于评估（保持原有逻辑，但训练时使用所有概念）
            self.current_concepts = self.concept_selector.select_concepts_based_on_goals(learning_goals_data)

            print(f"\n✅ 已为您选择 {len(self.current_concepts)} 个相关概念进行评估")
            print(f"📊 学习目标分析结果:")
            print(f"   - 识别概念: {len(extracted_concepts)}个")

            # 显示提取的概念
            if extracted_concepts:
                top_concepts = [f"{concept}({score:.2f})" for concept, score in extracted_concepts[:8]]
                print(f"   - 主要概念: {', '.join(top_concepts)}")
        else:
            # 回退逻辑
            self._handle_learning_goals_fallback(learning_goal)

    def _handle_learning_goals_fallback(self, learning_goal: str):
        """🆕 处理学习目标分析失败的回退逻辑"""
        print("⚠️ 语义分析失败，使用回退方法...")

        # 简单的关键词提取
        import jieba
        words = list(jieba.cut(learning_goal))
        keywords = [word for word in words if len(word) > 1]

        # 使用常见概念进行匹配
        common_concepts = ['机器学习', '算法', '神经网络', '数据结构', '编程', '人工智能', '深度学习']
        extracted_concepts = []

        for concept in common_concepts:
            if concept in learning_goal:
                extracted_concepts.append((concept, 0.7))  # 给予中等置信度

        # 如果匹配到的概念太少，添加一些默认概念
        if len(extracted_concepts) < 3:
            for concept in common_concepts[:3]:
                if concept not in [c for c, s in extracted_concepts]:
                    extracted_concepts.append((concept, 0.5))  # 给予较低置信度

        self.user_responses['learning_goals'] = {
            'extracted_concepts': extracted_concepts,
            'goal_text': learning_goal,
            'extraction_method': 'fallback'
        }

        # 基于提取结果选择概念
        learning_goals_data = {
            'goal_description': learning_goal,
            'experience_level': self.user_responses['user_info']['experience_level'],
            'background': self.user_responses['user_info']['background'],
            'extracted_concepts': extracted_concepts
        }

        # 动态选择概念
        self.current_concepts = self.concept_selector.select_concepts_based_on_goals(learning_goals_data)

        print(f"\n✅ 已为您选择 {len(self.current_concepts)} 个相关概念进行评估")
        print(f"📊 学习目标分析结果 (回退模式):")
        print(f"   - 识别概念: {len(extracted_concepts)}个")

        if extracted_concepts:
            top_concepts = [f"{concept}({score:.2f})" for concept, score in extracted_concepts[:5]]
            print(f"   - 主要概念: {', '.join(top_concepts)}")

    def _conduct_dynamic_concept_assessment_enhanced(self):
        """🆕 执行动态概念评估 - 添加概念收集"""
        print("\n📚 第三步：概念理解评估")
        print("-" * 30)
        print("请用您自己的话描述以下概念，系统将进行深层语义分析")

        total_concepts = len(self.current_concepts)

        # 🆕 初始化分析统计
        self.analysis_statistics['total_concepts_analyzed'] = total_concepts

        for i, concept in enumerate(self.current_concepts):
            print(f"\n{'=' * 50}")
            print(f"[{i + 1}/{total_concepts}] 概念: {concept}")
            print(f"{'=' * 50}")

            # 获取概念描述
            description = self._get_concept_description_enhanced(concept)
            if not description:
                continue

            # 🆕 使用增强的用户网络分析器分析回答
            print("🧠 正在进行深层语义分析...")
            analysis_result = self.user_network_analyzer.analyze_concept_response(
                concept, description
            )

            # 🆕 从分析结果中收集概念
            self.collect_concepts_from_analysis(analysis_result, 'concept_descriptions')

            # 🆕 显示增强的分析结果
            self._display_enhanced_analysis_results(concept, analysis_result)

            # 保存用户回答
            self.user_responses['concept_descriptions'][concept] = description

            # 🆕 更新分析统计
            self._update_analysis_statistics(concept, analysis_result)

            # 🆕 基于理解质量决定是否追问
            understanding_quality = analysis_result['understanding_quality']['overall_quality']
            if understanding_quality < 0.7:  # 理解质量中等以下时追问
                print("\n💡 为了更深入了解，请回答追问问题:")
                follow_up_answers = self._handle_follow_up_questions_enhanced(concept, description, analysis_result)
                if follow_up_answers:
                    self.user_responses['follow_up_answers'][concept] = follow_up_answers

            self._show_progress_enhanced(i + 1, total_concepts, analysis_result)

    def _get_concept_description_enhanced(self, concept: str) -> str:
        """🆕 获取概念描述 - 放宽质量要求"""
        prompt = self._get_concept_prompt_enhanced(concept)
        print(f"💬 {prompt}")
        print("💡 提示: 请描述您对这个概念的理解，不需要非常完整")
        print("   可以包括：核心思想、实际应用或个人体会")

        while True:
            try:
                description = input("\n您的描述: ").strip()
                if len(description) < 8:  # 🆕 降低长度要求
                    print("❌ 描述太短，请至少写8个字以上")
                    continue

                # 🆕 简化质量检查
                quality_hint = self._get_quality_hint_enhanced(description, concept)
                if quality_hint:
                    print(f"💡 建议: {quality_hint}")
                    continue_choice = input("是否重新描述？(y/n，建议继续): ").strip().lower()
                    if continue_choice in ['y', 'yes']:
                        continue

                return description

            except KeyboardInterrupt:
                print("\n跳过此概念")
                return None

    def _get_quality_hint_enhanced(self, description: str, concept: str) -> str:
        """🆕 增强的质量提示 - 更加宽容"""
        word_count = len(description)

        # 🆕 非常宽松的质量检查
        if word_count < 10:
            return "描述较短，但可以继续"
        elif word_count < 20:
            # 检查是否包含一些关键词
            keywords = self._get_concept_keywords(concept)
            found_keywords = [kw for kw in keywords if kw in description]
            if len(found_keywords) == 0:
                return "建议提及一些相关关键词"

        return ""  # 没有提示

    def _get_concept_keywords(self, concept: str) -> List[str]:
        """🆕 获取概念的关键词（用于质量检查）"""
        keyword_map = {
            '建模': ['模型', '简化', '抽象', '系统', '描述', '模拟'],
            '反馈': ['输出', '输入', '影响', '正反馈', '负反馈', '稳定', '调节'],
            '深度学习': ['神经网络', '层次', '特征', '学习', '训练', '模型'],
            '神经网络': ['神经元', '连接', '权重', '学习', '层次', '激活'],
            '机器学习': ['数据', '学习', '算法', '模式', '预测', '训练']
        }
        return keyword_map.get(concept, ['学习', '技术', '方法', '系统'])

    def _get_concept_prompt_enhanced(self, concept: str) -> str:
        """🆕 获取概念提示 - 增强版"""
        # 基于概念类型提供不同的提示
        concept_type = self._classify_concept_type(concept)

        if concept_type == 'principle':
            return f'请描述"{concept}"的核心原理、理论基础和思维方法'
        elif concept_type == 'technical':
            return f'请解释"{concept}"的技术实现、关键步骤和实际应用'
        elif concept_type == 'application':
            return f'请描述"{concept}"的应用场景、实践案例和使用效果'
        else:
            return f'请详细描述您对"{concept}"的理解'

    def _classify_concept_type(self, concept: str) -> str:
        """🆕 分类概念类型"""
        principle_indicators = ['原理', '理论', '基础', '方法', '思维', '逻辑', '优化', '抽象']
        technical_indicators = ['算法', '编程', '代码', '实现', '技术', '系统', '结构']
        application_indicators = ['应用', '实践', '案例', '场景', '项目', '解决', '使用']

        if any(indicator in concept for indicator in principle_indicators):
            return 'principle'
        elif any(indicator in concept for indicator in technical_indicators):
            return 'technical'
        elif any(indicator in concept for indicator in application_indicators):
            return 'application'
        else:
            return 'technical'

    def _get_quality_hint(self, description: str) -> str:
        """🆕 获取质量提示"""
        word_count = len(description.split())

        if word_count < 20:
            return "描述较短，建议补充更多细节"
        elif '例如' not in description and '比如' not in description:
            return "建议添加具体例子来丰富描述"
        elif '因为' not in description and '所以' not in description:
            return "建议解释概念间的因果关系"
        else:
            return ""

    def _display_enhanced_analysis_results(self, concept: str, analysis_result: Dict):
        """🆕 显示增强的分析结果"""
        # 理解质量
        quality = analysis_result['understanding_quality']
        print(f"\n📊 分析结果:")
        print(f"   理解质量: {quality['overall_quality']:.2f}/1.0 ({quality['quality_level']})")

        # 语义丰富度
        richness = analysis_result['semantic_richness']
        if richness:
            print(f"   语义丰富度: {richness.get('extracted_count', 0)}个相关概念")
            if richness.get('top_concepts'):
                top_concepts = ", ".join([f"{c}({s:.2f})" for c, s in richness['top_concepts'][:3]])
                print(f"   主要关联: {top_concepts}")

        # 认知模式
        patterns = [p for p, active in analysis_result['cognitive_patterns'].items() if active]
        if patterns:
            print(f"   认知模式: {', '.join(patterns)}")

        # 网络连接
        connections = analysis_result['connection_analysis']
        print(f"   网络连接: {connections['new_connections']}新 + {connections['strengthened_connections']}强化")
        if connections['domain_crossings'] > 0:
            print(f"   跨领域连接: {connections['domain_crossings']}个")

        # 参数调整
        adjustments = analysis_result['parameter_adjustments']
        significant_adjustments = {k: v for k, v in adjustments.items() if abs(v) > 0.02}
        if significant_adjustments:
            print(f"   参数调整: {significant_adjustments}")

    def _update_analysis_statistics(self, concept: str, analysis_result: Dict):
        """🆕 更新分析统计"""
        # 更新理解质量
        quality = analysis_result['understanding_quality']['overall_quality']
        self.analysis_statistics['average_understanding_quality'] = (
            self.analysis_statistics['average_understanding_quality'] + quality
        ) / 2

        # 更新语义丰富度趋势
        richness = analysis_result['semantic_richness'].get('semantic_density', 0)
        self.analysis_statistics['semantic_richness_trend'].append(richness)

        # 更新认知模式频率
        patterns = analysis_result['cognitive_patterns']
        for pattern, active in patterns.items():
            if active:
                self.analysis_statistics['cognitive_patterns_frequency'][pattern] += 1

    def _handle_follow_up_questions_enhanced(self, concept: str, initial_answer: str,
                                             analysis_result: Dict) -> Dict:
        """🆕 处理追问问题 - 添加概念收集"""
        follow_up_answers = {}

        # 🆕 基于分析结果生成更有针对性的追问
        understanding_gaps = self._identify_understanding_gaps(analysis_result)

        for gap_type in understanding_gaps[:2]:  # 最多2个追问
            question = self._generate_targeted_follow_up(concept, gap_type, analysis_result)
            if question:
                print(f"\n❓ {question}")
                answer = input("您的回答: ").strip()
                if answer:
                    follow_up_answers[gap_type] = answer

                    # 🆕 分析追问回答并收集概念
                    if self.concept_mapper:
                        follow_up_concepts = self.concept_mapper.extract_concepts_from_text(
                            answer, concept, threshold=0.2, top_k=15  # 🆕 增加提取数量
                        )
                        # 🆕 收集追问阶段的概念
                        for concept_name, score in follow_up_concepts:
                            self.concept_collector['follow_up'].add(concept_name)
                            self.concept_collector['all_concepts'].add(concept_name)

                        print(f"   📥 追问概念收集: {len(follow_up_concepts)} 个相关概念")

        return follow_up_answers

    def _identify_understanding_gaps(self, analysis_result: Dict) -> List[str]:
        """🆕 识别理解差距"""
        gaps = []
        quality = analysis_result['understanding_quality']

        # 检查结构质量
        structure_breakdown = quality.get('structure_breakdown', {})
        for aspect, score in structure_breakdown.items():
            if score < 0.5:
                gaps.append(f"{aspect}_deficiency")

        # 检查语义丰富度
        richness = analysis_result['semantic_richness']
        if richness.get('extracted_count', 0) < 3:
            gaps.append("semantic_poverty")

        # 检查认知深度
        if quality.get('cognitive_depth', 0) < 0.4:
            gaps.append("shallow_understanding")

        return gaps

    def _generate_targeted_follow_up(self, concept: str, gap_type: str,
                                   analysis_result: Dict) -> str:
        """🆕 生成针对性追问"""
        gap_questions = {
            'definition_deficiency': f"您能更精确地定义'{concept}'的核心含义吗？",
            'explanation_deficiency': f"您能解释一下'{concept}'背后的工作原理吗？",
            'example_deficiency': f"请举一个'{concept}'在实际中的应用例子？",
            'application_deficiency': f"'{concept}'可以解决哪些实际问题？",
            'semantic_poverty': f"'{concept}'与哪些其他概念有联系？",
            'shallow_understanding': f"'{concept}'的本质特征或核心原理是什么？"
        }

        return gap_questions.get(gap_type, f"关于'{concept}'，您还有什么补充说明？")

    def _show_progress_enhanced(self, current: int, total: int, analysis_result: Dict):
        """🆕 显示进度 - 增强版"""
        progress = current / total * 100

        # 🆕 显示实时统计
        print(f"\n📈 进度: {current}/{total} ({progress:.1f}%)")
        print(f"   当前平均理解质量: {self.analysis_statistics['average_understanding_quality']:.2f}/1.0")

        # 每完成25%显示一次详细报告
        if current % max(1, total // 4) == 0:
            self._show_interim_report_enhanced()

    def _show_interim_report_enhanced(self):
        """🆕 显示中期报告 - 增强版"""
        network_summary = self.user_network_analyzer.get_analysis_summary()

        print("\n" + "=" * 50)
        print("        🧠 当前认知网络分析报告")
        print("=" * 50)
        print(f"📊 总体统计:")
        print(f"   分析概念: {network_summary['total_concepts_analyzed']}个")
        print(f"   网络规模: {network_summary['network_size']}个节点")
        print(f"   网络密度: {network_summary['network_density']:.2f}")

        print(f"🎯 理解水平:")
        print(f"   平均质量: {self.analysis_statistics['average_understanding_quality']:.2f}/1.0")

        print(f"🧩 认知模式:")
        predominant_patterns = network_summary.get('predominant_cognitive_patterns', [])
        if predominant_patterns:
            print(f"   主要模式: {', '.join(predominant_patterns)}")

        print(f"📈 发展趋势:")
        trend = network_summary.get('parameter_trend', {})
        for param, direction in trend.items():
            if direction != 'insufficient_data':
                print(f"   {param}: {direction}")

    def _generate_personalized_report_enhanced(self) -> Dict:
        """🆕 生成个性化报告 - 使用完整分析数据"""
        print("\n" + "=" * 50)
        print("       🎓 生成个性化分析报告")
        print("=" * 50)

        try:
            # 🆕 使用用户网络分析器获取完整分析数据
            comprehensive_data = {}
            if hasattr(self, 'user_network_analyzer') and self.user_network_analyzer:
                try:
                    comprehensive_data = self.user_network_analyzer.get_comprehensive_analysis_data()
                except Exception as e:
                    print(f"⚠️ 完整分析数据获取失败: {e}")
                    comprehensive_data = self.user_network_analyzer._get_empty_comprehensive_data()
            else:
                comprehensive_data = self._get_empty_comprehensive_data_fallback()

            # 🆕 获取最终参数
            final_parameters = {}
            if hasattr(self, 'user_network_analyzer') and self.user_network_analyzer:
                try:
                    final_parameters = self.user_network_analyzer.get_final_parameters(
                        self.baseline_parameters
                    )
                except Exception as e:
                    print(f"⚠️ 参数计算失败: {e}")
                    final_parameters = self.baseline_parameters.copy() if self.baseline_parameters else self._get_default_parameters()
            else:
                final_parameters = self.baseline_parameters.copy() if self.baseline_parameters else self._get_default_parameters()

            # 🆕 获取理解报告
            understanding_report = self._get_understanding_report_enhanced()

            # 🆕 分析学习风格
            learning_style = self._analyze_learning_style_enhanced(final_parameters, comprehensive_data['summary'])

            # 🆕 生成推荐
            recommendations = self._generate_recommendations_enhanced(
                understanding_report, learning_style, comprehensive_data['summary']
            )

            # 🆕 生成学习路径
            learning_path = self._generate_learning_path_enhanced()

            # 🆕 确保返回完整数据
            analyzed_concepts = list(self.user_responses['concept_descriptions'].keys())

            final_report = {
                'learning_style': learning_style,
                'concept_understanding': understanding_report,
                'recommendations': recommendations,
                'learning_path': learning_path,
                'baseline_parameters': self.baseline_parameters.copy() if self.baseline_parameters else self._get_default_parameters(),
                'final_parameters': final_parameters,
                'network_analysis': comprehensive_data['summary'],
                'comprehensive_analysis': comprehensive_data,  # 🆕 新增完整分析数据
                'analyzed_concepts': analyzed_concepts,
                'analysis_statistics': self.analysis_statistics.copy(),
                'user_network_features': comprehensive_data['network_features']
            }

            # 🆕 显示最终报告
            self._display_final_report_enhanced(final_report)

            return final_report

        except Exception as e:
            print(f"❌ 报告生成失败: {e}")
            import traceback
            traceback.print_exc()
            return self._get_fallback_report()

    def _get_empty_comprehensive_data_fallback(self) -> Dict:
        """🆕 获取空的完整数据回退方法"""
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
            'network_features': {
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
            },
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

    def _get_default_network_summary(self) -> Dict:
        """🆕 获取默认网络摘要"""
        return {
            'network_size': len(self.user_responses['concept_descriptions']),
            'network_density': 0.3,
            'total_connections': len(self.user_responses['concept_descriptions']) * 2,
            'predominant_cognitive_patterns': ['balanced_learning'],
            'network_maturity': 'developing',
            'parameter_trend': {'focus_strength': 'stable', 'exploration_tendency': 'stable'}
        }

    def _get_default_parameters(self) -> Dict:
        """🆕 获取默认参数"""
        return {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }

    def _get_fallback_report(self) -> Dict:
        """🆕 获取回退报告"""
        return {
            'learning_style': {
                'style': 'balanced',
                'style_description': '平衡型学习者',
                'parameters': self._get_default_parameters(),
                'confidence': 0.5,
                'network_based': False
            },
            'concept_understanding': self._get_empty_understanding_report(),
            'recommendations': {
                'focus_areas': ['需要更多数据'],
                'leverage_strengths': ['系统分析中'],
                'learning_strategies': ['建议提供更多概念描述以获得精准分析'],
                'style_specific_advice': []
            },
            'error': True,
            'error_message': '报告生成过程中出现错误'
        }

    def _analyze_learning_style_enhanced(self, final_parameters: Dict, network_summary: Dict) -> Dict:
        """🆕 基于最终参数和网络分析学习风格"""
        focus_strength = final_parameters.get('focus_strength', 0.5)
        exploration_tendency = final_parameters.get('exploration_tendency', 0.5)
        cross_domain_facility = final_parameters.get('cross_domain_facility', 0.5)

        # 🆕 基于网络特征调整风格判断
        network_density = network_summary.get('network_density', 0.5)
        cross_domain_ratio = getattr(self.user_network_analyzer, 'network_features', {}).get('cross_domain_ratio', 0.5)

        # 确定学习风格类型
        if focus_strength > 0.7 and exploration_tendency < 0.4:
            style = 'deep_focus'
            style_description = '深度聚焦型学习者'
        elif exploration_tendency > 0.7 and focus_strength < 0.4:
            style = 'broad_explorer'
            style_description = '广度探索型学习者'
        elif cross_domain_facility > 0.7 and cross_domain_ratio > 0.4:
            style = 'cross_domain_integrator'
            style_description = '跨领域整合型学习者'
        elif network_density > 0.6:
            style = 'structured_thinker'
            style_description = '结构化思考者'
        else:
            style = 'balanced_learner'
            style_description = '平衡型学习者'

        return {
            'style': style,
            'style_description': style_description,
            'parameters': final_parameters,
            'confidence': 0.85,
            'network_based': True
        }

    def _get_understanding_report_enhanced(self) -> Dict:
        """🆕 获取理解报告 - 修复空建议问题"""
        concept_quality = self.user_network_analyzer.concept_understanding_quality

        if not concept_quality:
            return self._get_empty_understanding_report()

        # 🆕 修复：确保有概念数据
        quality_levels = {'excellent': 0, 'good': 0, 'fair': 0, 'basic': 0, 'poor': 0}
        for quality_data in concept_quality.values():
            level = quality_data.get('quality_level', 'poor')
            quality_levels[level] += 1

        # 🆕 修复：确保强项和弱项概念不为空
        strong_concepts = []
        weak_concepts = []
        for concept, quality_data in concept_quality.items():
            level = quality_data.get('quality_level', 'poor')
            score = quality_data.get('overall_quality', 0)

            if level in ['excellent', 'good'] or score > 0.7:
                strong_concepts.append(concept)
            elif level in ['basic', 'poor'] or score < 0.5:
                weak_concepts.append(concept)

        # 🆕 如果强项为空，选择质量最高的概念
        if not strong_concepts:
            sorted_concepts = sorted(concept_quality.items(),
                                     key=lambda x: x[1].get('overall_quality', 0),
                                     reverse=True)
            strong_concepts = [concept for concept, _ in sorted_concepts[:2]]

        # 🆕 如果弱项为空，选择质量最低的概念
        if not weak_concepts:
            sorted_concepts = sorted(concept_quality.items(),
                                     key=lambda x: x[1].get('overall_quality', 0))
            weak_concepts = [concept for concept, _ in sorted_concepts[:2]]

        return {
            'concept_scores': concept_quality,
            'quality_distribution': quality_levels,
            'strong_areas': strong_concepts[:3],  # 限制数量
            'weak_areas': weak_concepts[:3],  # 限制数量
            'overall_understanding': self.analysis_statistics['average_understanding_quality'],
            'knowledge_structure': {
                'structure_type': self._classify_knowledge_structure(),
                'connectivity': getattr(self.user_network_analyzer, 'network_features', {}).get('density', 0)
            }
        }

    def _get_empty_understanding_report(self) -> Dict:
        """🆕 获取空理解报告的回退方法"""
        return {
            'concept_scores': {},
            'quality_distribution': {'excellent': 0, 'good': 0, 'fair': 0, 'basic': 0, 'poor': 0},
            'strong_areas': ['当前分析数据不足'],
            'weak_areas': ['需要更多概念描述'],
            'overall_understanding': 0.5,
            'knowledge_structure': {
                'structure_type': 'developing',
                'connectivity': 0.1
            }
        }

    def _classify_knowledge_structure(self) -> str:
        """🆕 分类知识结构类型"""
        network_features = getattr(self.user_network_analyzer, 'network_features', {})
        density = network_features.get('density', 0)
        cross_domain_ratio = network_features.get('cross_domain_ratio', 0)

        if density > 0.6 and cross_domain_ratio < 0.3:
            return 'deep_specialized'
        elif density < 0.4 and cross_domain_ratio > 0.5:
            return 'broad_integrated'
        elif density > 0.5 and cross_domain_ratio > 0.4:
            return 'structured_integrative'
        else:
            return 'developing'

    def _generate_recommendations_enhanced(self, understanding_report: Dict,
                                         learning_style: Dict, network_summary: Dict) -> Dict:
        """🆕 生成学习推荐 - 增强版"""
        strong_areas = understanding_report.get('strong_areas', [])
        weak_areas = understanding_report.get('weak_areas', [])
        overall_understanding = understanding_report.get('overall_understanding', 0.5)

        recommendations = {
            'focus_areas': weak_areas[:3],
            'leverage_strengths': strong_areas[:2],
            'learning_strategies': [],
            'next_steps': [],
            'style_specific_advice': []
        }

        # 🆕 基于理解水平推荐策略
        if overall_understanding < 0.4:
            recommendations['learning_strategies'].extend([
                '建议从基础概念开始系统学习，建立扎实基础',
                '多进行实际应用练习，强化概念理解',
                '建立概念间的联系网络，促进知识整合'
            ])
        elif overall_understanding < 0.7:
            recommendations['learning_strategies'].extend([
                '深化核心概念理解，探索深层次联系',
                '主动寻找概念间的跨领域连接',
                '尝试解决复杂问题，应用所学知识'
            ])
        else:
            recommendations['learning_strategies'].extend([
                '挑战高级概念和应用，拓展知识边界',
                '进行知识整合和创新，建立个人理解',
                '指导他人学习，巩固和深化理解'
            ])

        # 🆕 基于学习风格的建议
        style = learning_style.get('style')
        if style == 'deep_focus':
            recommendations['style_specific_advice'].append('利用您的深度思考能力探索复杂问题的本质')
        elif style == 'broad_explorer':
            recommendations['style_specific_advice'].append('尝试建立更系统的知识框架，连接分散的概念')
        elif style == 'cross_domain_integrator':
            recommendations['style_specific_advice'].append('继续发挥跨领域思维优势，寻找创新连接')
        elif style == 'structured_thinker':
            recommendations['style_specific_advice'].append('利用结构化思维优势，优化知识组织')

        # 🆕 基于网络特征的建议
        predominant_patterns = network_summary.get('predominant_cognitive_patterns', [])
        if 'broad_exploration' in predominant_patterns:
            recommendations['style_specific_advice'].append('您的广泛探索模式适合多领域学习')
        if 'deep_focus' in predominant_patterns:
            recommendations['style_specific_advice'].append('您的深度聚焦模式适合专精学习')

        return recommendations

    def _generate_learning_path_enhanced(self) -> Dict:
        """🆕 生成学习路径 - 增强版"""
        # 使用概念映射器生成学习路径
        if hasattr(self.concept_mapper, 'suggest_learning_path'):
            extracted_concepts = []
            for concept in self.user_responses['concept_descriptions'].keys():
                # 为每个分析过的概念添加默认相似度
                extracted_concepts.append((concept, 0.8))

            learning_path = self.concept_mapper.suggest_learning_path(extracted_concepts)
            return learning_path
        else:
            # 回退到基于理解质量的路径
            return self._generate_learning_path_fallback()

    def _generate_learning_path_fallback(self) -> Dict:
        """🆕 生成学习路径 - 回退方法"""
        weak_areas = []
        for concept, quality_data in self.user_network_analyzer.concept_understanding_quality.items():
            if quality_data.get('overall_quality', 0) < 0.6:
                weak_areas.append(concept)

        return {
            'main_domain': 'cs',  # 默认计算机科学
            'recommended_concepts': weak_areas[:8] + ['机器学习', '算法', '数据结构'],
            'prerequisite_concepts': ['编程基础', '数学基础'],
            'cross_domain_links': []
        }

    def _display_final_report_enhanced(self, report: Dict):
        """🆕 显示最终报告 - 增强版"""
        print("\n🎓 个性化学习分析报告")
        print("=" * 60)

        # 🆕 学习风格分析
        learning_style = report['learning_style']
        print(f"\n🧠 学习风格分析:")
        print(f"   类型: {learning_style['style_description']}")
        print(f"   置信度: {learning_style['confidence']:.2f}")

        # 🆕 参数对比
        print(f"\n📊 参数校准效果:")
        baseline_params = report['baseline_parameters']
        final_params = report['final_parameters']
        for param in baseline_params:
            baseline = baseline_params[param]
            final = final_params[param]
            change = final - baseline
            change_str = f"↑{change:+.3f}" if change > 0 else f"↓{change:.3f}" if change < 0 else "稳定"
            print(f"   {param}: {baseline:.3f} → {final:.3f} ({change_str})")

        # 🆕 理解质量分布
        understanding = report['concept_understanding']
        quality_dist = understanding['quality_distribution']
        print(f"\n📚 理解质量分布:")
        for level, count in quality_dist.items():
            if count > 0:
                print(f"   {level}: {count}个概念")

        # 🆕 网络分析
        network_analysis = report['network_analysis']
        print(f"\n🌐 认知网络分析:")
        print(f"   网络规模: {network_analysis['network_size']}个概念")
        print(f"   网络密度: {network_analysis['network_density']:.2f}")
        print(f"   主要模式: {', '.join(network_analysis.get('predominant_cognitive_patterns', []))}")

        # 🆕 学习建议
        recommendations = report['recommendations']
        print(f"\n🎯 学习建议:")
        print(f"   重点关注: {', '.join(recommendations['focus_areas'])}")
        print(f"   发挥优势: {', '.join(recommendations['leverage_strengths'])}")

        print(f"\n💡 学习策略:")
        for strategy in recommendations['learning_strategies'][:3]:
            print(f"   • {strategy}")

        if recommendations['style_specific_advice']:
            print(f"\n🌟 个性化建议:")
            for advice in recommendations['style_specific_advice']:
                print(f"   • {advice}")

        # 🆕 学习路径
        learning_path = report['learning_path']
        print(f"\n🛣️  推荐学习路径:")
        print(f"   主要领域: {self.concept_mapper._get_domain_name(learning_path['main_domain'])}")
        print(f"   推荐概念: {', '.join(learning_path['recommended_concepts'][:5])}...")
        if learning_path['prerequisite_concepts']:
            print(f"   先修概念: {', '.join(learning_path['prerequisite_concepts'])}")

    def _ask_single_choice_question(self, question: Dict) -> str:
        """询问单选题"""
        print(f"\n{question['question']}")

        # 显示选项
        for key, option in question['options'].items():
            print(f"  {key}) {option}")

        # 获取回答
        while True:
            try:
                answer = input("请选择答案 (输入选项字母): ").strip().upper()
                if answer in question['options']:
                    return answer
                else:
                    print("无效选项，请重新选择")
            except KeyboardInterrupt:
                print("\n\n问卷收集中断")
                raise
            except Exception as e:
                print(f"输入错误: {e}")

    def _ask_experience_level(self) -> str:
        """询问经验水平"""
        print("\n请选择您的经验水平:")
        print("1) 初学者")
        print("2) 中级")
        print("3) 高级")
        print("4) 专家")

        while True:
            choice = input("请选择 (1-4): ").strip()
            level_map = {'1': 'beginner', '2': 'intermediate', '3': 'advanced', '4': 'expert'}
            if choice in level_map:
                return level_map[choice]
            print("无效选择，请重新输入")

    def _get_category_name(self, category: str) -> str:
        """获取分类名称"""
        category_names = {
            'focus_questions': '专注力评估',
            'exploration_questions': '探索倾向评估',
            'memory_questions': '记忆方式评估',
            'abstraction_questions': '抽象思维评估',
            'cross_domain_questions': '跨领域能力评估'
        }
        return category_names.get(category, category)

    def quick_assessment(self, target_concepts: List[str] = None) -> Dict:
        """快速评估模式"""
        if target_concepts:
            self.current_concepts = target_concepts
        else:
            # 使用默认概念集
            self.current_concepts = ['机器学习', '算法', '神经网络', '数据结构']

        print(f"🚀 快速评估模式 - 评估 {len(self.current_concepts)} 个概念")

        # 🆕 快速建立基准参数（使用默认值）
        baseline = {
            'focus_strength': 0.5,
            'exploration_tendency': 0.5,
            'memory_persistence': 0.55,
            'abstraction_ability': 0.55,
            'cross_domain_facility': 0.5
        }
        self.residual_calibrator.set_baseline(baseline)

        self._conduct_dynamic_concept_assessment_enhanced()
        return self._generate_personalized_report_enhanced()


# 🆕 残差校准器实现（保持不变）
class ResidualCalibrator:
    """残差式参数校准器"""

    def __init__(self):
        self.baseline_parameters = None
        self.current_residuals = {
            'focus_strength': 0.0,
            'exploration_tendency': 0.0,
            'memory_persistence': 0.0,
            'abstraction_ability': 0.0,
            'cross_domain_facility': 0.0
        }
        self.concept_quality_scores = {}
        self.follow_up_insights = {}

        # 残差权重配置
        self.residual_weights = {
            'principle': {
                'focus_strength': 0.3,
                'abstraction_ability': 0.7,
                'cross_domain_facility': 0.5,
                'exploration_tendency': 0.2,
                'memory_persistence': 0.3
            },
            'technical': {
                'focus_strength': 0.6,
                'memory_persistence': 0.4,
                'exploration_tendency': 0.3,
                'abstraction_ability': 0.4,
                'cross_domain_facility': 0.3
            },
            'application': {
                'exploration_tendency': 0.6,
                'cross_domain_facility': 0.5,
                'focus_strength': 0.4,
                'memory_persistence': 0.5,
                'abstraction_ability': 0.4
            }
        }

        # 质量到残差的映射
        self.quality_to_residual = {
            'high': 0.08,
            'medium': 0.02,
            'low': -0.03,
            'very_low': -0.08
        }

    def set_baseline(self, baseline_params: Dict):
        """设置基准参数"""
        self.baseline_parameters = baseline_params.copy()
        for param in self.current_residuals:
            self.current_residuals[param] = 0.0

    def analyze_concept_description(self, concept: str, description: str,
                                  concept_type: str = 'technical') -> Dict:
        """分析概念描述并计算残差"""
        quality_score = self._calculate_description_quality(description)
        quality_level = self._map_quality_level(quality_score)
        residual = self._calculate_residual(quality_level, concept_type)

        self.concept_quality_scores[concept] = {
            'quality_score': quality_score,
            'quality_level': quality_level,
            'residual': residual,
            'concept_type': concept_type
        }

        for param, value in residual.items():
            self.current_residuals[param] += value

        return residual

    def analyze_follow_up_answer(self, concept: str, question_type: str,
                               answer: str) -> Dict:
        """分析追问回答并计算额外残差"""
        follow_up_quality = self._calculate_follow_up_quality(answer, question_type)
        bonus_residual = self._calculate_follow_up_bonus(follow_up_quality, question_type)

        self.follow_up_insights[f"{concept}_{question_type}"] = {
            'quality': follow_up_quality,
            'bonus_residual': bonus_residual
        }

        for param, value in bonus_residual.items():
            self.current_residuals[param] += value

        return bonus_residual

    def get_calibrated_parameters(self) -> Dict:
        """获取校准后的参数"""
        if self.baseline_parameters is None:
            raise ValueError("基准参数未设置")

        calibrated = {}
        for param, baseline_value in self.baseline_parameters.items():
            residual = self.current_residuals.get(param, 0)
            calibrated_value = baseline_value + residual
            calibrated[param] = max(0.1, min(0.9, calibrated_value))

        return calibrated

    def _calculate_description_quality(self, description: str) -> float:
        """计算描述质量分数"""
        if len(description) < 10:
            return 0.3

        length_score = min(1.0, len(description) / 100)
        keyword_indicators = ['是', '包括', '例如', '应用', '原理', '定义', '方法', '过程', '通过']
        found_keywords = sum(1 for indicator in keyword_indicators
                             if indicator in description)
        keyword_score = min(1.0, found_keywords / 3)

        has_definition = any(marker in description for marker in ['是', '指', '定义', '概念'])
        has_example = any(marker in description for marker in ['例如', '比如', '举例', '实际'])
        has_principle = any(marker in description for marker in ['原理', '机制', '通过', '基于'])

        structure_score = (has_definition + has_example + has_principle) / 3

        quality = 0.3 * length_score + 0.4 * keyword_score + 0.3 * structure_score
        return min(1.0, max(0.3, quality))

    def _map_quality_level(self, quality_score: float) -> str:
        """映射质量等级"""
        if quality_score >= 0.7:
            return 'high'
        elif quality_score >= 0.5:
            return 'medium'
        elif quality_score >= 0.3:
            return 'low'
        else:
            return 'very_low'

    def _calculate_residual(self, quality_level: str, concept_type: str) -> Dict:
        """基于质量和概念类型计算残差"""
        base_residual = self.quality_to_residual.get(quality_level, 0)
        type_weights = self.residual_weights.get(concept_type,
                                               self.residual_weights['technical'])

        residual = {}
        for param, weight in type_weights.items():
            residual[param] = base_residual * weight

        return residual

    def _calculate_follow_up_quality(self, answer: str, question_type: str) -> float:
        """计算追问回答质量"""
        if not answer or len(answer) < 8:
            return 0.4

        if question_type == 'definition_clarification':
            return 0.6 + min(0.3, len(answer) / 50)
        elif question_type == 'application_example':
            example_indicators = ['例如', '比如', '实际', '场景', '案例']
            if any(indicator in answer for indicator in example_indicators):
                return 0.7
            else:
                return 0.5
        else:
            return 0.6

    def _calculate_follow_up_bonus(self, quality: float, question_type: str) -> Dict:
        """计算追问奖励残差"""
        base_bonus = quality * 0.1

        if question_type == 'definition_clarification':
            return {'focus_strength': base_bonus * 0.7, 'abstraction_ability': base_bonus * 0.3}
        elif question_type == 'application_example':
            return {'exploration_tendency': base_bonus * 0.6, 'cross_domain_facility': base_bonus * 0.4}
        elif question_type == 'principle_understanding':
            return {'abstraction_ability': base_bonus * 0.8, 'focus_strength': base_bonus * 0.2}
        else:
            return {'exploration_tendency': base_bonus * 0.5, 'cross_domain_facility': base_bonus * 0.5}

    def get_calibration_report(self) -> Dict:
        """获取校准报告"""
        return {
            'baseline_parameters': self.baseline_parameters,
            'current_residuals': self.current_residuals.copy(),
            'calibrated_parameters': self.get_calibrated_parameters(),
            'concept_analyses': self.concept_quality_scores.copy(),
            'follow_up_insights': self.follow_up_insights.copy(),
            'total_concepts': len(self.concept_quality_scores),
            'calibration_strength': self._calculate_calibration_strength()
        }

    def _calculate_calibration_strength(self) -> float:
        """计算校准强度"""
        if not self.baseline_parameters:
            return 0.0

        total_change = 0
        calibrated_params = self.get_calibrated_parameters()
        for param, baseline in self.baseline_parameters.items():
            calibrated = calibrated_params[param]
            total_change += abs(calibrated - baseline)

        avg_change = total_change / len(self.baseline_parameters)
        return min(1.0, avg_change * 3)


# 测试函数
def test_enhanced_questionnaire():
    """测试增强版问卷系统"""
    try:
        print("🧪 测试增强版问卷系统...")

        questionnaire = EnhancedQuestionnaire()

        # 测试快速评估
        print("\n🚀 运行快速评估...")
        report = questionnaire.quick_assessment(['机器学习', '算法', '神经网络'])

        if report:
            print("\n✅ 问卷测试完成!")
            print(f"学习风格: {report['learning_style']['style_description']}")
            print(f"分析概念: {report['analyzed_concepts']}个")
            print(f"平均理解质量: {report['concept_understanding']['overall_understanding']:.2f}")
        else:
            print("❌ 问卷测试失败")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_enhanced_questionnaire()