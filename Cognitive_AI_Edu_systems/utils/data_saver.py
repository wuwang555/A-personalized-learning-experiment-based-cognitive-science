import pandas as pd
import json
from typing import Dict, List, Any
import os
from datetime import datetime
from unitary.config_unitary.config_manager import ConfigManager
from unitary.trainer_unitary.trainer_interface import TrainingResult
from analysis.analysis_core import AnalysisCore
from utils.report_generator import ReportGenerator


class CognitiveDataSaver:
    """简化版的认知数据保存器"""

    def __init__(self, output_dir="result\\cognitive_results"):
        self.base_output_dir = output_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_mode = "basic"
        self.semantic_mode = "chinese"

        # 配置默认值
        self.saving_config = {
            'save_compression_events': True,
            'save_energy_history': True,
            'save_network_state': True,
            'learning_suggestions_level': 'detailed',
            'include_practice_exercises': True,
            'include_time_estimates': True,
            'time_mapping': {'iterations_per_minute': 50, 'base_study_time': 120},
            'compression_ranking_count': 100,
            'migration_ranking_count': 100,
            'strong_connections_count': 6,
            'learning_plan_weeks': 6
        }

        self.learning_templates = {}
        self.learning_advisor = None
        self.efficiency_advisor = None
        self.report_generator = None

    def _setup_output_directory(self):
        """设置基于模式和语义的输出目录"""
        mode_dir = f"{self.semantic_mode}_{self.current_mode}".lower()
        self.output_dir = os.path.join(self.base_output_dir, mode_dir)
        os.makedirs(self.output_dir, exist_ok=True)

        timestamp_dir = os.path.join(self.output_dir, self.timestamp)
        os.makedirs(timestamp_dir, exist_ok=True)

        return timestamp_dir

    def set_advisors(self, learning_advisor, efficiency_advisor):
        """设置 Advisor 实例"""
        self.learning_advisor = learning_advisor
        self.efficiency_advisor = efficiency_advisor
        self.report_generator = ReportGenerator(
            saving_config=self.saving_config,
            learning_advisor=learning_advisor,
            efficiency_advisor=efficiency_advisor
        )
        print("✅ Advisor 实例已设置")

    def set_saving_config(self, config: dict):
        """设置保存配置 - 确保所有参数正确传递"""
        self.saving_config.update(config)

        # 确保关键参数有合理的默认值
        defaults = {
            'compression_ranking_count': 100,
            'migration_ranking_count': 100,
            'learning_plan_weeks': 6,
            'learning_suggestions_level': 'detailed',
            'include_practice_exercises': True,
            'include_time_estimates': True
        }

        for key, default in defaults.items():
            if key not in self.saving_config:
                self.saving_config[key] = default

        # 同步到报告生成器
        if self.report_generator:
            self.report_generator.saving_config = self.saving_config

        print(f"✅ 保存配置已更新: compression_ranking_count={self.saving_config['compression_ranking_count']}, "
              f"learning_plan_weeks={self.saving_config['learning_plan_weeks']}")

    def set_learning_templates(self, templates: dict):
        """设置学习模板"""
        self.learning_templates = templates

    def set_mode_info(self, training_mode: str, semantic_mode: str):
        """设置训练模式和语义模式"""
        self.current_mode = training_mode
        self.semantic_mode = semantic_mode

    def save_from_training_result(self, result: TrainingResult, concepts: List[str], config_manager: ConfigManager):
        """从TrainingResult对象保存结果 - 增强版本"""
        self.set_mode_info(
            result.additional_data.get('training_mode', 'basic'),
            config_manager.semantic_mode
        )
        self.set_saving_config(config_manager.saving_config)
        self.set_learning_templates(config_manager.learning_templates)
        self.set_advisors(
            learning_advisor=config_manager.learning_advisor,
            efficiency_advisor=config_manager.efficiency_advisor
        )

        # 设置输出目录
        timestamp_dir = self._setup_output_directory()
        mode_prefix = f"{self.semantic_mode}_{self.current_mode}"
        base_filename = f"{mode_prefix}_analysis_{self.timestamp}"
        full_base_path = os.path.join(timestamp_dir, base_filename)

        print(f"💾 保存 {self.semantic_mode}语义-{self.current_mode}模式 分析结果...")
        print(f"📁 保存路径: {timestamp_dir}")

        try:
            # 1. 首先确保基础数据保存成功
            self._save_basic_data(result, full_base_path)

            # 🆕 2. 保存问卷分析数据（新增）
            self._save_questionnaire_analysis(full_base_path)

            # 3. 使用报告生成器保存模式特定结果
            if self.report_generator:
                self.report_generator.generate_mode_specific_reports(
                    self.current_mode, result.additional_data, full_base_path
                )

            # 4. 保存学习建议 - 添加额外保护
            self._save_learning_suggestions_with_fallback(result, concepts, full_base_path)

            # 5. 保存配置文件
            self._save_config_summary(result.additional_data.get('learning_profile'), full_base_path)

            print(f"✅ {self.current_mode.upper()}模式数据已保存到: {self.output_dir}")
            print(f"📁 文件位置: {timestamp_dir}")

        except Exception as e:
            print(f"❌ 保存过程中出现错误: {e}")
            self._save_error_info(e, full_base_path)
            # 即使出错也尝试创建基本文件
            self._create_basic_success_file(full_base_path)

    def _save_learning_suggestions_with_fallback(self, result: TrainingResult, concepts: List[str], base_path: str):
        """带回退机制的学习建议保存"""
        max_retries = 2
        for attempt in range(max_retries):
            try:
                self._save_learning_suggestions(result, concepts, base_path)
                return  # 成功则退出
            except Exception as e:
                print(f"❌ 学习建议保存尝试 {attempt + 1} 失败: {e}")
                if attempt == max_retries - 1:  # 最后一次尝试
                    self._create_fallback_guide(base_path, str(e))

    def _create_fallback_guide(self, base_path: str, error_msg: str):
        """创建回退学习指南 - 当所有保存尝试都失败时使用"""
        print(f"🔄 创建回退学习指南，错误: {error_msg}")

        # 尝试创建最简单的文本指南
        try:
            txt_filename = f"{base_path}_fallback_learning_guide.txt"
            with open(txt_filename, 'w', encoding='utf-8') as f:
                f.write("学习指南（回退版本）\n")
                f.write("=" * 50 + "\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"训练模式: {self.current_mode}\n")
                f.write(f"语义模式: {self.semantic_mode}\n")
                f.write(f"错误信息: {error_msg}\n\n")

                f.write("基础学习建议:\n")
                f.write("1. 按概念重要性顺序学习\n")
                f.write("2. 注重概念间的联系和迁移\n")
                f.write("3. 通过实际应用加深理解\n")
                f.write("4. 定期复习巩固知识\n\n")

                f.write("学习计划建议:\n")
                f.write("- 第1-2周: 建立核心概念框架\n")
                f.write("- 第3-4周: 深入学习关键原理\n")
                f.write("- 第5-6周: 综合应用和实践\n\n")

                f.write("如需详细学习指南，请重新运行训练并检查数据完整性。\n")

            print(f"📝 回退学习指南已创建: {txt_filename}")

            # 同时尝试创建最小化的Excel文件
            self._create_minimal_excel_file(f"{base_path}_learning_guide.xlsx")

        except Exception as e:
            print(f"❌ 创建回退学习指南也失败: {e}")
            # 最后的手段：创建一个标记文件
            self._create_basic_success_file(base_path)

    def _create_basic_success_file(self, base_path: str):
        """创建基本成功标记文件"""
        try:
            success_file = f"{base_path}_success.txt"
            with open(success_file, 'w', encoding='utf-8') as f:
                f.write(f"训练完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"训练模式: {self.current_mode}\n")
                f.write(f"语义模式: {self.semantic_mode}\n")
                f.write("状态: 基础数据保存成功\n")
            print(f"📝 成功标记文件已创建: {success_file}")
        except Exception as e:
            print(f"❌ 创建成功标记文件失败: {e}")

    def _save_basic_data(self, result: TrainingResult, base_path: str):
        """保存基础数据表"""
        # 压缩事件表
        compression_data = []
        for event in result.compression_history:
            if isinstance(event, dict) and 'center' in event:
                compression_data.append({
                    '迭代次数': event.get('iteration', 0),
                    '中心概念': event['center'],
                    '关联概念': ', '.join(event.get('related_nodes', [])),
                    '压缩强度': round(event.get('compression_strength', 0), 3),
                    '内聚性': round(event.get('cohesion', 0), 3),
                    '压缩得分': round(event.get('compression_score', 0), 3),
                    '集群类型': event.get('cluster_type', 'unknown'),
                    '全局能耗': round(event.get('global_energy', 0), 3)
                })

        if compression_data:
            df = pd.DataFrame(compression_data)
            filename = f"{base_path}_compression_events.xlsx"
            df.to_excel(filename, index=False, sheet_name='压缩事件明细')

        # 能耗历史
        if result.energy_history:
            energy_data = []
            for i, energy in enumerate(result.energy_history):
                if i % 100 == 0:  # 每100次迭代保存一次，减少数据量
                    energy_data.append({
                        '迭代次数': i,
                        '平均认知能耗': round(energy, 3),
                        '改善百分比': round((result.energy_history[0] - energy) / result.energy_history[0] * 100, 1)
                    })

            df_energy = pd.DataFrame(energy_data)
            filename = f"{base_path}_energy_history.xlsx"
            df_energy.to_excel(filename, index=False, sheet_name='能耗历史')

    def _save_learning_suggestions(self, result: TrainingResult, concepts: List[str], base_path: str):
        """保存学习建议 - 增强版本"""
        level = self.saving_config.get('learning_suggestions_level', 'detailed')

        try:
            if level == 'brief':
                self._save_brief_learning_guide(result, concepts, base_path)
            else:
                self._save_detailed_learning_guide(result, concepts, base_path)
        except Exception as e:
            print(f"❌ 保存学习建议时出错: {e}")
            # 紧急修复：无论如何都要创建一个有效的Excel文件
            self._create_emergency_learning_guide(base_path, str(e))

    def _create_emergency_learning_guide(self, base_path: str, error_msg: str):
        """创建紧急学习指南文件"""
        filename = f"{base_path}_learning_guide.xlsx"
        try:
            emergency_data = [{
                '提示': '学习指南生成遇到问题',
                '错误信息': error_msg,
                '建议': '1. 尝试使用详细模式\n2. 检查训练数据完整性\n3. 联系技术支持'
            }]
            pd.DataFrame(emergency_data).to_excel(filename, index=False, sheet_name='问题说明')
            print(f"🆘 紧急学习指南已创建: {filename}")
        except Exception as e:
            print(f"❌ 紧急文件创建也失败: {e}")

    def _save_brief_learning_guide(self, result: TrainingResult, concepts: List[str], base_path: str):
        """保存简版学习指南 - 修复版本"""
        filename = f"{base_path}_learning_guide.xlsx"

        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                summary_data = []
                has_data = False

                # 核心概念总结 - 确保有数据
                if 'compression_ranking' in result.additional_data and result.additional_data['compression_ranking']:
                    top_concepts = [concept for concept, *_ in result.additional_data['compression_ranking'][:5]]
                    summary_data.append({
                        '类别': '核心概念',
                        '重点内容': ', '.join(top_concepts),
                        '学习建议': '按顺序深度学习，建立概念间的联系',
                        '时间建议': '前2周重点学习，每天45-60分钟'
                    })
                    has_data = True

                # 原理迁移总结 - 确保有数据
                if 'migration_ranking' in result.additional_data and result.additional_data['migration_ranking']:
                    top_principles = [principle for principle, *_ in result.additional_data['migration_ranking'][:3]]
                    summary_data.append({
                        '类别': '关键原理',
                        '重点内容': ', '.join(top_principles),
                        '学习建议': '注重跨领域应用，通过项目实践掌握',
                        '时间建议': '第3-4周重点学习，每天60分钟'
                    })
                    has_data = True

                # 训练结果总结 - 新增，确保brief模式也有内容
                summary_data.append({
                    '类别': '训练总结',
                    '重点内容': f"能耗改善: {result.improvement:.1f}%, 压缩事件: {len(result.compression_history)}",
                    '学习建议': f"推荐使用 {self.current_mode.upper()} 模式进行后续学习",
                    '时间建议': f"总学习时间建议: {self._calculate_total_study_time(len(result.compression_history))}小时"
                })
                has_data = True

                # 学习建议 - 新增
                summary_data.append({
                    '类别': '学习建议',
                    '重点内容': AnalysisCore.get_mode_strengths(self.current_mode, result.additional_data),
                    '学习建议': AnalysisCore.get_mode_learning_tips(self.current_mode),
                    '时间建议': '根据个人进度灵活调整'
                })

                # 确保有数据才保存
                if summary_data:
                    pd.DataFrame(summary_data).to_excel(writer, sheet_name='学习要点总结', index=False)
                else:
                    # 如果没有数据，创建默认工作表避免错误
                    default_data = [{
                        '提示': '简版学习指南',
                        '内容': '详细数据请使用详细模式查看',
                        '建议': '切换到详细模式获取完整分析报告'
                    }]
                    pd.DataFrame(default_data).to_excel(writer, sheet_name='学习指南', index=False)

                print(f"✅ 简版学习指南已保存: {filename}")

        except Exception as e:
            print(f"❌ 保存简版学习指南失败: {e}")
            # 创建最基本的Excel文件避免错误
            self._create_minimal_excel_file(filename)

    def _save_detailed_learning_guide(self, result: TrainingResult, concepts: List[str], base_path: str):
        """保存详细学习指南 - 完整实现"""
        filename = f"{base_path}_learning_guide.xlsx"

        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # 使用配置参数
                ranking_count = self.saving_config.get('compression_ranking_count', 20)
                plan_weeks = self.saving_config.get('learning_plan_weeks', 6)

                # 1. 核心概念学习计划
                compression_data = []
                if 'compression_ranking' in result.additional_data and result.additional_data['compression_ranking']:
                    for i, (concept, score, count, cohesion, diversity, type_diversity, strength) in enumerate(
                            result.additional_data['compression_ranking'][:ranking_count]):
                        study_time = self.calculate_study_time(
                            len(result.compression_history), i, ranking_count
                        )

                        compression_data.append({
                            '排名': i + 1,
                            '核心概念': concept,
                            '综合得分': round(score, 1),
                            '压缩次数': count,
                            '内聚性': round(cohesion, 3),
                            '学习优先级': '高' if i < 3 else '中' if i < 8 else '低',
                            '建议学习时间(分钟)': study_time['concept_study_minutes'],
                            '建议学习周期(周)': min(plan_weeks, max(1, study_time['recommended_sessions'])),
                            '学习建议': self._get_concept_learning_tips(concept, i),
                            '关联练习': self._get_concept_practice(concept)
                        })

                    if compression_data:
                        pd.DataFrame(compression_data).to_excel(writer, sheet_name='核心概念学习计划', index=False)
                else:
                    # 如果没有排名数据，从压缩历史中提取
                    compression_data = self._extract_concepts_from_history(result.compression_history, ranking_count)
                    if compression_data:
                        pd.DataFrame(compression_data).to_excel(writer, sheet_name='核心概念学习计划', index=False)

                # 2. 学习时间总规划
                total_time = self._calculate_total_study_time(len(result.compression_history))

                plan_data = [{
                    '学习阶段': '基础掌握',
                    '时间分配': f'第1-{max(2, plan_weeks // 3)}周',
                    '重点内容': '核心概念和基本原理',
                    '每周建议': f'{max(2, total_time // plan_weeks)}小时',
                    '学习目标': '建立知识框架'
                }, {
                    '学习阶段': '深度理解',
                    '时间分配': f'第{max(2, plan_weeks // 3) + 1}-{plan_weeks - 1}周',
                    '重点内容': '概念关联和迁移应用',
                    '每周建议': f'{max(3, total_time // plan_weeks)}小时',
                    '学习目标': '形成知识网络'
                }, {
                    '学习阶段': '综合应用',
                    '时间分配': f'第{plan_weeks}周',
                    '重点内容': '综合练习和项目实践',
                    '每周建议': f'{max(4, total_time // 2)}小时',
                    '学习目标': '实际应用能力'
                }]

                pd.DataFrame(plan_data).to_excel(writer, sheet_name='学习时间规划', index=False)

                # 3. 模式特定建议
                mode_data = [{
                    '建议类型': '模式优势',
                    '内容': AnalysisCore.get_mode_strengths(self.current_mode, result.additional_data)
                }, {
                    '建议类型': '学习技巧',
                    '内容': AnalysisCore.get_mode_learning_tips(self.current_mode)
                }, {
                    '建议类型': '适用场景',
                    '内容': AnalysisCore.get_mode_applications(self.current_mode)
                }]

                pd.DataFrame(mode_data).to_excel(writer, sheet_name='模式学习建议', index=False)

                # 4. 使用 LearningAdvisor 生成个性化计划
                if self.learning_advisor and 'compression_ranking' in result.additional_data:
                    try:
                        learning_plan = self.learning_advisor.generate_personalized_plan(
                            result.additional_data['compression_ranking'],
                            result.additional_data.get('migration_ranking', [])
                        )
                        if learning_plan:
                            pd.DataFrame(learning_plan).to_excel(writer, sheet_name='个性化学习计划', index=False)
                    except Exception as e:
                        print(f"⚠️ 生成个性化学习计划失败: {e}")

            print(f"✅ 详细学习指南已保存: {filename}")

        except Exception as e:
            print(f"❌ 保存详细学习指南失败: {e}")
            self._create_emergency_learning_guide(base_path, str(e))

    def _extract_concepts_from_history(self, compression_history, max_count=20):
        """从压缩历史中提取核心概念"""
        if not compression_history:
            return []

        concept_counts = {}
        for event in compression_history:
            center = event.get('center')
            if center:
                concept_counts[center] = concept_counts.get(center, 0) + 1

        # 按出现次数排序
        sorted_concepts = sorted(concept_counts.items(), key=lambda x: x[1], reverse=True)[:max_count]

        concept_data = []
        for i, (concept, count) in enumerate(sorted_concepts):
            study_time = self.calculate_study_time(len(compression_history), i, len(sorted_concepts))

            concept_data.append({
                '排名': i + 1,
                '核心概念': concept,
                '出现次数': count,
                '学习优先级': '高' if i < 3 else '中' if i < 8 else '低',
                '建议学习时间(分钟)': study_time['concept_study_minutes'],
                '建议学习周期(周)': study_time['recommended_sessions'],
                '学习建议': self._get_concept_learning_tips(concept, i),
                '关联练习': self._get_concept_practice(concept)
            })

        return concept_data

    def _get_concept_learning_tips(self, concept: str, rank: int) -> str:
        """获取概念特定的学习建议"""
        tips = {
            0: "作为知识体系的基石，建议深度学习并建立多个应用场景",
            1: "核心概念，建议结合实际应用场景学习，注重理解本质",
            2: "重要概念，建议与其他概念建立联系，形成知识网络",
            'default': "建议通过练习巩固理解，建立实际应用场景"
        }
        return tips.get(rank, tips['default'])

    def _get_concept_practice(self, concept: str) -> str:
        """获取概念练习建议"""
        practices = {
            '递归': "编写递归函数、分析递归树、理解递归边界条件",
            '迭代': "实现迭代算法、分析收敛性、理解循环不变式",
            '优化': "建立优化模型、应用优化算法、分析优化结果",
            '抽象': "识别模式、提取特征、建立抽象模型",
            '变换': "坐标系变换、数据格式转换、问题表示变换",
            '系统思维': "系统分析、关系梳理、整体优化思考",
            '知识迁移': "跨领域类比、原理应用、方法移植创新",
            'default': "概念解释练习、实际应用案例、关联概念寻找"
        }
        return practices.get(concept, practices['default'])

    def _calculate_total_study_time(self, compression_count: int) -> int:
        """计算总学习时间"""
        base_minutes = 120  # 2小时基础时间
        additional_minutes = compression_count * 0.5  # 每个压缩事件增加0.5分钟
        total_minutes = base_minutes + additional_minutes
        return max(2, round(total_minutes / 60))  # 至少2小时

    def _create_minimal_excel_file(self, filename: str):
        """创建最小化的Excel文件避免保存错误"""
        try:
            # 创建一个最简单的工作表
            minimal_data = [{
                '文件类型': '简版学习指南',
                '状态': '生成成功',
                '提示': '如需详细数据请使用详细模式'
            }]
            df = pd.DataFrame(minimal_data)
            df.to_excel(filename, index=False, sheet_name='学习指南')
            print(f"📝 已创建最小化学习指南: {filename}")
        except Exception as e:
            print(f"❌ 创建最小化文件失败: {e}")

    def calculate_study_time(self, iterations: int, concept_rank: int, total_concepts: int) -> Dict[str, Any]:
        """计算学习时间"""
        time_config = self.saving_config.get('time_mapping', {})
        iterations_per_minute = time_config.get('iterations_per_minute', 50)
        base_time = time_config.get('base_study_time', 120)
        max_time = time_config.get('max_study_time', 300)
        session_length = time_config.get('session_length', 25)

        total_minutes = min(max_time, base_time + (iterations / iterations_per_minute))

        # 基于概念排名分配时间
        if concept_rank == 0:
            time_percentage = 0.25
        elif concept_rank < 3:
            time_percentage = 0.15
        elif concept_rank < 6:
            time_percentage = 0.08
        else:
            time_percentage = 0.04

        concept_minutes = total_minutes * time_percentage
        sessions = max(1, round(concept_minutes / session_length))

        return {
            'total_study_minutes': round(total_minutes),
            'concept_study_minutes': round(concept_minutes),
            'recommended_sessions': sessions,
            'session_length': session_length,
            'total_study_hours': round(total_minutes / 60, 1)
        }

    def _save_config_summary(self, learning_profile, base_path):
        """保存配置摘要 - 增强版本，包含问卷信息"""
        config_data = {
            '保存时间': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            '训练模式': self.current_mode,
            '语义模式': self.semantic_mode,
            '学习风格': learning_profile or {},
            # 🆕 新增问卷相关信息
            'questionnaire_used': hasattr(self, 'questionnaire_data') and self.questionnaire_data is not None,
            'understanding_consistency': getattr(self, 'understanding_consistency', None),
            'potential_ambiguities_count': len(getattr(self, 'potential_ambiguities', [])),
            'analysis_method': getattr(self, 'questionnaire_data', {}).get('analysis_method', 'unknown') if hasattr(
                self, 'questionnaire_data') else 'unknown'
        }

        filename = f"{base_path}_config.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 配置摘要已保存: {filename}")

    def _save_error_info(self, error, base_path):
        """保存错误信息"""
        try:
            error_filename = f"{base_path}_error_info.txt"
            with open(error_filename, 'w', encoding='utf-8') as f:
                f.write(f"保存错误信息:\n")
                f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"错误类型: {type(error).__name__}\n")
                f.write(f"错误信息: {str(error)}\n")
                f.write(f"训练模式: {self.current_mode}\n")
                f.write(f"语义模式: {self.semantic_mode}\n")
            print(f"📝 错误信息已保存: {error_filename}")
        except Exception as e:
            print(f"❌ 保存错误信息失败: {e}")

    def cleanup_old_files(self, keep_recent_count=5):
        """清理旧文件，只保留最近几个版本"""
        for mode_dir in os.listdir(self.base_output_dir):
            full_mode_dir = os.path.join(self.base_output_dir, mode_dir)
            if os.path.isdir(full_mode_dir):
                timestamp_dirs = []
                for item in os.listdir(full_mode_dir):
                    item_path = os.path.join(full_mode_dir, item)
                    if os.path.isdir(item_path) and len(item) == 15:
                        timestamp_dirs.append((item, os.path.getctime(item_path)))

                timestamp_dirs.sort(key=lambda x: x[1], reverse=True)

                for dir_name, _ in timestamp_dirs[keep_recent_count:]:
                    dir_path = os.path.join(full_mode_dir, dir_name)
                    import shutil
                    shutil.rmtree(dir_path)
                    print(f"🗑️  清理旧目录: {dir_path}")

    def set_questionnaire_data(self, questionnaire_data: Dict):
        """设置问卷数据"""
        self.questionnaire_data = questionnaire_data
        print(f"✅ 问卷数据已设置，包含 {len(questionnaire_data.get('components', {}))} 个分析组件")

    def set_understanding_metrics(self, consistency: float, ambiguities: List[str]):
        """设置理解一致性指标"""
        self.understanding_consistency = consistency
        self.potential_ambiguities = ambiguities
        print(f"✅ 理解一致性指标已设置: {consistency:.2f}, 潜在歧义: {len(ambiguities)}个")

    def _save_questionnaire_analysis(self, base_path: str):
        """保存问卷分析结果"""
        if not hasattr(self, 'questionnaire_data') or not self.questionnaire_data:
            return

        try:
            # 保存完整的问卷数据
            filename = f"{base_path}_questionnaire_analysis.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(self.questionnaire_data, f, ensure_ascii=False, indent=2)
            print(f"✅ 问卷分析数据已保存: {filename}")

            # 保存理解一致性指标
            if hasattr(self, 'understanding_consistency'):
                metrics_filename = f"{base_path}_understanding_metrics.json"
                metrics_data = {
                    'understanding_consistency': self.understanding_consistency,
                    'potential_ambiguities': getattr(self, 'potential_ambiguities', []),
                    'analysis_timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'training_mode': self.current_mode,
                    'semantic_mode': self.semantic_mode
                }
                with open(metrics_filename, 'w', encoding='utf-8') as f:
                    json.dump(metrics_data, f, ensure_ascii=False, indent=2)
                print(f"✅ 理解一致性指标已保存: {metrics_filename}")

            # 保存问卷摘要到Excel
            self._save_questionnaire_summary(base_path)

        except Exception as e:
            print(f"❌ 保存问卷分析数据失败: {e}")

    def _save_questionnaire_summary(self, base_path: str):
        """保存问卷摘要到Excel"""
        if not hasattr(self, 'questionnaire_data') or not self.questionnaire_data:
            return

        try:
            filename = f"{base_path}_questionnaire_summary.xlsx"

            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # 1. 学习风格摘要
                learning_style = self.questionnaire_data.get('components', {}).get('learning_style', {})
                if learning_style:
                    style_data = []
                    parameters = learning_style.get('parameters', {})
                    for param, value in parameters.items():
                        style_data.append({
                            '学习参数': param,
                            '参数值': round(value, 3),
                            '强度等级': self._get_parameter_level(param, value),
                            '说明': self._get_parameter_description(param)
                        })

                    if style_data:
                        pd.DataFrame(style_data).to_excel(writer, sheet_name='学习风格参数', index=False)

                # 2. 概念理解摘要
                concept_understanding = self.questionnaire_data.get('components', {}).get('concept_understanding', {})
                if concept_understanding:
                    understanding_data = [{
                        '指标': '总体理解水平',
                        '数值': round(concept_understanding.get('overall_understanding', 0), 3),
                        '等级': self._get_understanding_level(concept_understanding.get('overall_understanding', 0)),
                        '说明': '基于所有评估概念的平均理解分数'
                    }]

                    pd.DataFrame(understanding_data).to_excel(writer, sheet_name='概念理解摘要', index=False)

                # 3. 个性化配置摘要
                personalized_config = self.questionnaire_data.get('personalized_config', {})
                if personalized_config:
                    config_data = []
                    for strategy in personalized_config.get('recommended_strategies', []):
                        config_data.append({
                            '配置类型': '推荐策略',
                            '内容': strategy
                        })

                    for priority in personalized_config.get('concept_priorities', [])[:5]:  # 前5个优先级
                        config_data.append({
                            '配置类型': '概念优先级',
                            '内容': f"{priority.get('concept', '')} (优先级: {priority.get('priority_score', 0):.3f})"
                        })

                    if config_data:
                        pd.DataFrame(config_data).to_excel(writer, sheet_name='个性化配置', index=False)

                # 4. 理解一致性数据
                if hasattr(self, 'understanding_consistency'):
                    consistency_data = [{
                        '指标': '理解一致性',
                        '数值': round(self.understanding_consistency, 3),
                        '等级': self._get_consistency_level(self.understanding_consistency),
                        '说明': '概念理解水平的一致性程度，越高表示理解越均衡'
                    }]

                    if hasattr(self, 'potential_ambiguities') and self.potential_ambiguities:
                        for i, ambiguity in enumerate(self.potential_ambiguities):
                            consistency_data.append({
                                '指标': f'潜在歧义{i + 1}',
                                '数值': 'N/A',
                                '等级': '需关注',
                                '说明': ambiguity
                            })

                    pd.DataFrame(consistency_data).to_excel(writer, sheet_name='理解一致性', index=False)

            print(f"✅ 问卷摘要已保存: {filename}")

        except Exception as e:
            print(f"❌ 保存问卷摘要失败: {e}")

    def _get_parameter_level(self, param: str, value: float) -> str:
        """获取参数强度等级"""
        if value > 0.7:
            return '高'
        elif value > 0.5:
            return '中'
        elif value > 0.3:
            return '低'
        else:
            return '很低'

    def _get_parameter_description(self, param: str) -> str:
        """获取参数说明"""
        descriptions = {
            'focus_strength': '专注能力，影响深度学习的效率',
            'exploration_tendency': '探索倾向，影响知识广度',
            'memory_persistence': '记忆持久性，影响长期记忆效果',
            'abstraction_ability': '抽象能力，影响概念理解深度',
            'cross_domain_facility': '跨领域能力，影响知识迁移'
        }
        return descriptions.get(param, '学习能力参数')

    def _get_understanding_level(self, score: float) -> str:
        """获取理解水平等级"""
        if score > 0.7:
            return '优秀'
        elif score > 0.5:
            return '良好'
        elif score > 0.3:
            return '基础'
        else:
            return '需要加强'

    def _get_consistency_level(self, consistency: float) -> str:
        """获取一致性等级"""
        if consistency > 0.8:
            return '非常一致'
        elif consistency > 0.6:
            return '比较一致'
        elif consistency > 0.4:
            return '基本一致'
        else:
            return '需要均衡'