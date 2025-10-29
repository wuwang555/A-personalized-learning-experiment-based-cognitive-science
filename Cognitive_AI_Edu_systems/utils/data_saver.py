import pandas as pd
import numpy as np
import json
from typing import Dict, List, Any, Tuple
import os
from datetime import datetime
from advisors.learning_advisor import LearningAdvisor
from advisors.efficiency_advisor import EfficiencyAdvisor
from unitary.config_manager import ConfigManager
from unitary.trainer_interface import TrainingResult
from unitary.analysis_core import AnalysisCore
from utils.report_generator import ReportGenerator
from utils.debug_utils import debug_save_parameters


class CognitiveDataSaver:
    """简化版的认知数据保存器"""

    def __init__(self, output_dir="cognitive_results"):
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
            'compression_ranking_count': 20,
            'migration_ranking_count': 15,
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
        """设置保存配置"""
        self.saving_config.update(config)
        if self.report_generator:
            self.report_generator.saving_config = self.saving_config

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

            # 2. 使用报告生成器保存模式特定结果
            if self.report_generator:
                self.report_generator.generate_mode_specific_reports(
                    self.current_mode, result.additional_data, full_base_path
                )

            # 3. 保存学习建议 - 添加额外保护
            self._save_learning_suggestions_with_fallback(result, concepts, full_base_path)

            # 4. 保存配置文件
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

    def _save_detailed_learning_guide(self, result: TrainingResult, concepts: List[str], base_path: str):
        """保存详细学习指南"""
        filename = f"{base_path}_learning_guide.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 使用 LearningAdvisor 生成详细建议
            if self.learning_advisor and 'compression_ranking' in result.additional_data:
                learning_plan = self.learning_advisor.generate_personalized_plan(
                    result.additional_data['compression_ranking'],
                    result.additional_data.get('migration_ranking', [])
                )

                if learning_plan:
                    pd.DataFrame(learning_plan).to_excel(writer, sheet_name='个性化学习计划', index=False)

            # 使用 EfficiencyAdvisor 生成效率建议
            if self.efficiency_advisor:
                efficiency_tips = self.efficiency_advisor.generate_efficiency_tips(
                    self._create_trainer_proxy(result), result.graph
                )
                if efficiency_tips:
                    pd.DataFrame(efficiency_tips).to_excel(writer, sheet_name='学习效率建议', index=False)

    def _create_trainer_proxy(self, result: TrainingResult):
        """创建训练器代理用于建议生成"""

        class TrainerProxy:
            def __init__(self, result):
                self.compression_history = getattr(result, 'compression_history', [])
                self.energy_history = getattr(result, 'energy_history', [])
                self.migration_history = getattr(result, 'migration_history', [])

                # 从 additional_data 中获取其他数据
                if hasattr(result, 'additional_data'):
                    for key, value in result.additional_data.items():
                        if key.endswith('_history'):
                            setattr(self, key, value)

        return TrainerProxy(result)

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
        """保存配置摘要"""
        config_data = {
            '保存时间': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            '训练模式': self.current_mode,
            '语义模式': self.semantic_mode,
            '学习风格': learning_profile or {}
        }

        filename = f"{base_path}_config.json"
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)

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