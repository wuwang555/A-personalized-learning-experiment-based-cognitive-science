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
from utils.debug_utils import debug_save_parameters
class CognitiveDataSaver:
    """增强的认知数据保存器 - 支持多模式多语义保存"""

    def __init__(self, output_dir="cognitive_results"):
        self.base_output_dir = output_dir  # 改为 base_output_dir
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

        # 新增：Advisor 实例
        self.learning_advisor = None
        self.efficiency_advisor = None

    def _setup_output_directory(self):
        """设置基于模式和语义的输出目录"""
        # 创建模式特定的子目录
        mode_dir = f"{self.semantic_mode}_{self.current_mode}".lower()
        self.output_dir = os.path.join(self.base_output_dir, mode_dir)
        os.makedirs(self.output_dir, exist_ok=True)

        # 同时创建时间戳子目录用于版本管理
        timestamp_dir = os.path.join(self.output_dir, self.timestamp)
        os.makedirs(timestamp_dir, exist_ok=True)

        return timestamp_dir

    def set_advisors(self, learning_advisor, efficiency_advisor):
        """设置 Advisor 实例"""
        self.learning_advisor = learning_advisor
        self.efficiency_advisor = efficiency_advisor
        print("✅ Advisor 实例已设置")

    def set_saving_config(self, config: dict):
        """设置保存配置"""
        self.saving_config.update(config)

    def set_learning_templates(self, templates: dict):
        """设置学习模板"""
        self.learning_templates = templates

    def calculate_study_time(self, iterations: int, concept_rank: int, total_concepts: int) -> Dict[str, Any]:
        """计算学习时间 - 基于迭代次数映射"""
        time_config = self.saving_config.get('time_mapping', {})
        iterations_per_minute = time_config.get('iterations_per_minute', 50)
        base_time = time_config.get('base_study_time', 120)
        max_time = time_config.get('max_study_time', 300)
        session_length = time_config.get('session_length', 25)

        # 基于迭代次数计算总学习时间
        total_minutes = min(max_time, base_time + (iterations / iterations_per_minute))

        # 基于概念排名分配时间
        if concept_rank == 0:
            time_percentage = 0.25  # 第一个概念占25%时间
        elif concept_rank < 3:
            time_percentage = 0.15  # 前三个各占15%
        elif concept_rank < 6:
            time_percentage = 0.08  # 4-6名各占8%
        else:
            time_percentage = 0.04  # 其余各占4%

        concept_minutes = total_minutes * time_percentage
        sessions = max(1, round(concept_minutes / session_length))

        return {
            'total_study_minutes': round(total_minutes),
            'concept_study_minutes': round(concept_minutes),
            'recommended_sessions': sessions,
            'session_length': session_length,
            'total_study_hours': round(total_minutes / 60, 1)
        }

    def set_mode_info(self, training_mode: str, semantic_mode: str):
        """设置训练模式和语义模式"""
        self.current_mode = training_mode
        self.semantic_mode = semantic_mode

    # 修改 save_comprehensive_results 方法
    @debug_save_parameters
    def save_comprehensive_results(self, trainer, graph, concept_list,
                                   compression_ranking, migration_ranking,
                                   learning_profile=None, **kwargs):
        """保存综合结果 - 增强错误处理版本"""

        # 设置输出目录
        timestamp_dir = self._setup_output_directory()

        # 处理 trainer 为 None 的情况
        if trainer is None:
            class TrainerProxy:
                def __init__(self, graph, kwargs):
                    self.compression_history = getattr(graph, 'compression_history',
                                                       kwargs.get('compression_history', []))
                    self.energy_history = getattr(graph, 'energy_history', kwargs.get('energy_history', []))
                    self.migration_history = getattr(graph, 'migration_history', kwargs.get('migration_history', []))
                    self.branch_optimizer = getattr(graph, 'branch_optimizer', None)
                    self.branch_switch_log = getattr(graph, 'branch_switch_log', kwargs.get('branch_switch_log', []))

            trainer = TrainerProxy(graph, kwargs)

        # 使用新的目录结构
        mode_prefix = f"{self.semantic_mode}_{self.current_mode}"
        base_filename = f"{mode_prefix}_analysis_{self.timestamp}"
        full_base_path = os.path.join(timestamp_dir, base_filename)

        print(f"💾 保存 {self.semantic_mode}语义-{self.current_mode}模式 分析结果...")
        print(f"📁 保存路径: {timestamp_dir}")

        try:
            # 1. 保存基础数据表 - 使用新的路径
            self._save_basic_data(trainer, graph, concept_list, full_base_path)

            # 2. 模式特定的保存
            if self.current_mode == "basic":
                self._save_basic_mode_results(trainer, compression_ranking, migration_ranking, full_base_path)
            elif self.current_mode == "ai":
                self._save_ai_mode_results(trainer, kwargs.get('optimization_log'),
                                           kwargs.get('learning_profile'), full_base_path)
            elif self.current_mode == "branch":
                self._save_branch_mode_results(trainer, kwargs.get('branch_data'), full_base_path)
            elif self.current_mode == "hybrid":
                self._save_hybrid_mode_results(trainer, kwargs.get('hybrid_data'), full_base_path)

            # 3. 保存学习建议（所有模式都需要）
            self._save_detailed_learning_suggestions(
                trainer, graph, compression_ranking, migration_ranking, full_base_path
            )

            # 4. 保存配置文件
            self._save_config_summary(kwargs.get('learning_profile'), full_base_path)

            print(f"✅ {self.current_mode.upper()}模式数据已保存到: {self.output_dir}")
            print(f"📁 文件位置: {timestamp_dir}")

        except Exception as e:
            print(f"❌ 保存过程中出现错误: {e}")
            # 尝试保存错误信息
            self._save_error_info(e, full_base_path)

    def save_from_training_result(self, result: TrainingResult, concepts: List[str], config_manager: ConfigManager):
        """从TrainingResult对象保存结果 - 增强数据提供"""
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

        # 创建一个更完整的 trainer 代理
        class TrainerProxy:
            def __init__(self, result):
                # 基础历史数据
                self.compression_history = getattr(result, 'compression_history', [])
                self.energy_history = getattr(result, 'energy_history', [])
                self.migration_history = getattr(result, 'migration_history', [])

                # 从 additional_data 中获取其他数据
                if hasattr(result, 'additional_data'):
                    for key, value in result.additional_data.items():
                        if key.endswith('_history'):
                            setattr(self, key, value)
                        elif key == 'branch_optimizer':
                            self.branch_optimizer = value
                        elif key == 'branch_switch_log':
                            self.branch_switch_log = value
                        elif key == 'mode_switch_log':
                            self.mode_switch_log = value

        mock_trainer = TrainerProxy(result)

        # 构建保存参数
        save_args = {
            'trainer': mock_trainer,
            'graph': result.graph,
            'concept_list': concepts,
            'compression_ranking': result.additional_data.get('compression_ranking', []),
            'migration_ranking': result.additional_data.get('migration_ranking', []),
            'learning_profile': result.additional_data.get('learning_profile'),
        }

        # 添加其他额外数据到 kwargs
        for key, value in result.additional_data.items():
            if key not in save_args:
                save_args[key] = value

        # 调用保存方法
        self.save_comprehensive_results(**save_args)

    def _save_basic_data(self, trainer, graph, concept_list, base_path):
        """保存基础数据表 - 修复版本"""
        # 压缩事件表 - 从 result.additional_data 中获取压缩历史
        compression_data = []

        # 如果 trainer 为 None，尝试从其他地方获取压缩历史
        if trainer is None:
            # 从图属性中获取压缩历史（如果存在）
            if hasattr(graph, 'compression_history'):
                compression_history = graph.compression_history
            else:
                # 如果没有压缩历史数据，跳过保存
                print("⚠️  无法获取压缩历史数据，跳过压缩事件保存")
                compression_history = []
        else:
            compression_history = getattr(trainer, 'compression_history', [])

        for event in compression_history:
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
            filename = f"{base_path}_compression_events.xlsx"  # 直接使用 base_path
            df.to_excel(filename, index=False, sheet_name='压缩事件明细')

        # 能耗历史 - 同样修复
        energy_history = []
        if trainer is None:
            if hasattr(graph, 'energy_history'):
                energy_history = graph.energy_history
            else:
                print("⚠️  无法获取能耗历史数据，跳过能耗历史保存")
        else:
            energy_history = getattr(trainer, 'energy_history', [])

        if energy_history:
            energy_data = []
            for i, energy in enumerate(energy_history):
                if i % 100 == 0:  # 每100次迭代保存一次，减少数据量
                    energy_data.append({
                        '迭代次数': i,
                        '平均认知能耗': round(energy, 3),
                        '改善百分比': round((energy_history[0] - energy) / energy_history[0] * 100,
                                            1) if energy_history else 0
                    })

            df_energy = pd.DataFrame(energy_data)
            filename = f"{base_path}_energy_history.xlsx"  # 直接使用 base_path
            df_energy.to_excel(filename, index=False, sheet_name='能耗历史')

    def _save_basic_mode_results(self, trainer, compression_ranking, migration_ranking, base_path):
        """保存基础模式特定结果 - 修复版本"""
        filename = f"{base_path}_basic_analysis.xlsx"

        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                sheets_created = 0

                # 压缩中心排名
                compression_data = []
                if compression_ranking:
                    for i, (concept, score, count, cohesion, diversity, type_diversity, strength) in enumerate(
                            compression_ranking):
                        compression_data.append({
                            '排名': i + 1,
                            '核心概念': concept,
                            '综合得分': round(score, 1),
                            '压缩次数': count,
                            '内聚性': round(cohesion, 3),
                            '压缩强度': round(strength, 3),
                            '关联多样性': round(diversity, 2)
                        })

                if compression_data:
                    pd.DataFrame(compression_data).to_excel(writer, sheet_name='压缩中心排名', index=False)
                    sheets_created += 1

                # 迁移模式排名
                migration_data = []
                if migration_ranking:
                    for i, (principle, score, freq, efficiency, domain_span, duration) in enumerate(migration_ranking):
                        migration_data.append({
                            '排名': i + 1,
                            '原理节点': principle,
                            '综合得分': round(score, 1),
                            '出现频次': freq,
                            '迁移效率': round(efficiency, 3),
                            '领域跨度': round(domain_span, 1),
                            '持续时间': duration
                        })

                if migration_data:
                    pd.DataFrame(migration_data).to_excel(writer, sheet_name='迁移模式排名', index=False)
                    sheets_created += 1

                # 确保至少有一个工作表
                if sheets_created == 0:
                    empty_df = pd.DataFrame([{'提示': '无分析数据可用'}])
                    empty_df.to_excel(writer, sheet_name='数据摘要', index=False)

        except Exception as e:
            print(f"❌ 保存基础模式数据时出错: {e}")

    def _save_ai_mode_results(self, trainer, optimization_log, learning_profile, base_path):
        """保存AI模式特定结果 - 修复版本"""
        filename = f"{base_path}_ai_optimization.xlsx"

        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                sheets_created = 0

                # 学习风格分析
                profile_data = []
                if learning_profile:
                    for key, value in learning_profile.items():
                        profile_data.append({
                            '学习特征': self._get_learning_trait_name(key),
                            '强度值': round(value, 3),
                            '描述': self._get_learning_trait_description(key, value)
                        })

                if profile_data:
                    pd.DataFrame(profile_data).to_excel(writer, sheet_name='学习风格分析', index=False)
                    sheets_created += 1

                # 参数优化历史
                optimization_data = []
                if optimization_log:
                    for log in optimization_log:
                        iteration = log.get('iteration', 0)
                        old_params = log.get('old_parameters', {})
                        new_params = log.get('new_parameters', {})

                        for param in ['learning_rate', 'forgetting_rate', 'cognitive_temperature', 'exploration_ratio']:
                            if param in old_params and param in new_params:
                                old_val = old_params[param]
                                new_val = new_params[param]
                                change_pct = (new_val - old_val) / old_val * 100 if old_val != 0 else 0

                                optimization_data.append({
                                    '迭代节点': iteration,
                                    '参数名称': self._get_parameter_name(param),
                                    '调整前': round(old_val, 4),
                                    '调整后': round(new_val, 4),
                                    '变化幅度': f"{change_pct:+.1f}%",
                                    '调整原因': ', '.join(log.get('reasoning', ['系统自动优化']))
                                })

                if optimization_data:
                    pd.DataFrame(optimization_data).to_excel(writer, sheet_name='参数优化历史', index=False)
                    sheets_created += 1

                # 确保至少有一个工作表
                if sheets_created == 0:
                    empty_df = pd.DataFrame([{'提示': '无AI优化数据可用'}])
                    empty_df.to_excel(writer, sheet_name='AI优化摘要', index=False)

        except Exception as e:
            print(f"❌ 保存AI模式数据时出错: {e}")

    def _save_branch_mode_results(self, trainer, branch_data, base_path):
        """保存分支模式特定结果 - 修复版本"""
        if not hasattr(trainer, 'branch_optimizer'):
            print("⚠️  分支优化器不存在，跳过分支模式保存")
            return

        filename = f"{base_path}_branch_exploration.xlsx"
        branch_optimizer = trainer.branch_optimizer

        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                sheets_created = 0

                # 分支表现分析
                branch_data_list = []
                for branch_id, branch in branch_optimizer.branches.items():
                    fitness = branch.calculate_fitness(branch_optimizer.iteration_count)

                    branch_data_list.append({
                        '分支ID': branch_id,
                        '探索方向': branch.exploration_direction,
                        '适应度得分': round(fitness, 3),
                        '创建迭代': branch.creation_iteration,
                        '性能记录数': len(branch.performance_history),
                        '分支深度': branch.branch_depth,
                        '当前状态': '活跃' if branch_id == branch_optimizer.active_branch_id else '候选'
                    })

                if branch_data_list:
                    df_branch = pd.DataFrame(branch_data_list)
                    df_branch.to_excel(writer, sheet_name='分支表现分析', index=False)
                    sheets_created += 1
                    print(f"  ✅ 分支表现分析: {len(branch_data_list)} 条记录")

                # 分支切换记录
                switch_data = []
                if hasattr(trainer, 'branch_switch_log') and trainer.branch_switch_log:
                    for switch in trainer.branch_switch_log:
                        switch_data.append({
                            '切换迭代': switch.get('iteration', 0),
                            '从分支': switch.get('from_branch', ''),
                            '到分支': switch.get('to_branch', ''),
                            '切换原因': switch.get('reason', '')
                        })

                if switch_data:
                    df_switch = pd.DataFrame(switch_data)
                    df_switch.to_excel(writer, sheet_name='分支切换记录', index=False)
                    sheets_created += 1
                    print(f"  ✅ 分支切换记录: {len(switch_data)} 条记录")

                # 分支性能历史
                performance_data = []
                for branch_id, branch in branch_optimizer.branches.items():
                    for perf in branch.performance_history[:20]:  # 限制记录数量
                        performance_data.append({
                            '分支ID': branch_id,
                            '迭代次数': perf.get('iteration', 0),
                            '能量改善': round(perf.get('energy_improvement', 0), 3),
                            '迁移多样性': perf.get('migration_diversity', 0),
                            '稳定性': round(perf.get('stability', 0), 3),
                            '压缩次数': perf.get('compression_count', 0)
                        })

                if performance_data:
                    df_performance = pd.DataFrame(performance_data)
                    df_performance.to_excel(writer, sheet_name='分支性能历史', index=False)
                    sheets_created += 1
                    print(f"  ✅ 分支性能历史: {len(performance_data)} 条记录")

                # 确保至少有一个工作表
                if sheets_created == 0:
                    print("⚠️  没有分支数据可保存，创建空工作表")
                    empty_df = pd.DataFrame([{'提示': '无分支数据可用'}])
                    empty_df.to_excel(writer, sheet_name='分支数据摘要', index=False)

                print(f"  ✅ 分支模式数据保存完成，创建了 {sheets_created} 个工作表")

        except Exception as e:
            print(f"❌ 保存分支模式数据时出错: {e}")
            # 创建简单的备份保存
            self._save_branch_backup(branch_optimizer, filename)

    def _save_branch_backup(self, branch_optimizer, filename):
        """分支数据备份保存"""
        try:
            # 简化的保存，只保存基本信息
            backup_data = []
            for branch_id, branch in branch_optimizer.branches.items():
                backup_data.append({
                    '分支ID': branch_id,
                    '方向': branch.exploration_direction,
                    '状态': '活跃' if branch_id == branch_optimizer.active_branch_id else '候选',
                    '分支数': len(branch_optimizer.branches)
                })

            if backup_data:
                df = pd.DataFrame(backup_data)
                df.to_excel(filename.replace('.xlsx', '_backup.xlsx'), index=False)
                print(f"  ✅ 分支备份数据已保存")
        except Exception as e:
            print(f"❌ 分支备份保存失败: {e}")

    def _save_hybrid_mode_results(self, trainer, hybrid_data, base_path):
        """保存混合模式特定结果 - 修复版本"""
        filename = f"{base_path}_hybrid_analysis.xlsx"

        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                sheets_created = 0

                # 模式切换分析
                switch_data = []
                if hasattr(trainer, 'mode_switch_log') and trainer.mode_switch_log:
                    for switch in trainer.mode_switch_log:
                        switch_data.append({
                            '切换迭代': switch.get('iteration', 0),
                            '从模式': switch.get('from_mode', '').upper(),
                            '到模式': switch.get('to_mode', '').upper(),
                            '切换原因': switch.get('reason', ''),
                            '当前能耗': round(switch.get('energy', 0), 3)
                        })

                if switch_data:
                    pd.DataFrame(switch_data).to_excel(writer, sheet_name='模式切换记录', index=False)
                    sheets_created += 1

                # 各模式贡献分析
                contribution_data = []
                if hasattr(trainer, 'compression_history') and trainer.compression_history:
                    ai_compressions = [c for c in trainer.compression_history if c.get('active_mode') == 'ai']
                    branch_compressions = [c for c in trainer.compression_history if c.get('active_mode') == 'branch']

                    contribution_data = [{
                        '模式': 'AI优化',
                        '压缩事件数': len(ai_compressions),
                        '迁移事件数': len(
                            [m for m in getattr(trainer, 'migration_history', []) if m.get('active_mode') == 'ai'])
                    }, {
                        '模式': '分支探索',
                        '压缩事件数': len(branch_compressions),
                        '迁移事件数': len(
                            [m for m in getattr(trainer, 'migration_history', []) if m.get('active_mode') == 'branch'])
                    }]

                if contribution_data:
                    pd.DataFrame(contribution_data).to_excel(writer, sheet_name='模式贡献分析', index=False)
                    sheets_created += 1

                # 确保至少有一个工作表
                if sheets_created == 0:
                    empty_df = pd.DataFrame([{'提示': '无混合模式数据可用'}])
                    empty_df.to_excel(writer, sheet_name='混合模式摘要', index=False)

        except Exception as e:
            print(f"❌ 保存混合模式数据时出错: {e}")

    def _save_detailed_learning_suggestions(self, trainer, graph, compression_ranking, migration_ranking,
                                            base_path):
        """增强的学习建议生成 - 支持配置化详细程度"""
        level = self.saving_config.get('learning_suggestions_level', 'detailed')
        include_practice = self.saving_config.get('include_practice_exercises', True)
        include_time = self.saving_config.get('include_time_estimates', True)

        filename = f"{base_path}_learning_guide.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 1. 核心概念学习路径（根据详细程度调整）
            if level in ['detailed', 'comprehensive']:
                self._save_detailed_core_concepts(writer, trainer, graph, compression_ranking, include_time,
                                                  include_practice)

            # 2. 原理迁移应用指南
            if migration_ranking and level in ['detailed', 'comprehensive']:
                self._save_detailed_migration_guide(writer, migration_ranking, graph)

            # 3. 个性化学习计划
            if level in ['detailed', 'comprehensive']:
                self._save_comprehensive_learning_plan(writer, compression_ranking, migration_ranking, trainer)

            # 4. 学习效率建议
            self._save_efficiency_recommendations(writer, trainer, graph)

            # 5. 简练版总结（始终生成）
            self._save_brief_summary(writer, compression_ranking, migration_ranking, trainer)

    def _save_detailed_core_concepts(self, writer, trainer, graph, compression_ranking, include_time, include_practice):
        """保存详细的核心概念学习路径 - 使用 Advisor"""
        core_concepts_sheet = []

        if compression_ranking:
            ranking_count = self.saving_config.get('compression_ranking_count', 10)
            core_concepts = [(concept, rank) for rank, (concept, *_) in enumerate(compression_ranking[:ranking_count])]

            for concept, rank in core_concepts:
                # 计算学习时间
                time_info = {}
                if include_time:
                    time_info = self.calculate_study_time(
                        len(getattr(trainer, 'energy_history', [])),
                        rank,
                        len(core_concepts)
                    )

                # 获取强关联概念
                strong_connections = self._get_strong_connections(concept, graph,
                                                                  self.saving_config.get('strong_connections_count', 5))

                # 使用 LearningAdvisor 生成建议
                practice_suggestions = ""
                if include_practice and self.learning_advisor:
                    practice_suggestions = self.learning_advisor.generate_detailed_practice_suggestions(concept)

                learning_strategy = ""
                if self.learning_advisor:
                    learning_strategy = self.learning_advisor.generate_enhanced_learning_strategy(
                        concept, rank, len(core_concepts)
                    )

                expected_mastery = ""
                if self.learning_advisor:
                    expected_mastery = self.learning_advisor.generate_expected_mastery_level(rank)

                concept_data = {
                    '学习阶段': f'阶段{rank + 1}',
                    '核心概念': concept,
                    '学习优先级': '极高' if rank < 2 else '高' if rank < 5 else '中',
                    '建议学习时长': f"{time_info.get('concept_study_minutes', 15)}分钟" if time_info else "15分钟",
                    '推荐学习次数': f"{time_info.get('recommended_sessions', 1)}次" if time_info else "1次",
                    '强关联概念': "、".join([conn[0] for conn in strong_connections]),
                    '关联强度': "、".join([f"{conn[1]:.2f}" for conn in strong_connections]),
                    '学习策略': learning_strategy,
                    '练习建议': practice_suggestions,
                    '预期掌握程度': expected_mastery
                }

                core_concepts_sheet.append(concept_data)

        if core_concepts_sheet:
            pd.DataFrame(core_concepts_sheet).to_excel(writer, sheet_name='核心概念详细学习路径', index=False)

    def _save_comprehensive_learning_plan(self, writer, compression_ranking, migration_ranking, trainer):
        """保存综合学习计划 - 使用 Advisor"""
        learning_plan = []
        total_weeks = self.saving_config.get('learning_plan_weeks', 6)

        # 第一阶段：基础概念建立（1-2周）
        if compression_ranking:
            phase1_concepts = [concept for concept, _, _, _, _, _, _ in compression_ranking[:3]]

            # 使用 LearningAdvisor 生成任务和资源
            tasks = ""
            resources = ""
            if self.learning_advisor:
                tasks = self.learning_advisor.generate_phase_tasks(phase1_concepts, 'foundation')
                resources = self.learning_advisor.generate_learning_resources(phase1_concepts)

            learning_plan.append({
                '阶段': '第一阶段（1-2周）',
                '重点目标': '建立核心概念体系',
                '核心内容': f"深度学习: {', '.join(phase1_concepts)}",
                '具体任务': tasks,
                '时间分配': '每天45-60分钟，重点概念反复练习',
                '评估标准': '能够解释概念本质并给出3个应用实例',
                '学习资源': resources
            })

        # 第二阶段：原理迁移应用（2-3周）
        if migration_ranking:
            phase2_principles = [principle for principle, _, _, _, _, _ in migration_ranking[:2]]

            tasks = ""
            resources = ""
            if self.learning_advisor:
                tasks = self.learning_advisor.generate_phase_tasks(phase2_principles, 'application')
                resources = self.learning_advisor.generate_learning_resources(phase2_principles)

            learning_plan.append({
                '阶段': '第二阶段（2-3周）',
                '重点目标': '掌握核心原理的跨领域应用',
                '核心内容': f"重点原理: {', '.join(phase2_principles)}",
                '具体任务': tasks,
                '时间分配': '每天60-75分钟，注重项目实践',
                '评估标准': '能够在不同领域应用原理解决问题',
                '学习资源': resources
            })

        # 第三阶段：知识整合拓展（1-2周）
        if compression_ranking and len(compression_ranking) > 5:
            phase3_concepts = [concept for concept, _, _, _, _, _, _ in compression_ranking[3:8]]

            tasks = ""
            resources = ""
            if self.learning_advisor:
                tasks = self.learning_advisor.generate_phase_tasks(phase3_concepts, 'integration')
                resources = self.learning_advisor.generate_learning_resources(phase3_concepts)

            learning_plan.append({
                '阶段': '第三阶段（1-2周）',
                '重点目标': '知识整合和系统化',
                '核心内容': f"扩展概念: {', '.join(phase3_concepts[:5])}",
                '具体任务': tasks,
                '时间分配': '每天30-45分钟，注重知识梳理',
                '评估标准': '能够构建完整的知识网络图',
                '学习资源': resources
            })

        if learning_plan:
            pd.DataFrame(learning_plan).to_excel(writer, sheet_name='综合学习计划', index=False)

    def _save_detailed_migration_guide(self, writer, migration_ranking, graph):
        """保存详细的迁移指南 - 使用 Advisor"""
        if not migration_ranking:
            return

        migration_guide = []
        for i, (principle, score, freq, efficiency, domain_span, duration) in enumerate(migration_ranking[:8]):
            application_domains = self._get_application_domains(principle, graph)

            # 使用 LearningAdvisor 生成建议
            learning_tips = ""
            practice_suggestions = ""
            if self.learning_advisor:
                learning_tips = self.learning_advisor.generate_migration_learning_tips(principle, efficiency,
                                                                                       domain_span)
                practice_suggestions = self.learning_advisor.generate_detailed_practice_suggestions(principle)

            migration_guide.append({
                '原理名称': principle,
                '综合价值': round(score, 1),
                '应用频率': freq,
                '迁移效率': round(efficiency, 3),
                '领域跨度': f"{domain_span:.1f}个领域",
                '应用领域': "、".join(application_domains),
                '学习重点': learning_tips,
                '练习建议': practice_suggestions,
                '掌握难度': self._get_migration_difficulty(efficiency, domain_span),
                '应用价值': self._get_migration_application_value(principle, freq)
            })

        if migration_guide:
            pd.DataFrame(migration_guide).to_excel(writer, sheet_name='原理迁移详细指南', index=False)

    def _save_efficiency_recommendations(self, writer, trainer, graph):
        """保存效率建议 - 使用 Advisor"""
        efficiency_tips = []
        if self.efficiency_advisor:
            efficiency_tips = self.efficiency_advisor.generate_efficiency_tips(trainer, graph)

        if efficiency_tips:
            pd.DataFrame(efficiency_tips).to_excel(writer, sheet_name='学习效率建议', index=False)

    def _get_migration_difficulty(self, efficiency: float, domain_span: float) -> str:
        """获取迁移难度评估"""
        if efficiency > 0.7 and domain_span > 2.0:
            return "中等（高效且广泛适用）"
        elif efficiency > 0.7:
            return "简单（高效但适用范围集中）"
        elif domain_span > 2.0:
            return "中等（适用范围广但需练习）"
        else:
            return "较难（需要较多练习掌握）"

    def _get_migration_application_value(self, principle: str, frequency: int) -> str:
        """获取迁移应用价值"""
        high_value_principles = ['递归', '迭代', '优化', '抽象', '系统思维']

        if principle in high_value_principles:
            if frequency >= 5:
                return "极高（核心原理且频繁应用）"
            else:
                return "高（核心原理）"
        elif frequency >= 5:
            return "高（频繁应用）"
        else:
            return "中等（有应用价值）"

    def _save_brief_summary(self, writer, compression_ranking, migration_ranking, trainer):
        """保存简练版总结 - 使用 Advisor"""
        summary_data = []

        # 核心概念总结
        if compression_ranking:
            top_concepts = [concept for concept, _, _, _, _, _, _ in compression_ranking[:5]]
            summary_data.append({
                '类别': '核心概念',
                '重点内容': ', '.join(top_concepts),
                '学习建议': '按顺序深度学习，建立概念间的联系',
                '时间建议': '前2周重点学习，每天45-60分钟'
            })

        # 原理迁移总结
        if migration_ranking:
            top_principles = [principle for principle, _, _, _, _, _ in migration_ranking[:3]]
            summary_data.append({
                '类别': '关键原理',
                '重点内容': ', '.join(top_principles),
                '学习建议': '注重跨领域应用，通过项目实践掌握',
                '时间建议': '第3-4周重点学习，每天60分钟'
            })

        # 学习效率总结
        if hasattr(trainer, 'energy_history') and trainer.energy_history:
            improvement = (trainer.energy_history[0] - trainer.energy_history[-1]) / trainer.energy_history[0] * 100
            summary_data.append({
                '类别': '学习效率',
                '重点内容': f'认知效率提升{improvement:.1f}%',
                '学习建议': '继续保持当前学习节奏，适时调整方法',
                '时间建议': '定期复习，每周安排1-2次综合练习'
            })

        if summary_data:
            pd.DataFrame(summary_data).to_excel(writer, sheet_name='学习要点总结', index=False)

    def _get_strong_connections(self, concept: str, graph, top_n: int = 5) -> List[Tuple[str, float]]:
        """获取概念的强连接"""
        connections = []
        for neighbor in graph.neighbors(concept):
            if graph.has_edge(concept, neighbor):
                energy = graph[concept][neighbor]['weight']
                if energy < 1.5:  # 只考虑能耗较低的强连接
                    connections.append((neighbor, energy))

        connections.sort(key=lambda x: x[1])  # 按能耗排序
        return connections[:top_n]


    def _get_application_domains(self, principle: str, graph) -> List[str]:
        """获取原理的应用领域"""
        domains = set()
        for neighbor in graph.neighbors(principle):
            if graph.has_edge(principle, neighbor):
                domain = graph.nodes[neighbor].get('domain', 'other')
                if domain != 'principles':
                    domains.add(domain)

        domain_names = {
            'math': '数学', 'cs': '计算机科学', 'ai': '人工智能',
            'physics': '物理学', 'cognitive_science': '认知科学',
            'neuroscience': '神经科学', 'philosophy': '哲学',
            'economics': '经济学', 'principles': '原理'
        }

        return [domain_names.get(d, d) for d in list(domains)[:4]]

    def _get_practice_suggestions(self, principle: str, efficiency: float) -> str:
        """获取练习建议"""
        practice_map = {
            '递归': "从简单问题开始，逐步增加复杂度，如斐波那契数列→汉诺塔",
            '迭代': "设计渐进式练习，关注收敛性和效率",
            '优化': "结合实际案例，比较不同优化策略的效果",
            '抽象': "练习从具体实例中提取共性特征",
            '变换': "练习同一问题的不同表示和解决方法"
        }

        base_suggestion = practice_map.get(principle, "通过具体案例和应用场景来巩固理解")

        if efficiency > 0.6:
            return f"{base_suggestion}，可挑战复杂综合应用"
        else:
            return f"{base_suggestion}，建议从基础应用开始"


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

    def _get_learning_trait_name(self, key: str) -> str:
        """获取学习特征名称"""
        names = {
            'focus_strength': '专注力强度',
            'exploration_tendency': '探索倾向',
            'memory_persistence': '记忆持久性',
            'abstraction_ability': '抽象能力',
            'cross_domain_facility': '跨领域能力'
        }
        return names.get(key, key)

    def _get_learning_trait_description(self, key: str, value: float) -> str:
        """获取学习特征描述"""
        if key == 'focus_strength':
            return "高度专注" if value > 0.7 else "中等专注" if value > 0.4 else "容易分心"
        elif key == 'exploration_tendency':
            return "冒险探索" if value > 0.7 else "平衡探索" if value > 0.4 else "保守学习"
        elif key == 'memory_persistence':
            return "过目不忘" if value > 0.7 else "正常记忆" if value > 0.4 else "快速遗忘"
        elif key == 'abstraction_ability':
            return "抽象思维" if value > 0.7 else "具体思维" if value > 0.4 else "经验思维"
        elif key == 'cross_domain_facility':
            return "跨界整合" if value > 0.7 else "跨域应用" if value > 0.4 else "专业深入"
        return ""

    def _get_parameter_name(self, param: str) -> str:
        """获取参数名称"""
        names = {
            'learning_rate': '学习率',
            'forgetting_rate': '遗忘率',
            'cognitive_temperature': '认知温度',
            'exploration_ratio': '探索比例'
        }
        return names.get(param, param)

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
                # 获取所有时间戳目录并排序
                timestamp_dirs = []
                for item in os.listdir(full_mode_dir):
                    item_path = os.path.join(full_mode_dir, item)
                    if os.path.isdir(item_path) and len(item) == 15:  # 时间戳格式验证
                        timestamp_dirs.append((item, os.path.getctime(item_path)))

                # 按创建时间排序
                timestamp_dirs.sort(key=lambda x: x[1], reverse=True)

                # 删除旧目录
                for dir_name, _ in timestamp_dirs[keep_recent_count:]:
                    dir_path = os.path.join(full_mode_dir, dir_name)
                    import shutil
                    shutil.rmtree(dir_path)
                    print(f"🗑️  清理旧目录: {dir_path}")

#
# #未来的数据保存器
# class AIEnhancedDataSaver(CognitiveDataSaver):
#     """AI增强的数据保存器"""
#
#     def save_ai_enhanced_results(self, training_results, ai_analysis, ai_advice, student_profile):
#         """保存AI增强结果"""
#         base_filename = self._generate_ai_filename()
#
#         # 保存训练结果
#         super().save_comprehensive_results(
#             training_results['trainer'],
#             training_results['graph'],
#             training_results['concepts'],
#             training_results['compression_ranking'],
#             training_results['migration_ranking']
#         )
#
#         # 保存AI分析
#         self._save_ai_analysis(ai_analysis, base_filename)
#         self._save_ai_advice(ai_advice, base_filename)
#         self._save_student_profile(student_profile, base_filename)
#