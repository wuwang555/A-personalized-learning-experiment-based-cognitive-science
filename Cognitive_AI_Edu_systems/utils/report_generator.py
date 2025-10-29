"""
统一报告生成器
从 data_saver.py 中提取的报告生成逻辑
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any
from datetime import datetime
from unitary.analysis_core import AnalysisCore


class ReportGenerator:
    """统一报告生成器"""

    def __init__(self, saving_config=None, learning_advisor=None, efficiency_advisor=None):
        self.saving_config = saving_config or {}
        self.learning_advisor = learning_advisor
        self.efficiency_advisor = efficiency_advisor

    def generate_comparison_report(self, all_results: dict, semantic_mode: str, save_results: bool = True):
        """生成模式对比分析报告"""
        return AnalysisCore.generate_comparison_report(all_results, semantic_mode, save_results)

    def generate_mode_specific_reports(self, mode: str, results: Dict, base_path: str):
        """生成模式特定报告"""
        try:
            if mode == "basic":
                self._generate_basic_report(results, base_path)
            elif mode == "ai":
                self._generate_ai_report(results, base_path)
            elif mode == "branch":
                self._generate_branch_report(results, base_path)
            elif mode == "hybrid":
                self._generate_hybrid_report(results, base_path)
        except Exception as e:
            print(f"❌ 生成{mode}模式报告时出错: {e}")
            # 创建空的Excel文件避免保存错误
            self._create_empty_report(mode, base_path, str(e))

    def _create_empty_report(self, mode: str, base_path: str, error_msg: str):
        """创建空的报告文件避免保存错误"""
        filename = f"{base_path}_{mode}_analysis.xlsx"
        try:
            empty_df = pd.DataFrame([{
                '提示': f'报告生成失败: {error_msg}',
                '建议': '请检查训练数据完整性'
            }])
            empty_df.to_excel(filename, index=False, sheet_name='错误信息')
            print(f"📝 已创建空报告文件: {filename}")
        except Exception as e:
            print(f"❌ 创建空报告文件失败: {e}")

    def _generate_basic_report(self, results: Dict, base_path: str):
        """生成基础模式报告"""
        filename = f"{base_path}_basic_analysis.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 压缩中心排名
            compression_data = []
            if 'compression_ranking' in results and results['compression_ranking']:
                for i, (concept, score, count, cohesion, diversity, type_diversity, strength) in enumerate(
                        results['compression_ranking']):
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
            else:
                # 确保至少有一个工作表
                pd.DataFrame([{'提示': '无压缩数据'}]).to_excel(writer, sheet_name='压缩中心排名', index=False)

            # 迁移模式排名
            migration_data = []
            if 'migration_ranking' in results and results['migration_ranking']:
                for i, (principle, score, freq, efficiency, domain_span, duration) in enumerate(
                        results['migration_ranking']):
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

    def _generate_ai_report(self, results: Dict, base_path: str):
        """生成AI模式报告"""
        filename = f"{base_path}_ai_optimization.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 确保至少有一个工作表
            has_data = False

            # 学习风格分析
            profile_data = []
            if 'learning_profile' in results and results['learning_profile']:
                for key, value in results['learning_profile'].items():
                    profile_data.append({
                        '学习特征': self._get_learning_trait_name(key),
                        '强度值': round(value, 3),
                        '描述': self._get_learning_trait_description(key, value)
                    })

            if profile_data:
                pd.DataFrame(profile_data).to_excel(writer, sheet_name='学习风格分析', index=False)
                has_data = True

            # 参数优化历史
            optimization_data = []
            if 'optimization_log' in results and results['optimization_log']:
                for log in results['optimization_log']:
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
                has_data = True

            # 如果没有数据，创建默认工作表
            if not has_data:
                pd.DataFrame([{'提示': 'AI模式数据正在处理中...'}]).to_excel(writer, sheet_name='AI优化报告', index=False)

    def _generate_branch_report(self, results: Dict, base_path: str):
        """生成分支模式报告"""
        filename = f"{base_path}_branch_exploration.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 确保至少有一个工作表
            has_data = False

            # 分支表现分析
            branch_data = []
            if 'branch_data' in results and 'branches' in results['branch_data']:
                for branch_id, branch_info in results['branch_data']['branches'].items():
                    branch_data.append({
                        '分支ID': branch_id,
                        '探索方向': branch_info.get('direction', 'unknown'),
                        '适应度得分': round(branch_info.get('fitness', 0), 3),
                        '创建迭代': branch_info.get('creation_iteration', 0),
                        '当前状态': branch_info.get('status', 'unknown')
                    })

            if branch_data:
                pd.DataFrame(branch_data).to_excel(writer, sheet_name='分支表现分析', index=False)
                has_data = True

            # 如果没有数据，创建默认工作表
            if not has_data:
                pd.DataFrame([{'提示': '分支探索数据正在处理中...'}]).to_excel(writer, sheet_name='分支探索报告', index=False)

    def _generate_hybrid_report(self, results: Dict, base_path: str):
        """生成混合模式报告"""
        filename = f"{base_path}_hybrid_analysis.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # 确保至少有一个工作表
            has_data = False

            # 模式切换分析
            switch_data = []
            if 'hybrid_data' in results and 'mode_switch_log' in results['hybrid_data']:
                for switch in results['hybrid_data']['mode_switch_log']:
                    switch_data.append({
                        '切换迭代': switch.get('iteration', 0),
                        '从模式': switch.get('from_mode', '').upper(),
                        '到模式': switch.get('to_mode', '').upper(),
                        '切换原因': switch.get('reason', ''),
                        '当前能耗': round(switch.get('energy', 0), 3)
                    })

            if switch_data:
                pd.DataFrame(switch_data).to_excel(writer, sheet_name='模式切换记录', index=False)
                has_data = True

            # 如果没有数据，创建默认工作表
            if not has_data:
                pd.DataFrame([{'提示': '混合模式数据正在处理中...'}]).to_excel(writer, sheet_name='混合模式报告', index=False)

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