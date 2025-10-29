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
        """生成分支模式报告 - 添加详细分析工作表"""
        filename = f"{base_path}_branch_exploration.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            has_data = False

            # 🆕 新增：压缩中心质量排名工作表
            if 'compression_ranking' in results and results['compression_ranking']:
                compression_data = []
                for i, (concept, score, count, cohesion, diversity, type_diversity, strength) in enumerate(
                        results['compression_ranking'][:15]):
                    compression_data.append({
                        '排名': i + 1,
                        '核心概念': concept,
                        '综合得分': round(score, 1),
                        '压缩次数': count,
                        '内聚性': round(cohesion, 3),
                        '关联多样性': round(diversity, 2),
                        '类型多样性': type_diversity,
                        '压缩强度': round(strength, 3),
                        '质量评估': self._get_compression_quality_assessment(cohesion, strength, count)
                    })

                if compression_data:
                    pd.DataFrame(compression_data).to_excel(writer, sheet_name='概念压缩中心质量排名', index=False)
                    has_data = True

            # 🆕 新增：原理迁移模式统计分析工作表
            if 'migration_ranking' in results and results['migration_ranking']:
                migration_data = []
                for i, (principle, score, freq, efficiency, domain_span, duration) in enumerate(
                        results['migration_ranking'][:10]):
                    migration_data.append({
                        '排名': i + 1,
                        '原理节点': principle,
                        '综合得分': round(score, 1),
                        '出现频次': freq,
                        '迁移效率': round(efficiency, 3),
                        '领域跨度': round(domain_span, 1),
                        '持续时间': duration,
                        '质量评估': self._get_migration_quality_assessment(freq, efficiency, domain_span)
                    })

                if migration_data:
                    pd.DataFrame(migration_data).to_excel(writer, sheet_name='原理迁移模式统计分析', index=False)
                    has_data = True

            # 原有的分支表现分析和切换记录代码保持不变
            # ... 原有的分支数据处理代码 ...

            # 最后的手段：如果没有数据，创建默认工作表
            if not has_data:
                pd.DataFrame([{'提示': '分支探索数据正在处理中...'}]).to_excel(writer, sheet_name='分支探索报告',
                                                                               index=False)

    def _generate_hybrid_report(self, results: Dict, base_path: str):
        """生成混合模式报告 - 修复版本"""
        filename = f"{base_path}_hybrid_analysis.xlsx"

        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            has_data = False

            # 修复1：从正确的位置提取混合模式数据
            switch_data = []

            # 尝试多种可能的数据位置
            possible_switch_keys = ['hybrid_data', 'switch_log', 'mode_switch_log']
            switch_source = None

            for key in possible_switch_keys:
                if key in results:
                    switch_source = results[key]
                    break

            if switch_source:
                # 处理模式切换日志
                if 'mode_switch_log' in switch_source:
                    switches = switch_source['mode_switch_log']
                elif isinstance(switch_source, list):
                    switches = switch_source
                else:
                    switches = []

                for switch in switches:
                    switch_data.append({
                        '切换迭代': switch.get('iteration', 0),
                        '从模式': switch.get('from_mode', '').upper(),
                        '到模式': switch.get('to_mode', '').upper(),
                        '切换原因': switch.get('reason', ''),
                        '当前能耗': round(switch.get('energy', 0), 3),
                        '停滞计数': switch.get('stagnation_count', 0)
                    })

                if switch_data:
                    pd.DataFrame(switch_data).to_excel(writer, sheet_name='模式切换记录', index=False)
                    has_data = True

            # 修复2：如果上面没找到数据，尝试直接从results的根级别查找
            if not switch_data and 'switch_log' in results:
                switches = results['switch_log']
                for switch in switches:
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

            # 🆕 新增：压缩中心质量排名工作表
            if 'compression_ranking' in results and results['compression_ranking']:
                compression_data = []
                for i, (concept, score, count, cohesion, diversity, type_diversity, strength) in enumerate(
                        results['compression_ranking'][:15]):  # 显示前15个
                    compression_data.append({
                        '排名': i + 1,
                        '核心概念': concept,
                        '综合得分': round(score, 1),
                        '压缩次数': count,
                        '内聚性': round(cohesion, 3),
                        '关联多样性': round(diversity, 2),
                        '类型多样性': type_diversity,
                        '压缩强度': round(strength, 3),
                        '质量评估': self._get_compression_quality_assessment(cohesion, strength, count)
                    })

                if compression_data:
                    pd.DataFrame(compression_data).to_excel(writer, sheet_name='概念压缩中心质量排名', index=False)
                    has_data = True

            # 🆕 新增：原理迁移模式统计分析工作表
            if 'migration_ranking' in results and results['migration_ranking']:
                migration_data = []
                for i, (principle, score, freq, efficiency, domain_span, duration) in enumerate(
                        results['migration_ranking'][:10]):  # 显示前10个
                    migration_data.append({
                        '排名': i + 1,
                        '原理节点': principle,
                        '综合得分': round(score, 1),
                        '出现频次': freq,
                        '迁移效率': round(efficiency, 3),
                        '领域跨度': round(domain_span, 1),
                        '持续时间': duration,
                        '质量评估': self._get_migration_quality_assessment(freq, efficiency, domain_span)
                    })

                if migration_data:
                    pd.DataFrame(migration_data).to_excel(writer, sheet_name='原理迁移模式统计分析', index=False)
                    has_data = True

            # 🆕 新增：混合模式性能分析工作表
            if 'hybrid_analysis' in results:
                hybrid_data = results['hybrid_analysis']
                performance_data = []

                # 阶段贡献分析
                if 'phase_contributions' in hybrid_data:
                    contrib = hybrid_data['phase_contributions']
                    performance_data.append({
                        '分析维度': '阶段贡献分析',
                        '指标': 'AI阶段压缩事件',
                        '数值': contrib.get('ai_compressions', 0),
                        '百分比': f"{contrib.get('ai_compressions', 0) / max(1, contrib.get('ai_compressions', 0) + contrib.get('branch_compressions', 0)) * 100:.1f}%"
                    })
                    performance_data.append({
                        '分析维度': '阶段贡献分析',
                        '指标': '分支阶段压缩事件',
                        '数值': contrib.get('branch_compressions', 0),
                        '百分比': f"{contrib.get('branch_compressions', 0) / max(1, contrib.get('ai_compressions', 0) + contrib.get('branch_compressions', 0)) * 100:.1f}%"
                    })
                    performance_data.append({
                        '分析维度': '阶段贡献分析',
                        '指标': 'AI阶段迁移事件',
                        '数值': contrib.get('ai_migrations', 0),
                        '百分比': f"{contrib.get('ai_migrations', 0) / max(1, contrib.get('ai_migrations', 0) + contrib.get('branch_migrations', 0)) * 100:.1f}%"
                    })
                    performance_data.append({
                        '分析维度': '阶段贡献分析',
                        '指标': '分支阶段迁移事件',
                        '数值': contrib.get('branch_migrations', 0),
                        '百分比': f"{contrib.get('branch_migrations', 0) / max(1, contrib.get('ai_migrations', 0) + contrib.get('branch_migrations', 0)) * 100:.1f}%"
                    })

                # 切换分析
                if 'switch_analysis' in hybrid_data:
                    switch_analysis = hybrid_data['switch_analysis']
                    performance_data.append({
                        '分析维度': '模式切换分析',
                        '指标': '总切换次数',
                        '数值': switch_analysis.get('total_switches', 0),
                        '百分比': '-'
                    })
                    performance_data.append({
                        '分析维度': '模式切换分析',
                        '指标': '平均切换间隔',
                        '数值': f"{switch_analysis.get('avg_switch_interval', 0)}次迭代",
                        '百分比': '-'
                    })
                    performance_data.append({
                        '分析维度': '模式切换分析',
                        '指标': 'AI→分支切换',
                        '数值': switch_analysis.get('ai_to_branch', 0),
                        '百分比': f"{switch_analysis.get('ai_to_branch', 0) / max(1, switch_analysis.get('total_switches', 0)) * 100:.1f}%"
                    })
                    performance_data.append({
                        '分析维度': '模式切换分析',
                        '指标': '分支→AI切换',
                        '数值': switch_analysis.get('branch_to_ai', 0),
                        '百分比': f"{switch_analysis.get('branch_to_ai', 0) / max(1, switch_analysis.get('total_switches', 0)) * 100:.1f}%"
                    })

                # 效率分析
                if 'efficiency_analysis' in hybrid_data:
                    efficiency = hybrid_data['efficiency_analysis']
                    performance_data.append({
                        '分析维度': '学习效率分析',
                        '指标': '总体改善率',
                        '数值': f"{efficiency.get('overall_improvement_percent', 0)}%",
                        '百分比': '-'
                    })
                    performance_data.append({
                        '分析维度': '学习效率分析',
                        '指标': '最终能耗',
                        '数值': round(efficiency.get('final_energy', 0), 3),
                        '百分比': '-'
                    })
                    performance_data.append({
                        '分析维度': '学习效率分析',
                        '指标': '初始能耗',
                        '数值': round(efficiency.get('initial_energy', 0), 3),
                        '百分比': '-'
                    })

                if performance_data:
                    pd.DataFrame(performance_data).to_excel(writer, sheet_name='混合模式性能分析', index=False)
                    has_data = True

            # 原有的模式切换记录和混合模式分析
            if switch_data:
                pd.DataFrame(switch_data).to_excel(writer, sheet_name='模式切换记录', index=False)
                has_data = True

            # 修复3：生成混合模式特有分析
            analysis_data = []

            # 分析各阶段贡献
            compression_history = results.get('compression_history', [])
            migration_history = results.get('migration_history', [])

            if compression_history:
                ai_compressions = [c for c in compression_history if c.get('active_mode') == 'ai']
                branch_compressions = [c for c in compression_history if c.get('active_mode') == 'branch']

                analysis_data.append({
                    '分析维度': '压缩事件分布',
                    'AI阶段': len(ai_compressions),
                    '分支阶段': len(branch_compressions),
                    '总计': len(compression_history)
                })

            if migration_history:
                ai_migrations = [m for m in migration_history if m.get('active_mode') == 'ai']
                branch_migrations = [m for m in migration_history if m.get('active_mode') == 'branch']

                analysis_data.append({
                    '分析维度': '迁移事件分布',
                    'AI阶段': len(ai_migrations),
                    '分支阶段': len(branch_migrations),
                    '总计': len(migration_history)
                })

            # 分析模式切换效果
            if switch_data:
                total_switches = len(switch_data)
                ai_to_branch = len([s for s in switch_data if s['到模式'] == 'BRANCH'])
                branch_to_ai = len([s for s in switch_data if s['到模式'] == 'AI'])

                analysis_data.append({
                    '分析维度': '模式切换统计',
                    '总切换次数': total_switches,
                    'AI→分支': ai_to_branch,
                    '分支→AI': branch_to_ai
                })

            if analysis_data:
                pd.DataFrame(analysis_data).to_excel(writer, sheet_name='混合模式分析', index=False)
                has_data = True

            # 修复4：如果没有特定数据，显示基础训练结果
            if not has_data:
                basic_stats = []

                improvement = results.get('improvement', 0)
                compression_count = len(results.get('compression_history', []))
                migration_count = len(results.get('migration_history', []))
                mode_switches = len(switch_data) if switch_data else results.get('mode_switches', 0)

                basic_stats.append({
                    '指标类型': '训练结果',
                    '数值': f"{improvement:.1f}%",
                    '说明': '能耗改善'
                })
                basic_stats.append({
                    '指标类型': '训练结果',
                    '数值': compression_count,
                    '说明': '压缩事件数'
                })
                basic_stats.append({
                    '指标类型': '训练结果',
                    '数值': migration_count,
                    '说明': '迁移事件数'
                })
                basic_stats.append({
                    '指标类型': '混合特性',
                    '数值': mode_switches,
                    '说明': '模式切换次数'
                })

                if basic_stats:
                    pd.DataFrame(basic_stats).to_excel(writer, sheet_name='混合训练统计', index=False)
                    has_data = True

            # 最后的手段：如果没有数据，创建默认工作表
            if not has_data:
                pd.DataFrame([{'提示': '混合模式数据正在处理中...'}]).to_excel(writer, sheet_name='混合模式报告',
                                                                               index=False)

    def _get_compression_quality_assessment(self, cohesion: float, strength: float, count: int) -> str:
        """获取压缩质量评估"""
        quality_indicators = []
        if strength > 0.7:
            quality_indicators.append("强压缩")
        if cohesion > 0.6:
            quality_indicators.append("高内聚")
        if count >= 5:
            quality_indicators.append("高频")

        if quality_indicators:
            return " | ".join(quality_indicators)
        else:
            return "标准"

    def _get_migration_quality_assessment(self, freq: int, efficiency: float, domain_span: float) -> str:
        """获取迁移质量评估"""
        quality_indicators = []
        if freq >= 5:
            quality_indicators.append("高频")
        if efficiency > 0.6:
            quality_indicators.append("高效")
        if domain_span > 2.0:
            quality_indicators.append("宽跨度")

        if quality_indicators:
            return " | ".join(quality_indicators)
        else:
            return "标准"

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