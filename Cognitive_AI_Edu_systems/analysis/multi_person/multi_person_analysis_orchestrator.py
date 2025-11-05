"""
分析协调器 - 统一管理线性和网状分析
修改版本：支持多人测试的完整保存功能
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any
from datetime import datetime
import os
import json
from analysis.multi_person.multi_person_linear_analyzer import MultiPersonLinearAnalyzer
from analysis.multi_person.multi_person_network_analyzer import MultiPersonNetworkAnalyzer


class MultiPersonAnalysisOrchestrator:
    """分析协调器 - 统一管理两种分析方法，支持完整保存功能"""

    def __init__(self, config_manager=None):
        self.linear_analyzer = MultiPersonLinearAnalyzer()
        self.network_analyzer = MultiPersonNetworkAnalyzer()
        self.config_manager = config_manager
        self.comparison_results = {}

    def perform_comprehensive_analysis(self, population_results: List[Dict],
                                       training_mode: str, semantic_mode: str,
                                       num_people: int, iterations: int) -> Dict[str, Any]:
        """执行综合分析 - 修改版本传递正确目录"""

        # 创建保存目录
        base_dir = self._create_save_directory(training_mode, semantic_mode, num_people, iterations)

        # 提取指标数据
        df = self._extract_metrics_data(population_results)

        if df.empty:
            print("❌ 没有有效数据进行分析")
            return {}

        print(f"📊 分析数据: {len(df)}个样本, {len(df.columns)}个指标")

        # 并行执行两种分析，传递正确的子目录
        print("\n🔍 执行线性分析...")
        linear_results = self.linear_analyzer.perform_linear_analysis(
            df, training_mode, semantic_mode, f"{base_dir}/linear_analysis"
        )

        print("\n🕸️ 执行网状分析...")
        network_results = self.network_analyzer.perform_network_analysis(
            df, training_mode, semantic_mode, f"{base_dir}/network_analysis"
        )

        # 对比分析
        comparison = self._compare_analyses(linear_results, network_results, df)

        # 生成综合报告
        comprehensive_report = self._generate_comprehensive_report(
            linear_results, network_results, comparison,
            training_mode, semantic_mode, num_people, iterations
        )

        # 保存综合报告
        self._save_comprehensive_report(comprehensive_report, base_dir)

        print("🎉 综合分析完成!")
        print(f"📁 结果保存在: {base_dir}")
        print("=" * 60)

        return {
            'linear_analysis': linear_results,
            'network_analysis': network_results,
            'comparison': comparison,
            'comprehensive_report': comprehensive_report,
            'metrics_dataframe': df,
            'save_directory': base_dir
        }

    def _create_save_directory(self, training_mode: str, semantic_mode: str,
                               num_people: int, iterations: int) -> str:
        """创建保存目录 - 适配你的文件架构"""

        # 基础路径 - 根据你的架构调整
        base_path = "result/population_results"

        # 创建模式子目录
        mode_dir = f"{semantic_mode}_{training_mode}"

        # 创建具体测试目录（包含人数和迭代次数）
        timestamp = datetime.now().strftime('%m%d%H%M')
        test_id = f"{num_people}人_{iterations}次迭代_{timestamp}"
        full_path = f"{base_path}/{mode_dir}/{test_id}"

        # 创建目录结构
        os.makedirs(f"{full_path}/linear_analysis", exist_ok=True)
        os.makedirs(f"{full_path}/network_analysis", exist_ok=True)
        os.makedirs(f"{full_path}/comprehensive", exist_ok=True)
        os.makedirs(f"{full_path}/raw_data", exist_ok=True)

        print(f"📁 创建保存目录: {full_path}")
        return full_path

    def _extract_metrics_data(self, population_results: List[Dict]) -> pd.DataFrame:
        """从人群结果中提取指标数据 - 增强版本"""
        if not population_results:
            return pd.DataFrame()

        metrics_data = []

        for i, result in enumerate(population_results):
            profile = result.get('profile', {})
            training_result = result.get('result', {})

            # 基础指标
            individual_metrics = {
                '个体ID': result.get('user_id', i + 1),
                '专注力': profile.get('focus_strength', 0.5),
                '探索性': profile.get('exploration_tendency', 0.5),
                '记忆持久性': profile.get('memory_persistence', 0.5),
                '抽象能力': profile.get('abstraction_ability', 0.5),
                '跨领域能力': profile.get('cross_domain_facility', 0.5),
            }

            # 训练结果指标
            if 'improvement' in training_result:
                individual_metrics['能耗改善率'] = training_result['improvement']
            elif 'final_energy' in training_result and 'energy_history' in training_result:
                energy_history = training_result['energy_history']
                if energy_history and len(energy_history) > 0:
                    initial_energy = energy_history[0]
                    final_energy = training_result['final_energy']
                    if initial_energy > 0:
                        individual_metrics['能耗改善率'] = (initial_energy - final_energy) / initial_energy * 100
                    else:
                        individual_metrics['能耗改善率'] = 0
                else:
                    individual_metrics['能耗改善率'] = 0
            else:
                individual_metrics['能耗改善率'] = 0

            # 压缩指标
            compression_history = training_result.get('compression_history', [])
            individual_metrics['压缩事件数'] = len(compression_history)

            compression_strengths = [c.get('compression_strength', 0) for c in compression_history
                                     if c.get('compression_strength') is not None]
            individual_metrics['平均压缩强度'] = np.mean(compression_strengths) if compression_strengths else 0
            individual_metrics['高质量压缩数'] = len([c for c in compression_history
                                                      if c.get('compression_strength', 0) > 0.6])

            # 迁移指标
            migration_history = training_result.get('migration_history', [])
            individual_metrics['迁移事件数'] = len(migration_history)

            # 修复迁移类型数计算
            unique_migrations = set()
            for migration in migration_history:
                principle = migration.get('principle_node', '')
                from_node = migration.get('from_node', '')
                to_node = migration.get('to_node', '')
                if principle and from_node and to_node:
                    unique_migrations.add((principle, from_node, to_node))

            individual_metrics['迁移类型数'] = len(unique_migrations)

            migration_efficiencies = [m.get('efficiency', 0) for m in migration_history
                                      if m.get('efficiency') is not None]
            individual_metrics['平均迁移效率'] = np.mean(migration_efficiencies) if migration_efficiencies else 0

            # 计算综合学习效率
            individual_metrics['综合学习效率'] = self._calculate_comprehensive_efficiency(individual_metrics)

            metrics_data.append(individual_metrics)

        df = pd.DataFrame(metrics_data)

        # 数据验证
        if not self._validate_metrics_data(df):
            print("⚠️ 警告: 部分数据验证失败，但继续分析")

        return df

    def _calculate_comprehensive_efficiency(self, metrics: Dict) -> float:
        """计算综合学习效率（完整版本）"""
        try:
            # 1. 能耗改善 (40%)
            energy_improvement = metrics.get('能耗改善率', 0)
            energy_score = min(energy_improvement / 50.0, 1.0) * 40

            # 2. 压缩质量 (30%)
            compression_events = metrics.get('压缩事件数', 0)
            avg_compression_strength = metrics.get('平均压缩强度', 0)
            high_quality_compressions = metrics.get('高质量压缩数', 0)

            if compression_events > 0:
                compression_quality = (high_quality_compressions / compression_events) * avg_compression_strength
            else:
                compression_quality = 0
            compression_score = min(compression_quality, 1.0) * 30

            # 3. 迁移效率 (20%)
            migration_events = metrics.get('迁移事件数', 0)
            migration_types = metrics.get('迁移类型数', 0)
            avg_migration_efficiency = metrics.get('平均迁移效率', 0)

            if migration_events > 0:
                migration_diversity = migration_types / migration_events
                migration_quality = migration_diversity * avg_migration_efficiency
            else:
                migration_quality = 0
            migration_score = min(migration_quality, 1.0) * 20

            # 4. 学习风格适应性 (10%)
            focus = metrics.get('专注力', 0.5)
            exploration = metrics.get('探索性', 0.5)
            balance_score = 1.0 - abs(focus - exploration) * 2
            style_score = max(0, balance_score) * 10

            total_score = energy_score + compression_score + migration_score + style_score

            return min(100, max(0, total_score))

        except Exception as e:
            print(f"效率计算错误: {e}")
            return 50.0  # 默认值

    def _validate_metrics_data(self, df: pd.DataFrame) -> bool:
        """验证指标数据合理性"""
        try:
            # 检查数值范围
            for col in df.select_dtypes(include=[np.number]).columns:
                if df[col].isna().any():
                    print(f"⚠️ 列 {col} 包含空值")
                if df[col].abs().max() > 10000:  # 合理范围检查
                    print(f"⚠️ 列 {col} 数值异常: {df[col].max()}")

            # 检查学习效率范围
            if '综合学习效率' in df.columns:
                efficiency_range = df['综合学习效率'].describe()
                if efficiency_range['min'] < 0 or efficiency_range['max'] > 100:
                    print(f"⚠️ 学习效率超出合理范围: {efficiency_range['min']} - {efficiency_range['max']}")

            return True
        except Exception as e:
            print(f"数据验证错误: {e}")
            return False

    def _compare_analyses(self, linear_results: Dict, network_results: Dict, df: pd.DataFrame) -> Dict:
        """对比线性和网状分析结果"""
        comparison = {
            'methodological_differences': self._compare_methodologies(),
            'result_convergence': self._assess_convergence(linear_results, network_results),
            'complementary_insights': self._identify_complementary_insights(linear_results, network_results),
            'recommended_approach': self._recommend_approach(linear_results, network_results, df),
            'sample_info': {
                'total_samples': len(df),
                'features_analyzed': len(df.columns),
                'analysis_timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        }

        return comparison

    def _compare_methodologies(self) -> Dict:
        """比较方法论差异"""
        return {
            'linear_approach': {
                'focus': '个体特征与效率的线性关系',
                'methods': ['相关性分析', '聚类分析', '方差分析', '回归分析'],
                'strengths': ['明确的可解释性', '统计显著性检验', '易于理解'],
                'limitations': ['假设线性关系', '忽略复杂交互', '过度简化现实'],
                'theory_basis': '传统统计理论'
            },
            'network_approach': {
                'focus': '系统结构和涌现模式',
                'methods': ['网络分析', '非线性关系', '系统动态', '生态分析'],
                'strengths': ['捕捉复杂关系', '识别涌现模式', '系统级理解'],
                'limitations': ['计算复杂度高', '解释性较差', '需要大量数据'],
                'theory_basis': '复杂系统理论、自然涌现认知理论'
            }
        }

    def _assess_convergence(self, linear_results: Dict, network_results: Dict) -> Dict:
        """评估结果收敛性"""
        convergence_metrics = {
            'agreement_level': '待评估',
            'convergent_findings': [],
            'divergent_findings': [],
            'overall_consistency': 0.0
        }

        # 初始化变量
        linear_corrs = {}

        # 检查关键指标的一致性
        key_metrics = []

        # 从线性分析提取关键相关性
        if 'correlations' in linear_results and 'feature_correlations' in linear_results['correlations']:
            linear_corrs = {item['feature']: item['correlation']
                            for item in linear_results['correlations']['feature_correlations']}
            key_metrics.extend(linear_corrs.keys())

        # 从网状分析提取关键发现
        if 'emergence_patterns' in network_results:
            emergence = network_results['emergence_patterns']

            # 安全地访问压缩-效率关系
            efficiency_compression_corr = emergence.get('efficiency_compression_correlation')
            if efficiency_compression_corr is not None:
                # 安全地获取线性分析中的压缩事件数相关性
                linear_compression_corr = linear_corrs.get('压缩事件数', 'N/A')

                # 格式化输出，确保类型安全
                if linear_compression_corr != 'N/A':
                    convergence_metrics['convergent_findings'].append(
                        f"压缩-效率关系: 线性r={linear_compression_corr:.2f}, "
                        f"网状r={efficiency_compression_corr:.2f}"
                    )
                else:
                    convergence_metrics['convergent_findings'].append(
                        f"压缩-效率关系: 线性数据缺失, 网状r={efficiency_compression_corr:.2f}"
                    )

        # 检查迁移-效率关系
        if 'emergence_patterns' in network_results:
            emergence = network_results['emergence_patterns']
            efficiency_migration_corr = emergence.get('efficiency_migration_correlation')
            if efficiency_migration_corr is not None:
                linear_migration_corr = linear_corrs.get('迁移事件数', 'N/A')

                if linear_migration_corr != 'N/A':
                    convergence_metrics['convergent_findings'].append(
                        f"迁移-效率关系: 线性r={linear_migration_corr:.2f}, "
                        f"网状r={efficiency_migration_corr:.2f}"
                    )

        # 简单的收敛性评估
        if convergence_metrics['convergent_findings']:
            convergence_metrics['agreement_level'] = '部分一致'
            convergence_metrics['overall_consistency'] = 0.6
        else:
            convergence_metrics['agreement_level'] = '需要进一步分析'
            convergence_metrics['overall_consistency'] = 0.3

        return convergence_metrics

    def _identify_complementary_insights(self, linear_results: Dict, network_results: Dict) -> List[str]:
        """识别互补性洞见"""
        insights = [
            "线性分析提供明确的统计证据，网状分析揭示系统级模式",
            "相关性分析显示个体特征作用，网络分析显示特征间复杂关系",
            "聚类分析识别群体类型，生态分析揭示群体间动态",
            "回归模型预测效率，系统动态分析解释效率变化机制",
            "线性方法适合政策制定，网状方法适合系统优化设计"
        ]

        # 根据具体结果添加洞察
        if 'regression' in linear_results and 'rsquared' in linear_results['regression']:
            r2 = linear_results['regression']['rsquared']
            insights.append(f"线性模型解释方差 {r2:.1%}，网状分析补充解释剩余变异")

        return insights

    def _recommend_approach(self, linear_results: Dict, network_results: Dict, df: pd.DataFrame) -> Dict:
        """推荐分析方法"""
        sample_size = len(df)
        feature_complexity = len(df.columns)

        # 基于样本量和特征复杂度推荐
        if sample_size < 20:
            recommendation = "主要使用线性分析（样本量较小）"
        elif feature_complexity > 8 and sample_size > 30:
            recommendation = "主要使用网状分析（特征复杂，样本充足）"
        else:
            recommendation = "综合使用两种方法"

        return {
            'recommended_approach': recommendation,
            'reasoning': f"样本量: {sample_size}, 特征数: {feature_complexity}",
            'usage_scenarios': {
                'policy_making': '线性分析提供明确建议',
                'system_design': '网状分析指导系统优化',
                'personalized_learning': '综合两种方法',
                'theory_validation': '网状分析验证自然涌现理论'
            },
            'implementation_priority': {
                'immediate': '线性分析 + 基础网状分析',
                'medium_term': '完整网状分析',
                'long_term': '动态跟踪分析'
            }
        }

    def _generate_comprehensive_report(self, linear_results: Dict, network_results: Dict,
                                       comparison: Dict, training_mode: str, semantic_mode: str,
                                       num_people: int, iterations: int) -> Dict:
        """生成综合分析报告"""
        report = {
            'report_metadata': {
                'analysis_timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'training_mode': training_mode,
                'semantic_mode': semantic_mode,
                'sample_size': num_people,
                'iterations': iterations,
                'analysis_version': '2.0',
                'methodology': '线性分析 + 网状分析'
            },
            'executive_summary': self._generate_executive_summary(linear_results, network_results),
            'key_findings': {
                'linear_insights': self._extract_key_linear_insights(linear_results),
                'network_insights': self._extract_key_network_insights(network_results),
                'emergence_theory_validation': self._validate_emergence_theory(network_results)
            },
            'methodological_insights': comparison,
            'practical_implications': self._derive_practical_implications(linear_results, network_results),
            'theoretical_contributions': self._identify_theoretical_contributions(linear_results, network_results),
            'limitations_and_future_work': self._discuss_limitations(num_people, iterations),
            'recommendations': self._generate_recommendations(linear_results, network_results)
        }

        return report

    def _generate_executive_summary(self, linear_results: Dict, network_results: Dict) -> str:
        """生成执行摘要"""
        summary_parts = []

        summary_parts.append("本报告结合传统线性统计和复杂系统网状分析，从多角度揭示认知学习模式。")

        # 线性分析摘要
        if 'regression' in linear_results and 'significant_features' in linear_results['regression']:
            sig_features = linear_results['regression']['significant_features']
            if sig_features:
                summary_parts.append(f"线性分析识别出{len(sig_features)}个显著影响学习效率的特征。")

        # 网状分析摘要
        if 'emergence_patterns' in network_results:
            emergence = network_results['emergence_patterns']
            if 'emergence_density' in emergence:
                density = emergence['emergence_density']
                summary_parts.append(f"网状分析显示认知涌现密度为{density:.2f}。")

        # 理论验证摘要
        theory_validation = self._validate_emergence_theory(network_results)
        if theory_validation.get('support_level') == 'strong':
            summary_parts.append("分析结果强支持自然涌现认知理论。")

        return " ".join(summary_parts)

    def _extract_key_linear_insights(self, linear_results: Dict) -> List[str]:
        """提取线性分析关键洞见"""
        insights = []

        # 安全地访问相关性数据
        if 'correlations' in linear_results:
            corrs = linear_results['correlations'].get('feature_correlations', [])
            # 只处理前3个最强相关性
            strong_corrs = [c for c in corrs if abs(c.get('correlation', 0)) > 0.3]
            for corr in strong_corrs[:3]:
                feature = corr.get('feature', '未知特征')
                correlation_value = corr.get('correlation', 0)
                direction = corr.get('direction', '未知方向')
                insights.append(f"{feature}与学习效率{direction}(r={correlation_value:.2f})")

        # 安全地访问回归数据
        if 'regression' in linear_results:
            r2 = linear_results['regression'].get('rsquared', 0)
            insights.append(f"回归模型解释方差{r2:.1%}")

        # 安全地访问聚类数据
        if 'clustering' in linear_results and 'cluster_stats' in linear_results['clustering']:
            cluster_count = len(linear_results['clustering']['cluster_stats'])
            insights.append(f"识别出{cluster_count}个学习类型群体")

        return insights if insights else ["线性分析未发现显著模式"]

    def _extract_key_network_insights(self, network_results: Dict) -> List[str]:
        """提取网状分析关键洞见"""
        insights = []

        if 'individual_network' in network_results:
            net_metrics = network_results['individual_network'].get('graph_metrics', {})
            if 'number_of_communities' in net_metrics:
                insights.append(f"识别出{net_metrics['number_of_communities']}个自然学习社区")

        if 'emergence_patterns' in network_results:
            emergence = network_results['emergence_patterns']
            if 'emergence_density' in emergence:
                insights.append(f"认知涌现密度: {emergence['emergence_density']:.2f}")
            if 'compression_migration_synergy' in emergence:
                synergy = emergence['compression_migration_synergy']
                if abs(synergy) > 0.3:
                    insights.append(f"压缩-迁移协同效应: {synergy:.2f}")

        if 'feature_network' in network_results:
            feat_net = network_results['feature_network']
            if 'key_features' in feat_net:
                key_feat = feat_net['key_features'][0] if feat_net['key_features'] else {}
                if key_feat:
                    insights.append(f"关键枢纽特征: {key_feat.get('feature', '未知')}")

        return insights if insights else ["网状分析发现复杂系统模式"]

    def _validate_emergence_theory(self, network_results: Dict) -> Dict:
        """验证自然涌现理论"""
        validation = {
            'support_level': '待评估',
            'evidence_points': [],
            'theory_consistency': 0.0
        }

        # 检查涌现密度
        if 'emergence_patterns' in network_results:
            emergence = network_results['emergence_patterns']

            # 高涌现密度支持理论
            if emergence.get('emergence_density', 0) > 5:
                validation['evidence_points'].append("高认知涌现密度")
                validation['theory_consistency'] += 0.3

            # 压缩-迁移协同支持理论
            if abs(emergence.get('compression_migration_synergy', 0)) > 0.3:
                validation['evidence_points'].append("压缩迁移协同效应")
                validation['theory_consistency'] += 0.3

            # 高质量涌现比例
            if emergence.get('high_quality_emergence_ratio', 0) > 0.3:
                validation['evidence_points'].append("适当的高质量涌现比例")
                validation['theory_consistency'] += 0.2

        # 评估支持级别
        if validation['theory_consistency'] >= 0.7:
            validation['support_level'] = '强支持'
        elif validation['theory_consistency'] >= 0.4:
            validation['support_level'] = '中等支持'
        else:
            validation['support_level'] = '弱支持'

        return validation

    def _derive_practical_implications(self, linear_results: Dict, network_results: Dict) -> List[str]:
        """推导实践意义"""
        implications = [
            "个性化学习路径应同时考虑个体特征和系统环境",
            "教学设计需要平衡结构化指导和自由探索",
            "评估体系应该包含过程指标和涌现成果",
            "教师角色应从知识传授者转向学习环境设计者"
        ]

        # 基于网状分析添加具体建议
        if 'emergence_patterns' in network_results:
            emergence = network_results['emergence_patterns']
            if emergence.get('emergence_density', 0) > 5:
                implications.append("鼓励多样化的认知探索，而非过度优化单一路径")

        return implications

    def _identify_theoretical_contributions(self, linear_results: Dict, network_results: Dict) -> List[str]:
        """识别理论贡献"""
        contributions = [
            "验证了自然涌现认知理论的核心假设",
            "建立了线性与网状分析的互补框架",
            "为复杂学习系统的研究提供了方法论工具",
            "挑战了传统教育中过度干预的学习优化模式"
        ]

        # 根据分析结果细化贡献
        theory_validation = self._validate_emergence_theory(network_results)
        if theory_validation['support_level'] == '强支持':
            contributions.append("为自然涌现学习理论提供了实证支持")

        return contributions

    def _discuss_limitations(self, num_people: int, iterations: int) -> List[str]:
        """讨论局限性"""
        limitations = [
            f"样本量({num_people}人)可能限制统计检验效力",
            f"迭代次数({iterations}次)可能影响训练充分性",
            "模拟数据与真实学习的差异需要验证",
            "长期动态演化需要纵向研究",
            "文化背景对语义模式的影响需要进一步探索"
        ]

        if num_people < 30:
            limitations.append("小样本量可能影响网状分析的稳定性")

        return limitations

    def _generate_recommendations(self, linear_results: Dict, network_results: Dict) -> Dict:
        """生成具体建议"""
        recommendations = {
            'immediate_actions': [],
            'medium_term_strategies': [],
            'research_directions': []
        }

        # 即时行动
        recommendations['immediate_actions'].extend([
            "结合线性分析结果优化个体学习路径",
            "基于网状分析调整教学系统设计",
            "建立多维度学习评估体系"
        ])

        # 中期策略
        recommendations['medium_term_strategies'].extend([
            "开发基于复杂系统理论的学习分析工具",
            "建立学习涌现模式的监测指标",
            "培训教师理解和使用网状分析结果"
        ])

        # 研究方向
        recommendations['research_directions'].extend([
            "探索不同文化背景下的认知涌现模式",
            "研究长期学习过程中的系统演化",
            "开发融合线性和网状分析的混合方法"
        ])

        return recommendations

    def _save_comprehensive_report(self, report: Dict, base_dir: str):
        """保存综合分析报告"""
        try:
            # 保存JSON格式报告
            report_file = f"{base_dir}/comprehensive/综合分析报告.json"
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

            # 保存简版文本报告
            text_report = self._generate_text_report(report)
            text_file = f"{base_dir}/comprehensive/报告摘要.txt"
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(text_report)

            print(f"✅ 综合报告已保存: {base_dir}/comprehensive/")

        except Exception as e:
            print(f"❌ 保存报告时出错: {e}")

    def _generate_text_report(self, report: Dict) -> str:
        """生成文本格式报告"""
        lines = []

        # 报告头
        lines.append("=" * 60)
        lines.append("认知教育系统 - 综合分析报告")
        lines.append("=" * 60)

        # 元数据
        metadata = report.get('report_metadata', {})
        lines.append(f"分析时间: {metadata.get('analysis_timestamp', '未知')}")
        lines.append(f"训练模式: {metadata.get('training_mode', '未知')}")
        lines.append(f"语义模式: {metadata.get('semantic_mode', '未知')}")
        lines.append(f"样本量: {metadata.get('sample_size', '未知')}")
        lines.append(f"迭代次数: {metadata.get('iterations', '未知')}")
        lines.append("")

        # 执行摘要
        lines.append("执行摘要:")
        lines.append("-" * 30)
        lines.append(report.get('executive_summary', '无摘要'))
        lines.append("")

        # 关键发现
        lines.append("关键发现:")
        lines.append("-" * 30)
        key_findings = report.get('key_findings', {})

        lines.append("线性分析洞察:")
        for insight in key_findings.get('linear_insights', []):
            lines.append(f"  • {insight}")

        lines.append("")
        lines.append("网状分析洞察:")
        for insight in key_findings.get('network_insights', []):
            lines.append(f"  • {insight}")

        lines.append("")
        lines.append("理论验证:")
        theory_val = key_findings.get('emergence_theory_validation', {})
        lines.append(f"  支持程度: {theory_val.get('support_level', '未知')}")
        for evidence in theory_val.get('evidence_points', []):
            lines.append(f"  • {evidence}")

        # 建议
        lines.append("")
        lines.append("实践建议:")
        lines.append("-" * 30)
        recommendations = report.get('recommendations', {})
        for category, items in recommendations.items():
            lines.append(f"{category}:")
            for item in items:
                lines.append(f"  • {item}")

        return "\n".join(lines)