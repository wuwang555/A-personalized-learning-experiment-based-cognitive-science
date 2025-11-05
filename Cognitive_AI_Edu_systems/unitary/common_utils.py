from analysis.analysis_core import AnalysisCore

# 保持向后兼容的导出
calculate_efficiency_score = AnalysisCore.calculate_efficiency_score
get_mode_strengths = AnalysisCore.get_mode_strengths
get_mode_config_suggestions = AnalysisCore.get_mode_config_suggestions
get_mode_applications = AnalysisCore.get_mode_applications
get_top_concepts = AnalysisCore.get_top_concepts
get_top_principles = AnalysisCore.get_top_principles
generate_comparison_learning_summary = AnalysisCore.generate_comparison_learning_summary
find_common_concepts = AnalysisCore.find_common_concepts
get_mode_learning_tips = AnalysisCore.get_mode_learning_tips
get_mode_selection_guide = AnalysisCore.get_mode_selection_guide

# 添加弃用警告
import warnings
warnings.warn(
    "common_utils 模块已重构，请使用 unitary.analysis_core.AnalysisCore",
    DeprecationWarning,
    stacklevel=2
)