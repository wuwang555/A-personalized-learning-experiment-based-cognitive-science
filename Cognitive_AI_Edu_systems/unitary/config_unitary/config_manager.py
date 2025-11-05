import os
from datetime import datetime
from config.saving_config import SAVING_CONFIG, LEARNING_TEMPLATES, FILE_NAMING
from advisors.learning_advisor import LearningAdvisor
from advisors.efficiency_advisor import EfficiencyAdvisor
from advisors.report_advisor import ReportAdvisor


class ConfigManager:
    """统一的配置管理器"""

    def __init__(self):
        self.saving_config = SAVING_CONFIG.copy()
        self.learning_templates = LEARNING_TEMPLATES.copy()
        self.file_naming = FILE_NAMING.copy()

        # 初始化 Advisor 实例
        self.learning_advisor = LearningAdvisor(
            saving_config=self.saving_config,
            learning_templates=self.learning_templates
        )
        self.efficiency_advisor = EfficiencyAdvisor(
            saving_config=self.saving_config
        )
        self.report_advisor = ReportAdvisor()

        # 训练状态
        self.current_mode = "basic"
        self.semantic_mode = "chinese"
        self.concept_type = "enhanced"
        self.iterations = 10000

    def update_saving_config(self, **kwargs):
        """更新保存配置并同步到 Advisor"""
        self.saving_config.update(kwargs)
        # 同步更新到 Advisor
        self.learning_advisor.saving_config = self.saving_config
        self.efficiency_advisor.saving_config = self.saving_config

    def get_mode_filename(self, training_mode: str = None, semantic_mode: str = None, timestamp: str = None) -> str:
        """生成模式特定的文件名"""
        if training_mode is None:
            training_mode = self.current_mode
        if semantic_mode is None:
            semantic_mode = self.semantic_mode

        if timestamp is None:
            timestamp = datetime.now().strftime(self.file_naming['timestamp_format'])

        parts = []
        if self.file_naming['include_semantic']:
            parts.append(semantic_mode)
        if self.file_naming['include_mode']:
            parts.append(training_mode)
        if self.file_naming['include_timestamp']:
            parts.append(timestamp)

        return "_".join(parts)

    def set_training_mode(self, mode: str):
        """设置训练模式"""
        valid_modes = ['basic', 'ai', 'branch', 'hybrid', 'all']
        if mode in valid_modes:
            self.current_mode = mode
        else:
            raise ValueError(f"无效的训练模式: {mode}")

    def set_semantic_mode(self, mode: str):
        """设置语义模式"""
        valid_modes = ['english', 'chinese', 'hybrid', 'adaptive']
        if mode in valid_modes:
            self.semantic_mode = mode
        else:
            raise ValueError(f"无效的语义模式: {mode}")

    def set_concept_type(self, concept_type: str):
        """设置概念集类型"""
        valid_types = ['small', 'basic', 'enhanced', 'full']
        if concept_type in valid_types:
            self.concept_type = concept_type
        else:
            raise ValueError(f"无效的概念集类型: {concept_type}")

    def set_iterations(self, iterations: int):
        """设置迭代次数"""
        if iterations > 0:
            self.iterations = iterations
        else:
            raise ValueError("迭代次数必须大于0")

    def validate_config(self):
        """验证配置完整性"""
        required_configs = ['saving_config', 'learning_templates', 'file_naming']
        for config in required_configs:
            if not getattr(self, config):
                raise ValueError(f"缺少必要配置: {config}")

        required_advisors = ['learning_advisor', 'efficiency_advisor', 'report_advisor']
        for advisor in required_advisors:
            if not getattr(self, advisor):
                raise ValueError(f"缺少必要Advisor: {advisor}")

        return True