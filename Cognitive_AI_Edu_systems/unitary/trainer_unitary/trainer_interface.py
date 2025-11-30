from abc import ABC, abstractmethod
from typing import Dict, List, Any
import networkx as nx


class BaseTrainer(ABC):
    """训练器基础接口 - 扩展版本"""

    @property
    @abstractmethod
    def dataset(self):
        """数据集属性"""
        pass

    @property
    @abstractmethod
    def energy_history(self) -> List[float]:
        """能量历史"""
        pass

    @property
    @abstractmethod
    def compression_history(self) -> List[Dict]:
        """压缩历史"""
        pass

    @property
    @abstractmethod
    def migration_history(self) -> List[Dict]:
        """迁移历史"""
        pass

    @abstractmethod
    def train(self, concepts: List[str], iterations: int, **kwargs) -> Dict[str, Any]:
        """基础训练方法"""
        pass

    @abstractmethod
    def set_semantic_mode(self, mode: str):
        """设置语义模式"""
        pass

    @abstractmethod
    def get_training_results(self) -> Dict[str, Any]:
        """获取训练结果"""
        pass


# 新增：AI训练器专用接口
class AITrainerInterface(BaseTrainer):
    """AI训练器接口"""

    @abstractmethod
    def train_with_ai_optimization(self, concept_list: List[str], iterations: int = 10000) -> Dict:
        """AI优化训练"""
        pass


# 新增：分支训练器专用接口
class BranchTrainerInterface(BaseTrainer):
    """分支训练器接口"""

    @abstractmethod
    def train_with_branch_exploration(self, concept_list: List[str], iterations: int = 10000) -> Dict:
        """分支探索训练"""
        pass


# 新增：混合训练器专用接口
class HybridTrainerInterface(BaseTrainer):
    """混合训练器接口"""

    @abstractmethod
    def train_hybrid(self, concept_list: List[str], iterations: int = 15000) -> Dict:
        """混合训练"""
        pass


class TrainingResult:
    """统一的训练结果容器"""

    def __init__(self):
        self.graph = None
        self.improvement = 0.0
        self.compression_history = []
        self.migration_history = []
        self.energy_history = []
        self.additional_data = {}


    def validate(self):
        """验证结果完整性"""
        if self.graph is None:
            raise ValueError("训练结果缺少图数据")
        if not self.energy_history:
            raise ValueError("训练结果缺少能量历史")
        return True

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式 - 支持向后兼容"""
        result_dict = {
            'graph': self.graph,
            'improvement': self.improvement,
            'compression_history': self.compression_history,
            'migration_history': self.migration_history,
            'energy_history': self.energy_history,
            **self.additional_data
        }

        # 添加向后兼容的字段
        if 'compression_ranking' not in result_dict and hasattr(self, 'compression_ranking'):
            result_dict['compression_ranking'] = self.compression_ranking
        if 'migration_ranking' not in result_dict and hasattr(self, 'migration_ranking'):
            result_dict['migration_ranking'] = self.migration_ranking

        return result_dict

    def __getitem__(self, key):
        """支持字典式的访问"""
        return self.to_dict()[key]

    def get(self, key, default=None):
        """支持字典式的get方法"""
        return self.to_dict().get(key, default)

    def attach_to_graph(self):
        """将历史数据附加到图上以便访问"""
        if self.graph is not None:
            if not hasattr(self.graph, 'compression_history'):
                self.graph.compression_history = self.compression_history
            if not hasattr(self.graph, 'energy_history'):
                self.graph.energy_history = self.energy_history
            if not hasattr(self.graph, 'migration_history'):
                self.graph.migration_history = self.migration_history

