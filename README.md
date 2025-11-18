# 🧠 认知图论与个性化学习实验项目

> **一个基于认知科学与图论的个性化学习模拟实验**  
> *个人在认知建模方向的初步尝试，探索如何让学习过程更贴合个体思维*

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Project Status](https://img.shields.io/badge/status-personal--experiment-orange.svg)]()

## 项目简介

这是一个我个人发起的**实验性项目**，尝试将认知科学中的一些想法与图论、简单优化方法结合起来，模拟人类学习中的认知路径与知识结构演化。项目仍处于非常前期的阶段，很多想法还在验证中。

### 初衷与想法

- **认知映射尝试**：把知识之间的关系表示为图结构，观察学习过程中的变化
- **个性化模拟**：加入简单的“学习风格”参数，观察不同参数下的路径差异
- **动态适应探索**：尝试让模拟过程能够根据“学习进展”自动调整策略
- **跨领域联想**：观察不同概念之间是如何产生联系的

## 当前实现的功能

### 训练模式（实验设置）
- **基础训练** - 最基础的认知路径模拟
- **参数优化训练** - 加入简单优化方法的尝试
- **分支探索训练** - 模拟多路径探索的学习策略
- **混合训练** - 结合多种策略的尝试

### 语义支持
- **中文语义** - 基于中文概念关系的实验
- **英文语义** - 基于英文概念关系的对比实验
- **混合语义** - 中英文结合的尝试
- **自适应语义** - 简单自适应策略的实验

### 分析功能
- **概念压缩观察** - 尝试识别知识整合的关键点
- **原理迁移分析** - 观察跨领域联系的产生
- **学习效果评估** - 简单的效果量化尝试
- **个性化建议** - 基于模拟结果的简单建议生成

## 项目结构

```
NewEduAITry
├── article
├── Cognitive_AI_Edu_systems
│   ├── advisors
│   ├── ai_enhancement
│   ├── analysis
│   ├── config
│   ├── core
│   ├── optimizers
│   ├── result
│   ├── trainers
│   ├── unitary
│   ├── utils
│   ├── __init__.py
│   ├── main.py
├── CHANGELOG.md
├── Pycharm实验数据.docx
├── README.md
├── .gitignore
```

## 环境配置

### 基础要求
- **Python**: 3.9 或更高版本

### 核心依赖包

**科学计算与数据处理**：
```bash
pip install numpy>=1.21.0
pip install pandas>=1.3.0
pip install scipy>=1.7.0
pip install scikit-learn>=1.0.0
pip install statsmodels>=0.13.0
```

**可视化与绘图**：
```bash
pip install matplotlib>=3.5.0
pip install seaborn>=0.11.0
```

**图论与网络分析**：
```bash
pip install networkx>=2.6.3
```

**中文文本处理**：
```bash
pip install jieba>=0.42.1
```

**数据文件处理**：
```bash
pip install openpyxl>=3.0.0
```

### 一键安装
创建 `requirements.txt` 文件：
```txt
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=1.0.0
statsmodels>=0.13.0
matplotlib>=3.5.0
seaborn>=0.11.0
networkx>=2.6.3
jieba>=0.42.1
openpyxl>=3.0.0
```

然后运行：
```bash
pip install -r requirements.txt
```

### Python标准库依赖
以下为项目使用的Python内置库，无需额外安装：
- `typing` - 类型注解
- `json` - JSON数据处理
- `os` - 操作系统接口
- `datetime` - 日期时间处理
- `math` - 数学函数
- `random` - 随机数生成
- `time` - 时间相关功能
- `collections` - 容器数据类型
- `dataclasses` - 数据类
- `copy` - 对象拷贝
- `uuid` - 唯一标识符生成
- `sys` - 系统相关参数和函数
- `argparse` - 命令行参数解析
- `warnings` - 警告控制

### 环境验证
安装完成后，可通过以下命令验证环境：
```bash
python -c "
import numpy, pandas, networkx, matplotlib, sklearn, scipy, seaborn, jieba
print('所有核心依赖包安装成功！')
"
```

### 可选依赖（用于扩展功能）
如需使用高级分析功能，可额外安装：
```bash
pip install plotly  # 交互式可视化
pip install nltk    # 自然语言处理工具包
```

### 虚拟环境建议（推荐）
```bash
# 创建虚拟环境
python -m venv cognitive_edu_env

# 激活虚拟环境
# Windows:
cognitive_edu_env\Scripts\activate
# Linux/Mac:
source cognitive_edu_env/bin/activate

# 安装依赖
pip install -r requirements.txt
```

## 使用说明

### 选择实验模式

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| 🎯 基础模式 | 最基础的认知模拟 | 快速验证想法 |
| 🤖 参数优化 | 加入简单优化 | 观察参数影响 |
| 🌳 分支探索 | 多路径尝试 | 探索不同可能性 |
| 🔀 混合模式 | 综合策略 | 较全面的观察 |

### 配置学习参数示例

```python
# 简单的学习风格设置
learning_profile = {
    'focus_strength': 0.8,    # 专注程度
    'exploration_tendency': 0.6,  # 探索倾向
}

# 实验配置
training_config = {
    'iterations': 5000,       # 模拟次数
    'semantic_mode': 'chinese', # 语义模式
}
```

## 技术思路说明

### 基本想法
项目基于一个简单的想法：**学习过程可以看作是认知网络的结构优化过程**。尝试用能量最小化的思路来模拟这个过程。

### 实现方法
- **图结构表示**：用网络图表示概念之间的关系
- **简单优化**：尝试用基础优化方法调整学习路径
- **多策略探索**：对比不同策略的效果

## 版本说明

### 当前版本 v1.6.0
- 基础框架搭建
- 多训练模式实现
- 简单分析功能

> 这是一个个人学习项目，版本号主要用来跟踪自己的进步

## 可能的应用方向

### 个人学习
- 了解不同的学习策略
- 观察认知过程的特点
- 探索个性化学习的可能性

### 研究尝试
- 认知科学想法的简单验证
- 学习过程的模拟实验
- 个性化教育的技术探索

## 后续计划

### 近期想法
- [ ] 完善基础模拟逻辑
- [ ] 增加更多分析维度，如语义网络的结构分析
- [ ] 优化代码结构和文档

### 学习目标
- [ ] 更好地理解认知过程
- [ ] 探索个性化学习的实现路径
- [ ] 学习如何将想法转化为可运行的代码

## 关于作者

我是一个人工智能专业的大二学生，这个项目是我在**对自我为何能快速学习的探讨中得到的**。通过这个项目，我希望能够：
- 验证一些关于学习的想法
- 提升编程和系统设计能力
- 探索技术与教育的结合点

项目还有很多不完善的地方，欢迎交流想法和建议！

## 参与讨论

如果你对这个方向也感兴趣，欢迎：
- 提出建议和想法
- 指出代码中的问题
- 分享相关的学习资源

## 版权说明

本项目采用 MIT 许可证，主要是为了分享学习思路。


<div align="center">

**学习是一场有趣的探索** 🌟

*这是一个学习中的项目，记录着一个学生的好奇与尝试*
*进步没有尽头，人的潜力也是。*
*但作者有“懒癌”，无法完全兼顾所有事项，故更新较慢*

</div>

