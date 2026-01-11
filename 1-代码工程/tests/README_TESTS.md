# Wordle玩家表现预测项目 - 单元测试说明

## 项目概述

本项目基于深度学习模型（LSTM和Transformer）对Wordle玩家的游戏表现进行预测，包括猜测步数（回归任务）和成功率（分类任务）。本文档详细说明了项目的单元测试实现。

## 测试文件结构
tests/
├── test_data_loading.py # 数据加载模块测试
├── test_models.py # 模型结构测试
├── test_training.py # 训练流程测试
├── test_integration.py # 集成功能测试
├── run_all_tests.py # 一键运行所有测试
└── README_TESTS.md # 测试说明文档

## 测试环境要求

### 系统要求
- Python 3.7+
- 8GB RAM（最低）
- 5GB可用磁盘空间

### Python依赖包
```txt
torch>=1.10.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
tqdm>=4.62.0
pytest>=7.0.0（可选，用于扩展测试）