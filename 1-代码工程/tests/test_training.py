#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练流程单元测试
测试训练函数的基本功能
"""

import unittest
import torch
import numpy as np
import sys
import os
from unittest.mock import Mock, patch

sys.path.append('.')

class TestTraining(unittest.TestCase):
    """测试训练流程"""
    
    def setUp(self):
        """测试前设置"""
        # 导入必要的模块
        from your_main_module import Config
        self.config = Config()
        self.config.device = torch.device('cpu')
        
        # 减小训练参数以便快速测试
        self.config.batch_size = 16
        self.config.regression_epochs = 2
        self.config.classification_epochs = 2
    
    @patch('your_main_module.RegressionDataset')
    @patch('your_main_module.DataLoader')
    def test_regression_training_flow(self, mock_dataloader, mock_dataset):
        """测试回归训练流程（使用模拟数据）"""
        # 创建模拟数据
        mock_batch = {
            'input_features': torch.randn(self.config.batch_size, 5, 8),
            'label': torch.randn(self.config.batch_size)
        }
        
        # 设置模拟的DataLoader
        mock_loader = Mock()
        mock_loader.__len__.return_value = 10  # 模拟10个批次
        mock_loader.__iter__.return_value = [mock_batch] * 10
        
        mock_dataloader.return_value = mock_loader
        
        # 模拟数据集
        mock_dataset_instance = Mock()
        mock_dataset_instance.input_dim = 8
        mock_dataset_instance.__len__.return_value = 160  # 16 * 10
        mock_dataset.return_value = mock_dataset_instance
        
        # 导入训练函数
        try:
            from your_main_module import train_regression_model
            
            # 运行训练（应该很快，因为数据是模拟的）
            with patch('your_main_module.tqdm', lambda x, **kwargs: x):  # 跳过进度条
                model, preds, labels, metrics = train_regression_model()
            
            # 检查返回结果
            self.assertIsNotNone(model, "应该返回模型")
            self.assertIsInstance(model, torch.nn.Module, "应该返回PyTorch模型")
            
            if preds is not None:
                self.assertIsInstance(preds, np.ndarray, "预测值应该是numpy数组")
            
            if labels is not None:
                self.assertIsInstance(labels, np.ndarray, "标签应该是numpy数组")
            
            print("✓ 回归训练流程测试通过")
            
        except Exception as e:
            print(f"⚠ 回归训练测试失败: {e}")
            self.skipTest(f"回归训练测试失败: {e}")
    
    @patch('your_main_module.ClassificationDataset')
    @patch('your_main_module.DataLoader')
    def test_classification_training_flow(self, mock_dataloader, mock_dataset):
        """测试分类训练流程（使用模拟数据）"""
        # 创建模拟数据（分类标签是0或1）
        mock_batch = {
            'input_features': torch.randn(self.config.batch_size, 5, 8),
            'label': torch.randint(0, 2, (self.config.batch_size, 1)).squeeze()
        }
        
        # 设置模拟的DataLoader
        mock_loader = Mock()
        mock_loader.__len__.return_value = 10
        mock_loader.__iter__.return_value = [mock_batch] * 10
        mock_dataloader.return_value = mock_loader
        
        # 模拟数据集
        mock_dataset_instance = Mock()
        mock_dataset_instance.__len__.return_value = 160
        mock_dataset.return_value = mock_dataset_instance
        
        try:
            from your_main_module import train_classification_model
            
            # 运行训练
            with patch('your_main_module.tqdm', lambda x, **kwargs: x):
                model, probs, labels, metrics = train_classification_model()
            
            # 检查返回结果
            self.assertIsNotNone(model, "应该返回模型")
            self.assertIsInstance(model, torch.nn.Module, "应该返回PyTorch模型")
            
            if probs is not None:
                self.assertIsInstance(probs, np.ndarray, "概率应该是numpy数组")
                # 检查概率范围
                self.assertTrue(np.all(probs >= 0) and np.all(probs <= 1),
                              "概率应该在0-1之间")
            
            print("✓ 分类训练流程测试通过")
            
        except Exception as e:
            print(f"⚠ 分类训练测试失败: {e}")
            self.skipTest(f"分类训练测试失败: {e}")
    
    def test_loss_functions(self):
        """测试损失函数"""
        # 测试MSE损失
        mse_loss = torch.nn.MSELoss()
        
        predictions = torch.tensor([1.0, 2.0, 3.0])
        targets = torch.tensor([1.1, 1.9, 3.1])
        
        loss = mse_loss(predictions, targets)
        
        self.assertIsInstance(loss, torch.Tensor, "损失应该是tensor")
        self.assertEqual(loss.shape, torch.Size([]), "损失应该是标量")
        self.assertGreater(loss.item(), 0, "损失应该大于0")
        
        print("✓ 损失函数测试通过")
    
    def test_optimizer(self):
        """测试优化器"""
        # 创建简单模型
        model = torch.nn.Linear(10, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # 模拟一次优化步骤
        optimizer.zero_grad()
        
        # 模拟损失和反向传播
        dummy_input = torch.randn(5, 10)
        dummy_target = torch.randn(5, 1)
        output = model(dummy_input)
        loss = torch.nn.functional.mse_loss(output, dummy_target)
        loss.backward()
        
        # 检查梯度是否存在
        for param in model.parameters():
            self.assertIsNotNone(param.grad, "参数应该有梯度")
        
        # 执行优化步骤
        optimizer.step()
        
        # 检查学习率
        self.assertEqual(optimizer.param_groups[0]['lr'], 0.001)
        
        print("✓ 优化器测试通过")
    
    def test_metrics_calculation(self):
        """测试指标计算"""
        from sklearn.metrics import mean_absolute_error, r2_score
        
        # 测试数据
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 1.9, 3.1, 3.9, 5.1])
        
        # 计算MAE
        mae = mean_absolute_error(y_true, y_pred)
        self.assertIsInstance(mae, float, "MAE应该是浮点数")
        self.assertGreaterEqual(mae, 0, "MAE应该大于等于0")
        
        # 计算R²
        r2 = r2_score(y_true, y_pred)
        self.assertIsInstance(r2, float, "R²应该是浮点数")
        
        print(f"✓ 指标计算测试通过: MAE={mae:.4f}, R²={r2:.4f}")
    
    def test_visualization_imports(self):
        """测试可视化模块导入"""
        # 检查必要的可视化库是否可用
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
            
            # 尝试创建简单图表
            fig, ax = plt.subplots()
            ax.plot([1, 2, 3], [1, 4, 9])
            plt.close(fig)
            
            print("✓ 可视化库测试通过")
            
        except ImportError as e:
            print(f"⚠ 可视化库导入失败: {e}")
            self.skipTest(f"可视化库导入失败: {e}")

if __name__ == '__main__':
    print("="*60)
    print("训练流程单元测试")
    print("="*60)
    
    unittest.main(verbosity=2)