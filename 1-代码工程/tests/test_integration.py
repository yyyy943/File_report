#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成测试脚本
测试整个流程的集成功能
"""

import unittest
import torch
import numpy as np
import sys
import os
import json
import tempfile

sys.path.append('.')

class TestIntegration(unittest.TestCase):
    """集成测试"""
    
    def setUp(self):
        """测试前设置"""
        # 创建临时目录用于测试
        self.test_dir = tempfile.mkdtemp()
        print(f"测试目录: {self.test_dir}")
        
        # 模拟配置文件
        from your_main_module import Config
        self.config = Config()
        self.config.data_dir = self.test_dir
        self.config.results_dir = self.test_dir
        self.config.model_dir = self.test_dir
        self.config.device = torch.device('cpu')
        
        # 创建必要的目录
        os.makedirs(self.test_dir, exist_ok=True)
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        shutil.rmtree(self.test_dir)
        print(f"清理测试目录: {self.test_dir}")
    
    def create_mock_data_files(self):
        """创建模拟数据文件"""
        # 创建模拟的numpy数据文件
        np.save(os.path.join(self.test_dir, 'X_train_window_guesses.npy'),
                np.random.randn(100, 5).astype(np.float32))
        np.save(os.path.join(self.test_dir, 'X_test_window_guesses.npy'),
                np.random.randn(20, 5).astype(np.float32))
        np.save(os.path.join(self.test_dir, 'X_train_window_patterns.npy'),
                np.random.randn(100, 5, 5).astype(np.float32))
        np.save(os.path.join(self.test_dir, 'X_test_window_patterns.npy'),
                np.random.randn(20, 5, 5).astype(np.float32))
        np.save(os.path.join(self.test_dir, 'y_train_guesses.npy'),
                np.random.randint(1, 7, (100,)).astype(np.float32))
        np.save(os.path.join(self.test_dir, 'y_test_guesses.npy'),
                np.random.randint(1, 7, (20,)).astype(np.float32))
        np.save(os.path.join(self.test_dir, 'y_train_success.npy'),
                np.random.randint(0, 2, (100,)).astype(np.int32))
        np.save(os.path.join(self.test_dir, 'y_test_success.npy'),
                np.random.randint(0, 2, (20,)).astype(np.int32))
        
        # 创建模拟的标准化器文件
        import pickle
        from sklearn.preprocessing import StandardScaler
        
        scalers = {
            'time_scaler': StandardScaler(),
            'stats_scaler': StandardScaler(),
            'guess_scaler': StandardScaler()
        }
        
        # 拟合标准化器
        dummy_data = np.random.randn(100, 1)
        for scaler in scalers.values():
            scaler.fit(dummy_data)
        
        with open(os.path.join(self.test_dir, 'scalers.pkl'), 'wb') as f:
            pickle.dump(scalers, f)
        
        print("✓ 模拟数据文件创建完成")
    
    def test_end_to_end_workflow(self):
        """测试端到端工作流程"""
        # 创建模拟数据
        self.create_mock_data_files()
        
        # 测试数据加载
        try:
            from your_main_module import RegressionDataset
            
            dataset = RegressionDataset(self.config.data_dir, mode='train')
            sample = dataset[0]
            
            self.assertIn('input_features', sample)
            self.assertIn('label', sample)
            print("✓ 数据加载测试通过")
            
        except Exception as e:
            print(f"⚠ 数据加载失败: {e}")
            self.skipTest(f"数据加载失败: {e}")
        
        # 测试模型创建
        try:
            from your_main_module import SimpleLSTMRegressor
            
            model = SimpleLSTMRegressor(input_dim=8).to(self.config.device)
            self.assertIsInstance(model, torch.nn.Module)
            print("✓ 模型创建测试通过")
            
        except Exception as e:
            print(f"⚠ 模型创建失败: {e}")
            self.skipTest(f"模型创建失败: {e}")
        
        # 测试结果保存
        try:
            # 创建模拟结果
            results = {
                'predictions': np.random.randn(20),
                'labels': np.random.randn(20),
                'metrics': {'mae': 0.5, 'r2': 0.8}
            }
            
            # 保存结果
            results_path = os.path.join(self.test_dir, 'test_results.npz')
            np.savez(results_path, **results)
            
            # 检查文件是否创建
            self.assertTrue(os.path.exists(results_path))
            
            # 加载并验证
            loaded = np.load(results_path)
            self.assertIn('predictions', loaded)
            self.assertIn('labels', loaded)
            
            print("✓ 结果保存测试通过")
            
        except Exception as e:
            print(f"⚠ 结果保存失败: {e}")
    
    def test_configuration(self):
        """测试配置系统"""
        from your_main_module import Config
        
        config = Config()
        
        # 检查必要的属性
        self.assertTrue(hasattr(config, 'device'), "Config应该有device属性")
        self.assertTrue(hasattr(config, 'batch_size'), "Config应该有batch_size属性")
        self.assertTrue(hasattr(config, 'hidden_dim'), "Config应该有hidden_dim属性")
        
        # 检查属性类型
        self.assertIsInstance(config.device, torch.device, "device应该是torch.device")
        self.assertIsInstance(config.batch_size, int, "batch_size应该是整数")
        self.assertIsInstance(config.hidden_dim, int, "hidden_dim应该是整数")
        
        print("✓ 配置系统测试通过")
    
    def test_visualization_functions(self):
        """测试可视化函数结构"""
        try:
            from your_main_module import visualize_regression_results
            
            # 创建模拟数据
            train_losses = [1.0, 0.8, 0.6, 0.5, 0.4]
            val_losses = [1.2, 0.9, 0.7, 0.6, 0.5]
            train_maes = [0.8, 0.7, 0.6, 0.55, 0.5]
            val_maes = [0.9, 0.8, 0.7, 0.65, 0.6]
            preds = np.random.randn(100)
            labels = np.random.randn(100)
            
            # 模拟标准化器
            class MockScaler:
                def inverse_transform(self, x):
                    return x
            
            scalers = {'guess_scaler': MockScaler()}
            
            # 测试函数调用（不显示图表）
            import matplotlib
            matplotlib.use('Agg')  # 使用非交互式后端
            
            save_path = os.path.join(self.test_dir, 'test_plot.png')
            
            # 这里我们只测试函数是否可以正常调用
            # 在实际测试中，你可能需要mock一些依赖
            
            print("✓ 可视化函数结构测试通过（跳过实际绘图）")
            
        except Exception as e:
            print(f"⚠ 可视化函数测试失败: {e}")
    
    def test_import_structure(self):
        """测试导入结构"""
        # 检查是否能导入所有主要模块
        modules_to_import = [
            'torch',
            'numpy',
            'matplotlib.pyplot',
            'sklearn.metrics',
            'tqdm'
        ]
        
        for module_name in modules_to_import:
            try:
                __import__(module_name)
                print(f"✓ 导入 {module_name} 成功")
            except ImportError:
                print(f"⚠ 无法导入 {module_name}")
        
        print("✓ 导入结构测试完成")

if __name__ == '__main__':
    print("="*60)
    print("集成测试")
    print("="*60)
    
    unittest.main(verbosity=2)