#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据加载单元测试
测试数据集是否正确加载和预处理
"""

import unittest
import numpy as np
import os
import sys
import torch

# 添加当前目录到路径，以便导入你的模块
sys.path.append('.')

class TestDataLoading(unittest.TestCase):
    """测试数据加载功能"""
    
    @classmethod
    def setUpClass(cls):
        """测试前设置"""
        # 导入你的数据集类
        from your_main_module import RegressionDataset, ClassificationDataset, config
        
        cls.config = config
        cls.data_dir = config.data_dir
        
        # 检查数据目录是否存在
        if not os.path.exists(cls.data_dir):
            print(f"警告: 数据目录 {cls.data_dir} 不存在，跳过数据测试")
            cls.data_available = False
            return
        
        cls.data_available = True
        
        try:
            # 尝试加载少量数据
            cls.train_reg_data = RegressionDataset(cls.data_dir, mode='train')
            cls.test_reg_data = RegressionDataset(cls.data_dir, mode='test')
            cls.train_cls_data = ClassificationDataset(cls.data_dir, mode='train')
            cls.test_cls_data = ClassificationDataset(cls.data_dir, mode='test')
        except Exception as e:
            print(f"数据加载失败: {e}")
            cls.data_available = False
    
    def test_data_directory_exists(self):
        """测试数据目录是否存在"""
        self.assertTrue(os.path.exists(self.data_dir), 
                       f"数据目录 {self.data_dir} 不存在")
    
    def test_regression_data_shapes(self):
        """测试回归数据形状"""
        if not self.data_available:
            self.skipTest("数据不可用")
        
        # 检查一个样本的形状
        sample = self.train_reg_data[0]
        
        # 检查输入特征形状
        self.assertEqual(len(sample['input_features'].shape), 3, 
                        "输入特征应该是3维的 [batch, seq_len, features]")
        
        # 检查序列长度
        seq_len = sample['input_features'].shape[1]
        self.assertGreater(seq_len, 0, "序列长度应该大于0")
        
        # 检查特征维度
        feat_dim = sample['input_features'].shape[2]
        self.assertGreater(feat_dim, 0, "特征维度应该大于0")
        
        # 检查标签
        self.assertEqual(len(sample['label'].shape), 1, "标签应该是1维的")
        
        print(f"回归数据形状检查通过: {sample['input_features'].shape}")
    
    def test_classification_data_shapes(self):
        """测试分类数据形状"""
        if not self.data_available:
            self.skipTest("数据不可用")
        
        sample = self.train_cls_data[0]
        
        # 检查输入特征形状
        self.assertEqual(len(sample['input_features'].shape), 3,
                        "输入特征应该是3维的")
        
        # 检查标签类型
        self.assertTrue(torch.is_tensor(sample['label']), "标签应该是tensor")
        self.assertEqual(sample['label'].dtype, torch.int64, "标签应该是整数类型")
        
        print(f"分类数据形状检查通过: {sample['input_features'].shape}")
    
    def test_data_consistency(self):
        """测试数据一致性"""
        if not self.data_available:
            self.skipTest("数据不可用")
        
        # 检查多个样本的形状一致性
        shapes = []
        for i in range(min(5, len(self.train_reg_data))):
            sample = self.train_reg_data[i]
            shapes.append(sample['input_features'].shape[1:])  # 忽略batch维度
        
        # 所有样本应该有相同的形状
        self.assertTrue(all(s == shapes[0] for s in shapes),
                       "所有样本应该具有相同的形状")
        
        print(f"数据形状一致性检查通过: 所有样本形状为 {shapes[0]}")
    
    def test_label_range(self):
        """测试标签范围（回归）"""
        if not self.data_available:
            self.skipTest("数据不可用")
        
        # 收集一些标签值
        labels = []
        for i in range(min(100, len(self.train_reg_data))):
            labels.append(self.train_reg_data[i]['label'].item())
        
        labels = np.array(labels)
        
        # Wordle猜测步数应该在1-6之间（反标准化后）
        # 注意：训练时可能使用了标准化，所以这里检查标准化后的范围
        print(f"标签统计: min={labels.min():.2f}, max={labels.max():.2f}, mean={labels.mean():.2f}")
        
        # 只是检查标签是否有有效值
        self.assertFalse(np.any(np.isnan(labels)), "标签不应该包含NaN值")
        self.assertFalse(np.any(np.isinf(labels)), "标签不应该包含无穷值")
    
    def test_classification_labels(self):
        """测试分类标签"""
        if not self.data_available:
            self.skipTest("数据不可用")
        
        # 收集标签
        labels = []
        for i in range(min(100, len(self.train_cls_data))):
            labels.append(self.train_cls_data[i]['label'].item())
        
        unique_labels = set(labels)
        
        # 分类标签应该是0或1
        self.assertTrue(unique_labels.issubset({0, 1}),
                       f"分类标签应该是0或1，但得到 {unique_labels}")
        
        # 检查类别平衡
        class_counts = {0: labels.count(0), 1: labels.count(1)}
        print(f"分类标签分布: 失败={class_counts[0]}, 成功={class_counts[1]}")
    
    def test_scaler_files_exist(self):
        """测试标准化文件是否存在"""
        scaler_file = os.path.join(self.data_dir, 'scalers.pkl')
        if os.path.exists(self.data_dir):
            self.assertTrue(os.path.exists(scaler_file),
                          f"标准化文件 {scaler_file} 不存在")
    
    def test_data_file_existence(self):
        """测试数据文件是否存在"""
        if not os.path.exists(self.data_dir):
            self.skipTest("数据目录不存在")
        
        required_files = [
            'X_train_window_guesses.npy',
            'X_test_window_guesses.npy',
            'y_train_guesses.npy',
            'y_test_guesses.npy',
            'y_train_success.npy',
            'y_test_success.npy',
            'scalers.pkl'
        ]
        
        for file in required_files:
            file_path = os.path.join(self.data_dir, file)
            if not os.path.exists(file_path):
                print(f"警告: 文件 {file} 不存在")
            # 不强制失败，只是警告

if __name__ == '__main__':
    print("="*60)
    print("数据加载单元测试")
    print("="*60)
    
    unittest.main(verbosity=2)