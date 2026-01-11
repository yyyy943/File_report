#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型结构单元测试
测试模型是否正确构建和前向传播
"""

import unittest
import torch
import numpy as np
import sys
import os

sys.path.append('.')

class TestModels(unittest.TestCase):
    """测试模型结构"""
    
    def setUp(self):
        """测试前设置"""
        # 导入你的模型类
        from your_main_module import (
            SimpleLSTMRegressor, 
            LSTMClassifier,
            SimpleTransformerRegressor,
            Config
        )
        
        self.config = Config()
        self.config.device = torch.device('cpu')  # 测试时使用CPU
        
        # 模型参数
        self.input_dim = 8
        self.seq_len = 5
        self.batch_size = 4
        
    def test_lstm_regressor_creation(self):
        """测试LSTM回归器创建"""
        model = SimpleLSTMRegressor(
            input_dim=self.input_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout
        ).to(self.config.device)
        
        # 检查模型类型
        self.assertIsInstance(model, torch.nn.Module)
        
        # 测试前向传播
        test_input = torch.randn(self.batch_size, self.seq_len, self.input_dim)
        output = model(test_input)
        
        # 检查输出形状
        self.assertEqual(output.shape, torch.Size([self.batch_size]),
                        f"输出形状应该是 [{self.batch_size}]，但得到 {output.shape}")
        
        # 检查参数数量
        param_count = sum(p.numel() for p in model.parameters())
        print(f"LSTM回归器参数数量: {param_count:,}")
        self.assertGreater(param_count, 1000, "模型参数应该足够多")
        
        print("✓ LSTM回归器测试通过")
    
    def test_lstm_classifier_creation(self):
        """测试LSTM分类器创建"""
        model = LSTMClassifier(
            input_dim=self.input_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            dropout=self.config.dropout
        ).to(self.config.device)
        
        # 测试前向传播
        test_input = torch.randn(self.batch_size, self.seq_len, self.input_dim)
        output = model(test_input)
        
        # 检查输出形状（二分类，所以是2）
        self.assertEqual(output.shape, torch.Size([self.batch_size, 2]),
                        f"输出形状应该是 [{self.batch_size}, 2]，但得到 {output.shape}")
        
        # 检查是否可以计算概率
        probs = torch.softmax(output, dim=1)
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(self.batch_size)),
                       "概率和应该为1")
        
        print("✓ LSTM分类器测试通过")
    
    def test_transformer_regressor_creation(self):
        """测试Transformer回归器创建"""
        # 尝试导入Transformer模型
        try:
            from your_main_module import SimpleTransformerRegressor
            
            model = SimpleTransformerRegressor(
                input_dim=self.input_dim,
                d_model=32,
                nhead=4,
                num_layers=2,
                dropout=0.1
            ).to(self.config.device)
            
            # 测试前向传播
            test_input = torch.randn(self.batch_size, self.seq_len, self.input_dim)
            output = model(test_input)
            
            self.assertEqual(output.shape, torch.Size([self.batch_size]),
                            f"输出形状应该是 [{self.batch_size}]，但得到 {output.shape}")
            
            print("✓ Transformer回归器测试通过")
            
        except ImportError:
            print("⚠ 跳过Transformer测试（未找到模型定义）")
            self.skipTest("Transformer模型未定义")
    
    def test_model_device(self):
        """测试模型设备设置"""
        model = SimpleLSTMRegressor(input_dim=self.input_dim).to(self.config.device)
        
        # 检查所有参数都在正确设备上
        for param in model.parameters():
            self.assertEqual(param.device, self.config.device,
                           "模型参数应该在指定设备上")
        
        print("✓ 模型设备设置测试通过")
    
    def test_model_training_mode(self):
        """测试模型训练/评估模式切换"""
        model = SimpleLSTMRegressor(input_dim=self.input_dim)
        
        # 初始应该是训练模式
        self.assertTrue(model.training, "初始应该是训练模式")
        
        # 切换到评估模式
        model.eval()
        self.assertFalse(model.training, "切换到评估模式后应该是False")
        
        # 切换回训练模式
        model.train()
        self.assertTrue(model.training, "切换回训练模式后应该是True")
        
        print("✓ 模型模式切换测试通过")
    
    def test_model_parameters_grad(self):
        """测试模型参数梯度"""
        model = SimpleLSTMRegressor(input_dim=self.input_dim).to(self.config.device)
        
        # 检查所有可训练参数都有requires_grad=True
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.assertGreater(len(trainable_params), 0, "应该有可训练参数")
        
        # 测试梯度计算
        test_input = torch.randn(self.batch_size, self.seq_len, self.input_dim,
                               requires_grad=False).to(self.config.device)
        target = torch.randn(self.batch_size).to(self.config.device)
        
        output = model(test_input)
        loss = torch.nn.functional.mse_loss(output, target)
        loss.backward()
        
        # 检查梯度是否计算
        for param in trainable_params:
            self.assertIsNotNone(param.grad, f"参数 {param.shape} 应该有梯度")
            self.assertFalse(torch.all(param.grad == 0), "梯度不应该全为零")
        
        print("✓ 模型梯度计算测试通过")
    
    def test_model_save_load(self):
        """测试模型保存和加载"""
        import tempfile
        import os
        
        # 创建原始模型
        model1 = SimpleLSTMRegressor(input_dim=self.input_dim)
        
        # 进行一次前向传播改变参数
        test_input = torch.randn(self.batch_size, self.seq_len, self.input_dim)
        _ = model1(test_input)
        
        # 保存模型
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as tmp:
            torch.save(model1.state_dict(), tmp.name)
            
            # 创建新模型
            model2 = SimpleLSTMRegressor(input_dim=self.input_dim)
            
            # 加载保存的权重
            model2.load_state_dict(torch.load(tmp.name))
            
            # 检查两个模型的参数是否相同
            for (name1, param1), (name2, param2) in zip(
                model1.named_parameters(), model2.named_parameters()):
                self.assertTrue(torch.allclose(param1, param2, rtol=1e-5),
                              f"参数 {name1} 在保存/加载后不一致")
        
        # 清理临时文件
        os.unlink(tmp.name)
        
        print("✓ 模型保存加载测试通过")

if __name__ == '__main__':
    print("="*60)
    print("模型结构单元测试")
    print("="*60)
    
    unittest.main(verbosity=2)