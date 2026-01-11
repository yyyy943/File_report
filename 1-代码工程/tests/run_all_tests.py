#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行所有单元测试
"""

import unittest
import sys
import os

# 添加当前目录到路径
sys.path.append('.')

def run_all_tests():
    """运行所有测试"""
    print("="*60)
    print("运行Wordle项目单元测试套件")
    print("="*60)
    
    # 发现并运行所有测试
    test_dir = '.'
    test_suite = unittest.TestLoader().discover(test_dir, pattern='test_*.py')
    
    # 运行测试
    test_runner = unittest.TextTestRunner(verbosity=2, failfast=False)
    result = test_runner.run(test_suite)
    
    # 打印总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    print(f"运行测试: {result.testsRun}")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    
    if result.failures:
        print("\n失败详情:")
        for test, traceback in result.failures:
            print(f"\n{test}:")
            print(traceback)
    
    if result.errors:
        print("\n错误详情:")
        for test, traceback in result.errors:
            print(f"\n{test}:")
            print(traceback)
    
    # 返回退出码
    return 0 if result.wasSuccessful() else 1

if __name__ == '__main__':
    sys.exit(run_all_tests())