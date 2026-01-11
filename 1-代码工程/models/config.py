import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, roc_auc_score,
    precision_recall_curve, auc, mean_absolute_error, mean_squared_error,
    r2_score, accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef
)
from sklearn.preprocessing import StandardScaler

import os
import pickle
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class Config:
    """配置类"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = 'wordle_processed_data/'
    results_dir = './results/'
    model_dir = './models/'
    
    # 训练参数
    regression_epochs = 15
    classification_epochs = 15
    batch_size = 128
    
    # 模型参数
    hidden_dim = 64
    num_layers = 2
    dropout = 0.2
    
    # 颜色方案
    color_palette = ['#ab2428', '#fb8275', '#f79015', '#daa81c', '#115fa4', '#82c9ff']
    
    @classmethod
    def setup_dirs(cls):
        """创建必要的目录"""
        os.makedirs(cls.results_dir, exist_ok=True)
        os.makedirs(cls.model_dir, exist_ok=True)
        
        # 设置matplotlib颜色方案
        plt.rcParams['axes.prop_cycle'] = plt.cycler(color=cls.color_palette)
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
        plt.rcParams['axes.unicode_minus'] = False

# 初始化配置
config = Config()
config.setup_dirs()
print(f"Using device: {config.device}")