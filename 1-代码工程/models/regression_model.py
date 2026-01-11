class SimpleLSTMRegressor(nn.Module):
    """简单的LSTM回归模型"""
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # 回归头
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        
    def forward(self, x):
        # x: [batch_size, seq_len, input_dim]
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        output = self.regressor(last_output)
        return output.squeeze()

class RegressionDataset(Dataset):
    """回归数据集"""
    def __init__(self, data_dir, mode='train'):
        self.mode = mode
        
        print(f"Loading {mode} regression data...")
        
        # 加载数据
        self.X_guesses = np.load(os.path.join(data_dir, f'X_{mode}_window_guesses.npy'), 
                                 mmap_mode='r')
        self.X_patterns = np.load(os.path.join(data_dir, f'X_{mode}_window_patterns.npy'), 
                                  mmap_mode='r')
        self.X_success = np.load(os.path.join(data_dir, f'X_{mode}_window_success.npy'), 
                                 mmap_mode='r')
        self.X_time = np.load(os.path.join(data_dir, f'X_{mode}_window_time.npy'), 
                              mmap_mode='r')
        self.X_stats = np.load(os.path.join(data_dir, f'X_{mode}_player_stats.npy'), 
                               mmap_mode='r')
        
        # 加载标签
        self.y_guesses = np.load(os.path.join(data_dir, f'y_{mode}_guesses.npy'))
        self.y_success = np.load(os.path.join(data_dir, f'y_{mode}_success.npy'))
        
        print(f"Data shapes:")
        print(f"  Guesses: {self.X_guesses.shape}")
        print(f"  Patterns: {self.X_patterns.shape}")
        print(f"  Success: {self.X_success.shape}")
        print(f"  Time: {self.X_time.shape}")
        print(f"  Stats: {self.X_stats.shape}")
        
        # 加载标准化器
        with open(os.path.join(data_dir, 'scalers.pkl'), 'rb') as f:
            self.scalers = pickle.load(f)
        
        # 标准化时间特征
        if 'time_scaler' in self.scalers:
            original_shape = self.X_time.shape
            X_time_flat = self.X_time.reshape(-1, 1)
            X_time_scaled = self.scalers['time_scaler'].transform(X_time_flat)
            self.X_time = X_time_scaled.reshape(original_shape)
            print("✓ Time features standardized")
        
        # 标准化玩家统计
        if 'stats_scaler' in self.scalers:
            self.X_stats = self.scalers['stats_scaler'].transform(self.X_stats)
            print("✓ Player stats standardized")
        
        # 标准化猜测步数标签
        if 'guess_scaler' in self.scalers:
            self.y_guesses_original = self.y_guesses.copy()
            self.y_guesses = self.scalers['guess_scaler'].transform(
                self.y_guesses.reshape(-1, 1)
            ).flatten()
            print("✓ Guess labels standardized")
        else:
            self.y_guesses_original = self.y_guesses.copy()
            print("⚠️ No guess scaler found")
        
        # 只保留成功样本
        success_mask = (self.y_success == 1)
        print(f"\nBefore filtering: {len(self.y_success)} samples")
        print(f"Success samples: {np.sum(success_mask)} ({np.sum(success_mask)/len(self.y_success)*100:.1f}%)")
        
        # 过滤数据
        self.X_guesses = self.X_guesses[success_mask]
        self.X_patterns = self.X_patterns[success_mask]
        self.X_success = self.X_success[success_mask]
        self.X_time = self.X_time[success_mask]
        self.X_stats = self.X_stats[success_mask]
        self.y_guesses = self.y_guesses[success_mask]
        self.y_guesses_original = self.y_guesses_original[success_mask]
        
        print(f"\nAfter filtering: {len(self.y_guesses)} success samples")
        
        # 计算输入维度
        self.guess_dim = 1
        self.pattern_dim = self.X_patterns.shape[2] if len(self.X_patterns.shape) > 2 else 1
        self.input_dim = self.guess_dim + self.pattern_dim + 1 + 1
        print(f"Input dimension: {self.input_dim}")
    
    def __len__(self):
        return len(self.y_guesses)
    
    def __getitem__(self, idx):
        # 获取数据
        guesses = self.X_guesses[idx]
        patterns = self.X_patterns[idx]
        success_seq = self.X_success[idx]
        time_seq = self.X_time[idx]
        player_stats = self.X_stats[idx]
        label = self.y_guesses[idx]
        
        # 确保正确的形状
        guesses = guesses.reshape(-1, 1) if len(guesses.shape) == 0 else guesses.reshape(-1, 1)
        success_seq = success_seq.reshape(-1, 1) if len(success_seq.shape) == 0 else success_seq.reshape(-1, 1)
        time_seq = time_seq.reshape(-1, 1) if len(time_seq.shape) == 0 else time_seq.reshape(-1, 1)
        
        # 合并序列特征
        input_features = np.concatenate([guesses, patterns, success_seq, time_seq], axis=1)
        
        return {
            'input_features': torch.FloatTensor(input_features),
            'player_stats': torch.FloatTensor(player_stats),
            'label': torch.FloatTensor([label])
        }

def visualize_regression_results(train_losses, val_losses, train_maes, val_maes, 
                               final_preds, final_labels, scalers, save_path):
    """可视化回归结果（使用统一色卡和英文标题）"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. 训练和验证损失
    axes[0].plot(train_losses, label='Train Loss', marker='o', color=config.color_palette[0])
    axes[0].plot(val_losses, label='Val Loss', marker='s', color=config.color_palette[1])
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].set_title('Regression: Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. 训练和验证MAE
    axes[1].plot(train_maes, label='Train MAE', marker='o', color=config.color_palette[2])
    axes[1].plot(val_maes, label='Val MAE', marker='s', color=config.color_palette[3])
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE (standardized)')
    axes[1].set_title('Regression: Training & Validation MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 3. 真实值 vs 预测值散点图
    # 反标准化
    if 'guess_scaler' in scalers:
        final_preds_orig = scalers['guess_scaler'].inverse_transform(
            final_preds.reshape(-1, 1)
        ).flatten()
        final_labels_orig = scalers['guess_scaler'].inverse_transform(
            final_labels.reshape(-1, 1)
        ).flatten()
        
        mae = mean_absolute_error(final_labels_orig, final_preds_orig)
        r2 = r2_score(final_labels_orig, final_preds_orig)
        
        axes[2].scatter(final_labels_orig, final_preds_orig, 
                       alpha=0.3, s=10, color=config.color_palette[4])
        axes[2].plot([1, 6], [1, 6], '--', color='red', linewidth=2, label='Perfect Prediction')
        axes[2].set_xlabel('Actual Guesses')
        axes[2].set_ylabel('Predicted Guesses')
        axes[2].set_title(f'Regression: Actual vs Predicted\nMAE={mae:.3f}, R²={r2:.3f}')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        # 添加误差分布子图（小图）
        ax_inset = axes[2].inset_axes([0.6, 0.15, 0.35, 0.35])
        errors = final_preds_orig - final_labels_orig
        ax_inset.hist(errors, bins=30, color=config.color_palette[5], alpha=0.7, edgecolor='black')
        ax_inset.axvline(x=0, color='red', linestyle='--', linewidth=1)
        ax_inset.set_xlabel('Error')
        ax_inset.set_ylabel('Frequency')
        ax_inset.set_title(f'Error Distribution\nMean={np.mean(errors):.3f}')
        ax_inset.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✓ Regression visualization saved to: {save_path}")

def train_regression_model():
    """训练回归模型"""
    print("\n" + "="*60)
    print("TRAINING REGRESSION MODEL")
    print("="*60)
    
    try:
        # 加载数据
        train_dataset = RegressionDataset(config.data_dir, mode='train')
        test_dataset = RegressionDataset(config.data_dir, mode='test')
        
        print(f"\nTraining samples: {len(train_dataset):,}")
        print(f"Testing samples: {len(test_dataset):,}")
        
        # 检查样本
        sample = train_dataset[0]
        print(f"\nSample check:")
        print(f"  Input features shape: {sample['input_features'].shape}")
        print(f"  Label: {sample['label'].item():.4f}")
        
    except Exception as e:
        print(f"Data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size * 2,
        shuffle=False,
        num_workers=0
    )
    
    # 创建模型
    input_dim = train_dataset.input_dim
    model = SimpleLSTMRegressor(
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout
    ).to(config.device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.regression_epochs)
    
    # 训练循环
    best_mae = float('inf')
    train_losses, val_losses = [], []
    train_maes, val_maes = [], []
    
    for epoch in range(config.regression_epochs):
        model.train()
        epoch_loss = 0
        train_preds, train_labels = [], []
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.regression_epochs}')
        for batch in pbar:
            inputs = batch['input_features'].to(config.device)
            labels = batch['label'].squeeze().to(config.device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            train_preds.extend(outputs.detach().cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
        
        # 计算训练指标
        train_loss = epoch_loss / len(train_loader)
        train_mae = mean_absolute_error(train_labels, train_preds)
        train_losses.append(train_loss)
        train_maes.append(train_mae)
        
        # 验证
        model.eval()
        val_loss = 0
        val_preds, val_labels = [], []
        
        with torch.no_grad():
            for batch in test_loader:
                inputs = batch['input_features'].to(config.device)
                labels = batch['label'].squeeze().to(config.device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                val_preds.extend(outputs.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(test_loader)
        val_mae = mean_absolute_error(val_labels, val_preds)
        val_losses.append(val_loss)
        val_maes.append(val_mae)
        
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train Loss: {train_loss:.4f}, Train MAE: {train_mae:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val MAE: {val_mae:.4f}")
        
        # 保存最佳模型
        if val_mae < best_mae:
            best_mae = val_mae
            model_path = os.path.join(config.model_dir, 'best_regressor.pth')
            torch.save(model.state_dict(), model_path)
            print(f"  ✓ Saved best model, MAE: {best_mae:.4f}")
        
        scheduler.step()
    
    # 加载最佳模型
    model_path = os.path.join(config.model_dir, 'best_regressor.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print("\n✓ Loaded best regression model")
    
    # 最终评估
    model.eval()
    final_preds_normalized, final_labels_normalized = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch['input_features'].to(config.device)
            labels = batch['label'].squeeze().to(config.device)
            outputs = model(inputs)
            
            final_preds_normalized.extend(outputs.cpu().numpy())
            final_labels_normalized.extend(labels.cpu().numpy())
    
    final_preds_normalized = np.array(final_preds_normalized)
    final_labels_normalized = np.array(final_labels_normalized)
    
    # 反标准化并计算指标
    if 'guess_scaler' in test_dataset.scalers:
        final_preds = test_dataset.scalers['guess_scaler'].inverse_transform(
            final_preds_normalized.reshape(-1, 1)
        ).flatten()
        final_labels = test_dataset.scalers['guess_scaler'].inverse_transform(
            final_labels_normalized.reshape(-1, 1)
        ).flatten()
        
        mae = mean_absolute_error(final_labels, final_preds)
        mse = mean_squared_error(final_labels, final_preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(final_labels, final_preds)
        
        print("\n" + "="*50)
        print("REGRESSION MODEL FINAL RESULTS (Original Scale):")
        print("="*50)
        print(f"MAE: {mae:.4f} guesses")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f} guesses")
        print(f"R²: {r2:.4f}")
        print(f"Relative Error: {mae/3.5*100:.1f}% (based on average 3.5 guesses)")
        
        # 步数分析
        print("\nError Analysis by Guess Count:")
        for step in range(1, 7):
            step_mask = (np.round(final_labels) == step)
            if np.any(step_mask):
                step_preds = final_preds[step_mask]
                step_labels = final_labels[step_mask]
                step_mae = mean_absolute_error(step_labels, step_preds)
                count = np.sum(step_mask)
                percentage = count / len(final_labels) * 100
                print(f"  {step} guesses: MAE={step_mae:.4f}, Samples={count} ({percentage:.1f}%)")
        
        # 可视化
        save_path = os.path.join(config.results_dir, 'regression_results.png')
        visualize_regression_results(train_losses, val_losses, train_maes, val_maes,
                                   final_preds_normalized, final_labels_normalized,
                                   test_dataset.scalers, save_path)
        
        # 保存预测结果
        save_path = os.path.join(config.results_dir, 'regression_predictions.npz')
        np.savez(save_path,
                 predictions=final_preds_normalized,
                 labels=final_labels_normalized,
                 train_losses=np.array(train_losses),
                 val_losses=np.array(val_losses),
                 train_maes=np.array(train_maes),
                 val_maes=np.array(val_maes),
                 original_predictions=final_preds,
                 original_labels=final_labels)
        print(f"\n✓ Predictions saved to: {save_path}")
        
        return model, final_preds, final_labels, {
            'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2,
            'train_losses': train_losses, 'val_losses': val_losses
        }
    
    else:
        print("⚠️ Cannot inverse transform, using normalized data")
        return model, final_preds_normalized, final_labels_normalized, None

print("\n" + "="*60)
print("STEP 1: REGRESSION MODEL TRAINING")
print("="*60)
reg_model, reg_preds, reg_labels, reg_metrics = train_regression_model()