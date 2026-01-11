import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score

# 极简Transformer模型
class MiniTransformer(nn.Module):
    def __init__(self, input_dim=8, d_model=32, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.pos_encoder = nn.Module()
        self.pos_encoder.register_buffer('pe', self._positional_encoding(d_model, 100))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=64,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.regressor = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1)
        )
    
    def _positional_encoding(self, d_model, max_len):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def forward(self, x):
        x = self.input_projection(x)
        x = x + self.pos_encoder.pe[:, :x.size(1), :]
        x = self.transformer(x)
        x = x[:, -1, :]
        return self.regressor(x).squeeze()

# 训练函数
def train_transformer_simple(epochs=10):
    print("训练Transformer模型...")
    
    # 加载数据
    train_dataset = RegressionDataset(config.data_dir, mode='train')
    test_dataset = RegressionDataset(config.data_dir, mode='test')
    
    from torch.utils.data import DataLoader
    batch_size = 64
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size*2, shuffle=False)
    
    # 创建模型
    model = MiniTransformer(input_dim=train_dataset.input_dim).to(config.device)
    
    # 优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # 训练循环
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for batch in pbar:
            inputs = batch['input_features'].to(config.device)
            labels = batch['label'].squeeze().to(config.device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
    
    # 评估
    model.eval()
    preds, labels_list = [], []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch['input_features'].to(config.device)
            labels = batch['label'].squeeze().to(config.device)
            outputs = model(inputs)
            
            preds.extend(outputs.cpu().numpy())
            labels_list.extend(labels.cpu().numpy())
    
    # 反标准化
    if 'guess_scaler' in test_dataset.scalers:
        preds_orig = test_dataset.scalers['guess_scaler'].inverse_transform(
            np.array(preds).reshape(-1, 1)
        ).flatten()
        labels_orig = test_dataset.scalers['guess_scaler'].inverse_transform(
            np.array(labels_list).reshape(-1, 1)
        ).flatten()
    else:
        preds_orig = np.array(preds)
        labels_orig = np.array(labels_list)
    
    # 计算指标
    mae = mean_absolute_error(labels_orig, preds_orig)
    r2 = r2_score(labels_orig, preds_orig)
    
    print(f"Transformer结果: MAE={mae:.4f}, R²={r2:.4f}")
    
    return model, mae, r2, preds_orig, labels_orig

# 对比函数
def compare_with_lstm():
    print("对比LSTM与Transformer性能...")
    
    # 训练Transformer
    trans_model, trans_mae, trans_r2, trans_preds, trans_labels = train_transformer_simple(epochs=8)
    
    # 加载LSTM结果
    lstm_path = os.path.join(config.results_dir, 'regression_predictions.npz')
    if not os.path.exists(lstm_path):
        print("未找到LSTM结果")
        return trans_model, None
    
    lstm_data = np.load(lstm_path)
    
    # 加载标准化器
    scaler_path = os.path.join(config.data_dir, 'scalers.pkl')
    with open(scaler_path, 'rb') as f:
        scalers = pickle.load(f)
    
    # 计算LSTM指标
    if 'guess_scaler' in scalers:
        lstm_preds = scalers['guess_scaler'].inverse_transform(
            lstm_data['original_predictions'].reshape(-1, 1)
        ).flatten()
        lstm_labels = scalers['guess_scaler'].inverse_transform(
            lstm_data['original_labels'].reshape(-1, 1)
        ).flatten()
    else:
        lstm_preds = lstm_data['original_predictions']
        lstm_labels = lstm_data['original_labels']
    
    lstm_mae = mean_absolute_error(lstm_labels, lstm_preds)
    lstm_r2 = r2_score(lstm_labels, lstm_preds)
    
    # 打印对比
    print("\n" + "="*40)
    print("模型性能对比")
    print("="*40)
    print(f"{'模型':<15} {'MAE':<10} {'R²':<10}")
    print(f"{'-'*35}")
    print(f"{'LSTM':<15} {lstm_mae:<10.4f} {lstm_r2:<10.4f}")
    print(f"{'Transformer':<15} {trans_mae:<10.4f} {trans_r2:<10.4f}")
    
    # 简单可视化
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # MAE对比
    ax1.bar(['LSTM', 'Transformer'], [lstm_mae, trans_mae], 
            color=['#3498db', '#e74c3c'])
    ax1.set_ylabel('MAE')
    ax1.set_title('平均绝对误差对比')
    
    # R²对比
    ax2.bar(['LSTM', 'Transformer'], [lstm_r2, trans_r2],
            color=['#3498db', '#e74c3c'])
    ax2.set_ylabel('R² Score')
    ax2.set_title('决定系数对比')
    
    plt.tight_layout()
    save_path = os.path.join(config.results_dir, 'simple_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n图表已保存: {save_path}")
    
    # 保存对比结果
    results = {
        'lstm': {'mae': float(lstm_mae), 'r2': float(lstm_r2)},
        'transformer': {'mae': float(trans_mae), 'r2': float(trans_r2)}
    }
    
    import json
    with open(os.path.join(config.results_dir, 'comparison.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    return trans_model, results

# 运行
print("="*50)
transformer_model, comparison = compare_with_lstm()
if transformer_model:
    print("✓ Transformer对比实验完成")
print("="*50)