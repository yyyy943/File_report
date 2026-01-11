class ClassificationDataset(Dataset):
    """分类数据集"""
    def __init__(self, data_dir, mode='train'):
        self.mode = mode
        
        print(f"Loading {mode} classification data...")
        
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
        self.y_success = np.load(os.path.join(data_dir, f'y_{mode}_success.npy')).astype(int)
        
        print(f"Data shapes:")
        print(f"  Guesses: {self.X_guesses.shape}")
        print(f"  Patterns: {self.X_patterns.shape}")
        print(f"  Success: {self.X_success.shape}")
        print(f"  Time: {self.X_time.shape}")
        print(f"  Stats: {self.X_stats.shape}")
        
        # 加载标准化器
        try:
            with open(os.path.join(data_dir, 'scalers.pkl'), 'rb') as f:
                self.scalers = pickle.load(f)
            
            # 标准化时间特征
            if 'time_scaler' in self.scalers:
                self.X_time = self.scalers['time_scaler'].transform(self.X_time)
                print("✓ Time features standardized")
            
            # 标准化玩家统计
            if 'stats_scaler' in self.scalers:
                self.X_stats = self.scalers['stats_scaler'].transform(self.X_stats)
                print("✓ Player stats standardized")
                
        except Exception as e:
            print(f"Standardization error: {e}")
            self.scalers = {}
        
        print(f"\n{mode} data statistics:")
        print(f"  Total samples: {len(self.y_success):,}")
        print(f"  Success samples: {np.sum(self.y_success == 1):,} ({np.mean(self.y_success == 1)*100:.2f}%)")
        print(f"  Failure samples: {np.sum(self.y_success == 0):,} ({np.mean(self.y_success == 0)*100:.2f}%)")
    
    def __len__(self):
        return len(self.y_success)
    
    def __getitem__(self, idx):
        # 获取数据
        guesses = self.X_guesses[idx]
        patterns = self.X_patterns[idx]
        success_seq = self.X_success[idx]
        time_seq = self.X_time[idx]
        player_stats = self.X_stats[idx]
        
        # 确保正确的形状
        guesses = guesses.reshape(-1, 1)
        success_seq = success_seq.reshape(-1, 1)
        time_seq = time_seq.reshape(-1, 1)
        
        # 合并所有序列特征: (5, 1) + (5, 5) + (5, 1) + (5, 1) = (5, 8)
        input_features = np.concatenate([guesses, patterns, success_seq, time_seq], axis=1)
        
        return {
            'input_features': torch.FloatTensor(input_features),
            'player_stats': torch.FloatTensor(player_stats),
            'label': torch.LongTensor([self.y_success[idx]])
        }

class LSTMClassifier(nn.Module):
    """LSTM分类器"""
    def __init__(self, input_dim=8, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        
        # LSTM编码器
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2)
        )
        
    def forward(self, x):
        # x: [batch_size, seq_len=5, input_dim=8]
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        logits = self.classifier(last_output)
        return logits

class FocalLoss(nn.Module):
    """焦点损失函数，处理不平衡数据"""
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

def visualize_classification_results(train_losses, val_losses, train_accs, val_accs,
                                   train_f1s, val_f1s, labels, preds, probs, save_path):
    """可视化分类结果（使用统一色卡和英文标题）"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 训练和验证损失
    axes[0, 0].plot(train_losses, label='Train Loss', color=config.color_palette[0], linewidth=2)
    axes[0, 0].plot(val_losses, label='Val Loss', color=config.color_palette[1], linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Focal Loss')
    axes[0, 0].set_title('Classification: Training & Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 训练和验证准确率
    axes[0, 1].plot(train_accs, label='Train Accuracy', color=config.color_palette[2], linewidth=2)
    axes[0, 1].plot(val_accs, label='Val Accuracy', color=config.color_palette[3], linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Classification: Training & Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 训练和验证F1分数
    axes[0, 2].plot(train_f1s, label='Train F1', color=config.color_palette[4], linewidth=2)
    axes[0, 2].plot(val_f1s, label='Val F1', color=config.color_palette[5], linewidth=2)
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('F1 Score')
    axes[0, 2].set_title('Classification: Training & Validation F1 Score')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 混淆矩阵
    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Failure', 'Success'], 
                yticklabels=['Failure', 'Success'], 
                ax=axes[1, 0])
    axes[1, 0].set_xlabel('Predicted Label')
    axes[1, 0].set_ylabel('True Label')
    axes[1, 0].set_title('Classification: Confusion Matrix')
    
    # 5. ROC曲线
    fpr, tpr, _ = roc_curve(labels, probs)
    auc_score = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0
    
    axes[1, 1].plot(fpr, tpr, color=config.color_palette[0], lw=2.5,
                    label=f'AUC = {auc_score:.3f}')
    axes[1, 1].plot([0, 1], [0, 1], '--', color='gray', lw=2)
    axes[1, 1].set_xlim([0.0, 1.0])
    axes[1, 1].set_ylim([0.0, 1.05])
    axes[1, 1].set_xlabel('False Positive Rate')
    axes[1, 1].set_ylabel('True Positive Rate')
    axes[1, 1].set_title('Classification: ROC Curve')
    axes[1, 1].legend(loc="lower right")
    axes[1, 1].grid(True, alpha=0.3)
    
    # 6. 预测概率分布
    success_probs = [probs[i] for i in range(len(probs)) if labels[i] == 1]
    fail_probs = [probs[i] for i in range(len(probs)) if labels[i] == 0]
    
    axes[1, 2].hist(success_probs, bins=30, alpha=0.6, label=f'Success (n={len(success_probs):,})', 
                   color='green', density=True)
    axes[1, 2].hist(fail_probs, bins=30, alpha=0.6, label=f'Failure (n={len(fail_probs):,})', 
                   color='red', density=True)
    axes[1, 2].set_xlabel('Predicted Probability of Success')
    axes[1, 2].set_ylabel('Density')
    axes[1, 2].set_title('Classification: Prediction Probability Distribution')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle('Classification Model: Comprehensive Results', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✓ Classification visualization saved to: {save_path}")

def train_classification_model():
    """训练分类模型"""
    print("\n" + "="*60)
    print("TRAINING CLASSIFICATION MODEL")
    print("="*60)
    
    # 加载数据
    train_dataset = ClassificationDataset(config.data_dir, mode='train')
    test_dataset = ClassificationDataset(config.data_dir, mode='test')
    
    # 检查一个样本
    sample = train_dataset[0]
    print(f"\nSample check:")
    print(f"  Input features shape: {sample['input_features'].shape}")
    print(f"  Label: {sample['label'].item()}")
    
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
    model = LSTMClassifier(
        input_dim=8,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout
    ).to(config.device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 损失函数和优化器
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.classification_epochs)
    
    # 训练循环
    best_auc = 0
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    train_f1s, val_f1s = [], []
    
    for epoch in range(config.classification_epochs):
        model.train()
        epoch_loss = 0
        train_preds, train_labels = [], []
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.classification_epochs}')
        for batch in pbar:
            inputs = batch['input_features'].to(config.device)
            labels = batch['label'].squeeze().to(config.device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
        
        # 计算训练指标
        train_loss = epoch_loss / len(train_loader)
        train_accuracy = accuracy_score(train_labels, train_preds)
        train_f1 = f1_score(train_labels, train_preds, zero_division=0)
        
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        train_f1s.append(train_f1)
        
        # 验证
        model.eval()
        val_loss = 0
        val_preds, val_labels = [], []
        val_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                inputs = batch['input_features'].to(config.device)
                labels = batch['label'].squeeze().to(config.device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                probs = F.softmax(outputs, dim=1)[:, 1]
                
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
                val_probs.extend(probs.cpu().numpy())
        
        val_loss /= len(test_loader)
        val_accuracy = accuracy_score(val_labels, val_preds)
        val_precision = precision_score(val_labels, val_preds, zero_division=0)
        val_recall = recall_score(val_labels, val_preds, zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, zero_division=0)
        val_auc = roc_auc_score(val_labels, val_probs) if len(np.unique(val_labels)) > 1 else 0
        
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        val_f1s.append(val_f1)
        
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}, Train F1: {train_f1:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Val F1: {val_f1:.4f}")
        print(f"  Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}")
        print(f"  Val AUC: {val_auc:.4f}")
        
        # 保存最佳模型
        if val_auc > best_auc:
            best_auc = val_auc
            model_path = os.path.join(config.model_dir, 'best_classifier.pth')
            torch.save(model.state_dict(), model_path)
            print(f"  ✓ Saved best model, AUC: {best_auc:.4f}")
        
        scheduler.step()
        
        # 早停检查
        if epoch > 5 and val_f1s[-1] < np.mean(val_f1s[-6:-1]):
            print(f"  ⚠️ Early stopping triggered, stopping training")
            break
    
    # 加载最佳模型
    model_path = os.path.join(config.model_dir, 'best_classifier.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print("\n✓ Loaded best classification model")
    
    # 最终评估
    model.eval()
    final_preds, final_labels, final_probs = [], [], []
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch['input_features'].to(config.device)
            labels = batch['label'].squeeze().to(config.device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)[:, 1]
            
            final_preds.extend(preds.cpu().numpy())
            final_labels.extend(labels.cpu().numpy())
            final_probs.extend(probs.cpu().numpy())
    
    # 计算详细指标
    print("\n" + "="*60)
    print("CLASSIFICATION MODEL FINAL RESULTS:")
    print("="*60)
    
    final_accuracy = accuracy_score(final_labels, final_preds)
    final_precision = precision_score(final_labels, final_preds, zero_division=0)
    final_recall = recall_score(final_labels, final_preds, zero_division=0)
    final_f1 = f1_score(final_labels, final_preds, zero_division=0)
    final_auc = roc_auc_score(final_labels, final_probs) if len(np.unique(final_labels)) > 1 else 0
    final_mcc = matthews_corrcoef(final_labels, final_preds)
    
    print(f"Test samples: {len(final_labels):,}")
    print(f"Accuracy: {final_accuracy:.4f}")
    print(f"Precision: {final_precision:.4f}")
    print(f"Recall: {final_recall:.4f}")
    print(f"F1 Score: {final_f1:.4f}")
    print(f"AUC-ROC: {final_auc:.4f}")
    print(f"MCC: {final_mcc:.4f}")
    
    # 分类报告
    print("\nDetailed classification report:")
    print(classification_report(final_labels, final_preds, target_names=['Failure', 'Success']))
    
    # 混淆矩阵
    cm = confusion_matrix(final_labels, final_preds)
    print(f"\nConfusion Matrix:")
    print(f"                Predicted")
    print(f"                Failure   Success")
    print(f"Actual Failure   {cm[0,0]:6d}     {cm[0,1]:6d}")
    print(f"Actual Success   {cm[1,0]:6d}     {cm[1,1]:6d}")
    
    # 可视化
    save_path = os.path.join(config.results_dir, 'classification_results.png')
    visualize_classification_results(train_losses, val_losses, train_accuracies, val_accuracies,
                                   train_f1s, val_f1s, final_labels, final_preds, final_probs, save_path)
    
    # 保存预测结果
    save_path = os.path.join(config.results_dir, 'classification_predictions.npz')
    np.savez(save_path,
             predictions=np.array(final_preds),
             labels=np.array(final_labels),
             probabilities=np.array(final_probs),
             train_losses=np.array(train_losses),
             val_losses=np.array(val_losses),
             train_accs=np.array(train_accuracies),
             val_accs=np.array(val_accuracies),
             train_f1s=np.array(train_f1s),
             val_f1s=np.array(val_f1s))
    print(f"\n✓ Predictions saved to: {save_path}")
    
    return model, final_probs, final_labels, {
        'accuracy': final_accuracy,
        'precision': final_precision,
        'recall': final_recall,
        'f1': final_f1,
        'auc': final_auc,
        'mcc': final_mcc,
        'train_losses': train_losses,
        'val_losses': val_losses
    }

print("\n" + "="*60)
print("STEP 2: CLASSIFICATION MODEL TRAINING")
print("="*60)
cls_model, cls_probs, cls_labels, cls_metrics = train_classification_model()