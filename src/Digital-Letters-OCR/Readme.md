```txt
        Input Image [B, 3, 64, W]
            ↓
        ============ CNN Feature Extraction ============
        Conv1 + ReLU + MaxPool(2,1) → [B, 64, 32, W]
            ↓
        Conv2 + ReLU + MaxPool(2,1) → [B, 128, 16, W]
            ↓
        Conv3 + BN + ReLU → [B, 256, 16, W]
            ↓
        Conv4 + ReLU + MaxPool(2,1) → [B, 256, 8, W]
            ↓
        Conv5 + BN + ReLU → [B, 512, 8, W]
            ↓
        Conv6 + ReLU + MaxPool(2,1) → [B, 512, 4, W]
            ↓
        Conv7 + BN + ReLU + Conv(k=2,s=2,w=2) + MaxPool(2,1) → [B, 512, 2, W/2]
            ↓
        Squeeze height → [B, 512, W/2]
            ↓
        ============ RNN Sequence Modeling ============
        BiLSTM (2 layers, hidden=256, dropout=0.4)
            ↓
        [B, 512, W/2] → BiLSTM → [B, 512, W/2]
            ↓
        ============ Classification Output ============
        FC(512 → 63) → [B, W/2, 63]
            ↓
        Permute → [W/2, B, 63]  (Format required for CTC)
            ↓
        Log Softmax
            ↓
        CTC Loss + Decoding
```