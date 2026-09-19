```txt
                         Input (GIF frame sequence)
                         │
   ┌─────────────────────┴──────────────────────────────────────────┐
   │  USE_ALIGN=True (General, Recommended)                         │ 
   │  Raw grayscale frame sequence [B, 1, T, H, W]                  │  Hand-crafted channel stacking [B, C, H, W]
   │      ↓                                                         │        C = NUM_FRAMES frames
   │  TemporalAlign3D Pre-3D Temporal Aggregation                   │        + (frame[t]-frame[t-2]) temporal diff
   │  Conv3d(1→8, k=3×3×3) + BN + ReLU                              │        + mean/variance channels (stack_diff)
   │    ↓                                                           │      ↓
   │  Conv3d(8→8, k=3, stride t_down) + BN + ReLU                   │  Directly into CNN (below, nc=C)
   │    ↓ Temporal dimension merged into channels                   │
   │  [B, 8*ceil(T/t_down), H, W]                                   │
   └─────────────────────┬──────────────────────────────────────────┘
                         ↓
        ============ CNN Feature Extraction (7 Conv blocks ±BN+ReLU+MaxPool) ============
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
        Conv7 + BN + ReLU + Conv(k=2,s=2,w=2) + MaxPool(2,1) → [B, 512, 1, W/2]
            ↓
        Squeeze height + Dropout → [B, 512, W/2]
            ↓
        ============ RNN Sequence Modeling ============
        BiLSTM (2 layers, hidden=256, dropout=0.4)
            ↓
        [B, 512, W/2] → BiLSTM → [T=B, 512, W/2] → embed → nclass
            ↓
        ============ CTC Decoding ============
        Log Softmax → CTC Loss (variable length, supports random 3-6 characters)

```