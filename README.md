# V10 Full Pipeline — 从零复现

## 前置要求

- Python 3.8+  
- PyTorch (推荐 CUDA 版本)
- NumPy, SciPy, scikit-learn

```bash
pip install torch numpy scipy scikit-learn
```

## 准备数据

将比赛提供的 5 个文件放在同一个目录下：

```
data_dir/
  Round1_Train_Pos.npy        # (2000, 3) 训练位置
  Round1_Train_Channel.npy    # (2000, 256, 4, 192) 训练信道
  Round1_Test_Pos.npy         # (500, 3) 测试位置
  Round1_Map.ply              # 点云
  Round1_Setup.json           # 基站位置等设置
```

## 一键运行

```bash
cd v10_full_pipeline
python run_full_pipeline.py --data-dir ../data_dir --device auto
```

所有中间结果保存在 `data_dir/v10_run/`，最终提交文件在 `data_dir/v10_run/submissions/`。

## 分步运行

如果某步失败，可以单独重跑：

```bash
# 步骤 1: 准备数据（划分训练/验证集，角度-时延变换）
python run_full_pipeline.py --data-dir ../data_dir --step prepare

# 步骤 2: 训练 v2 骨干网络
python run_full_pipeline.py --data-dir ../data_dir --step train-v2

# 步骤 3: 缓存 v2 预测 + 提取几何特征 + 拟合相位 + 拟合置信缩放
python run_full_pipeline.py --data-dir ../data_dir --step cache-all

# 步骤 4: 在 400 验证位置上评估
python run_full_pipeline.py --data-dir ../data_dir --step evaluate

# 步骤 5: 生成 6 个提交变体
python run_full_pipeline.py --data-dir ../data_dir --step submit
```

## 输出

### 验证结果

`v10_run/metrics_confidence-scale-v10-pointcloud-ridge-scale.json`

预期值：PAS ~0.743, PDP ~0.786, NMSE ~0.752, Composite ~0.726

### 提交文件

`v10_run/submissions/` 目录下 6 个变体：

| 文件 | 策略 |
|---|---|
| `A_v10_default.npy` | v10 原始（基准） |
| `B_no_scale.npy` | 去掉置信缩放（scale=1.0） |
| `C_ceil2.npy` | 放松 scale 天花板（ceil=2.0） |
| `D_no_floor.npy` | 去掉 scale 地板（floor=0.0） |
| `E_pure_idw.npy` | 纯 IDW k=8 + 共识相位对齐 + 独立拟合 |
| `F_ensemble.npy` | v10 + 纯 IDW 50/50 集成 |

## 目录结构

```
v10_full_pipeline/
  wireless_baseline/       # 核心库（所有算法实现）
  run_full_pipeline.py     # 主控脚本
  README.md                # 本文档
```

## 从另一台电脑迁移

1. 复制整个 `v10_full_pipeline/` 目录到新电脑
2. 将比赛数据放在某个目录
3. `pip install torch numpy scipy scikit-learn`
4. 运行上面的命令

## 注意事项

- 角度-时延变换步骤（step prepare）约需 2-3 分钟（CPU）
- v2 网络训练（step train-v2）约需 10-20 分钟（GPU）/ 30-60 分钟（CPU）
- 点云几何特征提取约需 1 分钟
- 测试集点云特征提取约需 1 分钟
- 总运行时间约 15-25 分钟（GPU）
