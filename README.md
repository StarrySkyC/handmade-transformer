# Handmade Transformer

一个手工实现的Transformer模型，用于机器翻译任务，支持各种消融实验以深入理解Transformer架构的关键组件。

## 项目概述

本项目从头实现了完整的Transformer架构，包括编码器-解码器结构、多头注意力机制、位置编码、前馈网络等核心组件。项目使用IWSLT2017英语-德语翻译数据集进行训练和评估，支持多种消融实验配置，帮助理解Transformer架构中各组件的重要性。

### 主要特点

- 完整实现标准Transformer架构（Vaswani et al., 2017）
- 支持多种消融实验（无位置编码、单头注意力、无残差连接）
- 使用IWSLT2017英语-德语数据集
- 集成T5-small分词器
- 包含BLEU评估指标
- 训练过程可视化
- 支持CPU和GPU训练

## 项目结构

```
./handmade-transformer/
├── src/                  # 源代码目录
│   ├── model.py          # Transformer模型实现
│   ├── data.py           # 数据加载与预处理
│   ├── train.py          # 训练和验证脚本
│   └── utils.py          # 工具函数
├── scripts/              # 运行脚本
│   └── run.sh            # 批量运行实验脚本
├── results/              # 实验结果目录
│   ├── best_model_*.pth  # 训练好的模型权重
│   ├── curves_*.png      # 训练曲线
│   └── logs/             # 训练日志
└── requirements.txt      # 项目依赖
```

## 模型实现

### 核心组件

- **ScaledDotProductAttention**: 实现缩放点积注意力机制
- **MultiHeadAttention**: 多头注意力实现，将查询、键、值映射到多个子空间
- **PositionWiseFFN**: 位置前馈网络，对每个位置独立应用两个线性变换
- **EncoderLayer**: 编码器层，包含自注意力和前馈网络
- **DecoderLayer**: 解码器层，包含掩码自注意力、编码器-解码器注意力和前馈网络
- **Transformer**: 完整模型，集成编码器和解码器

### 关键特性

- 支持可配置的模型维度、层数、注意力头数
- 实现位置编码（使用正弦和余弦函数）
- 支持多种掩码机制（填充掩码和未来信息掩码）
- 包含推理时的贪婪解码
- 支持消融实验配置

## 数据处理

- 使用HuggingFace datasets加载IWSLT2017数据集
- 支持T5-small分词器
- 自动创建填充掩码和未来信息掩码
- 为CPU训练模式提供数据量缩减选项
- 优化的数据加载器配置，避免多进程CUDA冲突

## 训练配置

### 训练参数

- 批量大小：32
- 学习率：1e-3
- 训练轮次：30
- 优化器：AdamW
- 学习率调度：预热后线性衰减
- 梯度裁剪：最大范数1.0

### 评估指标

- 损失函数：交叉熵
- 评估指标：BLEU分数（使用corpus-level BLEU计算）

## 消融实验

项目支持以下消融实验配置：

1. **baseline**: 完整的Transformer实现
2. **no_pos_enc**: 移除位置编码，测试位置信息的重要性
3. **single_head**: 使用单头注意力代替多头注意力
4. **no_residual**: 移除残差连接，测试残差连接的作用

## 使用方法

### 环境准备

```bash
# 创建虚拟环境（可选）
conda create -n transformer-handmade python=3.8 -y
conda activate transformer-handmade

# 安装依赖
pip install -r requirements.txt
```

### 运行实验

使用提供的脚本运行所有实验：

```bash
chmod +x scripts/run.sh
./scripts/run.sh
```

或者单独运行特定配置：

```bash
# 运行基线实验
python src/train.py --d_model 256 --n_layers 4 --n_heads 8 --d_ff 1024

# 运行消融实验
python src/train.py --d_model 256 --n_layers 4 --n_heads 8 --d_ff 1024 --ablation no_pos_enc
```

### 命令行参数

```
--d_model         # 模型维度（默认：256）
--n_layers        # 层数（默认：4）
--n_heads         # 注意力头数（默认：8）
--d_ff            # 前馈网络维度（默认：1024）
--dropout         # Dropout率（默认：0.1）
--batch_size      # 批量大小（默认：32）
--lr              # 学习率（默认：1e-3）
--epochs          # 训练轮次（默认：30）
--seed            # 随机种子（默认：42）
--ablation        # 消融实验类型（可选：no_pos_enc, single_head, no_residual）
```

## 实验结果

训练完成后，结果将保存在`results/`目录：

- `best_model_*.pth`: 各实验的最佳模型权重
- `curves_*.png`: 训练损失和BLEU分数曲线
- `logs/train_*.log`: 详细训练日志
- `ablation_results.csv`: 消融实验结果汇总

## 技术细节

### 位置编码

项目实现了原始Transformer论文中的正弦余弦位置编码：

```python
def generate_positional_encoding(d_model, max_len=5000):
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    pe = pe.unsqueeze(0)
    return pe
```

### 推理策略

推理时使用贪婪解码策略，并包含重复检测机制：

- 从pad_token开始生成
- 每次选择概率最高的token
- 遇到eos_token时停止生成
- 跟踪最近生成的token以检测可能的循环

### 优化技术

- **梯度裁剪**: 防止梯度爆炸
- **学习率调度**: 实现预热和线性衰减
- **混合精度训练**: 可选配置（如使用，需安装额外依赖）
- **非阻塞数据传输**: 优化数据加载性能

## 注意事项

- 对于CPU训练，建议使用`cpu_mode`参数缩减数据集大小
- 训练时会自动检测GPU可用性，如不可用则使用CPU
- 建议在tmux或screen中运行长时间训练，日志会实时保存

## 参考资料

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. Advances in neural information processing systems, 30.
2. IWSLT2017数据集: https://hf-mirror.com/datasets/IWSLT/iwslt2017/tree/main
3. T5模型: https://huggingface.co/t5-small
