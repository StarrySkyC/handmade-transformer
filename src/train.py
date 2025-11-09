import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR, SequentialLR
import argparse
import random
import numpy as np
import os
from tqdm import tqdm
from model import Transformer
from data import load_iwslt2017, create_data_loaders
from utils import calculate_bleu, plot_curves, save_ablation_results

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception as e:
        print(f"设置CUDA种子时出错: {e}，继续使用CPU设置")

def train_epoch(
    model: nn.Module, loader: torch.utils.data.DataLoader, criterion: nn.Module,
    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler._LRScheduler, device: torch.device
) -> float:
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Training"):
        # 在训练循环中移动数据到GPU
        src = batch["src"].to(device, non_blocking=True)
        tgt = batch["tgt"].to(device, non_blocking=True)
        src_mask = batch["src_mask"].to(device, non_blocking=True)
        tgt_mask = batch["tgt_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        
        # 限制标签范围
        if labels.max() >= model.effective_vocab_size:
            labels = torch.clamp(labels, max=model.effective_vocab_size-1)
        
        outputs = model(src, tgt, src_mask, tgt_mask)
        loss = criterion(outputs.reshape(-1, outputs.size(-1)), labels.reshape(-1))
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item() * src.size(0)
    return total_loss / len(loader.dataset)

def val_epoch(
    model: nn.Module, loader: torch.utils.data.DataLoader, criterion: nn.Module,
    tokenizer, device: torch.device, epoch: int = 0
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_bleu = 0.0
    
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc="Validation")):
            # 在验证循环中移动数据到GPU
            src = batch["src"].to(device, non_blocking=True)
            tgt = batch["tgt"].to(device, non_blocking=True)
            src_mask = batch["src_mask"].to(device, non_blocking=True)
            tgt_mask = batch["tgt_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            
            # 限制标签范围
            if labels.max() >= model.effective_vocab_size:
                labels = torch.clamp(labels, max=model.effective_vocab_size-1)
            
            outputs = model(src, tgt, src_mask, tgt_mask)
            loss = criterion(outputs.reshape(-1, outputs.size(-1)), labels.reshape(-1))
            total_loss += loss.item() * src.size(0)
            
            # 生成预测
            preds = model.generate(src, src_mask, tokenizer, max_len=128)
            # 构建完整的目标序列用于BLEU计算
            # 现在训练时：tgt = [pad_token, token0, token1, ..., token126]
            #            labels = [token0, token1, ..., token126] (用于计算loss)
            # preds = [pad_token, generated_token1, generated_token2, ...]
            # 所以完整的目标序列应该是：labels（已经包含了完整的目标序列）
            # 注意：preds从pad_token开始生成，但在BLEU计算时会跳过特殊token
            tgt_true = labels  # labels已经包含了完整的目标序列
            batch_bleu = calculate_bleu(preds, tgt_true, tokenizer)
            
            # 调试：检查生成的token
            if i == 0 and epoch == 1:
                print(f"\n=== 生成调试 ===")
                print(f"preds形状: {preds.shape}")
                print(f"preds前10个token: {preds[0, :10].cpu().tolist()}")
                print(f"preds中pad_token数量: {(preds[0] == tokenizer.pad_token_id).sum().item()}")
                print(f"preds中eos_token数量: {(preds[0] == tokenizer.eos_token_id).sum().item()}")
                print(f"labels形状: {tgt_true.shape}")
                print(f"labels前10个token: {tgt_true[0, :10].cpu().tolist()}")
                print(f"=== 生成调试结束 ===\n")
            total_bleu += batch_bleu * src.size(0)
            
            # 调试信息 - 只在第一个batch打印
            if i == 0:
                print(f"\n=== 调试信息 ===")
                print(f"输入形状: {src.shape}")
                print(f"目标输入形状: {tgt.shape}")
                print(f"标签形状: {labels.shape}")
                print(f"模型输出形状: {outputs.shape}")
                
                # 检查词汇表匹配
                print(f"Tokenizer词汇表大小: {tokenizer.vocab_size}")
                print(f"模型输出层大小: {model.fc_out.out_features}")
                print(f"有效词汇表大小: {model.effective_vocab_size}")
                
                # 检查特殊token
                print(f"pad_token_id: {tokenizer.pad_token_id}")
                print(f"bos_token_id: {tokenizer.bos_token_id}")
                print(f"eos_token_id: {tokenizer.eos_token_id}")
                
                # 解码样例
                src_text = tokenizer.decode(src[0], skip_special_tokens=True)
                pred_text = tokenizer.decode(preds[0], skip_special_tokens=True)
                tgt_text = tokenizer.decode(tgt_true[0], skip_special_tokens=True)
                
                print(f"源文本: {src_text[:100]}...")
                print(f"预测文本: {pred_text[:100]}...")
                print(f"目标文本: {tgt_text[:100]}...")
                print(f"=== 调试结束 ===\n")
    
    avg_loss = total_loss / len(loader.dataset)
    avg_bleu = total_bleu / len(loader.dataset)
    return avg_loss, avg_bleu

def main(args):
    # 设备配置
    try:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print("使用CUDA进行训练")
        else:
            device = torch.device("cpu")
            print("CUDA不可用，使用CPU进行训练")
    except Exception as e:
        print(f"CUDA初始化错误: {e}，切换到CPU模式")
        device = torch.device("cpu")
    
    set_seed(args.seed)
    print(f"\n=== 实验配置 ===")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"实际可用GPU数量: {torch.cuda.device_count()}")
        print(f"当前使用GPU: {torch.cuda.current_device()}")
    print(f"随机种子: {args.seed}, 消融实验: {args.ablation or '无'}")
    print(f"模型参数: d_model={args.d_model}, n_layers={args.n_layers}, n_heads={args.n_heads}")
    print(f"训练参数: 批大小={args.batch_size}, 学习率={args.lr}, 轮次={args.epochs}")
    
    # 加载数据 - 使用本地缓存的T5-small
    processed_dataset, tokenizer = load_iwslt2017(
        lang_pair="en-de",
        tokenizer_name="t5-small",  # 使用T5-small
        cpu_mode=(device.type == "cpu")
    )
    
    # 创建DataLoader
    train_loader, val_loader, _ = create_data_loaders(
        processed_dataset, 
        batch_size=args.batch_size, 
        tokenizer=tokenizer
    )
    
    # 初始化模型
    src_vocab_size = tokenizer.vocab_size
    tgt_vocab_size = tokenizer.vocab_size
    
    print(f"\n=== 模型配置 ===")
    print(f"源语言词汇表大小: {src_vocab_size}")
    print(f"目标语言词汇表大小: {tgt_vocab_size}")
    
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        ablation=args.ablation
    ).to(device)
    
    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"有效词汇表大小: {model.effective_vocab_size}")
    
    # 损失函数、优化器、调度器 - 改进学习率调度
    # 注意：label_smoothing需要PyTorch 1.10+，如果版本不支持可以移除
    try:
        criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id, label_smoothing=0.1)
    except TypeError:
        # 如果label_smoothing不支持，使用标准CrossEntropyLoss
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98), eps=1e-9)
    
    total_steps = len(train_loader) * args.epochs
    warmup_steps = max(4000, total_steps // 10)  # 增加warmup步数
    
    # 使用更平滑的学习率调度
    warmup_scheduler = LinearLR(optimizer, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps)
    # 使用余弦退火而不是线性衰减
    from torch.optim.lr_scheduler import CosineAnnealingLR
    cosine_steps = max(1, total_steps - warmup_steps)  # 确保步数至少为1
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])
    
    # 训练循环
    train_losses = []
    val_losses = []
    val_bleus = []
    best_bleu = 0.0
    os.makedirs("results", exist_ok=True)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        val_loss, val_bleu = val_epoch(model, val_loader, criterion, tokenizer, device, epoch)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_bleus.append(val_bleu)
        
        print(f"训练损失: {train_loss:.4f} | 验证损失: {val_loss:.4f} | 验证BLEU: {val_bleu:.2f}")
        
        if val_bleu > best_bleu:
            best_bleu = val_bleu
            model_save_path = f"results/best_model_{args.ablation or 'baseline'}.pth"
            torch.save(model.state_dict(), model_save_path)
            print(f"✅ 最优模型保存至: {model_save_path}（BLEU: {best_bleu:.2f}）")
    
    # 保存曲线
    curve_save_path = f"results/curves_{args.ablation or 'baseline'}.png"
    plot_curves(train_losses, val_losses, val_bleus, curve_save_path)
    print(f"\n📊 训练曲线保存至: {curve_save_path}")
    
    print(f"\n=== 训练完成 ===")
    print(f"最终训练损失: {train_losses[-1]:.4f}")
    print(f"最终验证损失: {val_losses[-1]:.4f}")
    print(f"最优验证BLEU: {best_bleu:.2f}")
    
    return {
        "ablation_type": args.ablation or "baseline",
        "best_bleu": best_bleu,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1]
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transformer Training")
    # 模型超参数 - 增大默认值以提高模型容量
    parser.add_argument("--d_model", type=int, default=256, help="Model dimension (default: 256)")
    parser.add_argument("--n_layers", type=int, default=4, help="Number of layers (default: 4)")
    parser.add_argument("--n_heads", type=int, default=8, help="Number of attention heads (default: 8)")
    parser.add_argument("--d_ff", type=int, default=1024, help="FFN dimension (default: 1024)")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate (default: 0.1)")
    # 训练参数 - 增加训练轮次
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    parser.add_argument("--epochs", type=int, default=30, help="Epochs (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    # 消融实验
    parser.add_argument("--ablation", type=str, default=None, choices=[None, "no_pos_enc", "single_head", "no_residual"])
    
    args = parser.parse_args()
    main(args)