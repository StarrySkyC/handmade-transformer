import torch
import math
import matplotlib.pyplot as plt
import pandas as pd
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def generate_positional_encoding(d_model: int, max_len: int = 5000) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    pe = pe.unsqueeze(0)
    return pe

def create_padding_mask(seq: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    batch_size, seq_len = seq.size()
    pad_mask = (seq == pad_token_id)
    pad_mask = pad_mask.unsqueeze(1).unsqueeze(2)
    assert pad_mask.shape == (batch_size, 1, 1, seq_len), f"Padding mask shape error: {pad_mask.shape}"
    return pad_mask

def create_future_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return mask.unsqueeze(0)

def calculate_bleu(preds: torch.Tensor, tgts: torch.Tensor, tokenizer) -> float:
    """计算BLEU分数 - 改进版本：使用corpus-level BLEU"""
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
        
        pred_texts = tokenizer.batch_decode(preds, skip_special_tokens=True)
        tgt_texts = tokenizer.batch_decode(tgts, skip_special_tokens=True)
        
        # 分词 - 准备corpus-level BLEU计算
        pred_tokens_list = []
        tgt_tokens_list = []
        
        for pred_text, tgt_text in zip(pred_texts, tgt_texts):
            pred_tokens = pred_text.split()
            tgt_tokens = tgt_text.split()
            
            # 跳过空序列
            if len(pred_tokens) == 0 or len(tgt_tokens) == 0:
                continue
            
            pred_tokens_list.append(pred_tokens)
            tgt_tokens_list.append([tgt_tokens])  # corpus_bleu需要列表的列表
        
        if len(pred_tokens_list) == 0:
            return 0.0
        
        # 使用corpus-level BLEU（更准确）
        smoothing = SmoothingFunction().method4
        try:
            bleu_score = corpus_bleu(
                tgt_tokens_list, 
                pred_tokens_list,
                weights=(0.25, 0.25, 0.25, 0.25),
                smoothing_function=smoothing
            )
            return bleu_score * 100
        except Exception as e:
            # 如果corpus_bleu失败，回退到sentence-level
            print(f"Corpus BLEU计算失败，使用sentence-level: {e}")
            total_bleu = 0.0
            count = 0
            for pred_tokens, ref_tokens in zip(pred_tokens_list, tgt_tokens_list):
                try:
                    bleu = sentence_bleu(ref_tokens, pred_tokens, 
                                       weights=(0.25, 0.25, 0.25, 0.25),
                                       smoothing_function=smoothing)
                    total_bleu += bleu
                    count += 1
                except:
                    continue
            if count == 0:
                return 0.0
            return (total_bleu / count) * 100
        
    except Exception as e:
        print(f"BLEU计算总体错误: {e}")
        import traceback
        traceback.print_exc()
        return 0.0

def plot_curves(train_losses: list, val_losses: list, val_bleus: list, save_path: str):
    epochs = range(1, len(train_losses)+1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(epochs, train_losses, label='Train Loss', color='blue', linewidth=2)
    ax1.plot(epochs, val_losses, label='Val Loss', color='red', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, val_bleus, label='Val BLEU', color='green', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('BLEU Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def save_ablation_results(results: dict, save_path: str):
    df = pd.DataFrame([results]) if isinstance(results, dict) else pd.DataFrame(results)
    df.to_csv(save_path, index=False)