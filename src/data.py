import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from utils import create_padding_mask, create_future_mask


def load_iwslt2017(lang_pair: str = "en-de", tokenizer_name: str = "t5-small", cpu_mode: bool = True) -> tuple:
    """
    加载IWSLT2017机器翻译数据集
    使用本地缓存的T5-small tokenizer，避免网络下载
    """
    full_config_name = f"iwslt2017-{lang_pair}"
    print(f"📂 加载数据集：iwslt2017/{full_config_name}")
    
    try:
        dataset = load_dataset("iwslt2017", full_config_name)
        print(f"✅ 数据集加载成功")
    except Exception as e:
        raise RuntimeError(f"❌ 数据集加载失败：{str(e)}")

    # 解析源语言和目标语言
    global src_lang, tgt_lang
    src_lang, tgt_lang = lang_pair.split("-")
    
    # CPU模式下缩减数据量
    if cpu_mode:
        dataset["train"] = dataset["train"].select(range(5000))
        dataset["validation"] = dataset["validation"].select(range(500))
        dataset["test"] = dataset["test"].select(range(500))
    print(f"数据集加载完成：训练集{len(dataset['train'])}条，验证集{len(dataset['validation'])}条")

    # 初始化Tokenizer - 使用本地缓存的T5-small
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
        print(f"✅ 使用本地缓存的tokenizer: {tokenizer_name}")
    except:
        print(f"❌ 本地缓存未找到 {tokenizer_name}，尝试在线下载...")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # 确保有必要的特殊token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Tokenizer词汇表大小: {tokenizer.vocab_size}")
    print(f"pad_token_id: {tokenizer.pad_token_id}")

    # 数据预处理函数 - 简化版本，不使用T5提示词格式
    def preprocess_function(examples):
        # 直接提取源语言和目标语言文本，不加任何提示词
        src_texts = [ex[src_lang] for ex in examples['translation']]
        tgt_texts = [ex[tgt_lang] for ex in examples['translation']]
        
        # Tokenize输入（源语言）
        model_inputs = tokenizer(
            src_texts, max_length=128, truncation=True, padding="max_length", return_tensors="pt"
        )
        
        # Tokenize输出（目标语言）
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                tgt_texts, max_length=128, truncation=True, padding="max_length", return_tensors="pt"
            )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # 应用预处理
    processed_dataset = dataset.map(
        preprocess_function, batched=True, remove_columns=dataset["train"].column_names,
        batch_size=1000
    )
    processed_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    
    return processed_dataset, tokenizer


def create_data_loaders(
    processed_dataset, batch_size: int = 32, tokenizer=None
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """创建DataLoader - 修复多进程CUDA问题"""
    def collate_fn(batch):
        # 提取批次数据 - 保持在CPU上
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])
        
        batch_size, src_len = input_ids.size()
        _, tgt_len = labels.size()
        
        # 生成源语言Padding Mask - 在CPU上创建
        pad_token_id = tokenizer.pad_token_id if tokenizer else 0
        src_mask = create_padding_mask(input_ids, pad_token_id)
        
        # 生成目标语言输入 - 关键修复：让训练和推理一致
        # 标准做法：为了让训练和推理一致，我们在decoder输入前添加pad_token作为起始token
        # 假设labels = [token0, token1, ..., token127] (长度128，包含padding)
        # decoder输入 = [pad_token, token0, token1, ..., token126]  (长度127)
        # 输出目标 = [token0, token1, ..., token126]  (长度127)
        # 这样模型会学习：给定pad_token和encoder输出，预测第一个目标token (token0)
        batch_size = labels.size(0)
        max_len = labels.size(1)
        
        # 创建起始pad_token
        pad_tokens = torch.full((batch_size, 1), pad_token_id, dtype=labels.dtype)
        
        # decoder输入：pad_token + labels的前n-1个token（去掉最后一个）
        # 如果labels长度是128，我们需要127个token作为decoder输入
        # 所以：pad_token(1) + labels的前126个token = 127个token
        if max_len > 1:
            tgt_input = torch.cat([pad_tokens, labels[:, :-1]], dim=1)
        else:
            tgt_input = pad_tokens
        
        tgt_len_input = tgt_input.size(1)
        
        # 输出目标：decoder输出的每个位置应该预测对应的下一个token
        # 如果tgt_input = [pad, token0, token1, ..., token126]，长度是127
        # 那么decoder输出位置0应该预测token0，位置1应该预测token1，...，位置126应该预测token126
        # 所以output_labels应该是[token0, token1, ..., token126]，即labels的前127个token
        output_labels = labels[:, :tgt_len_input]
        
        # 目标语言Padding Mask
        tgt_pad_mask = create_padding_mask(tgt_input, pad_token_id)
        
        # 未来信息掩码 - 在CPU上创建
        tgt_future_mask = create_future_mask(tgt_len_input, torch.device('cpu'))
        
        # 合并目标语言掩码
        tgt_pad_mask_expanded = tgt_pad_mask.expand(-1, -1, tgt_len_input, -1)
        tgt_future_mask_expanded = tgt_future_mask.unsqueeze(0).expand(batch_size, 1, -1, -1)
        tgt_mask = torch.logical_or(tgt_pad_mask_expanded, tgt_future_mask_expanded)
        
        # 返回CPU上的数据
        return {
            "src": input_ids,
            "tgt": tgt_input,
            "src_mask": src_mask,
            "tgt_mask": tgt_mask,
            "labels": output_labels  # 长度与tgt_input相同
        }
    
    # 设置num_workers=0避免多进程CUDA冲突
    train_loader = DataLoader(
        processed_dataset["train"], 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=0
    )
    val_loader = DataLoader(
        processed_dataset["validation"], 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=collate_fn,
        num_workers=0
    )
    test_loader = DataLoader(
        processed_dataset["test"], 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=collate_fn,
        num_workers=0
    )
    
    return train_loader, val_loader, test_loader