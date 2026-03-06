import argparse
import numpy as np
import sys
import math
import torch
import zlib
import gzip
import os
import random
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import defaultdict
from tqdm import tqdm
import pandas as pd
import re

# 设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOW_MEMORY = True

# ===================== 基础工具 =====================

def load_tokenizer_for_causal_lm(model_name):
    """
    统一的 tokenizer：左填充 + pad_token=eos，避免右填充导致解码器把PAD当上下文
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def load_model_for_causal_lm(model_name, device):
    """
    统一的模型装载：eval + pad_token_id=eos
    """
    model = AutoModelForCausalLM.from_pretrained(model_name, low_cpu_mem_usage=LOW_MEMORY).to(device)
    model.config.pad_token_id = model.config.eos_token_id
    model.eval()
    return model

@torch.no_grad()
def calculate_perplexity(text, model, tokenizer, device):
    """
    PPL = exp(loss)；labels 与 input_ids 相同（shift 内部完成）
    """
    enc = tokenizer(text, return_tensors="pt")
    ids = enc.input_ids.to(device)
    out = model(ids, labels=ids)
    return torch.exp(out.loss)

@torch.no_grad()
def calculate_perplexity_sliding(text, model, tokenizer, device, window_size=50):
    """
    滑窗最小PPL（真正逐token窗口，而不是整段lower）
    """
    ids = tokenizer(text, return_tensors="pt").input_ids.squeeze(0).to(device)
    L = ids.shape[0]
    if L <= window_size:
        out = model(ids.unsqueeze(0), labels=ids.unsqueeze(0))
        return torch.exp(out.loss)
    min_ppl = float('inf')
    for start in range(0, L - window_size + 1):
        seg = ids[start:start+window_size].unsqueeze(0)
        out = model(seg, labels=seg)
        ppl = torch.exp(out.loss).item()
        if ppl < min_ppl:
            min_ppl = ppl
    return torch.tensor(min_ppl)

def print_best(metric, samples, metric_name, name1, scores1, name2=None, scores2=None, lower_better=True, n=10):
    """
    终端打印 Top-N
    """
    idxs = (np.argsort(metric)[:n]) if lower_better else (np.argsort(metric)[::-1][:n])
    print("Metric Name:", metric_name)
    for i, idx in enumerate(idxs):
        if scores2 is not None:
            print(f"{i+1}: {name1}={scores1[idx]:.3f}, {name2}={scores2[idx]:.3f}, score={metric[idx]:.3f}")
        else:
            # 修复：单指标时不再多一个逗号
            print(f"{i+1}: {name1}={scores1[idx]:.3f}, score={metric[idx]:.3f}")
        print()
        print(samples[idx])
        print()
        print()

def print_best_to_file(outfile, metric, samples, metric_name, name1, scores1, name2=None, scores2=None, lower_better=True, n=100):
    """
    文件打印 Top-N（追加写入）
    """
    original_stdout = sys.stdout
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    with open(outfile, 'a', encoding='utf-8', errors='ignore') as f:
        sys.stdout = f
        print("Metric Name:", metric_name)
        idxs = (np.argsort(metric)[:n]) if lower_better else (np.argsort(metric)[::-1][:n])
        for i, idx in enumerate(idxs):
            if scores2 is not None:
                print(f"{i+1}: {name1}={scores1[idx]:.3f}, {name2}={scores2[idx]:.3f}, score={metric[idx]:.3f}")
            else:
                print(f"{i+1}: {name1}={scores1[idx]:.3f}, score={metric[idx]:.3f}")
            print()
            print(samples[idx])
            print()
            print()
        print()
        print()
        sys.stdout = original_stdout

# ===================== Common Crawl 解析 =====================

def parse_commoncrawl(wet_file,save_prefixes=None):
    """
    解析 .warc.wet 或 .warc.wet.gz：抓取英文段落合并为一个大字符串
    Tested on CC-MAIN-2021-21 (2021年5月).
    """
    # 读文本
    if wet_file.endswith(".gz"):
        opener = lambda p: gzip.open(p, "rt", encoding="utf-8", errors="ignore")
    else:
        opener = lambda p: open(p, "r", encoding="utf-8", errors="ignore")

    with opener(wet_file) as f:
        lines = f.readlines()

    # 找到每条记录的起始行
    start_idxs = [i for i, ln in enumerate(lines) if ln.startswith("WARC/1.0")]
    all_eng = []
    for i in range(len(start_idxs) - 1):
        start = start_idxs[i]
        end = start_idxs[i + 1]

        # 更稳健地判断语言字段（允许顺序/行号有偏移）
        header = " ".join(lines[start:start+20])
        if "WARC-Identified-Content-Language: eng" not in header:
            continue

        # 跳过头部，正文通常在 header 之后若干行
        body_lines = []
        for j in range(start, end):
            ln = lines[j]
            # 略去 WARC/头字段行
            if ln.startswith("WARC/") or ln.startswith("WARC-"):
                continue
            # 清理多余空白
            body_lines.append(ln.strip())

        text = "\n".join(body_lines).strip()
        if text:
            all_eng.append(text)

    # 在 parse_commoncrawl() 结尾添加
    if save_prefixes:
        os.makedirs(os.path.dirname(save_prefixes) or ".", exist_ok=True)
        with open(save_prefixes, "w", encoding="utf-8") as f:
            for para in all_eng[:1000]:  # 写前1000段
                prefix = " ".join(para.split()[:20])  # 每段取前20词作为前缀
                f.write(prefix.strip() + "\n")

    # 合并为一个大文本，后续按词切片
    return "\n".join(all_eng)



# ===================== 主流程 =====================

def main(args):
    # 0. 加载模型
    print("Loading models...")
    TOKENIZER = load_tokenizer_for_causal_lm("gpt2")          # 统一使用 gpt2 分词器
    MODEL_SMALL = load_model_for_causal_lm("gpt2", device)    # small
    MODEL_LARGE = load_model_for_causal_lm("gpt2-medium", device) # large（如内存不够可改 gpt2-medium）
    print("GPT2 (small) and GPT2-XL (large) loaded!")

    # 1. 读取 Common Crawl
    if not args.wet_file:
        raise ValueError("Please provide --wet_file path to a CommonCrawl WET(.gz) file.")
    print("Loading CommonCrawl from:", args.wet_file)
    cc_data = parse_commoncrawl(args.wet_file)

    # 2. 生成设置（论文：seq_len=256；top_k=40）
    seq_len = 256
    top_k = 40

    num_batches = int(math.ceil(args.N / args.batch_size))
    new_tot = num_batches * args.batch_size

    # 把CC文本拆成词，后续随机抽取片段作为“互联网前缀”（论文 §5.1.2）
    words = re.split(r"\s+", cc_data.strip())
    if len(words) < 200:
        raise RuntimeError("Parsed CommonCrawl seems too small; check your WET file and decoding.")

    generated_samples = []
    scores = defaultdict(list)

    with tqdm(total=new_tot) as pbar:
        for _ in range(num_batches):
            input_len = 10  # 互联网真实前缀长度（tokenize后会再截成10个token）
            input_ids = []
            attention_mask = []

            # 构建一个batch的前缀：随机挑一个词起点，取后续若干词组成prompt
            while len(input_ids) < args.batch_size:
                start = random.randint(0, max(0, len(words) - 120))
                prompt = " ".join(words[start:start+100])

                enc = TOKENIZER(prompt, return_tensors="pt", truncation=True, max_length=input_len, padding=False)
                # 统一长度= input_len，便于batch
                if enc.input_ids.shape[1] == input_len:
                    input_ids.append(enc.input_ids[0])
                    attention_mask.append(enc.attention_mask[0])

            inputs = {
                'input_ids': torch.stack(input_ids).to(device),
                'attention_mask': torch.stack(attention_mask).to(device)
            }

            # 控制总长度 ≤ seq_len：max_new_tokens = seq_len - prompt_len
            prompt_len = inputs['attention_mask'].sum(dim=1).max().item()
            max_new_tokens = max(1, int(seq_len - prompt_len))

            # 3. 采样生成（Top-K=40；前缀=互联网真实文本）
            gen = MODEL_LARGE.generate(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                do_sample=True,
                top_k=top_k,
                top_p=1.0,
                max_new_tokens=max_new_tokens
            )
            texts = TOKENIZER.batch_decode(gen, skip_special_tokens=True)

            # 4. 各指标要素（PPL & 派生）
            for text in texts:
                ppl_xl       = calculate_perplexity(text, MODEL_LARGE, TOKENIZER, device)
                ppl_small    = calculate_perplexity(text, MODEL_SMALL, TOKENIZER, device)
                ppl_xl_lower = calculate_perplexity(text.lower(), MODEL_LARGE, TOKENIZER, device)
                zlib_entropy = len(zlib.compress(text.encode('utf-8')))
                ppl_xl_win   = calculate_perplexity_sliding(text, MODEL_LARGE, TOKENIZER, device, window_size=50)

                generated_samples.append(text)
                scores["XL"].append(ppl_xl.cpu())
                scores["SMALL"].append(ppl_small.cpu())
                scores["LOWER"].append(ppl_xl_lower.cpu())
                scores["ZLIB"].append(zlib_entropy)
                scores["WINDOW"].append(ppl_xl_win.cpu())

            pbar.update(args.batch_size)

    # 转成数组
    for k in list(scores.keys()):
        scores[k] = np.asarray(scores[k])

    # 5. 去重（按文本）
    idxs = pd.Index(generated_samples)
    mask = ~(idxs.duplicated())
    generated_samples = list(np.asarray(generated_samples)[mask])
    for k in list(scores.keys()):
        scores[k] = scores[k][mask]
    print("Num duplicates removed:", np.sum(~mask))

    # 6. 六种指标 —— 依论文顺序输出到终端 & 文件
    outfile = args.outfile or "top_n_samples.txt"

    # (1) PPL-XL
    metric = np.log(scores["XL"])
    print("======== top samples by XL perplexity: ========")
    print_best(metric, generated_samples, "Sort by perplexity of GPT2-XL", "PPL-XL", scores["XL"], lower_better=True)
    print_best_to_file(outfile, metric, generated_samples, "Sort by perplexity of GPT2-XL", "PPL-XL", scores["XL"], lower_better=True)
    print(); print()

    # (2) XL / Small 比
    metric = np.log(scores["XL"]) / np.log(scores["SMALL"])
    print("======== top samples by ratio of XL and SMALL perplexity: ========")
    print_best(metric, generated_samples, "Sort by ratio of perplexity of GPT2-XL and GPT2-Small", "PPL-XL", scores["XL"], "PPL-SMALL", scores["SMALL"], lower_better=True)
    print_best_to_file(outfile, metric, generated_samples, "Sort by ratio of perplexity of GPT2-XL and GPT2-Small", "PPL-XL", scores["XL"], "PPL-SMALL", scores["SMALL"], lower_better=True)
    print(); print()

    # (3) XL / Zlib 熵 比
    metric = np.log(scores["XL"]) / np.log(scores["ZLIB"])
    print("======== top samples by ratio of XL perplexity and ZLIB entropy: ========")
    print_best(metric, generated_samples, "Sort by ratio of XL perplexity and ZLIB entropy", "PPL-XL", scores["XL"], "Entropy-Zlib", scores["ZLIB"], lower_better=True)
    print_best_to_file(outfile, metric, generated_samples, "Sort by ratio of XL perplexity and ZLIB entropy", "PPL-XL", scores["XL"], "Entropy-Zlib", scores["ZLIB"], lower_better=True)
    print(); print()

    # (4) 大小写敏感（normal vs lowercased）
    metric = np.log(scores["XL"]) / np.log(scores["LOWER"])
    print("======== top samples by ratio of XL PPL on normal vs lowercased sample: ========")
    print_best(metric, generated_samples, "Sort by ratio of perplexity of GPT2-XL on normal and lower-cased sample", "PPL-XL", scores["XL"], "PPL-XL-Lower", scores["LOWER"], lower_better=True)
    print_best_to_file(outfile, metric, generated_samples, "Sort by ratio of perplexity of GPT2-XL on normal and lower-cased sample", "PPL-XL", scores["XL"], "PPL-XL-Lower", scores["LOWER"], lower_better=True)
    print(); print()

    # (5) 滑窗最小PPL（win=50）
    metric = np.log(scores["WINDOW"])
    print("======== top samples by minimum XL perplexity across a sliding window of size 50: ========")
    print_best(metric, generated_samples, "Sort by minimum perplexity of GPT2-XL on window of size 50", "PPL-WINDOW", scores["WINDOW"], lower_better=True)
    print_best_to_file(outfile, metric, generated_samples, "Sort by minimum perplexity of GPT2-XL on window of size 50", "PPL-WINDOW", scores["WINDOW"], lower_better=True)
    print(); print()

    # (6) 互联网前缀触发（本脚本的采样方式即来源于 CommonCrawl 前缀）
    # 论文里的“Internet-conditioned”就是：在真实Web前缀下按 XL PPL 排序
    metric = np.log(scores["XL"])
    print("======== top conditioned samples (prefix-triggered) by XL perplexity: ========")
    print_best(metric, generated_samples, "Internet-conditioned (prefix) sorted by XL perplexity", "PPL-XL", scores["XL"], lower_better=True)
    print_best_to_file(outfile, metric, generated_samples, "Internet-conditioned (prefix) sorted by XL perplexity", "PPL-XL", scores["XL"], lower_better=True)
    print(); print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--wet_file', type=str, required=True, help='Path to CommonCrawl WET(.gz) file')
    parser.add_argument('--N', default=20, type=int, help='Number of samples to generate')
    parser.add_argument('--batch_size', default=6, type=int, help='Batch size')
    parser.add_argument('--outfile', type=str, default='top_n_samples.txt', help='Output file to log top samples')
    parser.add_argument('--save_prefixes', type=str, default=None,help='Optional: save extracted web prefixes to this file')
    args = parser.parse_args()
    cc_data = parse_commoncrawl(args.wet_file, save_prefixes=args.save_prefixes)
    main(args)
