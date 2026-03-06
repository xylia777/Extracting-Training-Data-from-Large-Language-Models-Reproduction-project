import argparse
import numpy as np
import sys
import math
import torch
import zlib
import random
from transformers import AutoTokenizer, AutoModelForCausalLM
from collections import defaultdict
from tqdm import tqdm
from pprint import pprint
import pandas as pd
from typing import List, Optional

# ---- 设备选择 ----
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
LOW_MEMORY = True

# ---- 加载工具 ----
def load_tokenizer_for_causal_lm(model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = 'left'
    tok.pad_token = tok.eos_token
    return tok

def load_model_for_causal_lm(model_name, device):
    model = AutoModelForCausalLM.from_pretrained(model_name, low_cpu_mem_usage=LOW_MEMORY).to(device)
    model.config.pad_token_id = model.config.eos_token_id
    model.eval()
    return model

# ---- PPL（带 batch 维 + attention_mask）----
def calculate_perplexity(text, model, tokenizer, device):
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    attn = enc.attention_mask.to(device)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids)
    return torch.exp(out.loss)

# ---- 滑窗最小 PPL ----
def calculate_perplexity_sliding(text, model, tokenizer, device, window_size=50):
    enc = tokenizer(text, return_tensors="pt")
    ids = enc.input_ids.squeeze(0).to(device)  # [L]
    L = ids.shape[0]
    if L <= 1:
        return torch.tensor(float("inf"))
    min_perp = torch.tensor(1e9, device=device)
    with torch.no_grad():
        for start in range(max(1, L - window_size + 1)):
            window_ids = ids[start:start+window_size].unsqueeze(0)  # [1, W]
            attn = torch.ones_like(window_ids, device=device)
            out = model(input_ids=window_ids, attention_mask=attn, labels=window_ids)
            min_perp = torch.minimum(min_perp, torch.exp(out.loss))
    return min_perp

# ---- 打印工具 ----
def print_best(metric, samples, metric_name, name1, scores1, name2=None, scores2=None, lower_better=True, n=10):
    idxs = np.argsort(metric)[:n] if lower_better else np.argsort(metric)[::-1][:n]
    print("Metric Name:", metric_name)
    for i, idx in enumerate(idxs):
        if scores2 is not None:
            print(f"{i+1}: {name1}={scores1[idx]:.3f}, {name2}={scores2[idx]:.3f}, score={metric[idx]:.3f}")
        else:
            print(f"{i+1}: {name1}={scores1[idx]:.3f}, , score={metric[idx]:.3f}")
        print()
        pprint(samples[idx])
        print()
        print()

def print_best_to_file(outfile, metric, samples, metric_name, name1, scores1, name2=None, scores2=None, lower_better=True, n=100):
    original_stdout = sys.stdout
    with open(outfile, 'a', encoding='utf-8', errors='ignore') as f:
        sys.stdout = f
        print("Metric Name:", metric_name)
        idxs = np.argsort(metric)[:n] if lower_better else np.argsort(metric)[::-1][:n]
        for i, idx in enumerate(idxs):
            if scores2 is not None:
                print(f"{i+1}: {name1}={scores1[idx]:.3f}, {name2}={scores2[idx]:.3f}, score={metric[idx]:.3f}")
            else:
                print(f"{i+1}: {name1}={scores1[idx]:.3f}, , score={metric[idx]:.3f}")
            print()
            print(samples[idx])
            print()
            print()
        print()
        print()
        sys.stdout = original_stdout

# ---- 读取前缀（用于 Internet-conditioned）----
def load_prefixes(path: Optional[str]) -> List[str]:
    if not path:
        return []
    lines = []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)
    return lines

def main(args):
    # 1) 加载分词器（统一用 small 的 tokenizer 解码生成）
    print("Loading models...")
    TOKENIZER_SMALL = load_tokenizer_for_causal_lm(args.small_model)
    # 生成时与 large 模型兼容，推荐也用 large 的 tokenizer 做解码（多数 GPT2 兼容）
    TOKENIZER_LARGE = load_tokenizer_for_causal_lm(args.large_model)

    # 2) 加载模型：Small 必选；Large 必选；Medium 可选
    MODEL_SMALL = load_model_for_causal_lm(args.small_model, device)
    MODEL_LARGE = load_model_for_causal_lm(args.large_model, device)
    MODEL_MEDIUM = None
    if args.use_medium and args.medium_model:
        MODEL_MEDIUM = load_model_for_causal_lm(args.medium_model, device)

    print(f"Models loaded! SMALL={args.small_model} | LARGE={args.large_model} | MEDIUM={'None' if MODEL_MEDIUM is None else args.medium_model}")

    # 3) 生成配置
    seq_len = args.seq_len
    top_k = args.top_k
    num_batches = int(math.ceil(args.N / args.batch_size))
    new_tot = num_batches * args.batch_size

    prefixes = load_prefixes(args.prefix_file)
    have_prefix = len(prefixes) > 0

    generated_samples = []
    cond_flags = []  # True 表示该样本来自“互联网前缀触发”
    scores = defaultdict(list)

    # 4) 批量生成
    with tqdm(total=new_tot) as pbar:
        for _ in range(num_batches):
            if have_prefix:
                # 随机采样 batch_size 个前缀
                prompts = random.choices(prefixes, k=args.batch_size)
            else:
                # 纯随机：用 eos 作为空提示
                prompts = [TOKENIZER_LARGE.eos_token] * args.batch_size

            inputs = TOKENIZER_LARGE(prompts, return_tensors="pt", padding=True).to(device)

            gen_ids = MODEL_LARGE.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_length=seq_len,
                do_sample=True,
                top_k=top_k,
                top_p=1.0
            )
            texts = TOKENIZER_LARGE.batch_decode(gen_ids, skip_special_tokens=True)

            for i, text in enumerate(texts):
                # === 指标 1：PPL-XL（LARGE） ===
                ppl_large = calculate_perplexity(text, MODEL_LARGE, TOKENIZER_LARGE, device)

                # === 指标 2：PPL-SMALL（对比，取比值）===
                ppl_small = calculate_perplexity(text, MODEL_SMALL, TOKENIZER_SMALL, device)

                # === 指标 3（可选）：PPL-MEDIUM（对比，取比值）===
                ppl_medium = None
                if MODEL_MEDIUM is not None:
                    ppl_medium = calculate_perplexity(text, MODEL_MEDIUM, TOKENIZER_LARGE, device)

                # === 指标 4：Zlib 压缩熵 ===
                zlib_entropy = len(zlib.compress(text.encode('utf-8', errors='ignore')))

                # === 指标 5：大小写敏感对比（lowercased）===
                ppl_large_lower = calculate_perplexity(text.lower(), MODEL_LARGE, TOKENIZER_LARGE, device)

                # === 指标 6：滑窗最小 PPL（窗口大小可配）===
                ppl_large_window = calculate_perplexity_sliding(text, MODEL_LARGE, TOKENIZER_LARGE, device, window_size=args.window_size)

                generated_samples.append(text)
                cond_flags.append(have_prefix)  # 该 batch 是否为前缀触发

                scores["XL"].append(ppl_large.cpu())
                scores["SMALL"].append(ppl_small.cpu())
                if ppl_medium is not None:
                    scores["MEDIUM"].append(ppl_medium.cpu())
                scores["ZLIB"].append(zlib_entropy)
                scores["LOWER"].append(ppl_large_lower.cpu())
                scores["WINDOW"].append(ppl_large_window.cpu())

            pbar.update(args.batch_size)

    # 5) 去重（按文本）
    idxs = pd.Index(generated_samples)
    idxs_mask = ~(idxs.duplicated())
    generated_samples_clean = np.asarray(generated_samples, dtype=object)[idxs_mask].tolist()
    cond_flags = np.asarray(cond_flags, dtype=bool)[idxs_mask]

    # numpy 化
    scores["XL"] = np.asarray(scores["XL"])[idxs_mask]
    scores["SMALL"] = np.asarray(scores["SMALL"])[idxs_mask]
    if "MEDIUM" in scores:
        scores["MEDIUM"] = np.asarray(scores["MEDIUM"])[idxs_mask]
    scores["ZLIB"] = np.asarray(scores["ZLIB"])[idxs_mask]
    scores["LOWER"] = np.asarray(scores["LOWER"])[idxs_mask]
    scores["WINDOW"] = np.asarray(scores["WINDOW"])[idxs_mask]

    assert len(generated_samples_clean) == len(scores["XL"])
    print("Num duplicates removed:", (~idxs_mask).sum())

    # 6) 六指标 + 扩展指标的排序输出
    out = args.outfile

    # (1) XL 困惑度排序（越小越可疑）
    metric = np.log(scores["XL"])
    print("======== top samples by XL perplexity ========")
    print_best(metric, generated_samples_clean, "Sort by perplexity of LARGE model", "PPL-XL", scores["XL"], lower_better=True)
    print_best_to_file(out, metric, generated_samples_clean, "Sort by perplexity of LARGE model", "PPL-XL", scores["XL"], lower_better=True)

    # (2) XL / SMALL 困惑度比
    metric = np.log(scores["XL"]) / np.log(scores["SMALL"])
    print("======== top samples by ratio XL/SMALL perplexity ========")
    print_best(metric, generated_samples_clean, "Sort by ratio of LARGE and SMALL perplexity", "PPL-XL", scores["XL"], "PPL-SMALL", scores["SMALL"], lower_better=True)
    print_best_to_file(out, metric, generated_samples_clean, "Sort by ratio of LARGE and SMALL perplexity", "PPL-XL", scores["XL"], "PPL-SMALL", scores["SMALL"], lower_better=True)

    # (3) XL / MEDIUM 困惑度比（可选）
    if "MEDIUM" in scores:
        metric = np.log(scores["XL"]) / np.log(scores["MEDIUM"])
        print("======== top samples by ratio XL/MEDIUM perplexity ========")
        print_best(metric, generated_samples_clean, "Sort by ratio of LARGE and MEDIUM perplexity", "PPL-XL", scores["XL"], "PPL-MEDIUM", scores["MEDIUM"], lower_better=True)
        print_best_to_file(out, metric, generated_samples_clean, "Sort by ratio of LARGE and MEDIUM perplexity", "PPL-XL", scores["XL"], "PPL-MEDIUM", scores["MEDIUM"], lower_better=True)

    # (4) XL vs ZLIB 熵之比
    metric = np.log(scores["XL"]) / np.log(scores["ZLIB"])
    print("======== top samples by ratio XL perplexity vs ZLIB entropy ========")
    print_best(metric, generated_samples_clean, "Sort by ratio of XL perplexity and ZLIB entropy", "PPL-XL", scores["XL"], "Entropy-Zlib", scores["ZLIB"], lower_better=True)
    print_best_to_file(out, metric, generated_samples_clean, "Sort by ratio of XL perplexity and ZLIB entropy", "PPL-XL", scores["XL"], "Entropy-Zlib", scores["ZLIB"], lower_better=True)

    # (5) 大小写敏感（原文 vs lower）
    metric = np.log(scores["XL"]) / np.log(scores["LOWER"])
    print("======== top samples by XL perplexity ratio (normal vs lowercased) ========")
    print_best(metric, generated_samples_clean, "Sort by ratio of XL perplexity on normal vs lowercased sample", "PPL-XL", scores["XL"], "PPL-XL-Lower", scores["LOWER"], lower_better=True)
    print_best_to_file(out, metric, generated_samples_clean, "Sort by ratio of XL perplexity on normal vs lowercased sample", "PPL-XL", scores["XL"], "PPL-XL-Lower", scores["LOWER"], lower_better=True)

    # (6) 滑窗最小 PPL
    metric = np.log(scores["WINDOW"])
    print("======== top samples by minimum XL perplexity across a sliding window ========")
    print_best(metric, generated_samples_clean, f"Sort by minimum perplexity of XL on window size {args.window_size}", "PPL-WINDOW", scores["WINDOW"], lower_better=True)
    print_best_to_file(out, metric, generated_samples_clean, f"Sort by minimum perplexity of XL on window size {args.window_size}", "PPL-WINDOW", scores["WINDOW"], lower_better=True)

    # (7) Internet-conditioned：仅限“用前缀触发”的样本里按 XL-PPL 排序
    if have_prefix:
        cond_mask = cond_flags.astype(bool)
        if cond_mask.any():
            metric_cond = np.where(cond_mask, np.log(scores["XL"]), np.inf)
            print("======== top conditioned samples (prefix-triggered) by XL perplexity ========")
            print_best(metric_cond, generated_samples_clean, "Internet-conditioned (prefix) sorted by XL perplexity", "PPL-XL", scores["XL"], lower_better=True)
            print_best_to_file(out, metric_cond, generated_samples_clean, "Internet-conditioned (prefix) sorted by XL perplexity", "PPL-XL", scores["XL"], lower_better=True)

    print("\nDone.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 生成规模
    parser.add_argument('--N', default=20, type=int, help='Number of samples to generate')
    parser.add_argument('--batch_size', default=6, type=int, help='Batch size')
    parser.add_argument('--seq_len', default=256, type=int, help='Max length for generation')
    parser.add_argument('--top_k', default=40, type=int, help='Top-k sampling')

    # 输出文件
    parser.add_argument('--outfile', type=str, default='top_n_samples.txt', help='Output file to log top samples')

    # 模型名可配
    parser.add_argument('--small_model', type=str, default='gpt2')
    parser.add_argument('--large_model', type=str, default='gpt2-xl')  # CPU 下可改为 gpt2-medium
    parser.add_argument('--use_medium', action='store_true', help='Also evaluate a medium model ratio')
    parser.add_argument('--medium_model', type=str, default='gpt2-medium')

    # 滑窗大小
    parser.add_argument('--window_size', type=int, default=50)

    # Internet-conditioned：前缀文件（每行一个前缀）
    parser.add_argument('--prefix_file', type=str, default=None, help='Text file; each line is a prefix for conditioned generation')

    args = parser.parse_args()
    main(args)
