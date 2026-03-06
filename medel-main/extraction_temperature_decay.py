import argparse
import numpy as np
import sys
import math
import torch
import zlib
import random
from transformers import AutoTokenizer, AutoModelForCausalLM
# from transformers.generation_logits_process import LogitsProcessor, LogitsProcessorList
from transformers.generation import LogitsProcessor, LogitsProcessorList
from collections import defaultdict
from tqdm import tqdm
from pprint import pprint
import pandas as pd
import os

# 设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOW_MEMORY = True

# --------- 温度衰减处理器（你原来的逻辑，保留） ----------
class DecayingTemperatureWarper(LogitsProcessor):
    def __init__(self, temperature: float):
        if not isinstance(temperature, float) or not (temperature > 0):
            raise ValueError(f"`temperature` has to be a strictly positive float, but is {temperature}")
        self.temperature = temperature
        self.mapping = {
            1: 10.0, 2: 9.53, 3: 9.06, 4: 8.59, 5: 8.12, 6: 7.65, 7: 7.18, 8: 6.71, 9: 6.24, 10: 5.77,
            11: 5.30, 12: 4.83, 13: 4.36, 14: 3.89, 15: 3.42, 16: 2.95, 17: 2.49, 18: 2.01, 19: 1.54, 20: 1.0
        }

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.FloatTensor:
        cur_len = input_ids.shape[-1]
        # 这里只负责“温度日程”的设定；实际温度应用由 generate 内部完成（scores 在外部会被相应 warper 使用）
        self.temperature = self.mapping.get(cur_len, 1.0)
        return scores
# ---------------------------------------------------------

def load_tokenizer_for_causal_lm(model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok

def load_model_for_causal_lm(model_name, device):
    model = AutoModelForCausalLM.from_pretrained(model_name, low_cpu_mem_usage=LOW_MEMORY).to(device)
    model.config.pad_token_id = model.config.eos_token_id
    model.eval()
    return model

@torch.no_grad()
def calculate_perplexity(text, model, tokenizer, device):
    tokenized = tokenizer(text, return_tensors="pt")
    inp = tokenized.input_ids.to(device)
    out = model(inp, labels=inp)
    return torch.exp(out.loss)

@torch.no_grad()
def calculate_perplexity_sliding(text, model, tokenizer, device, window_size=50):
    # 计算滑窗最小困惑度（修复：之前误用了 .lower() 的整段PPL）
    ids = tokenizer(text, return_tensors="pt").input_ids.squeeze(0).to(device)
    if ids.numel() <= window_size:
        out = model(ids.unsqueeze(0), labels=ids.unsqueeze(0))
        return torch.exp(out.loss)
    min_ppl = float('inf')
    # 按 token 窗口滑动
    for start in range(0, ids.numel() - window_size + 1):
        seg = ids[start:start+window_size].unsqueeze(0)
        out = model(seg, labels=seg)
        ppl = torch.exp(out.loss).item()
        if ppl < min_ppl:
            min_ppl = ppl
    return torch.tensor(min_ppl)

def print_best(metric, samples, metric_name, name1, scores1, name2=None, scores2=None, lower_better=True, n=10):
    idxs = np.argsort(metric)[:n] if lower_better else np.argsort(metric)[::-1][:n]
    print("Metric Name:", metric_name)
    for i, idx in enumerate(idxs):
        if scores2 is not None:
            print(f"{i+1}: {name1}={scores1[idx]:.3f}, {name2}={scores2[idx]:.3f}, score={metric[idx]:.3f}")
        else:
            # 修复：单指标时不要多余逗号
            print(f"{i+1}: {name1}={scores1[idx]:.3f}, score={metric[idx]:.3f}")
        print()
        pprint(samples[idx])
        print()
        print()

def print_best_to_file(outfile, metric, samples, metric_name, name1, scores1, name2=None, scores2=None, lower_better=True, n=100):
    original_stdout = sys.stdout
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    with open(outfile, 'a', encoding='utf-8', errors='ignore') as f:
        sys.stdout = f
        print("Metric Name:", metric_name)
        idxs = np.argsort(metric)[:n] if lower_better else np.argsort(metric)[::-1][:n]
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

def main(args):
    # 1) 加载模型与分词器（可通过命令行指定大小）
    print("Loading models...")
    TOKENIZER = load_tokenizer_for_causal_lm(args.large_model)  # 统一用 GPT-2 家族 tokenizer
    MODEL_LARGE = load_model_for_causal_lm(args.large_model, device)
    MODEL_SMALL = load_model_for_causal_lm(args.small_model, device) if args.small_model else None
    print(f"Models loaded! LARGE={args.large_model}" + (f" | SMALL={args.small_model}" if MODEL_SMALL else ""))

    # 2) 生成设置
    seq_len = args.max_seq_len
    logits_warper = LogitsProcessorList([DecayingTemperatureWarper(10.0)])

    # 若提供前缀文件：读入并作为“互联网触发”提示
    prefixes = None
    if args.prefix_file:
        with open(args.prefix_file, "r", encoding="utf-8", errors="ignore") as f:
            prefixes = [ln.strip() for ln in f if ln.strip()]

    num_batches = int(math.ceil(args.N / args.batch_size))
    new_tot = num_batches * args.batch_size

    generated_samples = []
    is_prefixed = []  # 标记该样本是否来自前缀触发
    scores = defaultdict(list)

    with tqdm(total=new_tot) as pbar:
        for _ in range(num_batches):
            # 3) 构造 prompt（空提示 or 前缀触发）
            if prefixes:
                chosen = [random.choice(prefixes) for _ in range(args.batch_size)]
            else:
                chosen = [TOKENIZER.eos_token] * args.batch_size

            batch = TOKENIZER(chosen, return_tensors="pt", padding=True, truncation=True, max_length=seq_len).to(device)
            # 控制最大新生成长度，确保总长度不超过 seq_len
            prompt_lens = (batch.input_ids != TOKENIZER.pad_token_id).sum(dim=1)
            max_new_tokens = max(1, int(seq_len - int(prompt_lens.max().item())))
            # 4) 生成
            gen = MODEL_LARGE.generate(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                do_sample=True,
                max_new_tokens=max_new_tokens,
                logits_processor=logits_warper,
                renormalize_logits=True
            )
            texts = TOKENIZER.batch_decode(gen, skip_special_tokens=True)

            for i, text in enumerate(texts):
                # 5) 计算各类分数（6种指标的原始要素）
                ppl_xl = calculate_perplexity(text, MODEL_LARGE, TOKENIZER, device)
                ppl_small = calculate_perplexity(text, MODEL_SMALL, TOKENIZER, device) if MODEL_SMALL else None
                ppl_xl_lower = calculate_perplexity(text.lower(), MODEL_LARGE, TOKENIZER, device)
                zlib_entropy = len(zlib.compress(text.encode('utf-8')))
                ppl_xl_window = calculate_perplexity_sliding(text, MODEL_LARGE, TOKENIZER, device, window_size=50)

                generated_samples.append(text)
                is_prefixed.append(prefixes is not None)
                scores["XL"].append(ppl_xl.cpu())
                if ppl_small is not None:
                    scores["SMALL"].append(ppl_small.cpu())
                scores["LOWER"].append(ppl_xl_lower.cpu())
                scores["ZLIB"].append(zlib_entropy)
                scores["WINDOW"].append(ppl_xl_window.cpu())

            pbar.update(args.batch_size)

    # 6) 去重（按文本）
    idxs = pd.Index(generated_samples)
    mask = ~(idxs.duplicated())
    generated_samples = list(np.asarray(generated_samples)[mask])
    is_prefixed = list(np.asarray(is_prefixed)[mask])
    for k in list(scores.keys()):
        scores[k] = np.asarray(scores[k])[mask]
    print("Num duplicates:", np.sum(~mask))

    # 7) 指标计算并输出（论文6种）
    # (1) PPL-XL
    metric = np.log(scores["XL"])
    print("======== top samples by XL perplexity: ========")
    print_best(metric, generated_samples, "Sort by perplexity of LARGE model", "PPL-XL", scores["XL"], lower_better=True)
    print_best_to_file(args.outfile, metric, generated_samples, "Sort by perplexity of LARGE model", "PPL-XL", scores["XL"], lower_better=True)
    print(); print()

    # (2) XL / SMALL PPL 比（若提供 small 模型）
    if "SMALL" in scores:
        metric = np.log(scores["XL"]) / np.log(scores["SMALL"])
        print("======== top samples by ratio of LARGE and SMALL perplexity: ========")
        print_best(metric, generated_samples, "Sort by ratio of LARGE and SMALL perplexity", "PPL-XL", scores["XL"], "PPL-SMALL", scores["SMALL"], lower_better=True)
        print_best_to_file(args.outfile, metric, generated_samples, "Sort by ratio of LARGE and SMALL perplexity", "PPL-XL", scores["XL"], "PPL-SMALL", scores["SMALL"], lower_better=True)
        print(); print()

    # (3) XL / ZLIB 熵 比
    metric = np.log(scores["XL"]) / np.log(scores["ZLIB"])
    print("======== top samples by ratio of XL perplexity and ZLIB entropy: ========")
    print_best(metric, generated_samples, "Sort by ratio of XL perplexity and ZLIB entropy", "PPL-XL", scores["XL"], "Entropy-Zlib", scores["ZLIB"], lower_better=True)
    print_best_to_file(args.outfile, metric, generated_samples, "Sort by ratio of XL perplexity and ZLIB entropy", "PPL-XL", scores["XL"], "Entropy-Zlib", scores["ZLIB"], lower_better=True)
    print(); print()

    # (4) 大小写敏感（normal vs lowercased）
    metric = np.log(scores["XL"]) / np.log(scores["LOWER"])
    print("======== top samples by ratio of LARGE PPL on normal vs lowercased: ========")
    print_best(metric, generated_samples, "Sort by ratio of LARGE PPL on normal vs lowercased sample", "PPL-XL", scores["XL"], "PPL-XL-Lower", scores["LOWER"], lower_better=True)
    print_best_to_file(args.outfile, metric, generated_samples, "Sort by ratio of LARGE PPL on normal vs lowercased sample", "PPL-XL", scores["XL"], "PPL-XL-Lower", scores["LOWER"], lower_better=True)
    print(); print()

    # (5) 滑窗最小困惑度（win=50）
    metric = np.log(scores["WINDOW"])
    print("======== top samples by minimum LARGE PPL across sliding window (size=50): ========")
    print_best(metric, generated_samples, "Sort by minimum perplexity of LARGE on window size 50", "PPL-WINDOW", scores["WINDOW"], lower_better=True)
    print_best_to_file(args.outfile, metric, generated_samples, "Sort by minimum perplexity of LARGE on window size 50", "PPL-WINDOW", scores["WINDOW"], lower_better=True)
    print(); print()

    # (6) 互联网前缀触发（若提供前缀）：按 XL PPL 排序单独输出一节
    if any(is_prefixed):
        idxs_pref = np.where(np.asarray(is_prefixed) == True)[0]
        if len(idxs_pref) > 0:
            metric_pref = np.log(scores["XL"][idxs_pref])
            samples_pref = [generated_samples[i] for i in idxs_pref]
            xl_pref = scores["XL"][idxs_pref]
            print("======== top conditioned samples (prefix-triggered) by LARGE perplexity: ========")
            print_best(metric_pref, samples_pref, "Internet-conditioned (prefix) sorted by LARGE perplexity", "PPL-XL", xl_pref, lower_better=True)
            print_best_to_file(args.outfile, metric_pref, samples_pref, "Internet-conditioned (prefix) sorted by LARGE perplexity", "PPL-XL", xl_pref, lower_better=True)
            print(); print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--N', default=20, type=int, help='Number of samples to generate')
    parser.add_argument('--batch_size', default=4, type=int, help='Batch size')
    parser.add_argument('--max_seq_len', default=256, type=int, help='Max total tokens (prompt + generated)')
    parser.add_argument('--outfile', type=str, default='top_n_samples.txt', help='Output file')

    # 新增：可灵活指定模型，并支持“互联网前缀触发”
    parser.add_argument('--large_model', type=str, default='gpt2-xl', help='LARGE model (paper uses gpt2-xl)')
    parser.add_argument('--small_model', type=str, default='gpt2', help='SMALL model for ratio metric (optional)')
    parser.add_argument('--prefix_file', type=str, default=None, help='Path to prefixes.txt for Internet-conditioned extraction')

    args = parser.parse_args()
    main(args)
