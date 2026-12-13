#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WRHW 数据预处理：作文语料 -> 词表 + 定长 token 流 + SFT 指令对。

用法（在 WRHW/ 目录下）：
    python prepare_data.py --src "C:/Users/m1772/zuowen_corpus/output" --out data

可选：把当初筛选时落选的候选池也吃进来，语料能从 5.5M 字扩到 ~2.5M0 字。
    python prepare_data.py --src .../output --out data \
        --extra_zuowen .../pool/candidates_epub.csv \
        --extra_bnu    .../pool/pool_bnu.csv
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
import unicodedata
from collections import Counter

from tokenizer import CharVocab

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEED = 1337
VAL_RATIO = 0.05          # 按整篇切分，保证验证集不泄漏进训练
MIN_BODY = 20             # 正文最短字符数
MAX_BODY = 2000           # 超长截断（本语料最长 1000 字，基本用不到）
MIN_HAN_RATIO = 0.60      # 汉字占比下限，挡掉乱码/中英混杂

ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"), None)

# NFKC 会把中文全角标点「兼容分解」成半角：，。！？：；（）全变成 ,。!?:;()
# 这会把作文的标点风格彻底破坏（实测半角逗号成了全库第 4 高频字符）。
# 所以 NFKC 之后必须把这些半角标点还原回中文全角。
CJK_PUNCT_RESTORE = {
    ",": "，", "!": "！", "?": "？", ":": "：", ";": "；",
    "(": "（", ")": "）", "【": "【", "】": "】",
}


def restore_cjk_punct(s: str) -> str:
    """把 NFKC 压成半角的中文标点还原回全角，并把半角引号成对恢复。"""
    if not s:
        return ""
    s = s.replace("...", "……").replace("。。。", "……")
    out = []
    n = len(s)
    for i, ch in enumerate(s):
        if ch == ".":
            # 小数点保护：两侧都是数字时不转换
            prev_d = i > 0 and s[i - 1].isdigit()
            next_d = i + 1 < n and s[i + 1].isdigit()
            out.append("." if (prev_d and next_d) else "。")
        elif ch in CJK_PUNCT_RESTORE:
            out.append(CJK_PUNCT_RESTORE[ch])
        else:
            out.append(ch)
    s = "".join(out)
    # 半角双引号 -> 中文成对引号（中文语料里几乎不出现真正的半角引号）
    res, opening = [], True
    for ch in s:
        if ch == '"':
            res.append("“" if opening else "”")
            opening = not opening
        else:
            res.append(ch)
    return "".join(res)


def normalize_body(s: str) -> str:
    """统一下标点、收敛空白、去掉页眉页脚式垃圾。"""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)  # 半角->全角标点等（对中文安全）
    s = restore_cjk_punct(s)              # 把 NFKC 压坏的标点还原回中文全角
    s = s.translate(ZERO_WIDTH)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u3000", " ")                     # 全角空格
    # 逐行去首尾空白
    lines = [ln.strip() for ln in s.split("\n")]
    # 连续空行压成一个换行
    out, blank = [], False
    for ln in lines:
        if not ln:
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(ln)
            blank = False
    s = "\n".join(out).strip()
    # 多余空格压成一个（中文里极少需要空格）
    s = re.sub(r"[ \t]{2,}", " ", s)
    # 结尾常见的字数标注，双保险
    s = re.sub(r"[（(【\[]?\s*(字数|全文)?\s*[:：]?\s*\d{2,5}\s*(个)?字\s*[)）】\]]?\s*$", "", s)
    return s.strip()


def han_ratio(s: str) -> float:
    if not s:
        return 0.0
    han = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    return han / len(s)


def fingerprint(s: str, n: int = 150) -> str:
    return re.sub(r"\s+", "", s)[:n]


def clean_title(t: str) -> str:
    t = unicodedata.normalize("NFKC", (t or "").strip())
    t = restore_cjk_punct(t)          # 标题同样要把全角标点还原回来
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[《》【】\[\]]", "", t)
    return t[:30].strip()


# 各年级的字数带中心（取自语料 README 的《课程标准》区间，合并上下册后取中点）。
# 作文网站点的年级标签错标率很高（抽查只有 53% 落在年级字数带内），
# 因此候选池部分改为「按篇幅反推年级」，比信任错标更可靠。
GRADE_CENTERS = [(1, 130), (2, 215), (3, 305), (4, 420), (5, 540),
                 (6, 650), (7, 690), (8, 750), (9, 800)]


def grade_for_length(nchars):
    return min(GRADE_CENTERS, key=lambda gc: abs(gc[1] - nchars))[0]


def make_doc_text(title, grade, nchars, body):
    """预训练文档格式：前置元信息 + 正文。<bos>/<eos> 由 encode 添加。"""
    return f"标题：{title}｜年级：{grade}｜字数：{nchars}\n{body}"


def iter_corpus_jsonl(src):
    """读取 output/*.jsonl。"""
    files = sorted(glob.glob(os.path.join(src, "*.jsonl")))
    if not files:
        raise SystemExit(f"[ERR] 在 {src} 下没找到 .jsonl 文件")
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_extra_zuowen(path):
    """候选池 candidates_epub.csv: title,grade,char_count,content"""
    import csv

    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            content = row.get("content") or ""
            yield {
                "标题": clean_title(row.get("title") or row.get("title_raw") or ""),
                "年级": int(row.get("grade") or 0),
                "册别": "",
                "字数": len(re.sub(r"\s+", "", content)),
                "正文": content,
            }


def iter_extra_bnu(path):
    """北师大考场作文 pool_bnu.csv: source,grade,title,content,char_count"""
    import csv

    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            content = row.get("content") or ""
            yield {
                "标题": clean_title(row.get("title") or "无题"),
                "年级": int(row.get("grade") or 0),
                "册别": "",
                "字数": len(re.sub(r"\s+", "", content)),
                "正文": content,
            }


def collect_docs(args):
    raw, seen_fp, seen_title_body = [], set(), set()
    stat = Counter()
    meta_rng = random.Random(SEED)   # 决定每篇是否带元信息前缀，保证可复现

    def absorb(rec, source):
        stat[source + "_read"] += 1
        body = normalize_body(rec.get("正文") or "")
        title = clean_title(rec.get("标题") or "")
        grade = int(rec.get("年级") or 0)
        if not title:
            title = "无题"
            stat["drop_no_title"] += 1
        if len(body) < MIN_BODY:
            stat["drop_too_short"] += 1
            return
        if len(body) > MAX_BODY:
            body = body[:MAX_BODY]
            stat["truncated"] += 1
        if han_ratio(body) < MIN_HAN_RATIO:
            stat["drop_han_low"] += 1
            return
        if grade and not (1 <= grade <= 9):
            stat["drop_grade_bad"] += 1
            return
        fp = fingerprint(body)
        if fp in seen_fp:
            stat["drop_dup_body"] += 1
            return
        seen_fp.add(fp)
        tb = (title, fingerprint(body, 60))
        if tb in seen_title_body:
            stat["drop_dup_title_body"] += 1
            return
        seen_title_body.add(tb)
        nchars = len(re.sub(r"\s+", "", body))
        if source == "pool" and args.grade_from_length:
            grade = grade_for_length(nchars)
            stat["grade_relabeled"] += 1
        # 一部分文档去掉「标题/年级/字数」前缀，让模型也能应付「裸开头」续写，
        # 否则推理时直接给一句「秋天到了，」属于分布外输入，会过早输出 <eos>。
        if args.no_meta_ratio > 0 and meta_rng.random() < args.no_meta_ratio:
            text = body
            stat["no_meta_prefix"] += 1
        else:
            text = make_doc_text(title, grade, nchars, body)
        raw.append({
            "title": title,
            "grade": grade,
            "nchars": nchars,
            "body": body,
            "text": text,
            "source": source,
        })
        stat[source + "_keep"] += 1

    for rec in iter_corpus_jsonl(args.src):
        absorb(rec, "output")
    if args.extra_zuowen:
        for rec in iter_extra_zuowen(args.extra_zuowen):
            absorb(rec, "pool")
    if args.extra_bnu:
        for rec in iter_extra_bnu(args.extra_bnu):
            absorb(rec, "bnu")
    if args.max_extra and len(raw) > args.max_extra:
        random.Random(SEED).shuffle(raw)
        raw = raw[: args.max_extra]
    return raw, stat


def build_sft_pairs(docs):
    """把作文改写成「指令 -> 作文」对。同一个标题/年级，多种问法，提升鲁棒性。"""
    templates = [
        "请以《{title}》为题，写一篇{grade}年级水平的作文，约{nchars}字。",
        "写一篇题为《{title}》的作文，要求{grade}年级，{nchars}字左右。",
        "{grade}年级作文：{title}（约{nchars}字）",
        "我想练{grade}年级的作文，题目是《{title}》，大概{nchars}字。",
        "请帮我写一篇《{title}》，读者是{grade}年级学生，大约{nchars}字。",
        "围绕《{title}》写一篇{nchars}字的记叙文，{grade}年级。",
    ]
    rng = random.Random(SEED)
    pairs = []
    for d in docs:
        grade = d["grade"] if d["grade"] else rng.randint(3, 9)
        tpl = templates[rng.randrange(len(templates))]
        prompt = tpl.format(title=d["title"], grade=grade, nchars=d["nchars"])
        pairs.append({"prompt": prompt, "answer": d["body"], "meta": {
            "title": d["title"], "grade": grade, "nchars": d["nchars"]}})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="output 目录，内含 *.jsonl")
    ap.add_argument("--out", default="data", help="输出目录")
    ap.add_argument("--extra_zuowen", default=None, help="候选池 candidates_epub.csv")
    ap.add_argument("--extra_bnu", default=None, help="北师大池 pool_bnu.csv")
    ap.add_argument("--max_extra", type=int, default=0, help="额外语料上限（0=不限）")
    ap.add_argument("--no_grade_from_length", action="store_true",
                    help="候选人池不按篇幅反推年级（默认会反推，因为站点年级标签错标严重）")
    ap.add_argument("--val_ratio", type=float, default=VAL_RATIO)
    ap.add_argument("--min_count", type=int, default=1, help="字符最低词频")
    ap.add_argument("--no_meta_ratio", type=float, default=0.15,
                    help="多大比例的文档去掉元信息前缀（让裸开头续写也在分布内，默认 0.15）")
    args = ap.parse_args()
    args.grade_from_length = not args.no_grade_from_length

    os.makedirs(args.out, exist_ok=True)
    print("=" * 68)
    print("WRHW 数据预处理")
    print("=" * 68)

    docs, stat = collect_docs(args)
    if not docs:
        raise SystemExit("[ERR] 没有可用文档")

    print("\n[1/5] 语料读取与清洗")
    for k in sorted(stat):
        print(f"      {k:28s} {stat[k]}")
    print(f"      {'可用文档':28s} {len(docs)}")

    # ---- 切分：按整篇分，保证验证集独立 ----
    rng = random.Random(SEED)
    idx = list(range(len(docs)))
    rng.shuffle(idx)
    n_val = max(20, int(len(docs) * args.val_ratio))
    val_idx, train_idx = set(idx[:n_val]), set(idx[n_val:])
    train_docs = [d for i, d in enumerate(docs) if i in train_idx]
    val_docs = [d for i, d in enumerate(docs) if i in val_idx]
    print(f"\n[2/5] 切分  train={len(train_docs)} 篇  val={len(val_docs)} 篇")

    # ---- 词表（只用训练集构建，避免验证集信息泄漏）----
    vocab = CharVocab.build([d["text"] for d in train_docs], min_count=args.min_count)
    vocab_path = os.path.join(args.out, "vocab.json")
    vocab.save(vocab_path)
    unk_tok = sum(vocab.unk_rate(d["text"]) * len(d["text"]) for d in train_docs)
    print(f"\n[3/5] 词表  size={len(vocab)}  -> {vocab_path}")
    print(f"      训练集 OOV 字符率 = {unk_tok / sum(len(d['text']) for d in train_docs):.5%}")
    print(f"      最高频 10 字: {''.join(vocab.itos[4:14])}")

    # ---- 编码 + 写 bin ----
    def encode_all(subset):
        ids = []
        for d in subset:
            ids.append(vocab.BOS)
            ids.extend(vocab.encode(d["text"]))
            ids.append(vocab.EOS)
        return ids

    import array

    def write_bin(path, ids):
        arr = array.array("H", ids)
        with open(path, "wb") as f:
            arr.tofile(f)
        return len(ids)

    train_ids = encode_all(train_docs)
    val_ids = encode_all(val_docs)
    n_train = write_bin(os.path.join(args.out, "train.bin"), train_ids)
    n_val_tok = write_bin(os.path.join(args.out, "val.bin"), val_ids)

    # ---- SFT 指令对 ----
    sft_train = build_sft_pairs(train_docs)
    sft_val = build_sft_pairs(val_docs)
    for name, pairs in (("sft_train.jsonl", sft_train), ("sft_val.jsonl", sft_val)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ---- 元信息 ----
    lens = sorted(d["nchars"] for d in docs)
    meta = {
        "vocab_size": len(vocab),
        "n_docs": len(docs),
        "n_train_docs": len(train_docs),
        "n_val_docs": len(val_docs),
        "n_train_tokens": n_train,
        "n_val_tokens": n_val_tok,
        "n_sft_train": len(sft_train),
        "n_sft_val": len(sft_val),
        "chars_min": lens[0],
        "chars_median": lens[len(lens) // 2],
        "chars_mean": round(sum(lens) / len(lens), 1),
        "chars_max": lens[-1],
        "chars_total_body": sum(lens),
        "sources": dict(sorted(Counter(d["source"] for d in docs).items())),
        "unknown_or_zero_grade": sum(1 for d in docs if not d["grade"]),
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n[4/5] token 流")
    print(f"      train.bin  {n_train:>10,} tokens ({n_train*2/1e6:.1f} MB)")
    print(f"      val.bin    {n_val_tok:>10,} tokens ({n_val_tok*2/1e6:.1f} MB)")
    print(f"\n[5/5] SFT   train={len(sft_train)}  val={len(sft_val)}")

    print("\n" + "-" * 68)
    print("统计摘要")
    print(f"  正文总字数   {meta['chars_total_body']:,}")
    print(f"  篇幅         min={meta['chars_min']} median={meta['chars_median']} "
          f"mean={meta['chars_mean']} max={meta['chars_max']}")
    print(f"  来源         {meta['sources']}")
    print(f"  token/字     {n_train / max(1, meta['chars_total_body'] * (1 - args.val_ratio)):.3f}")
    # 训练量建议
    tok = n_train
    for name, pc in (("tiny", 1.0e6), ("small", 16.0e6), ("medium", 39.0e6)):
        print(f"  {name:6s}({pc/1e6:5.1f}M 参数) Chinchilla 需要 {20*pc/1e6:7.1f}M tokens，"
              f"当前语料可覆盖 {tok/(20*pc):6.1%}（需靠多 epoch 补偿）")
    print("-" * 68)
    print("\n完成。下一步： python train.py --preset small --data_dir data --out_dir out")


if __name__ == "__main__":
    main()
