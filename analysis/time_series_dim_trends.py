# -*- coding: utf-8 -*-
"""
Build time-series by dimension using existing word & phrase lexicons.
Outputs:
  - dim_year_counts.csv     # 每年各维度的（短语计数 + 单词计数-去重）合计
  - dim_year_shares.csv     # 占比（按年归一化）
  - dim_trends.png          # 折线图（每个维度一条线）
Notes:
  - 若安装了 spaCy，将进行词形还原与“短语优先”去重；否则使用降级正则匹配。
  - 年份默认从文件名中提取（匹配 1980-2009 的 4 位数），也可用 --meta_csv 提供 filename,year 映射。
"""

import argparse, re, glob, csv, os, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# === NEW: tqdm 进度条 ===
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# ---------- 可选：spaCy 词形还原 ----------
try:
    import spacy
    _SPACY_OK = True
except Exception:
    _SPACY_OK = False
    spacy = None

DIMENSIONS = ["narrative","technical","aesthetic","playability","affective"]

def extract_year_from_name(name: str):
    m = re.findall(r"(19[8-9]\d|200\d)", name)
    if not m:
        return None
    return int(m[-1])

def read_corpus(input_dir, meta_csv=None):
    files = sorted(glob.glob(str(Path(input_dir) / "**" / "*.txt"), recursive=True))
    meta = {}
    if meta_csv and Path(meta_csv).exists():
        df = pd.read_csv(meta_csv)
        # 需要包含至少 'filename' 和 'year'
        cols = {c.lower(): c for c in df.columns}
        if "filename" in cols and "year" in cols:
            for _, r in df.iterrows():
                meta[str(r[cols["filename"]])] = int(r[cols["year"]])

    docs = []
    iter_files = files
    if tqdm is not None:
        iter_files = tqdm(files, desc="Reading .txt files", unit="file")

    for p in iter_files:
        try:
            txt = Path(p).read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            if tqdm is None:
                print(f"[Warn] Read failed: {p} -> {e}")
            else:
                tqdm.write(f"[Warn] Read failed: {p} -> {e}")
            continue
        base = Path(p).name
        year = meta.get(base) if meta else None
        if year is None:
            year = extract_year_from_name(base)
        if year is None:
            # 若解析不到年份则跳过
            continue
        docs.append({"path": p, "name": base, "year": year, "text": txt})
    return docs

def load_word_lexicons(word_lex_dir):
    out = {d:set() for d in DIMENSIONS}
    for dim in DIMENSIONS:
        f = Path(word_lex_dir) / f"{dim}_keywords.txt"
        if f.exists():
            words = [w.strip().lower() for w in f.read_text(encoding="utf-8").splitlines() if w.strip()]
            out[dim].update(words)
    return out

def read_phrases_file(path: Path):
    phrases = []
    if path.suffix.lower()==".tsv":
        try:
            df = pd.read_csv(path, sep="\t")
        except Exception:
            df = pd.read_csv(path, sep="\t", header=None, names=["phrase","count"])
        col = "phrase" if "phrase" in df.columns else df.columns[0]
        phrases = [str(x).strip().lower() for x in df[col].tolist() if str(x).strip()]
    else:
        phrases = [w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()]
    return phrases

def load_phrase_lexicons(phrase_lex_dir):
    out = {d:set() for d in DIMENSIONS}
    if not phrase_lex_dir or not Path(phrase_lex_dir).exists():
        return out
    for dim in DIMENSIONS:
        cand = sorted(list(Path(phrase_lex_dir).glob(f"{dim}_phrases*.tsv"))+
                      list(Path(phrase_lex_dir).glob(f"{dim}_phrases*.txt")))
        phrases = []
        for f in cand:
            phrases += read_phrases_file(f)
        out[dim].update(phrases)
    return out

def norm_text_basic(s: str):
    s = s.lower()
    s = s.replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    return s

def build_phrase_pattern(phrase: str):
    toks = phrase.strip().split()
    if not toks:
        return None
    parts = []
    for i, t in enumerate(toks):
        if i == len(toks)-1:
            parts.append(re.escape(t)+r"s?")
        else:
            parts.append(re.escape(t))
    mid = r"[ -]+"
    patt = r"\b" + mid.join(parts) + r"\b"
    return re.compile(patt)

def compile_phrase_patterns(phrase_lex):
    compiled = {d:[] for d in DIMENSIONS}
    dims = list(phrase_lex.keys())
    iterable = dims
    if tqdm is not None:
        iterable = tqdm(dims, desc="Compiling phrase patterns", unit="dim")
    for dim in iterable:
        for p in phrase_lex[dim]:
            pat = build_phrase_pattern(p)
            if pat:
                compiled[dim].append((p, pat))
    return compiled

def ensure_spacy():
    if not _SPACY_OK:
        return None
    try:
        return spacy.load("en_core_web_sm", disable=["ner","textcat"])
    except Exception:
        print("[Warn] spaCy model not available; run: python -m spacy download en_core_web_sm")
        return None

def count_by_dim_in_doc(doc_text, word_lex, phrase_patterns, nlp=None):
    text_norm = norm_text_basic(doc_text)
    dim_phrase_counts = Counter()
    dim_word_counts = Counter()

    # 1) 短语计数 + 记录已占用字符跨度
    occupied_spans = []
    for dim, pats in phrase_patterns.items():
        for raw, pat in pats:
            for m in pat.finditer(text_norm):
                dim_phrase_counts[dim] += 1
                occupied_spans.append((m.start(), m.end()))
    # 合并跨度
    if occupied_spans:
        occupied_spans.sort()
        merged = []
        cur_s, cur_e = occupied_spans[0]
        for s,e in occupied_spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))
        occupied_spans = merged

    # 2) 单词计数
    if nlp is not None:
        doc = nlp(text_norm)
        lemma2dims = defaultdict(set)
        for dim, vocab in word_lex.items():
            for w in vocab:
                lemma2dims[w.lower()].add(dim)
        for tok in doc:
            if tok.is_space:
                continue
            i0, i1 = tok.idx, tok.idx + len(tok.text)
            skip = False
            for s,e in occupied_spans:
                if i0 >= s and i1 <= e:
                    skip = True
                    break
            if skip:
                continue
            lem = tok.lemma_.lower()
            if lem in lemma2dims:
                for dim in lemma2dims[lem]:
                    dim_word_counts[dim] += 1
    else:
        for dim, vocab in word_lex.items():
            for w in vocab:
                w = w.lower().strip()
                if not w:
                    continue
                pat = re.compile(rf"\b{re.escape(w)}s?\b")
                hits = pat.findall(text_norm)
                if hits:
                    dim_word_counts[dim] += len(hits)

    return dim_phrase_counts, dim_word_counts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir",
                    default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\filtered_reviews",
                    help="Folder with .txt files (one issue per file).")
    ap.add_argument("--meta_csv", default=r"C:\Users\23518\Desktop\论文2\meta_filename_year.csv",
                    help="CSV with columns filename,year.")
    ap.add_argument("--word_lex_dir", default=r"C:\Users\23518\Desktop\keywords",
                    help="Folder containing {dim}_keywords.txt")
    ap.add_argument("--phrase_lex_dir",
                    default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\outputs\phrases_classified",
                    help="Folder containing {dim}_phrases*.tsv/txt")
    ap.add_argument("--out_dir",
                    default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\outputs\dim_trends")
    ap.add_argument("--no_progress", action="store_true",
                    help="Disable tqdm progress bars.")
    args = ap.parse_args()

    # 可选关闭进度条
    if args.no_progress:
        local_tqdm = None
    else:
        local_tqdm = tqdm

    # 输出目录
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # 读语料
    docs = read_corpus(args.input_dir, args.meta_csv)
    if not docs:
        raise SystemExit("No docs with valid years found.")
    years = sorted({d["year"] for d in docs})
    print(f"[Info] Loaded {len(docs)} docs across {len(years)} years: {years[0]}–{years[-1]}")

    # 词库
    word_lex = load_word_lexicons(args.word_lex_dir)
    phrase_lex = load_phrase_lexicons(args.phrase_lex_dir)
    phrase_pats = compile_phrase_patterns(phrase_lex)

    # spaCy（若可用）
    nlp = ensure_spacy()

    # 聚合
    per_year_phrase = {y: Counter() for y in years}
    per_year_word   = {y: Counter() for y in years}

    # === NEW: 逐文档计数进度条 ===
    iterator_docs = docs
    if local_tqdm is not None:
        iterator_docs = local_tqdm(docs, desc="Counting per document", unit="doc")

    for d in iterator_docs:
        try:
            pc, wc = count_by_dim_in_doc(d["text"], word_lex, phrase_pats, nlp=nlp)
            y = d["year"]
            per_year_phrase[y].update(pc)
            per_year_word[y].update(wc)
        except Exception as e:
            if local_tqdm is not None:
                local_tqdm.write(f"[Warn] Count failed: {d['name']} -> {e}")
            else:
                print(f"[Warn] Count failed: {d['name']} -> {e}")

    # 合并（短语 + 单词）
    rows = []
    iterator_years = years
    if local_tqdm is not None:
        iterator_years = local_tqdm(years, desc="Aggregating per year", unit="year")

    for y in iterator_years:
        row = {"year": y}
        total = 0
        for dim in DIMENSIONS:
            val = per_year_phrase[y][dim] + per_year_word[y][dim]
            row[dim] = int(val)
            total += val
        row["total"] = int(total)
        rows.append(row)
    df_counts = pd.DataFrame(rows).sort_values("year")

    # 占比
    share_cols = ["year"] + DIMENSIONS
    df_share = df_counts[share_cols].copy()
    denom = df_share[DIMENSIONS].sum(axis=1).replace(0, np.nan)
    for dim in DIMENSIONS:
        df_share[dim] = df_share[dim] / denom

    # 保存 CSV
    counts_path = Path(args.out_dir) / "dim_year_counts.csv"
    shares_path = Path(args.out_dir) / "dim_year_shares.csv"
    df_counts.to_csv(counts_path, index=False)
    df_share.to_csv(shares_path, index=False)
    print(f"[Done] Saved {counts_path}")
    print(f"[Done] Saved {shares_path}")

    # 画图
    if local_tqdm is not None:
        pbar = local_tqdm(total=1, desc="Plotting & saving figure", unit="step")
    fig, ax = plt.subplots(figsize=(10, 5))
    for dim in DIMENSIONS:
        ax.plot(df_counts["year"], df_share[dim], label=dim)
    ax.set_xlabel("Year")
    ax.set_ylabel("Share")
    ax.set_title("Dimension Shares Over Time")
    ax.legend()
    fig.tight_layout()
    out_png = Path(args.out_dir) / "dim_trends.png"
    plt.savefig(out_png, dpi=180)
    if local_tqdm is not None:
        pbar.update(1)
        pbar.close()
    print(f"[Done] Saved {out_png}")

if __name__ == "__main__":
    main()
