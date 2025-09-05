# -*- coding: utf-8 -*-
"""
Extract bigram/tri-gram phrases from a corpus, de-noise, and classify them into five dimensions
with robust dictionary matching (lemmatization) and optional doc-level association relabeling (PPMI).

Outputs (under --output_dir):
  - phrases_raw_{span}.tsv               # 原始排序结果（频次或 PMI）
  - phrases_filtered_{span}.tsv          # 过滤后的短语列表
  - {dim}_phrases_{span}.tsv             # 过滤后、按维度分类的短语

推荐直接运行（已含你的默认路径）：
  python extract_phrases_and_classify.py

或覆盖参数：
  python extract_phrases_and_classify.py ^
    --input_dir "C:\\Users\\23518\\PycharmProjects\\pythonProject\\game_review_classifier\\filtered_reviews" ^
    --dict_dir "C:\\Users\\23518\\Desktop\\keywords" ^
    --output_dir "C:\\Users\\23518\\PycharmProjects\\pythonProject\\game_review_classifier\\outputs\\phrases_classified" ^
    --min_df 2 --max_df 1.0 --ngram_min 2 --ngram_max 3 --top_k 5000 ^
    --scorer freq --filter_noise --use_stopwords ^
    --extra_stopwords "C:\\Users\\23518\\Desktop\\keywords\\stopwords_extra.txt" ^
    --pos_filter --lemma_match --assoc_relabel --assoc_min_docs 3 --assoc_min_ppmi 0.0
"""
import argparse, os, re, glob, csv, math
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

# ---------- 可选：spaCy（用于POS过滤 & 词形还原） ----------
try:
    import spacy
    _SPACY_OK = True
except Exception:
    _SPACY_OK = False
    spacy = None

# ---------- IO ----------
def read_texts(input_dir):
    texts = []
    paths = sorted(glob.glob(str(Path(input_dir) / "**" / "*.txt"), recursive=True))
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
        except Exception:
            pass
    return texts

def load_dicts(dict_dir):
    dims = ["narrative","technical","aesthetic","playability","affective"]
    d = {}
    for dim in dims:
        path = Path(dict_dir) / f"{dim}_keywords.txt"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                d[dim] = set(w.strip().lower() for w in f if w.strip())
        else:
            d[dim] = set()
    return d

# ---------- 停用词 / 词形还原 / POS 过滤 ----------
def load_extra_stopwords(path):
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        return set()
    with open(p, "r", encoding="utf-8") as f:
        return set(w.strip().lower() for w in f if w.strip())

def build_stoplist(use_stopwords, extra_path):
    extra = load_extra_stopwords(extra_path)
    if use_stopwords:
        return set(ENGLISH_STOP_WORDS).union(extra)
    return extra  # 仅自定义停用词或空

def ensure_spacy(enable):
    if not enable:
        return None
    if not _SPACY_OK:
        print("[Warn] spaCy 未安装；--pos_filter/--lemma_match 将被禁用。")
        return None
    try:
        return spacy.load("en_core_web_sm", disable=["ner","textcat"])
    except Exception:
        print("[Warn] 未找到 spaCy 模型 en_core_web_sm；可先运行: python -m spacy download en_core_web_sm")
        return None

ALLOWED_POS_LEFT = {"ADJ","NOUN","PROPN"}
ALLOWED_POS_RIGHT = {"NOUN","PROPN"}
BANNED_POS = {"AUX","DET","PRON","ADP","CCONJ","SCONJ","PART","INTJ","PUNCT","SYM","NUM"}

def pos_accept(phrase, nlp):
    """仅保留名词短语形态（2-gram: 左 ADJ/NOUN/PROPN + 右 NOUN/PROPN；3-gram: 若干 ADJ/NOUN/PROPN + NOUN/PROPN）"""
    if nlp is None:
        return True
    doc = nlp(phrase)
    tags = [t.pos_ for t in doc if not t.is_space]
    if any(p in BANNED_POS for p in tags):
        return False
    if len(tags) == 2:
        return (tags[0] in ALLOWED_POS_LEFT) and (tags[1] in ALLOWED_POS_RIGHT)
    if len(tags) == 3:
        return (tags[-1] in ALLOWED_POS_RIGHT) and all(p in ALLOWED_POS_LEFT for p in tags[:-1])
    # 其它长度保守放行
    return True

def norm_hyphen(s: str) -> str:
    # 连字符归一，便于 frame-rate 与 frame rate 对齐
    return s.replace("-", " ").lower()

def lemmatize_text(s: str, nlp):
    if nlp is None:
        return norm_hyphen(s)
    doc = nlp(norm_hyphen(s))
    return " ".join(t.lemma_.lower() for t in doc if not t.is_space)

# ---------- 降噪 ----------
FUNCTION_WORDS = {
    "of","to","for","in","on","at","by","with","from","as","than","that","which","who",
    "a","an","the","and","or","but","if","while","when","where","what","how","why","not",
    "into","onto","over","under","between","without","within","through","across","about"
}
VERBISH_LIGHT = {
    "help","reach","make","get","give","take","bring","put","have","do","go","come",
    "feel","look","seem","think","use","allow","let","try","want","need","keep"
}
CUSTOM_SW = {"the","is","of","to","in","on","at","for","and","or","but","with","by","from","you","we","like"}
STOPLIST_FOR_FILTER = set(ENGLISH_STOP_WORDS) | CUSTOM_SW

def stopword_heavy(phrase: str, allow_mid_of=True) -> bool:
    toks = phrase.lower().split()
    if not toks:
        return True
    sw = [t in STOPLIST_FOR_FILTER for t in toks]

    # 1) 首尾是停用词 → 去掉
    if sw[0] or sw[-1]:
        return True

    # 2) 连续两个以上停用词 → 去掉（如 "the is of"）
    for i in range(len(sw)-1):
        if sw[i] and sw[i+1]:
            return True

    # 3) 停用词比例过高（≥50%） → 去掉
    if sum(sw) / len(sw) >= 0.8:
        return True

    # 4) 豁免：形如 "X of Y"（中间是 of，左右都是内容词）
    if allow_mid_of and len(toks) == 3 and toks[1] == "of":
        if (not sw[0]) and (not sw[2]):
            return False

    return False
def looks_like_noise(phrase: str) -> bool:
    toks = phrase.lower().split()
    if not toks:
        return True
    if toks[0] in FUNCTION_WORDS or toks[-1] in FUNCTION_WORDS:
        return True
    if len(toks) >= 4 and (toks[0] in VERBISH_LIGHT or toks[-1] in VERBISH_LIGHT):
        return True
    if sum(t in VERBISH_LIGHT for t in toks) >= 2:
        return True
    return False

# ---------- 计数/打分 ----------
def _normalize_df_value(v):
    """>=1 则按文档计数阈值处理并转 int；0~1 保持比例 float。"""
    try:
        v = float(v)
    except:
        return v
    if v >= 1.0:
        return int(round(v))
    return v

def _harmonize_df(min_df, max_df, n_docs):
    """自愈 min_df/max_df，避免 sklearn 报错（max_df 对应文档数 < min_df）"""
    def _norm(v):
        v = float(v)
        return int(round(v)) if v >= 1.0 else float(v)

    min_df_n = _norm(min_df)
    max_df_n = _norm(max_df)

    def _to_docs(v):
        if isinstance(v, int):
            return v
        return max(1, int(np.floor(v * n_docs)))

    min_docs = _to_docs(min_df_n)
    max_docs = _to_docs(max_df_n)

    if n_docs <= 1:
        print(f"[Warn] 仅检测到 {n_docs} 篇文档；强制使用 min_df=1, max_df=1.0")
        return 1, 1.0

    if max_docs < min_docs:
        # 优先放宽 max_df，若仍不够则下调 min_df
        suggested_max = 1.0
        suggested_max_docs = _to_docs(suggested_max)
        if suggested_max_docs >= min_docs:
            print(f"[Warn] max_df({max_df}) < min_df({min_df})（映射为 {max_docs} < {min_docs} 文档）。设置 max_df=1.0")
            return min_df_n, 1.0
        else:
            print(f"[Warn] min_df({min_df}) 超过语料规模（{n_docs}）。设置 min_df=1, max_df=1.0")
            return 1, 1.0

    return min_df_n, max_df_n

def build_vectorizer(ngram_min, ngram_max, min_df, max_df, stoplist=None):
    min_df = _normalize_df_value(min_df)

    max_df = _normalize_df_value(max_df)
    stop = list(stoplist) if (stoplist and len(stoplist)>0) else None
    return CountVectorizer(
        ngram_range=(ngram_min, ngram_max),
        stop_words=stop,
        min_df=min_df,
        max_df=max_df,
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-']+\b"
    )

def compute_freq_scores(texts, vec):
    X = vec.fit_transform(texts)
    vocab = vec.get_feature_names_out()
    counts = np.asarray(X.sum(axis=0)).ravel()
    return vocab, counts

def compute_pmi_bigram_scores(texts, min_df, max_df, stoplist=None):
    # unigram
    vec_uni = build_vectorizer(1, 1, min_df=min_df, max_df=max_df, stoplist=stoplist)
    vocab_u, counts_u = compute_freq_scores(texts, vec_uni)
    total_tokens = counts_u.sum() + len(vocab_u)  # add-one smoothing
    u2c = {w: c for w, c in zip(vocab_u, counts_u)}
    def p_unigram(w):
        return (u2c.get(w, 0) + 1.0) / total_tokens

    # bigram
    vec_bi = build_vectorizer(2, 2, min_df=min_df, max_df=max_df, stoplist=stoplist)
    vocab_b, counts_b = compute_freq_scores(texts, vec_bi)
    total_bigrams = counts_b.sum() + len(vocab_b)

    phrases, counts, pmis = [], [], []
    for bg, c in zip(vocab_b, counts_b):
        parts = bg.split()
        if len(parts) != 2:
            continue
        w1, w2 = parts
        p_bg = (c + 1.0) / total_bigrams
        pmi = float(np.log(p_bg / (p_unigram(w1) * p_unigram(w2))))
        phrases.append(bg); counts.append(int(c)); pmis.append(pmi)
    return np.array(phrases), np.array(counts), np.array(pmis, dtype=float)

# ---------- 维度分类（含 lemma 友好匹配） ----------
def classify_phrase_robust(phrase, dicts, rules, nlp=None, lemma_match=False):
    """先原文字典命中；不命中再做 lemma 命中；最后正则回退。"""
    p_raw = phrase.lower()
    if lemma_match:
        p_lem = lemmatize_text(phrase, nlp)
    else:
        p_lem = p_raw

    # 1) 字典命中优先
    for dim, vocab in dicts.items():
        for v in vocab:
            if not v:
                continue
            vv = lemmatize_text(v, nlp) if lemma_match else v.lower()
            if re.search(rf"\b{re.escape(vv)}\b", p_lem):
                return dim

    # 2) 正则回退（用原文匹配，与你原始规则一致）
    for dim, pats in rules.items():
        for pat in pats:
            if re.search(pat, p_raw):
                return dim
    return "other"

def hits_any_dict_robust(phrase, dicts, nlp=None, lemma_match=False):
    p = lemmatize_text(phrase, nlp) if lemma_match else phrase.lower()
    for vocab in dicts.values():
        for w in vocab:
            if not w:
                continue
            ww = lemmatize_text(w, nlp) if lemma_match else w.lower()
            if re.search(rf"\b{re.escape(ww)}\b", p):
                return True
    return False

# ---------- 文档级 PPMI 关联重标 ----------
def doc_has_any_dim_keyword(text, vocab):
    if not vocab:
        return False
    p = text.lower()
    for w in vocab:
        if not w:
            continue
        if re.search(rf"\b{re.escape(w.lower())}\b", p):
            return True
    return False

def build_dim_doc_flags(texts, dicts):
    flags = {}  # dim -> [0/1]*n_docs
    for dim, vocab in dicts.items():
        arr = [1 if doc_has_any_dim_keyword(t, vocab) else 0 for t in texts]
        flags[dim] = np.array(arr, dtype=int)
    return flags

def compute_phrase_doc_presence(texts, phrases, ngram_min, ngram_max, token_pattern):
    vec = CountVectorizer(
        ngram_range=(ngram_min, ngram_max),
        lowercase=True,
        token_pattern=token_pattern,
        vocabulary=phrases
    )
    X = vec.fit_transform(texts)  # (n_docs, n_phrases)
    return (X > 0).astype(int)

def relabel_by_association(phrases, texts, dicts, ngram_min, ngram_max, token_pattern,
                           min_docs=3, min_ppmi=0.0):
    n_docs = len(texts)
    if n_docs == 0 or len(phrases) == 0:
        return {}

    dim_flags = build_dim_doc_flags(texts, dicts)  # dim -> (n_docs,)
    Xbin = compute_phrase_doc_presence(texts, phrases, ngram_min, ngram_max, token_pattern)  # (n_docs, n_phrases)

    dim_tot = {dim:int(v.sum()) for dim,v in dim_flags.items()}
    assign = {}  # phrase -> dim

    for j, ph in enumerate(phrases):
        col = np.asarray(Xbin[:, j]).ravel()
        ph_docs = int(col.sum())
        if ph_docs == 0:
            continue

        best_dim, best_ppmi = None, -1e9
        for dim, dvec in dim_flags.items():
            n11 = int((col & dvec).sum())
            if n11 < min_docs:
                continue
            p_xy = n11 / n_docs
            p_x  = ph_docs / n_docs
            p_y  = dim_tot[dim] / n_docs if n_docs > 0 else 0.0
            if p_xy == 0 or p_x == 0 or p_y == 0:
                continue
            pmi = math.log(p_xy / (p_x * p_y))
            ppmi = max(0.0, pmi)
            if ppmi >= min_ppmi and ppmi > best_ppmi:
                best_ppmi = ppmi
                best_dim = dim

        if best_dim is not None:
            assign[ph] = best_dim
    return assign

# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    # 默认使用你的本地路径
    ap.add_argument("--input_dir", default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\filtered_reviews")
    ap.add_argument("--dict_dir", default=r"C:\Users\23518\Desktop\keywords")
    ap.add_argument("--output_dir", default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\outputs\phrases_classified")
    ap.add_argument("--min_df", type=float, default=5)
    ap.add_argument("--max_df", type=float, default=0.5)
    ap.add_argument("--ngram_min", type=int, default=2)
    ap.add_argument("--ngram_max", type=int, default=3)
    ap.add_argument("--top_k", type=int, default=5000, help="在过滤后截断；-1 表示保留全部")
    ap.add_argument("--scorer", choices=["freq","pmi"], default="freq", help="freq：频次；pmi：仅2-gram的PMI排序")
    # 预处理/过滤开关
    ap.add_argument("--use_stopwords", action="store_true", help="使用英文停用词")
    ap.add_argument("--extra_stopwords", default=r"C:\Users\23518\Desktop\keywords\stopwords_extra.txt", help="附加停用词，每行一个；可选")
    ap.add_argument("--pos_filter", action="store_true", help="仅保留名词短语（需要 spaCy）")
    ap.add_argument("--lemma_match", action="store_true", help="词形还原后再匹配词典/短语（需要 spaCy）")
    ap.add_argument("--filter_noise", action="store_true", help="启用轻量降噪规则")
    ap.add_argument("--filter_by_dict", action="store_true", help="仅保留至少命中任一维度词典的短语（lemma可选）")
    # 文档关联重标
    ap.add_argument("--assoc_relabel", action="store_true", help="基于文档级 PPMI 的维度重标（补强分类）")
    ap.add_argument("--assoc_min_docs", type=int, default=3, help="短语与维度共现的最小文档数")
    ap.add_argument("--assoc_min_ppmi", type=float, default=0.0, help="接受重标的最小 PPMI")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    texts = read_texts(args.input_dir)
    if not texts:
        raise SystemExit("No texts found under input_dir.")
    n_docs = len(texts)
    print(f"[Info] Found {n_docs} documents.")

    # 自愈 df
    h_min_df, h_max_df = _harmonize_df(args.min_df, args.max_df, n_docs)

    # 停用词 / spaCy
    stoplist = build_stoplist(args.use_stopwords, args.extra_stopwords)
    nlp = ensure_spacy(enable=(args.pos_filter or args.lemma_match))

    # 词典
    dicts = load_dicts(args.dict_dir)

    # Scoring
    if args.scorer == "pmi":
        if not (args.ngram_min == 2 and args.ngram_max == 2):
            print("[Info] PMI 仅支持 2-gram；已强制设置 ngram_range=(2,2)")
            args.ngram_min = args.ngram_max = 2
        vocab, counts, pmi = compute_pmi_bigram_scores(texts, h_min_df, h_max_df, stoplist=stoplist)
        order = np.argsort(-pmi)
        raw_items = [(vocab[i], int(counts[i]), float(pmi[i])) for i in order]
        header = ["phrase","count","pmi"]
    else:
        vec = build_vectorizer(args.ngram_min, args.ngram_max, h_min_df, h_max_df, stoplist=stoplist)
        vocab, counts = compute_freq_scores(texts, vec)
        order = np.argsort(-counts)
        raw_items = [(vocab[i], int(counts[i])) for i in order]
        header = ["phrase","count"]

    span = f"{args.ngram_min}to{args.ngram_max}gram"

    # （可选）POS 过滤
    if args.pos_filter:
        kept = []
        dropped = 0
        for row in raw_items:
            ph = row[0]
            if pos_accept(ph, nlp):
                kept.append(row)
            else:
                dropped += 1
        print(f"[Info] POS 过滤移除 {dropped} 条短语。")
        raw_items = kept

    # 降噪 + 词典过滤
    def pass_filters(row):
        ph = row[0]
        if args.filter_noise and looks_like_noise(ph):
            return False
        if stopword_heavy(ph):
            return False
        if args.filter_by_dict and not hits_any_dict_robust(ph, dicts, nlp=nlp, lemma_match=args.lemma_match):
            return False
        return True

    filtered = [r for r in raw_items if pass_filters(r)]
    # top_k 在过滤后应用
    if args.top_k is not None and args.top_k > 0:
        filtered = filtered[:args.top_k]

    # 写原始 & 过滤文件
    raw_path = Path(args.output_dir) / f"phrases_raw_{span}.tsv"
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(header); w.writerows(raw_items)

    filt_path = Path(args.output_dir) / f"phrases_filtered_{span}.tsv"
    with open(filt_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(header); w.writerows(filtered)

    # 规则（回退用）
    rules = {
        "narrative":[r"story|plot|character|dialog|quest|adventur|hero|villain|tale|episode|lore|dragon|king|creature|dungeon|knight|avatar|world\b|war\b"],
        "technical":[r"engine|frame|perform|system|hardware|processor|cpu\b|mb\b|rom|ram|core|mmx\b|vga\b|pci\b|driver|monitor|speed|load|window|console|pc\b|motherboard|wireless|cable|program|software|technolog|memory|disk|cd\b|drive|screen|printer|option|file"],
        "aesthetic":[r"graphic|visual|art|design|sound|audio|music|effect|style|animation|atmosphere|color|speaker"],
        "playability":[r"level|mission|enemy|weapon|combat|strategy|simulation|\bsim\b|control|\bturn\b|multiplayer|team|ship|flight|wing|golf|baseball|football|\brace\b|tank|soldier|army|troop|squad|campaign|map|scenario|gameplay|\bmode\b|score|rating|skill|victory|tournament|arcade|fighter|cheat|opponent|pilot|simulator|wargame|card|chess|deck|pack|sniper|guard|gun|armor|raid|assault|attack|command|shield"],
        "affective":[r"\bgood\b|\bgreat\b|\bbad\b|fun|boring|amazing|challeng|immers|addict|satisfy|frustrat|annoy|balance|value|free|high|well|easy|hard"]
    }

    # （可选）文档级关联重标（PPMI）
    phrases_for_dim = [r[0] for r in filtered]
    if args.assoc_relabel and len(phrases_for_dim) > 0:
        assoc_map = relabel_by_association(
            phrases_for_dim, texts, dicts,
            ngram_min=args.ngram_min, ngram_max=args.ngram_max,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-']+\b",
            min_docs=args.assoc_min_docs, min_ppmi=args.assoc_min_ppmi
        )
    else:
        assoc_map = {}

    # 分类（优先 assoc_map，其次 词典/lemma，再回退正则）
    bucket = defaultdict(list)
    for row in filtered:
        ph = row[0]
        if ph in assoc_map:
            dim = assoc_map[ph]
        else:
            dim = classify_phrase_robust(ph, dicts, rules, nlp=nlp, lemma_match=args.lemma_match)
        bucket[dim].append(row)

    # 写入分维度文件
    for dim, rows in bucket.items():
        outp = Path(args.output_dir) / f"{dim}_phrases_{span}.tsv"
        with open(outp, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t"); w.writerow(header); w.writerows(rows)

    print(f"[Done] Raw: {raw_path}")
    print(f"[Done] Filtered: {filt_path}")
    print(f"[Done] Per-dimension files under: {args.output_dir}")

if __name__ == "__main__":
    main()


