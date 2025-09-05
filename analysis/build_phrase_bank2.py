# -*- coding: utf-8 -*-
"""
Build dimension-specific phrase bank using KeyBERT + Word2Vec (speed-optimized)
- Reads .txt files from INPUT_DIR (one issue per file)
- Extracts 1–3 word keyphrases per doc with KeyBERT (cost-reduced)
- Trains Word2Vec on the same corpus via quick tokenization (no spaCy)
- Aligns candidates to dimensions via embedding similarity
- Only runs spaCy on SHORT PHRASES (batch lemmatization); no full-corpus spaCy
- Exports CSV/JSON with scores; optional caching

Usage:
  python build_phrase_bank.py --input_dir /path/to/txts --out_dir ./out
Options:
  --topn_keybert 15
  --min_df 5 --max_df 0.5
  --sim_threshold 0.45
  --w2v_topn 15 --w2v_min_count 3 --w2v_window 5 --w2v_dim 200
  --seed_dir <folder of *.txt, filenames=dimensions>
  --cache_dir <optional folder to store/load keybert & lemma cache>
"""

import argparse, re, json, os, pickle
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

# --- NLP / ML stack ---
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT
from gensim.models import Word2Vec


# --------------------------- seeds loader ---------------------------
def load_seed_lexicon(seed_dir):
    seed_dir = Path(seed_dir)
    lexicon = {}
    for f in seed_dir.glob("*.txt"):
        dim = f.stem.lower()
        with f.open("r", encoding="utf-8") as fin:
            terms = [line.strip() for line in fin if line.strip()]
        lexicon[dim] = terms
    return lexicon


# --------------------------- global config ---------------------------
STOPWORD_EXTRA = {
    "the", "is", "of", "to", "in", "on", "at", "for", "and", "or", "but", "with", "by", "from",
    "you", "we", "like", "it", "this", "that", "these", "those"
}
STOPWORDS = set(ENGLISH_STOP_WORDS) | STOPWORD_EXTRA

KEEP_HYPHEN_APOS = True
PHRASE_MAX_STOPWORD_RATIO = 0.4
KEYBERT_MAX_CHARS = 50000  # 避免在超长文章上过度计算

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")


# ------------------------ helpers -----------------------------
def normalize_text(s: str) -> str:
    s = s.lower()
    s = s.replace("frame-rate", "frame rate")
    s = re.sub(r"\s+", " ", s)
    return s


def quick_tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def stopword_ratio(phrase: str) -> float:
    ws = phrase.split()
    if not ws:
        return 1.0
    sw = sum(1 for w in ws if w in STOPWORDS)
    return sw / len(ws)


def filter_phrase(text: str) -> bool:
    text = text.strip()
    if not text:
        return False
    if stopword_ratio(text) > PHRASE_MAX_STOPWORD_RATIO:
        return False
    ws = text.split()
    if ws[0] in STOPWORDS or ws[-1] in STOPWORDS:
        return False
    return True


def phrase_shape_ok_spacy(tokens_triplets):
    # tokens_triplets: [(surface, lemma, POS), ...]
    if not tokens_triplets:
        return False
    pos_seq = [p for _, _, p in tokens_triplets]
    words = [w for w, _, _ in tokens_triplets]
    # 允许 NOUN/PROPN of NOUN/PROPN（如 Legend of Zelda）
    if len(words) >= 3:
        for i in range(1, len(words) - 1):
            if words[i].lower() == "of" and pos_seq[i - 1] in {"NOUN", "PROPN"} and pos_seq[i + 1] in {"NOUN", "PROPN"}:
                return True
    # 要求至少有一个 NOUN/PROPN，且最后一个为 NOUN/PROPN
    return ("NOUN" in pos_seq or "PROPN" in pos_seq) and (pos_seq[-1] in {"NOUN", "PROPN"})


# ------------------------ pipeline -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir",
                    default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\filtered_reviews")
    ap.add_argument("--out_dir",
                    default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\outputs\KeyBERT_phrases_classified2")
    ap.add_argument("--seed_dir", default=r"C:\Users\23518\Desktop\keywords")
    # --year_mapping_file 参数保持不变
    ap.add_argument("--year_mapping_file", default=r"C:\Users\23518\Desktop\论文2\meta_filename_year.csv",
                    help="CSV file with filename to year mapping")
    ap.add_argument("--cache_dir", default=None, help="Optional cache folder to store/load keybert & lemma maps")

    ap.add_argument("--topn_keybert", type=int, default=15)
    ap.add_argument("--min_df", type=int, default=5)
    ap.add_argument("--max_df", type=float, default=0.5)
    ap.add_argument("--sim_threshold", type=float, default=0.45)

    ap.add_argument("--w2v_topn", type=int, default=15)
    ap.add_argument("--w2v_min_count", type=int, default=5)
    ap.add_argument("--w2v_window", type=int, default=5)
    ap.add_argument("--w2v_dim", type=int, default=100)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # ---------- load seeds ----------
    SEED_LEXICON = load_seed_lexicon(args.seed_dir)

    # ---------- 加载年份映射文件 ----------
    print("Loading year mapping file...")
    try:
        year_map_df = pd.read_csv(args.year_mapping_file)
        # 确保列名正确，这里假设是 'filename' 和 'year'
        year_map = dict(zip(year_map_df['filename'], year_map_df['year']))
    except FileNotFoundError:
        print(f"错误: 年份映射文件 '{args.year_mapping_file}' 未找到。程序退出。")
        return
    except KeyError:
        print(f"错误: 年份映射文件 '{args.year_mapping_file}' 中必须包含 'filename' 和 'year' 两列。程序退出。")
        return

    # ---------- load embedder & KeyBERT ----------
    print("Loading SentenceTransformer (for KeyBERT & centroids)…")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    kw_model = KeyBERT(model=embedder)

    # ---------- read corpus ----------
    print("Reading corpus…")
    files = sorted([p for p in in_dir.glob("*.txt") if p.is_file()])
    docs_raw = []
    for p in files:
        # 使用 p.name (包含扩展名) 进行匹配
        year = year_map.get(p.name)
        if year is None:
            continue  # 跳过在映射文件中找不到年份的文件
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            txt = p.read_text(encoding="latin-1", errors="ignore")
        docs_raw.append((p.name, normalize_text(txt), year))

    # RECOMMENDED: 增加关键调试步骤，检查是否有文件被成功加载
    if not docs_raw:
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("!! 严重错误：没有任何文档被成功加载。程序无法继续。")
        print("!! 请检查您的 --year_mapping_file 文件中的 'filename' 列")
        print("!! 是否与 --input_dir 文件夹中的文件名（包括 .txt 扩展名）完全匹配。")
        example_filename = files[0].name if files else "（输入文件夹为空）"
        print(f"!! 例如，文件夹中的一个文件名是: '{example_filename}'")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        return  # 直接退出
    else:
        print(f"成功加载了 {len(docs_raw)} 个文档进行处理。")

    # ---------- KeyBERT extraction (cost-reduced) ----------
    keybert_cache_p = cache_dir / "all_doc_phrases.pkl" if cache_dir else None

    if keybert_cache_p and keybert_cache_p.exists():
        print(f"Loading cached KeyBERT results: {keybert_cache_p}")
        with open(keybert_cache_p, "rb") as f:
            all_doc_phrases = pickle.load(f)
    else:
        print("Extracting keyphrases with KeyBERT…")
        all_doc_phrases = []  # list of (phrase, score, year, fname)
        for fname, doc_text, year in tqdm(docs_raw):
            if len(doc_text) > KEYBERT_MAX_CHARS:
                doc_text = doc_text[:KEYBERT_MAX_CHARS]
            kp = kw_model.extract_keywords(
                doc_text,
                keyphrase_ngram_range=(1, 3),
                stop_words=None,
                top_n=min(args.topn_keybert, 10),
                use_mmr=False,
                nr_candidates=20
            )
            for ph, s in kp:
                all_doc_phrases.append((ph, s, year, fname))
        if keybert_cache_p:
            with open(keybert_cache_p, "wb") as f:
                pickle.dump(all_doc_phrases, f)

    # ---------- batch lemmatize ONLY the short phrases ----------
    print("Preparing surfaces for batch lemmatization…")
    all_surfaces = list(
        dict.fromkeys([(ph or "").strip().lower() for ph, _, _, _ in all_doc_phrases if (ph or "").strip()]))

    print("Loading spaCy (for phrases only)…")
    import spacy
    nlp_phrase = spacy.load("en_core_web_sm", disable=["ner", "parser"])

    lemma_map_cache_p = cache_dir / "lemma_map.pkl" if cache_dir else None
    if lemma_map_cache_p and lemma_map_cache_p.exists():
        print(f"Loading cached lemma_map: {lemma_map_cache_p}")
        with open(lemma_map_cache_p, "rb") as f:
            lemma_map = pickle.load(f)
    else:
        print("Batch lemmatizing KeyBERT surfaces…")
        lemma_map = {}
        for doc in tqdm(nlp_phrase.pipe(all_surfaces, batch_size=1000, n_process=1)):
            surface = doc.text.strip().lower()
            lemmas = []
            for t in doc:
                if t.is_space or t.is_punct or t.like_num:
                    continue
                if KEEP_HYPHEN_APOS:
                    if not re.match(r"^[a-z0-9][a-z0-9'\-]*$", t.text.lower()):
                        continue
                else:
                    if not t.is_alpha:
                        continue
                lem = t.lemma_.lower().strip()
                if lem:
                    lemmas.append(lem)
            lemma_map[surface] = " ".join(lemmas)
        if lemma_map_cache_p:
            with open(lemma_map_cache_p, "wb") as f:
                pickle.dump(lemma_map, f)

    # ---------- aggregate df/freq and scores using lemmas and YEAR ----------
    print("Aggregating doc frequencies & scores by year…")
    df_counter = Counter()
    freq_counter = Counter()
    kb_scores_by_year_and_lemma = defaultdict(lambda: defaultdict(list))

    seen_lemmas_in_doc = set()
    for ph, s, year, fname in all_doc_phrases:
        ph_lower = (ph or "").strip().lower()
        if not ph_lower: continue

        lem = lemma_map.get(ph_lower, ph_lower)
        if filter_phrase(lem):
            freq_counter[lem] += 1
            kb_scores_by_year_and_lemma[year][lem].append(s)

            # 为计算DF (Document Frequency)，每个词元在每篇文档中只计一次
            if (lem, fname) not in seen_lemmas_in_doc:
                df_counter[lem] += 1
                seen_lemmas_in_doc.add((lem, fname))

    N_docs = len(docs_raw)
    max_df_abs = int(np.floor(args.max_df * N_docs)) if args.max_df <= 1 else int(args.max_df)
    allowed = {lem for lem, df in df_counter.items() if df >= args.min_df and df <= max_df_abs}

    # ---------- average KeyBERT scores per lemma per YEAR ----------
    kb_score_final_by_year_and_lemma = defaultdict(dict)
    for year, lemma_scores in kb_scores_by_year_and_lemma.items():
        for lem, scores in lemma_scores.items():
            if lem in allowed:
                kb_score_final_by_year_and_lemma[year][lem] = float(np.mean(scores))

    # ---------- Word2Vec with quick tokenization ----------
    print("Preparing sentences for Word2Vec (quick tokenizer)…")
    sentences = [quick_tokenize(text) for _, text, _ in docs_raw]

    print("Training Word2Vec (fast config)…")
    w2v = Word2Vec(
        sentences=sentences,
        vector_size=args.w2v_dim,
        window=args.w2v_window,
        min_count=args.w2v_min_count,
        sg=0,
        negative=10,
        hs=0,
        epochs=5,
        workers=os.cpu_count(),
        seed=42
    )
    w2v_vocab = set(w2v.wv.key_to_index.keys())

    # ---------- dimension centroids ----------
    print("Computing dimension centroids…")
    dim_centroids = {}
    for dim, seeds in SEED_LEXICON.items():
        seeds = [s for s in seeds if s.strip()]
        if not seeds:
            continue
        seed_emb = embedder.encode(seeds, normalize_embeddings=True)
        centroid = seed_emb.mean(axis=0)
        centroid = centroid / np.linalg.norm(centroid)
        dim_centroids[dim] = centroid
    dim_names = list(dim_centroids.keys())
    dim_mat = np.vstack([dim_centroids[d] for d in dim_names]) if dim_names else np.zeros(
        (0, embedder.get_sentence_embedding_dimension()))

    # ---------- Word2Vec expansion (lightly filtered) ----------
    print("Expanding with Word2Vec…")

    def lemmatize_phrase_once(text: str):
        doc = nlp_phrase(text)
        triplets = []
        for t in doc:
            if t.is_space or t.is_punct or t.like_num:
                continue
            if KEEP_HYPHEN_APOS:
                if not re.match(r"^[a-z0-9][a-z0-9'\-]*$", t.text.lower()):
                    continue
            else:
                if not t.is_alpha:
                    continue
            lem = t.lemma_.lower().strip()
            if lem:
                triplets.append((t.text.lower(), lem, t.pos_))
        return triplets

    w2v_candidates = defaultdict(float)
    for dim, seeds in SEED_LEXICON.items():
        for s in seeds:
            s = s.lower().strip()
            if not s: continue
            for token in s.split():
                if token in w2v_vocab:
                    for cand, sim in w2v.wv.most_similar(token, topn=min(args.w2v_topn, 10)):
                        if cand in STOPWORDS or len(cand) < 3:
                            continue
                        trips = lemmatize_phrase_once(cand)
                        lem = " ".join([x[1] for x in trips]) if trips else cand
                        if not filter_phrase(lem):
                            continue
                        w2v_candidates[lem] = max(w2v_candidates[lem], float(sim))

    # ---------- merge candidates ----------
    all_keybert_lemmas = set()
    for year in kb_score_final_by_year_and_lemma:
        all_keybert_lemmas.update(kb_score_final_by_year_and_lemma[year].keys())
    candidates = all_keybert_lemmas | set(w2v_candidates.keys())
    print(f"Candidate phrases: {len(candidates)}")

    # =================================================================================
    # REFACTORED: 重构下方整个结果生成逻辑，以确保其正确性和清晰性
    # =================================================================================
    print("Aligning candidates to dimensions…")
    results_with_year = []
    if len(dim_names) > 0 and len(candidates) > 0:
        cand_list = list(candidates)
        cand_emb = embedder.encode(cand_list, normalize_embeddings=True)
        sims = np.dot(cand_emb, dim_mat.T)

        lemma_to_years = defaultdict(list)
        for year, lemmas in kb_score_final_by_year_and_lemma.items():
            for lem in lemmas:
                lemma_to_years[lem].append(year)

        for i, cand in enumerate(tqdm(cand_list, desc="Aligning Phrases")):
            trips = lemmatize_phrase_once(cand)
            if not filter_phrase(cand):
                continue

            # RECOMMENDED: 恢复词组形状检查，以保证输出质量
            if not phrase_shape_ok_spacy(trips):
                continue

            d_idx = int(np.argmax(sims[i]))
            best_dim = dim_names[d_idx]
            best_sim = float(sims[i, d_idx])
            if best_sim < args.sim_threshold:
                continue

            is_from_keybert = cand in lemma_to_years
            is_from_word2vec = cand in w2v_candidates

            if not is_from_keybert and not is_from_word2vec:
                continue

            # 情况 A: 词组来自 KeyBERT (也可能同时来自 W2V)
            if is_from_keybert:
                for year in lemma_to_years[cand]:
                    score = kb_score_final_by_year_and_lemma[year].get(cand, 0.0)
                    source = ["keybert"]
                    if is_from_word2vec:
                        score += w2v_candidates[cand]
                        source.append("word2vec")

                    results_with_year.append({
                        "phrase_lemma": cand,
                        "year": year,
                        "dimension": best_dim,
                        "similarity": round(best_sim, 4),
                        "score": round(score, 4),
                        "freq": freq_counter.get(cand, 0),
                        "source": "+".join(sorted(source))
                    })
            # 情况 B: 词组只来自 Word2Vec
            elif is_from_word2vec:
                results_with_year.append({
                    "phrase_lemma": cand,
                    "year": "N/A",  # W2V-only 候选词没有年份信息
                    "dimension": best_dim,
                    "similarity": round(best_sim, 4),
                    "score": round(w2v_candidates[cand], 4),
                    "freq": freq_counter.get(cand, 0),
                    "source": "word2vec"
                })

    # ---------- dedup & export ----------
    print("Deduplicating & exporting…")

    def dedup_with_year(rows):
        best = {}
        for r in rows:
            key = (r["phrase_lemma"], r["dimension"], r["year"])
            if key not in best or r["score"] > best[key]["score"]:
                best[key] = r
        return list(best.values())

    results_with_year = dedup_with_year(results_with_year)
    df = pd.DataFrame(results_with_year).sort_values(
        ["year", "dimension", "score", "similarity", "freq"], ascending=[True, True, False, False, False]
    )

    csv_path = out_dir / "dimension_phrase_bank_with_year.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[OK] CSV -> {csv_path}")

    dim2items = defaultdict(list)
    for r in df.to_dict('records'):
        dim2items[r["dimension"]].append(r)

    json_path = out_dir / "dimension_phrase_bank_with_year.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dim2items, f, ensure_ascii=False, indent=2)
    print(f"[OK] JSON -> {json_path}")

    tops = []
    for dim in sorted(dim2items.keys()):
        # 对每个维度的内容按分数排序
        sorted_items = sorted(dim2items[dim], key=lambda r: r["score"], reverse=True)
        tops.extend(sorted_items[:50])

    if tops:
        pd.DataFrame(tops).to_csv(out_dir / "dimension_phrase_bank_top50_per_dim.csv", index=False, encoding="utf-8")
        print(f"[OK] Top50 CSV -> {out_dir / 'dimension_phrase_bank_top50_per_dim.csv'}")

    print("[DONE]")


if __name__ == "__main__":
    main()