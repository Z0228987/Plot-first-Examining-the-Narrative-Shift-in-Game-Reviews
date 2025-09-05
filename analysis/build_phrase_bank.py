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
    "the","is","of","to","in","on","at","for","and","or","but","with","by","from",
    "you","we","like","it","this","that","these","those"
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
        for i in range(1, len(words)-1):
            if words[i].lower() == "of" and pos_seq[i-1] in {"NOUN","PROPN"} and pos_seq[i+1] in {"NOUN","PROPN"}:
                return True
    # 要求至少有一个 NOUN/PROPN，且最后一个为 NOUN/PROPN
    return ("NOUN" in pos_seq or "PROPN" in pos_seq) and (pos_seq[-1] in {"NOUN","PROPN"})

# ------------------------ pipeline -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\filtered_reviews")
    ap.add_argument("--out_dir", default=r"C:\Users\23518\PycharmProjects\pythonProject\game_review_classifier\outputs\KeyBERT_phrases_classified")
    ap.add_argument("--seed_dir", default=r"C:\Users\23518\Desktop\keywords")
    ap.add_argument("--cache_dir", default=None, help="Optional cache folder to store/load keybert & lemma maps")

    ap.add_argument("--topn_keybert", type=int, default=15)
    ap.add_argument("--min_df", type=int, default=5)
    ap.add_argument("--max_df", type=float, default=0.5)
    ap.add_argument("--sim_threshold", type=float, default=0.45)

    ap.add_argument("--w2v_topn", type=int, default=15)
    ap.add_argument("--w2v_min_count", type=int, default=5)   # 提高默认 min_count
    ap.add_argument("--w2v_window", type=int, default=5)
    ap.add_argument("--w2v_dim", type=int, default=100)       # 更小维度更快、够用
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    # ---------- load seeds ----------
    SEED_LEXICON = load_seed_lexicon(args.seed_dir)

    # ---------- load embedder & KeyBERT ----------
    print("Loading SentenceTransformer (for KeyBERT & centroids)…")
    # 可选 GPU：
    # import torch
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    kw_model = KeyBERT(model=embedder)

    # ---------- read corpus ----------
    print("Reading corpus…")
    files = sorted([p for p in in_dir.glob("*.txt") if p.is_file()])
    docs_raw = []
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            txt = p.read_text(encoding="latin-1", errors="ignore")
        docs_raw.append((p.name, normalize_text(txt)))

    # ---------- KeyBERT extraction (cost-reduced) ----------
    keybert_cache_p = cache_dir / "all_doc_phrases.pkl" if cache_dir else None
    if keybert_cache_p and keybert_cache_p.exists():
        print(f"Loading cached KeyBERT results: {keybert_cache_p}")
        with open(keybert_cache_p, "rb") as f:
            all_doc_phrases = pickle.load(f)
    else:
        print("Extracting keyphrases with KeyBERT…")
        all_doc_phrases = []  # list of list[(phrase, score)]
        for _, doc_text in tqdm(docs_raw):
            # 对超长文本进行截断（BERT 本身有最大长度，截断能显著加速）
            if len(doc_text) > KEYBERT_MAX_CHARS:
                doc_text = doc_text[:KEYBERT_MAX_CHARS]
            kp = kw_model.extract_keywords(
                doc_text,
                keyphrase_ngram_range=(1, 3),
                stop_words=None,                # 后置过滤
                top_n=min(args.topn_keybert, 10),
                use_mmr=False,                  # 更快
                nr_candidates=20                # 降低候选集合
            )
            all_doc_phrases.append(kp)
        if keybert_cache_p:
            with open(keybert_cache_p, "wb") as f:
                pickle.dump(all_doc_phrases, f)

    # ---------- batch lemmatize ONLY the short phrases ----------
    print("Preparing surfaces for batch lemmatization…")
    all_surfaces = []
    for kp_list in all_doc_phrases:
        for ph, _ in kp_list:
            ph = (ph or "").strip().lower()
            if ph:
                all_surfaces.append(ph)
    # 去重保持顺序
    all_surfaces = list(dict.fromkeys(all_surfaces))

    print("Loading spaCy (for phrases only)…")
    import spacy
    # 禁用 ner / parser，保留 tagger（POS），Windows 下 n_process=1 更稳
    nlp_phrase = spacy.load("en_core_web_sm", disable=["ner","parser"])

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

    # ---------- aggregate df/freq using lemmas ----------
    print("Aggregating doc frequencies…")
    df_counter = Counter()
    freq_counter = Counter()

    for kp_list in all_doc_phrases:
        seen_in_doc = set()
        for ph, _ in kp_list:
            ph = (ph or "").strip().lower()
            if not ph:
                continue
            lem = lemma_map.get(ph, ph)
            if filter_phrase(lem):
                seen_in_doc.add(lem)
                freq_counter[lem] += 1
        for lem in seen_in_doc:
            df_counter[lem] += 1

    N_docs = len(docs_raw)
    max_df_abs = int(np.floor(args.max_df * N_docs)) if args.max_df <= 1 else int(args.max_df)
    allowed = {lem for lem, df in df_counter.items() if df >= args.min_df and df <= max_df_abs}

    # ---------- average KeyBERT scores per lemma ----------
    print("Scoring KeyBERT phrases…")
    kb_scores = defaultdict(list)
    for kp_list in all_doc_phrases:
        for ph, s in kp_list:
            ph = (ph or "").strip().lower()
            lem = lemma_map.get(ph, ph)
            if lem in allowed:
                kb_scores[lem].append(float(s))
    kb_score_final = {lem: float(np.mean(scores)) for lem, scores in kb_scores.items()}

    # ---------- Word2Vec with quick tokenization ----------
    print("Preparing sentences for Word2Vec (quick tokenizer)…")
    sentences = [quick_tokenize(text) for _, text in docs_raw]

    print("Training Word2Vec (fast config)…")
    w2v = Word2Vec(
        sentences=sentences,
        vector_size=args.w2v_dim,        # 默认 100
        window=args.w2v_window,
        min_count=args.w2v_min_count,    # 默认 5
        sg=0,                            # CBOW 更快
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
    dim_mat = np.vstack([dim_centroids[d] for d in dim_names]) if dim_names else np.zeros((0, 384))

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

    w2v_candidates = defaultdict(float)  # lemma -> proxy score
    for dim, seeds in SEED_LEXICON.items():
        for s in seeds:
            s = s.lower().strip()
            if not s:
                continue
            # 对多词短语：分词后分别近邻
            for token in s.split():
                if token in w2v_vocab:
                    for cand, sim in w2v.wv.most_similar(token, topn=min(args.w2v_topn, 10)):
                        if cand in STOPWORDS or len(cand) < 3:
                            continue
                        # 单词/短语都做一次简易 lemma（很快，因为对象数量少）
                        trips = lemmatize_phrase_once(cand)
                        lem = " ".join([x[1] for x in trips]) if trips else cand
                        if not filter_phrase(lem):
                            continue
                        w2v_candidates[lem] = max(w2v_candidates[lem], float(sim))

    # ---------- merge candidates ----------
    candidates = set(kb_score_final.keys()) | set(w2v_candidates.keys())
    print(f"Candidate phrases: {len(candidates)}")

    # ---------- embed candidates & align to dimensions ----------
    print("Aligning candidates to dimensions…")
    results = []
    if len(dim_names) > 0 and len(candidates) > 0:
        cand_list = list(candidates)
        cand_emb = embedder.encode(cand_list, normalize_embeddings=True)
        sims = np.dot(cand_emb, dim_mat.T)  # (C, D)

        for i, cand in enumerate(cand_list):
            # 再次用轻量 spaCy 检查形状（短文本→非常快）
            trips = lemmatize_phrase_once(cand)
            if not trips or not phrase_shape_ok_spacy(trips):
                continue
            if not filter_phrase(cand):
                continue

            d_idx = int(np.argmax(sims[i]))
            best_dim = dim_names[d_idx]
            best_sim = float(sims[i, d_idx])
            if best_sim < args.sim_threshold:
                continue

            src = []
            score = 0.0
            if cand in kb_score_final:
                src.append("keybert")
                score += kb_score_final[cand]
            if cand in w2v_candidates:
                src.append("word2vec")
                score += w2v_candidates[cand]
            if not src:
                continue

            freq = freq_counter.get(cand, 0)
            results.append({
                "phrase_lemma": cand,
                "dimension": best_dim,
                "similarity": round(best_sim, 4),
                "score": round(score, 4),
                "freq": int(freq),
                "source": "+".join(sorted(set(src)))
            })

    # ---------- dedup & export ----------
    print("Deduplicating & exporting…")
    def dedup(rows):
        best = {}
        for r in rows:
            key = (r["phrase_lemma"], r["dimension"])
            if key not in best or r["score"] > best[key]["score"]:
                best[key] = r
        return list(best.values())

    results = dedup(results)
    df = pd.DataFrame(results).sort_values(
        ["dimension", "score", "similarity", "freq"], ascending=[True, False, False, False]
    )

    csv_path = out_dir / "dimension_phrase_bank.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"[OK] CSV -> {csv_path}")

    # JSON 按维度组织
    dim2items = defaultdict(list)
    for r in results:
        dim2items[r["dimension"]].append(r)
    for k in list(dim2items.keys()):
        dim2items[k] = dedup(dim2items[k])

    json_path = out_dir / "dimension_phrase_bank.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(dim2items, f, ensure_ascii=False, indent=2)
    print(f"[OK] JSON -> {json_path}")

    # 每维 Top50 便于人工快审
    tops = []
    for dim in sorted(dim2items.keys()):
        rows = sorted(dim2items[dim], key=lambda r: (r["score"], r["similarity"], r["freq"]), reverse=True)[:50]
        tops.extend(rows)
    pd.DataFrame(tops).to_csv(out_dir / "dimension_phrase_bank_top50_per_dim.csv", index=False, encoding="utf-8")
    print("[DONE]")

if __name__ == "__main__":
    main()
