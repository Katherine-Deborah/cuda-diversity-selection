# cpipe: C++ data front-end (Phase 1, step 2)

Two dependency-free C++17 programs that replace the Python parse/split and tokenizer stages. No GPU is used. Nothing in `src/`, `data2/` or `data3/` was changed (they are read only).

| Program | Replaces | Status |
|---|---|---|
| `parse_split.cpp` | `src/parse_simple.py` + `src/make_official_split.py` | verified identical to `data3/` |
| `wordpiece.cpp` | the HF BERT tokenizer inside `src/embed.py` (MiniLM-L6, 256 tokens, left/right truncation) | verified 100% on 48,084 real texts |

## Build (important on this machine)

Use the WinLibs g++ and link statically. The MSYS2 `g++` on PATH is broken (no `cc1plus`, exits 1 silently), and a dynamic build picks up an old `libstdc++-6.dll` from `C:\Program Files\Git\mingw64\bin` and segfaults at `-O2`.

```
G=/c/Users/Katherine/AppData/Local/Microsoft/WinGet/Packages/BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/mingw64/bin/g++
$G -O2 -std=c++17 -pthread -static parse_split.cpp -o parse_split.exe
$G -O2 -std=c++17 -pthread -static wordpiece.cpp   -o wordpiece.exe
```

## One-time setup

```
python cpipe/prep_raw.py            # decompresses the 8 raw HF .jsonl.gz files into cpipe/raw/ (byte-exact; C++ reads the decompressed files)
python cpipe/gen_unicode_tables.py  # writes cpipe/vocab/uni.txt from the real HF tokenizer (about 12 s)
```
`cpipe/vocab/` also holds `vocab.txt` and the tokenizer config (copied from the HF cache for `sentence-transformers/all-MiniLM-L6-v2`).

## 1. parse_split

`./parse_split.exe raw out` reads the 8 files (4 subsets x train/test, one thread per file), cuts each chosen/rejected at the last `\n\nAssistant:`, applies Python-compatible `strip()` (Unicode whitespace), computes the group id (own SHA-1, first 16 hex of the first human turn), and splits like `make_official_split.py` (test = official test; val = `sha1("0:val:<group>")` first 8 hex / 16^8 < 0.10; `official_overlap` flag). It writes `out/{train,val,test}.jsonl`.

**Verification** (`python cpipe/check_split.py`): loads both outputs as dicts keyed by id and compares every field.

| Split | Python rows | C++ rows | only in one | field mismatches |
|---|---:|---:|---:|---:|
| train | 144,772 | 144,772 | 0 | 0 |
| val | 16,028 | 16,028 | 0 | 0 |
| test | 8,552 | 8,552 | 0 | 0 |

Result: IDENTICAL, including Unicode and escape handling (surrogate pairs, `\u2028`, NBSP, control characters). The C++ output uses raw UTF-8 where Python used `\uXXXX` escapes; the parsed values are equal.

**Timing (laptop CPU, i7-1165G7, 8 threads, 5 warm runs):** C++ 2.3 to 2.6 s (first cold-cache run 5.6 s). Python `parse_simple.py` 11.5 s + `make_official_split.py` 4.6 s = **16.0 s** (run in a scratch copy so `data2/` and `data3/` were not touched). About 6.7x faster. Caveat: Python also decompresses the `.gz` files and C++ reads pre-decompressed files, so this is not a perfectly like-for-like comparison.

## 2. wordpiece

`./wordpiece.exe vocab_dir in.jsonl out.txt left|right [threads]`: input is one JSON string per line, output is one line of token ids per text. `left` keeps the end of long texts (contexts), `right` keeps the start (replies); max 254 content tokens plus `[CLS]` (101) and `[SEP]` (102), as `src/embed.py` does. Normalization (control removal, whitespace to space, CJK spacing, accent strip, lowercase) and the punctuation set are not hand-written: `gen_unicode_tables.py` derives them from the real HF normalizer/pre-tokenizer, one code point at a time, into `vocab/uni.txt`. WordPiece itself is the standard greedy longest-match with `##` and `[UNK]` for words over 100 characters or with an unmatched piece.

**Verification** (`python cpipe/check_wordpiece.py`), against `AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")` with `truncation=True, max_length=256` and the matching truncation side:

| Texts (data3 val, 16,028 pairs) | Count | Exact match |
|---|---:|---:|
| contexts (left) | 16,028 | 100% |
| chosen replies (right) | 16,028 | 100% |
| rejected replies (right) | 16,028 | 100% |

No mismatches, so there are no mismatch classes to report. 14 hand-made edge cases (accents, CJK, emoji, fullwidth, combining marks, zero-width space, NUL/tab/CRLF, `\u2028`, 150-character word, empty and blank strings, 160-word texts): 13 of 14 match. The one mismatch is text that literally contains `[CLS] [SEP] [MASK]`; HF turns those into single special-token ids and this program splits them into `[`, `cls`, `]`. A scan of all 508,056 texts in `data3` found 0 containing such strings, so it is not handled.

**Timing (laptop CPU, 150,000 texts from 50,000 train pairs, tokenization only for C++):**

| Tokenizer | Time | Texts/s |
|---|---:|---:|
| C++, 1 thread | 2.92 s | 51,435 |
| C++, 8 threads | 1.30 s | 115,260 |
| HF fast tokenizer, batched call (Rust, default parallelism) | 26.7 s | 5,625 |
| HF fast tokenizer, one text per call (20,000 texts) | 6.79 s | 2,947 |

The HF timings are the whole Python call, which also builds `input_ids`, `token_type_ids` and `attention_mask` lists for every text, so part of the gap is Python object creation and not the tokenization itself. The 8-thread C++ speedup over 1 thread is 2.2x (strided split across texts; the per-text `std::string` and hash-map work likely limits it).

## Not done
- Special-token strings inside text (see above).
- Writing the ids to a binary file in the layout the CUDA embedding kernel will want (currently text lines).
- Batching and padding, and feeding the GPU; this front-end stops at token ids.
- The tokenizer was verified against `data3/val` only (48,084 texts), not the whole dataset.
- `cpipe/raw/` (decompressed, about 330 MB) and `cpipe/out/` are regenerable and can be deleted.
