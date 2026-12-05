// BERT WordPiece tokenizer (uncased, all-MiniLM-L6-v2 vocab) with the project's truncation rule (max 256 tokens incl. [CLS]/[SEP]).
// Build: g++ -O2 -std=c++17 -pthread -static wordpiece.cpp -o wordpiece.exe
// Run:   ./wordpiece.exe vocab_dir in.jsonl out.txt left|right [threads]
//   in.jsonl : one JSON string per line (a text);  out.txt : one line of space-separated token ids per input line.
//   left = contexts (keep the END), right = replies (keep the START). Text rules come from vocab/uni.txt (gen_unicode_tables.py).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
using namespace std;

static void put_utf8(string& o, uint32_t c) {
    if (c < 0x80) o += char(c);
    else if (c < 0x800) { o += char(0xC0 | c >> 6); o += char(0x80 | (c & 63)); }
    else if (c < 0x10000) { o += char(0xE0 | c >> 12); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
    else { o += char(0xF0 | c >> 18); o += char(0x80 | ((c >> 12) & 63)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
}
static uint32_t hex4(const char* p) { return uint32_t(strtoul(string(p, 4).c_str(), nullptr, 16)); }
static void read_str(const char* p, string& out) {   // p at the opening quote
    out.clear(); p++;
    while (*p != '"') {
        if (*p != '\\') { out += *p++; continue; }
        p++;
        switch (*p) {
            case 'n': out += '\n'; p++; break;
            case 't': out += '\t'; p++; break;
            case 'r': out += '\r'; p++; break;
            case 'b': out += '\b'; p++; break;
            case 'f': out += '\f'; p++; break;
            case 'u': {
                uint32_t c = hex4(p + 1); p += 5;
                if (c >= 0xD800 && c < 0xDC00 && p[0] == '\\' && p[1] == 'u') { uint32_t d = hex4(p + 2); c = 0x10000 + ((c - 0xD800) << 10) + (d - 0xDC00); p += 6; }
                put_utf8(out, c); break;
            }
            default: out += *p++;
        }
    }
}
static vector<uint32_t> decode(const string& s) {
    vector<uint32_t> cp; cp.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        uint8_t b = s[i]; int n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
        uint32_t c = n == 1 ? b : b & (0xFF >> (n + 1));
        for (int j = 1; j < n && i + j < s.size(); j++) c = (c << 6) | (uint8_t(s[i + j]) & 63);
        cp.push_back(c); i += n;
    }
    return cp;
}

struct Tok {
    unordered_map<string, int> vocab;
    vector<uint8_t> kind, punct;                        // kind: 0 keep, 1 remove, 2 map
    unordered_map<uint32_t, vector<uint32_t>> map;
    int unk = 100, cls = 101, sep = 102;

    void load(const string& dir) {
        ifstream v(dir + "/vocab.txt"); string w; int i = 0;
        while (getline(v, w)) { if (!w.empty() && w.back() == '\r') w.pop_back(); vocab[w] = i++; }
        kind.assign(0x110000, 0); punct.assign(0x110000, 0);
        ifstream u(dir + "/uni.txt"); string line;
        while (getline(u, line)) {
            char t = line[0]; const char* p = line.c_str() + 2; char* e;
            unsigned long a = strtoul(p, &e, t == 'M' ? 10 : 10);
            if (t == 'M') { vector<uint32_t> o; while (*e && *e != '\r') { char* q; unsigned long x = strtoul(e, &q, 16); if (q == e) break; o.push_back(x); e = q; } map[a] = o; kind[a] = 2; }
            else { unsigned long b = strtoul(e, nullptr, 10); for (unsigned long c = a; c <= b; c++) (t == 'R' ? kind : punct)[c] = 1; }
        }
    }
    // text -> ids (no specials, no truncation)
    void encode(const string& text, vector<int>& ids) const {
        vector<uint32_t> norm;
        for (uint32_t c : decode(text)) {
            if (kind[c] == 0) norm.push_back(c);
            else if (kind[c] == 2) for (uint32_t d : map.at(c)) norm.push_back(d);
        }
        vector<uint32_t> word;
        auto flush = [&]() {
            if (word.empty()) return;
            if (word.size() > 100) { ids.push_back(unk); word.clear(); return; }
            vector<size_t> off{0}; string w;                      // byte offset of each code point
            for (uint32_t c : word) { put_utf8(w, c); off.push_back(w.size()); }
            size_t start = 0, n = word.size(), first = ids.size(); bool bad = false;
            while (start < n) {
                size_t end = n; int found = -1;
                while (end > start) {
                    string piece = (start ? "##" : "") + w.substr(off[start], off[end] - off[start]);
                    auto it = vocab.find(piece); if (it != vocab.end()) { found = it->second; break; }
                    end--;
                }
                if (found < 0) { bad = true; break; }
                ids.push_back(found); start = end;
            }
            if (bad) { ids.resize(first); ids.push_back(unk); }
            word.clear();
        };
        for (uint32_t c : norm) {
            if (c == ' ') flush();
            else if (punct[c]) { flush(); word.push_back(c); flush(); }
            else word.push_back(c);
        }
        flush();
    }
};

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: wordpiece vocab_dir in.jsonl out.txt left|right [threads]\n"); return 1; }
    bool left = string(argv[4]) == "left"; int nt = argc > 5 ? atoi(argv[5]) : 8;
    Tok tk; tk.load(argv[1]);
    vector<string> texts; { ifstream f(argv[2], ios::binary); string line, t; while (getline(f, line)) { read_str(line.c_str(), t); texts.push_back(t); } }
    vector<vector<int>> out(texts.size()); auto t0 = chrono::steady_clock::now();
    vector<thread> th;
    for (int k = 0; k < nt; k++) th.emplace_back([&, k] {
        for (size_t i = k; i < texts.size(); i += nt) {                  // ponytail: strided split; chunks if cache locality matters
            vector<int> ids; tk.encode(texts[i], ids);
            if (ids.size() > 254) ids = left ? vector<int>(ids.end() - 254, ids.end()) : vector<int>(ids.begin(), ids.begin() + 254);
            ids.insert(ids.begin(), tk.cls); ids.push_back(tk.sep); out[i] = move(ids);
        }
    });
    for (auto& t : th) t.join();
    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    string o; for (auto& v : out) { for (size_t j = 0; j < v.size(); j++) { if (j) o += ' '; o += to_string(v[j]); } o += '\n'; }
    ofstream(argv[3], ios::binary) << o;
    printf("%zu texts, %d threads, tokenize time %.3f s (%.0f texts/s)\n", texts.size(), nt, sec, texts.size() / sec);
}
