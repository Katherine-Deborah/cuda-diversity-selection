// Reproduces data3/{train,val,test}.jsonl from raw HH-RLHF (cpipe/raw/*.jsonl).
// Build: g++ -O2 -std=c++17 -pthread parse_split.cpp -o parse_split.exe   Run: ./parse_split.exe raw out
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>
using namespace std;

// ---- SHA-1 ----
static string sha1_hex(const string& s) {
    uint32_t h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
    string m = s; m += char(0x80);
    while (m.size() % 64 != 56) m += char(0);
    uint64_t bits = uint64_t(s.size()) * 8;
    for (int i = 7; i >= 0; i--) m += char((bits >> (i * 8)) & 0xFF);
    auto rol = [](uint32_t x, int n) { return (x << n) | (x >> (32 - n)); };
    for (size_t o = 0; o < m.size(); o += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; i++) w[i] = (uint8_t(m[o+4*i]) << 24) | (uint8_t(m[o+4*i+1]) << 16) | (uint8_t(m[o+4*i+2]) << 8) | uint8_t(m[o+4*i+3]);
        for (int i = 16; i < 80; i++) w[i] = rol(w[i-3] ^ w[i-8] ^ w[i-14] ^ w[i-16], 1);
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; i++) {
            uint32_t f, k;
            if (i < 20) { f = (b & c) | (~b & d); k = 0x5A827999; }
            else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC; }
            else { f = b ^ c ^ d; k = 0xCA62C1D6; }
            uint32_t t = rol(a, 5) + f + e + k + w[i]; e = d; d = c; c = rol(b, 30); b = a; a = t;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
    }
    char buf[41]; for (int i = 0; i < 5; i++) snprintf(buf + 8*i, 9, "%08x", h[i]);
    return buf;
}

// ---- minimal JSON string reader for flat {"k": "v", ...} lines ----
static void put_utf8(string& o, uint32_t c) {
    if (c < 0x80) o += char(c);
    else if (c < 0x800) { o += char(0xC0 | c >> 6); o += char(0x80 | (c & 63)); }
    else if (c < 0x10000) { o += char(0xE0 | c >> 12); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
    else { o += char(0xF0 | c >> 18); o += char(0x80 | ((c >> 12) & 63)); o += char(0x80 | ((c >> 6) & 63)); o += char(0x80 | (c & 63)); }
}
static uint32_t hex4(const char* p) { return uint32_t(strtoul(string(p, 4).c_str(), nullptr, 16)); }
// p points at the opening quote; returns the position after the closing quote
static const char* read_str(const char* p, string& out) {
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
            default: out += *p++;   // \" \\ \/
        }
    }
    return p + 1;
}
static void get_fields(const string& line, string& chosen, string& rejected) {
    const char* p = line.c_str(); string k, v;
    while (*p) {
        if (*p != '"') { p++; continue; }
        p = read_str(p, k); while (*p == ' ' || *p == ':') p++;
        if (*p != '"') { fprintf(stderr, "non-string value for %s\n", k.c_str()); exit(1); }
        p = read_str(p, v);
        if (k == "chosen") chosen = v; else if (k == "rejected") rejected = v;
    }
}

// ---- Python str.strip(): Unicode whitespace at both ends ----
static bool is_ws(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static uint32_t dec_at(const string& s, size_t i, size_t& len) {
    uint8_t b = s[i]; len = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
    uint32_t c = len == 1 ? b : b & (0xFF >> (len + 1));
    for (size_t j = 1; j < len; j++) c = (c << 6) | (uint8_t(s[i + j]) & 63);
    return c;
}
static string strip(const string& s) {
    size_t a = 0, b = s.size(), n;
    while (a < b) { uint32_t c = dec_at(s, a, n); if (!is_ws(c)) break; a += n; }
    while (b > a) { size_t j = b - 1; while ((uint8_t(s[j]) & 0xC0) == 0x80) j--; if (!is_ws(dec_at(s, j, n))) break; b = j; }
    return s.substr(a, b - a);
}

struct Row { string id, group, subset, src, ctx, a, b, split; bool overlap = false; };
static const string SEP = "\n\nAssistant:";

static void parse_file(const string& path, const string& sub, const string& src, vector<Row>& rows) {
    ifstream f(path, ios::binary); string line, ch, rj; size_t i = 0;
    while (getline(f, line)) {
        size_t idx = i++; if (line.empty()) continue;
        ch.clear(); rj.clear(); get_fields(line, ch, rj);
        size_t ci = ch.rfind(SEP), ri = rj.rfind(SEP);
        if (ci == string::npos || ri == string::npos) continue;     // as parse_simple: skipped, index still counted
        Row r; r.subset = sub; r.src = src; r.id = sub + "-" + src + "-" + to_string(idx);
        r.ctx = strip(ch.substr(0, ci)); r.a = strip(ch.substr(ci + SEP.size())); r.b = strip(rj.substr(ri + SEP.size()));
        size_t p = r.ctx.find(SEP);                                 // prompt group = first human turn
        r.group = sha1_hex(p == string::npos ? r.ctx : r.ctx.substr(0, p)).substr(0, 16);
        rows.push_back(move(r));
    }
}

static void jstr(string& o, const string& s) {
    o += '"';
    for (unsigned char c : s) {
        if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\";
        else if (c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); o += b; } else o += char(c);
    }
    o += '"';
}

int main(int argc, char** argv) {
    string raw = argc > 1 ? argv[1] : "raw", out = argc > 2 ? argv[2] : "out";
    const char* subs[] = {"harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"};
    const char* srcs[] = {"train", "test"};
    vector<vector<Row>> part(8); vector<thread> th;
    for (int s = 0; s < 4; s++) for (int t = 0; t < 2; t++)
        th.emplace_back(parse_file, raw + "/" + subs[s] + "-" + srcs[t] + ".jsonl", subs[s], srcs[t], ref(part[s * 2 + t]));
    for (auto& t : th) t.join(); th.clear();
    vector<Row> rows; for (auto& p : part) for (auto& r : p) rows.push_back(move(r));
    set<string> test_groups; for (auto& r : rows) if (r.src == "test") test_groups.insert(r.group);
    vector<vector<Row*>> by(3); const char* names[] = {"train", "val", "test"};
    sort(rows.begin(), rows.end(), [](const Row& x, const Row& y) { return x.id < y.id; });
    for (auto& r : rows) {
        int sp = 0;
        if (r.src == "test") sp = 2;
        else { double u = double(strtoul(sha1_hex("0:val:" + r.group).substr(0, 8).c_str(), nullptr, 16)) / 4294967296.0; sp = u < 0.10 ? 1 : 0; }
        r.split = names[sp]; r.overlap = sp != 2 && test_groups.count(r.group); by[sp].push_back(&r);
    }
    for (int sp = 0; sp < 3; sp++) th.emplace_back([&, sp] {
        string o;
        for (Row* r : by[sp]) {
            o += "{\"id\": "; jstr(o, r->id); o += ", \"group\": "; jstr(o, r->group); o += ", \"split\": "; jstr(o, r->split);
            o += ", \"source\": "; jstr(o, r->src); o += ", \"subset\": "; jstr(o, r->subset); o += ", \"context\": "; jstr(o, r->ctx);
            o += ", \"chosen\": "; jstr(o, r->a); o += ", \"rejected\": "; jstr(o, r->b);
            o += r->overlap ? ", \"official_overlap\": true}\n" : ", \"official_overlap\": false}\n";
        }
        ofstream(out + "/" + names[sp] + ".jsonl", ios::binary) << o;
    });
    for (auto& t : th) t.join();
    printf("train %zu val %zu test %zu\n", by[0].size(), by[1].size(), by[2].size());
}
