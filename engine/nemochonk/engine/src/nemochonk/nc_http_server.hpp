// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#include "nc_engine.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
using nc_sock_t = SOCKET;
static constexpr nc_sock_t NC_INVALID_SOCK = INVALID_SOCKET;
static inline void nc_close_sock(nc_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <signal.h>
#  include <poll.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
using nc_sock_t = int;
static constexpr nc_sock_t NC_INVALID_SOCK = -1;
static inline void nc_close_sock(nc_sock_t s) { if (s >= 0) ::close(s); }
#endif

namespace strata::nemochonk {

struct NcHttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string served_model_name;
    std::string default_reasoning_effort = "low";
    float default_temp = 0.0f;
    float default_top_p = 0.95f;
    float default_min_p = 0.005f;
    int default_top_k = 0;
    uint64_t default_seed = 42;
    int default_max_tokens = 2048;
    std::string vision_exe;     // strata-vision-pixtral path (empty = no vision)
    std::string vision_mmproj;  // mmproj GGUF handed to the vision helper
    std::string vision_model;   // text GGUF for the helper's vocab (empty = projector-only)
    int vision_threads = 14;
};

using NcSampleFn = std::function<int(const std::vector<float>&, float, float, float, int, std::mt19937_64&)>;

namespace http_detail {

// Minimal RFC 8259 JSON value for OpenAI chat/completions requests
struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        if (type != Obj) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string as_str(const std::string& def = "") const { return type == Str ? s : def; }
    double as_num(double def = 0.0) const { return type == Num ? n : def; }
    int as_int(int def = 0) const { return type == Num ? (int)std::llround(n) : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }

    static void append_escaped(std::ostringstream& os, const std::string& s) {
        os << '"';
        for (unsigned char c : s) {
            switch (c) {
                case '"':  os << "\\\""; break;
                case '\\': os << "\\\\"; break;
                case '\b': os << "\\b"; break;
                case '\f': os << "\\f"; break;
                case '\n': os << "\\n"; break;
                case '\r': os << "\\r"; break;
                case '\t': os << "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        os << buf;
                    } else {
                        os << (char)c;
                    }
            }
        }
        os << '"';
    }

    void dump_to(std::ostringstream& os) const {
        switch (type) {
            case Null: os << "null"; break;
            case Bool: os << (b ? "true" : "false"); break;
            case Num: {
                double iv = 0.0;
                if (std::isfinite(n) && std::modf(n, &iv) == 0.0 && std::fabs(n) < 9e15) {
                    os << (long long)iv;
                } else {
                    os << n;
                }
                break;
            }
            case Str: append_escaped(os, s); break;
            case Arr:
                os << '[';
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) os << ',';
                    arr[i].dump_to(os);
                }
                os << ']';
                break;
            case Obj:
                os << '{';
                bool first = true;
                for (const auto& kv : obj) {
                    if (!first) os << ',';
                    first = false;
                    append_escaped(os, kv.first);
                    os << ':';
                    kv.second.dump_to(os);
                }
                os << '}';
                break;
        }
    }

    std::string dump() const {
        std::ostringstream os;
        dump_to(os);
        return os.str();
    }
};

struct JParser {
    const std::string& src;
    size_t pos = 0;

    void skip_ws() {
        while (pos < src.size()) {
            unsigned char c = (unsigned char)src[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back((char)cp);
        } else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char)(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos + 4 > src.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return false;
                char e = src[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= src.size() &&
                            src[pos] == '\\' && src[pos + 1] == 'u') {
                            pos += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_value(JVal& out, int depth = 0) {
        if (depth > 64) return false;
        skip_ws();
        if (pos >= src.size()) return false;
        char c = src[pos];
        if (c == '"') {
            out.type = JVal::Str;
            return parse_string(out.s);
        }
        if (c == '{') {
            out.type = JVal::Obj;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
            while (pos < src.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos >= src.size() || src[pos] != ':') return false;
                ++pos;
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.type = JVal::Arr;
            ++pos;
            skip_ws();
            if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
            while (pos < src.size()) {
                JVal v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos < src.size() && src[pos] == ',') { ++pos; continue; }
                if (pos < src.size() && src[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (src.compare(pos, 4, "true") == 0) { out.type = JVal::Bool; out.b = true; pos += 4; return true; }
        if (src.compare(pos, 5, "false") == 0) { out.type = JVal::Bool; out.b = false; pos += 5; return true; }
        if (src.compare(pos, 4, "null") == 0) { out.type = JVal::Null; pos += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = src.c_str() + pos;
            char* endp = nullptr;
            double v = std::strtod(start, &endp);
            if (endp == start) return false;
            out.type = JVal::Num;
            out.n = v;
            pos = (size_t)(endp - src.c_str());
            return true;
        }
        return false;
    }
};

static inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

// Split any incomplete trailing UTF-8 multibyte sequence into `pending` so every SSE chunk is 100% valid UTF-8.
static inline std::string flush_complete_utf8(std::string& pending) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t cut = n;
    size_t start = (n >= 3) ? (n - 3) : 0;
    for (size_t i = n; i > start; --i) {
        unsigned char b = (unsigned char)pending[i - 1];
        if ((b & 0x80) == 0) break;
        if ((b & 0xC0) == 0xC0) {
            size_t need = 1;
            if ((b & 0xE0) == 0xC0) need = 2;
            else if ((b & 0xF0) == 0xE0) need = 3;
            else if ((b & 0xF8) == 0xF0) need = 4;
            size_t have = n - (i - 1);
            if (have < need) cut = i - 1;
            break;
        }
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

static inline bool send_all(nc_sock_t fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
#ifdef _WIN32
        int n = ::send(fd, data + off, (int)std::min<size_t>(len - off, 1u << 20), 0);
#elif defined(MSG_NOSIGNAL)
        ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + off, len - off, 0);
#endif
        if (n <= 0) return false;
        off += (size_t)n;
    }
    return true;
}

static inline bool send_str(nc_sock_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static inline bool is_loopback_host(const std::string& host) {
    if (host == "localhost" || host == "::1") return true;
    if (host.empty() || host == "0.0.0.0") return false;
    in_addr ia{};
    if (::inet_pton(AF_INET, host.c_str(), &ia) == 1) {
        return (ntohl(ia.s_addr) >> 24) == 127u;
    }
    return false;
}

static inline bool is_loopback_origin(const std::string& origin) {
    if (origin.empty() || origin.size() > 256) return false;
    for (unsigned char c : origin) {
        if (c < 0x20 || c == 0x7F) return false; // reject CR/LF/control chars
    }
    static const char* const kPrefixes[] = {
        "http://localhost", "https://localhost",
        "http://127.0.0.1", "https://127.0.0.1",
        "http://[::1]",     "https://[::1]",
    };
    for (const char* pref : kPrefixes) {
        const size_t n = std::strlen(pref);
        if (origin.size() >= n && origin.compare(0, n, pref) == 0) {
            if (origin.size() == n) return true;
            const char next = origin[n];
            if (next == ':') {
                // Verify port digits only
                size_t i = n + 1;
                if (i >= origin.size()) return false;
                while (i < origin.size() && origin[i] >= '0' && origin[i] <= '9') ++i;
                return i == origin.size();
            }
        }
    }
    return false;
}

static inline std::string build_cors_headers(bool bind_loopback, const std::string& req_origin) {
    if (bind_loopback) {
        return "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    if (is_loopback_origin(req_origin)) {
        return "Access-Control-Allow-Origin: " + req_origin + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    }
    // Non-loopback bind: never emit wildcard Access-Control-Allow-Origin: *
    return "Vary: Origin\r\n";
}

static inline void send_json_response(nc_sock_t fd, int status_code, const char* status_text,
                                      const std::string& body, const std::string& cors_hdrs = "") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << cors_hdrs
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    }
    return s;
}

static inline bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t p = 0;
    while (p < raw.size()) {
        size_t crlf = raw.find("\r\n", p);
        if (crlf == std::string::npos) return false;
        std::string hex = raw.substr(p, crlf - p);
        size_t semi = hex.find(';');
        if (semi != std::string::npos) hex.resize(semi);
        size_t sz = (size_t)std::strtoull(hex.c_str(), nullptr, 16);
        p = crlf + 2;
        if (sz == 0) return true;
        if (sz > raw.size() - p || raw.size() - p - sz < 2) return false;
        out.append(raw, p, sz);
        p += sz + 2;
    }
    return false;
}

static inline bool read_http_request(nc_sock_t fd, HttpRequest& req) {
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        if (buf.size() > 64 * 1024 * 1024) return false;
        hdr_end = buf.find("\r\n\r\n");
    }

    std::string hdrs = buf.substr(0, hdr_end);
    size_t line_end = hdrs.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        iss >> req.method >> req.path;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path.resize(q);
    }
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t nl = hdrs.find("\r\n", pos);
        std::string line = (nl == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? hdrs.size() : (nl + 2);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string k = to_lower_ascii(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            size_t b = v.find_first_not_of(" \t");
            v = (b == std::string::npos) ? "" : v.substr(b);
            req.headers[k] = v;
        }
    }

    std::string rest = buf.substr(hdr_end + 4);
    bool is_chunked = false;
    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        is_chunked = true;
    }

    if (is_chunked) {
        while (rest.find("\r\n0\r\n\r\n") == std::string::npos && rest.rfind("0\r\n\r\n", 0) != 0) {
#ifdef _WIN32
            int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
            ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
            if (n <= 0) break;
            rest.append(tmp, (size_t)n);
            if (rest.size() > 64 * 1024 * 1024) return false;
        }
        return decode_chunked_body(rest, req.body);
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        const char* cs = cl_it->second.c_str();
        while (*cs == ' ' || *cs == '\t') ++cs;
        if (*cs == '-') return false;
        content_len = (size_t)std::strtoull(cs, nullptr, 10);
        if (content_len > 64 * 1024 * 1024) return false;
    }
    while (rest.size() < content_len) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        rest.append(tmp, (size_t)n);
        if (rest.size() > 64 * 1024 * 1024) return false;
    }
    if (rest.size() > content_len && content_len > 0) rest.resize(content_len);
    req.body = std::move(rest);
    return true;
}

static inline std::string extract_message_text(const JVal& content_val) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            if (!t || t->as_str() == "text" || t->as_str() == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                }
            }
        }
        return out;
    }
    return {};
}

// ---- Vision: resident strata-vision-pixtral helper (Pixtral mmproj over libmtmd) ----
// The helper speaks "ENC <img> <out>" / "OK <n> <nx> <ny>" lines and writes an
// NCV1 file: int32 {'NCV1', n_tokens, nx, ny, n_embd} then float32 projected rows.

struct ReqImage {
    int nx = 0, ny = 0;
    std::vector<uint16_t> bf16_rows;  // (nx*ny) rows of 3072
};

inline uint16_t f32_to_bf16_bits(float x) {
    if (x != x) return 0x7fc0;
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 64u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

#ifndef _WIN32
struct VisionHelper {
    pid_t pid = -1;
    int to_fd = -1, from_fd = -1;
    bool alive() const { return pid > 0; }

    bool read_line(std::string& out, int timeout_s, const std::function<bool()>* on_wait = nullptr) {
        out.clear();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
        auto last_data = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() < deadline) {
            pollfd pfd{from_fd, POLLIN, 0};
            int r = ::poll(&pfd, 1, 250);
            if (r < 0) return false;
            if (r == 0) {
                if (on_wait && std::chrono::steady_clock::now() - last_data >= std::chrono::seconds(2)) {
                    last_data = std::chrono::steady_clock::now();
                    if (!(*on_wait)()) return false;
                }
                continue;
            }
            last_data = std::chrono::steady_clock::now();
            char buf[512];
            ssize_t n = ::read(from_fd, buf, sizeof(buf));
            if (n <= 0) return false;
            out.append(buf, (size_t)n);
            size_t nl = out.find('\n');
            if (nl != std::string::npos) {
                out.resize(nl);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
        }
        return false;
    }

    bool start(const std::string& exe, const std::string& mmproj, const std::string& model, int threads) {
        int p2c[2], c2p[2];
        if (::pipe(p2c) != 0 || ::pipe(c2p) != 0) return false;
        pid = ::fork();
        if (pid == 0) {
            ::dup2(p2c[0], 0);
            ::dup2(c2p[1], 1);
            ::close(p2c[0]); ::close(p2c[1]); ::close(c2p[0]); ::close(c2p[1]);
            std::string th = std::to_string(threads);
            if (!model.empty()) {
                ::execl(exe.c_str(), exe.c_str(), "--mmproj", mmproj.c_str(), "--model", model.c_str(), "--threads", th.c_str(), (char*)nullptr);
            } else {
                ::execl(exe.c_str(), exe.c_str(), "--mmproj", mmproj.c_str(), "--threads", th.c_str(), (char*)nullptr);
            }
            ::_exit(127);
        }
        if (pid < 0) return false;
        ::close(p2c[0]);
        ::close(c2p[1]);
        to_fd = p2c[1];
        from_fd = c2p[0];
        std::string line;
        if (!read_line(line, 300) || line.rfind("READY", 0) != 0) { stop(); return false; }
        std::fprintf(stderr, "[nc-http] vision helper ready (%s)\n", line.c_str());
        return true;
    }

    bool encode(const std::string& img, const std::string& out, int& n, int& nx, int& ny, std::string& err,
                const std::function<bool()>* on_wait = nullptr) {
        if (!alive()) { err = "vision helper is not running"; return false; }
        std::string line = "ENC " + img + " " + out + "\n";
        if (::write(to_fd, line.data(), line.size()) != (ssize_t)line.size()) {
            err = "vision helper write failed"; stop(); return false;
        }
        std::string resp;
        if (!read_line(resp, 600, on_wait)) { err = "vision helper timed out"; stop(); return false; }
        int a = 0, b = 0, c = 0;
        if (std::sscanf(resp.c_str(), "OK %d %d %d", &a, &b, &c) == 3) { n = a; nx = b; ny = c; return true; }
        err = resp.empty() ? std::string("vision encode failed") : resp.substr(0, 200);
        return false;
    }

    void stop() {
        if (to_fd >= 0) { (void)::write(to_fd, "QUIT\n", 5); ::close(to_fd); to_fd = -1; }
        if (from_fd >= 0) { ::close(from_fd); from_fd = -1; }
        if (pid > 0) { int st = 0; ::waitpid(pid, &st, 0); pid = -1; }
    }
    ~VisionHelper() { stop(); }
};

inline bool fetch_url_to_file(const std::string& url, const std::string& path) {
    pid_t pid = ::fork();
    if (pid == 0) {
        ::execlp("curl", "curl", "-fsSL", "--max-time", "60", "-o", path.c_str(), url.c_str(), (char*)nullptr);
        ::_exit(127);
    }
    if (pid < 0) return false;
    int st = 0;
    if (::waitpid(pid, &st, 0) < 0) return false;
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}
#else
struct VisionHelper {
    bool alive() const { return false; }
    bool start(const std::string&, const std::string&, const std::string&, int) { return false; }
    bool encode(const std::string&, const std::string&, int&, int&, int&, std::string& err,
                const std::function<bool()>* = nullptr) {
        err = "vision helper is not supported on this platform"; return false;
    }
    void stop() {}
};
inline bool fetch_url_to_file(const std::string&, const std::string&) { return false; }
#endif

inline std::string vis_tmp_path(const char* tag, const std::string& ext) {
    static std::atomic<int> counter{0};
    const int id = counter.fetch_add(1);
#ifndef _WIN32
    const long pid = (long)::getpid();
#else
    const long pid = 0;
#endif
    return std::string("/tmp/strata-nc-") + tag + "-" + std::to_string(pid) + "-" + std::to_string(id) + ext;
}

inline bool write_file_bytes(const std::string& path, const std::string& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    return ok;
}

// Acquire one image part (data URL, http(s) URL, local path, or pre-decoded
// Anthropic base64 bytes in raw_bytes) and encode it into projected BF16 rows.
inline bool load_image_part(VisionHelper* vh, const std::string& url, const std::string& raw_bytes,
                            ReqImage& out, std::string& err, const std::function<bool()>* on_wait = nullptr) {
    if (!vh || !vh->alive()) { err = "vision is not configured on this server"; return false; }
    std::string img_path;
    bool cleanup_img = false;
    if (!raw_bytes.empty()) {
        img_path = vis_tmp_path("vis", ".img");
        if (!write_file_bytes(img_path, raw_bytes)) { err = "cannot write temp image"; return false; }
        cleanup_img = true;
    } else if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) { err = "bad data URL"; return false; }
        const std::string head = url.substr(0, comma);
        std::string bytes = TekkenTokenizer::base64_decode(url.substr(comma + 1));
        if (bytes.empty()) { err = "empty image data"; return false; }
        std::string ext = ".img";
        if (head.find("image/png") != std::string::npos) ext = ".png";
        else if (head.find("image/jpeg") != std::string::npos) ext = ".jpg";
        else if (head.find("image/webp") != std::string::npos) ext = ".webp";
        else if (head.find("image/gif") != std::string::npos) ext = ".gif";
        else if (head.find("image/bmp") != std::string::npos) ext = ".bmp";
        img_path = vis_tmp_path("vis", ext);
        if (!write_file_bytes(img_path, bytes)) { err = "cannot write temp image"; return false; }
        cleanup_img = true;
    } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        img_path = vis_tmp_path("vis", ".img");
        if (!fetch_url_to_file(url, img_path)) { err = "cannot download image URL"; return false; }
        cleanup_img = true;
    } else {
        img_path = url;
        if (img_path.rfind("file://", 0) == 0) img_path = img_path.substr(7);
        if (img_path.empty()) { err = "empty image source"; return false; }
    }

    const std::string out_path = vis_tmp_path("emb", ".ncv");
    int n = 0, nx = 0, ny = 0;
    const bool ok = vh->encode(img_path, out_path, n, nx, ny, err, on_wait);
    if (cleanup_img) std::remove(img_path.c_str());
    if (!ok) return false;

    FILE* f = std::fopen(out_path.c_str(), "rb");
    std::remove(out_path.c_str());
    if (!f) { err = "cannot read vision output"; return false; }
    int32_t hdr[5] = {};
    bool good = std::fread(hdr, sizeof(hdr), 1, f) == 1;
    char magic[4];
    std::memcpy(magic, &hdr[0], 4);
    good = good && std::memcmp(magic, "NCV1", 4) == 0 && hdr[4] == 3072 && hdr[1] == n && hdr[2] == nx && hdr[3] == ny;
    std::vector<float> rows;
    if (good) {
        rows.resize((size_t)n * 3072);
        good = std::fread(rows.data(), sizeof(float), rows.size(), f) == rows.size();
    }
    std::fclose(f);
    if (!good) { err = "bad vision output file"; return false; }
    out.nx = nx;
    out.ny = ny;
    out.bf16_rows.resize(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) out.bf16_rows[i] = f32_to_bf16_bits(rows[i]);
    return true;
}

// Message content -> prompt text with "\x1eIMG<idx>\x1e" placeholders for image
// parts (grids recorded in `grids`, embedding rows appended to `req_images`).
inline bool build_message_content(const JVal& content, const std::string& role, VisionHelper* vh,
                                  std::string& out, std::vector<std::pair<int, int>>& grids,
                                  std::vector<ReqImage>& req_images, std::string& err,
                                  const std::function<bool()>* on_wait = nullptr) {
    out.clear();
    grids.clear();
    if (content.type == JVal::Str) { out = content.s; return true; }
    if (content.type != JVal::Arr) return true;
    auto append_text = [&](const std::string& t) {
        if (t.empty()) return;
        if (!out.empty() && out.back() != '\x1e' && out.back() != '\n') out.push_back('\n');
        out += t;
    };
    for (const auto& part : content.arr) {
        if (part.type != JVal::Obj) continue;
        const auto* tj = part.get("type");
        const std::string type = tj ? tj->as_str() : "";
        if (type == "text" || type == "input_text" || type == "output_text") {
            const auto* txt = part.get("text");
            if (txt) append_text(txt->as_str());
            continue;
        }
        if (type != "image_url" && type != "input_image" && type != "image") continue;
        if (role != "user" && role != "tool") { err = "images are only accepted in user/tool messages"; return false; }
        std::string url, raw;
        if (type == "image") {
            const auto* src = part.get("source");
            if (src && src->type == JVal::Obj) {
                const auto* d = src->get("data");
                if (d && d->type == JVal::Str) raw = TekkenTokenizer::base64_decode(d->s);
            }
            if (raw.empty()) { err = "unsupported Anthropic image block"; return false; }
        } else {
            const auto* iu = part.get("image_url");
            if (iu && iu->type == JVal::Str) url = iu->s;
            else if (iu && iu->type == JVal::Obj) {
                const auto* u = iu->get("url");
                if (u) url = u->as_str();
            }
            if (url.empty()) {
                const auto* u = part.get("url");
                if (u) url = u->as_str();
            }
            if (url.empty()) { err = "image part without a url"; return false; }
        }
        ReqImage im;
        if (!load_image_part(vh, url, raw, im, err, on_wait)) return false;
        const int idx = (int)grids.size();
        grids.push_back({im.nx, im.ny});
        req_images.push_back(std::move(im));
        out += "\x1eIMG";
        out += std::to_string(idx);
        out += "\x1e";
    }
    return true;
}

} // namespace http_detail

inline int run_openai_http_server(NcEngine& eng,
                                  const TekkenTokenizer& tok,
                                  const NcEngineOpts& opts,
                                  const NcHttpServerConfig& scfg,
                                  const NcSampleFn& sample_fn) {
    using namespace http_detail;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "ERROR: WSAStartup failed\n");
        return 1;
    }
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif

    nc_sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == NC_INVALID_SOCK) {
        std::fprintf(stderr, "ERROR: failed to create TCP socket\n");
        return 1;
    }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)scfg.port);
    if (scfg.host == "0.0.0.0" || scfg.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ERROR: invalid --host IPv4 address: %s\n", scfg.host.c_str());
        nc_close_sock(srv);
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "ERROR: bind(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::fprintf(stderr, "ERROR: listen(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }

    const auto& pl = eng.placement();
    std::string model_id = scfg.served_model_name;
    if (model_id.empty()) {
        std::string p = opts.model_dir;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        model_id = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (model_id.empty()) model_id = "nemochonk-nano-95b";
    }

    const bool bind_loopback = is_loopback_host(scfg.host);
    std::fprintf(stderr,
        "[nc-http] OpenAI-compatible HTTP+SSE server listening on http://%s:%d/v1\n"
        "[nc-http] model=%s gpus=%d peer=%d mtp=%d (depth=%d) dflash2=%d (k=%d) max_ctx=%d vram_experts=%d/%d\n"
        "[nc-http] Strata Web UI: add OpenAI-compatible connection with base URL http://%s:%d/v1\n",
        scfg.host.c_str(), scfg.port, model_id.c_str(), pl.num_gpus, opts.peer_device,
        (int)pl.mtp_loaded, opts.mtp_depth, (int)pl.dflash2_loaded, opts.dflash2_k,
        opts.max_ctx, pl.total_vram_experts, pl.total_moe_experts,
        scfg.host.c_str(), scfg.port);
    if (!bind_loopback) {
        std::fprintf(stderr,
            "[nc-http] WARNING: binding to non-loopback host '%s' without authentication! "
            "Wildcard CORS disabled (loopback Origin only); protect this port with a firewall or reverse proxy.\n",
            scfg.host.c_str());
    }
    std::fflush(stderr);

    VisionHelper vision_helper;
    if (!scfg.vision_exe.empty()) {
        if (!vision_helper.start(scfg.vision_exe, scfg.vision_mmproj, scfg.vision_model, scfg.vision_threads)) {
            std::fprintf(stderr, "[nc-http] WARNING: vision helper failed to start (%s --mmproj %s); image requests will be refused\n",
                         scfg.vision_exe.c_str(), scfg.vision_mmproj.c_str());
        }
    }
    VisionHelper* vh_ptr = vision_helper.alive() ? &vision_helper : nullptr;

    uint64_t req_counter = 0;
    // Last-request speed stats for /v1/status (single-threaded server).
    double last_pp_ms = 0, last_tg_ms = 0, last_pp_tps = 0, last_tg_tps = 0, last_hit_pct = 0, last_mtp_pct = 0;
    int last_pp_n = 0, last_pred_n = 0, last_cache_n = 0;
    int64_t last_req_ts = 0;

    for (;;) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) continue;
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        DWORD rcv_to = 30000;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
#else
        timeval rcv_to{30, 0};
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &rcv_to, sizeof(rcv_to));
#endif

        HttpRequest req;
        if (!read_http_request(cli, req)) {
            nc_close_sock(cli);
            continue;
        }

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"gpus\":" << pl.num_gpus
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"dflash2\":" << (pl.dflash2_loaded ? "true" : "false")
                << ",\"dflash2_k\":" << opts.dflash2_k
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << req_counter << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":1,\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/v1/status" || req.path == "/status")) {
            std::ostringstream oss;
            oss << "{\"engine\":{\"model\":\"" << json_escape(model_id)
                << "\",\"max_context\":" << opts.max_ctx
                << ",\"images\":" << (vh_ptr ? 1 : 0)
                << ",\"arch\":\"nemochonk\"}"
                << ",\"activity\":{\"requests\":" << req_counter
                << ",\"in_flight\":0,\"last_request_at\":" << last_req_ts << "}"
                << ",\"last_timings\":{\"prompt_n\":" << last_pp_n
                << ",\"prompt_ms\":" << last_pp_ms
                << ",\"prompt_per_second\":" << last_pp_tps
                << ",\"predicted_n\":" << last_pred_n
                << ",\"predicted_ms\":" << last_tg_ms
                << ",\"predicted_per_second\":" << last_tg_tps
                << ",\"cache_n\":" << last_cache_n
                << ",\"vram_hit_pct\":" << last_hit_pct
                << ",\"mtp_accept_pct\":" << last_mtp_pct << "}}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
            // Minimal built-in chat page so the upstream root (e.g. llama-swap's
            // /upstream/<model>/ link) is useful in a browser, like Strata's
            // server serves its chat page at /. Relative fetch path keeps it
            // working under the /upstream/<model>/ prefix.
            std::string html = R"NCHTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>__MODEL_ID__</title>
<style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:2rem auto;max-width:52rem;padding:0 1rem}
textarea{width:100%;height:5rem;background:#222;color:#eee;border:1px solid #444;border-radius:6px;padding:.5rem}
button{background:#2b6cb0;color:#fff;border:0;border-radius:6px;padding:.5rem 1.2rem;cursor:pointer}
button:disabled{opacity:.5}
pre{white-space:pre-wrap;background:#1a1a1a;border:1px solid #333;border-radius:6px;padding:1rem;min-height:3rem}
#rea{display:none;color:#9db8d9;font-style:italic}
#stats{color:#9fd69f;font-family:monospace;white-space:pre-wrap;margin:.4rem 0}
.row{display:flex;gap:.7rem;align-items:center;flex-wrap:wrap;margin:.6rem 0}
input[type=number]{width:5rem;background:#222;color:#eee;border:1px solid #444;border-radius:4px}
select{background:#222;color:#eee;border:1px solid #444;border-radius:4px}</style>
</head><body>
<h1>__MODEL_ID__</h1>
<p>Mistral 5 NemoChonk (native Strata engine, P100 sm_60) &mdash; text + image. Single-turn demo page; use OpenCode or the llama-swap UI for full conversations.</p>
<textarea id="q" placeholder="Ask something... (or attach an image and ask about it)"></textarea>
<div class="row">
<label>Image <input type="file" id="img" accept="image/*"></label>
<label>Reasoning <select id="effort"><option value="none">none</option><option value="low" selected>low</option><option value="high">high</option><option value="max">max</option></select></label>
<label>Temp <input type="number" id="temp" value="1.0" step="0.1" min="0" max="2"></label>
<button id="send">Send</button>
</div>
<pre id="rea"></pre>
<div id="stats"></div>
<pre id="out"></pre>
<script>
const MODEL = "__MODEL_ID__";
function fileAsDataURL(file){return new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result);r.onerror=rej;r.readAsDataURL(file);});}
async function send(){
  const q=document.getElementById('q').value.trim();
  const img=document.getElementById('img').files[0];
  if(!q&&!img)return;
  const out=document.getElementById('out'), rea=document.getElementById('rea'), stats=document.getElementById('stats');
  out.textContent=''; rea.textContent=''; rea.style.display='none'; stats.textContent='prefill…';
  const btn=document.getElementById('send'); btn.disabled=true;
  let tokApprox=0, firstTokT=null;
  const timer=setInterval(()=>{ if(firstTokT){ const dt=(Date.now()-firstTokT)/1000; if(dt>0.2) stats.textContent='prefill… decode ≈ '+(tokApprox/dt).toFixed(1)+' tok/s ('+tokApprox+' tok)'; } },250);
  let content;
  if(img){const url=await fileAsDataURL(img);content=[{type:'image_url',image_url:{url}},{type:'text',text:q||'Describe this image.'}];}
  else content=q;
  const body={model:MODEL,messages:[{role:'user',content}],stream:true,
    temperature:parseFloat(document.getElementById('temp').value||'1.0'),
    reasoning_effort:document.getElementById('effort').value,max_tokens:4096};
  try{
    const resp=await fetch('v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    if(!resp.ok){stats.textContent='';out.textContent='HTTP '+resp.status+' '+(await resp.text());return;}
    const reader=resp.body.getReader(),dec=new TextDecoder();let buf='';
    for(;;){const{done,value}=await reader.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      let i;while((i=buf.indexOf('\n'))>=0){const line=buf.slice(0,i).trim();buf=buf.slice(i+1);
        if(!line.startsWith('data:'))continue;
        const data=line.slice(5).trim();if(data==='[DONE]')continue;
        try{const d=JSON.parse(data);const delta=(d.choices&&d.choices[0]&&d.choices[0].delta)||{};
          if(delta.reasoning_content||delta.content){ if(!firstTokT)firstTokT=Date.now(); tokApprox++; }
          if(delta.reasoning_content){rea.style.display='block';rea.textContent+=delta.reasoning_content;}
          if(delta.content)out.textContent+=delta.content;
          if(d.error)out.textContent+='\n[error] '+JSON.stringify(d.error);
          if(d.timings){const t=d.timings;
            stats.textContent='prefill '+Number(t.prompt_per_second||0).toFixed(1)+' tok/s ('+t.prompt_n+' tok, '+(Number(t.prompt_ms||0)/1000).toFixed(2)+'s) · decode '+Number(t.predicted_per_second||0).toFixed(1)+' tok/s ('+t.predicted_n+' tok, '+(Number(t.predicted_ms||0)/1000).toFixed(2)+'s) · VRAM hit '+Number(t.vram_hit_pct||0).toFixed(0)+'% · MTP accept '+Number(t.mtp_accept_pct||0).toFixed(0)+'%';
          }
        }catch(e){}
      }
    }
  }catch(e){out.textContent='Request failed: '+e;}
  finally{clearInterval(timer);btn.disabled=false;}
}
document.getElementById('send').addEventListener('click',send);
</script>
</body></html>
)NCHTML";
            const std::string token = "__MODEL_ID__";
            const std::string replacement = json_escape(model_id);
            for (size_t at = html.find(token); at != std::string::npos; at = html.find(token, at + replacement.size())) {
                html.replace(at, token.size(), replacement);
            }
            std::ostringstream oss;
            oss << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/html; charset=utf-8\r\n"
                << "Content-Length: " << html.size() << "\r\n"
                << cors_hdrs
                << "Connection: close\r\n\r\n"
                << html;
            (void)send_str(cli, oss.str());
            nc_close_sock(cli);
            continue;
        }

        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        JVal jreq;
        JParser parser{req.body, 0};
        if (!parser.parse_value(jreq) || jreq.type != JVal::Obj) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        const JVal* jmsgs = jreq.get("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        bool stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        ++req_counter;
        const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string comp_id = "chatcmpl-nc-" + std::to_string(created_ts) + "-" + std::to_string(req_counter);
        bool client_gone = false;
        bool stream_alive = true;
        std::function<bool()> heartbeat = [&]() -> bool {
            if (!stream) return true;
            if (!send_str(cli, ": keepalive\n\n")) { client_gone = true; return false; }
            return true;
        };
        auto fail_http = [&](int code, const char* status, const char* type, const std::string& msg) {
            if (client_gone) return;
            if (stream) {
                (void)send_str(cli, "data: {\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + type + "\"}}\n\n");
            } else {
                send_json_response(cli, code, status, "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + type + "\"}}", cors_hdrs);
            }
        };
        if (stream) {
            // SSE headers + role chunk go out BEFORE message parsing / vision
            // encoding / prefill, with : keepalive heartbeats during those
            // waits: clients (OpenCode / llama-swap) treat a silent upstream
            // as a disconnect and abort/retry against this single-threaded
            // server, which then cannot serve the retry until the long
            // silent operation finishes.
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n";
            stream_alive = send_str(cli, sse_hdr);
            if (stream_alive) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                stream_alive = send_str(cli, c0.str());
            }
            if (!stream_alive) { nc_close_sock(cli); continue; }
        }

        std::vector<TekkenTokenizer::ChatMessage> msgs;
        msgs.reserve(jmsgs->arr.size());
        std::vector<ReqImage> req_images;
        bool bad_req = false;
        std::string bad_err;
        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JVal::Obj) continue;
            TekkenTokenizer::ChatMessage m;
            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
            if (const auto* c = jm.get("content")) {
                std::string cerr_str;
                if (!build_message_content(*c, m.role, vh_ptr, m.content, m.images, req_images, cerr_str, &heartbeat)) {
                    bad_req = true;
                    bad_err = cerr_str;
                    break;
                }
            }
            if (const auto* rc = jm.get("reasoning_content")) m.reasoning_content = rc->as_str();
            if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->type == JVal::Arr) {
                for (const auto& jtc : tcs->arr) {
                    if (jtc.type != JVal::Obj) continue;
                    const JVal* jfn = jtc.get("function");
                    const JVal* src = (jfn && jfn->type == JVal::Obj) ? jfn : &jtc;
                    TekkenTokenizer::ToolCall tc;
                    if (const auto* nm = src->get("name")) tc.name = nm->as_str();
                    if (const auto* ar = src->get("arguments")) {
                        tc.arguments = (ar->type == JVal::Str) ? ar->s : ar->dump();
                    }
                    if (tc.arguments.empty()) tc.arguments = "{}";
                    if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                }
            }
            msgs.push_back(std::move(m));
        }
        if (bad_req) {
            fail_http(400, "Bad Request", "invalid_request_error", bad_err);
            nc_close_sock(cli);
            continue;
        }

        std::string tools_json;
        const JVal* jtc_choice = jreq.get("tool_choice");
        const bool tools_disabled = (jtc_choice && jtc_choice->type == JVal::Str && jtc_choice->s == "none");
        if (!tools_disabled) {
            if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                tools_json = jtools->dump();
            }
        }

        int max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) max_tokens = mt->as_int(max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) max_tokens = mt2->as_int(max_tokens);
        if (max_tokens < 1) max_tokens = 1;

        float temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        float top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        float min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        int top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        uint64_t seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;

        std::string reasoning_effort = scfg.default_reasoning_effort;
        if (const auto* re = jreq.get("reasoning_effort")) reasoning_effort = re->as_str(reasoning_effort);
        if (const auto* ctk = jreq.get("chat_template_kwargs")) {
            if (const auto* et = ctk->get("enable_thinking")) {
                if (et->type == JVal::Bool && !et->b) reasoning_effort = "none";
            }
            if (const auto* re2 = ctk->get("reasoning_effort")) reasoning_effort = re2->as_str(reasoning_effort);
        }

        std::vector<std::string> stop_seqs;
        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) stop_seqs.push_back(it.s);
                }
            }
        }

        std::vector<int> prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json);
        if ((int)prompt_ids.size() >= opts.max_ctx) {
            fail_http(400, "Bad Request", "invalid_request_error", "Prompt exceeds configured max_ctx");
            nc_close_sock(cli);
            continue;
        }
        int room = opts.max_ctx - (int)prompt_ids.size();
        if (max_tokens > room) max_tokens = room;

        std::string err;
        const bool has_images = !req_images.empty();
        int cache_n = 0;
        if (has_images) {
            // Image rows are fed as embeddings, not token ids: the token-id-keyed
            // prompt cache must not see this request, and no checkpoint is saved
            // for it below.
            eng.reset_state();
        } else {
            cache_n = eng.reuse_prefix(prompt_ids.data(), (int)prompt_ids.size(), err);
            if (cache_n < 0) {
                fail_http(500, "Internal Server Error", "server_error", err);
                nc_close_sock(cli);
                continue;
            }
        }
        const int delta_n = (int)prompt_ids.size() - cache_n;
        eng.reset_stats();
        std::vector<float> logits;
        int next_id = 0;
        auto t_pp0 = std::chrono::steady_clock::now();

        auto forward_sliced = [&](const int* ids, int n, bool last_segment) -> bool {
            const int SLICE = 512;
            for (int off = 0; off < n; ) {
                const int cur = std::min(SLICE, n - off);
                const bool seg_last = last_segment && (off + cur == n);
                const bool need = seg_last && temp > 0.0f;
                if (!eng.forward_tokens(ids + off, cur, need, need ? &logits : nullptr, &next_id, err)) return false;
                off += cur;
                if (!seg_last && !heartbeat()) return false;
            }
            return true;
        };

        if (has_images) {
            bool fwd_ok = true;
            size_t pos = 0, img_idx = 0;
            while (pos < prompt_ids.size() && fwd_ok) {
                if (prompt_ids[pos] == TekkenTokenizer::ID_IMG || prompt_ids[pos] == TekkenTokenizer::ID_IMG_BREAK) {
                    // [IMG] cells and [IMG_BREAK] separators both take projected rows
                    // (the break row is the mmproj's img_break vector, identical to the
                    // trunk embedding for token 12); [IMG_END] stays a text token.
                    size_t run = 0;
                    while (pos + run < prompt_ids.size() &&
                           (prompt_ids[pos + run] == TekkenTokenizer::ID_IMG || prompt_ids[pos + run] == TekkenTokenizer::ID_IMG_BREAK)) ++run;
                    if (img_idx >= req_images.size()) { err = "image token run without embeddings"; fwd_ok = false; break; }
                    const ReqImage& im = req_images[img_idx];
                    if ((int)run != im.nx * im.ny + (im.ny - 1)) { err = "image token count does not match the vision grid"; fwd_ok = false; break; }
                    const bool last = (pos + run == prompt_ids.size());
                    const bool need = last && temp > 0.0f;
                    fwd_ok = eng.forward_embeddings_bf16(im.bf16_rows.data(), (int)run, need,
                                                         need ? &logits : nullptr, &next_id, err);
                    if (fwd_ok && !last && !heartbeat()) fwd_ok = false;
                    ++img_idx;
                    pos += run;
                } else {
                    size_t run = 0;
                    while (pos + run < prompt_ids.size() && prompt_ids[pos + run] != TekkenTokenizer::ID_IMG &&
                           prompt_ids[pos + run] != TekkenTokenizer::ID_IMG_BREAK) ++run;
                    const bool last = (pos + run == prompt_ids.size());
                    fwd_ok = forward_sliced(prompt_ids.data() + pos, (int)run, last);
                    pos += run;
                }
            }
            if (fwd_ok && img_idx != req_images.size()) { err = "unused image embeddings"; fwd_ok = false; }
            if (!fwd_ok) {
                if (client_gone) eng.reset_state();
                else fail_http(500, "Internal Server Error", "server_error", err);
                nc_close_sock(cli);
                continue;
            }
        } else {
        // Save a prefix checkpoint at the last turn boundary (EOS) or [/INST] so follow-up turns
        // and branched retries reuse the KV+GDP prefix even when Mistral v15 omits <think> on history.
        int split_pos = 0;
        for (int i = (int)prompt_ids.size() - 2; i > cache_n; --i) {
            if (prompt_ids[(size_t)i] == TekkenTokenizer::ID_EOS) { split_pos = i + 1; break; }
        }
        if (split_pos == 0) {
            for (int i = (int)prompt_ids.size() - 2; i > cache_n; --i) {
                if (prompt_ids[(size_t)i] == 4) { split_pos = i + 1; break; }
            }
        }
        bool fwd_failed = false;
        if (split_pos > cache_n && split_pos < (int)prompt_ids.size()) {
            if (!forward_sliced(prompt_ids.data() + cache_n, split_pos - cache_n, false)) {
                fwd_failed = true;
            } else {
                eng.save_prefix_checkpoint();
                if (!forward_sliced(prompt_ids.data() + split_pos, (int)prompt_ids.size() - split_pos, true)) fwd_failed = true;
            }
        } else {
            if (!forward_sliced(prompt_ids.data() + cache_n, delta_n, true)) fwd_failed = true;
        }
        if (fwd_failed) {
            if (client_gone) eng.reset_state();
            else fail_http(500, "Internal Server Error", "server_error", err);
            nc_close_sock(cli);
            continue;
        }
        }
        auto t_pp1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
        if (!has_images && (int)prompt_ids.size() >= 16) eng.save_prefix_checkpoint();
        std::mt19937_64 rng(seed);
        if (temp > 0.0f) next_id = sample_fn(logits, temp, top_p, min_p, top_k, rng);

        bool client_alive = stream_alive;  // SSE headers already sent before prefill when streaming

        eng.reset_stats();
        auto t_tg0 = std::chrono::steady_clock::now();
        bool in_think = false;
        bool in_tool_call = false;
        bool in_tool_args = false;
        std::string cur_call_name;
        std::string cur_call_args;
        struct OutToolCall {
            std::string id;
            std::string name;
            std::string arguments;
        };
        std::vector<OutToolCall> tool_calls_acc;
        std::string utf8_pending;
        std::string stop_pending;
        std::string reasoning_acc, content_acc;
        int gen_cnt = 0;
        const char* finish_reason = "length";
        bool hit_stop_seq = false;

        auto flush_current_tool_call = [&]() -> bool {
            if (!in_tool_call) return true;
            in_tool_call = false;
            in_tool_args = false;
            if (cur_call_name.empty()) {
                cur_call_args.clear();
                return true;
            }
            OutToolCall tc;
            const size_t idx = tool_calls_acc.size();
            tc.id = "call_nc_" + std::to_string(req_counter) + "_" + std::to_string(idx);
            tc.name = std::move(cur_call_name);
            tc.arguments = cur_call_args.empty() ? "{}" : std::move(cur_call_args);
            cur_call_name.clear();
            cur_call_args.clear();
            tool_calls_acc.push_back(tc);
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
               << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
               << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) reasoning_acc += piece;
            else content_acc += piece;
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\""
               << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        // Process visible content through stop_pending holdback so stop sequences NEVER leak to SSE.
        // Returns true if generation should continue, false if a stop sequence matched or socket closed.
        auto feed_visible_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            if (stop_seqs.empty()) {
                if (!emit_piece(piece, false)) { client_alive = false; return false; }
                return true;
            }
            stop_pending += piece;
            size_t earliest = std::string::npos;
            for (const auto& s : stop_seqs) {
                if (s.empty()) continue;
                size_t p = stop_pending.find(s);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                    earliest = p;
                }
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) {
                    if (!emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
                }
                stop_pending.clear();
                finish_reason = "stop";
                hit_stop_seq = true;
                return false;
            }
            size_t hold = 0;
            for (const auto& s : stop_seqs) {
                if (s.size() <= 1) continue;
                const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
                for (size_t k = max_k; k > hold; --k) {
                    if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) {
                        hold = k;
                        break;
                    }
                }
            }
            size_t emit_len = stop_pending.size() - hold;
            // Never split a multi-byte UTF-8 sequence when holding back a suffix
            while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) {
                --emit_len;
            }
            if (emit_len > 0) {
                std::string safe_out = stop_pending.substr(0, emit_len);
                stop_pending.erase(0, emit_len);
                if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
            }
            return true;
        };

        auto flush_stop_pending = [&]() -> bool {
            if (stop_pending.empty()) return true;
            std::string rem = std::move(stop_pending);
            stop_pending.clear();
            if (!emit_piece(rem, false)) { client_alive = false; return false; }
            return true;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) {
                finish_reason = "stop";
                return false;
            }
            ++gen_cnt;
            if (tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                    utf8_pending.clear();
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                return gen_cnt < max_tokens;
            }
            if (tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    if (in_tool_call) {
                        (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                    } else if (!feed_visible_piece(utf8_pending)) {
                        return false;
                    }
                    utf8_pending.clear();
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                in_tool_call = true;
                in_tool_args = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) {
                    cur_call_name += utf8_pending;
                    utf8_pending.clear();
                }
                in_tool_args = true;
                return gen_cnt < max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (in_think) {
                    if (!emit_piece(ready, true)) { client_alive = false; return false; }
                } else if (in_tool_call) {
                    (in_tool_args ? cur_call_args : cur_call_name) += ready;
                } else {
                    if (!feed_visible_piece(ready)) return false;
                }
            }
            return gen_cnt < max_tokens;
        };

        while (client_alive && gen_cnt < max_tokens) {
            if (!consume_token(next_id)) break;
            if (pl.mtp_loaded || pl.dflash2_loaded || opts.lookup_min_match > 0) {
                std::vector<int> step_toks;
                const bool ok_step = (temp <= 0.0f)
                    ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                    : eng.step_mtp_sampled(next_id, opts.mtp_depth, {temp, top_p, min_p, top_k}, rng, step_toks, err);
                if (!ok_step) {
                    std::fprintf(stderr, "[nc-http] MTP step error: %s\n", err.c_str());
                    break;
                }
                bool keep_going = true;
                for (size_t si = 0; si + 1 < step_toks.size() && client_alive; ++si) {
                    if (!consume_token(step_toks[si])) { keep_going = false; break; }
                }
                if (!keep_going || !client_alive || gen_cnt >= max_tokens) break;
                next_id = step_toks.back();
            } else {
                if (!eng.forward_tokens(&next_id, 1, temp > 0.0f,
                                        temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                    std::fprintf(stderr, "[nc-http] decode error: %s\n", err.c_str());
                    break;
                }
                if (temp > 0.0f) next_id = sample_fn(logits, temp, top_p, min_p, top_k, rng);
            }
        }
        if (client_alive && !hit_stop_seq) {
            if (!utf8_pending.empty()) {
                if (in_think) emit_piece(utf8_pending, true);
                else if (in_tool_call) (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                else feed_visible_piece(utf8_pending);
                utf8_pending.clear();
            }
            if (in_tool_call && !flush_current_tool_call()) client_alive = false;
            if (client_alive && !hit_stop_seq) {
                flush_stop_pending();
            }
        }
        if (!tool_calls_acc.empty() && std::string(finish_reason) == "stop") {
            finish_reason = "tool_calls";
        }

        auto t_tg1 = std::chrono::steady_clock::now();
        if (gen_cnt > 0 && eng.cur_pos() >= 16) eng.save_prefix_checkpoint();
        double tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();
        const int pp_total_n = (int)prompt_ids.size();
        const int pp_n = delta_n;
        const int pred_n = std::max(0, gen_cnt - 1);
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);
        const auto& st = eng.stats();
        const double hit_pct = st.total_expert_lookups > 0
            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
        const double mtp_pct = st.mtp_drafted > 0
            ? (100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted) : 0.0;
        last_pp_ms = pp_ms; last_tg_ms = tg_ms; last_pp_tps = pp_tps; last_tg_tps = tg_tps;
        last_hit_pct = hit_pct; last_mtp_pct = mtp_pct;
        last_pp_n = pp_n; last_pred_n = pred_n; last_cache_n = cache_n;
        last_req_ts = (int64_t)std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}}"
             << ",\"timings\":{\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"mtp_accept_pct\":" << mtp_pct << "}";

        if (stream) {
            if (client_alive) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                    << tail.str() << "}\n\ndata: [DONE]\n\n";
                send_str(cli, fin.str());
            }
        } else {
            std::ostringstream body;
            body << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\",\"created\":"
                 << created_ts << ",\"model\":\"" << json_escape(model_id)
                 << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (content_acc.empty() && !tool_calls_acc.empty()) {
                body << "null";
            } else {
                body << "\"" << json_escape(content_acc) << "\"";
            }
            if (!reasoning_acc.empty()) {
                body << ",\"reasoning_content\":\"" << json_escape(reasoning_acc) << "\"";
            }
            if (!tool_calls_acc.empty()) {
                body << ",\"tool_calls\":[";
                for (size_t i = 0; i < tool_calls_acc.size(); ++i) {
                    if (i > 0) body << ',';
                    body << "{\"id\":\"" << json_escape(tool_calls_acc[i].id)
                         << "\",\"type\":\"function\",\"function\":{\"name\":\""
                         << json_escape(tool_calls_acc[i].name) << "\",\"arguments\":\""
                         << json_escape(tool_calls_acc[i].arguments) << "\"}}";
                }
                body << "]";
            }
            body << "},\"finish_reason\":\"" << finish_reason << "\"}]," << tail.str() << "}";
            send_json_response(cli, 200, "OK", body.str(), cors_hdrs);
        }

        std::fprintf(stderr,
            "[nc-http] #%llu %s pp=%d (%.1f tok/s) tg=%d (%.2f tok/s) hit=%.1f%% mtp=%.1f%% finish=%s\n",
            (unsigned long long)req_counter, stream ? "SSE" : "JSON",
            pp_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct, finish_reason);
        std::fflush(stderr);
        nc_close_sock(cli);
    }

    nc_close_sock(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk
