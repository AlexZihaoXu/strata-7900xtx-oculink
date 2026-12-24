// engine/src/nemochonk/nc_http_server.hpp - Lightweight cross-platform OpenAI-compatible HTTP+SSE server for strata-nemochonk.
// Connects directly to Strata Web UI (app/host openai-chat provider), strata bench, and any OpenAI client with zero third-party deps.
#pragma once

#include "nc_slots.hpp"
#include "nc_reply.hpp"
#include <atomic>
#include <thread>
#include "nc_engine.hpp"
#include "nc_tekken.hpp"
#include "nc_mmproj.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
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
#  include <sys/socket.h>
#  include <sys/types.h>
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
    const size_t n = in.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        switch (c) {
            case '"':  out += "\\\""; ++i; break;
            case '\\': out += "\\\\"; ++i; break;
            case '\b': out += "\\b";  ++i; break;
            case '\f': out += "\\f";  ++i; break;
            case '\n': out += "\\n";  ++i; break;
            case '\r': out += "\\r";  ++i; break;
            case '\t': out += "\\t";  ++i; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                    ++i;
                } else if (c < 0x80) {
                    out.push_back((char)c);
                    ++i;
                } else if (c >= 0xC2 && c <= 0xDF && i + 1 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    if ((c1 & 0xC0u) == 0x80u) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        i += 2;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    const unsigned char c2 = static_cast<unsigned char>(in[i + 2]);
                    const bool ok = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) &&
                                    !(c == 0xE0 && c1 < 0xA0) && !(c == 0xED && c1 >= 0xA0);
                    if (ok) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        out.push_back((char)c2);
                        i += 3;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n) {
                    const unsigned char c1 = static_cast<unsigned char>(in[i + 1]);
                    const unsigned char c2 = static_cast<unsigned char>(in[i + 2]);
                    const unsigned char c3 = static_cast<unsigned char>(in[i + 3]);
                    const bool ok = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) && ((c3 & 0xC0u) == 0x80u) &&
                                    !(c == 0xF0 && c1 < 0x90) && !(c == 0xF4 && c1 > 0x8F);
                    if (ok) {
                        out.push_back((char)c);
                        out.push_back((char)c1);
                        out.push_back((char)c2);
                        out.push_back((char)c3);
                        i += 4;
                    } else {
                        out += "\xEF\xBF\xBD";
                        ++i;
                    }
                } else {
                    out += "\xEF\xBF\xBD";
                    ++i;
                }
                break;
        }
    }
    return out;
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

// Text of a message (text parts joined with a newline, as before). Image parts go to out_image_urls, and when the message
// has any, out_parts gets every part in order (text parts that follow each other joined the same way).
static inline std::string extract_message_text(const JVal& content_val, std::vector<std::string>* out_image_urls = nullptr,
                                               std::vector<TekkenTokenizer::ChatPart>* out_parts = nullptr) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        std::vector<TekkenTokenizer::ChatPart> parts;
        bool any_image = false;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            const std::string tp = t ? t->as_str() : "";
            if (tp.empty() || tp == "text" || tp == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                    if (!parts.empty() && parts.back().image < 0) parts.back().text += "\n" + txt->s;
                    else parts.push_back({-1, txt->s});
                }
            } else if ((tp == "image_url" || tp == "input_image") && out_image_urls) {
                const auto* iu = part.get("image_url");
                std::string url;
                if (iu && iu->type == JVal::Obj) {
                    if (const auto* u = iu->get("url"); u && u->type == JVal::Str) url = u->s;
                } else if (iu && iu->type == JVal::Str) {
                    url = iu->s;
                }
                parts.push_back({(int)out_image_urls->size(), {}});
                out_image_urls->push_back(url);   // an empty URL is refused later with the others
                any_image = true;
            }
        }
        if (any_image && out_parts) *out_parts = std::move(parts);
        return out;
    }
    return {};
}

#ifndef _WIN32
// SIGTERM: paused replies that are not on disk yet are saved, then the process ends by the signal as it would have without
// this. At most 5 s, whatever the GPU or the disk do.
inline int g_sigterm_pipe[2] = {-1, -1};
inline void save_at_sigterm(NcTurns& turns) {
    if (::pipe(g_sigterm_pipe) != 0) return;
    std::thread([&turns] {
        char c;
        while (::read(g_sigterm_pipe[0], &c, 1) != 1) {}
        const auto t0 = std::chrono::steady_clock::now();
        auto done = std::make_shared<std::atomic<bool>>(false);
        std::thread([&turns, done] {
            turns.save_all();
            while (!turns.eng.ckpt_idle()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            *done = true;
        }).detach();
        while (!*done && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5)) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        std::fprintf(stderr, "[ckpt] end: %s in %.0f ms\n", *done ? "all is saved" : "NOT all could be saved",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stderr);
        ::signal(SIGTERM, SIG_DFL);
        ::kill(::getpid(), SIGTERM);
    }).detach();
    ::signal(SIGTERM, [](int) { [[maybe_unused]] const auto n = ::write(g_sigterm_pipe[1], "x", 1); });
}
#endif

} // namespace http_detail

inline int run_openai_http_server(NcEngine& engine,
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

    const auto& pl = engine.placement();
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
        "[nc-http] model=%s gpus=%d peer=%d mtp=%d (depth=%d) max_ctx=%d vram_experts=%d/%d\n"
        "[nc-http] Strata Web UI: add OpenAI-compatible connection with base URL http://%s:%d/v1\n",
        scfg.host.c_str(), scfg.port, model_id.c_str(), pl.num_gpus, opts.peer_device,
        (int)pl.mtp_loaded, opts.mtp_depth, opts.max_ctx, pl.total_vram_experts, pl.total_moe_experts,
        scfg.host.c_str(), scfg.port);
    if (!bind_loopback) {
        std::fprintf(stderr,
            "[nc-http] WARNING: binding to non-loopback host '%s' without authentication! "
            "Wildcard CORS disabled (loopback Origin only); protect this port with a firewall or reverse proxy.\n",
            scfg.host.c_str());
    }
    std::fflush(stderr);

    std::atomic<uint64_t> req_counter{0};
    NcTurns turns(engine);
    NcKeepBook book;   // conversations that can be forgotten
#ifndef _WIN32
    if (engine.ckpt_on()) save_at_sigterm(turns);
#endif

    // A reply that is being written or is paused: all it takes to go on besides the KV cache. A paused one is small (token
    // ids and text), except for its images' files, which are kept so that they can be read again if the cache is gone.
    struct Job {
        std::vector<int> prompt_ids;
        NcReplyState state;
        int next = 0;   // sampled, not read by the model yet
        std::mt19937_64 rng;
        NcSamplingParams sp;
        std::vector<NcImage> images;
        std::vector<int> image_pos;
        NcKeepId keep;             // whose it is
        uint64_t req_id = 0;       // of the first part: the reply and its tool calls keep their ids
        int64_t created_ts = 0;
        size_t bytes() const {
            size_t n = sizeof(*this) + prompt_ids.capacity() * sizeof(int) + state.bytes();
            for (const auto& im : images) n += sizeof(im) + im.file.capacity();
            return n;
        }
    };
    auto env_or = [](const char* name, long def) { const char* v = std::getenv(name); return v ? std::max(0L, std::atol(v)) : def; };
    NcPausedStore<Job> paused((size_t)env_or("STRATA_PAUSE_MAX", 64), (size_t)env_or("STRATA_PAUSE_MAX_MB", 128) << 20,
                              std::chrono::seconds(env_or("STRATA_PAUSE_TTL_S", 3600)));
    static const char* const kNoSuchReply =
        "{\"error\":{\"message\":\"No paused reply with this resume_id: it is unknown, was already resumed, or has expired\","
        "\"type\":\"invalid_request_error\",\"code\":\"resume_not_found\"}}";
    static const char* const kDeleted =
        "{\"error\":{\"message\":\"This conversation was deleted\",\"type\":\"invalid_request_error\",\"code\":\"conversation_deleted\"}}";
    const NcReplyIds reply_ids{TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END,
                               TekkenTokenizer::ID_TOOL_CALLS, TekkenTokenizer::ID_ARGS};

    // Everything a new request says about its reply. Returns the error body (400) when it cannot be written, else "".
    auto read_request = [&](const JVal& jreq, Job& job) -> std::string {
        const JVal* jmsgs = jreq.get("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            return "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}";
        }
        if (const JVal* jrf = jreq.get("response_format"); jrf && jrf->type != JVal::Null) {
            const bool is_text = (jrf->type == JVal::Obj && jrf->get("type") && jrf->get("type")->as_str() == "text");
            if (!is_text) {
                return "{\"error\":{\"message\":\"response_format is not supported by standalone --port; use serve.server for structured outputs\",\"type\":\"invalid_request_error\"}}";
            }
        }

        std::vector<TekkenTokenizer::ChatMessage> msgs;
        std::vector<std::string> image_urls;
        std::string img_err;
        msgs.reserve(jmsgs->arr.size());
        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JVal::Obj) continue;
            TekkenTokenizer::ChatMessage m;
            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
            if (const auto* c = jm.get("content")) {
                const size_t before = image_urls.size();
                m.content = extract_message_text(*c, &image_urls, &m.parts);
                if (image_urls.size() > before && m.role != "user" && img_err.empty())
                    img_err = "images are only allowed in user messages (found one in a " + m.role + " message)";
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

        job.sp.temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        job.sp.top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        job.sp.min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        job.sp.top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        const uint64_t seed = jreq.get("seed") ? (uint64_t)std::llround(jreq.get("seed")->as_num((double)scfg.default_seed)) : scfg.default_seed;

        std::string reasoning_effort = scfg.default_reasoning_effort;
        if (const auto* re = jreq.get("reasoning_effort")) reasoning_effort = re->as_str(reasoning_effort);
        if (const auto* ctk = jreq.get("chat_template_kwargs")) {
            if (const auto* et = ctk->get("enable_thinking")) {
                if (et->type == JVal::Bool && !et->b) reasoning_effort = "none";
            }
            if (const auto* re2 = ctk->get("reasoning_effort")) reasoning_effort = re2->as_str(reasoning_effort);
        }

        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) job.state.stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) job.state.stop_seqs.push_back(it.s);
                }
            }
        }

        // Images: checked here (format, size, identity from the header and the bytes), read after the prefix is known.
        auto& images = job.images;
        images.resize(image_urls.size());
        std::vector<std::vector<int>> image_ids(image_urls.size());
        if (img_err.empty() && !image_urls.empty() && !engine.has_mmproj())
            img_err = "this model reads no images (the engine was started without --mmproj)";
        for (size_t k = 0; k < image_urls.size() && img_err.empty(); ++k) {
            std::string e;
            if (!nc_decode_data_url(image_urls[k], images[k].file, e) || !engine.image_inspect(images[k], e)) {
                img_err = "image " + std::to_string(k + 1) + ": " + e;
                break;
            }
            image_ids[k].resize((size_t)images[k].geom.tokens);
            nc_image_token_ids(images[k].id, images[k].geom.tokens, image_ids[k].data());
            image_ids[k].push_back(TekkenTokenizer::ID_IMG_END);
        }
        if (!img_err.empty()) {
            return "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"invalid_request_error\",\"code\":\"invalid_image\"}}";
        }
        std::vector<std::string>().swap(image_urls);   // the base64 copies are no longer needed
        auto& image_pos = job.image_pos;
        auto& prompt_ids = job.prompt_ids;
        prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json, &image_ids, &image_pos);
        for (size_t k = 0; k < images.size(); ++k)
            if (image_pos[k] < 0) {   // cannot happen: every image part is in a user message
                img_err = "image " + std::to_string(k + 1) + " has no place in the prompt";
                break;
            }
        if (!img_err.empty()) {
            return "{\"error\":{\"message\":\"" + json_escape(img_err) + "\",\"type\":\"invalid_request_error\"}}";
        }
        if ((int)prompt_ids.size() >= opts.max_ctx) {
            return "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}";
        }
        job.state.max_tokens = std::min(max_tokens, opts.max_ctx - (int)prompt_ids.size());
        job.rng.seed(seed);
        return "";
    };

    // Every worker handles one connection at a time. A few more than there are slots, so that /health and waiting
    // requests do not block each other; many more when requests can wait for a certain slot while others are free.
    auto serve_connections = [&]() {
    for (;;) {
        NcKeepUse keep(book);      // before the slot: it's free when this ends
        NcSlotView eng(turns);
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
            uint64_t shared = 0, single = 0;
            turns.step_counts(shared, single);
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"forget\":true,\"gpus\":" << pl.num_gpus
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << req_counter.load()
                << ",\"slots\":" << engine.slots() << ",\"slot_list\":[";
            const auto use = turns.use();   // sizes and how full, never whose
            for (size_t i = 0; i < use.size(); ++i)
                oss << (i ? "," : "") << "{\"ctx\":" << use[i].ctx << ",\"tokens\":" << use[i].tokens << ",\"busy\":" << (use[i].busy ? "true" : "false") << "}";
            oss << "],\"kv_token_bytes\":" << engine.kv_token_bytes() << ",\"state_bytes\":" << engine.state_bytes()
                << ",\"waiting\":" << turns.waiting() << ",\"slots_busy\":" << turns.busy_slots() << ",\"steps_shared\":" << shared << ",\"steps_single\":" << single
                << (turns.pass_convs() > 2 ? ",\"steps_with\":[" + std::to_string(turns.passes()[0]) + "," + std::to_string(turns.passes()[1]) + "," +
                                             std::to_string(turns.passes()[2]) + "," + std::to_string(turns.passes()[3]) + "]" : std::string())
                << ",\"paused\":" << paused.count() << ",\"ckpt\":" << engine.ckpt_stats_json() << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":" << engine.slots() << ",\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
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

        // A paused reply that nobody will resume (the user pressed Stop): free it now instead of when it expires.
        const std::string chat_path = "/v1/chat/completions/";
        if (req.method == "DELETE" && req.path.rfind(chat_path, 0) == 0) {
            const bool ok = paused.drop(req.path.substr(chat_path.size()));
            send_json_response(cli, ok ? 200 : 404, ok ? "OK" : "Not Found", ok ? "{\"deleted\":true}" : kNoSuchReply, cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        // A deleted conversation: its requests end, then nothing that only it had is left, on disk, in the slots or in RAM. 200
        // also when nothing is known of it. Anything else: it isn't done, and has to be asked again.
        const std::string conversations = "/v1/conversations/";
        if (req.method == "DELETE" && req.path.rfind(conversations, 0) == 0) {
            const std::string id = req.path.substr(conversations.size());
            if (!nc_keep_id_ok(id)) {
                send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Not a conversation's id\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
            const NcKeepId who = nc_keep_id(id);
            book.bury(who);
            turns.wake();
            std::string why = "one of its requests is still ending";
            const bool left = book.wait_left(who, std::chrono::seconds(20));
            paused.drop_if([&](const Job& j) { return j.keep == who; });
            const bool ok = left && turns.forget(who, why);
            send_json_response(cli, ok ? 200 : left ? 500 : 503, ok ? "OK" : left ? "Internal Server Error" : "Service Unavailable",
                               ok ? "{\"deleted\":true}" : "{\"error\":{\"message\":\"" + json_escape(why) + "\",\"type\":\"server_error\",\"code\":\"not_forgotten\"}}", cors_hdrs);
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

        // pause_after: n      pause once this response has n tokens; it then ends with finish_reason "paused" and a resume_id.
        // resume_id: "..."    go on with that reply. The rest of the request is the first one's; only stream (required) and
        //                     pause_after are read again.
        // say_waiting: true   (with stream) when it has to wait for a slot that is large enough, the stream begins after 0.2 s
        //                     with {"queued":true,"slots":S,"waiting":W}: S slots would do, W requests wait for one of them.
        //                     It comes again every few seconds, and {"queued":false} when it has one. Errors after that are
        //                     events, too.
        // keep: {"id": "..."} whose conversation it is (up to 128 of A-Z a-z 0-9 _ -), for DELETE /v1/conversations/{id}. A
        //                     resumed reply is its first request's. 410 when it was deleted, also in the middle of a reply.
        const bool stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        const JVal* jpause = jreq.get("pause_after");
        const JVal* jresume = jreq.get("resume_id");
        if (jpause && jpause->type == JVal::Null) jpause = nullptr;
        if (jresume && jresume->type == JVal::Null) jresume = nullptr;
        const bool resumed = jresume != nullptr;
        const bool say_waiting = stream && jreq.get("say_waiting") && jreq.get("say_waiting")->as_bool(false);
        const int pause_after = jpause ? jpause->as_int(0) : 0;
        Job job;
        std::string bad;
        const JVal* jkeep = jreq.get("keep");
        if (jkeep && jkeep->type == JVal::Null) jkeep = nullptr;
        const std::string keep_id = jkeep && jkeep->type == JVal::Obj && jkeep->get("id") ? jkeep->get("id")->as_str() : std::string();
        if (jpause && pause_after < 1) bad = "{\"error\":{\"message\":\"pause_after must be a whole number above 0\",\"type\":\"invalid_request_error\"}}";
        else if ((jpause || resumed) && !stream) bad = "{\"error\":{\"message\":\"pause_after and resume_id need stream: true\",\"type\":\"invalid_request_error\"}}";
        else if (jkeep && !nc_keep_id_ok(keep_id)) bad = "{\"error\":{\"message\":\"keep.id must be 1 to 128 of A-Z a-z 0-9 _ -\",\"type\":\"invalid_request_error\"}}";
        else if (!resumed) bad = read_request(jreq, job);
        if (!bad.empty()) {
            send_json_response(cli, 400, "Bad Request", bad, cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        if (resumed && !paused.take(jresume->as_str(), job)) {
            send_json_response(cli, 404, "Not Found", kNoSuchReply, cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        if (!resumed && jkeep) job.keep = nc_keep_id(keep_id);
        if (!keep.enter(job.keep)) {
            send_json_response(cli, 410, "Gone", kDeleted, cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        eng.set_keep(job.keep, keep.flag());
        if (!resumed) {
            job.req_id = ++req_counter;
            job.created_ts = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
        }
        const uint64_t req_id = job.req_id;
        const int64_t created_ts = job.created_ts;
        std::string comp_id = "chatcmpl-nc-" + std::to_string(created_ts) + "-" + std::to_string(req_id);

        // What the model has to have read before the next step. A resumed reply: its prompt and all it wrote, without the
        // token that comes next. Usually the slot still holds exactly that; when another conversation took the slot, the
        // save point made at the pause is loaded; without one, the rest is read again.
        auto t_resume = std::chrono::steady_clock::now();
        std::vector<int> prompt_ids = resumed ? job.prompt_ids : std::move(job.prompt_ids);
        const int turn_n = (int)prompt_ids.size();
        const int new_n = nc_new_tokens(prompt_ids.data(), turn_n, TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST);
        if (resumed) {
            prompt_ids.insert(prompt_ids.end(), job.state.written.begin(), job.state.written.end());
            prompt_ids.push_back(job.next);
        }
        std::string err;
        bool sse_open = false;
        auto open_sse = [&]() -> bool {
            if (sse_open) return true;
            sse_open = true;
            return send_str(cli,
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n");
        };
        auto fail = [&](int status, const char* reason, std::string body) {
            if (keep.gone()) { status = 410; reason = "Gone"; body = kDeleted; }
            if (sse_open) send_str(cli, "data: " + body + "\n\n");
            else send_json_response(cli, status, reason, body, cors_hdrs);
        };
        NcTurns::OnWait on_wait;
        if (say_waiting) on_wait = [&](bool on, int fits, int waiting) -> bool {
            std::ostringstream ev;
            ev << "data: {\"queued\":" << (on ? "true" : "false");
            if (on) ev << ",\"slots\":" << fits << ",\"waiting\":" << waiting;
            ev << "}\n\n";
            return open_sse() && send_str(cli, ev.str());
        };
        // Room it should find in another slot, so that it does not move again soon, and how little is enough to stay.
        static const int slot_room = (int)env_or("STRATA_SLOT_ROOM", 4096);
        auto ask_for = [&](int n, int stay) {
            const int rest = std::max(1, job.state.max_tokens - (int)job.state.written.size());
            return NcSlotAsk{n, std::min(rest, slot_room), std::min(rest, stay)};
        };
        const int cache_n = eng.reuse_prefix(prompt_ids.data(), ask_for((int)prompt_ids.size(), resumed ? 64 : 1024), err, turn_n, on_wait);
        if (cache_n == -2) {   // the client went away while it waited, or the conversation was deleted
            if (keep.gone()) fail(410, "Gone", kDeleted);
            nc_close_sock(cli);
            continue;
        }
        t_resume += std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(eng.waited_ms()));
        const int disk_n = std::max(0, eng.reused_from_disk());
        if (resumed) prompt_ids.pop_back();
        auto& images = job.images;
        const auto& image_pos = job.image_pos;
        if (cache_n < 0) {
            fail(500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}");
            nc_close_sock(cli);
            continue;
        }
        const int delta_n = (int)prompt_ids.size() - cache_n;
        // Images whose rows reach past the reused prefix are read now (decode and resize on this thread, the encoder in a
        // turn); the others are covered by the prefix or a checkpoint. Their rows stay with this slot for the prompt passes.
        std::vector<std::vector<uint16_t>> img_rows(images.size());
        std::vector<NcImageRows> spans;
        int images_read = 0;
        double images_ms = 0.0;
        {
            bool img_ok = true;
            int status = 500;
            for (size_t k = 0; k < images.size() && img_ok; ++k) {
                const int pos = image_pos[k], n = images[k].geom.tokens;
                if (pos + n <= cache_n) continue;
                const auto ti = std::chrono::steady_clock::now();
                if (!engine.image_prepare(images[k], err)) { img_ok = false; status = 400; err = "image " + std::to_string(k + 1) + ": " + err; break; }
                img_ok = eng.encode_image(images[k], img_rows[k], err);
                std::vector<float>().swap(images[k].chw);
                images_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti).count();
                ++images_read;
                if (img_ok) spans.push_back({pos, n, img_rows[k].data()});
            }
            eng.set_image_rows(spans);   // always: replaces whatever an earlier request left in this slot
            if (!img_ok) {
                eng.set_image_rows({});
                fail(status, status == 400 ? "Bad Request" : "Internal Server Error",
                     "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"" +
                     (status == 400 ? "invalid_request_error" : "server_error") + "\"}}");
                nc_close_sock(cli);
                continue;
            }
        }
        eng.reset_stats();
        const auto [temp, top_p, min_p, top_k] = job.sp;
        auto& rng = job.rng;
        int& next_id = job.next;
        const auto t_pp0 = resumed ? t_resume : std::chrono::steady_clock::now();   // resuming counts from the load on

        // Save a prefix checkpoint at the deepest turn boundary ([/INST] or EOS) before the tail so
        // follow-up turns and branched retries reuse the KV+GDP prefix even when Mistral v15 appends
        // [THINK][/THINK] (reasoning_effort=none) or omits historical [THINK]...[/THINK] blocks.
        const int split_pos = nc_prefix_split_pos(
            prompt_ids.data(), (int)prompt_ids.size(), cache_n,
            TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);
        // --ckpt-dir: more save points on disk (the shared start, the end of the last message, message starts). The
        // old split and the end of the last message also go into the prefix checkpoint ring; the others only to disk.
        std::vector<std::pair<int, int>> splits;
        if (resumed) {
            if (delta_n > 0 && !eng.forward_tokens(prompt_ids.data() + cache_n, delta_n, false, nullptr, nullptr, err)) {
                fail(500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}");
                nc_close_sock(cli);
                continue;
            }
        } else if (engine.ckpt_on()) {
            const NcChatIds ci{TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST, TekkenTokenizer::ID_INST_END,
                               TekkenTokenizer::ID_TOOL_RESULTS, TekkenTokenizer::ID_TOOL_RESULTS_END,
                               TekkenTokenizer::ID_THINK, TekkenTokenizer::ID_THINK_END};
            splits = nc_ckpt_splits(prompt_ids.data(), (int)prompt_ids.size(), cache_n, ci,
                                    engine.ckpt_min_piece(), engine.ckpt_messages(), engine.ckpt_shared_min());
            if (split_pos > cache_n && split_pos < (int)prompt_ids.size()) {
                bool have = false;
                for (const auto& sp : splits) have |= sp.first == split_pos;
                if (!have) splits.push_back({split_pos, prompt_ids[(size_t)split_pos - 1] == TekkenTokenizer::ID_INST_END ? 1 : 6});
                std::sort(splits.begin(), splits.end());
            }
        } else if (split_pos > cache_n && split_pos < (int)prompt_ids.size()) {
            splits.push_back({split_pos, 0});
        }
        if (resumed) {
            // nothing to sample: the next token is known
        } else if (!splits.empty()) {
            const int L = (int)prompt_ids.size();
            const int end_msg = (prompt_ids[(size_t)L - 2] == TekkenTokenizer::ID_THINK &&
                                 prompt_ids[(size_t)L - 1] == TekkenTokenizer::ID_THINK_END) ? L - 2 : L;
            bool fwd_ok = true;
            int at = cache_n;
            for (const auto& sp : splits) {
                if (!(fwd_ok = eng.forward_tokens(prompt_ids.data() + at, sp.first - at, false, nullptr, nullptr, err))) break;
                at = sp.first;
                if (at == split_pos || at == end_msg) eng.save_prefix_checkpoint(sp.second);
                else eng.ckpt_mark(sp.second);
            }
            if (!fwd_ok) {
                fail(500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}");
                nc_close_sock(cli);
                continue;
            }
            if (!eng.forward_and_sample(prompt_ids.data() + at, (int)prompt_ids.size() - at,
                                        temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                fail(500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}");
                nc_close_sock(cli);
                continue;
            }
        } else {
            if (!eng.forward_and_sample(prompt_ids.data() + cache_n, delta_n,
                                               temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                fail(500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}");
                nc_close_sock(cli);
                continue;
            }
        }
        auto t_pp1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count() + (resumed ? 0.0 : images_ms);   // images count as reading
        if (!spans.empty()) eng.set_image_rows({});   // the prompt is read: the rows are not needed for writing
        if (!resumed) {
            if ((int)prompt_ids.size() >= 16) eng.save_prefix_checkpoint();
            job.prompt_ids = std::move(prompt_ids);
        }

        bool client_alive = true;
        if (stream) {
            client_alive = open_sse();
            if (client_alive) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]";
                // The prompt is read: its size, long before the usage at the end. A resumed part has nothing new to say.
                if (!resumed) c0 << ",\"prompt\":{\"tokens\":" << turn_n << ",\"cached_tokens\":" << cache_n << ",\"disk_tokens\":" << disk_n << ",\"new_tokens\":" << new_n << "}";
                c0 << "}\n\n";
                client_alive = send_str(cli, c0.str());
            }
        }

        eng.reset_stats();
        auto t_tg0 = std::chrono::steady_clock::now();
        const size_t images_n = job.images.size();
        struct OutToolCall {
            std::string id;
            std::string name;
            std::string arguments;
        };
        std::vector<OutToolCall> tool_calls_acc;   // for a JSON response
        std::string reasoning_acc, content_acc;

        // One tool call delta. The first of a call has its id and name, the later ones only more of the arguments.
        auto send_tool_delta = [&](size_t idx, const std::string& id, const std::string& name, const std::string& args) -> bool {
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx;
            if (!id.empty()) ev << ",\"id\":\"" << id << "\",\"type\":\"function\"";
            ev << ",\"function\":{";
            if (!id.empty()) ev << "\"name\":\"" << json_escape(name) << "\",";
            ev << "\"arguments\":\"" << json_escape(args) << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };
        auto tool_call_id = [&](size_t idx) { return "call_nc_" + std::to_string(req_id) + "_" + std::to_string(idx); };

        NcReplySink sink;
        sink.tool = [&](size_t idx, bool first, const std::string& name, const std::string& args) -> bool {
            if (stream) return send_tool_delta(idx, first ? tool_call_id(idx) : std::string(), name, args);
            if (first) tool_calls_acc.push_back({tool_call_id(idx), name, args});
            else tool_calls_acc.back().arguments += args;
            return true;
        };
        sink.text = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (!stream) {
                (is_reasoning ? reasoning_acc : content_acc) += piece;
                return true;
            }
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\""
               << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        const int gen_before = (int)job.state.written.size();
        NcReply reply(job.state, reply_ids, [&](int tid) { return tok.decode_token(tid, false); }, std::move(sink));
        auto step = [&](int last, std::vector<int>& out) -> bool {
            if (keep.gone()) return false;
            if ((pl.mtp_loaded || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
                const bool ok = temp <= 0.0f ? eng.step_mtp_greedy(last, opts.mtp_depth, out, err)
                                             : eng.step_mtp_sample(last, opts.mtp_depth, job.sp, rng, out, err);
                if (!ok) std::fprintf(stderr, "[nc-http] MTP step error: %s\n", err.c_str());
                return ok;
            }
            out.assign(1, 0);
            const bool ok = eng.forward_and_sample(&last, 1, temp, top_p, min_p, top_k, rng(), out.data(), err);
            if (!ok) std::fprintf(stderr, "[nc-http] decode error: %s\n", err.c_str());
            return ok;
        };
        // The slot is full: the conversation goes on in a larger one. It is moved there if one is free now; if it has to wait,
        // others may use its slot meanwhile, and it is loaded from its save point, or read again without one.
        auto go_on_in_larger = [&]() -> bool {
            eng.ckpt_mark_later(4);
            eng.close();
            std::vector<int> ids = job.prompt_ids;
            ids.insert(ids.end(), job.state.written.begin(), job.state.written.end());
            ids.push_back(job.next);
            const int have = eng.reuse_prefix(ids.data(), ask_for((int)ids.size(), 1), err, turn_n, on_wait);
            if (have < 0) return false;
            ids.pop_back();
            std::vector<std::vector<uint16_t>> rows(job.images.size());
            std::vector<NcImageRows> at;
            for (size_t k = 0; k < job.images.size(); ++k) {
                const int pos = job.image_pos[k], n = job.images[k].geom.tokens;
                if (pos + n <= have) continue;
                if (!engine.image_prepare(job.images[k], err) || !eng.encode_image(job.images[k], rows[k], err)) return false;
                std::vector<float>().swap(job.images[k].chw);
                at.push_back({pos, n, rows[k].data()});
            }
            const bool images_again = !at.empty();
            eng.set_image_rows(std::move(at));
            const bool ok = have >= (int)ids.size() || eng.forward_tokens(ids.data() + have, (int)ids.size() - have, false, nullptr, nullptr, err);
            if (images_again) eng.set_image_rows({});
            eng.reset_stats();
            return ok;
        };
        std::string resume_id;
        int gen_cnt = 0;   // of this response
        bool moved_ok = true;
        double waited_ms = 0.0;   // for a larger slot, while it wrote
        if (client_alive) {
            for (;;) {
                // The model reads the prompt and all that is written: so many tokens fit before the slot is full.
                const int stop_at = std::max(1, eng.ctx() - turn_n);
                const int from = reply.count();
                if (!nc_write_reply(reply, reply_ids, next_id, pause_after, step, stop_at)) break;
                gen_cnt = reply.count() - gen_before;
                const bool full = reply.count() >= stop_at;
                if (pause_after > 0 && (!full || reply.count() > from)) {   // a full slot is a good moment to pause, too
                    resume_id = paused.put(job, job.bytes());   // `job` is empty from here on
                    if (!resume_id.empty()) break;
                    // no room to keep it: it goes on, and tries again after as many tokens
                }
                if (full) {
                    if (!(moved_ok = go_on_in_larger())) break;
                    waited_ms += eng.waited_ms();
                }
            }
        }
        if (keep.gone()) {   // nothing of it is saved any more
            eng.close();
            if (!resume_id.empty()) paused.drop(resume_id);
            fail(410, "Gone", kDeleted);
            nc_close_sock(cli);
            continue;
        }
        if (!moved_ok) {
            std::fprintf(stderr, "[nc-http] #%llu could not go on in a larger slot: %s\n", (unsigned long long)req_id, err.empty() ? "the client went away" : err.c_str());
            eng.close();
            fail(500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}");
            nc_close_sock(cli);
            continue;
        }
        const char* finish_reason = "paused";
        if (resume_id.empty()) {
            finish_reason = reply.finish();
            gen_cnt = reply.count() - gen_before;
            client_alive = client_alive && reply.alive();
        }

        auto t_tg1 = std::chrono::steady_clock::now();
        // The end of the answer; at a pause only a save point on disk (--ckpt-dir), made when another conversation takes the slot.
        if (!resume_id.empty()) eng.ckpt_mark_later(4);
        else if (gen_cnt > 0 && eng.cur_pos() >= 16) eng.save_prefix_checkpoint(3);
        double tg_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count() - waited_ms;
        const int pp_total_n = cache_n + delta_n;
        const int pp_n = delta_n;
        const int pred_n = resume_id.empty() ? std::max(0, gen_cnt - 1) : gen_cnt;   // paused: the token that comes next is made too
        const double pp_tps = (double)pp_n / std::max(pp_ms / 1000.0, 1e-9);
        const double tg_tps = (double)pred_n / std::max(tg_ms / 1000.0, 1e-9);
        const auto& st = eng.stats();
        const double hit_pct = st.total_expert_lookups > 0
            ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
        const double mtp_pct = st.mtp_drafted > 0
            ? (100.0 * (double)st.mtp_accepted / (double)st.mtp_drafted) : 0.0;

        std::ostringstream tail;
        tail << "\"usage\":{\"prompt_tokens\":" << pp_total_n
             << ",\"completion_tokens\":" << gen_cnt
             << ",\"total_tokens\":" << (pp_total_n + gen_cnt)
             << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << ",\"disk_tokens\":" << disk_n << ",\"new_tokens\":" << new_n << "}}"
             << ",\"timings\":{\"cache_n\":" << cache_n << ",\"prompt_n\":" << pp_n
             << ",\"prompt_ms\":" << pp_ms
             << ",\"prompt_per_second\":" << pp_tps
             << ",\"predicted_n\":" << pred_n
             << ",\"predicted_ms\":" << tg_ms
             << ",\"predicted_per_second\":" << tg_tps
             << ",\"vram_hit_pct\":" << hit_pct
             << ",\"images\":" << images_n << ",\"images_read\":" << images_read << ",\"images_ms\":" << images_ms
             << ",\"mtp_accept_pct\":" << mtp_pct << "}";

        eng.close();   // free the slot before the client can send its next turn, so that the turn finds it
        if (stream) {
            if (client_alive) {
                std::ostringstream fin;
                fin << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    << created_ts << ",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"";
                if (!resume_id.empty()) fin << ",\"resume_id\":\"" << resume_id << "\"";
                fin << "}]," << tail.str() << "}\n\ndata: [DONE]\n\n";
                client_alive = send_str(cli, fin.str());
            }
            if (!client_alive && !resume_id.empty()) paused.drop(resume_id);   // nobody knows the id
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
            (unsigned long long)req_id, stream ? "SSE" : "JSON",
            pp_n, pp_tps, gen_cnt, tg_tps, hit_pct, mtp_pct, finish_reason);
        std::fflush(stderr);
        nc_close_sock(cli);
    }
    };
    std::vector<std::thread> workers;
    for (int i = 1; i < (engine.slots() > 1 ? engine.slots() + (opts.slot_ctx.empty() ? 4 : 28) : 1); ++i) workers.emplace_back(serve_connections);
    serve_connections();
    for (auto& w : workers) w.join();

    nc_close_sock(srv);
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk
