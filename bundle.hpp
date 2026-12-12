// bundle.hpp — 可移植产物（.j8x）容器：字节码模块 + 多平台预编译库 + 下载地址
//
// 目标：一次编译，到处运行。j8c 把同一个模块和**每个平台各一份**的预编译库一起
// 打进一个文件；运行期由宿主按当前平台挑最合适的那份（挑不到再按 URL 下载，
// 全失败就抛一个可 catch 的异常）。
//
// 布局（全部小端）：
//   "J8XB" | u32 version=1
//   u32 moduleLen | module
//   u32 libCount  | libCount × { u32 nameLen,name; u32 tagLen,tag; u32 sonameLen,soname;
//                                u32 dataLen,data }
//   u32 urlCount  | urlCount × { u32 nameLen,name; u32 tagLen,tag; u32 urlLen,url }
//   u32 requireCount | requireCount × { u32 nameLen,name }
//   u32 entryNameLen | entryName        （可选，诊断用）
//
// tag 取值：linux-x86_64 / linux-aarch64 / macos-x86_64 / macos-arm64 /
//           windows-x86_64 / any（any 只在运行期兜底匹配）
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace jadeight {

inline constexpr char kBundleMagic[4] = {'J', '8', 'X', 'B'};
inline constexpr uint32_t kBundleVersion = 1;

struct BundleLib {
    std::string name;    // 逻辑库名（SDL3）
    std::string tag;     // 平台标签
    std::string soname;  // 落盘文件名（libSDL3.so / SDL3.dll）
    std::vector<uint8_t> data;
};

struct BundleUrl {
    std::string name;
    std::string tag;     // any 表示不挑平台
    std::string url;
};

struct BundleImage {
    std::vector<uint8_t> module;
    std::vector<BundleLib> libs;
    std::vector<BundleUrl> urls;
    std::vector<std::string> require;  // 运行期必须解析成功的库组
    std::string entryName;

    static bool looksLikeBundle(const uint8_t* p, size_t n) {
        return n >= 8 && std::memcmp(p, kBundleMagic, 4) == 0;
    }

    std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        auto u32 = [&](uint32_t v) {
            out.push_back(uint8_t(v));
            out.push_back(uint8_t(v >> 8));
            out.push_back(uint8_t(v >> 16));
            out.push_back(uint8_t(v >> 24));
        };
        auto str = [&](const std::string& s) {
            u32(uint32_t(s.size()));
            out.insert(out.end(), s.begin(), s.end());
        };
        out.insert(out.end(), kBundleMagic, kBundleMagic + 4);
        u32(kBundleVersion);
        u32(uint32_t(module.size()));
        out.insert(out.end(), module.begin(), module.end());
        u32(uint32_t(libs.size()));
        for (const auto& l : libs) { str(l.name); str(l.tag); str(l.soname); u32(uint32_t(l.data.size())); out.insert(out.end(), l.data.begin(), l.data.end()); }
        u32(uint32_t(urls.size()));
        for (const auto& u : urls) { str(u.name); str(u.tag); str(u.url); }
        u32(uint32_t(require.size()));
        for (const auto& r : require) str(r);
        str(entryName);
        return out;
    }

    bool deserialize(const uint8_t* p, size_t n) {
        size_t at = 0;
        auto need = [&](size_t k) { return at + k <= n; };
        auto u32 = [&](uint32_t& v) {
            if (!need(4)) return false;
            v = uint32_t(p[at]) | (uint32_t(p[at + 1]) << 8) | (uint32_t(p[at + 2]) << 16) | (uint32_t(p[at + 3]) << 24);
            at += 4;
            return true;
        };
        auto str = [&](std::string& s) {
            uint32_t len = 0;
            if (!u32(len) || !need(len)) return false;
            s.assign(reinterpret_cast<const char*>(p + at), len);
            at += len;
            return true;
        };
        if (!looksLikeBundle(p, n)) return false;
        at = 4;
        uint32_t ver = 0;
        if (!u32(ver) || ver != kBundleVersion) return false;
        uint32_t mlen = 0;
        if (!u32(mlen) || !need(mlen)) return false;
        module.assign(p + at, p + at + mlen);
        at += mlen;
        uint32_t libCount = 0;
        if (!u32(libCount)) return false;
        libs.clear();
        libs.reserve(libCount);
        for (uint32_t i = 0; i < libCount; ++i) {
            BundleLib l;
            uint32_t dlen = 0;
            if (!str(l.name) || !str(l.tag) || !str(l.soname) || !u32(dlen) || !need(dlen)) return false;
            l.data.assign(p + at, p + at + dlen);
            at += dlen;
            libs.push_back(std::move(l));
        }
        uint32_t urlCount = 0;
        if (!u32(urlCount)) return false;
        urls.clear();
        for (uint32_t i = 0; i < urlCount; ++i) {
            BundleUrl u;
            if (!str(u.name) || !str(u.tag) || !str(u.url)) return false;
            urls.push_back(std::move(u));
        }
        uint32_t reqCount = 0;
        if (!u32(reqCount)) return false;
        require.clear();
        for (uint32_t i = 0; i < reqCount; ++i) {
            std::string r;
            if (!str(r)) return false;
            require.push_back(std::move(r));
        }
        if (!str(entryName)) return false;
        return true;
    }
};

// 当前主机的库标签（打包时用来比对）
[[nodiscard]] inline const char* hostLibTag() {
#if defined(_WIN32)
    return "windows-x86_64";
#elif defined(__APPLE__)
#if defined(__aarch64__) || defined(__arm64__)
    return "macos-arm64";
#else
    return "macos-x86_64";
#endif
#elif defined(__linux__)
#if defined(__aarch64__)
    return "linux-aarch64";
#else
    return "linux-x86_64";
#endif
#else
    return "unknown";
#endif
}

} // namespace jadeight
