// ============================================================================
// Jadeight2ReWrite —— 合并式指令集虚拟机（ISA v3）
// ============================================================================
// 与 Jadeight2 的架构差异（本文件即实现）：
//   1. 指令合并：178 → 68 条 opcode（加异常三件套后 71 条）（跳转只有标签跳转，无相对跳转）。宽度/符号/浮点降级为「类型描述符」参数，
//      只在实现真的不同处（DIV/REM/SHR/大小比较/加宽/CVT）读取 sign 位。
//   2. save = 模块：一块连续只读字节码 + 函数目录，原生存 N 个函数；
//      CALL/RET 用**每线程帧栈**，不再为每次调用 new 一个 DataSave + 解释器嵌套。
//   3. 原生线程：THREAD_* 在进程内起 std::thread，共享进程内存，自带帧栈与原子指令。
//   4. 原生进程：PROC_* 走 fork()，真地址空间隔离；PROC_SHARE 提供 MAP_SHARED 共享内存。
//   5. 模板 JIT（jit.hpp）：按函数编译成 x86-64 原生码，类型特化、标签跳转直接变原生 jmp；
//      与解释器可互相调用，含不支持指令的函数整函数回退解释器。
//
// 执行模型：
//   Process（地址空间 / 管理器 / 线程表）
//     └─ Thread（寄存器 + 数据栈 + 作用域栈 + 帧栈 + 取指游标）
//   CALL 压帧 → 被调函数 STACK_INIT 以「调用时的 stackPtr」为帧基址 → RET 弹帧整帧回收。
// ============================================================================

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <set>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <ffi.h>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "isa.hpp"

using namespace jadeight;

// ============================================================================
// 基础内存工具（对齐安全，宽度可变；指令流操作数一律小端）
// ============================================================================
[[gnu::always_inline]] static inline uint64_t loadRaw(const uint8_t* src, uint8_t width) {
    uint64_t r = 0;
    for (uint8_t i = 0; i < width; ++i) r |= static_cast<uint64_t>(src[i]) << (8 * i);
    return r;
}
[[gnu::always_inline]] static inline void storeRaw(uint8_t* dst, uint64_t raw, uint8_t width) {
    for (uint8_t i = 0; i < width; ++i) dst[i] = static_cast<uint8_t>(raw >> (8 * i));
}
template <class T>
[[gnu::always_inline]] static inline T rdLE(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}
[[gnu::always_inline]] static inline uint64_t signExtend(uint64_t v, uint8_t width) {
    const uint8_t bits = static_cast<uint8_t>(width * 8);
    return static_cast<uint64_t>(static_cast<int64_t>(v << (64 - bits)) >> (64 - bits));
}

// 值 <-> 位模式
template <class T>
[[gnu::always_inline]] static inline uint64_t toBits(T v) {
    if constexpr (std::is_floating_point_v<T>) {
        using U = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
        return static_cast<uint64_t>(std::bit_cast<U>(v));
    } else {
        return static_cast<uint64_t>(static_cast<std::make_unsigned_t<T>>(v));
    }
}
template <class T>
[[gnu::always_inline]] static inline T fromBits(uint64_t raw) {
    if constexpr (std::is_floating_point_v<T>) {
        using U = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
        return std::bit_cast<T>(static_cast<U>(raw));
    } else {
        return static_cast<T>(static_cast<std::make_unsigned_t<T>>(raw));
    }
}

// ============================================================================
// Manager：跨线程/宿主共享的管理器（counter 固定在偏移 0）
// ============================================================================
struct Manager {
    std::atomic<uint64_t> counter{0}; // 偏移 0
    uint64_t magic = 0x4D414E47;      // 偏移 8：'MANG'
    void* hostData = nullptr;         // 偏移 16：宿主扩展槽
    void* shared = nullptr;           // 偏移 24
};

// ============================================================================
// save = 模块：连续字节码 + 函数目录（原生存多个函数）
// ============================================================================
struct save {
    struct FuncEntry {
        uint32_t offset = 0;  // 函数字节码在模块内的字节偏移
        uint32_t size = 0;
        uint32_t argSize = 0; // 参数缓冲字节数（调用方按此拷贝参数）
        uint32_t retSize = 0; // 返回值字节数
        uint32_t entry = 0;   // 入口偏移（相对模块起点）
    };

    std::vector<uint8_t> build; // 构造期
    std::vector<FuncEntry> funcs;
    uint32_t entryFunc = 0;     // 入口函数下标（loadImage 从模块里带进来）
    uint8_t* frozen = nullptr;   // mmap 只读映射
    size_t frozenBytes = 0;      // 映射长度（页对齐）
    size_t sizeField = 0;        // 供 GET_ADDRS 取地址的稳定 size 字段

    save() = default;
    save(const save&) = delete;
    save& operator=(const save&) = delete;
    save(save&& o) noexcept { *this = std::move(o); }
    save& operator=(save&& o) noexcept {
        if (this != &o) {
            release();
            build = std::move(o.build); funcs = std::move(o.funcs);
            frozen = o.frozen; frozenBytes = o.frozenBytes; sizeField = o.sizeField;
            o.frozen = nullptr; o.frozenBytes = 0;
        }
        return *this;
    }
    ~save() { release(); }

    static size_t pageSize() {
        static const size_t p = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        return p;
    }
    static size_t roundUp(size_t n) { const size_t pg = pageSize(); return (n + pg - 1) & ~(pg - 1); }

    // 追加一个函数；返回函数下标（构造期调用，freeze 后禁止）
    uint16_t addFunction(const uint8_t* bc, size_t n, uint32_t argSize, uint32_t retSize, uint32_t entry = 0) {
        FuncEntry e;
        e.offset = static_cast<uint32_t>(build.size());
        e.size = static_cast<uint32_t>(n);
        e.argSize = argSize;
        e.retSize = retSize;
        e.entry = e.offset + entry;
        build.insert(build.end(), bc, bc + n);
        funcs.push_back(e);
        return static_cast<uint16_t>(funcs.size() - 1);
    }
    // 冻结：拷进页对齐映射 + 追加 3 个 OP_TRAP 哨兵 + mprotect 只读
    void freeze() {
        release();
        sizeField = build.size() + 3;
        frozenBytes = roundUp(sizeField);
        void* m = mmap(nullptr, frozenBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) { std::perror("[save] mmap"); std::abort(); }
        frozen = static_cast<uint8_t*>(m);
        std::memcpy(frozen, build.data(), build.size());
        frozen[build.size()] = OP_TRAP;
        frozen[build.size() + 1] = OP_TRAP;
        frozen[build.size() + 2] = OP_TRAP;
        if (mprotect(frozen, frozenBytes, PROT_READ) != 0) std::perror("[save] mprotect");
    }
    [[nodiscard]] const uint8_t* code() const { return frozen; }
    [[nodiscard]] const FuncEntry& fn(uint16_t i) const { return funcs[i]; }
    [[nodiscard]] uint16_t funcCount() const { return static_cast<uint16_t>(funcs.size()); }

    // 从 v3 模块镜像装载（j8c / jasm 产出的 .bc）
    bool loadImage(const ModuleImage& img) {
        if (img.funcs.empty()) return false;
        entryFunc = img.entryFunc < img.funcs.size() ? img.entryFunc : 0;
        build = img.code;
        funcs.clear();
        for (const ModuleFunc& mf : img.funcs) {
            FuncEntry e;
            e.offset = mf.offset;
            e.size = mf.size;
            e.argSize = mf.argSize;
            e.retSize = mf.retSize;
            e.entry = mf.entry;
            funcs.push_back(e);
        }
        freeze();
        return true;
    }
    bool loadFromFile(const char* path) {
        std::FILE* fp = std::fopen(path, "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        const long n = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (n <= 0) { std::fclose(fp); return false; }
        std::vector<uint8_t> buf(static_cast<size_t>(n));
        const size_t got = std::fread(buf.data(), 1, buf.size(), fp);
        std::fclose(fp);
        if (got != buf.size()) return false;
        ModuleImage img;
        if (!img.deserialize(buf.data(), buf.size())) return false;
        return loadImage(img);
    }

private:
    void release() {
        if (frozen) { munmap(frozen, frozenBytes); frozen = nullptr; frozenBytes = 0; }
    }
};

// ============================================================================
// Thread / Process / VM
// ============================================================================
struct VM;
struct Process;
struct Thread;
bool gTracePc = false;   // J8_TRACE_PC=1：逐条打印 PC/opcode（诊断用）
// 环形缓冲：记录最近 64 条指令的 (pc, op)，trap 时打印（J8_TRACE_RING=1 开启）
struct TraceRingEntry { uint32_t pc; uint8_t op; };
TraceRingEntry gRing[64];
uint32_t gRingPos = 0;
bool gTraceRing = false;
bool gBadPc = false;   // 开启后检查取指偏移是否越界（诊断用）
class Jit; // jit.hpp

// ---- native 崩溃诊断（J8_CRASH_DIAG=1）----
// bad-load/bad-store 只拦 addr < 0x10000；垃圾指针（如 0x61a8...）会绕过检查
// 直接解引用 → j8run 原生 SIGSEGV，连 VM 的 trap 信息都拿不到。这里装一个
// SIGSEGV handler，把 ring trace、当前 pc/fnBase 与调用栈打到 stderr。
static volatile sig_atomic_t gCrashDiag = 0;
static const uint8_t* gCurBase = nullptr;
static const uint8_t* gCurPc = nullptr;
static uint32_t gCurFnBase = 0;
static uint32_t gCurLoadOff = 0;
static uint64_t gCurLdStable = 0;
static const char* gCurFnName = nullptr;
static const void* gCurThread = nullptr;
static void (*gCrashFrameDumper)(void) = nullptr;
static void crashDiagHandler(int sig, siginfo_t* si, void* uctx) {
    if (!gCrashDiag) { _exit(128 + sig); }
    {
        ucontext_t* uc = static_cast<ucontext_t*>(uctx);
        if (uc) {
            const auto& gr = uc->uc_mcontext.gregs;
            std::fprintf(stderr, "[native-crash] rip=%p rsp=%p rbp=%p rdi=%p rsi=%p rdx=%p rcx=%p r8=%p r9=%p\n",
                         (void*)gr[REG_RIP], (void*)gr[REG_RSP], (void*)gr[REG_RBP],
                         (void*)gr[REG_RDI], (void*)gr[REG_RSI], (void*)gr[REG_RDX],
                         (void*)gr[REG_RCX], (void*)gr[REG_R8], (void*)gr[REG_R9]);
        }
    }
    std::fprintf(stderr, "[native-crash] signal=%d addr=%p pc=%p off=%lld fnBase=%u fn=%s\n",
                 sig, si ? si->si_addr : nullptr, (const void*)gCurPc,
                 gCurBase && gCurPc ? (long long)(gCurPc - gCurBase) : -1LL,
                 unsigned(gCurFnBase), gCurFnName ? gCurFnName : "?");
    std::fprintf(stderr, "[native-crash] lastLoadOff=%u sizeField=%zu\n",
                 unsigned(gCurLoadOff), size_t(gCurLdStable ? *reinterpret_cast<const size_t*>(gCurLdStable) : 0));
    if (gCrashFrameDumper) { gCrashFrameDumper(); }
    if (gTraceRing || gBadPc) {
        std::fprintf(stderr, "[ring] last %u instrs (pc/op):", gRingPos < 64 ? gRingPos : 64u);
        uint32_t start = gRingPos > 64 ? gRingPos - 64 : 0;
        for (uint32_t ri = start; ri < gRingPos; ++ri) {
            std::fprintf(stderr, " %u:%u", gRing[ri & 63].pc, unsigned(gRing[ri & 63].op));
        }
        std::fprintf(stderr, "\n");
    }
    _exit(128 + sig);
}
static void installCrashDiag() {
    gCrashDiag = std::getenv("J8_CRASH_DIAG") != nullptr;
    if (!gCrashDiag) { return; }
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = crashDiagHandler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
}

struct Frame {
    const uint8_t* retP = nullptr; // 返回地址（调用点之后）
    uint64_t stackPtr = 0;         // 调用者的 stackPtr = 被调函数的帧基址
    uint32_t scopeDepth = 0;       // 调用者的作用域深度
    uint64_t r14 = 0, r15 = 0;     // 调用者的 R14/R15
    // R9..R13 是全局不变量寄存器：R10=&Thread（静态区基址）、R12=bcBase、
    // R13=ECS world、R9/R11 备用。它们同时又是第 6..10 个实参的寄存器
    // （R4+i 传参），被调函数写实参会覆盖调用者的全局值 → 返回后
    // pushStaticsBase 算出垃圾地址（曾导致 MEMCPY 段错误）。
    uint64_t r9 = 0, r10 = 0, r11 = 0, r12 = 0, r13 = 0;
    uint32_t fnBase = 0;           // 调用者的函数基址（函数相对跳转用）
};

struct Thread {
    VM* vm = nullptr;
    Process* proc = nullptr;
    uint64_t tid = 0;

    uint64_t regs[16] = {}; // R0..R15（R15=参数指针，R14=返回值指针，由 CALL 预置）
    uint8_t* stack = nullptr;
    uint64_t stackSize = 0;
    uint64_t stackPtr = 0;
    uint64_t* scope = nullptr;
    uint32_t scopeDepth = 0;
    uint32_t scopeCap = 0;
    uint8_t* statics = nullptr;   // static 局部区（编译器启动时分配；偏移 192，见 codegen）
    uint64_t closureEnv = 0;      // 当前闭包环境指针（偏移 200，见 codegen kClosureEnvOff）

    std::vector<Frame> frames;     // 帧栈，恒有 1 个根帧
    const uint8_t* base = nullptr; // 模块 code 基址（缓存，削减取指解引用）
    const uint8_t* p = nullptr;    // 取指游标
    uint32_t fnBase = 0;           // 当前函数在模块内的起点：JMP/BRANCH 目标是函数相对偏移
    uint32_t frameFloor = 1;       // 解释器 RET 的下界：帧数降到它就算本函数返回（JIT 回退用）

    // 异常处理帧：TRY_BEGIN 压入，TRY_END / 展开时弹出，保存"回到 catch 现场"所需的全部状态
    struct Handler {
        const uint8_t* retP = nullptr; // catch 的字节码地址
        uint32_t fnBase = 0;
        uint64_t stackPtr = 0;
        uint32_t scopeDepth = 0;
        uint64_t r14 = 0, r15 = 0;
        uint32_t frameDepth = 0;       // 装处理器时的帧数：展开时弹回它
    };
    std::vector<Handler> handlers;
    char errorMsg[256] = {};           // 最近一次错误消息（未捕获时打到 stderr）

    std::atomic<int> state{0}; // 0=运行 1=正常结束 2=非法
    int exitCode = 0;
    std::thread osThread;
    bool joinable = false;

    void ensureStack(uint64_t need) {
        if (need <= stackSize) return;
        uint64_t ns = stackSize ? stackSize : 4096;
        while (ns < need) ns *= 2;
        auto* nb = new uint8_t[ns];
        if (stack && stackPtr) std::memcpy(nb, stack, stackPtr);
        // 栈搬迁后修正所有仍指向旧栈的指针：R14/R15，以及 scope[] 里存的
        // 各层帧基址（SCOPE_BASE = scope[depth-1]）。漏掉 scope 会让后续
        // SLOT(off) 落在已释放的旧栈上 → 取指/读写跑到野指针。
        if (stack) {
            const uint64_t lo = reinterpret_cast<uint64_t>(stack);
            const uint64_t hi = lo + stackSize;
            auto fix = [&](uint64_t v) -> uint64_t {
                return (v >= lo && v < hi) ? reinterpret_cast<uint64_t>(nb) + (v - lo) : v;
            };
            // 注意：stackPtr / scope[] 存的是**字节偏移**（不是指针），不能修正；
            // 只有 R14/R15 与 handler 的 r14/r15 是指向栈内的真指针。
            for (int r = 14; r <= 15; ++r) regs[r] = fix(regs[r]);
            for (auto& h : handlers) {
                h.r14 = fix(h.r14);
                h.r15 = fix(h.r15);
            }
        }
        delete[] stack;
        stack = nb;
        stackSize = ns;
    }
    void ensureScope(uint32_t need) {
        if (need <= scopeCap) return;
        uint32_t ns = scopeCap ? scopeCap * 2 : 64;
        while (ns < need) ns *= 2;
        auto* nsc = new uint64_t[ns];
        if (scope && scopeDepth) std::memcpy(nsc, scope, sizeof(uint64_t) * scopeDepth);
        delete[] scope;
        scope = nsc;
        scopeCap = ns;
    }
    [[nodiscard]] uint64_t scopeBase() const { return scopeDepth ? scope[scopeDepth - 1] : 0; }
    [[nodiscard]] uint8_t* slot(uint32_t off) { return stack + scopeBase() + off; }
    void release() {
        delete[] stack; stack = nullptr; stackSize = 0;
        delete[] scope; scope = nullptr; scopeCap = 0;
    }
};

// ---- 调试钩子（j8dbg 用；为空时零开销，不影响 j8run/VM 行为）----
typedef void (*J8DebugHookFn)(Thread& t, uint32_t pc, uint32_t fnBase, void* user);
J8DebugHookFn gJ8DebugHook = nullptr;
void* gJ8DebugUser = nullptr;
// 异常/线程结束钩子（j8dbg v0.3：异常断点与 SPMD 线程生命周期；null 时零开销）
typedef void (*J8DebugExceptionHookFn)(Thread& t, const char* msg, uint32_t pc, uint32_t fnBase, void* user);
J8DebugExceptionHookFn gJ8DebugExceptionHook = nullptr;
void* gJ8DebugExceptionUser = nullptr;
typedef void (*J8DebugThreadEndHookFn)(Thread& t, void* user);
J8DebugThreadEndHookFn gJ8DebugThreadEndHook = nullptr;
void* gJ8DebugThreadEndUser = nullptr;
// 当前正在执行指令的起始 pc（与 gCurPc 区分：后者在指令内部取操作数时会前进）
static thread_local const uint8_t* gCurInstrPc = nullptr;

static void dumpCrashFrames() {
    const Thread* th = static_cast<const Thread*>(gCurThread);
    if (th == nullptr) { return; }
    std::fprintf(stderr, "[native-crash] frames depth=%zu:\n", th->frames.size());
    for (size_t fi = th->frames.size(); fi > 0; --fi) {
        std::fprintf(stderr, "  #%zu fnBase=%u\n", fi, th->frames[fi - 1].fnBase);
    }
}

struct Process {
    uint32_t pid = 0;
    std::shared_ptr<Manager> mgr;
    std::vector<Thread*> threadList;
    std::mutex mu;
};

struct VM {
    save module;
    std::shared_ptr<Manager> mgr = std::make_shared<Manager>();
    std::mutex mu;
    std::vector<std::unique_ptr<Process>> procs;
    std::vector<std::unique_ptr<Thread>> threads;
    std::vector<void*> sharedRegions;
    uint64_t nextTid = 1;
    uint32_t nextPid = 1;
    Jit* jit = nullptr; // 惰性创建（jit.hpp）

    Process* newProcess() {
        auto p = std::make_unique<Process>();
        p->pid = nextPid++;
        p->mgr = mgr;
        Process* raw = p.get();
        std::lock_guard<std::mutex> lk(mu);
        procs.push_back(std::move(p));
        return raw;
    }
    // args 会被拷贝到新线程栈底的参数块（线程不共享数据栈）
    Thread* createThread(Process* pr, uint16_t funcIdx, const uint8_t* args, uint32_t argSize);
    Thread* spawnThread(Process* pr, uint16_t funcIdx, const uint8_t* args, uint32_t argSize, bool async);
    void launch(Thread* t, uint32_t funcIdx); // 有 JIT 就原生跑，否则解释
    void joinThread(Thread* self, uint64_t tid);
    void joinAll(Thread* self);
    // JIT 入口：编译某函数返回原生指针（失败 nullptr）；以原生方式运行模块的入口函数
    void* jitCompile(uint32_t funcIdx);
    void* jitCompileBlob(const uint8_t* bc, uint32_t size);
    Thread* runJit(uint16_t funcIdx);
    ~VM();
};

// ============================================================================
// 栈/寄存器读写 helper（宽度由 TD 决定）
// ============================================================================
template <class T>
[[gnu::always_inline]] static inline void pushT(Thread& t, T v) {
    constexpr uint8_t W = sizeof(T);
    t.ensureStack(t.stackPtr + W);
    storeRaw(t.stack + t.stackPtr, toBits(v), W);
    t.stackPtr += W;
}
template <class T>
[[gnu::always_inline]] static inline T popT(Thread& t) {
    constexpr uint8_t W = sizeof(T);
    t.stackPtr -= W;
    return fromBits<T>(loadRaw(t.stack + t.stackPtr, W));
}
static inline void pushRaw(Thread& t, uint8_t td, uint64_t v) {
    const uint8_t w = tdBytes(td);
    t.ensureStack(t.stackPtr + w);
    storeRaw(t.stack + t.stackPtr, v, w);
    t.stackPtr += w;
}
static inline uint64_t popRaw(Thread& t, uint8_t td) {
    const uint8_t w = tdBytes(td);
    t.stackPtr -= w;
    uint64_t r = loadRaw(t.stack + t.stackPtr, w);
    if (!tdFloat(td) && !tdPtr(td) && tdSigned(td) && w < 8) r = signExtend(r, w);
    return r;
}

// ============================================================================
// EXTERN_CALL / DL_REG / DL_CALL：libffi 原样透传
// ============================================================================
struct ExternFn { const ffi_cif* cif; void* fn; };
static ExternFn externFn[256] = {};

static ffi_type* ffiTypeFromName(const std::string& t) {
    if (t == "u8" || t == "i8") return &ffi_type_uint8;
    if (t == "u16" || t == "i16") return &ffi_type_uint16;
    if (t == "u32" || t == "i32") return &ffi_type_uint32;
    if (t == "u64" || t == "i64") return &ffi_type_uint64;
    if (t == "f32") return &ffi_type_float;
    if (t == "f64") return &ffi_type_double;
    if (t == "ptr") return &ffi_type_pointer;
    if (t == "void") return &ffi_type_void;
    return nullptr;
}
static int parseSigString(const char* sig, ffi_type*& rtype, std::vector<ffi_type*>& atypes) {
    std::string s(sig ? sig : "");
    const size_t lp = s.find('(');
    if (lp == std::string::npos || s.empty() || s.back() != ')') return 1;
    rtype = ffiTypeFromName(s.substr(0, lp));
    if (!rtype) return 2;
    const std::string args = s.substr(lp + 1, s.size() - lp - 2);
    if (!args.empty()) {
        size_t start = 0;
        while (true) {
            const size_t comma = args.find(',', start);
            ffi_type* ft = ffiTypeFromName(args.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            if (!ft) return 2;
            atypes.push_back(ft);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    return 0;
}
static struct { ffi_cif cif; ffi_type* atypes[32]; } g_dynReg[256];
static int32_t dlRegister(void* fn, const char* sig) {
    if (!fn || !sig) return -1;
    ffi_type* rtype = nullptr;
    std::vector<ffi_type*> atypes;
    if (parseSigString(sig, rtype, atypes) != 0 || atypes.size() > 32) return -1;
    unsigned idx = 0;
    while (idx < 256 && externFn[idx].cif != nullptr) ++idx;
    if (idx >= 256) return -1;
    auto& slot = g_dynReg[idx];
    std::copy(atypes.begin(), atypes.end(), slot.atypes);
    if (ffi_prep_cif(&slot.cif, FFI_DEFAULT_ABI, static_cast<unsigned>(atypes.size()), rtype, slot.atypes) != FFI_OK)
        return -1;
    externFn[idx] = { &slot.cif, fn };
    return static_cast<int32_t>(idx);
}

// ============================================================================
// 解释器：computed goto 两层分派
//   - 第一层：opcode → 处理器（静态跳转表，只初始化一次）
//   - 第二层：类型描述符 → 特化 C++ 类型（withIntType/withFpType，编译期展开）
// ============================================================================

// 异常展开：弹掉比处理器更深的帧，恢复寄存器/栈指针/作用域深度，返回 catch 的字节码地址。
// 没有处理器时返回 nullptr（调用方负责报错并终止线程）。
static const uint8_t* unwindToHandler(Thread& t, const char* msg) {
    if (msg) {
        std::snprintf(t.errorMsg, sizeof(t.errorMsg), "%s", msg);
    }
    if (t.handlers.empty()) return nullptr;
    Thread::Handler h = t.handlers.back();
    t.handlers.pop_back();
    while (t.frames.size() > h.frameDepth) t.frames.pop_back();
    t.stackPtr = h.stackPtr;
    t.scopeDepth = h.scopeDepth;
    t.regs[14] = h.r14;
    t.regs[15] = h.r15;
    t.fnBase = h.fnBase;
    return h.retP;
}

static void uncaughtError(Thread& t) {
    std::fprintf(stderr, "jadeight: uncaught error: %s\n", t.errorMsg[0] ? t.errorMsg : "unknown error");
    if (std::getenv("J8_CRASH_DIAG")) {
        const char* base = reinterpret_cast<const char*>(t.base);
        std::fprintf(stderr, "[uncaught] pc=%lld fnBase=%u\n",
                     (long long)(reinterpret_cast<const char*>(t.p) - base),
                     unsigned(t.fnBase));
        if (t.fnBase != 0 || t.p != t.base) {
            std::fprintf(stderr, "[uncaught] op=%u\n", unsigned(*t.p));
        }
        dumpCrashFrames();
    }
    t.state.store(2);
    t.exitCode = 3;
}

static void execute(Thread& t) {
    VM& vm = *t.vm;
    const save& mod = vm.module;
    const uint8_t* base = t.base;
    const uint8_t* p = t.p;
    uint64_t* regs = t.regs;
    static bool _crashDiagInstalled = false;
    if (!_crashDiagInstalled) { installCrashDiag(); _crashDiagInstalled = true; }
    gCurBase = base;
    gCurThread = &t;
    gCrashFrameDumper = dumpCrashFrames;

    static void* tbl[256];
    static std::atomic<bool> tblInit{false};
    if (!tblInit.load(std::memory_order_acquire)) {
        for (int i = 0; i < 256; ++i) tbl[i] = &&L_TRAP;
        tbl[OP_NOP] = &&L_NOP;           tbl[OP_HALT] = &&L_HALT;
        tbl[OP_JMP] = &&L_JMP;           tbl[OP_BRANCH] = &&L_BRANCH;
        tbl[OP_CALL] = &&L_CALL;
        tbl[OP_CALL_IND] = &&L_CALL_IND; tbl[OP_RET] = &&L_RET;
        tbl[OP_JMP_IND] = &&L_JMP_IND;
        tbl[OP_TRY_BEGIN] = &&L_TRY_BEGIN; tbl[OP_THROW] = &&L_THROW;
        tbl[OP_TRY_END] = &&L_TRY_END;
        tbl[OP_STACK_INIT] = &&L_STACK_INIT; tbl[OP_SCOPE_PUSH] = &&L_SCOPE_PUSH;
        tbl[OP_SCOPE_POP] = &&L_SCOPE_POP;   tbl[OP_STACK_MOVE] = &&L_STACK_MOVE;
        tbl[OP_STACK_ALLOC] = &&L_STACK_ALLOC;
        tbl[OP_LOAD] = &&L_LOAD;         tbl[OP_STORE] = &&L_STORE;
        tbl[OP_LEA] = &&L_LEA;           tbl[OP_NEW_HEAP] = &&L_NEW_HEAP;
        tbl[OP_DEL_HEAP] = &&L_DEL_HEAP; tbl[OP_NEW_ARRAY] = &&L_NEW_ARRAY;
        tbl[OP_FREE_ARRAY] = &&L_FREE_ARRAY; tbl[OP_MEMCPY] = &&L_MEMCPY;
        tbl[OP_GET_ADDRS] = &&L_GET_ADDRS;
        tbl[OP_MOVI] = &&L_MOVI;         tbl[OP_MOV] = &&L_MOV;
        tbl[OP_PUSH_REG] = &&L_PUSH_REG; tbl[OP_POP_REG] = &&L_POP_REG;
        tbl[OP_PUSH_IMM] = &&L_PUSH_IMM;
        tbl[OP_ADD] = &&L_ADD; tbl[OP_SUB] = &&L_SUB; tbl[OP_MUL] = &&L_MUL;
        tbl[OP_DIV] = &&L_DIV; tbl[OP_REM] = &&L_REM; tbl[OP_NEG] = &&L_NEG;
        tbl[OP_SHL] = &&L_SHL; tbl[OP_SHR] = &&L_SHR; tbl[OP_AND] = &&L_AND;
        tbl[OP_OR] = &&L_OR;   tbl[OP_XOR] = &&L_XOR; tbl[OP_NOT] = &&L_NOT;
        tbl[OP_CMP] = &&L_CMP; tbl[OP_SQRT] = &&L_SQRT; tbl[OP_LOG] = &&L_LOG;
        tbl[OP_CVT] = &&L_CVT; tbl[OP_CLOSURE_ENV_SLOT] = &&L_CLOSURE_ENV_SLOT; tbl[OP_COUT] = &&L_COUT;
        tbl[OP_GET_SYSTEM] = &&L_GET_SYSTEM; tbl[OP_EXTERN_CALL] = &&L_EXTERN_CALL;
        tbl[OP_DL_REG] = &&L_DL_REG; tbl[OP_DL_CALL] = &&L_DL_CALL;
        tbl[OP_JIT_SUBMIT] = &&L_JIT_SUBMIT;
        tbl[OP_JIT_COMPILE] = &&L_JIT_COMPILE; tbl[OP_CALL_NATIVE] = &&L_CALL_NATIVE;
        tbl[OP_ATOMIC_LOAD] = &&L_ATOMIC_LOAD; tbl[OP_ATOMIC_STORE] = &&L_ATOMIC_STORE;
        tbl[OP_ATOMIC_XCHG] = &&L_ATOMIC_XCHG; tbl[OP_ATOMIC_CAS] = &&L_ATOMIC_CAS;
        tbl[OP_ATOMIC_ADD] = &&L_ATOMIC_ADD;
        tbl[OP_FUNC_ADDR] = &&L_FUNC_ADDR;
        tbl[OP_THREAD_SPAWN] = &&L_THREAD_SPAWN; tbl[OP_THREAD_JOIN] = &&L_THREAD_JOIN;
        tbl[OP_THREAD_EXIT] = &&L_THREAD_EXIT;   tbl[OP_THREAD_SELF] = &&L_THREAD_SELF;
        tbl[OP_THREAD_YIELD] = &&L_THREAD_YIELD;
        tbl[OP_PROC_SPAWN] = &&L_PROC_SPAWN; tbl[OP_PROC_WAIT] = &&L_PROC_WAIT;
        tbl[OP_PROC_EXIT] = &&L_PROC_EXIT;   tbl[OP_PROC_SELF] = &&L_PROC_SELF;
        tbl[OP_PROC_SHARE] = &&L_PROC_SHARE;
        tblInit.store(true, std::memory_order_release);
    }

#define DISPATCH do { \
    if (__builtin_expect(gBadPc, 0)) { \
        const long long _o = (long long)(p - base); \
        const long long _n = (long long)mod.frozenBytes; \
        if (_o < 0 || _o >= _n) { \
            std::fprintf(stderr, "[bad-pc] pc=%lld code_size=%lld fnBase=%u frames=%zu\n", \
                         _o, _n, unsigned(t.fnBase), t.frames.size()); \
            for (size_t _fi = t.frames.size(); _fi > 0; --_fi) { \
                std::fprintf(stderr, "  #%zu fnBase=%u\n", _fi, t.frames[_fi - 1].fnBase); \
            } \
            t.state.store(2); t.exitCode = 1; goto L_END; \
        } \
    } \
    gCurPc = p; gCurBase = base; gCurFnBase = t.fnBase; gCurThread = &t; \
    gCurInstrPc = p; \
    gCurLdStable = reinterpret_cast<uint64_t>(&mod.sizeField) - 8; \
    if (__builtin_expect(gTraceRing || gBadPc, 0)) { \
        gRing[gRingPos & 63].pc = (uint32_t)(p - base); \
        gRing[gRingPos & 63].op = *p; \
        gRingPos++; \
    } \
    if (__builtin_expect(gTracePc, 0)) { \
        std::fprintf(stderr, "[pc] off=%lld op=%u fnBase=%u\n", \
                     (long long)(p - base), unsigned(*p), unsigned(t.fnBase)); \
    } \
    if (__builtin_expect(gJ8DebugHook != nullptr, 0)) { \
        gJ8DebugHook(t, (uint32_t)(p - base), t.fnBase, gJ8DebugUser); \
    } \
    goto *tbl[*p]; } while (0)
#define NEXT(n)  do { p += (n); DISPATCH; } while (0)
#define SCOPE_BASE (t.scopeBase())
#define SLOT(off)  (t.stack + SCOPE_BASE + (off))
// 抛出一个错误：有 catch 就跳过去，没有就报错并终止线程
#define RAISE(msg) do { \
    if (__builtin_expect(gJ8DebugExceptionHook != nullptr, 0)) { \
        gJ8DebugExceptionHook(t, (msg), (uint32_t)(gCurInstrPc - base), t.fnBase, gJ8DebugExceptionUser); \
    } \
    const uint8_t* tg_ = unwindToHandler(t, (msg)); \
    if (!tg_) { uncaughtError(t); goto L_END; } \
    p = tg_; DISPATCH; \
} while (0)

    DISPATCH;

    // ---------------- 控制流 ----------------
    L_NOP: NEXT(1);
    L_HALT: t.state.store(1); t.exitCode = 0; goto L_END;
    L_TRAP: t.state.store(2); t.exitCode = 1; goto L_END;

    L_JMP: { const uint32_t target = rdLE<uint32_t>(p + 1); p = base + t.fnBase + target; DISPATCH; }
    L_BRANCH: {
        const uint32_t target = rdLE<uint32_t>(p + 1);
        const uint8_t cond = popT<uint8_t>(t);
        p = cond ? base + t.fnBase + target : p + 5;
        DISPATCH;
    }
    L_JMP_IND: {
        const uint64_t abs = popT<uint64_t>(t);
        p = reinterpret_cast<const uint8_t*>(abs);
        t.fnBase = static_cast<uint32_t>(p - base); // 落点可能落在别的函数：重算标签基址
        DISPATCH;
    }

    // TRY_BEGIN(label)：压异常处理帧；THROW(msgOff)：抛错；TRY_END：正常结束 try
    L_TRY_BEGIN: {
        Thread::Handler h;
        h.retP = base + t.fnBase + rdLE<uint32_t>(p + 1);
        h.fnBase = t.fnBase;
        h.stackPtr = t.stackPtr;
        h.scopeDepth = t.scopeDepth;
        h.r14 = regs[14];
        h.r15 = regs[15];
        h.frameDepth = static_cast<uint32_t>(t.frames.size());
        t.handlers.push_back(h);
        NEXT(5);
    }
    L_TRY_END: {
        if (!t.handlers.empty()) t.handlers.pop_back();
        NEXT(1);
    }
    L_THROW: {
        const uint32_t msgOff = rdLE<uint32_t>(p + 1);
        const char* msg = reinterpret_cast<const char*>(base + t.fnBase + msgOff);
        RAISE(msg);
    }

    // CALL(funcIdx:u16, argBaseOff:u32, retOff:u32)：原生多函数调用
    L_CALL: {
        const uint16_t idx = rdLE<uint16_t>(p + 1);
        const uint32_t argOff = rdLE<uint32_t>(p + 3);
        const uint32_t retOff = rdLE<uint32_t>(p + 7);
        if (idx >= mod.funcCount()) goto L_TRAP;
        p += 11;
        const uint64_t sb = SCOPE_BASE;
        t.frames.push_back(Frame{p, t.stackPtr, t.scopeDepth, regs[14], regs[15],
                                  regs[9], regs[10], regs[11], regs[12], regs[13], t.fnBase});
        regs[15] = reinterpret_cast<uint64_t>(t.stack + sb + argOff); // 参数基址
        regs[14] = reinterpret_cast<uint64_t>(t.stack + sb + retOff); // 返回值地址
        // R9..R12 是全局不变量（R10=&Thread、R12=bcBase、R9=size 字段地址、R11=mgr），
        // 但它们同时是第 6..9 个实参的寄存器（R4+i 传参，最多 8 个实参 → R4..R11）。
        // 调用前的实参准备会覆盖 R10，所以必须在 CALL 时按当前线程重新建立；
        // 被调函数和返回后的调用者都依赖它们（曾致 pushStaticsBase 取到垃圾地址）。
        regs[9] = reinterpret_cast<uint64_t>(&mod.sizeField);
        regs[10] = reinterpret_cast<uint64_t>(&t);
        regs[11] = reinterpret_cast<uint64_t>(vm.mgr.get());
        regs[12] = reinterpret_cast<uint64_t>(base);
        t.fnBase = mod.fn(idx).entry;
        p = base + t.fnBase;
        DISPATCH;
    }
    L_CALL_IND: { // reg u8, argBaseOff u32, retOff u32；目标从寄存器取（不占栈）
        const uint8_t reg = static_cast<uint8_t>(p[1] & 0x0F);
        const uint32_t argOff = rdLE<uint32_t>(p + 2);
        const uint32_t retOff = rdLE<uint32_t>(p + 6);
        const uint64_t target = regs[reg];
        p += 10;
        // 委托为 null 时调用：C# 会抛 NullReferenceException，J8 里没有异常机制，
        // 直接跳到 0 会让 PC 变成垃圾值（取指越界）。这里改为安全返回：
        // 返回值区清零后按普通返回处理。
        if (target == 0) {
            // 返回值区：只有确实有返回槽时才清零（retOff=0 可能是无返回值）。
            if (retOff != 0) {
                std::memset(t.stack + SCOPE_BASE + retOff, 0, 8);
            }
            if (gBadPc) {
                std::fprintf(stderr, "[null-delegate] pc=%lld fnBase=%u reg=%u retOff=%u\n",
                             (long long)(p - base), unsigned(t.fnBase), unsigned(reg), unsigned(retOff));
            }
            // p 已前移 10 字节（指令长度），这里直接 dispatch，不能再 NEXT(10)。
            DISPATCH;
        }
        const uint64_t sb = SCOPE_BASE;
        t.frames.push_back(Frame{p, t.stackPtr, t.scopeDepth, regs[14], regs[15],
                                  regs[9], regs[10], regs[11], regs[12], regs[13], t.fnBase});
        regs[15] = reinterpret_cast<uint64_t>(t.stack + sb + argOff);
        regs[14] = reinterpret_cast<uint64_t>(t.stack + sb + retOff);
        regs[9] = reinterpret_cast<uint64_t>(&mod.sizeField);
        regs[10] = reinterpret_cast<uint64_t>(&t);
        regs[11] = reinterpret_cast<uint64_t>(vm.mgr.get());
        regs[12] = reinterpret_cast<uint64_t>(base);
        p = reinterpret_cast<const uint8_t*>(target);
        t.fnBase = static_cast<uint32_t>(p - base); // 间接目标：按落点重算函数基址
        DISPATCH;
    }
    L_RET: {
        // 帧数降到 frameFloor（本函数入口深度）＝ 本函数返回
        if (t.frames.size() <= t.frameFloor) { t.state.store(1); t.exitCode = 0; goto L_END; }
        const Frame f = t.frames.back();
        t.frames.pop_back();
        while (!t.handlers.empty() && t.handlers.back().frameDepth > t.frames.size()) t.handlers.pop_back();
        p = f.retP;
        t.stackPtr = f.stackPtr;
        t.scopeDepth = f.scopeDepth;
        t.fnBase = f.fnBase;
        regs[14] = f.r14;
        regs[15] = f.r15;
        // 不变量按当前线程重算（调用前实参准备可能覆盖过 R9..R11）
        regs[9] = reinterpret_cast<uint64_t>(&mod.sizeField);
        regs[10] = reinterpret_cast<uint64_t>(&t);
        regs[11] = reinterpret_cast<uint64_t>(vm.mgr.get());
        regs[12] = reinterpret_cast<uint64_t>(base);
        regs[13] = f.r13;
        DISPATCH;
    }

    // ---------------- 栈 / 作用域 ----------------
    // STACK_INIT(size, scopeSize)：确保容量；帧基址 = 调用时的 stackPtr；stackPtr 不前移
    L_STACK_INIT: {
        const uint32_t size = rdLE<uint32_t>(p + 1);
        const uint32_t scopeSize = rdLE<uint32_t>(p + 5);
        const uint64_t fb = t.frames.back().stackPtr;
        t.ensureStack(fb + size);
        t.stackPtr = fb;
        t.ensureScope(t.scopeDepth + scopeSize + 1);
        t.scope[t.scopeDepth] = fb;
        t.scopeDepth++;
        NEXT(9);
    }
    L_SCOPE_PUSH: {
        t.ensureScope(t.scopeDepth + 1);
        t.scope[t.scopeDepth] = t.stackPtr;
        t.scopeDepth++;
        NEXT(1);
    }
    L_SCOPE_POP: {
        // SCOPE_PUSH 把当时的 sp 写在 scope[depth]，depth++；所以弹出时必须**先读再减**，
        // 读到的才是被弹掉那一层记录的 sp。先减再读会退到外层作用域的基址（差一位 bug）。
        if (t.scopeDepth > 0) {
            t.stackPtr = SCOPE_BASE;   // = scope[depth-1]，即本层 push 时记下的 sp
            t.scopeDepth--;
        }
        NEXT(1);
    }
    L_STACK_MOVE: { t.stackPtr -= rdLE<uint32_t>(p + 1); NEXT(5); }
    L_STACK_ALLOC: {
        const uint64_t n = rdLE<uint64_t>(p + 1);
        t.ensureStack(t.stackPtr + n);
        t.stackPtr += n;
        NEXT(9);
    }

    // ---------------- 内存 ----------------
    L_LOAD: { // td, reg, mode, off u32
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        const uint8_t mode = p[3];
        const uint32_t off = rdLE<uint32_t>(p + 4);
        gCurLoadOff = off;
        if (!tdValid(td)) goto L_TRAP;
        const uint8_t* addr = (mode == 0) ? SLOT(off)
                                          : reinterpret_cast<const uint8_t*>(loadRaw(SLOT(off), 8));
        if ((uintptr_t)addr < 0x10000) {
            std::fprintf(stderr, "[bad-load] pc=%lld fnBase=%u td=%d reg=%d mode=%d off=%u addr=%p\n",
                         (long long)(p - base), unsigned(t.fnBase), int(td), int(r), int(mode), unsigned(off),
                         (const void*)addr);
            if (gTraceRing) {
                std::fprintf(stderr, "[ring] last %u instrs (pc/op):\n", gRingPos < 64 ? gRingPos : 64u);
                uint32_t start = gRingPos > 64 ? gRingPos - 64 : 0;
                for (uint32_t ri = start; ri < gRingPos; ++ri) {
                    std::fprintf(stderr, "  %u:%u", gRing[ri & 63].pc, unsigned(gRing[ri & 63].op));
                }
                std::fprintf(stderr, "\n");
            }
            std::fprintf(stderr, "[frames] depth=%zu\n", t.frames.size());
            for (size_t fi = t.frames.size(); fi > 0; --fi) {
                std::fprintf(stderr, "  #%zu fnBase=%u\n", fi, t.frames[fi - 1].fnBase);
            }
            if (std::getenv("J8_BAD_DIAG")) {
                const uint64_t* a = reinterpret_cast<const uint64_t*>(regs[15]);
                std::fprintf(stderr, "  [args] r15=%p scopeBase=%llu stackPtr=%llu closureEnv=%p\n",
                             (const void*)regs[15], (unsigned long long)SCOPE_BASE,
                             (unsigned long long)t.stackPtr, (void*)t.closureEnv);
                if (a) {
                    std::fprintf(stderr, "  [args] q0=%p q1=%p q2=%p q3=%p q4=%p\n",
                                 (void*)a[0], (void*)a[1], (void*)a[2], (void*)a[3], (void*)a[4]);
                }
            }
            goto L_TRAP;
        }
        uint64_t raw = loadRaw(addr, tdBytes(td));
        if (!tdFloat(td) && !tdPtr(td) && tdSigned(td) && tdBytes(td) < 8) raw = signExtend(raw, tdBytes(td));
        regs[r] = raw;
        NEXT(8);
    }
    L_STORE: { // td, reg, mode, off u32
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        const uint8_t mode = p[3];
        const uint32_t off = rdLE<uint32_t>(p + 4);
        if (!tdValid(td)) goto L_TRAP;
        uint8_t* addr = (mode == 0) ? SLOT(off)
                                    : reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        if ((uintptr_t)addr < 0x10000) {
            std::fprintf(stderr, "[bad-store] pc=%lld fnBase=%u td=%d reg=%d mode=%d off=%u addr=%p stack=%p scopeBase=%llu stackPtr=%llu\n",
                         (long long)(p - base), unsigned(t.fnBase), int(td), int(r), int(mode), unsigned(off),
                         (void*)addr, (void*)t.stack, (unsigned long long)t.scopeBase(), (unsigned long long)t.stackPtr);
            std::fprintf(stderr, "  regs[10]=%p (&Thread should be) regs[12]=%p\n",
                         (void*)regs[10], (void*)regs[12]);
            if (gTraceRing) {
                std::fprintf(stderr, "[ring] last instrs (pc/op):");
                uint32_t start = gRingPos > 64 ? gRingPos - 64 : 0;
                for (uint32_t ri = start; ri < gRingPos; ++ri) {
                    std::fprintf(stderr, " %u:%u", gRing[ri & 63].pc, unsigned(gRing[ri & 63].op));
                }
                std::fprintf(stderr, "\n");
            }
            goto L_TRAP;
        }
        storeRaw(addr, regs[r], tdBytes(td));
        NEXT(8);
    }
    L_LEA: { // mode, off u32 → 压地址
        const uint8_t mode = p[1];
        const uint32_t off = rdLE<uint32_t>(p + 2);
        const uint64_t v = (mode == 0) ? reinterpret_cast<uint64_t>(SLOT(off))
                                       : loadRaw(SLOT(off), 8);
        pushT<uint64_t>(t, v);
        NEXT(6);
    }
    L_NEW_HEAP: { // off u32, size u64
        const uint32_t off = rdLE<uint32_t>(p + 1);
        const uint64_t size = rdLE<uint64_t>(p + 5);
        storeRaw(SLOT(off), reinterpret_cast<uint64_t>(new uint8_t[size ? size : 1]), 8);
        NEXT(13);
    }
    L_DEL_HEAP: {
        const uint32_t off = rdLE<uint32_t>(p + 1);
        delete[] reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        NEXT(5);
    }
    L_NEW_ARRAY: {
        const uint64_t size = rdLE<uint64_t>(p + 1);
        {
            static uint64_t s_wstart = 0, s_wbytes = 0; static int s_wlogs = 0;
            uint64_t s_now = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            if (s_now - s_wstart > 2000) { s_wstart = s_now; s_wbytes = 0; s_wlogs = 0; }
            s_wbytes += size;
            if (s_wbytes > 150000000ULL && s_wlogs < 4) {
                s_wlogs++;
                fprintf(stderr, "[alloc-rate] window=%llu MB fnBase=%u instr_off=%lld arr_size=%llu\n",
                        (unsigned long long)(s_wbytes/1048576ULL), (unsigned)t.fnBase,
                        (long long)((p - base)), (unsigned long long)size);
                fflush(stderr);
            }
        }
        const uint32_t off = rdLE<uint32_t>(p + 9);
        storeRaw(SLOT(off), reinterpret_cast<uint64_t>(new uint8_t[size ? size : 1]), 8);
        NEXT(13);
    }
    L_FREE_ARRAY: {
        const uint32_t off = rdLE<uint32_t>(p + 1);
        delete[] reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        NEXT(5);
    }
    L_MEMCPY: { // dstMode u8, dstOff u64, srcMode u8, srcOff u64, size u64
        const uint8_t dm = p[1];
        const uint64_t dOff = rdLE<uint64_t>(p + 2);
        const uint8_t sm = p[10];
        const uint64_t sOff = rdLE<uint64_t>(p + 11);
        const uint64_t n = rdLE<uint64_t>(p + 19);
        uint8_t* dst = (dm == 0) ? SLOT(dOff) : reinterpret_cast<uint8_t*>(loadRaw(SLOT(dOff), 8));
        const uint8_t* src = (sm == 0) ? SLOT(sOff) : reinterpret_cast<const uint8_t*>(loadRaw(SLOT(sOff), 8));
        // 结构体返回值可能指向被调函数已弹出的栈帧：地址落在当前 stackPtr 之上
        // （栈向下增长，已弹出区域 = [stack+stackPtr, stack+stackSize)）。这种拷贝
        // 拿到的是失效帧的内容，必须显式报出来，否则后面表现为随机垃圾指针。
        if (gBadPc && n >= 8 && t.stack && (const uint8_t*)src >= t.stack + t.stackPtr
                && (const uint8_t*)src < t.stack + t.stackSize) {
            std::fprintf(stderr, "[stale-stack-copy] pc=%lld fnBase=%u src=+%llu n=%llu\n",
                         (long long)(p - base), unsigned(t.fnBase),
                         (unsigned long long)((const uint8_t*)src - t.stack),
                         (unsigned long long)n);
            // J8_STACK_DIAG=1：每个 pc 第一次出现时打印调用栈，便于定位热点调用者
            static bool stackDiag = std::getenv("J8_STACK_DIAG") != nullptr;
            static std::set<std::string> seenStack;
            if (stackDiag) {
                std::string _key = std::to_string((long long)(p - base));
                for (const auto& _f : t.frames) { _key += ":"; _key += std::to_string(unsigned(_f.fnBase)); }
                if (seenStack.insert(_key).second) {
                    std::fprintf(stderr, "  [stack] frames=%zu:", t.frames.size());
                    for (size_t _fi = t.frames.size(); _fi > 0; --_fi) {
                        std::fprintf(stderr, " %u", unsigned(t.frames[_fi - 1].fnBase));
                    }
                    std::fprintf(stderr, "\n");
                }
            }
        }
        if ((uintptr_t)dst < 0x10000 || (uintptr_t)src < 0x10000) {
            std::fprintf(stderr, "[bad-memcpy] pc=%lld fnBase=%u dst=%p src=%p n=%llu\n",
                         (long long)(p - base), unsigned(t.fnBase), (void*)dst, (const void*)src,
                         (unsigned long long)n);
            goto L_TRAP;
        }
        std::memcpy(dst, src, static_cast<size_t>(n));
        NEXT(27);
    }
    L_GET_ADDRS: {
        pushT<uint64_t>(t, reinterpret_cast<uint64_t>(base));
        pushT<uint64_t>(t, reinterpret_cast<uint64_t>(&mod.sizeField));
        pushT<uint64_t>(t, reinterpret_cast<uint64_t>(&t));
        pushT<uint64_t>(t, reinterpret_cast<uint64_t>(vm.mgr.get()));
        NEXT(1);
    }

    // ---------------- 移动 / 立即数 ----------------
    L_MOVI: { // td, reg, imm(width)
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        if (!tdValid(td)) goto L_TRAP;
        const uint8_t w = tdBytes(td);
        uint64_t v = loadRaw(p + 3, w);
        if (!tdFloat(td) && !tdPtr(td) && tdSigned(td) && w < 8) v = signExtend(v, w);
        regs[r] = v;
        NEXT(3 + w);
    }
    L_MOV: { regs[p[1] & 0x0F] = regs[p[2] & 0x0F]; NEXT(3); }
    L_PUSH_REG: {
        const uint8_t td = p[1];
        if (!tdValid(td)) goto L_TRAP;
        pushRaw(t, td, regs[p[2] & 0x0F]);
        NEXT(3);
    }
    L_POP_REG: {
        const uint8_t td = p[1];
        if (!tdValid(td)) goto L_TRAP;
        regs[p[2] & 0x0F] = popRaw(t, td);
        NEXT(3);
    }
    L_PUSH_IMM: {
        const uint8_t td = p[1];
        if (!tdValid(td)) goto L_TRAP;
        const uint8_t w = tdBytes(td);
        uint64_t v = loadRaw(p + 2, w);
        if (!tdFloat(td) && !tdPtr(td) && tdSigned(td) && w < 8) v = signExtend(v, w);
        pushRaw(t, td, v);
        NEXT(2 + w);
    }

    // ---------------- 算术（合并：同一条 opcode，td 决定宽度/符号/浮点） ----------------
    L_ADD: {
        const uint8_t td = p[1];
        p += 2;
        bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(static_cast<U>(a) + static_cast<U>(b)));
        });
        if (!ok) ok = withFpType(td, [&]<typename T>() { T b = popT<T>(t), a = popT<T>(t); pushT<T>(t, static_cast<T>(a + b)); });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_SUB: {
        const uint8_t td = p[1];
        p += 2;
        bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(static_cast<U>(a) - static_cast<U>(b)));
        });
        if (!ok) ok = withFpType(td, [&]<typename T>() { T b = popT<T>(t), a = popT<T>(t); pushT<T>(t, static_cast<T>(a - b)); });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_MUL: {
        const uint8_t td = p[1];
        p += 2;
        bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(static_cast<U>(a) * static_cast<U>(b)));
        });
        if (!ok) ok = withFpType(td, [&]<typename T>() { T b = popT<T>(t), a = popT<T>(t); pushT<T>(t, static_cast<T>(a * b)); });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_DIV: { // td.sign 在这里真正生效：int8_t 走有符号除法，uint8_t 走无符号
        const uint8_t td = p[1];
        p += 2;
        bool divZero = false;
        bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t), r = 0;
            if (b == 0) { divZero = true; return; }
            if constexpr (std::is_signed_v<T>) {
                if (a == std::numeric_limits<T>::min() && b == static_cast<T>(-1)) r = a;
                else r = static_cast<T>(a / b);
            } else r = static_cast<T>(a / b);
            pushT<T>(t, r);
        });
        if (divZero) RAISE("integer division by zero");
        if (!ok) ok = withFpType(td, [&]<typename T>() { T b = popT<T>(t), a = popT<T>(t); pushT<T>(t, static_cast<T>(a / b)); });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_REM: {
        const uint8_t td = p[1];
        p += 2;
        bool divZero = false;
        bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t), r = 0;
            if (b == 0) { divZero = true; return; }
            if constexpr (std::is_signed_v<T>) {
                if (a == std::numeric_limits<T>::min() && b == static_cast<T>(-1)) r = 0;
                else r = static_cast<T>(a % b);
            } else r = static_cast<T>(a % b);
            pushT<T>(t, r);
        });
        if (divZero) RAISE("integer remainder by zero");
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_NEG: {
        const uint8_t td = p[1];
        p += 2;
        bool ok = withIntType(td, [&]<typename T>() {
            T a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(static_cast<U>(0) - static_cast<U>(a)));
        });
        if (!ok) ok = withFpType(td, [&]<typename T>() { pushT<T>(t, -popT<T>(t)); });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }

    // ---------------- 位运算 ----------------
    L_SHL: { // 补码下 sign 无影响 → 合并
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            const unsigned sh = static_cast<unsigned>(static_cast<U>(b)) & (8 * sizeof(T) - 1);
            pushT<T>(t, static_cast<T>(static_cast<U>(a) << sh));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_SHR: { // td.sign 生效：有符号 → 算术右移，无符号 → 逻辑右移
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            const unsigned sh = static_cast<unsigned>(static_cast<U>(b)) & (8 * sizeof(T) - 1);
            if constexpr (std::is_signed_v<T>) pushT<T>(t, static_cast<T>(a >> sh));
            else pushT<T>(t, static_cast<T>(static_cast<U>(a) >> sh));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_AND: {
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(static_cast<U>(a) & static_cast<U>(b)));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_OR: {
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(static_cast<U>(a) | static_cast<U>(b)));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_XOR: {
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withIntType(td, [&]<typename T>() {
            T b = popT<T>(t), a = popT<T>(t);
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(static_cast<U>(a) ^ static_cast<U>(b)));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_NOT: {
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withIntType(td, [&]<typename T>() {
            using U = std::make_unsigned_t<T>;
            pushT<T>(t, static_cast<T>(~static_cast<U>(popT<T>(t))));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }

    // ---------------- 比较 / 数学 ----------------
    L_CMP: { // sub, td → 压 u8；一次编码覆盖 6 种比较 × 全部类型
        const uint8_t sub = p[1];
        const uint8_t td = p[2];
        p += 3;
        auto test = [&](auto a, auto b) -> bool {
            switch (sub) {
                case CMP_LT: return a < b;
                case CMP_LE: return a <= b;
                case CMP_EQ: return a == b;
                case CMP_NE: return a != b;
                case CMP_GT: return a > b;
                case CMP_GE: return a >= b;
                default: return false;
            }
        };
        bool ok = withIntType(td, [&]<typename T>() { T b = popT<T>(t), a = popT<T>(t); pushT<uint8_t>(t, test(a, b) ? 1 : 0); });
        if (!ok) ok = withFpType(td, [&]<typename T>() { T b = popT<T>(t), a = popT<T>(t); pushT<uint8_t>(t, test(a, b) ? 1 : 0); });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_SQRT: {
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withNumType(td, [&]<typename T>() {
            const double v = static_cast<double>(popT<T>(t));
            pushT<double>(t, std::sqrt(v));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_LOG: {
        const uint8_t td = p[1];
        p += 2;
        const bool ok = withNumType(td, [&]<typename T>() {
            const double v = static_cast<double>(popT<T>(t));
            pushT<double>(t, std::log(v));
        });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }

    // ---------------- 转换（src/dst 两个 td，符号只在这里真正需要） ----------------
    L_CLOSURE_ENV_SLOT: {
        const uint32_t off = rdLE<uint32_t>(p + 1);
        // SLOT(off) 中存放的是 &env（指向句柄 env 字段的地址），故解引用两次取到真正的 env 指针
        t.closureEnv = loadRaw(reinterpret_cast<const uint8_t*>(loadRaw(SLOT(off), 8)), 8);
        NEXT(5);
    }
    L_CVT: {
        const uint8_t src = p[1], dst = p[2];
        p += 3;
        long double v = 0;
        if (tdFloat(src)) {
            v = (src == TD_F32) ? static_cast<long double>(popT<float>(t)) : static_cast<long double>(popT<double>(t));
        } else {
            const uint8_t w = tdBytes(src);
            t.stackPtr -= w;
            uint64_t raw = loadRaw(t.stack + t.stackPtr, w);
            if (tdSigned(src) && w < 8) raw = signExtend(raw, w);
            v = tdSigned(src) ? static_cast<long double>(static_cast<int64_t>(raw)) : static_cast<long double>(raw);
        }
        if (tdFloat(dst)) {
            if (dst == TD_F32) pushT<float>(t, static_cast<float>(v));
            else pushT<double>(t, static_cast<double>(v));
        } else {
            const uint8_t w = tdBytes(dst);
            t.ensureStack(t.stackPtr + w);
            storeRaw(t.stack + t.stackPtr, static_cast<uint64_t>(static_cast<int64_t>(v)), w);
            t.stackPtr += w;
        }
        DISPATCH;
    }

    // ---------------- IO / 系统 / FFI ----------------
    L_COUT: {
        const uint8_t td = p[1];
        p += 2;
        bool ok = withIntType(td, [&]<typename T>() {
            T v = popT<T>(t);
            // COUT 只输出值本身；print 的换行由编译器在 print 之后补一条 COUT u8 '\n'
            if constexpr (sizeof(T) == 1) std::cout << static_cast<char>(v);
            else if constexpr (std::is_signed_v<T>) std::cout << static_cast<long long>(v);
            else std::cout << static_cast<unsigned long long>(v);
        });
        if (!ok) ok = withFpType(td, [&]<typename T>() { std::cout << static_cast<double>(popT<T>(t)); });
        if (!ok) goto L_TRAP;
        DISPATCH;
    }
    L_GET_SYSTEM: {
        uint64_t info = 0;
#if defined(_WIN32)
        info = 2;
#elif defined(__APPLE__)
        info = 3;
#elif defined(__linux__)
        info = 1;
#elif defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
        info = 4;
#else
        info = 5;
#endif
#if defined(__x86_64__) || defined(_M_X64)
        info |= (1ULL << 16);
#elif defined(__aarch64__) || defined(_M_ARM64)
        info |= (2ULL << 16);
#elif defined(__riscv)
        info |= (3ULL << 16);
#else
        info |= (4ULL << 16);
#endif
        pushT<uint64_t>(t, info);
        NEXT(1);
    }
    L_EXTERN_CALL: { // idx u8, argBase u32, retOff u32
        const uint8_t idx = p[1];
        const uint32_t argOff = rdLE<uint32_t>(p + 2);
        const uint32_t retOff = rdLE<uint32_t>(p + 6);
        // 库没解析出来时**抛异常**（可被 try/catch 捕获），而不是直接 trap
        if (externFn[idx].cif == nullptr || externFn[idx].fn == nullptr) {
            char mbuf[192];
            std::snprintf(mbuf, sizeof mbuf, "外部函数 #%u 不可用：%s", unsigned(idx),
                          externFn[idx].cif ? "所需库未能解析（本平台无匹配构建，下载也失败）"
                                            : "宿主没有注册它的签名");
            RAISE(mbuf);
        }
        const ffi_cif* cif = externFn[idx].cif;
        /* extern 帧窗口（[ret][args...]）若超出当前作用域帧容量，说明 j8c 的
           argsOff/baseOff 计算错了（>8 实参路径曾把 baseOff 当 argOff 传），
           直接 trap 而不是让 libffi 解引用野指针造成 native SIGSEGV。 */
        const uint64_t frameEnd = t.stackPtr;
        const uint64_t winEnd = SCOPE_BASE + std::max(argOff, retOff) + 8;
        if (winEnd > frameEnd + 64) {
            std::fprintf(stderr, "[bad-extern-frame] idx=%u argOff=%u retOff=%u scopeBase=%llu stackPtr=%llu\n",
                         unsigned(idx), argOff, retOff, (unsigned long long)SCOPE_BASE,
                         (unsigned long long)t.stackPtr);
            goto L_TRAP;
        }
        if (std::getenv("J8_EXTERN_DIAG")) {
            std::fprintf(stderr, "[extern] idx=%u nargs=%u argOff=%u retOff=%u pc=%lld fnBase=%u\n",
                         unsigned(idx), unsigned(cif->nargs), argOff, retOff,
                         (long long)(p - base), unsigned(t.fnBase));
            for (unsigned i = 0; i < cif->nargs && i < 64; ++i) {
                std::fprintf(stderr, "  arg%u size=%u val=%p\n", i, unsigned(cif->arg_types[i]->size),
                             (void*)loadRaw(SLOT(argOff) + (i ? 0 : 0), 8));
            }
        }
        void* avalue[64];
        uint8_t* ap = SLOT(argOff);
        for (unsigned i = 0; i < cif->nargs && i < 64; ++i) { avalue[i] = ap; ap += cif->arg_types[i]->size; }
        ffi_call(const_cast<ffi_cif*>(cif), reinterpret_cast<void (*)(void)>(externFn[idx].fn), SLOT(retOff), avalue);
        NEXT(10);
    }
    L_DL_REG: { // fnOff u32, sigOff u32, outOff u32
        const uint32_t fnOff = rdLE<uint32_t>(p + 1);
        const uint32_t sigOff = rdLE<uint32_t>(p + 5);
        const uint32_t outOff = rdLE<uint32_t>(p + 9);
        void* fn = reinterpret_cast<void*>(loadRaw(SLOT(fnOff), 8));
        const int32_t idx = dlRegister(fn, reinterpret_cast<const char*>(SLOT(sigOff)));
        storeRaw(SLOT(outOff), static_cast<uint64_t>(static_cast<int64_t>(idx)), 8);
        NEXT(13);
    }
    L_DL_CALL: { // idxOff u32, argBase u32, retOff u32
        const uint32_t idxOff = rdLE<uint32_t>(p + 1);
        const uint32_t argOff = rdLE<uint32_t>(p + 5);
        const uint32_t retOff = rdLE<uint32_t>(p + 9);
        const uint8_t idx = static_cast<uint8_t>(loadRaw(SLOT(idxOff), 8) & 0xFF);
        if (externFn[idx].cif == nullptr || externFn[idx].fn == nullptr) {
            char mbuf[192];
            std::snprintf(mbuf, sizeof mbuf, "动态注册函数 #%u 不可用（未注册或库未解析）", unsigned(idx));
            RAISE(mbuf);
        }
        const ffi_cif* cif = externFn[idx].cif;
        void* avalue[64];
        uint8_t* ap = SLOT(argOff);
        for (unsigned i = 0; i < cif->nargs && i < 64; ++i) { avalue[i] = ap; ap += cif->arg_types[i]->size; }
        ffi_call(const_cast<ffi_cif*>(cif), reinterpret_cast<void (*)(void)>(externFn[idx].fn), SLOT(retOff), avalue);
        NEXT(13);
    }
    L_JIT_SUBMIT: { // u16 funcIdx, u32 outOff —— 编译该函数，原生指针写入栈槽
        const uint16_t idx = rdLE<uint16_t>(p + 1);
        const uint32_t outOff = rdLE<uint32_t>(p + 3);
        storeRaw(SLOT(outOff), reinterpret_cast<uint64_t>(vm.jitCompile(idx)), 8);
        NEXT(7);
    }
    L_JIT_COMPILE: { // u32 ptrOff, u32 lenOff, u32 outOff —— 编译"任意一串字节码"
        const uint32_t ptrOff = rdLE<uint32_t>(p + 1);
        const uint32_t lenOff = rdLE<uint32_t>(p + 5);
        const uint32_t outOff = rdLE<uint32_t>(p + 9);
        const uint8_t* bc = reinterpret_cast<const uint8_t*>(loadRaw(SLOT(ptrOff), 8));
        const uint64_t len = loadRaw(SLOT(lenOff), 8);
        storeRaw(SLOT(outOff), reinterpret_cast<uint64_t>(vm.jitCompileBlob(bc, static_cast<uint32_t>(len))), 8);
        NEXT(13);
    }
    L_CALL_NATIVE: { // reg u8, u32 argBaseOff, u32 retOff —— 调寄存器里的原生入口
        const uint8_t reg = static_cast<uint8_t>(p[1] & 0x0F);
        const uint32_t argOff = rdLE<uint32_t>(p + 2);
        const uint32_t retOff = rdLE<uint32_t>(p + 6);
        const uint64_t target = regs[reg];
        if (!target) goto L_TRAP;
        p += 10;
        const uint64_t sb = SCOPE_BASE;
        t.frames.push_back(Frame{p, t.stackPtr, t.scopeDepth, regs[14], regs[15],
                                  regs[9], regs[10], regs[11], regs[12], regs[13], t.fnBase});
        regs[15] = reinterpret_cast<uint64_t>(t.stack + sb + argOff);
        regs[14] = reinterpret_cast<uint64_t>(t.stack + sb + retOff);
        using NativeFn = void (*)(Thread*);
        reinterpret_cast<NativeFn>(target)(&t);   // 原生入口由 CALL_NATIVE 的帧语义保护
        const Frame fr = t.frames.back();
        t.frames.pop_back();
        t.stackPtr = fr.stackPtr;
        t.scopeDepth = fr.scopeDepth;
        regs[14] = fr.r14; regs[15] = fr.r15; t.fnBase = fr.fnBase;
        DISPATCH;
    }

    // ---------------- 原子（td 必须是 4/8 字节整数） ----------------
    L_ATOMIC_LOAD: {
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        const uint8_t mode = p[3];
        const uint32_t off = rdLE<uint32_t>(p + 4);
        uint8_t* addr = (mode == 0) ? SLOT(off) : reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        if (tdBytes(td) == 4) regs[r] = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).load();
        else if (tdBytes(td) == 8) regs[r] = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).load();
        else goto L_TRAP;
        NEXT(8);
    }
    L_ATOMIC_STORE: {
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        const uint8_t mode = p[3];
        const uint32_t off = rdLE<uint32_t>(p + 4);
        uint8_t* addr = (mode == 0) ? SLOT(off) : reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        if (tdBytes(td) == 4) std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).store(static_cast<uint32_t>(regs[r]));
        else if (tdBytes(td) == 8) std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).store(regs[r]);
        else goto L_TRAP;
        NEXT(8);
    }
    L_ATOMIC_XCHG: {
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        const uint8_t mode = p[3];
        const uint32_t off = rdLE<uint32_t>(p + 4);
        uint8_t* addr = (mode == 0) ? SLOT(off) : reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        if (tdBytes(td) == 4) regs[r] = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).exchange(static_cast<uint32_t>(regs[r]));
        else if (tdBytes(td) == 8) regs[r] = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).exchange(regs[r]);
        else goto L_TRAP;
        NEXT(8);
    }
    L_ATOMIC_CAS: {
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        const uint8_t mode = p[3];
        const uint32_t off = rdLE<uint32_t>(p + 4);
        uint8_t* addr = (mode == 0) ? SLOT(off) : reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        const uint64_t expected = popT<uint64_t>(t);
        bool okFlag = false;
        if (tdBytes(td) == 4) {
            uint32_t exp32 = static_cast<uint32_t>(expected);
            okFlag = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr))
                         .compare_exchange_strong(exp32, static_cast<uint32_t>(regs[r]));
            regs[r] = exp32;
        } else if (tdBytes(td) == 8) {
            uint64_t exp64 = expected;
            okFlag = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr))
                         .compare_exchange_strong(exp64, regs[r]);
            regs[r] = exp64;
        } else goto L_TRAP;
        pushT<uint8_t>(t, okFlag ? 1 : 0);
        NEXT(8);
    }
    L_ATOMIC_ADD: {
        const uint8_t td = p[1];
        const uint8_t r = p[2] & 0x0F;
        const uint8_t mode = p[3];
        const uint32_t off = rdLE<uint32_t>(p + 4);
        uint8_t* addr = (mode == 0) ? SLOT(off) : reinterpret_cast<uint8_t*>(loadRaw(SLOT(off), 8));
        if (tdBytes(td) == 4) regs[r] = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).fetch_add(static_cast<uint32_t>(regs[r]));
        else if (tdBytes(td) == 8) regs[r] = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).fetch_add(regs[r]);
        else goto L_TRAP;
        NEXT(8);
    }

    // ---------------- 函数 ----------------
    L_FUNC_ADDR: { // u16 funcIdx → 压入口绝对地址
        const uint16_t idx = rdLE<uint16_t>(p + 1);
        if (idx >= mod.funcCount()) goto L_TRAP;
        pushT<uint64_t>(t, reinterpret_cast<uint64_t>(base + mod.fn(idx).entry));
        NEXT(3);
    }

    // ---------------- 线程（进程内 std::thread，共享进程内存） ----------------
    L_THREAD_SPAWN: { // u16 funcIdx, u32 argOff, u32 tidOutOff
        const uint16_t idx = rdLE<uint16_t>(p + 1);
        const uint32_t argOff = rdLE<uint32_t>(p + 3);
        const uint32_t tidOutOff = rdLE<uint32_t>(p + 7);
        if (idx >= mod.funcCount()) goto L_TRAP;
        const auto& f = mod.fn(idx);
        const uint8_t* args = f.argSize ? SLOT(argOff) : nullptr;
        Thread* nt = vm.spawnThread(t.proc, idx, args, f.argSize, true);
        storeRaw(SLOT(tidOutOff), nt->tid, 8);
        NEXT(11);
    }
    L_THREAD_JOIN: {
        const uint32_t tidOff = rdLE<uint32_t>(p + 1);
        const uint64_t tid = loadRaw(SLOT(tidOff), 8);
        vm.joinThread(&t, tid);
        NEXT(5);
    }
    L_THREAD_EXIT: t.state.store(1); t.exitCode = 0; goto L_END;
    L_THREAD_SELF: { const uint32_t outOff = rdLE<uint32_t>(p + 1); storeRaw(SLOT(outOff), t.tid, 8); NEXT(5); }
    L_THREAD_YIELD: std::this_thread::yield(); NEXT(1);

    // ---------------- 进程（fork，真隔离） ----------------
    L_PROC_SPAWN: { // u16 funcIdx, u32 argOff → 压 pid
        const uint16_t idx = rdLE<uint16_t>(p + 1);
        const uint32_t argOff = rdLE<uint32_t>(p + 3);
        if (idx >= mod.funcCount()) goto L_TRAP;
        const auto& f = mod.fn(idx);
        std::vector<uint8_t> argCopy;
        if (f.argSize) { const uint8_t* a = SLOT(argOff); argCopy.assign(a, a + f.argSize); }
        const pid_t pid = fork();
        if (pid == 0) {
            Thread* ct = vm.spawnThread(t.proc, idx, argCopy.empty() ? nullptr : argCopy.data(),
                                        static_cast<uint32_t>(argCopy.size()), false);
            std::_Exit(ct->exitCode & 0xFF);
        }
        pushT<int64_t>(t, pid);
        NEXT(7);
    }
    L_PROC_WAIT: { // u32 pidOff, u32 statusOff
        const uint32_t pidOff = rdLE<uint32_t>(p + 1);
        const uint32_t statusOff = rdLE<uint32_t>(p + 5);
        const pid_t pid = static_cast<pid_t>(loadRaw(SLOT(pidOff), 8));
        int status = 0;
        waitpid(pid, &status, 0);
        const uint64_t code = WIFEXITED(status) ? static_cast<uint64_t>(WEXITSTATUS(status)) : 0xDEADu;
        storeRaw(SLOT(statusOff), code, 8);
        NEXT(9);
    }
    L_PROC_EXIT: { const uint64_t code = popT<uint64_t>(t); std::_Exit(static_cast<int>(code & 0xFF)); }
    L_PROC_SELF: { const uint32_t outOff = rdLE<uint32_t>(p + 1); storeRaw(SLOT(outOff), static_cast<uint64_t>(getpid()), 8); NEXT(5); }
    L_PROC_SHARE: { // u64 size, u32 outOff
        const uint64_t size = rdLE<uint64_t>(p + 1);
        const uint32_t outOff = rdLE<uint32_t>(p + 9);
        void* m = mmap(nullptr, size ? size : 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) goto L_TRAP;
        vm.sharedRegions.push_back(m);
        storeRaw(SLOT(outOff), reinterpret_cast<uint64_t>(m), 8);
        NEXT(13);
    }

L_END:
    t.p = p;
#undef DISPATCH
#undef NEXT
#undef SCOPE_BASE
#undef SLOT
}

// ============================================================================
// VM 线程/进程管理
// ============================================================================
Thread* VM::createThread(Process* pr, uint16_t funcIdx, const uint8_t* args, uint32_t argSize) {
    const auto& f = module.fn(funcIdx);
    auto holder = std::make_unique<Thread>();
    Thread* t = holder.get();
    t->vm = this;
    t->proc = pr;
    t->tid = nextTid++;
    t->base = module.code();
    const uint64_t reserve = static_cast<uint64_t>(argSize) + f.retSize + 1024;
    t->ensureStack(reserve);
    if (argSize && args) std::memcpy(t->stack, args, argSize);
    t->regs[15] = reinterpret_cast<uint64_t>(t->stack);           // 参数基址
    t->regs[14] = reinterpret_cast<uint64_t>(t->stack + argSize); // 返回值地址
    t->stackPtr = argSize + f.retSize;
    t->scopeDepth = 0;
    t->frames.push_back(Frame{nullptr, t->stackPtr, 0, t->regs[14], t->regs[15],
                              t->regs[9], t->regs[10], t->regs[11], t->regs[12], t->regs[13], f.entry});
    t->fnBase = f.entry;
    t->p = t->base + f.entry;

    {
        std::lock_guard<std::mutex> lk(mu);
        pr->threadList.push_back(t);
        threads.push_back(std::move(holder));
    }
    return t;
}

Thread* VM::spawnThread(Process* pr, uint16_t funcIdx, const uint8_t* args, uint32_t argSize, bool async) {
    Thread* t = createThread(pr, funcIdx, args, argSize);
    if (async) {
        t->joinable = true;
        t->osThread = std::thread([this, t, funcIdx] { launch(t, funcIdx); });
    } else {
        launch(t, funcIdx);
    }
    return t;
}

void VM::joinThread(Thread* self, uint64_t tid) {
    Thread* target = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& h : threads) if (h->tid == tid) { target = h.get(); break; }
    }
    if (!target || target == self) return; // 自 join 直接返回，避免死锁
    if (target->osThread.joinable()) target->osThread.join();
}

void VM::joinAll(Thread* self) {
    std::vector<Thread*> all;
    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& h : threads) all.push_back(h.get());
    }
    for (Thread* t : all) {
        if (t == self) continue;
        if (t->osThread.joinable()) t->osThread.join();
    }
}

// ============================================================================
// JIT（jit.hpp）：编译 + 运行入口
// ============================================================================
#include "jit.hpp"

void VM::launch(Thread* t, uint32_t funcIdx) {
    if (jit) jit->run(t, funcIdx);
    else {
        execute(*t);
        if (t->state.load() == 0) t->state.store(1);
    }
    if (__builtin_expect(gJ8DebugThreadEndHook != nullptr, 0)) {
        gJ8DebugThreadEndHook(*t, gJ8DebugThreadEndUser);
    }
}

void* VM::jitCompile(uint32_t funcIdx) {
    if (!jit) jit = new Jit(this);
    return reinterpret_cast<void*>(jit->get(funcIdx));
}

void* VM::jitCompileBlob(const uint8_t* bc, uint32_t size) {
    if (!jit) jit = new Jit(this);
    return reinterpret_cast<void*>(jit->compileBlob(bc, size));
}

Thread* VM::runJit(uint16_t funcIdx) {
    if (!jit) jit = new Jit(this);
    Process* pr = newProcess();
    Thread* t = createThread(pr, funcIdx, nullptr, 0);
    jit->run(t, funcIdx);
    return t;
}

VM::~VM() {
    for (auto& t : threads) {
        if (t->osThread.joinable()) t->osThread.join();
        t->release();
    }
    for (void* r : sharedRegions) munmap(r, 4096);
    delete jit;
}

// ============================================================================
// 自测
// ============================================================================
static int g_fail = 0;
static void check(const char* name, bool ok, const std::string& detail = "") {
    std::printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name, detail.empty() ? "" : " — ", detail.c_str());
    if (!ok) ++g_fail;
}

// 同步运行模块的 func0，返回根线程（栈保留至 VM 析构，供断言读取）
static Thread* runModule(VM& vm, uint16_t entryFn = 0) {
    Process* pr = vm.newProcess();
    return vm.spawnThread(pr, entryFn, nullptr, 0, false);
}

// ---- 测试 1：宽度/符号合并（同一条 opcode，只靠 td 参数区分） ----
// 宽度/符号合并测试程序（解释器与 JIT 共用同一份字节码，结果必须一致）
static Asm buildMergedTypes() {
    Asm a;
    a.stackInit(1024, 64);
    a.stackAlloc(256); // 预留本地槽区 [0,256)

    auto keep = [&](uint8_t td, uint32_t off) { a.popReg(td, 0); a.store(TD_U64, 0, 0, off); };

    a.pushImm(TD_U8, 200).pushImm(TD_U8, 100).typed(OP_ADD, TD_U8); keep(TD_U8, 0);       // 回绕 → 44
    a.pushImm(TD_I8, 127).pushImm(TD_I8, 1).typed(OP_ADD, TD_I8); keep(TD_I8, 8);          // 回绕 → -128
    a.pushImm(TD_I8, static_cast<uint64_t>(-7)).pushImm(TD_I8, 2).typed(OP_DIV, TD_I8); keep(TD_I8, 16); // -3
    a.pushImm(TD_U8, 7).pushImm(TD_U8, 2).typed(OP_DIV, TD_U8); keep(TD_U8, 24);           // 3
    a.pushImm(TD_I8, static_cast<uint64_t>(-1)).pushImm(TD_I8, 0).cmp(CMP_LT, TD_I8); keep(TD_U8, 32);   // 1
    a.pushImm(TD_U8, 255).pushImm(TD_U8, 0).cmp(CMP_LT, TD_U8); keep(TD_U8, 40);           // 0
    a.pushImm(TD_I8, static_cast<uint64_t>(-128)).pushImm(TD_U8, 1).typed(OP_SHR, TD_I8); keep(TD_I8, 48); // -64
    a.pushImm(TD_U8, 128).pushImm(TD_U8, 1).typed(OP_SHR, TD_U8); keep(TD_U8, 56);         // 64
    a.pushImm(TD_F32, 0x3FC00000u).pushImm(TD_F32, 0x40000000u).typed(OP_ADD, TD_F32); keep(TD_F32, 64);   // 3.5f
    a.movi(TD_PTR, 1, 0x1000).movi(TD_PTR, 2, 0x18);
    a.pushReg(TD_PTR, 1).pushReg(TD_PTR, 2).typed(OP_ADD, TD_PTR); keep(TD_PTR, 72);       // 0x1018
    a.halt();
    return a;
}

static void checkMergedTypes(const Thread* t, const char* tag) {
    const std::string pre = tag;
    check((pre + "u8 回绕 200+100=44").c_str(), loadRaw(t->stack + 0, 8) == 44);
    check((pre + "i8 回绕 127+1=-128").c_str(), static_cast<int64_t>(loadRaw(t->stack + 8, 8)) == -128);
    check((pre + "i8 除法 -7/2=-3（同一 OP_DIV，sign 生效）").c_str(), static_cast<int64_t>(loadRaw(t->stack + 16, 8)) == -3);
    check((pre + "u8 除法 7/2=3（同一 OP_DIV）").c_str(), loadRaw(t->stack + 24, 8) == 3);
    check((pre + "i8 比较 -1<0=1").c_str(), loadRaw(t->stack + 32, 8) == 1);
    check((pre + "u8 比较 255<0=0（同一 OP_CMP，sign 生效）").c_str(), loadRaw(t->stack + 40, 8) == 0);
    check((pre + "i8 算术右移 -128>>1=-64").c_str(), static_cast<int64_t>(loadRaw(t->stack + 48, 8)) == -64);
    check((pre + "u8 逻辑右移 128>>1=64").c_str(), loadRaw(t->stack + 56, 8) == 64);
    check((pre + "f32 加法 1.5+2.0=3.5（同一 OP_ADD）").c_str(),
          std::bit_cast<float>(static_cast<uint32_t>(loadRaw(t->stack + 64, 8))) == 3.5f);
    check((pre + "ptr 加法 0x1000+0x18（同一 OP_ADD）").c_str(), loadRaw(t->stack + 72, 8) == 0x1018);
}

static void testMergedTypes() {
    Asm a = buildMergedTypes();
    VM vm;
    vm.module.addFunction(a.bytes().data(), a.bytes().size(), 0, 0);
    vm.module.freeze();
    checkMergedTypes(runModule(vm), "");
}

// ---- 测试 2：原生多函数 + 递归（帧栈 CALL/RET，不再嵌套解释器） ----
// ABI：寄存器是 caller-saved —— CALL 会破坏 R0..R13，跨调用要保的值必须落栈槽。
// 模块：func0 = main（调 fact(10)），func1 = fact(n)（递归调用自身）。
static void buildFactModule(save& mod) {
    Asm f;
    f.stackInit(512, 16);
    f.stackAlloc(64);
    f.store(TD_U64, 15, 0, 0);  // slot0 = 参数指针
    f.store(TD_U64, 14, 0, 8);  // slot8 = 返回值指针
    f.load(TD_U64, 0, 1, 0);    // R0 = n
    f.store(TD_U64, 0, 0, 40);  // slot40 = n（跨调用保存）
    f.pushReg(TD_U64, 0).pushImm(TD_U64, 2).cmp(CMP_LT, TD_U64); // n < 2 ?
    const uint32_t brPos = f.here();
    f.branchLabel(0);
    // n * fact(n-1)
    f.load(TD_U64, 0, 0, 40);   // 重载 n
    f.pushReg(TD_U64, 0).pushImm(TD_U64, 1).typed(OP_SUB, TD_U64);
    f.popReg(TD_U64, 1);
    f.store(TD_U64, 1, 0, 16); // slot16 = n-1
    f.call(1, 16, 24);         // 原生递归调用（会破坏 R0..R13）
    f.load(TD_U64, 2, 0, 24);  // R2 = fact(n-1)
    f.load(TD_U64, 0, 0, 40);  // 重载 n
    f.pushReg(TD_U64, 0).pushReg(TD_U64, 2).typed(OP_MUL, TD_U64);
    f.popReg(TD_U64, 3);
    f.load(TD_U64, 4, 0, 8);   // R4 = 返回值指针（取指针本身 → mode 0）
    f.store(TD_U64, 4, 0, 32);
    f.store(TD_U64, 3, 1, 32); // *retPtr = n * fact(n-1)
    f.ret();
    // 基准：n < 2 → *retPtr = n
    const uint32_t basePos = f.here();
    f.load(TD_U64, 4, 0, 8);
    f.store(TD_U64, 4, 0, 32);
    f.load(TD_U64, 0, 0, 40);
    f.store(TD_U64, 0, 1, 32);
    f.ret();
    f.patchU32(brPos + 1, basePos);

    Asm m;
    m.stackInit(8192, 32);
    m.stackAlloc(64);
    m.pushImm(TD_U64, 10).popReg(TD_U64, 0);
    m.store(TD_U64, 0, 0, 0); // slot0 = 10（参数）
    m.call(1, 0, 8);          // fact(10) → slot8
    m.load(TD_U64, 0, 0, 8);
    m.store(TD_U64, 0, 0, 0);
    m.halt();

    mod.addFunction(m.bytes().data(), m.bytes().size(), 0, 0); // func0
    mod.addFunction(f.bytes().data(), f.bytes().size(), 8, 8); // func1
}

static void testNativeFunctions() {
    VM vm;
    buildFactModule(vm.module);
    vm.module.freeze();
    Thread* t = runModule(vm);
    check("原生多函数 + 递归：fact(10)=3628800", loadRaw(t->stack + 0, 8) == 3628800ULL,
          "result=" + std::to_string(loadRaw(t->stack + 0, 8)));
}

// ---- 测试 3：原生进程（fork）+ MAP_SHARED ----
static void testProcesses() {
    // func1 = 子进程：读参数块里的共享内存指针，写 42，退出码 7
    Asm c;
    c.stackInit(512, 16);
    c.stackAlloc(64);
    c.store(TD_U64, 15, 0, 0);   // slot0 = 参数指针
    c.load(TD_U64, 0, 1, 0);     // R0 = 共享内存指针
    c.store(TD_U64, 0, 0, 8);    // slot8 = 共享内存指针
    c.movi(TD_U64, 1, 42);
    c.store(TD_U64, 1, 1, 8);    // *shared = 42
    c.pushImm(TD_U64, 7).op(OP_PROC_EXIT);

    // func0 = 父进程
    Asm m;
    m.stackInit(4096, 32);
    m.stackAlloc(128);
    m.procShare(8, 0);           // slot0 = 共享内存指针
    m.load(TD_U64, 1, 0, 0);
    m.store(TD_U64, 1, 0, 64);   // 参数槽 off 64
    m.procSpawn(1, 64);          // 压 pid
    m.popReg(TD_U64, 2);
    m.store(TD_U64, 2, 0, 8);    // slot8 = pid
    m.procWait(8, 16);           // slot16 = 退出码
    m.halt();

    VM vm;
    vm.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vm.module.addFunction(c.bytes().data(), c.bytes().size(), 8, 0);
    vm.module.freeze();
    Thread* t = runModule(vm);
    const uint64_t status = loadRaw(t->stack + 16, 8);
    check("原生进程：子进程退出码 = 7", status == 7, "status=" + std::to_string(status));
    const uint64_t sharedPtr = loadRaw(t->stack + 0, 8);
    check("原生进程：MAP_SHARED 跨地址空间写回 42",
          sharedPtr != 0 && loadRaw(reinterpret_cast<uint8_t*>(sharedPtr), 8) == 42);
}

// ---- 测试 4：原生线程 + 原子指令 ----
static void testThreads() {
    constexpr uint64_t kIters = 200;

    // func1 = worker：GET_ADDRS 拿 Manager*，循环 ATOMIC_ADD Manager->counter
    Asm w;
    w.stackInit(512, 32);
    w.stackAlloc(64);
    w.getAddrs();
    w.popReg(TD_U64, 0);       // Manager*
    w.popReg(TD_U64, 1);       // Thread*
    w.popReg(TD_U64, 2);       // &size
    w.popReg(TD_U64, 3);       // code base
    w.store(TD_U64, 0, 0, 0);  // slot0 = Manager*
    w.movi(TD_U64, 5, kIters); // R5 = 剩余次数
    const uint32_t loop = w.here();
    w.movi(TD_U64, 4, 1);      // 加数每次重置：ATOMIC_ADD 会把旧值写回 reg
    w.atomic(OP_ATOMIC_ADD, TD_U64, 4, 1, 0); // Manager->counter += 1
    w.pushReg(TD_U64, 5).pushImm(TD_U64, 1).typed(OP_SUB, TD_U64);
    w.popReg(TD_U64, 5);
    w.pushReg(TD_U64, 5).pushImm(TD_U64, 0).cmp(CMP_GT, TD_U64);
    w.branchLabel(loop);          // 剩余 > 0 继续
    w.threadExit();

    // func0 = main：起 4 个线程，各自跑 worker，再依次 join
    Asm m;
    m.stackInit(4096, 64);
    m.stackAlloc(128);
    m.threadSpawn(1, 0, 0);
    m.threadSpawn(1, 0, 8);
    m.threadSpawn(1, 0, 16);
    m.threadSpawn(1, 0, 24);
    m.threadJoin(0).threadJoin(8).threadJoin(16).threadJoin(24);
    m.halt();

    VM vm;
    vm.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vm.module.addFunction(w.bytes().data(), w.bytes().size(), 0, 0);
    vm.module.freeze();
    Process* pr = vm.newProcess();
    Thread* t = vm.spawnThread(pr, 0, nullptr, 0, false);
    vm.joinAll(t);
    const uint64_t got = vm.mgr->counter.load();
    check("原生线程：4 线程 × 200 次原子加 = 800", got == 4 * kIters, "counter=" + std::to_string(got));
}

// ---- 测试 5：JIT ----
// 热循环：sum += 1 迭代 N 次（解释器与 JIT 跑同一份字节码）
static Asm buildLoop(uint64_t iters) {
    Asm a;
    a.stackInit(4096, 32);
    a.stackAlloc(64);
    a.movi(TD_U64, 0, 0);
    a.store(TD_U64, 0, 0, 0);   // slot0 = sum
    a.movi(TD_U64, 1, iters);   // R1 = 剩余次数
    const uint32_t loop = a.here();
    a.load(TD_U64, 0, 0, 0);
    a.pushReg(TD_U64, 0).pushImm(TD_U64, 1).typed(OP_ADD, TD_U64);
    a.popReg(TD_U64, 0);
    a.store(TD_U64, 0, 0, 0);
    a.pushReg(TD_U64, 1).pushImm(TD_U64, 1).typed(OP_SUB, TD_U64);
    a.popReg(TD_U64, 1);
    a.pushReg(TD_U64, 1).pushImm(TD_U64, 0).cmp(CMP_GT, TD_U64);
    a.branchLabel(loop);
    a.halt();
    return a;
}

// fib 模块（调用密集）：func1 = fib(n) 每次两层递归，用来量 CALL 路径开销
static void buildFibModule(save& mod) {
    Asm f;
    f.stackInit(512, 16);
    f.stackAlloc(96);
    f.store(TD_U64, 15, 0, 0);   // slot0 = 参数指针
    f.store(TD_U64, 14, 0, 8);   // slot8 = 返回值指针
    f.load(TD_U64, 0, 1, 0);     // R0 = n
    f.store(TD_U64, 0, 0, 40);   // slot40 = n
    f.pushReg(TD_U64, 0).pushImm(TD_U64, 2).cmp(CMP_LT, TD_U64);
    const uint32_t brPos = f.here();
    f.branchLabel(0);
    // fib(n-1)
    f.load(TD_U64, 0, 0, 40).pushReg(TD_U64, 0).pushImm(TD_U64, 1).typed(OP_SUB, TD_U64);
    f.popReg(TD_U64, 1);
    f.store(TD_U64, 1, 0, 16);
    f.call(1, 16, 24);
    f.load(TD_U64, 2, 0, 24);
    f.store(TD_U64, 2, 0, 56);   // 跨第二次调用保存
    // fib(n-2)
    f.load(TD_U64, 0, 0, 40).pushReg(TD_U64, 0).pushImm(TD_U64, 2).typed(OP_SUB, TD_U64);
    f.popReg(TD_U64, 1);
    f.store(TD_U64, 1, 0, 48);
    f.call(1, 48, 64);
    f.load(TD_U64, 3, 0, 64);
    f.load(TD_U64, 2, 0, 56);
    f.pushReg(TD_U64, 2).pushReg(TD_U64, 3).typed(OP_ADD, TD_U64);
    f.popReg(TD_U64, 4);
    f.load(TD_U64, 5, 0, 8);
    f.store(TD_U64, 5, 0, 32);
    f.store(TD_U64, 4, 1, 32);   // *retPtr = fib(n-1) + fib(n-2)
    f.ret();
    const uint32_t basePos = f.here();
    f.load(TD_U64, 5, 0, 8);
    f.store(TD_U64, 5, 0, 32);
    f.load(TD_U64, 0, 0, 40);
    f.store(TD_U64, 0, 1, 32);
    f.ret();
    f.patchU32(brPos + 1, basePos);

    Asm m;
    m.stackInit(8192, 32);
    m.stackAlloc(128);
    m.pushImm(TD_U64, 27).popReg(TD_U64, 0);
    m.store(TD_U64, 0, 0, 0);
    m.call(1, 0, 8);
    m.load(TD_U64, 0, 0, 8);
    m.store(TD_U64, 0, 0, 0);
    m.halt();

    mod.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    mod.addFunction(f.bytes().data(), f.bytes().size(), 8, 8);
}

static void buildScopeCallInd(Asm& m); // 定义在后面

// 模板路径 vs 直接发射：同一模块两条路径编译产物必须逐字节一致
static ModuleImage toImage(const save& s) {
    ModuleImage img;
    img.entryFunc = s.entryFunc;
    img.code = s.build;
    for (const auto& e : s.funcs) {
        ModuleFunc m;
        m.offset = e.offset; m.size = e.size;
        m.argSize = e.argSize; m.retSize = e.retSize; m.entry = e.entry;
        img.funcs.push_back(m);
    }
    return img;
}
static void checkTemplatesEquivalent(const ModuleImage& img, const char* tag) {
    VM vm;
    vm.module.loadImage(img);
    vm.jitCompile(0);   // 建出 Jit 对象
    check((std::string("模板等价性（逐字节）: ") + tag).c_str(), vm.jit->verifyTemplates());
}

static void testJit() {
    // (a) 宽度/符号合并：同一份字节码，解释器与 JIT 结果必须逐项一致
    {
        Asm a = buildMergedTypes();
        VM vm;
        vm.module.addFunction(a.bytes().data(), a.bytes().size(), 0, 0);
        vm.module.freeze();
        Thread* t = vm.runJit(0);
        check("JIT：宽度/符号程序编译成功", vm.jit != nullptr && vm.jit->isCompiled(0));
        checkMergedTypes(t, "JIT: ");
    }
    // (b) 递归 + CALL 互操作（CALL/RET 编译成原生调用）
    {
        VM vm;
        buildFactModule(vm.module);
        vm.module.freeze();
        Thread* t = vm.runJit(0);
        check("JIT：fact(10)=3628800（CALL/RET 原生）", loadRaw(t->stack + 0, 8) == 3628800ULL,
              "result=" + std::to_string(loadRaw(t->stack + 0, 8)));
        check("JIT：fact 自身也被编译", vm.jit->isCompiled(1));
    }
    // (c) 含不支持指令 → 编译失败并回退解释器，结果仍正确
    {
        Asm a;
        a.stackInit(1024, 64);
        a.stackAlloc(64);
        a.movi(TD_U64, 0, 7);
        a.store(TD_U64, 0, 0, 0);
        a.halt();
        a.op(OP_JMP_IND); // 不可达，但足以让整函数编译失败
        a.halt();
        VM vm;
        vm.module.addFunction(a.bytes().data(), a.bytes().size(), 0, 0);
        vm.module.freeze();
        check("JIT：含 JMP_IND 的函数编译失败（返回 nullptr）", vm.jitCompile(0) == nullptr);
        Thread* t = vm.runJit(0);
        check("JIT：回退解释器后结果正确", loadRaw(t->stack + 0, 8) == 7);
    }
    // (d) 热循环性能对照
    {
        constexpr uint64_t kIters = 10000000;
        Asm lp = buildLoop(kIters);

        VM vm1;
        vm1.module.addFunction(lp.bytes().data(), lp.bytes().size(), 0, 0);
        vm1.module.freeze();
        const auto i0 = std::chrono::steady_clock::now();
        Thread* ti = runModule(vm1);
        const auto i1 = std::chrono::steady_clock::now();

        VM vm2;
        vm2.module.addFunction(lp.bytes().data(), lp.bytes().size(), 0, 0);
        vm2.module.freeze();
        const auto j0 = std::chrono::steady_clock::now();
        Thread* tj = vm2.runJit(0);
        const auto j1 = std::chrono::steady_clock::now();

        const uint64_t si = loadRaw(ti->stack + 0, 8), sj = loadRaw(tj->stack + 0, 8);
        check("JIT：热循环结果与解释器一致", si == kIters && sj == kIters,
              "interp=" + std::to_string(si) + " jit=" + std::to_string(sj));
        const double in = std::chrono::duration<double, std::nano>(i1 - i0).count() / static_cast<double>(kIters);
        const double jn = std::chrono::duration<double, std::nano>(j1 - j0).count() / static_cast<double>(kIters);
        std::printf("      热循环 %llu 次迭代：解释器 %.2f ns/轮，JIT %.2f ns/轮（%.2fx）\n",
                    static_cast<unsigned long long>(kIters), in, jn, in / jn);
    }
    // (e) 调用密集：递归 fib(27)，量 CALL 路径（无锁 callee 缓存体现在这里）
    {
        VM vmi;
        buildFibModule(vmi.module);
        vmi.module.freeze();
        const auto i0 = std::chrono::steady_clock::now();
        Thread* ti = runModule(vmi);
        const auto i1 = std::chrono::steady_clock::now();

        VM vmj;
        buildFibModule(vmj.module);
        vmj.module.freeze();
        const auto j0 = std::chrono::steady_clock::now();
        Thread* tj = vmj.runJit(0);
        const auto j1 = std::chrono::steady_clock::now();

        const uint64_t si = loadRaw(ti->stack + 0, 8), sj = loadRaw(tj->stack + 0, 8);
        check("JIT：fib(27)=196418 与解释器一致", si == 196418ULL && sj == 196418ULL,
              "interp=" + std::to_string(si) + " jit=" + std::to_string(sj));
        // 调用次数 ≈ 2*fib(28)-1
        const double calls = 2.0 * 317811.0 - 1.0;
        const double iu = std::chrono::duration<double, std::nano>(i1 - i0).count() / calls;
        const double ju = std::chrono::duration<double, std::nano>(j1 - j0).count() / calls;
        std::printf("      递归 fib(27)（%.0f 次 CALL）：解释器 %.1f ns/调用，JIT %.1f ns/调用（%.2fx）\n",
                    calls, iu, ju, iu / ju);
    }
    // (f) JIT 编译成本：分「首次 mmap 的固定成本」与「每函数的边际成本」
    {
        constexpr int kFuncs = 64;
        auto buildMany = [&](save& mod) {
            for (int i = 0; i < kFuncs; ++i) {
                Asm lp = buildLoop(1000);
                mod.addFunction(lp.bytes().data(), lp.bytes().size(), 0, 0);
            }
            mod.freeze();
        };
        VM vm;
        buildMany(vm.module);
        const uint32_t bcBytes = vm.module.fn(0).size;

        // 第一个函数 = 冷启动（含首次 mmap arena）
        const auto c0 = std::chrono::steady_clock::now();
        void* first = vm.jitCompile(0);
        const auto c1 = std::chrono::steady_clock::now();
        const double coldUs = std::chrono::duration<double, std::micro>(c1 - c0).count();

        // 其余 63 个 = 边际成本（arena 里只花一次 mprotect）
        const auto m0 = std::chrono::steady_clock::now();
        for (int i = 1; i < kFuncs; ++i) (void)vm.jitCompile(static_cast<uint32_t>(i));
        const auto m1 = std::chrono::steady_clock::now();
        const double margUs = std::chrono::duration<double, std::micro>(m1 - m0).count() / (kFuncs - 1);

        check("JIT 编译：64 个函数全部编译成功", first != nullptr);

        constexpr uint64_t kIters = 10000000;
        Asm lp2 = buildLoop(kIters);
        VM vi;
        vi.module.addFunction(lp2.bytes().data(), lp2.bytes().size(), 0, 0);
        vi.module.freeze();
        const auto i0 = std::chrono::steady_clock::now();
        Thread* ti = runModule(vi);
        const auto i1 = std::chrono::steady_clock::now();
        VM vj;
        vj.module.addFunction(lp2.bytes().data(), lp2.bytes().size(), 0, 0);
        vj.module.freeze();
        const auto j0 = std::chrono::steady_clock::now();
        Thread* tj = vj.runJit(0);
        const auto j1 = std::chrono::steady_clock::now();
        const double perI = std::chrono::duration<double, std::nano>(i1 - i0).count() / static_cast<double>(kIters);
        const double perJ = std::chrono::duration<double, std::nano>(j1 - j0).count() / static_cast<double>(kIters);
        const double save = perI - perJ;
        std::printf("      JIT 编译：冷启动 %.1f µs，之后每函数 %.1f µs / %u 字节码（%.1f MB/s）；"
                    "摊薄点 ≈ %.0f 轮循环（每轮省 %.1f ns）\n",
                    coldUs, margUs, bcBytes, margUs > 0 ? bcBytes / margUs : 0,
                    save > 0 ? (margUs * 1000.0) / save : 0, save);
        (void)ti; (void)tj;
    }
    // (g) copy-and-patch 等价性：模板路径与直接发射路径的产物逐字节一致
    {
        Asm a1 = buildMergedTypes();
        save m1;
        m1.addFunction(a1.bytes().data(), a1.bytes().size(), 0, 0);
        m1.freeze();
        checkTemplatesEquivalent(toImage(m1), "宽度/符号程序");

        save m2;
        buildFactModule(m2);
        m2.freeze();
        checkTemplatesEquivalent(toImage(m2), "fact 递归");

        save m3;
        buildFibModule(m3);
        m3.freeze();
        checkTemplatesEquivalent(toImage(m3), "fib 双递归");

        Asm a4;
        buildScopeCallInd(a4);
        save m4;
        m4.addFunction(a4.bytes().data(), a4.bytes().size(), 0, 0);
        m4.freeze();
        checkTemplatesEquivalent(toImage(m4), "scope/CALL_IND");
    }
}

// ---- 测试 6：作用域栈 SCOPE_PUSH/POP 与寄存器间接调用 CALL_IND ----
// 覆盖「编译器调用约定」用到、而 VM 自测原本没走过的两条路径：
//   * SCOPE_POP 必须把 sp 还原到**本层 SCOPE_PUSH 时**记下的值（差一位就串到外层）
//   * CALL_IND 的目标从寄存器取、不占栈，否则会压进 ret/参数区把帧布局搞坏
static void buildScopeCallInd(Asm& m) {
    m.stackInit(4096, 64);
    m.stackAlloc(256);
    m.pushImm(TD_U64, 111);
    m.scopePush();
    m.pushImm(TD_U64, 222);
    m.scopePush();
    m.pushImm(TD_U64, 333);
    m.popReg(TD_U64, 0);
    m.scopePop();
    m.popReg(TD_U64, 1);
    m.scopePop();
    m.popReg(TD_U64, 2);
    m.store(TD_U64, 0, 0, 64).store(TD_U64, 1, 0, 72).store(TD_U64, 2, 0, 80);
    m.funcAddr(1);
    m.popReg(TD_U64, 5);
    m.scopePush();
    m.stackAlloc(8);
    m.pushImm(TD_U64, 41);
    m.stackMove(8 + 8);
    m.callInd(5, 8, 0);
    m.load(TD_U64, 0, 0, 0);
    m.scopePop();
    m.store(TD_U64, 0, 0, 88);
    m.halt();
}

static void testScopeAndCallInd() {
    Asm f;
    f.stackAlloc(8 + 8 + 64);
    f.load(TD_U64, 0, 0, 8);
    f.pushReg(TD_U64, 0).pushImm(TD_U64, 1).typed(OP_ADD, TD_U64);
    f.popReg(TD_U64, 1);
    f.store(TD_U64, 1, 0, 0);
    f.ret();

    Asm m;
    buildScopeCallInd(m);
    VM vm;
    vm.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vm.module.addFunction(f.bytes().data(), f.bytes().size(), 8, 8);
    vm.module.freeze();
    Thread* t = runModule(vm);
    check("SCOPE_PUSH/POP：三层嵌套弹出值正确（333/222/111）",
          loadRaw(t->stack + 64, 8) == 333 && loadRaw(t->stack + 72, 8) == 222 &&
              loadRaw(t->stack + 80, 8) == 111,
          "got " + std::to_string(loadRaw(t->stack + 64, 8)) + "/" +
              std::to_string(loadRaw(t->stack + 72, 8)) + "/" +
              std::to_string(loadRaw(t->stack + 80, 8)));
    check("CALL_IND：寄存器间接调用 addone(41)=42", loadRaw(t->stack + 88, 8) == 42,
          "got " + std::to_string(loadRaw(t->stack + 88, 8)));

    Asm m2;
    buildScopeCallInd(m2);
    VM vmj;
    vmj.module.addFunction(m2.bytes().data(), m2.bytes().size(), 0, 0);
    vmj.module.addFunction(f.bytes().data(), f.bytes().size(), 8, 8);
    vmj.module.freeze();
    Thread* tj = vmj.runJit(0);
    check("JIT：SCOPE_PUSH/POP + CALL_IND 与解释器一致",
          loadRaw(tj->stack + 72, 8) == 222 && loadRaw(tj->stack + 88, 8) == 42,
          "222? " + std::to_string(loadRaw(tj->stack + 72, 8)) + " / 42? " +
              std::to_string(loadRaw(tj->stack + 88, 8)));
}

// ---- 测试 7：JIT_COMPILE（编译任意一串字节码）+ CALL_NATIVE（调用原生入口） ----
// 真正把一段**内嵌在程序数据里的字节码**当场编译成原生码并调用它：
//   blob 内容 = addone(n) { return n + 1; }
// 这条链路是 (b)+(c)：编译任意码流 → 拿到原生入口 → 原生调用，且多次编译靠内容缓存复用。
static void testJitCompileBlob() {
    // 先单独把 blob 的字节码拼出来（它自洽：无跳转、函数相对偏移即自身）
    Asm blob;
    blob.stackAlloc(8 + 8 + 64);          // ret + 参数 + 本地
    blob.load(TD_U64, 0, 0, 8);           // R0 = n（参数在帧基址 +8）
    blob.pushReg(TD_U64, 0).pushImm(TD_U64, 1).typed(OP_ADD, TD_U64);
    blob.popReg(TD_U64, 1);
    blob.store(TD_U64, 1, 0, 0);          // 写回返回区（帧基址 +0）
    blob.ret();

    Asm m;
    m.stackInit(4096, 64);
    m.stackAlloc(256);

    // R5 = 模块码流基址（GET_ADDRS 依次压 code/sizeAddr/Thread*/mgr）
    m.getAddrs();
    m.popReg(TD_U64, 0).popReg(TD_U64, 0).popReg(TD_U64, 0);   // 丢 mgr/Thread*/sizeAddr
    m.popReg(TD_U64, 5);                                        // R5 = code base

    // R5 += blobOff（blob 紧随本函数字节码之后，位置稍后才知道 → 先占位再回填）
    m.pushReg(TD_U64, 5);
    const uint32_t movBlobOff = m.here();
    m.pushImm(TD_U64, 0);
    m.typed(OP_ADD, TD_U64);
    m.popReg(TD_U64, 5);
    m.store(TD_U64, 5, 0, 40);                                  // slot40 = blob 指针
    m.movi(TD_U64, 6, 0);                                       // slot48 = blob 长度（稍后回填）
    const uint32_t movBlobLen = m.here();
    m.movi(TD_U64, 6, 0);
    m.store(TD_U64, 6, 0, 48);

    // 当场编译这段字节码 → slot56 = 原生入口
    m.jitCompileBlob(40, 48, 56);
    // 再编译一次：内容相同应命中缓存，拿到同一个指针
    m.jitCompileBlob(40, 48, 64);

    // 调它：addone(41)
    m.movi(TD_U64, 0, 41);
    m.store(TD_U64, 0, 0, 72);
    m.load(TD_U64, 5, 0, 56);        // R5 = 原生入口
    m.load(TD_U64, 6, 0, 64);
    m.store(TD_U64, 6, 0, 96);       // slot96 = 第二次编译的指针（应与 56 相同）
    m.store(TD_U64, 5, 0, 104);      // slot104 = 第一次的指针
    m.scopePush();
    m.stackAlloc(8);                 // ret 区 [X, X+8)
    m.pushImm(TD_U64, 41);           // 参数 [X+8, X+16)
    m.stackMove(8 + 8);              // sp 收回帧基址 X
    m.callNative(5, 8, 0);           // 调用 blob → 返回值写在 X
    m.load(TD_U64, 0, 0, 0);         // SCOPE_POP 之前读
    m.scopePop();
    m.store(TD_U64, 0, 0, 80);       // slot80 = addone(41)
    m.halt();

    // 现在 blob 的位置已知：回填 blobOff / blobLen，并把字节码拼在函数后面
    const uint32_t blobOff = m.here();
    const uint32_t blobLen = static_cast<uint32_t>(blob.bytes().size());
    m.patchU32(movBlobOff + 2, blobOff);        // PUSH_IMM 的 imm 在 op,td 之后
    m.patchU32(movBlobOff + 6, 0);
    m.patchU32(movBlobLen + 3, blobLen);        // MOVI 的 imm 在 op,td,reg 之后
    m.patchU32(movBlobLen + 7, 0);
    m.raw(blob.bytes().data(), blob.bytes().size());

    VM vm;
    vm.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vm.module.freeze();
    Thread* t = runModule(vm);
    check("JIT_COMPILE + CALL_NATIVE：内嵌字节码 addone(41)=42", loadRaw(t->stack + 80, 8) == 42,
          "got " + std::to_string(loadRaw(t->stack + 80, 8)));
    check("JIT_COMPILE：相同码流二次编译命中同一原生入口",
          loadRaw(t->stack + 96, 8) != 0 && loadRaw(t->stack + 96, 8) == loadRaw(t->stack + 104, 8),
          "p1=" + std::to_string(loadRaw(t->stack + 104, 8)) + " p2=" + std::to_string(loadRaw(t->stack + 96, 8)));

    // JIT 路径同样要过（主函数本身被 JIT 后，JIT_COMPILE/CALL_NATIVE 由发射的原生码走 helper）
    VM vmj;
    vmj.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vmj.module.freeze();
    Thread* tj = vmj.runJit(0);
    check("JIT 下 JIT_COMPILE + CALL_NATIVE 结果一致", loadRaw(tj->stack + 80, 8) == 42,
          "got " + std::to_string(loadRaw(tj->stack + 80, 8)));
}

// ---- 测试：ISA 长度表与编码器逐条一致 ----
// instrLen()（JIT 预扫 / 反汇编线性扫描）与 opLenFixed()（j8c 长度核算）都必须等于
// Asm 编码器实际写出的字节数——不是「两张表彼此相等」就算对。两者只要和真实编码
// 差一字节，含该指令的函数在 JIT 预扫时就会整体错位。这条自测抓到过 OP_PROC_SPAWN：
// 编码器写 7 字节（u16 函数号 + u32 参数区），两张长度表却把它和 OP_LEA 合并成 6。
static void testInstrLenTables() {
    int bad = 0, covered = 0;
    std::string firstBad;
    const auto verify = [&](Op o, const Asm& a, uint8_t tdFor = 0) {
        ++covered;
        const uint32_t enc = static_cast<uint32_t>(a.bytes().size());
        const uint32_t il = instrLen(a.bytes().data());
        uint32_t fixed = opLenFixed(static_cast<uint8_t>(o));
        if (o == OP_MOVI || o == OP_PUSH_IMM) fixed += tdBytes(tdFor);
        if (il == enc && fixed == enc) return;
        if (bad == 0)
            firstBad = std::string(opName(o)) + "：编码器 " + std::to_string(enc) +
                       " 字节，instrLen=" + std::to_string(il) + "，opLenFixed=" + std::to_string(fixed);
        ++bad;
    };
    const auto one = [&](Op o, void (*build)(Asm&), uint8_t tdFor = 0) {
        Asm a; build(a); verify(o, a, tdFor);
    };

    one(OP_TRAP,          [](Asm& a) { a.trap(); });
    one(OP_NOP,           [](Asm& a) { a.nop(); });
    one(OP_HALT,          [](Asm& a) { a.halt(); });
    one(OP_JMP,           [](Asm& a) { a.jmpLabel(8); });
    one(OP_BRANCH,        [](Asm& a) { a.branchLabel(8); });
    one(OP_CALL,          [](Asm& a) { a.call(1, 2, 3); });
    one(OP_CALL_IND,      [](Asm& a) { a.callInd(1, 2, 3); });
    one(OP_RET,           [](Asm& a) { a.ret(); });
    one(OP_STACK_INIT,    [](Asm& a) { a.stackInit(1, 2); });
    one(OP_SCOPE_PUSH,    [](Asm& a) { a.scopePush(); });
    one(OP_SCOPE_POP,     [](Asm& a) { a.scopePop(); });
    one(OP_STACK_MOVE,    [](Asm& a) { a.stackMove(8); });
    one(OP_STACK_ALLOC,   [](Asm& a) { a.stackAlloc(8); });
    one(OP_LOAD,          [](Asm& a) { a.load(TD_U64, 1, 2, 3); });
    one(OP_STORE,         [](Asm& a) { a.store(TD_U64, 1, 2, 3); });
    one(OP_LEA,           [](Asm& a) { a.lea(1, 2); });
    one(OP_NEW_HEAP,      [](Asm& a) { a.newHeap(1, 2); });
    one(OP_DEL_HEAP,      [](Asm& a) { a.delHeap(1); });
    one(OP_NEW_ARRAY,     [](Asm& a) { a.newArray(1, 2); });
    one(OP_FREE_ARRAY,    [](Asm& a) { a.freeArray(1); });
    one(OP_MEMCPY,        [](Asm& a) { a.memcpyOp(1, 2, 3, 4, 5); });
    one(OP_GET_ADDRS,     [](Asm& a) { a.getAddrs(); });
    one(OP_MOVI,          [](Asm& a) { a.movi(TD_U64, 1, 2); }, TD_U64);
    one(OP_MOV,           [](Asm& a) { a.mov(1, 2); });
    one(OP_PUSH_REG,      [](Asm& a) { a.pushReg(TD_U64, 1); });
    one(OP_POP_REG,       [](Asm& a) { a.popReg(TD_U64, 1); });
    one(OP_PUSH_IMM,      [](Asm& a) { a.pushImm(TD_U64, 2); }, TD_U64);
    one(OP_CMP,           [](Asm& a) { a.cmp(CMP_EQ, TD_U64); });
    one(OP_CVT,           [](Asm& a) { a.cvt(TD_U64, TD_I64); });
    one(OP_COUT,          [](Asm& a) { a.cout(TD_U8); });
    one(OP_GET_SYSTEM,    [](Asm& a) { a.getSystem(); });
    one(OP_JIT_SUBMIT,    [](Asm& a) { a.jitSubmit(1, 2); });
    one(OP_ATOMIC_LOAD,   [](Asm& a) { a.atomic(OP_ATOMIC_LOAD, TD_U64, 1, 2, 3); });
    one(OP_ATOMIC_STORE,  [](Asm& a) { a.atomic(OP_ATOMIC_STORE, TD_U64, 1, 2, 3); });
    one(OP_ATOMIC_XCHG,   [](Asm& a) { a.atomic(OP_ATOMIC_XCHG, TD_U64, 1, 2, 3); });
    one(OP_ATOMIC_CAS,    [](Asm& a) { a.atomic(OP_ATOMIC_CAS, TD_U64, 1, 2, 3); });
    one(OP_ATOMIC_ADD,    [](Asm& a) { a.atomic(OP_ATOMIC_ADD, TD_U64, 1, 2, 3); });
    one(OP_FUNC_ADDR,     [](Asm& a) { a.funcAddr(1); });
    one(OP_THREAD_SPAWN,  [](Asm& a) { a.threadSpawn(1, 2, 3); });
    one(OP_THREAD_JOIN,   [](Asm& a) { a.threadJoin(1); });
    one(OP_THREAD_EXIT,   [](Asm& a) { a.threadExit(); });
    one(OP_THREAD_SELF,   [](Asm& a) { a.threadSelf(1); });
    one(OP_THREAD_YIELD,  [](Asm& a) { a.threadYield(); });
    one(OP_PROC_SPAWN,    [](Asm& a) { a.procSpawn(1, 2); });
    one(OP_PROC_WAIT,     [](Asm& a) { a.procWait(1, 2); });
    one(OP_PROC_EXIT,     [](Asm& a) { a.procExit(); });
    one(OP_PROC_SELF,     [](Asm& a) { a.procSelf(1); });
    one(OP_PROC_SHARE,    [](Asm& a) { a.procShare(1, 2); });
    one(OP_JIT_COMPILE,   [](Asm& a) { a.jitCompileBlob(1, 2, 3); });
    one(OP_CALL_NATIVE,   [](Asm& a) { a.callNative(1, 2, 3); });
    // 类型化算术：长度只取决于「op + td」，与具体 op 无关
    for (Op o : {OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_REM, OP_NEG, OP_SHL, OP_SHR,
                 OP_AND, OP_OR, OP_XOR, OP_NOT, OP_SQRT, OP_LOG}) {
        Asm a; a.typed(o, TD_U64); verify(o, a);
    }

    check("ISA 长度表与编码器逐条一致", bad == 0,
          bad ? firstBad : "覆盖 " + std::to_string(covered) + " 条带编码器的指令（instrLen + opLenFixed）");
}

int main() {
    gTracePc = std::getenv("J8_TRACE_PC") != nullptr;
    std::printf("=== Jadeight2ReWrite — 合并式指令集 ISA v3 自测 ===\n\n");
    testMergedTypes();
    std::printf("\n");
    testNativeFunctions();
    std::printf("\n");
    testProcesses(); // 进程测试放在线程测试之前：fork 前不残留 std::thread
    std::printf("\n");
    testThreads();
    std::printf("\n");
    testJit();
    std::printf("\n");
    testScopeAndCallInd();
    std::printf("\n");
    testJitCompileBlob();
    std::printf("\n");
    testInstrLenTables();
    std::printf("\n=== %s（失败 %d） ===\n", g_fail == 0 ? "全部通过" : "存在失败", g_fail);
    return g_fail == 0 ? 0 : 1;
}
