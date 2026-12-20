// ============================================================================
// Jadeight2ReWrite / jit.hpp —— ISA v3 的 x86-64 模板 JIT
// ============================================================================
// 设计要点：
//   1. 类型在 JIT 期就是常量（TD 是操作数），所以每条算术/比较指令发射的都是
//      **宽度特化**的原生码，运行期没有类型分支 —— 这正是「编码合并、执行特化」
//      的另一半。
//   2. 跳转只有标签跳转 → 直接编译成原生 jmp/jcc rel32，标签表在编译期建好并回填，
//      不需要按「原生码长度 vs 字节码长度」做 PC 相对换算。
//   3. 编译单位 = 一个函数（save 的函数目录项）。CALL 不内联，发射成对 helper
//      jitCall 的调用；helper 压 VM 帧后调用被调函数的 JIT 版本，没有 JIT 版本就
//      回退解释器 —— 所以 JIT 与解释器可以互相调用，递归也不需要额外机制。
//      JIT 代码里的 RET 因此等价于原生 ret。
//   4. 寄存器约定：rbx=Thread*，r12=数据栈基址，r13=stackPtr，r14=作用域基址。
//      regs[]、scope[]、stack/stackPtr 在内存里始终是权威值；调用 helper 前
//      spill(r12/r13)、返回后 reload(r12/r13/r14)，因为 helper 可能扩容并搬迁栈。
//   5. 不支持的 opcode（目前只有 JMP_IND：间接跳转的落点无法静态映射到原生标签）
//      → 整函数编译失败返回 nullptr，调用方回退解释器。
// ============================================================================
#pragma once

#include <sys/mman.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

// ---- Thread 字段偏移（生成 [rbx+disp] 用） ----
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
namespace jito {
enum : int32_t {
    T_REGS   = static_cast<int32_t>(offsetof(Thread, regs)),
    T_STACK  = static_cast<int32_t>(offsetof(Thread, stack)),
    T_SP     = static_cast<int32_t>(offsetof(Thread, stackPtr)),
    T_SCOPE  = static_cast<int32_t>(offsetof(Thread, scope)),
    T_SD     = static_cast<int32_t>(offsetof(Thread, scopeDepth)),
    T_STATE  = static_cast<int32_t>(offsetof(Thread, state)),
    T_EXIT   = static_cast<int32_t>(offsetof(Thread, exitCode)),
};
} // namespace jito
#pragma GCC diagnostic pop

namespace jitx {

enum : int { RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7,
             R8 = 8, R9 = 9, R10 = 10, R11 = 11, R12 = 12, R13 = 13, R14 = 14, R15 = 15 };

// 极简 x86-64 编码器（够 JIT 用）
struct Enc {
    std::vector<uint8_t> v;
    [[nodiscard]] size_t n() const { return v.size(); }
    void db(uint8_t x) { v.push_back(x); }
    void dw(uint16_t x) { db(uint8_t(x)); db(uint8_t(x >> 8)); }
    void dd(uint32_t x) { dw(uint16_t(x)); dw(uint16_t(x >> 16)); }
    void dq(uint64_t x) { dd(uint32_t(x)); dd(uint32_t(x >> 32)); }
    void rex(bool w, int r, int x, int b) {
        db(uint8_t(0x40 | (w ? 8 : 0) | ((r & 8) ? 4 : 0) | ((x & 8) ? 2 : 0) | ((b & 8) ? 1 : 0)));
    }
    void modrm(int mod, int reg, int rm) { db(uint8_t((mod << 6) | ((reg & 7) << 3) | (rm & 7))); }
    void sib(int ss, int idx, int base) { db(uint8_t((ss << 6) | ((idx & 7) << 3) | (base & 7))); }

    // ---- 内存操作数 ----
    void memRBX(uint8_t op, int reg, int32_t disp, bool w) { // [rbx+disp32]
        rex(w, reg, 0, RBX); db(op); modrm(2, reg, RBX); dd(uint32_t(disp));
    }
    void memRBX0F(uint8_t op2, int reg, int32_t disp, bool w) {
        rex(w, reg, 0, RBX); db(0x0F); db(op2); modrm(2, reg, RBX); dd(uint32_t(disp));
    }
    void memSP(uint8_t op, int reg, bool w) { // [r12+r13]
        rex(w, reg, R13, R12); db(op); modrm(0, reg, 4); sib(0, R13, R12);
    }
    void memSP0F(uint8_t op2, int reg, bool w) {
        rex(w, reg, R13, R12); db(0x0F); db(op2); modrm(0, reg, 4); sib(0, R13, R12);
    }
    void memSlot(uint8_t op, int reg, int32_t disp, bool w) { // [r12+r14+disp32]
        rex(w, reg, R14, R12); db(op); modrm(2, reg, 4); sib(0, R14, R12); dd(uint32_t(disp));
    }
    void memSlot0F(uint8_t op2, int reg, int32_t disp, bool w) {
        rex(w, reg, R14, R12); db(0x0F); db(op2); modrm(2, reg, 4); sib(0, R14, R12); dd(uint32_t(disp));
    }
    void memReg(uint8_t op, int reg, int base, int32_t disp, bool w) { // [base+disp32]
        rex(w, reg, 0, base); db(op); modrm(2, reg, base); dd(uint32_t(disp));
    }
    void memReg0F(uint8_t op2, int reg, int base, int32_t disp, bool w) {
        rex(w, reg, 0, base); db(0x0F); db(op2); modrm(2, reg, base); dd(uint32_t(disp));
    }

    // ---- 通用指令 ----
    void movRR(int dst, int src) { rex(true, src, 0, dst); db(0x89); modrm(3, src, dst); }
    void movRI(int r, uint64_t imm) { rex(true, 0, 0, r); db(uint8_t(0xB8 | (r & 7))); dq(imm); }
    void aluRR(uint8_t op, int dst, int src) { rex(true, src, 0, dst); db(op); modrm(3, src, dst); }
    void aluRI8(uint8_t ext, int dst, int8_t imm) { rex(true, 0, 0, dst); db(0x83); modrm(3, ext, dst); db(uint8_t(imm)); }
    void aluRI32(uint8_t ext, int dst, int32_t imm) { rex(true, 0, 0, dst); db(0x81); modrm(3, ext, dst); dd(uint32_t(imm)); }
    void imulRR(int dst, int src) { rex(true, dst, 0, src); db(0x0F); db(0xAF); modrm(3, dst, src); }
    // 32 位形式：结果自动清零高 32 位，省掉 u32 的无符号 normalize
    void aluRR32(uint8_t op, int dst, int src) { rex(false, src, 0, dst); db(op); modrm(3, src, dst); }
    void movRI32(int reg, uint32_t v) { if (reg >= 8) db(0x41); db(uint8_t(0xB8 | (reg & 7))); dd(v); }
    void imulRR32(int dst, int src) { rex(false, dst, 0, src); db(0x0F); db(0xAF); modrm(3, dst, src); }
    void shiftCL32(uint8_t ext, int r) { rex(false, 0, 0, r); db(0xD3); modrm(3, ext, r); }
    void unaryF7(uint8_t ext, int r) { rex(true, 0, 0, r); db(0xF7); modrm(3, ext, r); }
    void incR(int r) { rex(true, 0, 0, r); db(0xFF); modrm(3, 0, r); }
    void decR(int r) { rex(true, 0, 0, r); db(0xFF); modrm(3, 1, r); }
    void shiftCL(uint8_t ext, int r) { rex(true, 0, 0, r); db(0xD3); modrm(3, ext, r); }
    // setcc 目标是 8 位寄存器：SI/DI/SP/BP（码 4..7）与 r8..r15 必须带 REX，
    // 否则 rm=6 被解释成 DH、rm=7 成 BH —— 会静默写错寄存器。
    void setcc(uint8_t cc, int r) {
        if (r >= 4) rex(false, 0, 0, r);
        db(0x0F); db(uint8_t(0x90 | cc)); modrm(3, 0, r);
    }
    void movzxRR(int dst, int src) { rex(true, dst, 0, src); db(0x0F); db(0xB6); modrm(3, dst, src); }
    void testR8(int a, int b) { db(0x84); modrm(3, b, a); }
    void jcc(uint8_t cc, int32_t rel) { db(0x0F); db(uint8_t(0x80 | cc)); dd(uint32_t(rel)); }
    void jmp(int32_t rel) { db(0xE9); dd(uint32_t(rel)); }
    void callR(int r) { rex(false, 0, 0, r); db(0xFF); modrm(3, 2, r); }
    void pushR(int r) { if (r >= 8) db(0x41); db(uint8_t(0x50 | (r & 7))); }
    void popR(int r) { if (r >= 8) db(0x41); db(uint8_t(0x58 | (r & 7))); }
    void ret() { db(0xC3); }
    void nop() { db(0x90); }

    // ---- SSE（只用 xmm0/xmm1） ----
    void sseRR(uint8_t pfx, uint8_t op2, int a, int b) { db(pfx); db(0x0F); db(op2); modrm(3, a, b); }
    void sseLoadSP(uint8_t pfx, uint8_t op2, int xmm) {
        db(pfx); rex(false, xmm, R13, R12); db(0x0F); db(op2); modrm(0, xmm, 4); sib(0, R13, R12);
    }
    void sseStoreSP(uint8_t pfx, uint8_t op2, int xmm) {
        db(pfx); rex(false, xmm, R13, R12); db(0x0F); db(op2); modrm(0, xmm, 4); sib(0, R13, R12);
    }
    void relocate(size_t at, int32_t rel) {
        v[at] = uint8_t(rel); v[at + 1] = uint8_t(rel >> 8);
        v[at + 2] = uint8_t(rel >> 16); v[at + 3] = uint8_t(rel >> 24);
    }
};

} // namespace jitx

using JitFn = void (*)(Thread*);

// ============================================================================
// JIT 运行期 helper（生成的原生码直接 call；语义与解释器逐条一致）
// ============================================================================
extern "C" {
inline void jitStackInit(Thread* t, uint32_t size, uint32_t scopeSize) {
    const uint64_t fb = t->frames.back().stackPtr;
    t->ensureStack(fb + size);
    t->stackPtr = fb;
    t->ensureScope(t->scopeDepth + scopeSize + 1);
    t->scope[t->scopeDepth] = fb;
    t->scopeDepth++;
}
inline void jitStackAlloc(Thread* t, uint64_t n) { t->ensureStack(t->stackPtr + n); t->stackPtr += n; }
inline void jitScopePush(Thread* t) {
    t->ensureScope(t->scopeDepth + 1);
    t->scope[t->scopeDepth] = t->stackPtr;
    t->scopeDepth++;
}
inline void jitScopePop(Thread* t) {
    // 与解释器一致：先取回本层 push 时记下的 sp，再减深度（顺序反了会差一位）
    if (t->scopeDepth > 0) {
        t->stackPtr = t->scopeBase();
        t->scopeDepth--;
    }
}
inline void jitNewHeap(Thread* t, uint32_t off, uint64_t size) {
    storeRaw(t->slot(off), reinterpret_cast<uint64_t>(new uint8_t[size ? size : 1]), 8);
}
inline void jitDelHeap(Thread* t, uint32_t off) { delete[] reinterpret_cast<uint8_t*>(loadRaw(t->slot(off), 8)); }
inline void jitGetAddrs(Thread* t) {
    pushT<uint64_t>(*t, reinterpret_cast<uint64_t>(t->base));
    pushT<uint64_t>(*t, reinterpret_cast<uint64_t>(&t->vm->module.sizeField));
    pushT<uint64_t>(*t, reinterpret_cast<uint64_t>(t));
    pushT<uint64_t>(*t, reinterpret_cast<uint64_t>(t->vm->mgr.get()));
}
inline void jitGetSystem(Thread* t) {
    uint64_t info = 1; // linux
#if defined(__aarch64__) || defined(_M_ARM64)
    info |= (2ULL << 16);
#elif defined(__riscv)
    info |= (3ULL << 16);
#else
    info |= (1ULL << 16);
#endif
    pushT<uint64_t>(*t, info);
}
inline void jitCout(Thread* t, uint32_t td) {
    if (td == TD_F32) { std::cout << static_cast<double>(popT<float>(*t)); return; }
    if (td == TD_F64) { std::cout << popT<double>(*t); return; }
    const uint8_t w = tdBytes(static_cast<uint8_t>(td));
    t->stackPtr -= w;
    uint64_t raw = loadRaw(t->stack + t->stackPtr, w);
    if (tdSigned(static_cast<uint8_t>(td)) && w < 8) raw = signExtend(raw, w);
    if (w == 1) std::cout << static_cast<char>(raw);
    else if (tdSigned(static_cast<uint8_t>(td))) std::cout << static_cast<long long>(static_cast<int64_t>(raw));
    else std::cout << static_cast<unsigned long long>(raw);
}
inline void jitSqrtLog(Thread* t, uint32_t td, uint32_t isLog) {
    double v;
    if (td == TD_F32) v = static_cast<double>(popT<float>(*t));
    else if (td == TD_F64) v = popT<double>(*t);
    else {
        const uint8_t w = tdBytes(static_cast<uint8_t>(td));
        t->stackPtr -= w;
        uint64_t raw = loadRaw(t->stack + t->stackPtr, w);
        if (tdSigned(static_cast<uint8_t>(td)) && w < 8) raw = signExtend(raw, w);
        v = tdSigned(static_cast<uint8_t>(td)) ? static_cast<double>(static_cast<int64_t>(raw)) : static_cast<double>(raw);
    }
    pushT<double>(*t, isLog ? std::log(v) : std::sqrt(v));
}
inline void jitCvt(Thread* t, uint32_t src, uint32_t dst) {
    long double v;
    if (tdFloat(static_cast<uint8_t>(src)))
        v = (src == TD_F32) ? static_cast<long double>(popT<float>(*t)) : static_cast<long double>(popT<double>(*t));
    else {
        const uint8_t w = tdBytes(static_cast<uint8_t>(src));
        t->stackPtr -= w;
        uint64_t raw = loadRaw(t->stack + t->stackPtr, w);
        if (tdSigned(static_cast<uint8_t>(src)) && w < 8) raw = signExtend(raw, w);
        v = tdSigned(static_cast<uint8_t>(src)) ? static_cast<long double>(static_cast<int64_t>(raw)) : static_cast<long double>(raw);
    }
    if (tdFloat(static_cast<uint8_t>(dst))) {
        if (dst == TD_F32) pushT<float>(*t, static_cast<float>(v));
        else pushT<double>(*t, static_cast<double>(v));
    } else {
        const uint8_t w = tdBytes(static_cast<uint8_t>(dst));
        t->ensureStack(t->stackPtr + w);
        storeRaw(t->stack + t->stackPtr, static_cast<uint64_t>(static_cast<int64_t>(v)), w);
        t->stackPtr += w;
    }
}
// 整数除/余：0 除得 0、MIN/-1 回绕 —— 语义与解释器一致，故不内联（原生 div 会 #DE）
inline void jitIntDiv(Thread* t, uint32_t td, uint32_t isRem) {
    // 除零在解释器里是异常（RAISE）；JIT 里没法把 C 栈 unwind 回字节码处理器，
    // 所以保持与解释器一致的**对外行为**：同样的 stderr + 退出码。
    // （含 try/catch 的函数不进 JIT，处理器栈为空时才可能走到这里。）
    bool zero = false;
    withIntType(static_cast<uint8_t>(td), [&]<typename T>() {
        T b = popT<T>(*t), a = popT<T>(*t);
        if (b == 0) { zero = true; return; }
        T r = 0;
        if constexpr (std::is_signed_v<T>) {
            if (a == std::numeric_limits<T>::min() && b == static_cast<T>(-1)) r = isRem ? 0 : a;
            else r = isRem ? static_cast<T>(a % b) : static_cast<T>(a / b);
        } else r = isRem ? static_cast<T>(a % b) : static_cast<T>(a / b);
        pushT<T>(*t, r);
    });
    if (zero) {
        std::fprintf(stderr, "jadeight: uncaught error: %s\n",
                     isRem ? "integer remainder by zero" : "integer division by zero");
        t->state.store(2);
        t->exitCode = 3;
        std::fflush(nullptr);
        std::_Exit(1);
    }
}
inline void jitNegFloat(Thread* t, uint32_t td) {
    if (td == TD_F32) pushT<float>(*t, -popT<float>(*t));
    else if (td == TD_F64) pushT<double>(*t, -popT<double>(*t));
}
inline void jitAtomic(Thread* t, uint32_t op, uint32_t td, uint32_t reg, uint32_t mode, uint32_t off) {
    uint8_t* addr = (mode == 0) ? t->slot(off) : reinterpret_cast<uint8_t*>(loadRaw(t->slot(off), 8));
    const uint8_t w = tdBytes(static_cast<uint8_t>(td));
    const uint8_t r = static_cast<uint8_t>(reg & 0x0F);
    if (op == OP_ATOMIC_LOAD) {
        t->regs[r] = (w == 4) ? std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).load()
                              : std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).load();
    } else if (op == OP_ATOMIC_STORE) {
        if (w == 4) std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).store(static_cast<uint32_t>(t->regs[r]));
        else std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).store(t->regs[r]);
    } else if (op == OP_ATOMIC_XCHG) {
        t->regs[r] = (w == 4) ? std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).exchange(static_cast<uint32_t>(t->regs[r]))
                              : std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).exchange(t->regs[r]);
    } else if (op == OP_ATOMIC_ADD) {
        t->regs[r] = (w == 4) ? std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).fetch_add(static_cast<uint32_t>(t->regs[r]))
                              : std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).fetch_add(t->regs[r]);
    } else if (op == OP_ATOMIC_CAS) {
        const uint64_t expected = popT<uint64_t>(*t);
        bool okFlag;
        if (w == 4) {
            uint32_t e = static_cast<uint32_t>(expected);
            okFlag = std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(addr)).compare_exchange_strong(e, static_cast<uint32_t>(t->regs[r]));
            t->regs[r] = e;
        } else {
            uint64_t e = expected;
            okFlag = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(addr)).compare_exchange_strong(e, t->regs[r]);
            t->regs[r] = e;
        }
        pushT<uint8_t>(*t, okFlag ? 1 : 0);
    }
}
inline void jitFfiCall(Thread* t, uint8_t idx, uint32_t argOff, uint32_t retOff) {
    if (externFn[idx].cif == nullptr) {
        // 解释器在这里 RAISE；JIT 无法 unwind 回字节码处理器，保持对外行为一致
        std::fprintf(stderr, "jadeight: uncaught error: unresolved extern function %u\n", unsigned(idx));
        t->state.store(2);
        t->exitCode = 3;
        std::fflush(nullptr);
        std::_Exit(1);
    }
    const ffi_cif* cif = externFn[idx].cif;
    void* avalue[64];
    uint8_t* ap = t->slot(argOff);
    for (unsigned i = 0; i < cif->nargs && i < 64; ++i) { avalue[i] = ap; ap += cif->arg_types[i]->size; }
    ffi_call(const_cast<ffi_cif*>(cif), reinterpret_cast<void (*)(void)>(externFn[idx].fn), t->slot(retOff), avalue);
}
inline void jitExternCall(Thread* t, const uint8_t* p) { jitFfiCall(t, p[1], rdLE<uint32_t>(p + 2), rdLE<uint32_t>(p + 6)); }
inline void jitDlReg(Thread* t, const uint8_t* p) {
    const uint32_t fnOff = rdLE<uint32_t>(p + 1), sigOff = rdLE<uint32_t>(p + 5), outOff = rdLE<uint32_t>(p + 9);
    void* fn = reinterpret_cast<void*>(loadRaw(t->slot(fnOff), 8));
    const int32_t idx = dlRegister(fn, reinterpret_cast<const char*>(t->slot(sigOff)));
    storeRaw(t->slot(outOff), static_cast<uint64_t>(static_cast<int64_t>(idx)), 8);
}
inline void jitDlCall(Thread* t, const uint8_t* p) {
    const uint32_t idxOff = rdLE<uint32_t>(p + 1), argOff = rdLE<uint32_t>(p + 5), retOff = rdLE<uint32_t>(p + 9);
    jitFfiCall(t, static_cast<uint8_t>(loadRaw(t->slot(idxOff), 8) & 0xFF), argOff, retOff);
}
inline void jitFuncAddr(Thread* t, uint32_t idx) {
    if (idx >= t->vm->module.funcCount()) { t->state.store(2); return; }
    pushT<uint64_t>(*t, reinterpret_cast<uint64_t>(t->base + t->vm->module.fn(static_cast<uint16_t>(idx)).entry));
}
// 用解释器跑一个函数体：frameFloor 让它在该函数顶层 RET 处停下并返回
inline void jitInterpretFunction(Thread* t, uint32_t idx) {
    const auto& f = t->vm->module.fn(static_cast<uint16_t>(idx));
    t->p = t->base + f.entry;
    const uint32_t savedFloor = t->frameFloor;
    t->frameFloor = static_cast<uint32_t>(t->frames.size());
    execute(*t);
    t->frameFloor = savedFloor;
}
// CALL_NATIVE：目标寄存器里是**原生入口**（JIT 编译产物）。同样压 VM 帧再调，
// 这样被调函数（无论来自 JIT_SUBMIT 还是 JIT_COMPILE）的 STACK_INIT/RET 语义一致。
inline void jitCallNativeImpl(Thread* t, uint32_t reg, uint32_t argOff, uint32_t retOff) {
    const uint64_t target = t->regs[reg & 0x0F];
    if (!target) { t->state.store(2); return; }
    const uint64_t sb = t->scopeBase();
    t->frames.push_back(Frame{t->p, t->stackPtr, t->scopeDepth, t->regs[14], t->regs[15],
                              t->regs[9], t->regs[10], t->regs[11], t->regs[12], t->regs[13], t->fnBase});
    t->regs[15] = reinterpret_cast<uint64_t>(t->stack + sb + argOff);
    t->regs[14] = reinterpret_cast<uint64_t>(t->stack + sb + retOff);
    reinterpret_cast<JitFn>(target)(t);
    const Frame fr = t->frames.back();
    t->frames.pop_back();
    t->stackPtr = fr.stackPtr;
    t->scopeDepth = fr.scopeDepth;
    t->regs[14] = fr.r14;
    t->regs[15] = fr.r15;
    t->fnBase = fr.fnBase;
}

// CALL / CALL_IND：压 VM 帧 → 调被调函数的 JIT 版本（没有就回退解释器）→ 弹帧还原
void jitCallImpl(Thread* t, uint32_t idx, uint32_t argOff, uint32_t retOff);

void jitCallIndImpl(Thread* t, uint32_t reg, uint32_t argOff, uint32_t retOff);
} // extern "C"

// ---- 寄存器分配层（jitreg.hpp）：必须在 extern "C" 之外包含（它有 STL/模板） ----
static inline void emitPrologue(jitx::Enc& e, JitFn* table);
static inline void emitEpilogue(jitx::Enc& e);
#include "jitreg.hpp"

// ============================================================================
// Jit：按函数编译 + 缓存 + 运行
// ============================================================================
// ============================================================================
// copy-and-patch：把「(opcode, TD, 小操作数)」的原生块预渲染成模板
// ============================================================================
// 模板里大操作数（立即数 / 槽偏移 / 跳转序号 / 字节码地址）先留 0，并记录它们的
// 字节位置（重定位）。位置不用手写：把该操作数置成全 1 再渲染一次，与基准渲染
// 取差，差异区间就是重定位位置，长度也顺带得到（全 1 渲染保证覆盖"值可能占到的
// 所有字节"，含符号扩展的情况）。编译一条指令 = memcpy 模板 + 写那几处重定位。
//
// kind: 0=原样读字节码  1=跳转序号→disp32  2=字节码绝对地址  3=读字节码并按符号扩展
struct JitOpnd { uint8_t off, width, kind; };
struct JitPlan { uint8_t n; JitOpnd o[5]; };

static inline const JitPlan* jitPlanFor(uint8_t op) {
    static const JitPlan kNone{0, {}};
    static const JitPlan kJmp{1, {{1, 4, 1}}};
    static const JitPlan kCall{3, {{1, 2, 0}, {3, 4, 0}, {7, 4, 0}}};
    static const JitPlan kCallInd{2, {{2, 4, 0}, {6, 4, 0}}};
    static const JitPlan kStMove{1, {{1, 4, 0}}};
    static const JitPlan kStInit{2, {{1, 4, 0}, {5, 4, 0}}};
    static const JitPlan kStAlloc{1, {{1, 8, 0}}};
    static const JitPlan kMovi{1, {{3, 0, 3}}};      // width 由 TD 决定
    static const JitPlan kPushImm{1, {{2, 0, 3}}};
    static const JitPlan kMem{1, {{4, 4, 0}}};       // LOAD/STORE/ATOMIC 的槽偏移
    static const JitPlan kLea{1, {{2, 4, 0}}};
    static const JitPlan kNewHeap{2, {{1, 4, 0}, {5, 8, 0}}};
    static const JitPlan kDelHeap{1, {{1, 4, 0}}};
    static const JitPlan kNewArray{2, {{9, 4, 0}, {1, 8, 0}}};
    static const JitPlan kMemcpy{5, {{1, 1, 0}, {2, 8, 0}, {10, 1, 0}, {11, 8, 0}, {19, 8, 0}}};
    static const JitPlan kOne8{1, {{1, 1, 0}}};      // SQRT/LOG/COUT
    static const JitPlan kCvt{2, {{1, 1, 0}, {2, 1, 0}}};
    static const JitPlan kBcAddr{1, {{0, 8, 2}}};
    static const JitPlan kJitSub{2, {{1, 2, 0}, {3, 4, 0}}};
    static const JitPlan kFuncAddr{1, {{1, 2, 0}}};
    static const JitPlan kTspawn{3, {{1, 2, 0}, {3, 4, 0}, {7, 4, 0}}};
    static const JitPlan kTjoin{1, {{1, 4, 0}}};
    static const JitPlan kPspawn{2, {{1, 2, 0}, {3, 4, 0}}};
    static const JitPlan kPwait{2, {{1, 4, 0}, {5, 4, 0}}};
    static const JitPlan kPshare{2, {{1, 8, 0}, {9, 4, 0}}};
    static const JitPlan kJitCompile{3, {{1, 4, 0}, {5, 4, 0}, {9, 4, 0}}};
    static const JitPlan kCallNative{2, {{2, 4, 0}, {6, 4, 0}}};
    switch (op) {
        case OP_NOP: case OP_HALT: case OP_RET: case OP_TRAP:
        case OP_SCOPE_PUSH: case OP_SCOPE_POP: case OP_GET_ADDRS: case OP_GET_SYSTEM:
        case OP_THREAD_EXIT: case OP_THREAD_YIELD: case OP_PROC_EXIT:
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_REM: case OP_NEG:
        case OP_SHL: case OP_SHR: case OP_AND: case OP_OR: case OP_XOR: case OP_NOT:
        case OP_CMP: case OP_MOV: case OP_PUSH_REG: case OP_POP_REG:
            return &kNone;
        case OP_JMP: case OP_BRANCH: return &kJmp;
        case OP_CALL: return &kCall;
        case OP_CALL_IND: return &kCallInd;
        case OP_STACK_MOVE: return &kStMove;
        case OP_STACK_INIT: return &kStInit;
        case OP_STACK_ALLOC: return &kStAlloc;
        case OP_MOVI: return &kMovi;
        case OP_PUSH_IMM: return &kPushImm;
        case OP_LOAD: case OP_STORE:
        case OP_ATOMIC_LOAD: case OP_ATOMIC_STORE: case OP_ATOMIC_XCHG:
        case OP_ATOMIC_CAS: case OP_ATOMIC_ADD: return &kMem;
        case OP_LEA: return &kLea;
        case OP_NEW_HEAP: return &kNewHeap;
        case OP_DEL_HEAP: case OP_FREE_ARRAY: return &kDelHeap;
        case OP_NEW_ARRAY: return &kNewArray;
        case OP_MEMCPY: return &kMemcpy;
        case OP_SQRT: case OP_LOG: case OP_COUT: return &kOne8;
        case OP_CVT: return &kCvt;
        case OP_EXTERN_CALL: case OP_DL_REG: case OP_DL_CALL: return &kBcAddr;
        case OP_JIT_SUBMIT: return &kJitSub;
        case OP_JIT_COMPILE: return &kJitCompile;
        case OP_CALL_NATIVE: return &kCallNative;
        case OP_FUNC_ADDR: return &kFuncAddr;
        case OP_THREAD_SPAWN: return &kTspawn;
        case OP_THREAD_JOIN: case OP_THREAD_SELF: return &kTjoin;
        case OP_PROC_SPAWN: return &kPspawn;
        case OP_PROC_WAIT: return &kPwait;
        case OP_PROC_SELF: return &kTjoin;
        case OP_PROC_SHARE: return &kPshare;
        default: return nullptr;   // JMP_IND 等：不支持模板 → 走直接发射/整函数回退
    }
}

// 模板键：opcode + 所有会被编进字节里的"小操作数"（TD/寄存器/mode/比较子操作）。
// 大操作数不进键 —— 它们由重定位在实例化时写入。
static inline uint32_t jitKeyOf(const uint8_t* p) {
    const uint8_t op = p[0];
    uint32_t k = op;
    switch (op) {
        case OP_MOVI: case OP_PUSH_REG: case OP_POP_REG: case OP_LOAD: case OP_STORE:
        case OP_ATOMIC_LOAD: case OP_ATOMIC_STORE: case OP_ATOMIC_XCHG:
        case OP_ATOMIC_CAS: case OP_ATOMIC_ADD:
            k |= (uint32_t)p[1] << 8 | (uint32_t)(p[2] & 0x0F) << 16 | (uint32_t)(p[3] & 3) << 20;
            break;
        case OP_MOV:
            k |= (uint32_t)(p[1] & 0x0F) << 16 | (uint32_t)(p[2] & 0x0F) << 20;
            break;
        case OP_CALL_IND: case OP_CALL_NATIVE:
            k |= (uint32_t)(p[1] & 0x0F) << 16;
            break;
        case OP_CMP:
            k |= (uint32_t)(p[1] & 7) << 8 | (uint32_t)p[2] << 16;
            break;
        case OP_LEA:
            k |= (uint32_t)(p[1] & 3) << 8;
            break;
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_REM: case OP_NEG:
        case OP_SHL: case OP_SHR: case OP_AND: case OP_OR: case OP_XOR: case OP_NOT:
        case OP_SQRT: case OP_LOG: case OP_COUT: case OP_PUSH_IMM:
            k |= (uint32_t)p[1] << 8;
            break;
        default: break;
    }
    return k;
}

using namespace jitx;

class Jit {
public:
    explicit Jit(VM* vm) : vm_(vm), cacheN_(vm->module.funcCount()),
                           cache_(std::make_unique<std::atomic<JitFn>[]>(cacheN_ ? cacheN_ : 1)) {
        useTpl_ = (std::getenv("JIT_NO_TEMPLATES") == nullptr);
        for (uint32_t i = 0; i < cacheN_; ++i) cache_[i].store(kUninit(), std::memory_order_relaxed);
    }
    ~Jit() { for (auto& b : chunks_) munmap(b.first, b.second); }
    Jit(const Jit&) = delete;
    Jit& operator=(const Jit&) = delete;

    // 取（必要时编译）某函数的原生入口；编译失败返回 nullptr。
    // 热路径（每次 CALL）是无锁的：一条 acquire 载入直接命中已编译结果，
    // 只有首次才落到编译临界区。
    JitFn get(uint32_t funcIdx) {
        if (funcIdx >= cacheN_) return nullptr;
        JitFn f = cache_[funcIdx].load(std::memory_order_acquire);
        if (f != kUninit() && f != kCompiling()) return f;
        return compileSlow(funcIdx);
    }
    [[nodiscard]] bool isCompiled(uint32_t funcIdx) {
        if (funcIdx >= cacheN_) return false;
        JitFn f = cache_[funcIdx].load(std::memory_order_acquire);
        return f != kUninit() && f != kCompiling() && f != nullptr;
    }
    // 编译"任意一串字节码"（blob）：按内容哈希缓存，命中且字节一致就直接复用。
    // 字节码会被拷贝留存 —— 产物里的 EXTERN_CALL/DL_* 把这段地址当立即数用，原件可以随便释放。
    JitFn compileBlob(const uint8_t* bc, uint32_t size) {
        if (!bc || size == 0) return nullptr;
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < size; ++i) { h ^= bc[i]; h *= 1099511628211ull; }
        h ^= size;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = blobCache_.find(h);
        if (it != blobCache_.end() && it->second.size == size &&
            std::memcmp(it->second.bytes.data(), bc, size) == 0)
            return it->second.fn;
        blobs_.emplace_back(bc, bc + size);          // 留存
        const uint8_t* keep = blobs_.back().data();
        std::unique_ptr<JitFn[]> table(new JitFn[size + 2]);
        std::vector<uint8_t> code;
        std::vector<uint32_t> blockOff;
        JitFn fn = nullptr;
        if (compile(keep, size, code, blockOff, table.get())) {
            fn = publish(code, blockOff, table.get());
            if (fn) tables_.push_back(std::move(table));
        }
        blobCache_[h] = BlobEntry{size, blobs_.back(), fn};
        return fn;
    }

    // 自检：同一函数分别走「模板(copy-and-patch)」与「直接发射」两条路径编译，
    // 逐字节比对产物 + 块起点表。两者必须完全一致 —— 这是重定位没写错的强保证。
    bool verifyTemplates() {
        for (uint32_t fi = 0; fi < vm_->module.funcCount(); ++fi) {
            const auto& f = vm_->module.fn(static_cast<uint16_t>(fi));
            std::unique_ptr<JitFn[]> ta(new JitFn[f.size + 2]);
            JitFn* tb = ta.get();   // 必须用同一张表：序言里 mov r15,<表基址> 是嵌入的立即数
            std::vector<uint8_t> a, b;
            std::vector<uint32_t> oa, ob;
            useTpl_ = true;
            const bool ok1 = compile(vm_->module.code() + f.entry, f.size, a, oa, ta.get());
            useTpl_ = false;
            const bool ok2 = compile(vm_->module.code() + f.entry, f.size, b, ob, tb);
            useTpl_ = true;
            if (ok1 != ok2) return false;
            if (ok1 && (a != b || oa != ob)) return false;
        }
        return true;
    }

    // 顶层运行：有原生码就原生跑，否则解释器
    void run(Thread* t, uint32_t funcIdx) {
        JitFn f = get(funcIdx);
        if (t->state.load() != 0) return;
        if (f) f(t);
        else execute(*t);
        if (t->state.load() == 0) t->state.store(1);
    }

private:
    // 三个哨兵态：未尝试 / 正在编译 / 编译失败（nullptr）
    static JitFn kSent(uintptr_t v) { return reinterpret_cast<JitFn>(v); }
    static JitFn kUninit() { return kSent(1); }
    static JitFn kCompiling() { return kSent(2); }

    VM* vm_;
    std::mutex mu_; // 只保护首次编译
    uint32_t cacheN_ = 0;
    std::unique_ptr<std::atomic<JitFn>[]> cache_;
    std::vector<std::unique_ptr<JitFn[]>> tables_; // 各函数的「序号→块地址」表
    // ---- copy-and-patch 模板 ----
    bool useTpl_ = true;        // 关掉可退回纯直接发射（用于模板/直接两条路径的等价性验证）
    bool templating_ = false;   // 正在渲染模板（此时字节码地址是占位值）
    uint64_t tplBcVal_ = 0;     // 渲染模板时"字节码地址"操作数用的值（基准 0 / 哨兵全 1）
    struct TplReloc { uint32_t at; uint8_t width, arg; };
    struct Tpl { std::vector<uint8_t> bytes; std::vector<TplReloc> relocs; };
    std::unordered_map<uint32_t, Tpl> tpl_;
    struct BlobEntry { uint32_t size; std::vector<uint8_t> bytes; JitFn fn; };
    std::unordered_map<uint64_t, BlobEntry> blobCache_;
    std::vector<std::vector<uint8_t>> blobs_;   // 留存 blob 原件（供 helper 读操作数）

    // 取（必要时生成）一条指令的模板
    const Tpl& templateFor(const uint8_t* p) {
        const uint32_t key = jitKeyOf(p);
        auto it = tpl_.find(key);
        if (it != tpl_.end()) return it->second;

        const JitPlan& plan = *jitPlanFor(p[0]);
        const uint32_t ilen = instrLen(p);
        uint8_t synth[32];
        std::memset(synth, 0, sizeof(synth));
        std::memcpy(synth, p, ilen);
        auto opndWidth = [&](const JitOpnd& o) -> uint8_t {
            return o.width ? o.width : static_cast<uint8_t>(tdBytes(synth[1]));
        };
        // 基准渲染：大操作数全 0
        for (uint8_t k = 0; k < plan.n; ++k) {
            const JitOpnd& o = plan.o[k];
            if (o.kind == 1) { for (int i = 0; i < 4; ++i) synth[o.off + i] = 0; }
            else if (o.kind == 2) { /* 由 tplBcVal_ 控制 */ }
            else { const uint8_t w = opndWidth(o); for (uint8_t i = 0; i < w; ++i) synth[o.off + i] = 0; }
        }
        Tpl t;
        templating_ = true;
        tplBcVal_ = 0;
        {
            Enc e;
            e.v.reserve(192);
            if (!emitOne(synth, e, nullptr, 0, 0)) return tpl_.emplace(key, Tpl{}).first->second;
            t.bytes = std::move(e.v);
        }
        // 逐个操作数：置成全 1 再渲染，与基准取差 → 重定位位置与长度
        for (uint8_t k = 0; k < plan.n; ++k) {
            const JitOpnd& o = plan.o[k];
            if (o.kind == 1) { for (int i = 0; i < 4; ++i) synth[o.off + i] = 0xFF; }
            else if (o.kind == 2) tplBcVal_ = ~0ull;
            else { const uint8_t w = opndWidth(o); for (uint8_t i = 0; i < w; ++i) synth[o.off + i] = 0xFF; }
            Enc e2;
            e2.v.reserve(192);
            const uint32_t jmpSentinel = (o.kind == 1) ? 0x0FFFFFFFu : 0u;
            if (!emitOne(synth, e2, nullptr, 0, (o.kind == 1) ? jmpSentinel : 0)) return tpl_.emplace(key, Tpl{}).first->second;
            uint32_t at = UINT32_MAX, len = 0;
            const size_t n = t.bytes.size() < e2.v.size() ? t.bytes.size() : e2.v.size();
            for (size_t j = 0; j < n; ++j)
                if (t.bytes[j] != e2.v[j]) { if (at == UINT32_MAX) at = static_cast<uint32_t>(j); len = static_cast<uint32_t>(j - at + 1); }
            if (at != UINT32_MAX && len) t.relocs.push_back({at, static_cast<uint8_t>(len), k});
            // 还原
            if (o.kind == 1) { for (int i = 0; i < 4; ++i) synth[o.off + i] = 0; }
            else if (o.kind == 2) tplBcVal_ = 0;
            else { const uint8_t w = opndWidth(o); for (uint8_t i = 0; i < w; ++i) synth[o.off + i] = 0; }
        }
        templating_ = false;
        return tpl_.emplace(key, std::move(t)).first->second;
    }
    std::vector<std::pair<void*, size_t>> chunks_; // 可执行 arena 的 mmap 块
    bool rwx_ = false;           // arena 是否本身就是可执行可写（免 mprotect）
    size_t nextChunk_ = 8u << 10; // 下一块 arena 的字节数（自适应增长）
    uint8_t* arena_ = nullptr;   // 当前块里的空闲起点
    size_t arenaLeft_ = 0;       // 当前块剩余字节

    JitFn compileSlow(uint32_t funcIdx) {
        std::lock_guard<std::mutex> lk(mu_);
        JitFn f = cache_[funcIdx].load(std::memory_order_relaxed);
        if (f != kUninit() && f != kCompiling()) return f;
        cache_[funcIdx].store(kCompiling(), std::memory_order_release);
        std::vector<uint8_t> code;
        std::vector<uint32_t> blockOff;
        // 序号表容量上界：每条指令 ≥ 1 字节，所以指令数 ≤ 字节码长度
        const auto& fdesc = vm_->module.fn(funcIdx);
        // 不清零：编译过程会把 [0..指令数] 全部写上，其余槽不会被读
        std::unique_ptr<JitFn[]> table(new JitFn[static_cast<size_t>(fdesc.size) + 2]);
        JitFn fn = nullptr;
        const bool ok = compile(vm_->module.code() + fdesc.entry, fdesc.size, code, blockOff, table.get());
        if (ok) fn = publish(code, blockOff, table.get());
        if (ok) tables_.push_back(std::move(table)); // 表要被运行期读到，保活
        cache_[funcIdx].store(fn, std::memory_order_release);
        return fn;
    }

    // 编译产物放进「可执行 arena」：一次 mmap 一大块，之后按页 bump 分配，
    // 每个函数只花一次 mprotect（而不是 mmap+mprotect 两次系统调用）。
    // 实测编译耗时与字节码长度基本无关 → 瓶颈就在系统调用，这个改法把固定成本砍掉一半以上。
    static size_t pageSz() {
        static const size_t p = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        return p;
    }
    static size_t roundUp(size_t n) { const size_t pg = pageSz(); return (n + pg - 1) & ~(pg - 1); }

    JitFn publish(std::vector<uint8_t>& code, std::vector<uint32_t>& blockOff, JitFn* table) {
        const size_t len = code.size();
        // RWX 时不需要 mprotect → 函数紧挨着放（按页取整会让每个小函数吃掉 4 KiB，
        // 连带 MAP_POPULATE 的预触页开销也翻几倍）；只有回退 W^X 时才必须页对齐。
        const size_t need = rwx_ ? len : roundUp(len);
        if (need == 0) return nullptr;
        if (arenaLeft_ < need) {
            // 块大小自适应：首块 8 KiB（预触页便宜），之后倍增到 128 KiB 封顶。
            // MAP_POPULATE 一次性预触这一块的所有页，之后每个函数既不缺页也不再 mprotect。
            const size_t want = nextChunk_;
            const size_t chunk = need > want ? need : want;
            if (nextChunk_ < (128u << 10)) nextChunk_ = (nextChunk_ * 2 > (128u << 10)) ? (128u << 10) : nextChunk_ * 2;
            // 先试 RWX + MAP_POPULATE：一次 mmap 预触页，之后每个函数只花一次 memcpy，
            // 省掉 per-function mprotect（实测那是 publish 的大头）。
            void* m = mmap(nullptr, chunk, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
            rwx_ = (m != MAP_FAILED);
            if (m == MAP_FAILED) { // 内核禁止 RWX（PaX/SELinux 等）→ 回退 W^X
                m = mmap(nullptr, chunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (m == MAP_FAILED) return nullptr;
            }
            chunks_.emplace_back(m, chunk);
            arena_ = static_cast<uint8_t*>(m);
            arenaLeft_ = chunk;
        }
        uint8_t* dst = arena_;
        (void)0;
        // 先按「最终地址」填序号表：跳转运行期才查表，所以这里填完即可，无需改代码字节
        for (size_t i = 0; i < blockOff.size(); ++i)
            table[i] = reinterpret_cast<JitFn>(dst + blockOff[i]);
        std::memcpy(dst, code.data(), len);
        if (!rwx_ && mprotect(dst, need, PROT_READ | PROT_EXEC) != 0) return nullptr;
        arena_ += need;
        arenaLeft_ -= need;
        return reinterpret_cast<JitFn>(dst);
    }

    bool compile(const uint8_t* fnStart, uint32_t fnSize, std::vector<uint8_t>& out,
                 std::vector<uint32_t>& blockOff, JitFn* table);
    bool emitOne(const uint8_t* p, jitx::Enc& e, const std::vector<uint32_t>* idxToBcOff,
                 uint32_t nInsn, uint32_t jmpIdxOverride);
};

// 调用：JIT 与解释器可互相调用。JIT 代码里的 RET 等价于原生 ret，
// 所以这里统一负责压帧 / 弹帧还原。
extern "C" inline void jitCallImpl(Thread* t, uint32_t idx, uint32_t argOff, uint32_t retOff) {
    const save& m = t->vm->module;
    if (idx >= m.funcCount()) { t->state.store(2); return; }
    const auto& fn = m.fn(static_cast<uint16_t>(idx));
    const uint64_t sb = t->scopeBase();
    t->frames.push_back(Frame{t->p, t->stackPtr, t->scopeDepth, t->regs[14], t->regs[15],
                              t->regs[9], t->regs[10], t->regs[11], t->regs[12], t->regs[13], t->fnBase});
    t->regs[15] = reinterpret_cast<uint64_t>(t->stack + sb + argOff);
    t->regs[14] = reinterpret_cast<uint64_t>(t->stack + sb + retOff);
    t->fnBase = fn.entry;
    JitFn nf = t->vm->jit ? t->vm->jit->get(idx) : nullptr;
    if (nf) nf(t);
    else jitInterpretFunction(t, idx);
    const Frame fr = t->frames.back();
    t->frames.pop_back();
    t->stackPtr = fr.stackPtr;
    t->scopeDepth = fr.scopeDepth;
    t->regs[14] = fr.r14;
    t->regs[15] = fr.r15;
    t->fnBase = fr.fnBase;
}

extern "C" inline void jitCallIndImpl(Thread* t, uint32_t reg, uint32_t argOff, uint32_t retOff) {
    const uint64_t target = t->regs[reg & 0x0F];
    const save& m = t->vm->module;
    uint32_t idx = UINT32_MAX;
    const char* tb = reinterpret_cast<const char*>(t->base);
    for (uint16_t i = 0; i < m.funcCount(); ++i)
        if (tb + m.fn(i).entry == reinterpret_cast<const char*>(target)) { idx = i; break; }
    if (idx == UINT32_MAX) { t->state.store(2); return; }
    jitCallImpl(t, idx, argOff, retOff);
}

// ============================================================================
// 编译一个函数
// ============================================================================

// ============================================================================
// 单条指令的原生发射（模板渲染与正常编译共用同一份逻辑 —— 不能有两份真相）
// ============================================================================
using namespace jitx;
static inline void emitEpilogue(Enc& e) {
    e.popR(R15); e.popR(R14); e.popR(R13); e.popR(R12); e.popR(RBX); e.ret();
}
static inline void emitPrologue(jitx::Enc& e, JitFn* table) {
    e.pushR(RBX); e.pushR(R12); e.pushR(R13); e.pushR(R14); e.pushR(R15);
    e.movRI(R15, reinterpret_cast<uint64_t>(table));   // r15 = 序号→块地址表基址
    e.movRR(RBX, RDI);
    // reloadSP + reloadScope 内联（与 emitOne 里的 resync 等价）
    e.memRBX(0x8B, R12, jito::T_STACK, true);
    e.memRBX(0x8B, R13, jito::T_SP, true);
    e.memRBX(0x8B, RAX, jito::T_SD, false);
    e.rex(false, R14, 0, R14); e.db(0x31); e.modrm(3, R14, R14);
    e.db(0x85); e.modrm(3, RAX, RAX);
    e.db(0x74); const size_t jzAt = e.n(); e.db(0);
    e.memRBX(0x8B, RCX, jito::T_SCOPE, true);
    e.rex(true, R14, RAX, RCX); e.db(0x8B); e.modrm(1, R14, 4); e.sib(3, RAX, RCX); e.db(0xF8);
    e.v[jzAt] = static_cast<uint8_t>(e.n() - (jzAt + 1));
}

inline bool Jit::emitOne(const uint8_t* p, jitx::Enc& e, const std::vector<uint32_t>* idxToBcOff,
                         uint32_t nInsn, uint32_t jmpIdxOverride) {
    // 跳转目标序号：正常编译查表；模板渲染时用 override（0=基准，巨大值=哨兵）
    auto targetIdx = [&](uint32_t bcTarget) -> uint32_t {
        if (jmpIdxOverride != UINT32_MAX) return jmpIdxOverride;
        auto it = std::lower_bound(idxToBcOff->begin(), idxToBcOff->end(), bcTarget);
        if (it != idxToBcOff->end() && *it == bcTarget) return static_cast<uint32_t>(it - idxToBcOff->begin());
        return nInsn;
    };
    auto jmpIndex = [&](uint32_t idx) {   // 以序号为索引的 computed-goto：jmp qword ptr [r15 + idx*8]
        e.rex(false, 0, 0, R15); e.db(0xFF); e.modrm(2, 4, R15); e.dd(idx * 8u);
    };

    auto spAdd = [&](int32_t d) {
        if (d > 0) e.aluRI8(0, R13, static_cast<int8_t>(d));
        else if (d < 0) e.aluRI8(5, R13, static_cast<int8_t>(-d));
    };
    // 从 [r12+r13] 取值到 reg（按 td 符号扩展）
    auto loadSP = [&](int reg, uint8_t td) {
        switch (tdBytes(td)) {
            case 1: if (tdSigned(td)) e.memSP0F(0xBE, reg, true); else e.memSP0F(0xB6, reg, true); break;
            case 2: if (tdSigned(td)) e.memSP0F(0xBF, reg, true); else e.memSP0F(0xB7, reg, true); break;
            case 4: if (tdSigned(td)) e.memSP(0x63, reg, true); else e.memSP(0x8B, reg, false); break;
            default: e.memSP(0x8B, reg, true); break;
        }
    };
    auto storeSPFromRAX = [&](uint8_t w) {
        switch (w) {
            case 1: e.memSP(0x88, RAX, false); break;
            case 2: e.db(0x66); e.memSP(0x89, RAX, false); break;
            case 4: e.memSP(0x89, RAX, false); break;
            default: e.memSP(0x89, RAX, true); break;
        }
    };
    auto pushRAX = [&](uint8_t w) { storeSPFromRAX(w); spAdd(static_cast<int32_t>(w)); };

    auto sync = [&]() {
        e.memRBX(0x89, R12, jito::T_STACK, true);
        e.memRBX(0x89, R13, jito::T_SP, true);
    };
    auto reloadScope = [&]() {
        // r14 = scopeDepth ? scope[scopeDepth-1] : 0（函数刚进入时 scope 还是空的）
        e.memRBX(0x8B, RAX, jito::T_SD, false);                              // mov eax, [rbx+scopeDepth]
        e.rex(false, R14, 0, R14); e.db(0x31); e.modrm(3, R14, R14);         // xor r14d, r14d
        e.db(0x85); e.modrm(3, RAX, RAX);                                    // test eax, eax
        e.db(0x74); const size_t jzAt = e.n(); e.db(0);                      // jz skip
        e.memRBX(0x8B, RCX, jito::T_SCOPE, true);                            // mov rcx, [rbx+scope]
        e.rex(true, R14, RAX, RCX); e.db(0x8B); e.modrm(1, R14, 4); e.sib(3, RAX, RCX); e.db(0xF8);
        e.v[jzAt] = static_cast<uint8_t>(e.n() - (jzAt + 1));                // skip:
    };
    auto resync = [&]() {
        e.memRBX(0x8B, R12, jito::T_STACK, true);
        e.memRBX(0x8B, R13, jito::T_SP, true);
        reloadScope();
    };
    auto reloadSP = [&]() {
        e.memRBX(0x8B, R12, jito::T_STACK, true);
        e.memRBX(0x8B, R13, jito::T_SP, true);
    };
    // 调用 helper：rdi = Thread*，其后按 SysV 传参（最多 5 个）。
    // scopeMayChange 只有 STACK_INIT / SCOPE_* / CALL / CALL_IND 需要 true ——
    // 省掉其余 helper 调用后重建 r14 的几条指令。r12/r13 必须无条件重载：
    // helper 可能扩容搬迁数据栈，或改动 stackPtr。
    auto callHelper = [&](void* fn, std::initializer_list<uint64_t> args, bool scopeMayChange = false) {
        sync();
        e.movRR(RDI, RBX);
        static const int argRegs[5] = {RSI, RDX, RCX, R8, R9};
        int i = 0;
        for (uint64_t a : args) { if (i < 5) e.movRI(argRegs[i], a); ++i; }
        e.movRI(RAX, reinterpret_cast<uint64_t>(fn));
        e.callR(RAX);
        if (scopeMayChange) resync();
        else reloadSP();
    };
    auto callHelperP = [&](void* fn, const uint8_t* bc) {
        sync();
        e.movRR(RDI, RBX);
        e.movRI(RSI, templating_ ? tplBcVal_ : reinterpret_cast<uint64_t>(bc));
        e.movRI(RAX, reinterpret_cast<uint64_t>(fn));
        e.callR(RAX);
        reloadSP();
    };
    auto epilogue = [&]() { e.popR(R15); e.popR(R14); e.popR(R13); e.popR(R12); e.popR(RBX); e.ret(); };

    const uint8_t op = p[0];
    switch (op) {
            case OP_NOP: e.nop(); break;
            case OP_HALT:
                callHelper(reinterpret_cast<void*>(+[](Thread* t) { t->state.store(1); }), {});
                epilogue(); break;
            case OP_RET: epilogue(); break;
            case OP_TRAP:
                callHelper(reinterpret_cast<void*>(+[](Thread* t) { t->state.store(2); t->exitCode = 1; }), {});
                epilogue(); break;
            case OP_JMP: // 无条件：查表跳到目标块
                jmpIndex(targetIdx(rdLE<uint32_t>(p + 1)));
                break;
            case OP_BRANCH: {
                spAdd(-1);
                e.memSP0F(0xB6, RAX, true);   // movzx eax, byte [r12+r13]
                e.testR8(RAX, RAX);
                e.db(0x74); e.db(7);          // jz +7：跳过下面那条 7 字节间接跳转
                jmpIndex(targetIdx(rdLE<uint32_t>(p + 1)));   // 条件成立 → 目标块
                break;                        // 否则直接落到下一块（拼接，无需跳转）
            }
            case OP_STACK_MOVE: e.aluRI32(5, R13, static_cast<int32_t>(rdLE<uint32_t>(p + 1))); break;
            case OP_STACK_INIT: callHelper(reinterpret_cast<void*>(+jitStackInit), {rdLE<uint32_t>(p + 1), rdLE<uint32_t>(p + 5)}, true); break;
            case OP_STACK_ALLOC: callHelper(reinterpret_cast<void*>(+jitStackAlloc), {rdLE<uint64_t>(p + 1)}); break;
            case OP_SCOPE_PUSH: callHelper(reinterpret_cast<void*>(+jitScopePush), {}, true); break;
            case OP_SCOPE_POP: callHelper(reinterpret_cast<void*>(+jitScopePop), {}, true); break;

            case OP_MOVI: {
                const uint8_t td = p[1], r = static_cast<uint8_t>(p[2] & 0x0F);
                const uint8_t w = tdBytes(td);
                uint64_t v = loadRaw(p + 3, w);
                if (!tdFloat(td) && !tdPtr(td) && tdSigned(td) && w < 8) v = signExtend(v, w);
                e.movRI(RAX, v);
                e.memRBX(0x89, RAX, jito::T_REGS + static_cast<int32_t>(r) * 8, true);
                break;
            }
            case OP_MOV: {
                const uint8_t dst = static_cast<uint8_t>(p[1] & 0x0F), src = static_cast<uint8_t>(p[2] & 0x0F);
                e.memRBX(0x8B, RAX, jito::T_REGS + static_cast<int32_t>(src) * 8, true);
                e.memRBX(0x89, RAX, jito::T_REGS + static_cast<int32_t>(dst) * 8, true);
                break;
            }
            case OP_PUSH_REG: {
                const uint8_t td = p[1], r = static_cast<uint8_t>(p[2] & 0x0F);
                e.memRBX(0x8B, RAX, jito::T_REGS + static_cast<int32_t>(r) * 8, true);
                pushRAX(tdBytes(td));
                break;
            }
            case OP_POP_REG: {
                const uint8_t td = p[1], r = static_cast<uint8_t>(p[2] & 0x0F);
                spAdd(-static_cast<int32_t>(tdBytes(td)));
                loadSP(RAX, td);
                e.memRBX(0x89, RAX, jito::T_REGS + static_cast<int32_t>(r) * 8, true);
                break;
            }
            case OP_PUSH_IMM: {
                const uint8_t td = p[1];
                const uint8_t w = tdBytes(td);
                uint64_t v = loadRaw(p + 2, w);
                if (!tdFloat(td) && !tdPtr(td) && tdSigned(td) && w < 8) v = signExtend(v, w);
                e.movRI(RAX, v);
                pushRAX(w);
                break;
            }
            case OP_LOAD: {
                const uint8_t td = p[1], r = static_cast<uint8_t>(p[2] & 0x0F), mode = p[3];
                const uint32_t off = rdLE<uint32_t>(p + 4);
                if (!tdValid(td)) return false;
                const uint8_t w = tdBytes(td);
                if (mode == 1) e.memSlot(0x8B, R11, static_cast<int32_t>(off), true); // r11 = 指针
                auto src = [&](uint8_t o, int reg, bool ww) {
                    if (mode == 0) e.memSlot(o, reg, static_cast<int32_t>(off), ww);
                    else e.memReg(o, reg, R11, 0, ww);
                };
                auto src0F = [&](uint8_t o2, int reg, bool ww) {
                    if (mode == 0) e.memSlot0F(o2, reg, static_cast<int32_t>(off), ww);
                    else e.memReg0F(o2, reg, R11, 0, ww);
                };
                if (tdFloat(td)) src(0x8B, RAX, w == 8);
                else if (w == 1) src0F(tdSigned(td) ? 0xBE : 0xB6, RAX, true);
                else if (w == 2) src0F(tdSigned(td) ? 0xBF : 0xB7, RAX, true);
                else if (w == 4) { if (tdSigned(td)) src(0x63, RAX, true); else src(0x8B, RAX, false); }
                else src(0x8B, RAX, true);
                e.memRBX(0x89, RAX, jito::T_REGS + static_cast<int32_t>(r) * 8, true);
                break;
            }
            case OP_STORE: {
                const uint8_t td = p[1], r = static_cast<uint8_t>(p[2] & 0x0F), mode = p[3];
                const uint32_t off = rdLE<uint32_t>(p + 4);
                if (!tdValid(td)) return false;
                const uint8_t w = tdBytes(td);
                e.memRBX(0x8B, RAX, jito::T_REGS + static_cast<int32_t>(r) * 8, true);
                if (mode == 1) e.memSlot(0x8B, R11, static_cast<int32_t>(off), true);
                auto dst = [&](uint8_t o, bool ww) {
                    if (mode == 0) e.memSlot(o, RAX, static_cast<int32_t>(off), ww);
                    else e.memReg(o, RAX, R11, 0, ww);
                };
                if (w == 1) dst(0x88, false);
                else if (w == 2) { e.db(0x66); dst(0x89, false); }
                else if (w == 4) dst(0x89, false);
                else dst(0x89, true);
                break;
            }
            case OP_LEA: {
                const uint8_t mode = p[1];
                const uint32_t off = rdLE<uint32_t>(p + 2);
                if (mode == 0) { e.rex(true, RAX, R14, R12); e.db(0x8D); e.modrm(2, RAX, 4); e.sib(0, R14, R12); e.dd(off); }
                else e.memSlot(0x8B, RAX, static_cast<int32_t>(off), true);
                pushRAX(8);
                break;
            }
            case OP_GET_ADDRS: callHelper(reinterpret_cast<void*>(+jitGetAddrs), {}); break;
            case OP_GET_SYSTEM: callHelper(reinterpret_cast<void*>(+jitGetSystem), {}); break;
            case OP_NEW_HEAP: callHelper(reinterpret_cast<void*>(+jitNewHeap), {rdLE<uint32_t>(p + 1), rdLE<uint64_t>(p + 5)}); break;
            case OP_DEL_HEAP: callHelper(reinterpret_cast<void*>(+jitDelHeap), {rdLE<uint32_t>(p + 1)}); break;
            case OP_NEW_ARRAY: callHelper(reinterpret_cast<void*>(+jitNewHeap), {rdLE<uint32_t>(p + 9), rdLE<uint64_t>(p + 1)}); break;
            case OP_FREE_ARRAY: callHelper(reinterpret_cast<void*>(+jitDelHeap), {rdLE<uint32_t>(p + 1)}); break;
            case OP_MEMCPY:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t dm, uint64_t dOff, uint64_t sm, uint64_t sOff, uint64_t n) {
                               uint8_t* d = (dm == 0) ? t->slot(static_cast<uint32_t>(dOff))
                                                      : reinterpret_cast<uint8_t*>(loadRaw(t->slot(static_cast<uint32_t>(dOff)), 8));
                               const uint8_t* s = (sm == 0) ? t->slot(static_cast<uint32_t>(sOff))
                                                            : reinterpret_cast<const uint8_t*>(loadRaw(t->slot(static_cast<uint32_t>(sOff)), 8));
                               std::memcpy(d, s, static_cast<size_t>(n));
                           }),
                           {p[1], rdLE<uint64_t>(p + 2), p[10], rdLE<uint64_t>(p + 11), rdLE<uint64_t>(p + 19)});
                break;

            // ---- 算术 ----
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_REM: case OP_NEG: {
                const uint8_t td = p[1];
                if (!tdValid(td)) return false;
                const uint8_t w = tdBytes(td);
                if (tdFloat(td)) {
                    if (op == OP_NEG) { callHelper(reinterpret_cast<void*>(+jitNegFloat), {td}); break; }
                    const uint8_t pfx = (td == TD_F32) ? 0xF3 : 0xF2;
                    spAdd(-w); e.sseLoadSP(pfx, 0x10, 1); // xmm1 = b
                    spAdd(-w); e.sseLoadSP(pfx, 0x10, 0); // xmm0 = a
                    e.sseRR(pfx, (op == OP_ADD) ? 0x58 : (op == OP_SUB) ? 0x5C : (op == OP_MUL) ? 0x59 : 0x5E, 0, 1);
                    e.sseStoreSP(pfx, 0x11, 0); spAdd(w);
                    break;
                }
                if (op == OP_DIV || op == OP_REM) { callHelper(reinterpret_cast<void*>(+jitIntDiv), {td, op == OP_REM ? 1u : 0u}); break; }
                spAdd(-w); loadSP(RCX, td);
                spAdd(-w); loadSP(RAX, td);
                if (op == OP_ADD) e.aluRR(0x01, RAX, RCX);
                else if (op == OP_SUB) e.aluRR(0x29, RAX, RCX);
                else if (op == OP_MUL) e.imulRR(RAX, RCX);
                else e.unaryF7(3, RAX); // NEG
                pushRAX(w);
                break;
            }
            // ---- 位运算 ----
            case OP_SHL: case OP_SHR: case OP_AND: case OP_OR: case OP_XOR: case OP_NOT: {
                const uint8_t td = p[1];
                if (!tdValid(td) || tdFloat(td)) return false;
                const uint8_t w = tdBytes(td);
                if (op == OP_NOT) {
                    spAdd(-w); loadSP(RAX, td);
                    e.unaryF7(2, RAX);
                    pushRAX(w);
                    break;
                }
                spAdd(-w); loadSP(RCX, td);
                spAdd(-w); loadSP(RAX, td);
                if (op == OP_AND) e.aluRR(0x21, RAX, RCX);
                else if (op == OP_OR) e.aluRR(0x09, RAX, RCX);
                else if (op == OP_XOR) e.aluRR(0x31, RAX, RCX);
                else {
                    e.aluRI8(4, RCX, static_cast<int8_t>(w * 8 - 1)); // and rcx, W*8-1
                    if (op == OP_SHL) e.shiftCL(4, RAX);
                    else if (tdSigned(td)) e.shiftCL(7, RAX); // sar
                    else e.shiftCL(5, RAX);                   // shr
                }
                pushRAX(w);
                break;
            }
            // ---- 比较 ----
            case OP_CMP: {
                const uint8_t sub = p[1], td = p[2];
                if (!tdValid(td)) return false;
                const bool fp = tdFloat(td);
                const uint8_t w = tdBytes(td);
                if (fp) {
                    const uint8_t pfx = (td == TD_F32) ? 0xF3 : 0xF2;
                    spAdd(-w); e.sseLoadSP(pfx, 0x10, 1);
                    spAdd(-w); e.sseLoadSP(pfx, 0x10, 0);
                    e.sseRR(0x66, 0x2E, 0, 1); // ucomiss/ucomisd xmm0, xmm1
                } else {
                    spAdd(-w); loadSP(RCX, td);
                    spAdd(-w); loadSP(RAX, td);
                    e.aluRR(0x39, RAX, RCX); // cmp rax, rcx
                }
                const bool sgn = !fp && tdSigned(td);
                uint8_t cc;
                switch (sub) {
                    case CMP_LT: cc = fp ? 0x2 : (sgn ? 0xC : 0x2); break;
                    case CMP_LE: cc = fp ? 0x6 : (sgn ? 0xE : 0x6); break;
                    case CMP_EQ: cc = 0x4; break;
                    case CMP_NE: cc = 0x5; break;
                    case CMP_GT: cc = fp ? 0x7 : (sgn ? 0xF : 0x7); break;
                    case CMP_GE: cc = fp ? 0x3 : (sgn ? 0xD : 0x3); break;
                    default: return false;
                }
                e.setcc(cc, RAX);
                if (fp) { // 排掉 unordered：比较类要求 PF=0，!= 要求否则为真
                    e.setcc(sub == CMP_NE ? 0xA /*setp*/ : 0xB /*setnp*/, RCX);
                    e.aluRR(sub == CMP_NE ? 0x09 : 0x21, RAX, RCX);
                }
                e.movzxRR(RAX, RAX);
                pushRAX(1);
                break;
            }
            case OP_SQRT: case OP_LOG: callHelper(reinterpret_cast<void*>(+jitSqrtLog), {p[1], op == OP_LOG ? 1u : 0u}); break;
            case OP_CVT: callHelper(reinterpret_cast<void*>(+jitCvt), {p[1], p[2]}); break;
            case OP_COUT: callHelper(reinterpret_cast<void*>(+jitCout), {p[1]}); break;

            // ---- FFI ----
            case OP_EXTERN_CALL: callHelperP(reinterpret_cast<void*>(+jitExternCall), p); break;
            case OP_DL_REG: callHelperP(reinterpret_cast<void*>(+jitDlReg), p); break;
            case OP_DL_CALL: callHelperP(reinterpret_cast<void*>(+jitDlCall), p); break;
            case OP_JIT_SUBMIT:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t idx, uint64_t outOff) {
                               JitFn fn = t->vm->jit ? t->vm->jit->get(static_cast<uint32_t>(idx)) : nullptr;
                               storeRaw(t->slot(static_cast<uint32_t>(outOff)), reinterpret_cast<uint64_t>(fn), 8);
                           }),
                           {rdLE<uint16_t>(p + 1), rdLE<uint32_t>(p + 3)});
                break;
            case OP_JIT_COMPILE: // 编译"任意一串字节码"：指针/长度从栈槽读，原生入口写回槽
                callHelper(reinterpret_cast<void*>(+[](Thread* t2, uint64_t ptrOff, uint64_t lenOff, uint64_t outOff) {
                               const uint8_t* bc = reinterpret_cast<const uint8_t*>(loadRaw(t2->slot(static_cast<uint32_t>(ptrOff)), 8));
                               const uint64_t len = loadRaw(t2->slot(static_cast<uint32_t>(lenOff)), 8);
                               JitFn fn = t2->vm->jit ? t2->vm->jit->compileBlob(bc, static_cast<uint32_t>(len)) : nullptr;
                               storeRaw(t2->slot(static_cast<uint32_t>(outOff)), reinterpret_cast<uint64_t>(fn), 8);
                           }),
                           {rdLE<uint32_t>(p + 1), rdLE<uint32_t>(p + 5), rdLE<uint32_t>(p + 9)});
                break;
            case OP_CALL_NATIVE: // 调寄存器里的原生入口（与 CALL_IND 同形，但目标是原生地址）
                callHelper(reinterpret_cast<void*>(+jitCallNativeImpl),
                           {static_cast<uint64_t>(p[1] & 0x0F), rdLE<uint32_t>(p + 2), rdLE<uint32_t>(p + 6)}, true);
                break;
            case OP_ATOMIC_LOAD: case OP_ATOMIC_STORE: case OP_ATOMIC_XCHG: case OP_ATOMIC_CAS: case OP_ATOMIC_ADD:
                callHelper(reinterpret_cast<void*>(+jitAtomic),
                           {op, p[1], static_cast<uint64_t>(p[2] & 0x0F), p[3], rdLE<uint32_t>(p + 4)});
                break;
            case OP_FUNC_ADDR: callHelper(reinterpret_cast<void*>(+jitFuncAddr), {rdLE<uint16_t>(p + 1)}); break;

            // ---- 函数调用 ----
            case OP_CALL:
                callHelper(reinterpret_cast<void*>(+jitCallImpl),
                           {rdLE<uint16_t>(p + 1), rdLE<uint32_t>(p + 3), rdLE<uint32_t>(p + 7)}, true);
                break;
            case OP_CALL_IND:
                callHelper(reinterpret_cast<void*>(+jitCallIndImpl),
                           {static_cast<uint64_t>(p[1] & 0x0F), rdLE<uint32_t>(p + 2), rdLE<uint32_t>(p + 6)}, true);
                break;

            // ---- 线程 / 进程 ----
            case OP_THREAD_SPAWN:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t idx, uint64_t argOff, uint64_t tidOutOff) {
                               const save& m = t->vm->module;
                               if (idx >= m.funcCount()) { t->state.store(2); return; }
                               const auto& fn = m.fn(static_cast<uint16_t>(idx));
                               const uint8_t* args = fn.argSize ? t->slot(static_cast<uint32_t>(argOff)) : nullptr;
                               Thread* nt = t->vm->spawnThread(t->proc, static_cast<uint16_t>(idx), args, fn.argSize, true);
                               storeRaw(t->slot(static_cast<uint32_t>(tidOutOff)), nt->tid, 8);
                           }),
                           {rdLE<uint16_t>(p + 1), rdLE<uint32_t>(p + 3), rdLE<uint32_t>(p + 7)});
                break;
            case OP_THREAD_JOIN:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t tidOff) {
                               t->vm->joinThread(t, loadRaw(t->slot(static_cast<uint32_t>(tidOff)), 8));
                           }),
                           {rdLE<uint32_t>(p + 1)});
                break;
            case OP_THREAD_EXIT:
                callHelper(reinterpret_cast<void*>(+[](Thread* t) { t->state.store(1); }), {});
                epilogue(); break;
            case OP_THREAD_SELF:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t outOff) {
                               storeRaw(t->slot(static_cast<uint32_t>(outOff)), t->tid, 8);
                           }),
                           {rdLE<uint32_t>(p + 1)});
                break;
            case OP_THREAD_YIELD:
                callHelper(reinterpret_cast<void*>(+[](Thread*) { std::this_thread::yield(); }), {});
                break;
            case OP_PROC_SPAWN:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t idx, uint64_t argOff) {
                               const save& m = t->vm->module;
                               if (idx >= m.funcCount()) { t->state.store(2); return; }
                               const auto& fn = m.fn(static_cast<uint16_t>(idx));
                               std::vector<uint8_t> argCopy;
                               if (fn.argSize) { const uint8_t* a = t->slot(static_cast<uint32_t>(argOff)); argCopy.assign(a, a + fn.argSize); }
                               const pid_t pid = fork();
                               if (pid == 0) {
                                   Thread* ct = t->vm->spawnThread(t->proc, static_cast<uint16_t>(idx),
                                                                   argCopy.empty() ? nullptr : argCopy.data(),
                                                                   static_cast<uint32_t>(argCopy.size()), false);
                                   std::_Exit(ct->exitCode & 0xFF);
                               }
                               pushT<int64_t>(*t, pid);
                           }),
                           {rdLE<uint16_t>(p + 1), rdLE<uint32_t>(p + 3)});
                break;
            case OP_PROC_WAIT:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t pidOff, uint64_t statusOff) {
                               const pid_t pid = static_cast<pid_t>(loadRaw(t->slot(static_cast<uint32_t>(pidOff)), 8));
                               int status = 0;
                               waitpid(pid, &status, 0);
                               storeRaw(t->slot(static_cast<uint32_t>(statusOff)),
                                        WIFEXITED(status) ? static_cast<uint64_t>(WEXITSTATUS(status)) : 0xDEADu, 8);
                           }),
                           {rdLE<uint32_t>(p + 1), rdLE<uint32_t>(p + 5)});
                break;
            case OP_PROC_EXIT:
                callHelper(reinterpret_cast<void*>(+[](Thread* t) { std::_Exit(static_cast<int>(popT<uint64_t>(*t) & 0xFF)); }), {});
                epilogue(); break;
            case OP_PROC_SELF:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t outOff) {
                               storeRaw(t->slot(static_cast<uint32_t>(outOff)), static_cast<uint64_t>(getpid()), 8);
                           }),
                           {rdLE<uint32_t>(p + 1)});
                break;
            case OP_PROC_SHARE:
                callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t size, uint64_t outOff) {
                               void* m = mmap(nullptr, size ? size : 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
                               if (m == MAP_FAILED) { t->state.store(2); return; }
                               t->vm->sharedRegions.push_back(m);
                               storeRaw(t->slot(static_cast<uint32_t>(outOff)), reinterpret_cast<uint64_t>(m), 8);
                           }),
                           {rdLE<uint64_t>(p + 1), rdLE<uint32_t>(p + 9)});
                break;

            default:
                return false; // JMP_IND 等：落点无法静态映射到原生标签 → 整函数回退解释器
        }
    return true;
}

inline bool Jit::compile(const uint8_t* fnStart, uint32_t fnSize, std::vector<uint8_t>& out,
                         std::vector<uint32_t>& blockOff, JitFn* table) {
    using namespace jitx;
    if (!fnStart || fnSize == 0) return false;
    const uint8_t* fnEnd = fnStart + fnSize;
    // 寄存器分配层（块内值缓存 + 直接发射）：默认启用，覆盖不到就回退到下面的模板 JIT。
    // JADEIGHT_NO_REGJIT=1 可关掉（A/B 对照 / 出问题时兜底）。
    if (!std::getenv("JADEIGHT_NO_REGJIT")) {
        std::vector<uint8_t> rc;
        if (jitreg::compileFn(vm_, fnStart, fnSize, rc)) {
            out = std::move(rc);
            blockOff.clear();          // 不用序号表：跳转全是 rel32
            return true;
        }
    }

    // 编译 = 纯拼接：
    //   · 每条指令编译成一块，按顺序首尾相接 —— 所以顺序执行根本不用跳转指令，
    //     上一块写完直接落到下一块（缺省路径零分派开销）
    //   · 只有 JMP/BRANCH 需要跳：**以指令序号为 computed-goto 索引**查一张
    //     「序号 → 块地址」表，`jmp [r15 + idx*8]`（r15 = 表基址，序言里装好）
    //   · 表在发射过程中逐项填自己的块地址，因此前向引用也无需回填：
    //     编译到跳转时直接继续拼下一段，整趟一遍过
    // 预扫只用 instrLen 走一遍，拿到「字节码偏移 → 指令序号」的对应关系（不发射、不干跑）。
    std::vector<uint32_t> idxToBcOff;
    {
        const uint8_t* q = fnStart;
        while (q < fnEnd) {
            const uint32_t len = instrLen(q);
            if (len == 0) return false;
            idxToBcOff.push_back(static_cast<uint32_t>(q - fnStart));
            q += len;
        }
    }
    const uint32_t nInsn = static_cast<uint32_t>(idxToBcOff.size());
    blockOff.assign(static_cast<size_t>(nInsn) + 1, 0);   // 每块的拼接起点 + 尾声槽

    Enc e;
    e.v.reserve(static_cast<size_t>(fnSize) * 28);

    // 目标指令序号（找不到 → 尾声槽 nInsn）
    auto targetIdx = [&](uint32_t bcTarget) -> uint32_t {
        auto it = std::lower_bound(idxToBcOff.begin(), idxToBcOff.end(), bcTarget);
        if (it != idxToBcOff.end() && *it == bcTarget) return static_cast<uint32_t>(it - idxToBcOff.begin());
        return nInsn;
    };

    emitPrologue(e, table);

    const uint8_t* p = fnStart;
    uint32_t insnIdx = 0;
    while (p < fnEnd) {
        blockOff[insnIdx] = static_cast<uint32_t>(e.n()); // 本块起点（拼接位置）
        const uint32_t len = instrLen(p);
        if (len == 0) return false;
        const JitPlan* plan = useTpl_ ? jitPlanFor(p[0]) : nullptr;
        if (plan) {
            const Tpl& t = templateFor(p);
            if (!t.bytes.empty()) {
                // copy-and-patch：贴模板 + 写重定位（大操作数）
                e.v.insert(e.v.end(), t.bytes.begin(), t.bytes.end());
                uint8_t* dst = e.v.data() + blockOff[insnIdx];

                for (const TplReloc& r : t.relocs) {
                    const JitOpnd& o = plan->o[r.arg];
                    uint64_t v = 0;
                    if (o.kind == 1) v = static_cast<uint64_t>(targetIdx(rdLE<uint32_t>(p + 1))) * 8u;
                    else if (o.kind == 2) v = reinterpret_cast<uint64_t>(p);   // 指令自身地址
                    else {
                        const uint8_t w = o.width ? o.width : static_cast<uint8_t>(tdBytes(p[1]));
                        v = loadRaw(p + o.off, w);
                        if (o.kind == 3 && tdSigned(p[1]) && w < 8) v = signExtend(v, w);
                    }
                    for (uint8_t b = 0; b < r.width; ++b)
                        dst[r.at + b] = static_cast<uint8_t>(v >> (8 * b));
                }
            } else if (!emitOne(p, e, &idxToBcOff, nInsn, UINT32_MAX)) return false;
        } else if (!emitOne(p, e, &idxToBcOff, nInsn, UINT32_MAX)) return false;

        ++insnIdx;
        p += len;
    }
    blockOff[nInsn] = static_cast<uint32_t>(e.n());   // 尾声槽（越界跳转的落点）
    emitEpilogue(e);
    out = std::move(e.v);
    return true;
}
