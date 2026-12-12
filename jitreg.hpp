// jitreg.hpp — JIT 的寄存器分配层（实验档）：块内值缓存 + 直接 x86-64 发射。
//
// 目标：把 VM 的寄存器与栈槽在**基本块内**缓存进物理寄存器，避免模板 JIT 每条
// 字节码都回内存。分支/调用前把脏值写回；块入口缓存为空。
//
// 覆盖范围（其余整函数回退模板 JIT）：
//   整数/指针的 LOAD/STORE（mode0/mode1）、MOVI/MOV/PUSH/POP、算术/位运算/比较/转换、
//   DIV/REM（走 helper）、GET_ADDRS/GET_SYSTEM、NEW_HEAP/NEW_ARRAY/DEL_HEAP/FREE_ARRAY、
//   LEA、COUT、CALL、JMP/BRANCH/RET/HALT、STACK_INIT/ALLOC/MOVE、SCOPE_PUSH/POP。
//
// 开关：JADEIGHT_REGJIT=1（默认关闭，保留 A/B；正确性 20/20）。
#pragma once
#include <cstring>
#include <map>
#include <set>

namespace jitreg {

using namespace jitx;

namespace {

struct Home {
    int id;        // 0..15 = VM 寄存器；16+q = 栈槽（q 为帧内偏移）
    int phys;
    uint8_t w;
    bool sgn;      // 栈槽值按什么符号性扩展（读取不匹配就回内存重装）
    bool dirty;
};

inline void emitMovsx8(Enc& e, int dst, int src) { e.rex(true, dst, 0, src); e.db(0x0F); e.db(0xBE); e.modrm(3, dst, src); }
inline void emitMovzx8(Enc& e, int dst, int src) { e.rex(true, dst, 0, src); e.db(0x0F); e.db(0xB6); e.modrm(3, dst, src); }
inline void emitMovsx16(Enc& e, int dst, int src) { e.rex(true, dst, 0, src); e.db(0x0F); e.db(0xBF); e.modrm(3, dst, src); }
inline void emitMovzx16(Enc& e, int dst, int src) { e.rex(true, dst, 0, src); e.db(0x0F); e.db(0xB7); e.modrm(3, dst, src); }
inline void emitMovsxd(Enc& e, int dst, int src) { e.rex(true, dst, 0, src); e.db(0x63); e.modrm(3, dst, src); }
inline void emitMov32(Enc& e, int dst, int src) { e.rex(false, dst, 0, src); e.db(0x89); e.modrm(3, src, dst); }

// 帧内栈槽（基址 r11，偏移 q）
inline void loadSlot(Enc& e, int phys, int32_t q, uint8_t w, bool sgn) {
    switch (w) {
        case 1: e.memReg0F(sgn ? 0xBE : 0xB6, phys, R11, q, true); break;
        case 2: e.memReg0F(sgn ? 0xBF : 0xB7, phys, R11, q, true); break;
        case 4:
            if (sgn) { e.rex(true, phys, 0, R11); e.db(0x63); e.modrm(2, phys, R11); e.dd(static_cast<uint32_t>(q)); }
            else e.memReg(0x8B, phys, R11, q, false);
            break;
        default: e.memReg(0x8B, phys, R11, q, true); break;
    }
}
inline void storeSlot(Enc& e, int phys, int32_t q, uint8_t w) {
    switch (w) {
        case 1: e.rex(false, phys, 0, R11); e.db(0x88); e.modrm(2, phys, R11); e.dd(static_cast<uint32_t>(q)); break;
        case 2: e.db(0x66); e.rex(false, phys, 0, R11); e.db(0x89); e.modrm(2, phys, R11); e.dd(static_cast<uint32_t>(q)); break;
        case 4: case 8: e.memReg(0x89, phys, R11, q, w == 8); break;
        default: break;
    }
}
inline void normalize(Enc& e, int phys, uint8_t w, bool sgn) {
    switch (w) {
        case 1: sgn ? emitMovsx8(e, phys, phys) : emitMovzx8(e, phys, phys); break;
        case 2: sgn ? emitMovsx16(e, phys, phys) : emitMovzx16(e, phys, phys); break;
        case 4: sgn ? emitMovsxd(e, phys, phys) : emitMov32(e, phys, phys); break;
        default: break;
    }
}

// 作用域槽（基址 r12+r14，偏移 off）
inline void loadSlotMem(Enc& e, int phys, int32_t off, uint8_t w, bool sgn) {
    switch (w) {
        case 1: e.memSlot0F(sgn ? 0xBE : 0xB6, phys, off, true); break;
        case 2: e.memSlot0F(sgn ? 0xBF : 0xB7, phys, off, true); break;
        case 4:
            if (sgn) { e.rex(true, phys, R14, R12); e.db(0x63); e.modrm(2, phys, 4); e.sib(0, R14, R12); e.dd(static_cast<uint32_t>(off)); }
            else e.memSlot(0x8B, phys, off, false);
            break;
        default: e.memSlot(0x8B, phys, off, true); break;
    }
}
inline void storeSlotMem(Enc& e, int phys, int32_t off, uint8_t w) {
    switch (w) {
        case 1: e.rex(false, phys, R14, R12); e.db(0x88); e.modrm(2, phys, 4); e.sib(0, R14, R12); e.dd(static_cast<uint32_t>(off)); break;
        case 2: e.db(0x66); e.rex(false, phys, R14, R12); e.db(0x89); e.modrm(2, phys, 4); e.sib(0, R14, R12); e.dd(static_cast<uint32_t>(off)); break;
        case 4: e.memSlot(0x89, phys, off, false); break;
        default: e.memSlot(0x89, phys, off, true); break;
    }
}
// 以寄存器里的指针为基址（disp 0）
inline void loadAt(Enc& e, int phys, int base, uint8_t w, bool sgn) {
    switch (w) {
        case 1: e.memReg0F(sgn ? 0xBE : 0xB6, phys, base, 0, true); break;
        case 2: e.memReg0F(sgn ? 0xBF : 0xB7, phys, base, 0, true); break;
        case 4:
            if (sgn) { e.rex(true, phys, 0, base); e.db(0x63); e.modrm(2, phys, base); e.dd(0); }
            else e.memReg(0x8B, phys, base, 0, false);
            break;
        default: e.memReg(0x8B, phys, base, 0, true); break;
    }
}
inline void storeAt(Enc& e, int phys, int base, uint8_t w) {
    switch (w) {
        case 1: e.rex(false, phys, 0, base); e.db(0x88); e.modrm(2, phys, base); e.dd(0); break;
        case 2: e.db(0x66); e.rex(false, phys, 0, base); e.db(0x89); e.modrm(2, phys, base); e.dd(0); break;
        case 4: e.memReg(0x89, phys, base, 0, false); break;
        default: e.memReg(0x89, phys, base, 0, true); break;
    }
}

constexpr int kPool[8] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10};

class Compiler {
public:
    Compiler(VM* vm, const uint8_t* fnStart, uint32_t fnSize)
        : vm_(vm), fn_(fnStart), n_(fnSize) {}
    bool run(std::vector<uint8_t>& out);

private:
    VM* vm_;
    const uint8_t* fn_;
    uint32_t n_;
    Enc e_;
    std::map<uint32_t, long> spAt_;
    std::map<uint32_t, std::vector<long>> scAt_;
    std::vector<uint32_t> offs_;
    std::map<uint32_t, uint32_t> idxOf_;
    std::map<uint32_t, size_t> labelPos_;
    struct Fix { size_t at; uint32_t target; };
    std::vector<Fix> fixes_;
    std::vector<Home> cache_;
    std::string why_;
    // 循环级分配：循环 [start,end] 内的局部槽固定在寄存器里
    struct LoopAlloc { uint32_t start, end; int phys; long off; uint8_t w; bool sgn; };
    std::vector<LoopAlloc> loops_;

    int find(int id) {
        for (size_t i = 0; i < cache_.size(); ++i) if (cache_[i].id == id) return static_cast<int>(i);
        return -1;
    }
    bool reservedLoop(int p) const {
        for (auto& L : loops_) if (L.phys == p) return true;
        return false;
    }
    int freePhys(int exclude) {
        for (int p : kPool) {
            if (p == exclude || reservedLoop(p)) continue;
            bool used = false;
            for (auto& c : cache_) if (c.phys == p) { used = true; break; }
            if (!used) return p;
        }
        return -1;
    }
    void spillHome(const Home& c) {
        if (!c.dirty) return;
        if (c.id < 16) e_.memRBX(0x89, c.phys, jito::T_REGS + c.id * 8, true);
        else storeSlot(e_, c.phys, c.id - 16, c.w);
    }
    int pickVictim(int exclude) {
        for (size_t i = 0; i < cache_.size(); ++i)
            if (cache_[i].phys != exclude && !reservedLoop(cache_[i].phys)) return static_cast<int>(i);
        return -1;
    }
    int allocPhys(int exclude) {
        int p = freePhys(exclude);
        if (p >= 0) return p;
        int vi = pickVictim(exclude);
        if (vi < 0) return -1;
        p = cache_[static_cast<size_t>(vi)].phys;
        spillHome(cache_[static_cast<size_t>(vi)]);
        cache_.erase(cache_.begin() + vi);
        return p;
    }
    int read(int id, uint8_t w, bool sgn, int exclude = -1) {
        int i = find(id);
        if (i >= 0) {
            Home& c = cache_[static_cast<size_t>(i)];
            if (c.w != w || c.sgn != sgn) {
                spillHome(c);
                cache_.erase(cache_.begin() + i);
            } else {
                return c.phys;
            }
        }
        int p = allocPhys(exclude);
        if (p < 0) return -1;
        if (id < 16) e_.memRBX(0x8B, p, jito::T_REGS + id * 8, true);
        else loadSlot(e_, p, id - 16, w, sgn);
        cache_.push_back(Home{id, p, w, sgn, false});
        return p;
    }
    void write(int id, uint8_t w, int value, bool sgn = false) {
        int i = find(id);
        if (i >= 0) {
            Home& c = cache_[static_cast<size_t>(i)];
            if (c.phys != value) e_.movRR(c.phys, value);
            c.dirty = true; c.w = w; c.sgn = sgn;
            return;
        }
        if (value < 0) return;
        int p = allocPhys(-1);
        if (p >= 0) {
            if (p != value) e_.movRR(p, value);
            cache_.push_back(Home{id, p, w, sgn, true});
        } else {
            if (id < 16) e_.memRBX(0x89, value, jito::T_REGS + id * 8, true);
            else storeSlot(e_, value, id - 16, w);
        }
    }
    void spillAll() {
        for (auto& c : cache_) spillHome(c);
        cache_.clear();
    }
    void flush(long sp) {
        spillAll();
        e_.movRR(RAX, R11);
        e_.aluRR(0x29, RAX, R12);
        if (sp) e_.aluRI32(0, RAX, static_cast<int32_t>(sp));
        e_.movRR(R13, RAX);
        e_.memRBX(0x89, R13, jito::T_SP, true);
    }
    void resync(long sp, bool scopeMayChange) {
        e_.memRBX(0x8B, R12, jito::T_STACK, true);
        e_.memRBX(0x8B, R13, jito::T_SP, true);
        e_.movRR(R11, R12);
        e_.aluRR(0x01, R11, R13);
        if (sp) e_.aluRI32(5, R11, static_cast<int32_t>(sp));
        if (scopeMayChange) {
            e_.memRBX(0x8B, RAX, jito::T_SD, false);
            e_.rex(false, R14, 0, R14); e_.db(0x31); e_.modrm(3, R14, R14);
            e_.db(0x85); e_.modrm(3, RAX, RAX);
            e_.db(0x74); const size_t jzAt = e_.n(); e_.db(0);
            e_.memRBX(0x8B, RCX, jito::T_SCOPE, true);
            e_.rex(true, R14, RAX, RCX); e_.db(0x8B); e_.modrm(1, R14, 4); e_.sib(3, RAX, RCX); e_.db(0xF8);
            e_.v[jzAt] = static_cast<uint8_t>(e_.n() - (jzAt + 1));
        }
    }
    void callHelper(void* fn, std::initializer_list<uint64_t> args, long postSp, bool scopeMayChange) {
        e_.movRR(RDI, RBX);
        static const int argRegs[5] = {RSI, RDX, RCX, R8, R9};
        int i = 0;
        for (uint64_t a : args) { if (i < 5) e_.movRI(argRegs[i], a); ++i; }
        e_.movRI(RAX, reinterpret_cast<uint64_t>(fn));
        e_.callR(RAX);
        resync(postSp, scopeMayChange);
    }

    bool analyze();
    void planLoops();
    bool emitInsn(uint32_t at, uint32_t len, long sp, const std::vector<long>& sc);
    void label(uint32_t off) { labelPos_[off] = e_.n(); }
    void fixJump(uint32_t target) { fixes_.push_back({e_.n() - 4, target}); }
};

static uint32_t rd32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static uint64_t rd64(const uint8_t* p) { return uint64_t(rd32(p)) | (uint64_t(rd32(p + 4)) << 32); }
static uint16_t rd16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }

bool Compiler::analyze() {
    offs_.clear(); spAt_.clear(); scAt_.clear(); idxOf_.clear();
    uint32_t at = 0;
    while (at < n_) {
        const uint32_t len = instrLen(fn_ + at);
        if (len == 0 || at + len > n_) { why_ = "bad instr len"; return false; }
        offs_.push_back(at);
        idxOf_[at] = static_cast<uint32_t>(offs_.size() - 1);
        at += len;
    }
    if (offs_.empty()) { why_ = "empty"; return false; }
    for (uint32_t off : offs_) {
        const uint8_t* p = fn_ + off;
        switch (p[0]) {
            case OP_NOP: case OP_HALT: case OP_RET: case OP_STACK_INIT: case OP_STACK_ALLOC:
            case OP_STACK_MOVE: case OP_SCOPE_PUSH: case OP_SCOPE_POP: case OP_MOVI: case OP_MOV:
            case OP_PUSH_REG: case OP_POP_REG: case OP_PUSH_IMM: case OP_LOAD: case OP_STORE:
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_SHL: case OP_SHR: case OP_CMP: case OP_NEG: case OP_NOT:
            case OP_JMP: case OP_BRANCH: case OP_CALL: case OP_COUT: case OP_CVT:
            case OP_DIV: case OP_REM:
            case OP_GET_ADDRS: case OP_GET_SYSTEM:
            case OP_NEW_HEAP: case OP_NEW_ARRAY: case OP_DEL_HEAP: case OP_FREE_ARRAY:
            case OP_MEMCPY: case OP_LEA:
                break;
            default:
                why_ = std::string("op ") + std::string(opName(p[0]));
                return false;
        }
        switch (p[0]) {
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_SHL: case OP_SHR: case OP_NEG: case OP_NOT: case OP_COUT:
            case OP_DIV: case OP_REM:
                if (tdFloat(p[1])) { why_ = "float"; return false; }
                break;
            case OP_CMP:
                if (tdFloat(p[2])) { why_ = "float cmp"; return false; }
                break;
            case OP_CVT:
                if (tdFloat(p[1]) || tdFloat(p[2])) { why_ = "float cvt"; return false; }
                break;
            case OP_LOAD: case OP_STORE:
                if (tdFloat(p[1])) { why_ = "float mem"; return false; }
                break;
            case OP_PUSH_REG: case OP_POP_REG: case OP_PUSH_IMM: case OP_MOVI:
                if (tdFloat(p[1])) { why_ = "float imm/reg"; return false; }
                break;
            default: break;
        }
    }
    std::vector<uint32_t> work;
    auto push = [&](uint32_t off, long sp, const std::vector<long>& sc) -> bool {
        if (idxOf_.find(off) == idxOf_.end()) { why_ = "jump out of function"; return false; }
        auto it = spAt_.find(off);
        if (it == spAt_.end()) { spAt_[off] = sp; scAt_[off] = sc; work.push_back(off); return true; }
        if (it->second != sp || scAt_[off] != sc) { why_ = "merge conflict"; return false; }
        return true;
    };
    if (!push(0, 0, {})) return false;
    while (!work.empty()) {
        const uint32_t off = work.back(); work.pop_back();
        const uint8_t* p = fn_ + off;
        const uint32_t ia = idxOf_[off];
        const uint32_t next = (ia + 1 < offs_.size()) ? offs_[ia + 1] : n_;
        long sp = spAt_[off];
        std::vector<long> sc = scAt_[off];
        const uint8_t op = p[0];
        switch (op) {
            case OP_PUSH_REG: case OP_PUSH_IMM: sp += tdBytes(p[1]); break;
            case OP_POP_REG: sp -= tdBytes(p[1]); break;
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_SHL: case OP_SHR: case OP_DIV: case OP_REM: sp -= tdBytes(p[1]); break;
            case OP_CMP: sp += 1 - 2 * static_cast<long>(tdBytes(p[2])); break;
            case OP_CVT: sp += static_cast<long>(tdBytes(p[2])) - static_cast<long>(tdBytes(p[1])); break;
            case OP_COUT: sp -= tdBytes(p[1]); break;
            case OP_STACK_ALLOC: sp += static_cast<long>(rd64(p + 1)); break;
            case OP_STACK_MOVE: sp -= static_cast<long>(rd32(p + 1)); break;
            case OP_GET_ADDRS: sp += 32; break;
            case OP_GET_SYSTEM: sp += 8; break;
            case OP_LEA: sp += 8; break;
            case OP_BRANCH: sp -= 1; break;
            default: break;
        }
        if (op == OP_JMP) {
            if (!push(rd32(p + 1), sp, sc)) return false;
        } else if (op == OP_BRANCH) {
            if (!push(rd32(p + 1), sp, sc)) return false;
            if (!push(next, sp, sc)) return false;
        } else if (op == OP_RET || op == OP_HALT) {
            // 结束
        } else if (op == OP_SCOPE_PUSH) {
            sc.push_back(sp);
            if (!push(next, sp, sc)) return false;
        } else if (op == OP_SCOPE_POP) {
            if (sc.empty()) { why_ = "scope underflow"; return false; }
            sp = sc.back(); sc.pop_back();
            if (!push(next, sp, sc)) return false;
        } else if (op == OP_CALL) {
            if (!push(next, sp, sc)) return false;
        } else {
            if (!push(next, sp, sc)) return false;
        }
    }
    return true;
}

bool Compiler::emitInsn(uint32_t at, uint32_t len, long sp, const std::vector<long>& sc) {
    const uint8_t* p = fn_ + at;
    const uint8_t op = p[0];
    const long sb = sc.empty() ? 0 : sc.back();
    switch (op) {
        case OP_NOP: return true;
        case OP_HALT:
            for (const LoopAlloc& L : loops_)
                if (at >= L.start && at <= L.end) storeSlot(e_, L.phys, static_cast<int32_t>(L.off), L.w);
            flush(sp);
            callHelper(reinterpret_cast<void*>(+[](Thread* t) { t->state.store(1); }), {}, sp, false);
            emitEpilogue(e_);
            return true;
        case OP_RET:
            for (const LoopAlloc& L : loops_)
                if (at >= L.start && at <= L.end) storeSlot(e_, L.phys, static_cast<int32_t>(L.off), L.w);
            emitEpilogue(e_);
            return true;
        case OP_STACK_INIT:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitStackInit), {rd32(p + 1), rd32(p + 5)}, sp, true);
            return true;
        case OP_STACK_ALLOC:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitStackAlloc), {rd64(p + 1)}, sp + static_cast<long>(rd64(p + 1)), false);
            return true;
        case OP_STACK_MOVE: return true;
        case OP_SCOPE_PUSH:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitScopePush), {}, sp, true);
            return true;
        case OP_SCOPE_POP: {
            const long post = spAt_.count(at + len) ? spAt_[at + len] : sp;
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitScopePop), {}, post, true);
            return true;
        }
        case OP_MOVI: {
            const uint8_t td = p[1], r = p[2], w = tdBytes(td);
            uint64_t v = 0;
            std::memcpy(&v, p + 3, w);
            if (!tdPtr(td) && tdSigned(td) && w < 8) v = signExtend(v, w);
            const int phys = allocPhys(-1);
            if (phys < 0) return false;
            e_.movRI(phys, v);
            normalize(e_, phys, w, tdSigned(td));
            write(r, 8, phys, false);
            return true;
        }
        case OP_MOV: {
            const int a = read(p[1], 8, false);
            const int b = read(p[2], 8, false);
            if (a < 0 || b < 0) return false;
            if (a != b) e_.movRR(a, b);
            write(p[1], 8, a, false);
            return true;
        }
        case OP_PUSH_REG: {
            const uint8_t td = p[1], w = tdBytes(td), r = p[2];
            const int v = read(r, 8, false);
            if (v < 0) return false;
            write(16 + static_cast<int>(sp), w, v, tdSigned(td));
            return true;
        }
        case OP_PUSH_IMM: {
            const uint8_t td = p[1], w = tdBytes(td);
            uint64_t v = 0;
            std::memcpy(&v, p + 2, w);
            if (!tdPtr(td) && tdSigned(td) && w < 8) v = signExtend(v, w);
            const int phys = allocPhys(-1);
            if (phys < 0) return false;
            e_.movRI(phys, v);
            normalize(e_, phys, w, tdSigned(td));
            write(16 + static_cast<int>(sp), w, phys, tdSigned(td));
            return true;
        }
        case OP_POP_REG: {
            const uint8_t td = p[1], w = tdBytes(td), r = p[2];
            const int v = read(16 + static_cast<int>(sp - w), w, tdSigned(td));
            if (v < 0) return false;
            write(r, 8, v, false);
            return true;
        }
        case OP_LOAD: {
            const uint8_t td = p[1], w = tdBytes(td), r = p[2];
            const uint8_t mode = p[3];
            const long off = static_cast<long>(rd32(p + 4));
            if (mode == 0 && sb == 0) {
                for (const LoopAlloc& L : loops_)
                    if (L.off == off && at >= L.start && at <= L.end) { write(r, 8, L.phys, false); return true; }
            }
            const int v = allocPhys(-1);
            if (v < 0) return false;
            if (mode == 0) loadSlotMem(e_, v, static_cast<int32_t>(off), w, tdSigned(td));
            else {
                const int pv = allocPhys(v);
                if (pv < 0) return false;
                loadSlotMem(e_, pv, static_cast<int32_t>(off), 8, false);
                loadAt(e_, v, pv, w, tdSigned(td));
            }
            write(r, 8, v, false);
            return true;
        }
        case OP_STORE: {
            const uint8_t td = p[1], w = tdBytes(td), r = p[2];
            const uint8_t mode = p[3];
            const long off = static_cast<long>(rd32(p + 4));
            if (mode == 0 && sb == 0) {
                for (const LoopAlloc& L : loops_)
                    if (L.off == off && at >= L.start && at <= L.end) {
                        const int v = read(r, 8, false);
                        if (v < 0) return false;
                        if (v != L.phys) e_.movRR(L.phys, v);
                        return true;
                    }
            }
            const int v = read(r, 8, false);
            if (v < 0) return false;
            if (mode == 0) storeSlotMem(e_, v, static_cast<int32_t>(off), w);
            else {
                const int pv = allocPhys(v);
                if (pv < 0) return false;
                loadSlotMem(e_, pv, static_cast<int32_t>(off), 8, false);
                storeAt(e_, v, pv, w);
            }
            return true;
        }
        case OP_LEA: {
            const uint8_t mode = p[1];
            const long off = static_cast<long>(rd32(p + 2));
            const int v = allocPhys(-1);
            if (v < 0) return false;
            if (mode == 0) {
                e_.rex(true, v, R14, R12); e_.db(0x8D); e_.modrm(2, v, 4); e_.sib(0, R14, R12);
                e_.dd(static_cast<uint32_t>(off));
            } else {
                loadSlotMem(e_, v, static_cast<int32_t>(off), 8, false);
            }
            write(16 + static_cast<int>(sp), 8, v, false);
            return true;
        }
        case OP_NEW_HEAP:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitNewHeap), {rd32(p + 1), rd64(p + 5)}, sp, false);
            return true;
        case OP_NEW_ARRAY:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitNewHeap), {rd32(p + 9), rd64(p + 1)}, sp, false);
            return true;
        case OP_DEL_HEAP: case OP_FREE_ARRAY:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitDelHeap), {rd32(p + 1)}, sp, false);
            return true;
        case OP_MEMCPY:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+[](Thread* t, uint64_t dm, uint64_t dOff, uint64_t sm, uint64_t sOff, uint64_t nn) {
                           uint8_t* d = (dm == 0) ? t->slot(static_cast<uint32_t>(dOff))
                                                  : reinterpret_cast<uint8_t*>(loadRaw(t->slot(static_cast<uint32_t>(dOff)), 8));
                           const uint8_t* s = (sm == 0) ? t->slot(static_cast<uint32_t>(sOff))
                                                        : reinterpret_cast<const uint8_t*>(loadRaw(t->slot(static_cast<uint32_t>(sOff)), 8));
                           std::memcpy(d, s, static_cast<size_t>(nn));
                       }),
                       {p[1], rd64(p + 2), p[10], rd64(p + 11), rd64(p + 19)}, sp, false);
            return true;
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
        case OP_SHL: case OP_SHR: {
            const uint8_t td = p[1], w = tdBytes(td);
            const bool sgn = tdSigned(td);
            const int b = read(16 + static_cast<int>(sp - w), w, sgn);
            const int a = read(16 + static_cast<int>(sp - 2 * w), w, sgn, b);
            if (a < 0 || b < 0) return false;
            switch (op) {
                case OP_ADD: e_.aluRR(0x01, a, b); break;
                case OP_SUB: e_.aluRR(0x29, a, b); break;
                case OP_MUL: e_.imulRR(a, b); break;
                case OP_AND: e_.aluRR(0x21, a, b); break;
                case OP_OR:  e_.aluRR(0x09, a, b); break;
                case OP_XOR: e_.aluRR(0x31, a, b); break;
                default: {
                    if (a == RCX) return false;
                    if (b != RCX) {
                        for (size_t k = 0; k < cache_.size(); ++k)
                            if (cache_[k].phys == RCX) { spillHome(cache_[k]); cache_.erase(cache_.begin() + static_cast<long>(k)); break; }
                        e_.movRR(RCX, b);
                    }
                    e_.shiftCL(op == OP_SHL ? 4 : (sgn ? 7 : 5), a);
                    break;
                }
            }
            normalize(e_, a, w, sgn);
            write(16 + static_cast<int>(sp - 2 * w), w, a, sgn);
            return true;
        }
        case OP_NEG: case OP_NOT: {
            const uint8_t td = p[1], w = tdBytes(td);
            const bool sgn = tdSigned(td);
            const int a = read(16 + static_cast<int>(sp - w), w, sgn);
            if (a < 0) return false;
            e_.unaryF7(op == OP_NEG ? 3 : 2, a);
            normalize(e_, a, w, sgn);
            write(16 + static_cast<int>(sp - w), w, a, sgn);
            return true;
        }
        case OP_CMP: {
            const uint8_t sub = p[1], td = p[2], w = tdBytes(td);
            const bool sgn = tdSigned(td);
            const int b = read(16 + static_cast<int>(sp - w), w, sgn);
            const int a = read(16 + static_cast<int>(sp - 2 * w), w, sgn, b);
            if (a < 0 || b < 0) return false;
            e_.aluRR(0x39, a, b);
            uint8_t cc;
            switch (sub) {
                case CMP_LT: cc = sgn ? 0xC : 0x2; break;
                case CMP_LE: cc = sgn ? 0xE : 0x6; break;
                case CMP_EQ: cc = 0x4; break;
                case CMP_NE: cc = 0x5; break;
                case CMP_GT: cc = sgn ? 0xF : 0x7; break;
                case CMP_GE: cc = sgn ? 0xD : 0x3; break;
                default: return false;
            }
            e_.setcc(cc, a);
            e_.movzxRR(a, a);
            write(16 + static_cast<int>(sp - 2 * w), 1, a, false);
            return true;
        }
        case OP_CVT: {
            const uint8_t src = p[1], dst = p[2];
            const uint8_t sw = tdBytes(src), dw = tdBytes(dst);
            const int v = read(16 + static_cast<int>(sp - sw), sw, tdSigned(src));
            if (v < 0) return false;
            normalize(e_, v, dw, tdSigned(dst));
            write(16 + static_cast<int>(sp - sw), dw, v, tdSigned(dst));
            return true;
        }
        case OP_DIV: case OP_REM:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitIntDiv), {p[1], op == OP_REM ? 1u : 0u},
                       sp - tdBytes(p[1]), false);
            return true;
        case OP_COUT:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitCout), {p[1]}, sp - tdBytes(p[1]), false);
            return true;
        case OP_GET_ADDRS:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitGetAddrs), {}, sp + 32, false);
            return true;
        case OP_GET_SYSTEM:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitGetSystem), {}, sp + 8, false);
            return true;
        case OP_JMP:
            spillAll();
            for (const LoopAlloc& L : loops_)
                if (at >= L.start && at <= L.end) storeSlot(e_, L.phys, static_cast<int32_t>(L.off), L.w);
            e_.jmp(0);
            fixJump(rd32(p + 1));
            return true;
        case OP_BRANCH:
            spillAll();
            for (const LoopAlloc& L : loops_)
                if (at >= L.start && at <= L.end) storeSlot(e_, L.phys, static_cast<int32_t>(L.off), L.w);
            // cmp byte [r11+cond], 0; jne rel32 —— 省掉一次 movzx
            e_.db(0x41); e_.db(0x80); e_.modrm(2, 7, 4); e_.sib(0, 4, R11);
            e_.dd(static_cast<uint32_t>(static_cast<int32_t>(sp - 1)));
            e_.db(0);
            e_.db(0x0F); e_.db(0x85); e_.dd(0);
            fixJump(rd32(p + 1));
            return true;
        case OP_CALL:
            flush(sp);
            callHelper(reinterpret_cast<void*>(+jitCallImpl), {rd16(p + 1), rd32(p + 3), rd32(p + 7)}, sp, true);
            return true;
        default: return false;
    }
}


// 循环级分配：找到回边 [start,end]，把循环内访问的局部槽固定在寄存器里。
// 约束（保守，保证正确）：
//   · 循环内不能有 CALL（调用会让内存与寄存器失去同步）；
//   · 槽不能被取地址（LEA/MEMCPY），宽度/符号在循环内一致；
//   · 每个循环最多 2 个槽，总共最多 4 个，且一个槽只分配一次。
// 同步方式：循环头（start）从内存装一次；循环内每个终止指令前写回内存。
void Compiler::planLoops() {
    loops_.clear();
    struct LR { uint32_t start, end; };
    std::vector<LR> cands;
    for (uint32_t off : offs_) {
        const uint8_t op = fn_[off];
        if (op != OP_JMP && op != OP_BRANCH) continue;
        const uint32_t t = rd32(fn_ + off + 1);
        if (t >= off || !idxOf_.count(t)) continue;
        cands.push_back({t, off});
    }
    if (std::getenv("JADEIGHT_REGJIT_DEBUG")) {
        std::fprintf(stderr, "[jitreg]   cands=%zu:", cands.size());
        for (auto& c : cands) std::fprintf(stderr, " [%u,%u]", c.start, c.end);
        std::fprintf(stderr, "\n");
    }
    std::sort(cands.begin(), cands.end(), [](const LR& a, const LR& b) {
        return (a.end - a.start) < (b.end - b.start);   // 内层优先
    });
    std::set<long> allocated;
    std::set<int> usedPhys;
    size_t maxAlloc = 4;
    if (const char* mx = std::getenv("JADEIGHT_LOOP_MAX")) maxAlloc = std::strtoul(mx, nullptr, 10);
    for (const LR& L : cands) {
        if (loops_.size() >= maxAlloc) break;
        // 循环里只要有走 helper 的指令（CALL/COUT/GET_ADDRS/DIV/堆分配/MEMCPY…），
        // 物理寄存器就会被调用 clobber → 整个循环不做分配。
        bool hasHelper = false;
        for (uint32_t off : offs_) {
            if (off < L.start || off > L.end) continue;
            switch (fn_[off]) {
                case OP_CALL: case OP_COUT: case OP_GET_ADDRS: case OP_GET_SYSTEM:
                case OP_DIV: case OP_REM: case OP_NEW_HEAP: case OP_NEW_ARRAY:
                case OP_DEL_HEAP: case OP_FREE_ARRAY: case OP_MEMCPY:
                case OP_EXTERN_CALL: case OP_DL_REG: case OP_DL_CALL:
                    hasHelper = true; break;
                default: break;
            }
            if (hasHelper) break;
        }
        if (hasHelper) {
            if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
                std::fprintf(stderr, "[jitreg]   skip [%u,%u] helper\n", L.start, L.end);
            continue;
        }
        // 本循环内被当作指针槽（mode1 / LEA / MEMCPY）的偏移：值必须留内存
        std::set<long> ptrSlots;
        for (uint32_t off : offs_) {
            if (off < L.start || off > L.end) continue;
            if (!spAt_.count(off)) continue;
            const auto& sc2 = scAt_[off];
            if ((sc2.empty() ? 0 : sc2.back()) != 0) continue;
            const uint8_t op2 = fn_[off];
            if ((op2 == OP_LOAD || op2 == OP_STORE) && fn_[off + 3] == 1) {
                ptrSlots.insert(static_cast<long>(rd32(fn_ + off + 4)));
                if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
                    std::fprintf(stderr, "[jitreg]     ptr@%u %s mode1 off=%u\n", off,
                                 op2 == OP_LOAD ? "LOAD" : "STORE", rd32(fn_ + off + 4));
            }
            if (op2 == OP_LEA && fn_[off + 1] == 0) ptrSlots.insert(static_cast<long>(rd32(fn_ + off + 2)));
            if (op2 == OP_MEMCPY) {
                if (fn_[off + 1] == 0) ptrSlots.insert(static_cast<long>(rd64(fn_ + off + 2)));
                if (fn_[off + 10] == 0) ptrSlots.insert(static_cast<long>(rd64(fn_ + off + 11)));
            }
        }
        std::map<long, std::pair<uint8_t, bool>> slots;
        std::set<long> bad;
        if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
            std::fprintf(stderr, "[jitreg]   loop [%u,%u]\n", L.start, L.end);
        for (uint32_t off : offs_) {
            if (off < L.start || off > L.end) continue;
            if (!spAt_.count(off)) continue;
            const uint8_t op = fn_[off];
            if (op != OP_LOAD && op != OP_STORE) continue;
            const auto& sc = scAt_[off];
            if ((sc.empty() ? 0 : sc.back()) != 0) continue;
            const uint8_t td = fn_[off + 1];
            if (tdFloat(td)) continue;
            const long sl = static_cast<long>(rd32(fn_ + off + 4));
            const uint8_t w = tdBytes(td);
            const bool sg = tdSigned(td);
            auto it = slots.find(sl);
            if (it == slots.end()) slots[sl] = {w, sg};
            else if (it->second.first != w || it->second.second != sg) bad.insert(sl);
        }
        if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
            std::fprintf(stderr, "[jitreg]   loop [%u,%u] slots=%zu\n", L.start, L.end, slots.size());
        int taken = 0;
        for (auto& kv : slots) {
            if (taken >= 2) break;
            const long sl = kv.first;
            if (bad.count(sl) || allocated.count(sl) || ptrSlots.count(sl)) {
                if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
                    std::fprintf(stderr, "[jitreg]   slot %ld rejected bad=%d alloc=%d ptr=%d\n",
                                 sl, int(bad.count(sl)), int(allocated.count(sl)), int(ptrSlots.count(sl)));
                continue;
            }
            int phys = -1;
            // RAX 被 BRANCH 取条件、flush 用；RCX 被变长移位用 → 不分配给循环槽
            for (int c : kPool) if (c != RAX && c != RCX && c != R8 && c != R9 && !usedPhys.count(c)) { phys = c; break; }
            if (phys < 0) break;
            usedPhys.insert(phys);
            allocated.insert(sl);
            loops_.push_back(LoopAlloc{L.start, L.end, phys, sl, kv.second.first, kv.second.second});
            if (std::getenv("JADEIGHT_REGJIT_DEBUG")) {
                std::fprintf(stderr, "[jitreg]     --- loop [%u,%u] slot=%ld ---\n", L.start, L.end, sl);
                for (uint32_t o2 : offs_) {
                    if (o2 < L.start || o2 > L.end) continue;
                    const uint8_t* q = fn_ + o2;
                    std::fprintf(stderr, "[jitreg]     %5u %-14s td=%u r=%u mode=%u off=%u tgt=%u\n",
                                 o2, opName(q[0]).data(), q[1], q[2], q[3],
                                 rd32(fn_ + o2 + 4), rd32(fn_ + o2 + 1));
                }
            }
            if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
                std::fprintf(stderr, "[jitreg] loop [%u,%u] slot=%ld phys=%d w=%u sgn=%d\n",
                             L.start, L.end, sl, phys, unsigned(kv.second.first), int(kv.second.second));
            ++taken;
        }
    }
}

bool Compiler::run(std::vector<uint8_t>& out) {
    if (!analyze()) {
        if (std::getenv("JADEIGHT_REGJIT_DEBUG")) std::fprintf(stderr, "[jitreg] bail: %s\n", why_.c_str());
        return false;
    }
    if (std::getenv("JADEIGHT_DUMP_BC")) {
        for (uint32_t o : offs_) {
            const uint8_t* q = fn_ + o;
            std::fprintf(stderr, "%5u %-12s td=%u r=%u m=%u off=%u tgt=%u\n", o,
                         opName(q[0]).data(), q[1], q[2], q[3], rd32(fn_ + o + 4), rd32(fn_ + o + 1));
        }
    }
    if (std::getenv("JADEIGHT_LOOPALLOC")) {
        bool skip = false;
        if (const char* sk = std::getenv("JADEIGHT_LOOP_SKIP")) {
            char buf[256];
            std::strncpy(buf, sk, sizeof buf - 1); buf[sizeof buf - 1] = 0;
            for (char* tok = std::strtok(buf, ","); tok; tok = std::strtok(nullptr, ","))
                if (static_cast<uint32_t>(std::strtoul(tok, nullptr, 10)) ==
                    static_cast<uint32_t>(fn_ - vm_->module.code())) skip = true;
        }
        if (!skip) planLoops();
        if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
            std::fprintf(stderr, "[jitreg] fn@%ld loops=%zu\n",
                         static_cast<long>(fn_ - vm_->module.code()), loops_.size());
    }
    std::set<uint32_t> targets;
    targets.insert(0);
    for (uint32_t off : offs_) {
        const uint8_t op = fn_[off];
        if (op == OP_JMP || op == OP_BRANCH) targets.insert(rd32(fn_ + off + 1));
    }
    emitPrologue(e_, nullptr);
    e_.movRR(R11, R12);
    e_.aluRR(0x01, R11, R13);
    for (size_t k = 0; k < offs_.size(); ++k) {
        const uint32_t off = offs_[k];
        const uint32_t len = (k + 1 < offs_.size()) ? offs_[k + 1] - off : n_ - off;
        auto it = spAt_.find(off);
        if (it == spAt_.end()) continue;
        if (targets.count(off)) {
            spillAll();
            label(off);
            // 循环头：把被分配的槽从内存装进寄存器（回边也会重新经过这里，语义仍正确）
            for (const LoopAlloc& L : loops_)
                if (L.start == off) loadSlotMem(e_, L.phys, static_cast<int32_t>(L.off), L.w, L.sgn);
        }
        if (!emitInsn(off, len, it->second, scAt_[off])) {
            if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
                std::fprintf(stderr, "[jitreg] emit bail @%u %s\n", off, opName(fn_[off]).data());
            return false;
        }
    }
    for (const Fix& f : fixes_) {
        auto it = labelPos_.find(f.target);
        if (it == labelPos_.end()) return false;
        const int64_t rel = static_cast<int64_t>(it->second) - static_cast<int64_t>(f.at + 4);
        const int32_t r32 = static_cast<int32_t>(rel);
        e_.v[f.at + 0] = static_cast<uint8_t>(r32);
        e_.v[f.at + 1] = static_cast<uint8_t>(r32 >> 8);
        e_.v[f.at + 2] = static_cast<uint8_t>(r32 >> 16);
        e_.v[f.at + 3] = static_cast<uint8_t>(r32 >> 24);
    }
    out = std::move(e_.v);
    if (std::getenv("JADEIGHT_REGJIT_DEBUG"))
        std::fprintf(stderr, "[jitreg] ok fn=%u bc=%u code=%zu\n",
                     unsigned(fn_ - vm_->module.code()), unsigned(n_), out.size());
    if (std::getenv("JADEIGHT_DUMP_REG")) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "/tmp/reg_%u.bin", unsigned(fn_ - vm_->module.code()));
        if (FILE* f = std::fopen(nm, "wb")) { std::fwrite(out.data(), 1, out.size(), f); std::fclose(f); }
    }
    return true;
}

} // namespace

inline bool compileFn(VM* vm, const uint8_t* fnStart, uint32_t fnSize, std::vector<uint8_t>& out) {
    Compiler c(vm, fnStart, fnSize);
    return c.run(out);
}

} // namespace jitreg
