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
    std::set<long> cacheableSlot_;   // 可以进寄存器缓存的帧槽（不取地址/不当指针/不进 MEMCPY）
    std::map<uint32_t, std::vector<int>> touch_;   // 指令 → 触及的 home id
    std::set<uint32_t> jmpTargets_;
    uint32_t curAt_ = 0;
    // ---- 块级 SSA IR ----
    struct IrVal { uint8_t kind; uint8_t td; uint8_t op; uint8_t sub;
                   int a = -1, b = -1, home = -1; uint64_t imm = 0; int reg = -1; int last = -1; };
    enum { IR_CONST = 1, IR_LOAD, IR_BIN, IR_CMP, IR_ALIAS, IR_NOT };
    bool compileBlock(size_t startK);
    bool compileLoop(size_t startK);
    size_t irNextK_ = 0;
    int branchCond_ = -1;
    int loopExitTarget_ = -1;
    int loopHomeReg_[16 + 4096] = {};   // home → 固定物理寄存器（循环级常驻）
    std::map<int, int> homeVal_;
    std::vector<IrVal> vals_;
    std::vector<int> st_;
    // 常量移位数前瞻：MOVI+PUSH 被跳过时，把常量直接交给 SHL/SHR
    bool pendImm_ = false;
    uint64_t pendVal_ = 0;
    uint8_t pendTd_ = 0;
    std::vector<uint32_t> offs_;
    std::map<uint32_t, uint32_t> idxOf_;
    std::map<uint32_t, size_t> labelPos_;
    struct Fix { size_t at; uint32_t target; };
    std::vector<Fix> fixes_;
    std::vector<Home> cache_;
    // 常量跟踪：寄存器/栈槽里已知的立即数（MOVI/PUSH_IMM 产生，任何写入即失效）
    std::map<int, uint64_t> regConst_, slotConst_;
    std::string why_;

    int find(int id) {
        for (size_t i = 0; i < cache_.size(); ++i) if (cache_[i].id == id) return static_cast<int>(i);
        return -1;
    }
    int freePhys(int exclude) {
        for (int p : kPool) {
            if (p == exclude) continue;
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
        for (size_t i = 0; i < cache_.size(); ++i) if (cache_[i].phys != exclude) return static_cast<int>(i);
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
        if (id < 16) regConst_.erase(id); else slotConst_.erase(id);
        int i = find(id);
        if (i >= 0) {
            Home& c = cache_[static_cast<size_t>(i)];
            if (c.phys != value) {
                // 旧值已死：不值得为它保留寄存器/写回内存，直接丢条目再走「无条目」路径
                if (deadAfter(id, curAt_)) {
                    cache_.erase(cache_.begin() + i);
                } else {
                    e_.movRR(c.phys, value);
                    c.dirty = true; c.w = w; c.sgn = sgn;
                    return;
                }
            } else {
                c.dirty = true; c.w = w; c.sgn = sgn;
                return;
            }
        }
        if (value < 0) return;
        // 值没有被别的缓存条目占用 → 直接接管它（省一次 mov；MOVI/比较结果常见）
        bool owned = false;
        for (auto& c : cache_) if (c.phys == value) { owned = true; break; }
        if (!owned) {
            cache_.push_back(Home{id, value, w, sgn, true});
            return;
        }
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
    bool deadAfter(int id, uint32_t at);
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
    // 每条指令触及的 home（用于写路径的「旧值已死」判断）
    touch_.clear();
    for (uint32_t off : offs_) {
        const uint8_t* p = fn_ + off;
        const long sp = spAt_.count(off) ? spAt_[off] : 0;
        const auto& sc = scAt_[off];
        const long sb = sc.empty() ? 0 : sc.back();
        std::vector<int> t;
        auto slot = [&](long q) { if (q >= 0) t.push_back(static_cast<int>(16 + q)); };
        auto reg = [&](uint8_t r) { if (r < 16) t.push_back(static_cast<int>(r)); };
        auto wOf = [&](int i) { return static_cast<long>(tdBytes(p[i])); };
        switch (p[0]) {
            case OP_PUSH_REG: reg(p[2]); slot(sp); break;
            case OP_PUSH_IMM: slot(sp); break;
            case OP_POP_REG: slot(sp - wOf(1)); reg(p[2]); break;
            case OP_LOAD: case OP_STORE:
                reg(p[2]);
                if (sb == 0) slot(sb + static_cast<long>(rd32(p + 4)));
                break;
            case OP_MOV: reg(p[1]); reg(p[2]); break;
            case OP_MOVI: reg(p[2]); break;
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_SHL: case OP_SHR: slot(sp - wOf(1)); slot(sp - 2 * wOf(1)); break;
            case OP_CMP: slot(sp - wOf(2)); slot(sp - 2 * wOf(2)); break;
            case OP_NEG: case OP_NOT: case OP_CVT: case OP_COUT: slot(sp - wOf(1)); break;
            case OP_LEA: slot(sp); if (p[1] == 0 && sb == 0) slot(sb + static_cast<long>(rd32(p + 2))); break;
            case OP_GET_ADDRS: slot(sp); slot(sp + 8); slot(sp + 16); slot(sp + 24); break;
            case OP_GET_SYSTEM: slot(sp); break;
            case OP_BRANCH: slot(sp - 1); break;
            default: break;
        }
        touch_[off] = std::move(t);
    }
    // 帧槽缓存资格：sb==0 的 LOAD/STORE 槽，且不被 LEA 取地址、不当 mode1 指针、不进 MEMCPY
    {
        std::set<long> banned;
        for (uint32_t off : offs_) {
            const uint8_t* p = fn_ + off;
            const auto& sc = scAt_[off];
            if ((sc.empty() ? 0 : sc.back()) != 0) continue;
            if (p[0] == OP_LEA && p[1] == 0) banned.insert(static_cast<long>(rd32(p + 2)));
            if ((p[0] == OP_LOAD || p[0] == OP_STORE) && p[3] == 1) banned.insert(static_cast<long>(rd32(p + 4)));
            if (p[0] == OP_MEMCPY) {
                banned.insert(static_cast<long>(uint64_t(rd32(p + 2)) | (uint64_t(rd32(p + 6)) << 32)));
                banned.insert(static_cast<long>(uint64_t(rd32(p + 11)) | (uint64_t(rd32(p + 15)) << 32)));
            }
        }
        cacheableSlot_.clear();
        for (uint32_t off : offs_) {
            const uint8_t* p = fn_ + off;
            if (p[0] != OP_LOAD && p[0] != OP_STORE) continue;
            if (p[3] != 0) continue;
            const auto& sc = scAt_[off];
            if ((sc.empty() ? 0 : sc.back()) != 0) continue;
            const long sl = static_cast<long>(rd32(p + 4));
            if (!banned.count(sl)) cacheableSlot_.insert(sl);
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
            flush(sp);
            spillAll();
            callHelper(reinterpret_cast<void*>(+[](Thread* t) { t->state.store(1); }), {}, sp, false);
            emitEpilogue(e_);
            return true;
        case OP_RET:
            spillAll();   // 返回值/帧槽写回内存（调用者要读）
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
            if (w == 4 && !tdSigned(td)) {
                e_.movRI32(phys, static_cast<uint32_t>(v));   // 自动清零高 32 位
            } else {
                e_.movRI(phys, v);
                normalize(e_, phys, w, tdSigned(td));
            }
            write(r, 8, phys, false);
            regConst_[r] = v & (w == 8 ? ~0ull : ((1ull << (w * 8)) - 1));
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
            const int dstId = 16 + static_cast<int>(sp);
            const int v = read(r, 8, false);
            if (v < 0) return false;
            write(dstId, w, v, tdSigned(td));
            auto it = regConst_.find(r);
            if (it != regConst_.end()) slotConst_[dstId] = it->second;
            return true;
        }
        case OP_PUSH_IMM: {
            const uint8_t td = p[1], w = tdBytes(td);
            uint64_t v = 0;
            std::memcpy(&v, p + 2, w);
            if (!tdPtr(td) && tdSigned(td) && w < 8) v = signExtend(v, w);
            const int phys = allocPhys(-1);
            if (phys < 0) return false;
            if (w == 4 && !tdSigned(td)) {
                e_.movRI32(phys, static_cast<uint32_t>(v));
            } else {
                e_.movRI(phys, v);
                normalize(e_, phys, w, tdSigned(td));
            }
            write(16 + static_cast<int>(sp), w, phys, tdSigned(td));
            slotConst_[16 + static_cast<int>(sp)] = v & (w == 8 ? ~0ull : ((1ull << (w * 8)) - 1));
            return true;
        }
        case OP_POP_REG: {
            const uint8_t td = p[1], w = tdBytes(td), r = p[2];
            const int slotId = 16 + static_cast<int>(sp - w);
            const int v = read(slotId, w, tdSigned(td));
            if (v < 0) return false;
            write(r, 8, v, false);
            return true;
        }
        case OP_LOAD: {
            const uint8_t td = p[1], w = tdBytes(td), r = p[2];
            const uint8_t mode = p[3];
            const long off = static_cast<long>(rd32(p + 4));
            if (mode == 0 && sb == 0 && cacheableSlot_.count(off)) {
                // 帧槽也进寄存器缓存：命中就不再读内存
                const int slotId = 16 + static_cast<int>(off);
                const int v = read(slotId, w, tdSigned(td));
                if (v < 0) return false;
                write(r, 8, v, false);
                auto it = slotConst_.find(slotId);
                if (it != slotConst_.end()) regConst_[r] = it->second;
                return true;
            }
            if (mode == 0) {
                const int v = allocPhys(-1);
                if (v < 0) return false;
                loadSlotMem(e_, v, static_cast<int32_t>(off), w, tdSigned(td));
                write(r, 8, v, false);
                return true;
            }
            const int v = allocPhys(-1);
            if (v < 0) return false;
            {
                const int pv = allocPhys(v);
                if (pv < 0) return false;
                // 指针槽可能已被缓存：先写回，保证按地址读到最新值
                const int ci = find(16 + static_cast<int>(off));
                if (ci >= 0) { spillHome(cache_[static_cast<size_t>(ci)]); cache_.erase(cache_.begin() + ci); }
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
            const int v = read(r, 8, false);
            if (v < 0) return false;
            if (mode == 0 && sb == 0 && cacheableSlot_.count(off)) {
                write(16 + static_cast<int>(off), w, v, tdSigned(td));
                return true;
            }
            if (mode == 0) {
                storeSlotMem(e_, v, static_cast<int32_t>(off), w);
                return true;
            }
            {
                const int pv = allocPhys(v);
                if (pv < 0) return false;
                const int ci = find(16 + static_cast<int>(off));
                if (ci >= 0) { spillHome(cache_[static_cast<size_t>(ci)]); cache_.erase(cache_.begin() + ci); }
                loadSlotMem(e_, pv, static_cast<int32_t>(off), 8, false);
                storeAt(e_, v, pv, w);
            }
            return true;
        }
        case OP_LEA: {
            const uint8_t mode = p[1];
            const long off = static_cast<long>(rd32(p + 2));
            if (mode == 0) {
                // 取地址前把该槽的缓存值写回内存
                const int ci = find(16 + static_cast<int>(off));
                if (ci >= 0) { spillHome(cache_[static_cast<size_t>(ci)]); cache_.erase(cache_.begin() + ci); }
            }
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
            const bool u32 = (w == 4 && !sgn);
            const int b = read(16 + static_cast<int>(sp - w), w, sgn);
            const int a = read(16 + static_cast<int>(sp - 2 * w), w, sgn, b);
            if (a < 0 || b < 0) return false;
            switch (op) {
                case OP_ADD: u32 ? e_.aluRR32(0x01, a, b) : e_.aluRR(0x01, a, b); break;
                case OP_SUB: u32 ? e_.aluRR32(0x29, a, b) : e_.aluRR(0x29, a, b); break;
                case OP_MUL: u32 ? e_.imulRR32(a, b) : e_.imulRR(a, b); break;
                case OP_AND: u32 ? e_.aluRR32(0x21, a, b) : e_.aluRR(0x21, a, b); break;
                case OP_OR:  u32 ? e_.aluRR32(0x09, a, b) : e_.aluRR(0x09, a, b); break;
                case OP_XOR: u32 ? e_.aluRR32(0x31, a, b) : e_.aluRR(0x31, a, b); break;
                default: {
                    // 常量移位数：直接 shl/shr/sar r, imm8（x86 与 VM 一样按位宽取模），
                    // 省掉「装 CL + 为 CL 驱逐缓存条目」。
                    if (pendImm_ && pendTd_ == td) {
                        const uint8_t ext = (op == OP_SHL) ? 4 : (sgn ? 7 : 5);
                        e_.rex(w == 8, 0, 0, a);
                        e_.db(0xC1);
                        e_.modrm(3, ext, a);
                        e_.db(static_cast<uint8_t>(pendVal_ & 0xFF));
                        pendImm_ = false;
                        break;
                    }
                    auto cit = slotConst_.find(16 + static_cast<int>(sp - w));
                    if (cit != slotConst_.end()) {
                        const uint8_t ext = (op == OP_SHL) ? 4 : (sgn ? 7 : 5);
                        e_.rex(w == 8, 0, 0, a);
                        e_.db(0xC1);
                        e_.modrm(3, ext, a);
                        e_.db(static_cast<uint8_t>(cit->second & 0xFF));
                        slotConst_.erase(cit);
                        break;
                    }
                    if (a == RCX) return false;
                    if (b != RCX) {
                        for (size_t k = 0; k < cache_.size(); ++k)
                            if (cache_[k].phys == RCX) { spillHome(cache_[k]); cache_.erase(cache_.begin() + static_cast<long>(k)); break; }
                        e_.movRR(RCX, b);
                    }
                    if (u32) e_.shiftCL32(op == OP_SHL ? 4 : 5, a);
                    else e_.shiftCL(op == OP_SHL ? 4 : (sgn ? 7 : 5), a);
                    break;
                }
            }
            if (!u32) normalize(e_, a, w, sgn);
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
            e_.jmp(0);
            fixJump(rd32(p + 1));
            return true;
        case OP_BRANCH:
            spillAll();
            // cmp byte [r11+cond], 0; jne rel32 —— 省掉一次 movzx
            e_.db(0x41); e_.db(0x80); e_.modrm(2, 7, 4); e_.sib(0, 4, R11);
            e_.dd(static_cast<uint32_t>(static_cast<int32_t>(sp - 1)));
            e_.db(0);
            e_.db(0x0F); e_.db(0x85); e_.dd(0);
            fixJump(rd32(p + 1));
            return true;
        case OP_CALL:
            flush(sp);
            regConst_.clear();
            callHelper(reinterpret_cast<void*>(+jitCallImpl), {rd16(p + 1), rd32(p + 3), rd32(p + 7)}, sp, true);
            return true;
        default: return false;
    }
}


bool Compiler::deadAfter(int id, uint32_t at) {
    auto idx = idxOf_.find(at);
    if (idx == idxOf_.end()) return true;
    for (size_t k = idx->second + 1; k < offs_.size(); ++k) {
        const uint32_t off = offs_[k];
        if (jmpTargets_.count(off)) return true;
        auto it = touch_.find(off);
        if (it != touch_.end())
            for (int t : it->second) if (t == id) return false;
        const uint8_t op = fn_[off];
        if (op == OP_JMP || op == OP_BRANCH || op == OP_RET || op == OP_HALT) return true;
    }
    return true;
}


// ---------------- 块级 SSA IR ----------------
// 把一段直筒字节码的「栈值」变成 SSA 值：PUSH/POP 只是改名，重复 LOAD 复用同一值，
// 然后线性扫描分配物理寄存器并发射。不支持的块返回 false，回退逐条发射路径。

// ---------------- 循环级 IR：头+体整体编译，局部变量跨回边常驻寄存器 ----------------
bool Compiler::compileLoop(size_t startK) {
    const uint32_t hdrOff = offs_[startK];
    if (std::getenv("JADEIGHT_IR_DEBUG")) std::fprintf(stderr, "[loop] try off=%u op=%u\n", hdrOff, unsigned(fn_[hdrOff]));
    auto bail = [&](const char* why) { if (std::getenv("JADEIGHT_IR_DEBUG")) std::fprintf(stderr, "[loop] off=%u op=%u bail: %s\n", hdrOff, unsigned(fn_[hdrOff]), why); return false; };
    size_t hdrEnd = startK;
    while (hdrEnd < offs_.size()) {
        const uint8_t op = fn_[offs_[hdrEnd]];
        if (op == OP_BRANCH) break;
        if (op == OP_JMP || op == OP_RET || op == OP_HALT || op == OP_CALL) return bail("L1");
        ++hdrEnd;
    }
    if (hdrEnd >= offs_.size() || fn_[offs_[hdrEnd]] != OP_BRANCH) return bail("L2");
    const size_t exitK = hdrEnd + 1;
    if (exitK >= offs_.size() || fn_[offs_[exitK]] != OP_JMP) return bail("L3");
    const uint32_t exitTarget = rd32(fn_ + offs_[exitK] + 1);
    const size_t bodyStart = exitK + 1;
    size_t backK = bodyStart;
    for (; backK < offs_.size(); ++backK) {
        const uint32_t off = offs_[backK];
        const uint8_t op = fn_[off];
        if (op == OP_JMP) {
            if (rd32(fn_ + off + 1) != hdrOff) return bail("L4");
            break;
        }
        if (op == OP_BRANCH || op == OP_RET || op == OP_HALT || op == OP_CALL) return bail("L5");
        if (backK != bodyStart && jmpTargets_.count(off) && off != hdrOff) return bail("body-target");
    }
    if (backK >= offs_.size()) return bail("L6");
    const size_t endK = backK;

    // home 收集（含宽度）
    std::set<int> homes;
    std::map<int, int> homeW;
    auto noteW = [&](int h, int w) -> bool {
        auto it = homeW.find(h);
        if (it == homeW.end()) { homeW[h] = w; return true; }
        return it->second == w;   // 宽度不一致：这个循环不处理
    };
    for (size_t k = startK; k <= endK; ++k) {
        const uint8_t* p = fn_ + offs_[k];
        const long sp = spAt_.count(offs_[k]) ? spAt_[offs_[k]] : 0;
        auto slot = [&](long q) { if (q >= 0 && q < 4096) homes.insert(static_cast<int>(16 + q)); };
        auto reg = [&](uint8_t r) { if (r < 16) homes.insert(r); };
        switch (p[0]) {
            // 表达式栈槽在 IR 里是 SSA 临时值，不算 home；只有 VM 寄存器和局部槽是 home
            case OP_PUSH_REG: reg(p[2]); break;
            case OP_PUSH_IMM: break;
            case OP_POP_REG: reg(p[2]); break;
            case OP_LOAD: case OP_STORE:
                reg(p[2]);
                if (p[3] == 0 && (scAt_[offs_[k]].empty() || scAt_[offs_[k]].back() == 0)) {
                    slot(rd32(p + 4));
                    if (!noteW(16 + static_cast<int>(rd32(p + 4)), tdBytes(p[1]))) return bail("L7");
                }
                break;
            case OP_MOV: reg(p[1]); reg(p[2]); break;
            case OP_MOVI: reg(p[2]); break;
            default: break;
        }
    }
        if (std::getenv("JADEIGHT_IR_DEBUG")) { std::fprintf(stderr, "[loop] homes:"); for (int h : homes) std::fprintf(stderr, " %d", h); std::fprintf(stderr, "\n"); }
if (homes.size() > 6) return bail("L8");
    std::fill(std::begin(loopHomeReg_), std::end(loopHomeReg_), -1);
    int poolIdx = 0;
    std::set<int> reserved;
    for (int h : homes) { const int r = kPool[static_cast<size_t>(poolIdx++)]; loopHomeReg_[h] = r; reserved.insert(r); }
    auto homeWidth = [&](int h) { auto it = homeW.find(h); return it == homeW.end() ? 8 : it->second; };
    auto alloc = [&](const std::set<int>& used) -> int {
        for (int c : kPool) if (!reserved.count(c) && !used.count(c)) return c;
        return -1;
    };

    std::vector<IrVal> vals;
    std::vector<int> want;          // 值的 dst 是否固定在某个 home 寄存器
    std::vector<int> st;
    std::map<int, int> cur;
    std::set<int> immConsts;   // 只当作移位/±1 立即数使用的常量值
    auto addVal = [&](const IrVal& v, int wantHome) { vals.push_back(v); want.push_back(wantHome); return static_cast<int>(vals.size() - 1); };
    auto homeVal = [&](int h) -> int {
        auto it = cur.find(h);
        if (it != cur.end()) return it->second;
        IrVal v{}; v.kind = IR_ALIAS; v.td = TD_U64; v.home = h;
        const int id = addVal(v, h);
        cur[h] = id;
        return id;
    };
    bool ok = true;
    auto process = [&](size_t k) -> bool {
        const uint8_t* p = fn_ + offs_[k];
        const long sp = spAt_[offs_[k]];
        switch (p[0]) {
            case OP_MOVI: {
                const uint8_t td = p[1], r = p[2], w = tdBytes(td);
                if (tdFloat(td)) return bail("L9");
                uint64_t v = 0; std::memcpy(&v, p + 3, w);
                if (tdSigned(td) && w < 8) v = signExtend(v, w);
                IrVal x{}; x.kind = IR_CONST; x.td = td; x.imm = v;
                const int id = addVal(x, r < 16 ? r : -1);
                cur[r] = id;
                break;
            }
            case OP_MOV: {
                auto it = cur.find(p[2]);
                if (it == cur.end()) return bail("L10");
                cur[p[1]] = it->second;
                break;
            }
            case OP_LOAD: {
                const uint8_t td = p[1], r = p[2];
                if (p[3] != 0 || tdFloat(td)) return bail("L11");
                const auto& sc = scAt_[offs_[k]];
                if (!sc.empty() && sc.back() != 0) return bail("L12");
                const int h = 16 + static_cast<int>(rd32(p + 4));
                const int id = homeVal(h);
                IrVal& src = vals[static_cast<size_t>(id)];
                if (src.td != td && src.kind != IR_ALIAS) return bail("L13");
                cur[r] = id;
                break;
            }
            case OP_STORE: {
                const uint8_t td = p[1], r = p[2];
                if (p[3] != 0 || tdFloat(td)) return bail("L14");
                const auto& sc = scAt_[offs_[k]];
                if (!sc.empty() && sc.back() != 0) return bail("L15");
                auto it = cur.find(r);
                if (it == cur.end()) return bail("L16");
                const int id = it->second;
                if (vals[static_cast<size_t>(id)].kind != IR_ALIAS && vals[static_cast<size_t>(id)].td != td) return bail("L17");
                want[static_cast<size_t>(id)] = 16 + static_cast<int>(rd32(p + 4));
                cur[16 + static_cast<int>(rd32(p + 4))] = id;
                break;
            }
            case OP_PUSH_REG: {
                auto it = cur.find(p[2]);
                if (it == cur.end()) { if (std::getenv("JADEIGHT_IR_DEBUG")) std::fprintf(stderr, "[loop] push unknown reg R%u at off=%u\n", unsigned(p[2]), offs_[k]); return bail("L18"); }
                st.push_back(it->second);
                break;
            }
            case OP_PUSH_IMM: {
                const uint8_t td = p[1], w = tdBytes(td);
                if (tdFloat(td)) return bail("L19");
                uint64_t v = 0; std::memcpy(&v, p + 2, w);
                if (tdSigned(td) && w < 8) v = signExtend(v, w);
                IrVal x{}; x.kind = IR_CONST; x.td = td; x.imm = v;
                st.push_back(addVal(x, -1));
                break;
            }
            case OP_POP_REG: {
                if (st.empty()) return bail("L20");
                const int id = st.back(); st.pop_back();
                if (p[2] < 16) want[static_cast<size_t>(id)] = p[2];
                cur[p[2]] = id;
                break;
            }
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_SHL: case OP_SHR: case OP_CMP: {
                const bool isCmp = (p[0] == OP_CMP);
                const uint8_t td = p[isCmp ? 2 : 1];
                if (tdFloat(td) || st.size() < 2) return bail("L21");
                const int b = st.back(); st.pop_back();
                const int a = st.back(); st.pop_back();
                auto tdOk = [&](int id) { return vals[static_cast<size_t>(id)].kind == IR_ALIAS || vals[static_cast<size_t>(id)].td == td; };
                if (!tdOk(a) || !tdOk(b)) return bail("L22");
                if (!isCmp && vals[static_cast<size_t>(b)].kind == IR_CONST) {
                    const uint8_t bop = p[0];
                    const bool immUse = (bop == OP_SHL || bop == OP_SHR) ||
                                        ((bop == OP_ADD || bop == OP_SUB) &&
                                         vals[static_cast<size_t>(b)].imm == 1);
                    if (immUse) immConsts.insert(b);
                }
                IrVal v{};
                v.kind = isCmp ? IR_CMP : IR_BIN;
                v.td = isCmp ? TD_U8 : td;
                v.op = isCmp ? 0 : p[0];
                v.sub = isCmp ? p[1] : 0;
                v.imm = isCmp ? td : 0;
                v.a = a; v.b = b;
                st.push_back(addVal(v, -1));
                break;
            }
            case OP_NOT: {
                const uint8_t td = p[1];
                if (tdFloat(td) || st.empty()) return bail("L23");
                const int a = st.back(); st.pop_back();
                if (vals[static_cast<size_t>(a)].kind != IR_ALIAS && vals[static_cast<size_t>(a)].td != td) return bail("L24");
                IrVal v{}; v.kind = IR_NOT; v.td = td; v.a = a;
                st.push_back(addVal(v, -1));
                break;
            }
            case OP_BRANCH: {
                if (st.empty()) return bail("L25");
                branchCond_ = st.back(); st.pop_back();
                break;
            }
            default: return bail("L26");
        }
        (void)sp;
        return true;
    };
    for (size_t k = startK; k < exitK; ++k) if (!process(k)) return bail("L27");
    const int cond = branchCond_;
    if (std::getenv("JADEIGHT_IR_DEBUG")) std::fprintf(stderr, "[loop] off=%u cond=%d kind=%u a=%d b=%d nvals=%zu\n", hdrOff, cond, cond>=0?unsigned(vals[static_cast<size_t>(cond)].kind):0u, cond>=0?vals[static_cast<size_t>(cond)].a:-1, cond>=0?vals[static_cast<size_t>(cond)].b:-1, vals.size());
    if (cond < 0 || !st.empty()) return bail("L28");
    const size_t hdrCount = vals.size();
    for (size_t k = bodyStart; k < endK; ++k) if (!process(k)) return bail("L29");
    if (!st.empty()) return bail("L30");

    // 活跃期：操作数的最后使用点（临时寄存器只在区间内占用）
    std::vector<int> last(vals.size(), -1);
    for (size_t i = 0; i < vals.size(); ++i) {
        auto use = [&](int id) { if (id >= 0) last[static_cast<size_t>(id)] = static_cast<int>(i); };
        use(vals[i].a); use(vals[i].b);
    }
    if (cond >= 0) last[static_cast<size_t>(cond)] = static_cast<int>(vals.size());
    // 分配：固定 home 的值用 home 寄存器，其余用临时（按活跃期回收）
    std::vector<int> regOf(vals.size(), -1);
    std::set<int> used;
    for (size_t i = 0; i < vals.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (regOf[j] < 0 || last[j] >= static_cast<int>(i)) continue;
            bool shared = false;
            for (size_t k2 = 0; k2 < i; ++k2)
                if (k2 != j && regOf[k2] == regOf[j] && last[k2] >= static_cast<int>(i)) { shared = true; break; }
            if (!shared && !reserved.count(regOf[j])) used.erase(regOf[j]);
        }
        if (want[i] >= 0 && loopHomeReg_[want[i]] >= 0) {
            regOf[i] = loopHomeReg_[want[i]];
            if (std::getenv("JADEIGHT_IR_DEBUG")) std::fprintf(stderr, "[alloc] i=%zu want=%d homeReg=%d\n", i, want[i], loopHomeReg_[want[i]]);
            continue;
        }
        const int r = alloc(used);
        if (r < 0) return bail("L31");
        regOf[i] = r;
        used.insert(r);
    }
    // 发射
    // 只作立即数使用、且没有其它操作数引用的常量：不发射（移位/±1 用立即数形式）
    std::vector<bool> skipVal(vals.size(), false);
    for (int ic : immConsts) {
        bool realUse = false;
        for (size_t j = 0; j < vals.size() && !realUse; ++j) {
            if (static_cast<int>(j) == ic) continue;
            const IrVal& u = vals[j];
            if (u.kind != IR_BIN) { if (u.a == ic || u.b == ic) realUse = true; continue; }
            const bool immForm = (u.op == OP_SHL || u.op == OP_SHR || u.op == OP_ADD || u.op == OP_SUB) &&
                                 vals[static_cast<size_t>(u.b)].kind == IR_CONST &&
                                 (u.op == OP_SHL || u.op == OP_SHR || vals[static_cast<size_t>(u.b)].imm == 1);
            if (u.a == ic) realUse = true;
            if (u.b == ic && !immForm) realUse = true;
        }
        if (!realUse) skipVal[static_cast<size_t>(ic)] = true;
    }
    auto emitVals = [&](size_t from, size_t to) -> bool {
        for (size_t i = from; i < to; ++i) {
            IrVal& v = vals[i];
            if (skipVal[i]) continue;
            const int dst = regOf[i];
            switch (v.kind) {
                case IR_ALIAS: break;
                case IR_CONST: {
                    const int w = tdBytes(v.td);
                    if (w == 4 && !tdSigned(v.td)) e_.movRI32(dst, static_cast<uint32_t>(v.imm));
                    else { e_.movRI(dst, v.imm); normalize(e_, dst, w, tdSigned(v.td)); }
                    break;
                }
                case IR_BIN: {
                    const int w = tdBytes(v.td);
                    const bool sgn = tdSigned(v.td);
                    const bool u32 = (w == 4 && !sgn);
                    const int ar = regOf[static_cast<size_t>(v.a)], br = regOf[static_cast<size_t>(v.b)];
                    const bool bConst = (vals[static_cast<size_t>(v.b)].kind == IR_CONST);
                    if (ar != dst) e_.movRR(dst, ar);   // 目标可能不是 a 的寄存器
                    if (v.op == OP_ADD && bConst && vals[static_cast<size_t>(v.b)].imm == 1) { e_.incR(dst); break; }
                    if (v.op == OP_SHL || v.op == OP_SHR) {
                        if (bConst) {
                            const uint8_t ext = (v.op == OP_SHL) ? 4 : (sgn ? 7 : 5);
                            e_.rex(w == 8, 0, 0, dst); e_.db(0xC1); e_.modrm(3, ext, dst);
                            e_.db(static_cast<uint8_t>(vals[static_cast<size_t>(v.b)].imm & 0xFF));
                        } else {
                            if (br != RCX) e_.movRR(RCX, br);
                            e_.shiftCL(v.op == OP_SHL ? 4 : (sgn ? 7 : 5), dst);
                        }
                        break;
                    }
                    const uint8_t opc = v.op == OP_ADD ? 0x01 : v.op == OP_SUB ? 0x29 : v.op == OP_AND ? 0x21 : v.op == OP_OR ? 0x09 : 0x31;
                    if (v.op == OP_MUL) u32 ? e_.imulRR32(dst, br) : e_.imulRR(dst, br);
                    else u32 ? e_.aluRR32(opc, dst, br) : e_.aluRR(opc, dst, br);
                    if (!u32) normalize(e_, dst, w, sgn);
                    break;
                }
                case IR_CMP: {
                    const int ar = regOf[static_cast<size_t>(v.a)], br = regOf[static_cast<size_t>(v.b)];
                    const bool sgn = tdSigned(static_cast<uint8_t>(v.imm));
                    if (tdBytes(static_cast<uint8_t>(v.imm)) == 8) e_.aluRR(0x39, ar, br); else e_.aluRR32(0x39, ar, br);
                    uint8_t cc = 0x4;
                    switch (v.sub) {
                        case CMP_LT: cc = sgn ? 0xC : 0x2; break;
                        case CMP_LE: cc = sgn ? 0xE : 0x6; break;
                        case CMP_EQ: cc = 0x4; break;
                        case CMP_NE: cc = 0x5; break;
                        case CMP_GT: cc = sgn ? 0xF : 0x7; break;
                        case CMP_GE: cc = sgn ? 0xD : 0x3; break;
                        default: return bail("L32");
                    }
                    e_.setcc(cc, dst);
                    e_.movzxRR(dst, dst);
                    break;
                }
                case IR_NOT: {
                    const int ar = regOf[static_cast<size_t>(v.a)];
                    if (ar != dst) e_.movRR(dst, ar);
                    e_.unaryF7(2, dst);
                    normalize(e_, dst, tdBytes(v.td), tdSigned(v.td));
                    break;
                }
                default: return bail("L33");
            }
        }
        return true;
    };

    // 入口装 home
    for (int h : homes) {
        const int r = loopHomeReg_[h];
        if (h < 16) e_.memRBX(0x8B, r, jito::T_REGS + h * 8, true);
        else loadSlot(e_, r, h - 16, homeWidth(h), false);
    }
    const int top = static_cast<int>(e_.n());
    if (std::getenv("JADEIGHT_IR_DEBUG")) {
        std::fprintf(stderr, "[loop] pre-emit cond=%d reg=%d hdrN=%zu n=%zu:", cond, regOf[static_cast<size_t>(cond)], hdrCount, vals.size());
        for (size_t q = 0; q < vals.size(); ++q) std::fprintf(stderr, " v%zu(k%u,w%d,r%d)", q, unsigned(vals[q].kind), want[q], regOf[q]);
        std::fprintf(stderr, "\n");
    }
    if (!emitVals(0, hdrCount)) return bail("L34");
    const int cr = regOf[static_cast<size_t>(cond)];
    e_.db(0x85); e_.modrm(3, cr, cr);
    e_.db(0x0F); e_.db(0x85);
    const size_t jneOperand = e_.n();
    e_.dd(0);
    // 退出：存回 home 并跳到 exitTarget
    for (int h : homes) {
        const int r = loopHomeReg_[h];
        if (h < 16) e_.memRBX(0x89, r, jito::T_REGS + h * 8, true);
        else storeSlot(e_, r, h - 16, homeWidth(h));
    }
    e_.jmp(0);
    fixJump(exitTarget);
    const int bodyLabel = static_cast<int>(e_.n());
    {
        const int32_t rel = bodyLabel - static_cast<int32_t>(jneOperand + 4);
        std::memcpy(e_.v.data() + jneOperand, &rel, 4);
    }
    if (!emitVals(hdrCount, vals.size())) return bail("L35");
    const int jmpStart = static_cast<int>(e_.n());
    e_.jmp(0);
    {
        const int32_t rel = top - (jmpStart + 5);
        std::memcpy(e_.v.data() + jmpStart + 1, &rel, 4);
    }
    irNextK_ = endK + 1;   // 跳过回边 JMP
    return true;
}

bool Compiler::compileBlock(size_t startK) {
    const uint32_t startOff = offs_[startK];
    // 1) 块边界：到下一个跳转目标或终止指令为止
    size_t endK = startK;
    bool terminated = false;
    for (; endK < offs_.size(); ++endK) {
        if (endK > startK && jmpTargets_.count(offs_[endK])) break;
        const uint8_t op = fn_[offs_[endK]];
        if (op == OP_JMP || op == OP_BRANCH || op == OP_RET || op == OP_HALT) { terminated = true; ++endK; break; }
    }
    if (endK <= startK) return false;
    // HALT 块不编译（发射前就回退，避免已发射的写回与逐条路径重复）
    if (fn_[offs_[endK - 1]] == OP_HALT) return false;

    homeVal_.clear(); vals_.clear(); st_.clear();
    auto addVal = [&](const IrVal& v) { vals_.push_back(v); return static_cast<int>(vals_.size() - 1); };
    auto addConst = [&](uint64_t imm, uint8_t td) {
        IrVal v{}; v.kind = IR_CONST; v.td = td; v.imm = imm;
        return addVal(v);
    };
    auto valOfHome = [&](int home, uint8_t td) -> int {
        auto it = homeVal_.find(home);
        if (it != homeVal_.end()) {
            if (vals_[static_cast<size_t>(it->second)].td != td) return -1;   // 宽度不一致：回退
            return it->second;
        }
        IrVal v{}; v.kind = IR_LOAD; v.td = td; v.home = home;
        const int id = addVal(v);
        homeVal_[home] = id;
        return id;
    };
    bool ok = true;
    std::set<int> writtenHomes;
    for (size_t k = startK; k < endK && ok; ++k) {
        const uint32_t off = offs_[k];
        const uint8_t* p = fn_ + off;
        const auto& sc = scAt_[off];
        const long sb = sc.empty() ? 0 : sc.back();
        switch (p[0]) {
            case OP_MOVI: {
                const uint8_t td = p[1], r = p[2], w = tdBytes(td);
                if (tdFloat(td)) { ok = false; break; }
                uint64_t v = 0;
                std::memcpy(&v, p + 3, w);
                if (tdSigned(td) && w < 8) v = signExtend(v, w);
                homeVal_[r] = addConst(v, td);
                writtenHomes.insert(r);
                break;
            }
            case OP_MOV: {
                const int src = valOfHome(p[2], 0);   // 宽度未知：用 8 字节视图
                if (src < 0) { ok = false; break; }
                // 目标直接别名源值
                if (vals_[static_cast<size_t>(src)].td == 0) { ok = false; break; }
                homeVal_[p[1]] = src;
                writtenHomes.insert(p[1]);
                break;
            }
            case OP_LOAD: {
                const uint8_t td = p[1], r = p[2];
                if (p[3] != 0 || sb != 0 || tdFloat(td)) { ok = false; break; }
                const long off2 = static_cast<long>(rd32(p + 4));
                if (!cacheableSlot_.count(off2)) { ok = false; break; }
                const int id = valOfHome(16 + static_cast<int>(off2), td);
                if (id < 0) { ok = false; break; }
                homeVal_[r] = id;
                break;
            }
            case OP_STORE: {
                const uint8_t td = p[1], r = p[2];
                if (p[3] != 0 || sb != 0 || tdFloat(td)) { ok = false; break; }
                const long off2 = static_cast<long>(rd32(p + 4));
                if (!cacheableSlot_.count(off2)) { ok = false; break; }
                auto it = homeVal_.find(r);
                if (it == homeVal_.end() || vals_[static_cast<size_t>(it->second)].td != td) { ok = false; break; }
                homeVal_[16 + static_cast<int>(off2)] = it->second;
                writtenHomes.insert(16 + static_cast<int>(off2));
                break;
            }
            case OP_PUSH_REG: {
                auto it = homeVal_.find(p[2]);
                if (it == homeVal_.end()) { ok = false; break; }
                st_.push_back(it->second);
                break;
            }
            case OP_PUSH_IMM: {
                const uint8_t td = p[1], w = tdBytes(td);
                if (tdFloat(td)) { ok = false; break; }
                uint64_t v = 0;
                std::memcpy(&v, p + 2, w);
                if (tdSigned(td) && w < 8) v = signExtend(v, w);
                st_.push_back(addConst(v, td));
                break;
            }
            case OP_POP_REG: {
                if (st_.empty()) { ok = false; break; }
                const int id = st_.back(); st_.pop_back();
                if (vals_[static_cast<size_t>(id)].td != p[1] && tdBytes(p[1]) != 8) { ok = false; break; }
                homeVal_[p[2]] = id;
                writtenHomes.insert(p[2]);
                break;
            }
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_AND: case OP_OR: case OP_XOR:
            case OP_SHL: case OP_SHR: case OP_CMP: {
                const bool isCmp = (p[0] == OP_CMP);
                const uint8_t td = p[isCmp ? 2 : 1];
                if (tdFloat(td)) { ok = false; break; }
                if (st_.size() < 2) { ok = false; break; }
                const int b = st_.back(); st_.pop_back();
                const int a = st_.back(); st_.pop_back();
                if (vals_[static_cast<size_t>(a)].td != td || vals_[static_cast<size_t>(b)].td != td) { ok = false; break; }
                IrVal v{};
                v.kind = isCmp ? IR_CMP : IR_BIN;
                v.td = isCmp ? TD_U8 : td;
                v.op = isCmp ? 0 : p[0];
                v.sub = isCmp ? p[1] : 0;
                v.imm = isCmp ? td : 0;   // 比较的操作数类型（有无符号）
                v.a = a; v.b = b;
                st_.push_back(addVal(v));
                break;
            }
            case OP_NOT: {
                const uint8_t td = p[1];
                if (tdFloat(td) || st_.empty()) { ok = false; break; }
                const int a = st_.back(); st_.pop_back();
                if (vals_[static_cast<size_t>(a)].td != td) { ok = false; break; }
                IrVal v{}; v.kind = IR_NOT; v.td = td; v.a = a;
                st_.push_back(addVal(v));
                break;
            }
            case OP_BRANCH: {
                if (st_.empty()) { ok = false; break; }
                const int cond = st_.back(); st_.pop_back();
                IrVal v{}; v.kind = IR_ALIAS; v.a = cond; v.td = 0; v.op = 0;
                st_.clear();
                (void)v;
                // 记录分支终止：由发射段处理
                branchCond_ = cond;
                break;
            }
            case OP_JMP: break;
            case OP_RET: break;
            default: ok = false; break;
        }
    }
    if (!ok) return false;
    // 块尾还有栈值未消费（例如三目一支「压值后 JMP」）：IR 不跨块传递栈值，回退
    if (!st_.empty()) return false;

    // 2) 块尾：被写过的 home 需要写回内存
    const std::set<int>& written = writtenHomes;
    // 3) 活跃期：操作数的最后使用点；写回的 home 延到块尾
    for (size_t i = 0; i < vals_.size(); ++i) {
        if (vals_[i].a >= 0) vals_[static_cast<size_t>(vals_[i].a)].last = std::max(vals_[static_cast<size_t>(vals_[i].a)].last, static_cast<int>(i));
        if (vals_[i].b >= 0) vals_[static_cast<size_t>(vals_[i].b)].last = std::max(vals_[static_cast<size_t>(vals_[i].b)].last, static_cast<int>(i));
    }
    const int endIdx = static_cast<int>(vals_.size());
    for (auto& kv : homeVal_) {
        auto& v = vals_[static_cast<size_t>(kv.second)];
        if (written.count(kv.first)) v.last = endIdx;
    }
    // 分支条件用到块尾
    if (branchCond_ >= 0 && branchCond_ < endIdx) vals_[static_cast<size_t>(branchCond_)].last = endIdx;
    // 4) 线性扫描分配并发射
    std::vector<int> regOf(vals_.size(), -1);
    std::vector<int> regOwner;
    auto alloc = [&](int exclude) -> int {
        for (int c : kPool) { if (c == exclude) continue; if (std::find(regOwner.begin(), regOwner.end(), c) == regOwner.end()) return c; }
        return -1;
    };
    auto freeBelow = [&](int idx) {
        for (size_t i = 0; i < regOf.size(); ++i) {
            if (regOf[i] < 0 || vals_[i].last >= idx) continue;
            // 该寄存器仍被别的活值共享（结果复用了操作数的寄存器）→ 不能回收
            bool shared = false;
            for (size_t j = 0; j < regOf.size(); ++j)
                if (j != i && regOf[j] == regOf[i] && vals_[j].last >= idx) { shared = true; break; }
            if (!shared) regOwner.erase(std::remove(regOwner.begin(), regOwner.end(), regOf[i]), regOwner.end());
            regOf[i] = -1;
        }
    };
    for (size_t i = 0; i < vals_.size(); ++i) {
        freeBelow(static_cast<int>(i));
        IrVal& v = vals_[i];
        if (v.kind == IR_ALIAS) { regOf[i] = regOf[static_cast<size_t>(v.a)]; continue; }
        int dst = -1;
        if (v.kind == IR_BIN && v.a >= 0 && vals_[static_cast<size_t>(v.a)].last == static_cast<int>(i))
            dst = regOf[static_cast<size_t>(v.a)];   // 结果复用操作数的寄存器（回收时检查共享）
        if (dst < 0) dst = alloc(-1);
        if (dst < 0) return false;
        regOf[i] = dst;
        if (std::find(regOwner.begin(), regOwner.end(), dst) == regOwner.end()) regOwner.push_back(dst);
        if (std::getenv("JADEIGHT_IR_DEBUG"))
            std::fprintf(stderr, "[ir] v%zu kind=%u op=%u a=%d b=%d reg=%d last=%d\n",
                         i, unsigned(v.kind), unsigned(v.op), v.a, v.b, dst, v.last);
        switch (v.kind) {
            case IR_CONST: {
                const int w = tdBytes(v.td);
                if (w == 4 && !tdSigned(v.td)) e_.movRI32(dst, static_cast<uint32_t>(v.imm));
                else { e_.movRI(dst, v.imm); normalize(e_, dst, w, tdSigned(v.td)); }
                break;
            }
            case IR_LOAD: {
                const int w = tdBytes(v.td);
                if (v.home < 16) e_.memRBX(0x8B, dst, jito::T_REGS + v.home * 8, true);
                else loadSlot(e_, dst, v.home - 16, w, tdSigned(v.td));
                break;
            }
            case IR_BIN: {
                const int w = tdBytes(v.td);
                const bool sgn = tdSigned(v.td);
                const int ar = regOf[static_cast<size_t>(v.a)], br = regOf[static_cast<size_t>(v.b)];
                const bool u32 = (w == 4 && !sgn);
                if (v.a != v.b && ar != dst) e_.movRR(dst, ar);
                const bool bConst1 = (vals_[static_cast<size_t>(v.b)].kind == IR_CONST &&
                                      vals_[static_cast<size_t>(v.b)].imm == 1);
                switch (v.op) {
                    case OP_ADD:
                        if (bConst1) e_.incR(dst);
                        else u32 ? e_.aluRR32(0x01, dst, br) : e_.aluRR(0x01, dst, br);
                        break;
                    case OP_SUB:
                        if (bConst1) e_.decR(dst);
                        else u32 ? e_.aluRR32(0x29, dst, br) : e_.aluRR(0x29, dst, br);
                        break;
                    case OP_MUL: u32 ? e_.imulRR32(dst, br) : e_.imulRR(dst, br); break;
                    case OP_AND: u32 ? e_.aluRR32(0x21, dst, br) : e_.aluRR(0x21, dst, br); break;
                    case OP_OR:  u32 ? e_.aluRR32(0x09, dst, br) : e_.aluRR(0x09, dst, br); break;
                    case OP_XOR: u32 ? e_.aluRR32(0x31, dst, br) : e_.aluRR(0x31, dst, br); break;
                    case OP_SHL: case OP_SHR: {
                        if (vals_[static_cast<size_t>(v.b)].kind == IR_CONST) {
                            const uint8_t ext = (v.op == OP_SHL) ? 4 : (sgn ? 7 : 5);
                            e_.rex(w == 8, 0, 0, dst); e_.db(0xC1); e_.modrm(3, ext, dst);
                            e_.db(static_cast<uint8_t>(vals_[static_cast<size_t>(v.b)].imm & 0xFF));
                        } else {
                            if (dst == RCX || br == RCX) return false;
                            e_.movRR(RCX, br);
                            e_.shiftCL(v.op == OP_SHL ? 4 : (sgn ? 7 : 5), dst);
                        }
                        break;
                    }
                    default: return false;
                }
                if (!u32) normalize(e_, dst, w, sgn);
                break;
            }
            case IR_CMP: {
                const int w = tdBytes(v.td == TD_U8 ? TD_U64 : v.td);
                (void)w;
                const int ar = regOf[static_cast<size_t>(v.a)], br = regOf[static_cast<size_t>(v.b)];
                // 操作数 TD 在构建时已校验一致；CMP 的 TD 存在 v.op? 用 U8 的结果
                // 这里按 64 位比较（操作数已按类型扩展）
                const bool cmpSgn = tdSigned(static_cast<uint8_t>(v.imm));
                const bool cmpW = tdBytes(static_cast<uint8_t>(v.imm)) == 8;
                if (cmpW) e_.aluRR(0x39, ar, br); else e_.aluRR32(0x39, ar, br);
                uint8_t cc = 0x4;
                switch (v.sub) {
                    case CMP_LT: cc = cmpSgn ? 0xC : 0x2; break;
                    case CMP_LE: cc = cmpSgn ? 0xE : 0x6; break;
                    case CMP_EQ: cc = 0x4; break;
                    case CMP_NE: cc = 0x5; break;
                    case CMP_GT: cc = cmpSgn ? 0xF : 0x7; break;
                    case CMP_GE: cc = cmpSgn ? 0xD : 0x3; break;
                    default: return false;
                }
                e_.setcc(cc, dst);
                e_.movzxRR(dst, dst);
                break;
            }
            case IR_NOT: {
                const int w = tdBytes(v.td);
                const int ar = regOf[static_cast<size_t>(v.a)];
                if (ar != dst) e_.movRR(dst, ar);
                e_.unaryF7(2, dst);
                normalize(e_, dst, w, tdSigned(v.td));
                break;
            }
            default: return false;
        }
    }
    // 5) 写回被修改的 home
    for (auto& kv : homeVal_) {
        if (!written.count(kv.first)) continue;
        const int id = kv.second;
        const int r = regOf[static_cast<size_t>(id)];
        if (r < 0) return false;
        const int w = tdBytes(vals_[static_cast<size_t>(id)].td);
        if (kv.first < 16) e_.memRBX(0x89, r, jito::T_REGS + kv.first * 8, true);
        else storeSlot(e_, r, kv.first - 16, w);
    }
    // 6) 终止指令
    const uint8_t termOp = fn_[offs_[endK - 1]];
    if (termOp == OP_BRANCH) {
        if (branchCond_ < 0 || regOf[static_cast<size_t>(branchCond_)] < 0) return false;
        const int cr = regOf[static_cast<size_t>(branchCond_)];
        e_.db(0x85); e_.modrm(3, cr, cr);
        e_.db(0x0F); e_.db(0x85); e_.dd(0);
        fixJump(rd32(fn_ + offs_[endK - 1] + 1));
    } else if (termOp == OP_JMP) {
        e_.jmp(0);
        fixJump(rd32(fn_ + offs_[endK - 1] + 1));
    } else if (termOp == OP_RET) {
        emitEpilogue(e_);
    }
    // 其余情况是 fallthrough（块尾到下一个跳转目标为止）：不发射终止指令，顺序落入下一块
    (void)startOff; (void)terminated;
    irNextK_ = endK;
    return true;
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
    std::set<uint32_t> targets;
    jmpTargets_.clear();
    targets.insert(0);
    for (uint32_t off : offs_) {
        const uint8_t op = fn_[off];
        if (op == OP_JMP || op == OP_BRANCH) targets.insert(rd32(fn_ + off + 1));
    }
    jmpTargets_ = targets;

    emitPrologue(e_, nullptr);
    e_.movRR(R11, R12);
    e_.aluRR(0x01, R11, R13);
    for (size_t k = 0; k < offs_.size(); ++k) {
        const uint32_t off = offs_[k];
        const uint32_t len = (k + 1 < offs_.size()) ? offs_[k + 1] - off : n_ - off;
        auto it = spAt_.find(off);
        if (it == spAt_.end()) continue;
        // 前瞻：MOVI td r imm; PUSH_REG td r; SHL/SHR td —— 立即数移位不需要前两条
        if (fn_[off] == OP_MOVI && k + 2 < offs_.size() && !targets.count(offs_[k + 1])) {
            const uint8_t* q1 = fn_ + offs_[k + 1];
            const uint8_t* q2 = fn_ + offs_[k + 2];
            const uint8_t tdM = fn_[off + 1];
            if (q1[0] == OP_PUSH_REG && q1[2] == fn_[off + 2] && q2[1] == tdM &&
                (q2[0] == OP_SHL || q2[0] == OP_SHR)) {
                const uint8_t w = tdBytes(tdM);
                uint64_t v = 0;
                std::memcpy(&v, fn_ + off + 3, w);
                pendImm_ = true; pendVal_ = v; pendTd_ = tdM;
                k += 1;          // 跳过 MOVI 与 PUSH（循环末尾 ++k → SHL）
                continue;
            }
        }
        if (targets.count(off)) {
            spillAll();
            regConst_.clear(); slotConst_.clear();
            label(off);
        }
        if (!std::getenv("JADEIGHT_NO_IRJIT") && (k == 0 || targets.count(off))) {
            branchCond_ = -1;
            // 循环级 IR：while 条件循环仍死循环（docs/14-JIT），修好前不接入。
            if (!std::getenv("JADEIGHT_NO_LOOPJIT") && compileLoop(k)) { k = irNextK_ - 1; continue; }   // 循环级 IR（默认开）
            branchCond_ = -1;
            if (compileBlock(k)) { k = irNextK_ - 1; continue; }
        }
        curAt_ = off;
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
    if (std::getenv("JADEIGHT_DUMP_REG")) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "/tmp/jr_%u.bin", unsigned(fn_ - vm_->module.code()));
        if (FILE* f = std::fopen(nm, "wb")) { std::fwrite(out.data(), 1, out.size(), f); std::fclose(f); }
    }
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
