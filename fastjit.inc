// ==================== 快速模板 JIT（fastjit.inc，被 main.cpp 包含） ====================
// x86-64 模板 JIT：每条 opcode 直接翻译成原生指令序列。
// 编译时间微秒级；JMP_IND 用原生跳转表 O(1)。语义与解释器逐字节一致。
//
// 执行模型：
//   - 函数签名 Fn = void(*)(uint8_t* argPtr, uint8_t* retPtr, void* manager)
//   - 数据栈/作用域栈/寄存器文件 Regs[16] 全部预分配在原生栈帧（alloca 式）
//   - 固定寄存器：r13=数据栈基址 r14=stackPtr r15=zuoYongYv(深度) rbx=SCOPE_BASE(缓存)
//     r12=作用域栈基址 rbp=帧基址
//   - STACK_INIT 只重置 sp/dep/scope[0]（帧已预分配）；数据栈不动态扩容
//     （需 STACK_INIT 覆盖最深用量；已知局限）
//   - GET_ADDRS 需要 DataSave*：needDS 时 prologue 经 jitMakeDS 现场建、exit 时 jitFreeDS
//   - 复杂指令（EXTERN_CALL/DL_*/FUNC_CALL/JIT_SUBMIT/MEMCPY/原子/COUT/分配器）
//     调用 main.cpp 里现成的运行期辅助函数，语义与解释器完全一致
//   - 不支持的 opcode → 编译失败返回 nullptr（调用方退回解释器）

#include <sys/mman.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace fastjit {

using Fn = void (*)(uint8_t*, uint8_t*, void*);

// ============ x86-64 编码器 ============
struct X86 {
    uint8_t* c;            // nullptr = 干跑（只计数，求精确大小）
    size_t cap, n = 0;
    bool bad = false;
    X86(uint8_t* buf, size_t cap_) : c(buf), cap(cap_) {}
    void u8(uint8_t v)   { n += 1; if (c) { if (n > cap) { bad = true; return; } c[n - 1] = v; } }
    void u16(uint16_t v) { n += 2; if (c) { if (n > cap) { bad = true; return; } c[n - 2] = (uint8_t)v; c[n - 1] = (uint8_t)(v >> 8); } }
    void u32(uint32_t v) { n += 4; if (c) { if (n > cap) { bad = true; return; } for (int i = 0; i < 4; ++i) c[n - 4 + i] = (uint8_t)(v >> (8 * i)); } }
    void u64(uint64_t v) { n += 8; if (c) { if (n > cap) { bad = true; return; } for (int i = 0; i < 8; ++i) c[n - 8 + i] = (uint8_t)(v >> (8 * i)); } }
    void rex(bool w, bool r, bool x, bool b) { u8(0x40 | (w ? 8 : 0) | (r ? 4 : 0) | (x ? 2 : 0) | (b ? 1 : 0)); }
    void modrm(uint8_t mod, uint8_t reg, uint8_t rm) { u8((mod << 6) | ((reg & 7) << 3) | (rm & 7)); }
    void sib(uint8_t ss, uint8_t idx, uint8_t base) { u8((ss << 6) | ((idx & 7) << 3) | (base & 7)); }
    static uint8_t modOf(int64_t disp) { return (disp == 0) ? 0 : ((disp >= -128 && disp <= 127) ? 1 : 2); }
    size_t here() { return n; }

    // ---- 寄存器 <-> 寄存器 ----
    void movRR(uint8_t dst, uint8_t src) { rex(1, dst >> 3, 0, src >> 3); u8(0x8B); modrm(3, dst, src); }
    void movRR32(uint8_t dst, uint8_t src) { rex(0, dst >> 3, 0, src >> 3); u8(0x8B); modrm(3, dst, src); }
    void addRR32(uint8_t a, uint8_t b) { rex(0, a >> 3, 0, b >> 3); u8(0x03); modrm(3, a, b); }
    void subRR32(uint8_t a, uint8_t b) { rex(0, a >> 3, 0, b >> 3); u8(0x2B); modrm(3, a, b); }
    void addRR(uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x03); modrm(3, a, b); }
    void subRR(uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x2B); modrm(3, a, b); }
    void andRR(uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x23); modrm(3, a, b); }
    void orRR (uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x0B); modrm(3, a, b); }
    void xorRR(uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x33); modrm(3, a, b); }
    void cmpRR(uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x3B); modrm(3, a, b); }
    void cmpRR32(uint8_t a, uint8_t b) { rex(0, a >> 3, 0, b >> 3); u8(0x3B); modrm(3, a, b); }
    void xorR32(uint8_t r) { rex(0, r >> 3, 0, r >> 3); u8(0x31); modrm(3, r, r); }
    void movImm32(uint8_t reg, uint32_t imm) { rex(0, 0, 0, reg >> 3); u8(0xB8 | (reg & 7)); u32(imm); }
    void movabs(uint8_t reg, uint64_t imm) { rex(1, 0, 0, reg >> 3); u8(0xB8 | (reg & 7)); u64(imm); }
    void addR64Imm(uint8_t reg, int64_t imm) { rex(1, 0, 0, reg >> 3); if (imm >= -128 && imm <= 127) { u8(0x83); modrm(3, 0, reg); u8((uint8_t)(int8_t)imm); } else { u8(0x81); modrm(3, 0, reg); u32((uint32_t)imm); } }
    void subR64Imm(uint8_t reg, int64_t imm) { rex(1, 0, 0, reg >> 3); if (imm >= -128 && imm <= 127) { u8(0x83); modrm(3, 5, reg); u8((uint8_t)(int8_t)imm); } else { u8(0x81); modrm(3, 5, reg); u32((uint32_t)imm); } }
    void andR64Imm8(uint8_t reg, uint8_t imm) { rex(1, 0, 0, reg >> 3); u8(0x83); modrm(3, 4, reg); u8(imm); }
    void cmpR64Imm32(uint8_t reg, uint32_t imm) { rex(1, 0, 0, reg >> 3); u8(0x81); modrm(3, 7, reg); u32(imm); }
    void cmpR32Imm32(uint8_t reg, uint32_t imm) { rex(0, 0, 0, reg >> 3); u8(0x81); modrm(3, 7, reg); u32(imm); }
    void testRR(uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x85); modrm(3, a, b); }
    void testR32(uint8_t a, uint8_t b) { rex(0, a >> 3, 0, b >> 3); u8(0x85); modrm(3, a, b); }
    void imulR64(uint8_t a, uint8_t b) { rex(1, a >> 3, 0, b >> 3); u8(0x0F); u8(0xAF); modrm(3, a, b); }
    void imulR32(uint8_t a, uint8_t b) { rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0xAF); modrm(3, a, b); }
    void divR64(uint8_t r) { rex(1, 0, 0, r >> 3); u8(0xF7); modrm(3, 6, r); }
    void idivR64(uint8_t r) { rex(1, 0, 0, r >> 3); u8(0xF7); modrm(3, 7, r); }
    void divR32(uint8_t r) { rex(0, 0, 0, r >> 3); u8(0xF7); modrm(3, 6, r); }
    void idivR32(uint8_t r) { rex(0, 0, 0, r >> 3); u8(0xF7); modrm(3, 7, r); }
    void cqo() { u8(0x48); u8(0x99); }
    void cdq() { u8(0x99); }
    void shlCl(uint8_t r, bool w64) { if (w64) rex(1, 0, 0, r >> 3); else rex(0, 0, 0, r >> 3); u8(0xD3); modrm(3, 4, r); }
    void shrCl(uint8_t r, bool w64) { if (w64) rex(1, 0, 0, r >> 3); else rex(0, 0, 0, r >> 3); u8(0xD3); modrm(3, 5, r); }
    void sarCl(uint8_t r, bool w64) { if (w64) rex(1, 0, 0, r >> 3); else rex(0, 0, 0, r >> 3); u8(0xD3); modrm(3, 7, r); }
    void shrR64Imm1(uint8_t r) { rex(1, 0, 0, r >> 3); u8(0xC1); modrm(3, 5, r); u8(1); }   // shr r64, 1
    void notR64(uint8_t r) { rex(1, 0, 0, r >> 3); u8(0xF7); modrm(3, 2, r); }
    void notR32(uint8_t r) { rex(0, 0, 0, r >> 3); u8(0xF7); modrm(3, 2, r); }
    void xorAlImm8(uint8_t v) { u8(0x34); u8(v); }
    void xorAxImm16(uint16_t v) { u8(0x66); u8(0x35); u16(v); }
    void setcc(uint8_t cc, uint8_t reg8) { u8(0x0F); u8(cc); modrm(3, reg8, reg8); }
    void movzxR32(uint8_t dst, uint8_t src) { rex(0, dst >> 3, 0, src >> 3); u8(0x0F); u8(0xB6); modrm(3, dst, src); } // movzx r32, r8
    void movzxW32(uint8_t dst, uint8_t src) { rex(0, dst >> 3, 0, src >> 3); u8(0x0F); u8(0xB7); modrm(3, dst, src); } // movzx r32, r16
    void andAlCl() { u8(0x20); u8(0xC8); }
    void pushR(uint8_t r) { if (r >= 8) rex(0, 0, 0, 1); u8(0x50 | (r & 7)); }
    void popR(uint8_t r) { if (r >= 8) rex(0, 0, 0, 1); u8(0x58 | (r & 7)); }
    void ret() { u8(0xC3); }

    // ---- [rbp+disp]（帧：寄存器文件 / 槽位）----
    void rbpModrm(uint8_t reg, int64_t disp) {
        uint8_t mod = modOf(disp);
        if (mod == 0) mod = 1;   // base=101(rbp) 的 mod=00 是 RIP 相对寻址，disp=0 必须 mod=01+disp8(0)
        modrm(mod, reg, 5);
        if (mod == 1) u8((uint8_t)(int8_t)disp); else if (mod == 2) u32((uint32_t)disp);
    }
    void loadRbp(uint8_t w, uint8_t reg, int64_t disp) { // reg = [rbp+disp]（w<8 零扩展）
        if (w == 2) u8(0x66);
        rex(w >= 4, reg >> 3, 0, 0);
        if (w == 1) { u8(0x0F); u8(0xB6); } else if (w == 2) { u8(0x0F); u8(0xB7); } else u8(0x8B);
        rbpModrm(reg, disp);
    }
    void storeRbp(uint8_t w, uint8_t reg, int64_t disp) { // [rbp+disp] = reg
        if (w == 2) u8(0x66);
        rex(w >= 4, reg >> 3, 0, 0);
        u8(w == 1 ? 0x88 : 0x89);
        rbpModrm(reg, disp);
    }
    void leaRbp(uint8_t reg, int64_t disp) { rex(1, reg >> 3, 0, 0); u8(0x8D); rbpModrm(reg, disp); }

    // ---- [r13 + idx*1 + disp]（VM 栈寻址；idx = R14(栈顶) 或 RBX(作用域基址)）----
    void r13modrm(uint8_t reg, uint8_t idx, int64_t disp) {
        uint8_t mod = modOf(disp);
        if (mod == 0) mod = 1;   // base=101(r13) 的 mod=00 是 RIP 相对寻址，disp=0 必须 mod=01+disp8(0)
        modrm(mod, reg, 4);
        sib(0, idx, 5);
        if (mod == 1) u8((uint8_t)(int8_t)disp); else if (mod == 2) u32((uint32_t)disp);
    }
    void loadR13(uint8_t w, uint8_t reg, uint8_t idx, int64_t disp, bool sx = false) {
        if (w == 8) { rex(1, reg >> 3, idx >> 3, 1); u8(0x8B); r13modrm(reg, idx, disp); }
        else if (w == 4) { rex(0, reg >> 3, idx >> 3, 1); u8(0x8B); r13modrm(reg, idx, disp); }
        else if (w == 2) { rex(sx, reg >> 3, idx >> 3, 1); u8(0x0F); u8(sx ? 0xBF : 0xB7); r13modrm(reg, idx, disp); }
        else { rex(sx, reg >> 3, idx >> 3, 1); u8(0x0F); u8(sx ? 0xBE : 0xB6); r13modrm(reg, idx, disp); }
    }
    void storeR13(uint8_t w, uint8_t reg, uint8_t idx, int64_t disp) {
        if (w == 2) u8(0x66);
        rex(w == 8, reg >> 3, idx >> 3, 1);
        u8(w == 1 ? 0x88 : 0x89);
        r13modrm(reg, idx, disp);
    }
    void storeR13Imm32(uint8_t idx, int64_t disp, uint32_t imm) {
        rex(0, 0, idx >> 3, 1); u8(0xC7);
        uint8_t mod = modOf(disp);
        if (mod == 0) mod = 1;   // base=101(r13) 的 mod=00 是 disp32/RIP 相对寻址，disp=0 必须 mod=01+disp8(0)
        modrm(mod, 0, 4);
        sib(0, idx, 5);
        if (mod == 1) u8((uint8_t)(int8_t)disp); else if (mod == 2) u32((uint32_t)disp);
        u32(imm);
    }
    void leaR13(uint8_t reg, uint8_t idx, int64_t disp) { rex(1, reg >> 3, idx >> 3, 1); u8(0x8D); r13modrm(reg, idx, disp); }
    // ALU：reg op= [r13+idx+disp]（03 家族：add 03, or 0B, and 23, sub 2B, xor 33, cmp 3B）
    void aluR13(uint8_t op, uint8_t w, uint8_t reg, uint8_t idx, int64_t disp) {
        static const uint8_t ALU[6] = { 0x03, 0x0B, 0x23, 0x2B, 0x33, 0x3B };
        rex(w == 8, reg >> 3, idx >> 3, 1); u8(ALU[op]); r13modrm(reg, idx, disp);
    }
    void imulR13(uint8_t w, uint8_t reg, uint8_t idx, int64_t disp) {
        rex(w == 8, reg >> 3, idx >> 3, 1); u8(0x0F); u8(0xAF); r13modrm(reg, idx, disp);
    }
    // 寄存器文件：[rbp + regsOff + r*8]
    void regLoad(uint8_t r, uint8_t scratch) { loadRbp(8, scratch, regsOffConst + (r & 15) * 8); }
    void regStore(uint8_t r, uint8_t scratch) { storeRbp(8, scratch, regsOffConst + (r & 15) * 8); }
    static constexpr int64_t regsOffConst = -184;

    // ---- SSE ----
    void movsdR13(uint8_t xmm, uint8_t idx, int64_t disp) { u8(0xF2); rex(0, xmm >> 3, idx >> 3, 1); u8(0x0F); u8(0x10); r13modrm(xmm, idx, disp); }
    void storeSdR13(uint8_t xmm, uint8_t idx, int64_t disp) { u8(0xF2); rex(0, xmm >> 3, idx >> 3, 1); u8(0x0F); u8(0x11); r13modrm(xmm, idx, disp); }
    void movssR13(uint8_t xmm, uint8_t idx, int64_t disp) { u8(0xF3); rex(0, xmm >> 3, idx >> 3, 1); u8(0x0F); u8(0x10); r13modrm(xmm, idx, disp); }
    void storeSsR13(uint8_t xmm, uint8_t idx, int64_t disp) { u8(0xF3); rex(0, xmm >> 3, idx >> 3, 1); u8(0x0F); u8(0x11); r13modrm(xmm, idx, disp); }
    void addSd(uint8_t a, uint8_t b) { u8(0xF2); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x58); modrm(3, a, b); }
    void subSd(uint8_t a, uint8_t b) { u8(0xF2); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x5C); modrm(3, a, b); }
    void mulSd(uint8_t a, uint8_t b) { u8(0xF2); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x59); modrm(3, a, b); }
    void divSd(uint8_t a, uint8_t b) { u8(0xF2); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x5E); modrm(3, a, b); }
    void addSs(uint8_t a, uint8_t b) { u8(0xF3); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x58); modrm(3, a, b); }
    void subSs(uint8_t a, uint8_t b) { u8(0xF3); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x5C); modrm(3, a, b); }
    void mulSs(uint8_t a, uint8_t b) { u8(0xF3); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x59); modrm(3, a, b); }
    void divSs(uint8_t a, uint8_t b) { u8(0xF3); rex(0, a >> 3, 0, b >> 3); u8(0x0F); u8(0x5E); modrm(3, a, b); }
    void ucomisd(uint8_t a, uint8_t b) { u8(0x66); u8(0x0F); u8(0x2E); modrm(3, a, b); }
    void ucomiss(uint8_t a, uint8_t b) { u8(0x66); u8(0x0F); u8(0x2F); modrm(3, a, b); }
    void cvtsi2sdR64(uint8_t xmm, uint8_t reg) { u8(0xF2); rex(1, xmm >> 3, 0, reg >> 3); u8(0x0F); u8(0x2A); modrm(3, xmm, reg); }
    void cvtsi2sdR32(uint8_t xmm, uint8_t reg) { u8(0xF2); rex(0, xmm >> 3, 0, reg >> 3); u8(0x0F); u8(0x2A); modrm(3, xmm, reg); }
    void cvtsi2ssR32(uint8_t xmm, uint8_t reg) { u8(0xF3); rex(0, xmm >> 3, 0, reg >> 3); u8(0x0F); u8(0x2A); modrm(3, xmm, reg); }
    void cvttsd2siR32(uint8_t xmm, uint8_t reg) { u8(0xF2); rex(0, reg >> 3, 0, xmm >> 3); u8(0x0F); u8(0x2C); modrm(3, reg, xmm); }
    void cvttss2siR32(uint8_t xmm, uint8_t reg) { u8(0xF3); rex(0, reg >> 3, 0, xmm >> 3); u8(0x0F); u8(0x2C); modrm(3, reg, xmm); }
    void cvtss2sd(uint8_t xmm) { u8(0xF3); u8(0x0F); u8(0x5A); modrm(3, xmm, xmm); }
    void movqXmmR64(uint8_t xmm, uint8_t reg) { u8(0x66); rex(1, xmm >> 3, 0, reg >> 3); u8(0x0F); u8(0x6E); modrm(3, xmm, reg); }
    void movdXmmR32(uint8_t xmm, uint8_t reg) { u8(0x66); rex(0, xmm >> 3, 0, reg >> 3); u8(0x0F); u8(0x6E); modrm(3, xmm, reg); }

    // ---- 控制流（返回 disp32 字段位置，供事后回填）----
    size_t jmpRel32() { size_t f = n + 1; u8(0xE9); u32(0); return f; }
    size_t jccRel32(uint8_t cc) { size_t f = n + 2; u8(0x0F); u8(cc); u32(0); return f; }
    size_t leaRip(uint8_t reg) { size_t f = n + 3; rex(1, reg >> 3, 0, 0); u8(0x8D); modrm(0, reg, 5); u32(0); return f; }
    void jmpIndRcxRax() { u8(0xFF); u8(0x24); u8(0xC1); }  // jmp qword [rcx+rax*8]
    size_t callRel32(uintptr_t target) { size_t f = n + 1; u8(0xE8); u32(0); return f; }
};

// ============ 编译器 ============
struct Compiler {
    const uint8_t* bc; size_t size; uint32_t entry;
    uint64_t bcBase, sizeAddr;
    X86 x;
    bool unsupported = false;
    std::vector<size_t> starts;
    std::unordered_map<size_t, size_t> blocks;         // bcOff -> codeOff
    std::vector<std::pair<size_t, size_t>> bcPatches;  // (disp32 pos, 目标 bcOff)
    std::vector<std::pair<size_t, size_t>> codePatches;// (disp32 pos, 目标 codeOff)
    std::vector<std::pair<size_t, uintptr_t>> callPatches;
    std::vector<size_t> tablePatches;                  // lea rip 占位位置 → 跳转表
    size_t exitOK = 0, exitErr = 0;
    uint32_t stackMax = 0, scopeMax = 0;
    bool needDS = false;
    static constexpr int64_t regsOff = -184, dsSlot = -56, mgrSlot = -48;
    int64_t scopeOff = 0, stackOff = 0;
    size_t frameSize = 0;

    Compiler(const uint8_t* bc_, size_t size_, uint32_t entry_, uint64_t base_, uint64_t sa_, uint8_t* buf, size_t cap)
        : bc(bc_), size(size_), entry(entry_), bcBase(base_), sizeAddr(sa_), x(buf, cap) {}

    static size_t lenOf(uint8_t op) { // 与解释器相同的长度表
        switch (op) {
        case OP_REG_MOVI_U8: return 3;
        case OP_REG_MOVI_U16: return 4;
        case OP_REG_MOVI_U32: return 6;
        case OP_REG_MOVI_U64: return 10;
        case OP_REG_MOV: return 3;
        case OP_REG_PUSH_U8: case OP_REG_PUSH_U16: case OP_REG_PUSH_U32: case OP_REG_PUSH_U64: return 2;
        case OP_REG_POP_U8: case OP_REG_POP_U16: case OP_REG_POP_U32: case OP_REG_POP_U64: return 2;
        case OP_REG_LOAD_U8: case OP_REG_LOAD_U16: case OP_REG_LOAD_U32: case OP_REG_LOAD_U64: return 11;
        case OP_REG_STORE_U8: case OP_REG_STORE_U16: case OP_REG_STORE_U32: case OP_REG_STORE_U64: return 11;
        case OP_STACK_INIT: return 9;
        case OP_JMP: return 5;
        case OP_SHORT_JMP: return 2;
        case OP_STACK_PTR_MOVE: return 5;
        case OP_NEW_STACK: return 9;
        case OP_NEW_HEAP: return 13;
        case OP_DEL_HEAP: return 5;
        case OP_IF_GOTO: return 6;
        case OP_LEA: return 10;
        case OP_MOVI_U32: return 5;
        case OP_NEW_ARRAY: return 13;
        case OP_FREE_ARRAY: return 5;
        case OP_ATOMIC_LOAD_U32: case OP_ATOMIC_LOAD_U64:
        case OP_ATOMIC_STORE_U32: case OP_ATOMIC_STORE_U64:
        case OP_ATOMIC_XCHG_U32: case OP_ATOMIC_XCHG_U64:
        case OP_ATOMIC_CAS_U32: case OP_ATOMIC_CAS_U64:
        case OP_ATOMIC_ADD_U32: case OP_ATOMIC_ADD_U64: return 11;
        case OP_EXTERN_CALL: return 10;
        case OP_DL_REG: return 9;
        case OP_DL_CALL: return 13;
        case OP_FUNC_CALL: return 13;
        case OP_JIT_SUBMIT: return 9;
        case OP_MEMCPY: return 27;
        default: return 1;
        }
    }

    // ---- 跳转 / 修补（pos 一律为 disp32 字段位置）----
    void jmpTo(size_t targetBcOff) { bcPatches.push_back({ x.jmpRel32(), targetBcOff }); }
    void jccToBc(uint8_t cc, size_t targetBcOff) { bcPatches.push_back({ x.jccRel32(cc), targetBcOff }); }
    void jmpToExitOK() { codePatches.push_back({ x.jmpRel32(), (size_t)-2 }); }
    void jmpToExitErr() { codePatches.push_back({ x.jmpRel32(), (size_t)-1 }); }
    void jmpToCode(size_t codeOff) { codePatches.push_back({ x.jmpRel32(), codeOff }); }
    void jccToCode(uint8_t cc, size_t codeOff) { codePatches.push_back({ x.jccRel32(cc), codeOff }); }
    // 绝对地址间接调用（mmap 的 JIT 缓冲与二进制文本段在 ASLR 下可能远超 ±2GB，
    // rel32 调用会溢出；movabs+call rax 恒可用）
    void callAbs(uintptr_t target) { x.movabs(0, target); x.u8(0xFF); x.u8(0xD0); }
    void patchRel32(size_t pos, size_t targetCodeOff) {
        int64_t rel = (int64_t)targetCodeOff - (int64_t)pos - 4;
        if (x.c) memcpy(x.c + pos, &rel, 4);
    }
    void patchCall(size_t pos, uintptr_t target) {
        int64_t rel = (int64_t)target - (int64_t)((uintptr_t)x.c + pos + 4);
        if (x.c) memcpy(x.c + pos, &rel, 4);
    }

    // ---- 语义发射 ----
    void pushRegW(uint8_t w, uint8_t reg) { x.storeR13(w, reg, 14, 0); x.addR64Imm(14, w); }
    void pushImm64(uint64_t v) { x.movabs(0, v); pushRegW(8, 0); }
    void popRegW(uint8_t w, uint8_t reg) { x.subR64Imm(14, w); x.loadR13(w, reg, 14, 0); }
    // 栈上二元整数运算：pop b, pop a, push (a op b)（w 字节，截断语义）
    void binOpStack(uint8_t aluIdx, uint8_t w) { // aluIdx: 0=add 3=sub（AND/OR 走专用函数）
        x.subR64Imm(14, 2 * w);
        if (w == 8 || w == 4) {
            x.loadR13(w, 0, 14, 0);                 // a = [sp]
            x.aluR13(aluIdx, w, 0, 14, w);          // a op b（b = [sp+w]）
            x.storeR13(w, 0, 14, 0);
        } else {
            x.loadR13(w, 0, 14, 0);                 // a
            x.loadR13(w, 1, 14, w);                 // b（w<4 必须单独装载，防越读）
            if (aluIdx == 0) x.addRR32(0, 1);
            else if (aluIdx == 3) x.subRR32(0, 1);
            x.storeR13(w, 0, 14, 0);
        }
        x.addR64Imm(14, w);
    }
    void andStack(uint8_t w) {
        x.subR64Imm(14, 2 * w);
        if (w == 8 || w == 4) { x.loadR13(w, 0, 14, w); x.aluR13(2, w, 0, 14, 0); x.storeR13(w, 0, 14, 0); }
        else { x.loadR13(w, 0, 14, w); x.loadR13(w, 1, 14, 0); x.andRR(0, 1); x.storeR13(w, 0, 14, 0); }
        x.addR64Imm(14, w);
    }
    void orStack(uint8_t w) {
        x.subR64Imm(14, 2 * w);
        if (w == 8 || w == 4) { x.loadR13(w, 0, 14, w); x.aluR13(1, w, 0, 14, 0); x.storeR13(w, 0, 14, 0); }
        else { x.loadR13(w, 0, 14, w); x.loadR13(w, 1, 14, 0); x.orRR(0, 1); x.storeR13(w, 0, 14, 0); }
        x.addR64Imm(14, w);
    }
    void mulStack(uint8_t w) {
        x.subR64Imm(14, 2 * w);
        if (w == 8 || w == 4) { x.loadR13(w, 0, 14, w); x.imulR13(w, 0, 14, 0); x.storeR13(w, 0, 14, 0); }
        else { x.loadR13(w, 0, 14, w); x.loadR13(w, 1, 14, 0); x.imulR32(0, 1); x.storeR13(w, 0, 14, 0); }
        x.addR64Imm(14, w);
    }
    void notStack(uint8_t w) {
        x.subR64Imm(14, w);
        if (w == 8) { x.loadR13(8, 0, 14, 0); x.notR64(0); x.storeR13(8, 0, 14, 0); }
        else if (w == 4) { x.loadR13(4, 0, 14, 0); x.notR32(0); x.storeR13(4, 0, 14, 0); }
        else if (w == 2) { x.loadR13(2, 0, 14, 0); x.xorAxImm16(0xFFFF); x.storeR13(2, 0, 14, 0); }
        else { x.loadR13(1, 0, 14, 0); x.xorAlImm8(0xFF); x.storeR13(1, 0, 14, 0); }
        x.addR64Imm(14, w);
    }
    // 除：pop b, pop a → push(a/b)；b==0 → 0；有符号 MIN/-1 → MIN（与解释器一致）
    void divStack(bool sgn, uint8_t w) {
        x.subR64Imm(14, 2 * w);
        if (w == 8) { x.loadR13(8, 0, 14, 0); x.loadR13(8, 1, 14, w); }
        else if (w == 4) { x.loadR13(4, 0, 14, 0); x.loadR13(4, 1, 14, 4); }
        else { x.loadR13(w, 0, 14, 0, sgn); x.loadR13(w, 1, 14, w, sgn); } // w<4 有符号先符号扩展
        std::vector<size_t> local;   // 本指令内占位：jnz→L1, jmp→Ldone, [sgn: jcc→L2, jcc→L2, jmp→Ldone]
        x.testRR(1, 1);
        local.push_back(x.jccRel32(0x85));                               // jnz L1（b != 0）
        x.xorR32(0);                                                     // b == 0 → 0
        local.push_back(x.jmpRel32());                                   // jmp Ldone
        size_t l1 = x.here();                                            // L1: 除法路径
        size_t l2 = l1;                                                  // L2: 有符号 MIN 检查通过后的除法
        if (w == 8) {
            if (sgn) {
                x.cmpR64Imm32(1, 0xFFFFFFFFu);
                local.push_back(x.jccRel32(0x85));                             // b != -1 → L2
                x.cmpR64Imm32(0, 0x80000000u);
                local.push_back(x.jccRel32(0x85));                             // a != MIN → L2
                local.push_back(x.jmpRel32());                                 // MIN/-1 → Ldone（rax=MIN）
                l2 = x.here();
                x.cqo(); x.idivR64(1);
            } else { x.xorR32(2); x.divR64(1); }
        } else if (w == 4) {
            if (sgn) {
                x.cmpR32Imm32(1, 0xFFFFFFFFu);
                local.push_back(x.jccRel32(0x85));
                x.cmpR32Imm32(0, 0x80000000u);
                local.push_back(x.jccRel32(0x85));
                local.push_back(x.jmpRel32());
                l2 = x.here();
                x.cdq(); x.idivR32(1);
            } else { x.xorR32(2); x.divR32(1); }
        } else {
            if (sgn) { x.cqo(); x.idivR64(1); }
            else { x.xorR32(2); x.divR64(1); }
        }
        size_t ldone = x.here();
        patchRel32(local[0], l1);
        patchRel32(local[1], ldone);
        for (size_t i = 2; i < local.size(); ++i) patchRel32(local[i], (i == local.size() - 1) ? ldone : l2);
        x.storeR13(w, 0, 14, 0); x.addR64Imm(14, w);
    }
    // 比较：pop b, pop a → push u8（cmp a, b 语义）
    void cmpStack(uint8_t setcc_, uint8_t w, bool sgn) {
        x.subR64Imm(14, 2 * w);
        if (w == 8) { x.loadR13(8, 0, 14, 0); x.loadR13(8, 1, 14, w); x.cmpRR(0, 1); }
        else if (w == 4) { x.loadR13(4, 0, 14, 0); x.loadR13(4, 1, 14, 4); x.cmpRR32(0, 1); }
        else { x.loadR13(w, 0, 14, 0, sgn); x.loadR13(w, 1, 14, w, sgn); x.cmpRR(0, 1); }
        x.setcc(setcc_, 0); x.movzxR32(0, 0);
        x.storeR13(1, 0, 14, 0); x.addR64Imm(14, 1);
    }
    void cmpFloatStack(uint8_t setcc_, uint8_t w, bool eqNeedsP) {
        x.subR64Imm(14, 2 * w);
        if (w == 8) { x.movsdR13(0, 14, 0); x.movsdR13(1, 14, w); x.ucomisd(0, 1); }
        else { x.movssR13(0, 14, 0); x.movssR13(1, 14, w); x.ucomiss(0, 1); }
        if (eqNeedsP) { x.setcc(0x94, 0); x.setcc(0x9B, 1); x.andAlCl(); }
        else x.setcc(setcc_, 0);
        x.movzxR32(0, 0);
        x.storeR13(1, 0, 14, 0); x.addR64Imm(14, 1);
    }
    // 移位：pop b(次数), pop a → push(a <<|>> b)
    void shiftStack(uint8_t kind, uint8_t w) { // 0=shl 1=shr_u 2=sar
        x.subR64Imm(14, 2 * w);
        x.loadR13(w, 1, 14, w);                    // count = b
        static const uint8_t mask[4] = { 0x3F, 0x1F, 0x0F, 0x07 };
        uint8_t m = mask[w == 8 ? 0 : (w == 4 ? 1 : (w == 2 ? 2 : 3))];
        x.andR64Imm8(1, m);
        x.loadR13(w, 0, 14, 0, kind == 2);         // a（sar 需要符号扩展）
        if (kind == 0) x.shlCl(0, w == 8);
        else if (kind == 1) x.shrCl(0, w == 8);
        else x.sarCl(0, w == 8);
        x.storeR13(w, 0, 14, 0); x.addR64Imm(14, w);
    }
    // 数学函数：pop W 字节 → double → call → push f64
    void mathStack(uintptr_t fn, uint8_t w, bool sgn, bool isFloat) {
        x.subR64Imm(14, w);
        if (isFloat) {
            if (w == 8) x.movsdR13(0, 14, 0);
            else { x.movssR13(0, 14, 0); x.cvtss2sd(0); }
        } else {
            if (sgn) {
                x.loadR13(w, 0, 14, 0, true);
                if (w == 4) x.cvtsi2sdR32(0, 0); else x.cvtsi2sdR64(0, 0);
            } else {
                // 无符号 → double：2*(v>>1) + (v&1)（精确，符合舍入）
                x.loadR13(w, 0, 14, 0);
                x.movRR(1, 0); x.shrR64Imm1(1);            // rcx = v>>1（无符号逻辑右移）
                x.andR64Imm8(0, 1);                        // rax = v&1
                x.cvtsi2sdR64(0, 1);                       // xmm0 = (double)(v>>1)（< 2^63 精确）
                x.addSd(0, 0);                             // xmm0 *= 2
                x.cvtsi2sdR64(1, 0);                       // xmm1 = (double)(v&1)
                x.addSd(0, 1);                             // xmm0 += xmm1
            }
        }
        callAbs(fn);
        x.storeSdR13(0, 14, 0); x.addR64Imm(14, 8);
    }
    // u32→f64（2^32 技巧，精确）
    void u32ToDouble() {
        x.cvtsi2sdR32(0, 0);
        x.testR32(0, 0);
        codePatches.push_back({ x.jccRel32(0x89 /*jns*/), 0 });
        x.movabs(0, 0x41F0000000000000ull); x.movqXmmR64(1, 0);
        x.addSd(0, 1);
        codePatches.back().second = x.here();   // jns 目标
    }
    // 弹 W 字节调 COUT
    void coutStack(uint8_t w, uintptr_t fn) {
        x.subR64Imm(14, w);
        x.loadR13(w, 7, 14, 0);   // rdi
        callAbs(fn);
    }
    // resolve(mode, off) → 地址进 rdi
    void resolveAddr(uint8_t mode, int64_t offv, uint8_t reg) {
        if (mode == 0) x.leaR13(reg, 3, offv);
        else x.loadR13(8, reg, 3, offv);
    }
    // regs[r] = [rax]（w 字节零扩展）
    void loadWFromRax(uint8_t w, uint8_t reg) {
        if (w == 8) { x.rex(1, reg >> 3, 0, 0); x.u8(0x8B); x.modrm(0, reg, 0); }
        else if (w == 4) { x.rex(0, reg >> 3, 0, 0); x.u8(0x8B); x.modrm(0, reg, 0); }
        else if (w == 2) { x.rex(0, reg >> 3, 0, 0); x.u8(0x0F); x.u8(0xB7); x.modrm(0, reg, 0); }
        else { x.rex(0, reg >> 3, 0, 0); x.u8(0x0F); x.u8(0xB6); x.modrm(0, reg, 0); }
    }
    void storeWToRcx(uint8_t w, uint8_t reg) {   // [rcx] = reg（REG_STORE 地址在 rcx）
        if (w == 2) x.u8(0x66);
        x.rex(w == 8, reg >> 3, 0, 0);
        x.u8(w == 1 ? 0x88 : 0x89);
        x.modrm(0, reg, 1);
    }

    bool translate() {
        // 解码：指令起始 / 栈容量 / GET_ADDRS
        for (size_t off = 0; off < size; ) {
            starts.push_back(off);
            const uint8_t op = bc[off];
            if (op == OP_STACK_INIT) {
                stackMax = std::max(stackMax, rdBE<uint32_t>(bc + off + 1));
                scopeMax = std::max(scopeMax, rdBE<uint32_t>(bc + off + 5));
            } else if (op == OP_GET_ADDRS) {
                needDS = true;
            }
            off += lenOf(op);
        }
        if (stackMax == 0) stackMax = 4096;
        if (scopeMax == 0) scopeMax = 64;
        scopeOff = 184 + (int64_t)scopeMax * 8;
        stackOff = scopeOff + stackMax;
        frameSize = ((size_t)stackOff + 15) & ~(size_t)15;
        frameSize += 8;   // 6 次 push 后 rsp≡8 → 补 8 使调用对齐

        // ---- prologue ----
        x.pushR(5); x.movRR(5, 4);                     // push rbp; mov rbp, rsp
        x.pushR(3); x.pushR(12); x.pushR(13); x.pushR(14); x.pushR(15);
        x.storeRbp(8, 2, mgrSlot);                     // mgr 槽
        x.leaRbp(13, -stackOff);                       // r13 = 数据栈基址
        x.leaRbp(12, -scopeOff);                       // r12 = 作用域栈基址
        x.xorR32(14);                                  // sp = 0
        x.movImm32(15, 1);                             // dep = 1
        x.xorR32(3);                                   // scope base = 0
        { x.rex(1, 0, 0, 1); x.u8(0xC7); x.modrm(0, 0, 4); x.sib(0, 4, 4); x.u32(0); } // mov qword [r12], 0
        x.xorR32(0);                                   // 清零寄存器文件 R0..R13
        for (int r = 0; r < 14; ++r) x.storeRbp(8, 0, regsOff + r * 8);
        x.storeRbp(8, 7, regsOff + 15 * 8);            // R15 = argPtr（调用约定，清零后设置）
        x.storeRbp(8, 6, regsOff + 14 * 8);            // R14 = retPtr（调用约定，清零后设置）
        x.subR64Imm(4, (int64_t)frameSize);
        if (needDS) {
            x.movRR(7, 13);                            // rdi = stack
            x.movImm32(6, stackMax);                   // esi = stackMax
            x.movRR(2, 12);                            // rdx = scope
            x.xorR32(1);                               // ecx = 0
            x.loadRbp(8, 8, mgrSlot);                  // r8 = mgr
            callAbs(reinterpret_cast<uintptr_t>(&jitMakeDS));
            x.storeRbp(8, 0, dsSlot);
        }
        jmpTo(entry);

        // ---- 逐条发射 ----
        for (size_t off : starts) {
            blocks[off] = x.here();
            emitInstr(off);
            if (unsupported || x.bad) return false;
        }
        if (!blocks.count(entry)) return false;        // entry 必须是合法指令起始

        // ---- 出口 ----
        exitOK = x.here();
        if (needDS) { x.loadRbp(8, 7, dsSlot); callAbs(reinterpret_cast<uintptr_t>(&jitFreeDS)); }
        emitEpilogue();
        exitErr = x.here();
        emitEpilogue();

        // ---- 回填 ----
        for (auto& [pos, bcOff] : bcPatches) {
            size_t t = blocks.count(bcOff) ? blocks[bcOff] : exitErr;
            patchRel32(pos, t);
        }
        for (auto& [pos, codeOff] : codePatches) {
            size_t t = (codeOff == (size_t)-1) ? exitErr : (codeOff == (size_t)-2) ? exitOK : codeOff;
            patchRel32(pos, t);
        }
        for (auto& [pos, target] : callPatches) patchCall(pos, target);
        // 跳转表（JMP_IND）：bytecode 偏移 → 原生地址
        size_t tableOff = (x.n + 7) & ~(size_t)7;
        for (size_t pos : tablePatches) patchRel32(pos, tableOff);
        if (x.c) {
            uint8_t* table = x.c + tableOff;
            uint8_t* errAddr = x.c + exitErr;
            for (size_t off = 0; off < size; ++off) {
                auto it = blocks.find(off);
                uint8_t* a = (it != blocks.end()) ? x.c + it->second : errAddr;
                memcpy(table + off * 8, &a, 8);
            }
        }
        return true;
    }
    void emitEpilogue() {
        x.addR64Imm(4, (int64_t)frameSize);
        x.popR(15); x.popR(14); x.popR(13); x.popR(12); x.popR(3); x.popR(5);
        x.ret();
    }

    void emitInstr(size_t off) {
        const uint8_t* p = bc + off;
        const uint8_t op = p[0];
        switch (op) {
        case OP_ERR_END: jmpToExitErr(); break;
        case OP_END: jmpToExitOK(); break;
        case OP_STACK_INIT:
            x.leaRbp(13, -stackOff);
            x.xorR32(14); x.movImm32(15, 1);
            { x.rex(1, 0, 0, 1); x.u8(0xC7); x.modrm(0, 0, 4); x.sib(0, 4, 4); x.u32(0); }
            x.xorR32(3);
            break;
        case OP_JMP: jmpTo(rdBE<uint32_t>(p + 1)); break;
        case OP_SHORT_JMP: { uint8_t d = p[1]; jmpTo((d > 0x7F) ? (off - (d - 129)) : (off + d + 2)); break; }
        case OP_IF_GOTO:
            if (p[1] != 0) { /* 顺序执行 */ }
            else jmpTo(rdBE<uint32_t>(p + 2));
            break;
        case OP_SCOPE_PUSH:
            { x.rex(1, 1, 1, 1); x.u8(0x89); x.modrm(0, 6, 4); x.sib(3, 7, 4); } // [r12+r15*8] = r14
            x.addR64Imm(15, 1);
            x.movRR(3, 14);                              // rbx = r14（新基址）
            break;
        case OP_SCOPE_POP:
            // 语义：--dep; sp = scopeStack[dep]; SCOPE_BASE = scopeStack[dep-1]
            x.subR64Imm(15, 1);
            { x.rex(1, 0, 1, 1); x.u8(0x8B); x.modrm(0, 0, 4); x.sib(3, 7, 4); } // rax = scopeStack[dep]
            x.movRR(14, 0);                                   // sp = scopeStack[dep]
            { x.rex(1, 0, 1, 1); x.u8(0x8B); x.u8(0x44); x.sib(3, 7, 4); x.u8(0xF8); } // rax = scopeStack[dep-1]
            x.movRR(3, 0);                                   // SCOPE_BASE = scopeStack[dep-1]
            break;
        case OP_STACK_PTR_MOVE: {
            uint32_t v = rdBE<uint32_t>(p + 1);
            if (v <= 0x7FFFFFFFu) x.subR64Imm(14, v);
            else { x.movabs(1, v); x.subRR(14, 1); }
            break;
        }
        case OP_NEW_STACK: {
            uint64_t v = rdBE<uint64_t>(p + 1);
            if (v <= 0x7FFFFFFF) x.addR64Imm(14, (int64_t)v);
            else { x.movabs(1, v); x.addRR(14, 1); }
            break;
        }
        case OP_LEA: {
            int64_t offv = rdBE<uint64_t>(p + 2);
            if (p[1] == 0) x.leaR13(0, 3, offv); else x.loadR13(8, 0, 3, offv);
            pushRegW(8, 0);
            break;
        }
        case OP_ADD_PTR: case OP_SUB_PTR: {
            x.subR64Imm(14, 16);
            x.loadR13(8, 0, 14, 0); x.loadR13(8, 1, 14, 8);
            if (op == OP_ADD_PTR) x.addRR(0, 1); else x.subRR(0, 1);
            x.storeR13(8, 0, 14, 0); x.addR64Imm(14, 8);
            break;
        }
        case OP_MOVI_U32: x.storeR13Imm32(14, 0, rdBE<uint32_t>(p + 1)); x.addR64Imm(14, 4); break;
        case OP_GET_ADDRS:
            pushImm64(bcBase);
            pushImm64(sizeAddr);
            x.loadRbp(8, 0, dsSlot); pushRegW(8, 0);
            x.loadRbp(8, 0, mgrSlot); pushRegW(8, 0);
            break;
        case OP_GET_SYSTEM: {
            uint64_t sysInfo = 0;
#if defined(_WIN32)
            sysInfo = 2;
#elif defined(__APPLE__)
            sysInfo = 3;
#elif defined(__linux__)
            sysInfo = 1;
#else
            sysInfo = 5;
#endif
#if defined(__x86_64__) || defined(_M_X64)
            sysInfo |= (1ULL << 16);
#elif defined(__aarch64__) || defined(_M_ARM64)
            sysInfo |= (2ULL << 16);
#elif defined(__riscv)
            sysInfo |= (3ULL << 16);
#else
            sysInfo |= (4ULL << 16);
#endif
            pushImm64(sysInfo);
            break;
        }
        case OP_REG_MOVI_U8: x.movabs(0, p[2]); x.regStore(p[1], 0); break;
        case OP_REG_MOVI_U16: x.movabs(0, rdBE<uint16_t>(p + 2)); x.regStore(p[1], 0); break;
        case OP_REG_MOVI_U32: x.movabs(0, rdBE<uint32_t>(p + 2)); x.regStore(p[1], 0); break;
        case OP_REG_MOVI_U64: x.movabs(0, rdBE<uint64_t>(p + 2)); x.regStore(p[1], 0); break;
        case OP_REG_MOV: x.regLoad(p[2], 0); x.regStore(p[1], 0); break;
        case OP_REG_PUSH_U8: x.regLoad(p[1], 0); pushRegW(1, 0); break;
        case OP_REG_PUSH_U16: x.regLoad(p[1], 0); pushRegW(2, 0); break;
        case OP_REG_PUSH_U32: x.regLoad(p[1], 0); pushRegW(4, 0); break;
        case OP_REG_PUSH_U64: x.regLoad(p[1], 0); pushRegW(8, 0); break;
        case OP_REG_POP_U8: popRegW(1, 0); x.regStore(p[1], 0); break;
        case OP_REG_POP_U16: popRegW(2, 0); x.regStore(p[1], 0); break;
        case OP_REG_POP_U32: popRegW(4, 0); x.regStore(p[1], 0); break;
        case OP_REG_POP_U64: popRegW(8, 0); x.regStore(p[1], 0); break;
        case OP_REG_LOAD_U8: case OP_REG_LOAD_U16: case OP_REG_LOAD_U32: case OP_REG_LOAD_U64: {
            uint8_t w = (op == OP_REG_LOAD_U8) ? 1 : (op == OP_REG_LOAD_U16) ? 2 : (op == OP_REG_LOAD_U32) ? 4 : 8;
            resolveAddr(p[2], rdBE<uint64_t>(p + 3), 0);
            loadWFromRax(w, 1);
            x.regStore(p[1], 1);
            break;
        }
        case OP_REG_STORE_U8: case OP_REG_STORE_U16: case OP_REG_STORE_U32: case OP_REG_STORE_U64: {
            uint8_t w = (op == OP_REG_STORE_U8) ? 1 : (op == OP_REG_STORE_U16) ? 2 : (op == OP_REG_STORE_U32) ? 4 : 8;
            x.regLoad(p[1], 0);
            resolveAddr(p[2], rdBE<uint64_t>(p + 3), 1);
            storeWToRcx(w, 0);
            break;
        }
        case OP_ADD_U8: binOpStack(0, 1); break;
        case OP_ADD_U16: binOpStack(0, 2); break;
        case OP_ADD_U32: binOpStack(0, 4); break;
        case OP_ADD_U64: binOpStack(0, 8); break;
        case OP_SUB_U8: binOpStack(3, 1); break;
        case OP_SUB_U16: binOpStack(3, 2); break;
        case OP_SUB_U32: binOpStack(3, 4); break;
        case OP_SUB_U64: binOpStack(3, 8); break;
        case OP_MUL_U8: case OP_MUL_I8: mulStack(1); break;
        case OP_MUL_U16: case OP_MUL_I16: mulStack(2); break;
        case OP_MUL_U32: case OP_MUL_I32: mulStack(4); break;
        case OP_MUL_U64: case OP_MUL_I64: mulStack(8); break;
        case OP_DIV_U8: divStack(false, 1); break;
        case OP_DIV_I8: divStack(true, 1); break;
        case OP_DIV_U16: divStack(false, 2); break;
        case OP_DIV_I16: divStack(true, 2); break;
        case OP_DIV_U32: divStack(false, 4); break;
        case OP_DIV_I32: divStack(true, 4); break;
        case OP_DIV_U64: divStack(false, 8); break;
        case OP_DIV_I64: divStack(true, 8); break;
        case OP_ADD_F32: binFloatStack(0, 4); break;
        case OP_ADD_F64: binFloatStack(0, 8); break;
        case OP_SUB_F32: binFloatStack(1, 4); break;
        case OP_SUB_F64: binFloatStack(1, 8); break;
        case OP_MUL_F32: binFloatStack(2, 4); break;
        case OP_MUL_F64: binFloatStack(2, 8); break;
        case OP_DIV_F32: binFloatStack(3, 4); break;
        case OP_DIV_F64: binFloatStack(3, 8); break;
        case OP_CMP_LT_U8: cmpStack(0x92, 1, false); break;
        case OP_CMP_LT_I8: cmpStack(0x9C, 1, true); break;
        case OP_CMP_LT_U16: cmpStack(0x92, 2, false); break;
        case OP_CMP_LT_I16: cmpStack(0x9C, 2, true); break;
        case OP_CMP_LT_U32: cmpStack(0x92, 4, false); break;
        case OP_CMP_LT_I32: cmpStack(0x9C, 4, true); break;
        case OP_CMP_LT_U64: cmpStack(0x92, 8, false); break;
        case OP_CMP_LT_I64: cmpStack(0x9C, 8, true); break;
        case OP_CMP_LT_F32: cmpFloatStack(0x92, 4, false); break;
        case OP_CMP_LT_F64: cmpFloatStack(0x92, 8, false); break;
        case OP_CMP_LT_PTR: cmpStack(0x92, 8, false); break;
        case OP_CMP_EQ_U8: case OP_CMP_EQ_I8: cmpStack(0x94, 1, false); break;
        case OP_CMP_EQ_U16: case OP_CMP_EQ_I16: cmpStack(0x94, 2, false); break;
        case OP_CMP_EQ_U32: case OP_CMP_EQ_I32: cmpStack(0x94, 4, false); break;
        case OP_CMP_EQ_U64: case OP_CMP_EQ_I64: cmpStack(0x94, 8, false); break;
        case OP_CMP_EQ_F32: cmpFloatStack(0x94, 4, true); break;
        case OP_CMP_EQ_F64: cmpFloatStack(0x94, 8, true); break;
        case OP_CMP_EQ_PTR: cmpStack(0x94, 8, false); break;
        case OP_CMP_GT_U8: cmpStack(0x97, 1, false); break;
        case OP_CMP_GT_I8: cmpStack(0x9F, 1, true); break;
        case OP_CMP_GT_U16: cmpStack(0x97, 2, false); break;
        case OP_CMP_GT_I16: cmpStack(0x9F, 2, true); break;
        case OP_CMP_GT_U32: cmpStack(0x97, 4, false); break;
        case OP_CMP_GT_I32: cmpStack(0x9F, 4, true); break;
        case OP_CMP_GT_U64: cmpStack(0x97, 8, false); break;
        case OP_CMP_GT_I64: cmpStack(0x9F, 8, true); break;
        case OP_CMP_GT_F32: cmpFloatStack(0x97, 4, false); break;
        case OP_CMP_GT_F64: cmpFloatStack(0x97, 8, false); break;
        case OP_CMP_GT_PTR: cmpStack(0x97, 8, false); break;
        case OP_SHL_U8: shiftStack(0, 1); break;
        case OP_SHL_U16: shiftStack(0, 2); break;
        case OP_SHL_U32: shiftStack(0, 4); break;
        case OP_SHL_U64: shiftStack(0, 8); break;
        case OP_AND_U8: andStack(1); break;
        case OP_AND_U16: andStack(2); break;
        case OP_AND_U32: andStack(4); break;
        case OP_AND_U64: andStack(8); break;
        case OP_OR_U8: orStack(1); break;
        case OP_OR_U16: orStack(2); break;
        case OP_OR_U32: orStack(4); break;
        case OP_OR_U64: orStack(8); break;
        case OP_NOT_U8: notStack(1); break;
        case OP_NOT_U16: notStack(2); break;
        case OP_NOT_U32: notStack(4); break;
        case OP_NOT_U64: notStack(8); break;
        case OP_SHR_U8: shiftStack(1, 1); break;
        case OP_SHR_U16: shiftStack(1, 2); break;
        case OP_SHR_U32: shiftStack(1, 4); break;
        case OP_SHR_U64: shiftStack(1, 8); break;
        case OP_SHR_I8: shiftStack(2, 1); break;
        case OP_SHR_I16: shiftStack(2, 2); break;
        case OP_SHR_I32: shiftStack(2, 4); break;
        case OP_SHR_I64: shiftStack(2, 8); break;
        case OP_SQRT_U8: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 1, false, false); break;
        case OP_SQRT_I8: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 1, true, false); break;
        case OP_SQRT_U16: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 2, false, false); break;
        case OP_SQRT_I16: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 2, true, false); break;
        case OP_SQRT_U32: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 4, false, false); break;
        case OP_SQRT_I32: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 4, true, false); break;
        case OP_SQRT_U64: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 8, false, false); break;
        case OP_SQRT_I64: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 8, true, false); break;
        case OP_SQRT_F32: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 4, false, true); break;
        case OP_SQRT_F64: mathStack(reinterpret_cast<uintptr_t>(&jitSqrt), 8, false, true); break;
        case OP_LOG_U8: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 1, false, false); break;
        case OP_LOG_I8: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 1, true, false); break;
        case OP_LOG_U16: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 2, false, false); break;
        case OP_LOG_I16: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 2, true, false); break;
        case OP_LOG_U32: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 4, false, false); break;
        case OP_LOG_I32: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 4, true, false); break;
        case OP_LOG_U64: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 8, false, false); break;
        case OP_LOG_I64: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 8, true, false); break;
        case OP_LOG_F32: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 4, false, true); break;
        case OP_LOG_F64: mathStack(reinterpret_cast<uintptr_t>(&jitLog), 8, false, true); break;
        case OP_COUT_CHAR8: coutStack(1, reinterpret_cast<uintptr_t>(&jitCoutU8)); break;
        case OP_COUT_CHAR16: coutStack(2, reinterpret_cast<uintptr_t>(&jitCoutU16)); break;
        case OP_COUT_CHAR32: coutStack(4, reinterpret_cast<uintptr_t>(&jitCoutU32)); break;
        case OP_CVT_F32_U32: case OP_CVT_F32_I32:
            x.subR64Imm(14, 4); x.movssR13(0, 14, 0); x.cvttss2siR32(0, 0);
            x.storeR13(4, 0, 14, 0); x.addR64Imm(14, 4); break;
        case OP_CVT_F64_U32: case OP_CVT_F64_I32:
            x.subR64Imm(14, 8); x.movsdR13(0, 14, 0); x.cvttsd2siR32(0, 0);
            x.storeR13(4, 0, 14, 0); x.addR64Imm(14, 4); break;
        case OP_CVT_U32_F32:
            x.subR64Imm(14, 4); x.loadR13(4, 0, 14, 0);
            x.cvtsi2ssR32(0, 0);
            x.testR32(0, 0);
            codePatches.push_back({ x.jccRel32(0x89), 0 });
            x.movabs(0, 0x4F800000ull); x.movdXmmR32(1, 0);
            x.addSs(0, 1);
            codePatches.back().second = x.here();
            x.storeSsR13(0, 14, 0); x.addR64Imm(14, 4); break;
        case OP_CVT_I32_F32:
            x.subR64Imm(14, 4); x.loadR13(4, 0, 14, 0);
            x.cvtsi2ssR32(0, 0);
            x.storeSsR13(0, 14, 0); x.addR64Imm(14, 4); break;
        case OP_CVT_U32_F64:
            x.subR64Imm(14, 4); x.loadR13(4, 0, 14, 0);
            u32ToDouble();
            x.storeSdR13(0, 14, 0); x.addR64Imm(14, 8); break;
        case OP_CVT_I32_F64:
            x.subR64Imm(14, 4); x.loadR13(4, 0, 14, 0);
            x.cvtsi2sdR32(0, 0);
            x.storeSdR13(0, 14, 0); x.addR64Imm(14, 8); break;
        case OP_NEW_ARRAY: {
            x.movabs(7, rdBE<uint64_t>(p + 1));          // rdi = size
            x.leaR13(6, 3, rdBE<uint32_t>(p + 9));       // rsi = where
            callAbs(reinterpret_cast<uintptr_t>(&malloc));
            x.storeR13(8, 0, 3, rdBE<uint32_t>(p + 9));  // *(u64*)where = ptr
            break;
        }
        case OP_FREE_ARRAY:
            x.loadR13(8, 7, 3, rdBE<uint32_t>(p + 1));
            callAbs(reinterpret_cast<uintptr_t>(&free));
            break;
        case OP_NEW_HEAP: {
            x.movabs(7, rdBE<uint64_t>(p + 5));          // rdi = size
            x.leaR13(6, 3, rdBE<uint32_t>(p + 1));       // rsi = where（malloc 不用，语义同 NEW_ARRAY）
            callAbs(reinterpret_cast<uintptr_t>(&malloc));
            x.storeR13(8, 0, 3, rdBE<uint32_t>(p + 1));
            break;
        }
        case OP_DEL_HEAP:
            x.loadR13(8, 7, 3, rdBE<uint32_t>(p + 1));
            callAbs(reinterpret_cast<uintptr_t>(&free));
            break;
        case OP_MEMCPY: {
            uint8_t dm = p[1]; int64_t dOff = rdBE<uint64_t>(p + 2);
            uint8_t sm = p[10]; int64_t sOff = rdBE<uint64_t>(p + 11);
            resolveAddr(dm, dOff, 7);                    // rdi = dst
            resolveAddr(sm, sOff, 6);                    // rsi = src
            x.movabs(2, rdBE<uint64_t>(p + 19));         // rdx = size
            callAbs(reinterpret_cast<uintptr_t>(&jitMemcpy));
            break;
        }
        case OP_EXTERN_CALL: {
            x.movImm32(7, p[1]);                         // rdi = idx
            x.leaR13(6, 3, rdBE<uint32_t>(p + 2));       // rsi = argBase
            x.leaR13(2, 3, rdBE<uint32_t>(p + 6));       // rdx = retPtr
            callAbs(reinterpret_cast<uintptr_t>(&jitExternCall));
            x.testR32(0, 0); jccToBc(0x85, (size_t)-1);  // 未注册 → exitErr（-1 哨兵）
            break;
        }
        case OP_DL_REG: {
            x.loadR13(8, 7, 3, rdBE<uint32_t>(p + 1));   // rdi = fnPtr
            x.loadR13(8, 6, 3, rdBE<uint32_t>(p + 5));   // rsi = sig
            callAbs(reinterpret_cast<uintptr_t>(&jit_dl_reg));
            x.testR32(0, 0); jccToBc(0x88, (size_t)-1);  // <0 → exitErr
            pushRegW(4, 0);
            break;
        }
        case OP_DL_CALL: {
            x.loadR13(4, 7, 3, rdBE<uint32_t>(p + 1));   // rdi = idx(u32)
            x.leaR13(6, 3, rdBE<uint32_t>(p + 5));       // rsi = argBase
            x.leaR13(2, 3, rdBE<uint32_t>(p + 9));       // rdx = retPtr
            callAbs(reinterpret_cast<uintptr_t>(&jitExternCall));
            x.testR32(0, 0); jccToBc(0x85, (size_t)-1);
            break;
        }
        case OP_FUNC_CALL: {
            x.loadR13(8, 0, 3, rdBE<uint32_t>(p + 1));   // rax = fn
            x.testRR(0, 0); jccToBc(0x84, (size_t)-1);   // 空 → exitErr
            x.movRR(7, 0);                               // rdi = fn
            x.leaR13(6, 3, rdBE<uint32_t>(p + 5));       // rsi = argPtr
            x.leaR13(2, 3, rdBE<uint32_t>(p + 9));       // rdx = retPtr
            callAbs(reinterpret_cast<uintptr_t>(&callFunctionSave));
            break;
        }
        case OP_JIT_SUBMIT: {
            x.loadR13(8, 0, 3, rdBE<uint32_t>(p + 1));   // rax = save*
            x.testRR(0, 0); jccToBc(0x84, (size_t)-1);
            x.movRR(7, 0);
            callAbs(reinterpret_cast<uintptr_t>(&jitSubmitSave));
            x.storeR13(8, 0, 3, rdBE<uint32_t>(p + 5));
            break;
        }
        case OP_JMP_IND: {
            x.subR64Imm(14, 8);
            x.loadR13(8, 0, 14, 0);                      // 弹出目标绝对地址
            x.movabs(1, bcBase);
            x.subRR(0, 1);                               // count = v - bcBase
            x.movabs(2, size);
            x.cmpRR(0, 2);
            jccToBc(0x83, (size_t)-1);                   // 越界 → exitErr
            tablePatches.push_back(x.leaRip(1));        // lea rcx, [rip+table]
            x.jmpIndRcxRax();
            break;
        }
        case OP_ATOMIC_LOAD_U32: case OP_ATOMIC_LOAD_U64: {
            uint8_t w = (op == OP_ATOMIC_LOAD_U32) ? 4 : 8;
            resolveAddr(p[2], rdBE<uint64_t>(p + 3), 7);
            callAbs(reinterpret_cast<uintptr_t>(w == 4 ? (void*)&jitAtomicLoadU32 : (void*)&jitAtomicLoadU64));
            x.regStore(p[1], 0);
            break;
        }
        case OP_ATOMIC_STORE_U32: case OP_ATOMIC_STORE_U64: {
            uint8_t w = (op == OP_ATOMIC_STORE_U32) ? 4 : 8;
            resolveAddr(p[2], rdBE<uint64_t>(p + 3), 7);
            x.regLoad(p[1], 6);
            callAbs(reinterpret_cast<uintptr_t>(w == 4 ? (void*)&jitAtomicStoreU32 : (void*)&jitAtomicStoreU64));
            break;
        }
        case OP_ATOMIC_XCHG_U32: case OP_ATOMIC_XCHG_U64: {
            uint8_t w = (op == OP_ATOMIC_XCHG_U32) ? 4 : 8;
            resolveAddr(p[2], rdBE<uint64_t>(p + 3), 7);
            x.regLoad(p[1], 6);
            callAbs(reinterpret_cast<uintptr_t>(w == 4 ? (void*)&jitAtomicXchgU32 : (void*)&jitAtomicXchgU64));
            x.regStore(p[1], 0);
            break;
        }
        case OP_ATOMIC_ADD_U32: case OP_ATOMIC_ADD_U64: {
            uint8_t w = (op == OP_ATOMIC_ADD_U32) ? 4 : 8;
            resolveAddr(p[2], rdBE<uint64_t>(p + 3), 7);
            x.regLoad(p[1], 6);
            callAbs(reinterpret_cast<uintptr_t>(w == 4 ? (void*)&jitAtomicAddU32 : (void*)&jitAtomicAddU64));
            x.regStore(p[1], 0);
            break;
        }
        case OP_ATOMIC_CAS_U32: case OP_ATOMIC_CAS_U64: {
            uint8_t w = (op == OP_ATOMIC_CAS_U32) ? 4 : 8;
            resolveAddr(p[2], rdBE<uint64_t>(p + 3), 7); // rdi = addr
            popRegW(w, 6);                               // rsi = expected
            x.regLoad(p[1], 2);                          // rdx = desired
            x.leaRbp(1, regsOff + (p[1] & 15) * 8);      // rcx = oldOut
            x.leaR13(8, 14, 0);                          // r8 = flagOut（expected 槽位）
            callAbs(reinterpret_cast<uintptr_t>(w == 4 ? (void*)&jitAtomicCasU32 : (void*)&jitAtomicCasU64));
            x.addR64Imm(14, 1);                          // 弹 expected(W) + 压 flag(1)
            break;
        }
        default:
            unsupported = true;
            return;
        }
    }

    void binFloatStack(uint8_t kind, uint8_t w) { // pop b, pop a → push(a op b)
        x.subR64Imm(14, 2 * w);
        if (w == 8) {
            x.movsdR13(0, 14, 0); x.movsdR13(1, 14, w);
            if (kind == 0) x.addSd(0, 1); else if (kind == 1) x.subSd(0, 1);
            else if (kind == 2) x.mulSd(0, 1); else x.divSd(0, 1);
            x.storeSdR13(0, 14, 0);
        } else {
            x.movssR13(0, 14, 0); x.movssR13(1, 14, w);
            if (kind == 0) x.addSs(0, 1); else if (kind == 1) x.subSs(0, 1);
            else if (kind == 2) x.mulSs(0, 1); else x.divSs(0, 1);
            x.storeSsR13(0, 14, 0);
        }
        x.addR64Imm(14, w);
    }
};

// ============ 提交入口（带缓存） ============
inline Fn submit(const uint8_t* bc, size_t size, uint32_t entry,
                 uint64_t bcBase, uint64_t sizeAddr) {
    static std::mutex mu;
    static std::unordered_map<const void*, Fn>* cache = new std::unordered_map<const void*, Fn>;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache->find(bc);
    if (it != cache->end()) return it->second;
    // 干跑：求精确大小并验证可编译
    Compiler dry(bc, size, entry, bcBase, sizeAddr, nullptr, 0);
    if (!dry.translate() || dry.x.bad || dry.unsupported) return nullptr;
    size_t tableOff = (dry.x.n + 7) & ~(size_t)7;
    size_t total = tableOff + size * 8;
    void* mem = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return nullptr;
    Compiler real(bc, size, entry, bcBase, sizeAddr, static_cast<uint8_t*>(mem), total);
    if (!real.translate() || real.x.bad) { munmap(mem, total); return nullptr; }
    if (mprotect(mem, total, PROT_READ | PROT_EXEC) != 0) { munmap(mem, total); return nullptr; }
    Fn fn = reinterpret_cast<Fn>(mem);
    if (getenv("FASTJIT_DEBUG")) {
        FILE* f = fopen("/tmp/jitcode.bin", "wb");
        if (f) { fwrite(mem, 1, total, f); fclose(f); }
        fprintf(stderr, "[fastjit] code=%zu table@%zu total=%zu entry=%u base=%p\n",
                dry.x.n, tableOff, total, entry, mem);
    }
    (*cache)[bc] = fn;
    return fn;
}

} // namespace fastjit
