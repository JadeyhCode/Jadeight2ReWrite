// ============================================================================
// Jadeight2ReWrite / isa.hpp —— 合并式指令集 ISA v3
// ============================================================================
// 设计目标（相对 Jadeight2 的 178 条 opcode）：
//   1. 不再为每个字节宽度、每种符号各给一条 opcode —— 宽度与符号降级为
//      「类型描述符」（TypeDesc，1 字节参数），由操作数携带。
//   2. 有/无符号只在**实现真的不同**时才区分：参数里的 sign 位对
//      ADD/SUB/MUL/SHL/AND/OR/XOR/EQ 等补码下位模式相同的运算完全无影响，
//      只在 DIV/REM/SHR/大小比较/加宽载入/CVT 时被解释器读取。
//      因此「合并」不是把两条指令硬塞成一条，而是：合并编码，按需读取参数。
//   3. 把省下来的 opcode 空间用于**原生的函数 / 线程 / 进程**支持。
//
// 结果：178 → 68 条 opcode，再加上异常三件套 TRY_BEGIN/THROW/TRY_END，现为 71 条
//       （其中 10 条是新增的线程/进程指令；
//       纯类型展开部分 178 → 58，压缩 67%）。
//
// 编码约定（与 Jadeight2 的有意差异）：
//   - 操作数一律小端（LE）。Jadeight2 是「文件头 LE + 指令流操作数 BE」，
//     这里统一为 LE：直接 memcpy，不再手工拼字节。
//   - 指令 = 1 字节 opcode + 定长操作数；类型化指令的第二个字节是 TD。
//   - 跳转**只有标签跳转**：JMP/BRANCH 的操作数是函数相对的 label 偏移（相对本函数
//     入口），函数在模块内位置无关，解释器按 Thread::fnBase 换算。没有 PC 相对跳转。
//   - 间接跳转（JMP_IND / CALL_IND）用 FUNC_ADDR 压入的**模块内绝对地址**。
//
// 旧 → 新 对照（节选）：
//   OP_ADD_U8/U16/U32/U64/F32/F64        → OP_ADD(td)
//   OP_MUL_U8/I8/.../F32/F64 (10 条)     → OP_MUL(td)
//   OP_DIV_U8/I8/.../F64      (10 条)     → OP_DIV(td)      [td.sign 生效]
//   OP_SHR_U8..U64 + SHR_I8..I64 (8 条)   → OP_SHR(td)      [td.sign 生效]
//   OP_CMP_LT/EQ/GT × 11 (33 条)          → OP_CMP(sub,td)  [td.sign 生效]
//   OP_CVT_F32_U32/F32_I32/... (8 条)     → OP_CVT(src,dst) [sign 生效]
//   OP_REG_MOVI/PUSH/POP/LOAD/STORE × 4   → 各自 1 条 + td
//   OP_ADD_PTR / OP_SUB_PTR               → OP_ADD/OP_SUB(td=TD_PTR)
//   OP_ATOMIC_*_U32 + _U64                → 各 1 条 + td
// ============================================================================
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace jadeight {

// ============================================================================
// 类型描述符 TD
// ============================================================================
//   bit0-1  WIDTH : 0=1B 1=2B 2=4B 3=8B
//   bit2    SIGN  : 0=无符号 1=有符号   （FP=0 且运算在意符号时才被读取）
//   bit3    FP    : 0=整数 1=浮点       （WIDTH 2→f32 3→f64）
//   bit4    PTR   : 1=指针（8 字节，走 OP_ADD/OP_SUB 做指针算术）
//   bit5-7  EXT   : 预留（零/符号扩展策略、饱和等）
enum TypeDesc : uint8_t {
    TD_U8  = 0,                     // 0b00000
    TD_U16 = 1,                     // 0b00001
    TD_U32 = 2,                     // 0b00010
    TD_U64 = 3,                     // 0b00011
    TD_I8  = 4,                     // 0b00100
    TD_I16 = 5,                     // 0b00101
    TD_I32 = 6,                     // 0b00110
    TD_I64 = 7,                     // 0b00111
    TD_F32 = 8 | 2,                 // 0b01010
    TD_F64 = 8 | 3,                 // 0b01011
    TD_PTR = 16 | 3,                // 0b10011
};

[[nodiscard]] constexpr uint8_t tdWidth(uint8_t td) { return static_cast<uint8_t>(td & 0x03u); }
[[nodiscard]] constexpr bool    tdSigned(uint8_t td) { return (td & 0x04u) != 0; }
[[nodiscard]] constexpr bool    tdFloat(uint8_t td) { return (td & 0x08u) != 0; }
[[nodiscard]] constexpr bool    tdPtr(uint8_t td) { return (td & 0x10u) != 0; }
// 字节数：整数按宽度，指针恒 8
[[nodiscard]] constexpr uint8_t tdBytes(uint8_t td) { return tdPtr(td) ? 8u : static_cast<uint8_t>(1u << tdWidth(td)); }
[[nodiscard]] constexpr bool    tdValid(uint8_t td) {
    return tdPtr(td) || tdFloat(td) ? (tdWidth(td) >= 2 && tdWidth(td) <= 3) : (tdWidth(td) <= 3);
}

// ============================================================================
// opcode（68 条）
// ============================================================================
enum Op : uint8_t {
    // ---- 0x00 控制流 ----
    // 跳转一律是**标签跳转**：操作数是函数相对的标签偏移（label），没有 PC 相对跳转。
    // JIT 编译时先建 label→原生代码地址表，标签直接查表落点；若是 PC 相对偏移则每次
    // 都要按原生码与字节码的长度差做换算，故 ISA 层不提供。
    OP_TRAP        = 0x00, // 哨兵 / 非法指令：安全退出
    OP_NOP         = 0x01,
    OP_HALT        = 0x02, // 正常结束当前线程
    OP_JMP         = 0x03, // u32 label（函数相对偏移）
    OP_BRANCH      = 0x04, // u32 label；弹 u8 条件，非 0 则跳
    OP_CALL        = 0x05, // u16 funcIdx, u32 argBaseOff, u32 retOff  —— 原生多函数调用
    OP_CALL_IND    = 0x06, // reg u8, u32 argBaseOff, u32 retOff —— 目标取寄存器里的绝对地址
    OP_RET         = 0x07, // 弹帧返回；根帧 RET = 线程结束
    OP_JMP_IND     = 0x08, // 弹 u64 绝对地址（FUNC_ADDR 压入）→ 跳转
    OP_TRY_BEGIN   = 0x09, // u32 label（函数相对）：压一个异常处理帧，出错时跳到这里
    OP_THROW       = 0x0A, // u32 msgOff（函数相对）：抛出错误，消息是码流里 NUL 结尾的串
    OP_TRY_END     = 0x0B, // 弹掉最内层异常处理帧（try 正常结束）

    // ---- 0x10 栈 / 作用域 ----
    OP_STACK_INIT  = 0x10, // u32 size, u32 scopeSize
    OP_SCOPE_PUSH  = 0x11,
    OP_SCOPE_POP   = 0x12,
    OP_STACK_MOVE  = 0x13, // u32：stackPtr -= n
    OP_STACK_ALLOC = 0x14, // u64：stackPtr += n（按需扩容）

    // ---- 0x20 内存 ----
    OP_LOAD        = 0x20, // td, reg, mode, off u32
    OP_STORE       = 0x21, // td, reg, mode, off u32
    OP_LEA         = 0x22, // mode, off u32        → 压地址
    OP_NEW_HEAP    = 0x23, // off u32, size u64    → 指针写入 Stack[base+off]
    OP_DEL_HEAP    = 0x24, // off u32
    OP_NEW_ARRAY   = 0x25, // size u64, off u32
    OP_FREE_ARRAY  = 0x26, // off u32
    OP_MEMCPY      = 0x27, // dstMode u8, dstOff u64, srcMode u8, srcOff u64, size u64
    OP_GET_ADDRS   = 0x28, // 压 4 个 u64：code 基址、size 字段地址、Thread*、Manager*

    // ---- 0x30 移动 / 立即数 ----
    OP_MOVI        = 0x30, // td, reg, imm(width)
    OP_MOV         = 0x31, // dst, src
    OP_PUSH_REG    = 0x32, // td, reg
    OP_POP_REG     = 0x33, // td, reg
    OP_PUSH_IMM    = 0x34, // td, imm(width)  —— 合并后的 OP_MOVI_U32

    // ---- 0x40 算术（td 参数化） ----
    OP_ADD         = 0x40,
    OP_SUB         = 0x41,
    OP_MUL         = 0x42,
    OP_DIV         = 0x43, // td.sign 生效
    OP_REM         = 0x44, // td.sign 生效
    OP_NEG         = 0x45,

    // ---- 0x50 位运算 ----
    OP_SHL         = 0x50,
    OP_SHR         = 0x51, // td.sign 生效（逻辑右移 / 算术右移）
    OP_AND         = 0x52,
    OP_OR          = 0x53,
    OP_XOR         = 0x54,
    OP_NOT         = 0x55,

    // ---- 0x60 比较 / 数学 ----
    OP_CMP         = 0x60, // sub u8, td；sub: 0=LT 1=LE 2=EQ 3=NE 4=GT 5=GE；压 u8
    OP_SQRT        = 0x61, // td → 压 f64
    OP_LOG         = 0x62, // td → 压 f64

    // ---- 0x70 转换 ----
    OP_CVT         = 0x70, // srcTd, dstTd
    OP_CLOSURE_ENV_SLOT = 0x71, // off u32：将帧内 SLOT(off) 的值写入当前线程 closureEnv（Thread+200）

    // ---- 0x80 系统 / IO / FFI ----
    OP_COUT        = 0x80, // td（TD_U8 按字符打印，其余按数值/浮点）
    OP_GET_SYSTEM  = 0x81,
    OP_EXTERN_CALL = 0x82, // idx u8, argBase u32, retOff u32
    OP_DL_REG      = 0x83, // fnOff u32, sigOff u32, outOff u32
    OP_DL_CALL     = 0x84, // idxOff u32, argBase u32, retOff u32
    OP_JIT_SUBMIT  = 0x85, // u16 funcIdx, u32 outOff —— 编译模块里的该函数，原生指针写入栈槽
    OP_JIT_COMPILE = 0x86, // u32 ptrOff, u32 lenOff, u32 outOff —— 编译"任意一串字节码"
                           //   从槽 ptrOff 读字节码指针、槽 lenOff 读长度，编译成匿名函数，
                           //   原生入口写槽 outOff。字节码会被 JIT 拷贝留存（含 EXTERN_CALL 时
                           //   需要它活着），编译产物里的 CALL 仍按本模块函数下标解析。
    OP_CALL_NATIVE = 0x87, // reg u8, u32 argBaseOff, u32 retOff —— 调用寄存器里的**原生**入口
                           //   （CALL_IND 的目标是字节码地址；这条是原生地址，与它形成闭环）

    // ---- 0x90 原子（td 只允许 4/8 字节整数） ----
    OP_ATOMIC_LOAD  = 0x90, // td, reg, mode, off u32
    OP_ATOMIC_STORE = 0x91, // td, reg, mode, off u32
    OP_ATOMIC_XCHG  = 0x92, // td, reg, mode, off u32
    OP_ATOMIC_CAS   = 0x93, // td, reg, mode, off u32（弹 expected）
    OP_ATOMIC_ADD   = 0x94, // td, reg, mode, off u32

    // ---- 0xA0 函数 ----
    OP_FUNC_ADDR    = 0xA0, // u16 funcIdx → 压 u64 入口绝对地址

    // ---- 0xB0 线程 ----
    OP_THREAD_SPAWN = 0xB0, // u16 funcIdx, u32 argOff, u32 tidOutOff
    OP_THREAD_JOIN  = 0xB1, // u32 tidOff
    OP_THREAD_EXIT  = 0xB2,
    OP_THREAD_SELF  = 0xB3, // u32 outOff
    OP_THREAD_YIELD = 0xB4,

    // ---- 0xC0 进程（Linux fork，真地址空间隔离） ----
    OP_PROC_SPAWN   = 0xC0, // u16 funcIdx, u32 argOff → 压 pid（fork；子进程独立地址空间）
    OP_PROC_WAIT    = 0xC1, // u32 pidOff, u32 statusOff
    OP_PROC_EXIT    = 0xC2, // 弹 u64 code
    OP_PROC_SELF    = 0xC3, // u32 outOff
    OP_PROC_SHARE   = 0xC4, // u64 size, u32 outOff —— mmap MAP_SHARED（fork 前调用）
};

// 比较子操作（OP_CMP 的 sub 操作数）
enum CmpSub : uint8_t { CMP_LT = 0, CMP_LE = 1, CMP_EQ = 2, CMP_NE = 3, CMP_GT = 4, CMP_GE = 5 };

// ============================================================================
// 名称表（反汇编 / 报错用）
// ============================================================================
[[nodiscard]] inline std::string_view opName(uint8_t op) {
    switch (op) {
        case OP_TRAP: return "TRAP";           case OP_NOP: return "NOP";
        case OP_HALT: return "HALT";           case OP_JMP: return "JMP";
        case OP_BRANCH: return "BRANCH";
        case OP_TRY_BEGIN: return "TRY_BEGIN"; case OP_THROW: return "THROW";
        case OP_TRY_END: return "TRY_END";
        case OP_CALL: return "CALL";           case OP_CALL_IND: return "CALL_IND";
        case OP_RET: return "RET";             case OP_JMP_IND: return "JMP_IND";
        case OP_STACK_INIT: return "STACK_INIT"; case OP_SCOPE_PUSH: return "SCOPE_PUSH";
        case OP_SCOPE_POP: return "SCOPE_POP"; case OP_STACK_MOVE: return "STACK_MOVE";
        case OP_STACK_ALLOC: return "STACK_ALLOC"; case OP_CLOSURE_ENV_SLOT: return "CLOSURE_ENV_SLOT";
        case OP_LOAD: return "LOAD";           case OP_STORE: return "STORE";
        case OP_LEA: return "LEA";             case OP_NEW_HEAP: return "NEW_HEAP";
        case OP_DEL_HEAP: return "DEL_HEAP";   case OP_NEW_ARRAY: return "NEW_ARRAY";
        case OP_FREE_ARRAY: return "FREE_ARRAY"; case OP_MEMCPY: return "MEMCPY";
        case OP_GET_ADDRS: return "GET_ADDRS";
        case OP_MOVI: return "MOVI";           case OP_MOV: return "MOV";
        case OP_PUSH_REG: return "PUSH_REG";   case OP_POP_REG: return "POP_REG";
        case OP_PUSH_IMM: return "PUSH_IMM";
        case OP_ADD: return "ADD";             case OP_SUB: return "SUB";
        case OP_MUL: return "MUL";             case OP_DIV: return "DIV";
        case OP_REM: return "REM";             case OP_NEG: return "NEG";
        case OP_SHL: return "SHL";             case OP_SHR: return "SHR";
        case OP_AND: return "AND";             case OP_OR: return "OR";
        case OP_XOR: return "XOR";             case OP_NOT: return "NOT";
        case OP_CMP: return "CMP";             case OP_SQRT: return "SQRT";
        case OP_LOG: return "LOG";             case OP_CVT: return "CVT";
        case OP_COUT: return "COUT";           case OP_GET_SYSTEM: return "GET_SYSTEM";
        case OP_EXTERN_CALL: return "EXTERN_CALL"; case OP_DL_REG: return "DL_REG";
        case OP_DL_CALL: return "DL_CALL";     case OP_JIT_SUBMIT: return "JIT_SUBMIT";
        case OP_JIT_COMPILE: return "JIT_COMPILE"; case OP_CALL_NATIVE: return "CALL_NATIVE";
        case OP_ATOMIC_LOAD: return "ATOMIC_LOAD"; case OP_ATOMIC_STORE: return "ATOMIC_STORE";
        case OP_ATOMIC_XCHG: return "ATOMIC_XCHG"; case OP_ATOMIC_CAS: return "ATOMIC_CAS";
        case OP_ATOMIC_ADD: return "ATOMIC_ADD";
        case OP_FUNC_ADDR: return "FUNC_ADDR";
        case OP_THREAD_SPAWN: return "THREAD_SPAWN"; case OP_THREAD_JOIN: return "THREAD_JOIN";
        case OP_THREAD_EXIT: return "THREAD_EXIT"; case OP_THREAD_SELF: return "THREAD_SELF";
        case OP_THREAD_YIELD: return "THREAD_YIELD";
        case OP_PROC_SPAWN: return "PROC_SPAWN"; case OP_PROC_WAIT: return "PROC_WAIT";
        case OP_PROC_EXIT: return "PROC_EXIT"; case OP_PROC_SELF: return "PROC_SELF";
        case OP_PROC_SHARE: return "PROC_SHARE";
        default: return "???";
    }
}

[[nodiscard]] inline std::string_view tdName(uint8_t td) {
    switch (td) {
        case TD_U8: return "u8";   case TD_U16: return "u16";
        case TD_U32: return "u32"; case TD_U64: return "u64";
        case TD_I8: return "i8";   case TD_I16: return "i16";
        case TD_I32: return "i32"; case TD_I64: return "i64";
        case TD_F32: return "f32"; case TD_F64: return "f64";
        case TD_PTR: return "ptr";
        default: return "?";
    }
}

// ============================================================================
// 类型分派 helper —— 「编码合并、执行特化」
// ============================================================================
// 解释器/JIT 拿到 TD 后，用这里把 td 映射回**特化的 C++ 类型**，让
// sizeof(T) 与符号性在编译期重新确定，热路径仍是焊死的代码。
// 合并的是编码空间，不是执行效率。
template <class F>
[[gnu::always_inline]] constexpr bool withIntType(uint8_t td, F&& f) {
    switch (td) {
        case TD_U8:  f.template operator()<uint8_t>();  return true;
        case TD_U16: f.template operator()<uint16_t>(); return true;
        case TD_U32: f.template operator()<uint32_t>(); return true;
        case TD_U64: f.template operator()<uint64_t>(); return true;
        case TD_I8:  f.template operator()<int8_t>();   return true;
        case TD_I16: f.template operator()<int16_t>();  return true;
        case TD_I32: f.template operator()<int32_t>();  return true;
        case TD_I64: f.template operator()<int64_t>();  return true;
        case TD_PTR: f.template operator()<uintptr_t>(); return true;
        default: return false;
    }
}
template <class F>
[[gnu::always_inline]] constexpr bool withFpType(uint8_t td, F&& f) {
    switch (td) {
        case TD_F32: f.template operator()<float>();  return true;
        case TD_F64: f.template operator()<double>(); return true;
        default: return false;
    }
}
// 整数 + 浮点都接受（算术/比较用）
template <class F>
[[gnu::always_inline]] constexpr bool withNumType(uint8_t td, F&& f) {
    if (tdFloat(td)) return withFpType(td, static_cast<F&&>(f));
    return withIntType(td, static_cast<F&&>(f));
}

// ============================================================================
// 指令长度（JIT / 反汇编线性扫描用）
// ============================================================================
// 类型化指令的长度依赖 TD 的参数宽度（MOVI/PUSH_IMM）。返回 0 表示非法/未知 opcode。
[[nodiscard]] inline uint32_t instrLen(const uint8_t* p) {
    const uint8_t op = p[0];
    switch (op) {
        case OP_TRAP: case OP_NOP: case OP_HALT: case OP_RET: case OP_JMP_IND:
        case OP_SCOPE_PUSH: case OP_SCOPE_POP: case OP_GET_ADDRS: case OP_GET_SYSTEM:
        case OP_THREAD_EXIT: case OP_THREAD_YIELD: case OP_PROC_EXIT: case OP_TRY_END:
            return 1;
        case OP_JMP: case OP_BRANCH: case OP_STACK_MOVE: case OP_DEL_HEAP:
        case OP_FREE_ARRAY: case OP_THREAD_JOIN: case OP_THREAD_SELF: case OP_PROC_SELF:
        case OP_TRY_BEGIN: case OP_THROW:
            return 5;
        case OP_LEA:
            return 6;   // u8 mode + u32 off
        case OP_PROC_SPAWN:
            return 7;   // u16 funcIdx + u32 argOff
        case OP_JIT_SUBMIT:
            return 7;
        case OP_JIT_COMPILE:
            return 13;
        case OP_CALL_NATIVE:
            return 10;
        case OP_LOAD: case OP_STORE: case OP_ATOMIC_LOAD: case OP_ATOMIC_STORE:
        case OP_ATOMIC_XCHG: case OP_ATOMIC_CAS: case OP_ATOMIC_ADD:
            return 8;
        case OP_CLOSURE_ENV_SLOT: return 5u;
        case OP_STACK_INIT: case OP_STACK_ALLOC: case OP_CALL_IND:
        case OP_PROC_WAIT:
            return op == OP_CALL_IND ? 10u : 9u;
        case OP_EXTERN_CALL:
            return 10;
        case OP_CALL: case OP_THREAD_SPAWN:
            return 11;
        case OP_NEW_HEAP: case OP_NEW_ARRAY: case OP_DL_REG: case OP_DL_CALL:
        case OP_PROC_SHARE:
            return 13;
        case OP_MEMCPY:
            return 27;
        case OP_MOV: case OP_PUSH_REG: case OP_POP_REG: case OP_CMP: case OP_CVT:
        case OP_FUNC_ADDR:
            return 3;
        case OP_MOVI:
            return 3 + tdBytes(p[1]);
        case OP_PUSH_IMM:
            return 2 + tdBytes(p[1]);
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_REM: case OP_NEG:
        case OP_SHL: case OP_SHR: case OP_AND: case OP_OR: case OP_XOR: case OP_NOT:
        case OP_SQRT: case OP_LOG: case OP_COUT:
            return 2;
        default:
            return 0;
    }
}

// ============================================================================
// 编码器（与宿主 assembler / 测试共用）
// ============================================================================
class Asm {
public:
    std::vector<uint8_t> b;

    [[nodiscard]] uint32_t here() const { return static_cast<uint32_t>(b.size()); }
    [[nodiscard]] const std::vector<uint8_t>& bytes() const { return b; }

    Asm& u8(uint8_t v) { b.push_back(v); return *this; }
    Asm& u16(uint16_t v) { u8(uint8_t(v)); u8(uint8_t(v >> 8)); return *this; }
    Asm& u32(uint32_t v) { u16(uint16_t(v)); u16(uint16_t(v >> 16)); return *this; }
    Asm& u64(uint64_t v) { u32(uint32_t(v)); u32(uint32_t(v >> 32)); return *this; }
    Asm& i16(int16_t v) { return u16(static_cast<uint16_t>(v)); }
    Asm& raw(const void* p, size_t n) {
        const auto* q = static_cast<const uint8_t*>(p);
        b.insert(b.end(), q, q + n);
        return *this;
    }
    // 写一个宽度为 td 的立即数（LE）
    Asm& imm(uint8_t td, uint64_t v) {
        const uint8_t n = tdBytes(td);
        for (uint8_t i = 0; i < n; ++i) u8(uint8_t(v >> (8 * i)));
        return *this;
    }
    void patchU32(uint32_t at, uint32_t v) {
        b[at] = uint8_t(v); b[at + 1] = uint8_t(v >> 8);
        b[at + 2] = uint8_t(v >> 16); b[at + 3] = uint8_t(v >> 24);
    }

    // ---- 便捷指令 ----
    Asm& op(Op o) { return u8(static_cast<uint8_t>(o)); }
    Asm& typed(Op o, uint8_t td) { op(o); return u8(td); }
    Asm& nop() { return op(OP_NOP); }
    Asm& halt() { return op(OP_HALT); }
    Asm& ret() { return op(OP_RET); }
    Asm& trap() { return op(OP_TRAP); }
    Asm& jmpLabel(uint32_t label) { op(OP_JMP); return u32(label); }
    Asm& branchLabel(uint32_t label) { op(OP_BRANCH); return u32(label); }
    Asm& tryBegin(uint32_t label) { op(OP_TRY_BEGIN); return u32(label); }
    Asm& throwOp(uint32_t msgOff) { op(OP_THROW); return u32(msgOff); }
    Asm& tryEnd() { return op(OP_TRY_END); }
    Asm& call(uint16_t fn, uint32_t argOff, uint32_t retOff) { op(OP_CALL); u16(fn); u32(argOff); return u32(retOff); }
    Asm& callInd(uint8_t reg, uint32_t argOff, uint32_t retOff) { op(OP_CALL_IND); u8(reg); u32(argOff); return u32(retOff); }
    Asm& stackInit(uint32_t size, uint32_t scopeSize) { op(OP_STACK_INIT); u32(size); return u32(scopeSize); }
    Asm& stackMove(uint32_t n) { op(OP_STACK_MOVE); return u32(n); }
    Asm& stackAlloc(uint64_t n) { op(OP_STACK_ALLOC); return u64(n); }
    Asm& scopePush() { return op(OP_SCOPE_PUSH); }
    Asm& scopePop() { return op(OP_SCOPE_POP); }
    Asm& movi(uint8_t td, uint8_t reg, uint64_t v) { op(OP_MOVI); u8(td); u8(reg); return imm(td, v); }
    Asm& mov(uint8_t dst, uint8_t src) { op(OP_MOV); u8(dst); return u8(src); }
    Asm& pushReg(uint8_t td, uint8_t reg) { op(OP_PUSH_REG); u8(td); return u8(reg); }
    Asm& popReg(uint8_t td, uint8_t reg) { op(OP_POP_REG); u8(td); return u8(reg); }
    Asm& pushImm(uint8_t td, uint64_t v) { op(OP_PUSH_IMM); u8(td); return imm(td, v); }
    Asm& load(uint8_t td, uint8_t reg, uint8_t mode, uint32_t off) { op(OP_LOAD); u8(td); u8(reg); u8(mode); return u32(off); }
    Asm& store(uint8_t td, uint8_t reg, uint8_t mode, uint32_t off) { op(OP_STORE); u8(td); u8(reg); u8(mode); return u32(off); }
    Asm& lea(uint8_t mode, uint32_t off) { op(OP_LEA); u8(mode); return u32(off); }
    Asm& newHeap(uint32_t off, uint64_t size) { op(OP_NEW_HEAP); u32(off); return u64(size); }
    Asm& delHeap(uint32_t off) { op(OP_DEL_HEAP); return u32(off); }
    Asm& newArray(uint64_t size, uint32_t off) { op(OP_NEW_ARRAY); u64(size); return u32(off); }
    Asm& freeArray(uint32_t off) { op(OP_FREE_ARRAY); return u32(off); }
    Asm& memcpyOp(uint8_t dm, uint64_t dOff, uint8_t sm, uint64_t sOff, uint64_t n) {
        op(OP_MEMCPY); u8(dm); u64(dOff); u8(sm); u64(sOff); return u64(n);
    }
    Asm& getAddrs() { return op(OP_GET_ADDRS); }
    Asm& cout(uint8_t td) { return typed(OP_COUT, td); }
    Asm& getSystem() { return op(OP_GET_SYSTEM); }
    Asm& funcAddr(uint16_t fn) { op(OP_FUNC_ADDR); return u16(fn); }
    Asm& cmp(uint8_t sub, uint8_t td) { op(OP_CMP); u8(sub); return u8(td); }
    Asm& cvt(uint8_t src, uint8_t dst) { op(OP_CVT); u8(src); return u8(dst); }
    Asm& atomic(Op o, uint8_t td, uint8_t reg, uint8_t mode, uint32_t off) {
        op(o); u8(td); u8(reg); u8(mode); return u32(off);
    }
    Asm& threadSpawn(uint16_t fn, uint32_t argOff, uint32_t tidOutOff) {
        op(OP_THREAD_SPAWN); u16(fn); u32(argOff); return u32(tidOutOff);
    }
    Asm& threadJoin(uint32_t tidOff) { op(OP_THREAD_JOIN); return u32(tidOff); }
    Asm& threadExit() { return op(OP_THREAD_EXIT); }
    Asm& threadSelf(uint32_t outOff) { op(OP_THREAD_SELF); return u32(outOff); }
    Asm& threadYield() { return op(OP_THREAD_YIELD); }
    Asm& procSpawn(uint16_t fn, uint32_t argOff) { op(OP_PROC_SPAWN); u16(fn); return u32(argOff); }
    Asm& procWait(uint32_t pidOff, uint32_t statusOff) { op(OP_PROC_WAIT); u32(pidOff); return u32(statusOff); }
    Asm& procExit() { return op(OP_PROC_EXIT); }
    Asm& procSelf(uint32_t outOff) { op(OP_PROC_SELF); return u32(outOff); }
    Asm& procShare(uint64_t size, uint32_t outOff) { op(OP_PROC_SHARE); u64(size); return u32(outOff); }
    Asm& jitSubmit(uint16_t fn, uint32_t outOff) { op(OP_JIT_SUBMIT); u16(fn); return u32(outOff); }
    // 编译"任意一串字节码"：指针与长度从栈槽读，原生入口写回栈槽
    Asm& jitCompileBlob(uint32_t ptrOff, uint32_t lenOff, uint32_t outOff) {
        op(OP_JIT_COMPILE); u32(ptrOff); u32(lenOff); return u32(outOff);
    }
    // 调用寄存器里的原生入口（与 CALL_IND 同形，但目标是原生地址）
    Asm& callNative(uint8_t reg, uint32_t argOff, uint32_t retOff) {
        op(OP_CALL_NATIVE); u8(reg); u32(argOff); return u32(retOff);
    }
};

// ============================================================================
// 固定指令长度（码流里的"骨架"字节，不含 MOVI/PUSH_IMM 的立即数本身）
// ============================================================================
// 供 j8c 的长度核算与汇编器共用，避免两边各写一套长度表而漂移。
[[nodiscard]] inline uint32_t opLenFixed(uint8_t op) {
    switch (op) {
        case OP_MOVI: return 3;      // + tdBytes(立即数宽度)
        case OP_PUSH_IMM: return 2;  // + tdBytes
        case OP_JMP: case OP_BRANCH: case OP_STACK_MOVE: case OP_DEL_HEAP:
        case OP_FREE_ARRAY: case OP_THREAD_JOIN: case OP_THREAD_SELF: case OP_PROC_SELF:
        case OP_TRY_BEGIN: case OP_THROW:
            return 5;
        case OP_LEA: return 6;              // u8 mode + u32 off
        case OP_PROC_SPAWN: return 7;       // u16 funcIdx + u32 argOff
        case OP_JIT_SUBMIT: return 7;
        case OP_JIT_COMPILE: return 13;
        case OP_CALL_NATIVE: return 10;
        case OP_LOAD: case OP_STORE: case OP_ATOMIC_LOAD: case OP_ATOMIC_STORE:
        case OP_ATOMIC_XCHG: case OP_ATOMIC_CAS: case OP_ATOMIC_ADD:
            return 8;
        case OP_STACK_INIT: case OP_STACK_ALLOC: case OP_PROC_WAIT:
            return 9;
        case OP_CLOSURE_ENV_SLOT: return 5;
        case OP_CALL_IND:
            return 10;
        case OP_EXTERN_CALL: return 10;
        case OP_CALL: case OP_THREAD_SPAWN: return 11;
        case OP_NEW_HEAP: case OP_NEW_ARRAY: case OP_DL_REG: case OP_DL_CALL:
        case OP_PROC_SHARE:
            return 13;
        case OP_MEMCPY: return 27;
        case OP_MOV: case OP_PUSH_REG: case OP_POP_REG: case OP_CMP: case OP_CVT:
        case OP_FUNC_ADDR:
            return 3;
        case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_REM: case OP_NEG:
        case OP_SHL: case OP_SHR: case OP_AND: case OP_OR: case OP_XOR: case OP_NOT:
        case OP_SQRT: case OP_LOG: case OP_COUT:
            return 2;
        default:
            return 1;
    }
}

// ============================================================================
// 模块文件格式 v3（.bc）—— 编译器 / 汇编器 / 运行器 / 启动器共用
// ============================================================================
// 全小端：
//   [0..4)   magic "J3BC"
//   [4..8)   u32 version = 4
//   [8..12)  u32 funcCount
//   [12..16) u32 codeSize
//   [16..20) u32 entryFunc（入口函数下标；j8c 的 main 不一定是 0 号函数）
//   [20..)   funcCount × 12B：{ offset:u32, size:u32, argSize:u16, retSize:u16 }
//   ...      codeSize 字节码
// 函数在码流中首尾相接；JMP/BRANCH 的标签偏移是**函数相对**的，所以函数在模块内
// 位置无关，模块也可以整体重定位。
struct ModuleFunc {
    uint32_t offset = 0, size = 0, argSize = 0, retSize = 0, entry = 0;
};

struct ModuleImage {
    uint32_t entryFunc = 0;
    std::vector<ModuleFunc> funcs;
    std::vector<uint8_t> code;

    static void putU32(std::vector<uint8_t>& v, uint32_t x) {
        v.push_back(uint8_t(x)); v.push_back(uint8_t(x >> 8));
        v.push_back(uint8_t(x >> 16)); v.push_back(uint8_t(x >> 24));
    }
    static uint32_t getU32(const uint8_t* p) {
        return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    }

    [[nodiscard]] std::vector<uint8_t> serialize() const {
        std::vector<uint8_t> out;
        out.push_back('J'); out.push_back('3'); out.push_back('B'); out.push_back('C');
        putU32(out, 4);
        putU32(out, static_cast<uint32_t>(funcs.size()));
        putU32(out, static_cast<uint32_t>(code.size()));
        putU32(out, entryFunc);
        for (const auto& f : funcs) {
            putU32(out, f.offset); putU32(out, f.size);
            out.push_back(uint8_t(f.argSize)); out.push_back(uint8_t(f.argSize >> 8));
            out.push_back(uint8_t(f.retSize)); out.push_back(uint8_t(f.retSize >> 8));
        }
        out.insert(out.end(), code.begin(), code.end());
        return out;
    }
    bool deserialize(const uint8_t* p, size_t n) {
        if (n < 20 || p[0] != 'J' || p[1] != '3' || p[2] != 'B' || p[3] != 'C') return false;
        if (getU32(p + 4) != 4) return false;
        const uint32_t fc = getU32(p + 8), cs = getU32(p + 12);
        if (n < 20 + size_t(fc) * 12 + cs) return false;
        entryFunc = getU32(p + 16);
        funcs.clear();
        for (uint32_t i = 0; i < fc; ++i) {
            const uint8_t* q = p + 20 + size_t(i) * 12;
            ModuleFunc f;
            f.offset = getU32(q); f.size = getU32(q + 4);
            f.argSize = uint32_t(q[8]) | (uint32_t(q[9]) << 8);
            f.retSize = uint32_t(q[10]) | (uint32_t(q[11]) << 8);
            f.entry = f.offset;   // v4 不再单独存 entry（恒等于 offset）
            funcs.push_back(f);
        }
        code.assign(p + 20 + size_t(fc) * 12, p + 20 + size_t(fc) * 12 + cs);
        return true;
    }
};

} // namespace jadeight
