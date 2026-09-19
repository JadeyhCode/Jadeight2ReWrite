# Jadeight2ReWrite — Jadeight 字节码虚拟机（ISA v3）

Jadeight 生态的**虚拟机本体**：ISA v3（合并式指令集，**68 条 opcode**）的解释器 +
**copy-and-patch 模板 JIT** + 原生线程（`std::thread`）/ 原生进程（`fork` + `MAP_SHARED`）。
C++20，实现集中在 `Jadeight2.cpp` 一个文件里。

> ⚠️ **详细文档统一在启动器文档库**（`JadeightPoject/docs/`）。
> 入口：[JadeightPoject/docs/00-文档索引.md](../JadeightPoject/docs/00-文档索引.md)

| 想了解 | 看 |
|---|---|
| 68 条 opcode 逐条参考（编号、编码、TD、jasm 写法） | [docs/06-指令集参考.md](../JadeightPoject/docs/06-指令集参考.md) |
| v3 模块逐字节格式、内存模型、调用约定、多线程/多进程 | [docs/08-VM机制与字节码格式.md](../JadeightPoject/docs/08-VM机制与字节码格式.md) |
| copy-and-patch JIT：模板、重定位、三条 JIT 指令、性能 | [docs/14-JIT.md](../JadeightPoject/docs/14-JIT.md) |
| 生态总览与阅读路径 | [docs/00-文档索引.md](../JadeightPoject/docs/00-文档索引.md) |

## 本仓库内容

| 文件 | 说明 |
|---|---|
| `isa.hpp` | **ISA v3 的唯一事实源**：opcode 枚举、`TypeDesc`、长度表（`instrLen`/`opLenFixed`）、v3 模块格式（`ModuleImage`）、编码器（`Asm`）、助记名（`opName`） |
| `jit.hpp` | copy-and-patch 模板 JIT（模板预渲染 + 重定位 + 指令序号分派表） |
| `Jadeight2.cpp` | VM 本体：解释器、线程/进程、libffi 外部调用、以及 `main()` 里的内置自测 |
| `bench_rewrite.cpp` | 重写版基准程序 |
| `JadeightHistory/` | 历史版本快照（考古用，不要依赖） |
| `fastjit.inc` | 旧 Jadeight2 的展开式 JIT，已被 `jit.hpp` 取代，保留作对照 |

## 构建与自测

```bash
cmake -S . -B build-isa3 -DCMAKE_BUILD_TYPE=Release
cmake --build build-isa3 --target Jadeight2 -j4
./build-isa3/Jadeight2        # 不带参数 = 跑内置自测：43/43
```

> 注意：这个可执行文件的 `main()` **不接受命令行参数**——它跑的是内置自测，
> **不会**执行传进去的 `.bc`。要运行 `.bc` 用宿主运行器
> `../JadeightCompiler/build/j8run`（它 `#include` 本 VM 全量实现）。

自测覆盖：宽度/符号/浮点合并（同一 opcode + TD）、原生多函数与递归、原生进程
（fork + 共享内存写回）、原生线程（4 线程原子加）、模板 JIT（含热循环与 `fib(27)` 对照）、
`JIT_COMPILE`/`CALL_NATIVE` 闭环、`SCOPE_PUSH/POP` 与 `CALL_IND`、模板与直接发射
**逐字节等价**，以及 **ISA 长度表与编码器逐条一致**（64 条带编码器的指令）。

## 与其他工程

- 汇编层 [`../JadeightAbstractionCode`](../JadeightAbstractionCode)（`jasm`）与编译器
  [`../JadeightCompiler`](../JadeightCompiler)（`j8c`）都 `#include "isa.hpp"`，共用同一份 ISA 定义；
- `j8run` 宿主运行器通过 `#include "../Jadeight2ReWrite/Jadeight2.cpp"` 复用本 VM；
- [`../Jadeight2`](../Jadeight2) 是 **v2 旧实现**（177 条展开式 opcode、文件头 LE + 指令流 BE、
  12 字节 `FunctionSave` 头），只作对照；旧 `.bc` 不能被本 VM 装载（`cannot load v3 module`）。
