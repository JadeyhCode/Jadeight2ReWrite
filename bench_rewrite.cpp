// bench_rewrite.cpp —— Jadeight2ReWrite (ISA v3) 基准：CALL/RET 密集 vs 紧循环
// 编译：g++ -O2 -std=c++20 bench_rewrite.cpp -o bench_rewrite -lffi -ldl -pthread
#include "Jadeight2.cpp"

#include <chrono>

using Clock = std::chrono::steady_clock;
static volatile uint64_t g_sink = 0;

static double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---------------- 基准 1：CALL/RET 密集（f(x) = x*3+5） ----------------
static void benchCall(uint64_t n) {
    // func1 = f(x)：从 R15（参数指针）取 x，算式写回 R14（返回值指针）
    Asm f;
    f.stackInit(1024, 32);
    f.stackAlloc(64);
    f.load(TD_U64, 0, 1, 0);                 // R0 = *argPtr = x
    f.movi(TD_U64, 1, 3);
    f.pushReg(TD_U64, 0).pushReg(TD_U64, 1).typed(OP_MUL, TD_U64);
    f.movi(TD_U64, 1, 5);
    f.pushReg(TD_U64, 1).typed(OP_ADD, TD_U64);
    f.popReg(TD_U64, 2);                     // R2 = x*3+5
    f.store(TD_U64, 2, 1, 0);                // *retPtr = R2
    f.ret();

    // func0 = 调用者：R0 里累加 f(R0)，循环 n 次
    Asm m;
    m.stackInit(4096, 32);
    m.stackAlloc(64);
    m.movi(TD_U64, 0, 0);
    const uint32_t loop = m.here();
    m.store(TD_U64, 0, 0, 0);                // 参数槽 slot0 = R0（跨调用保存）
    m.call(1, 0, 8);                         // f(R0) → slot8
    m.load(TD_U64, 0, 0, 8);                 // R0 = 返回值
    m.movi(TD_U64, 1, 1);
    m.pushReg(TD_U64, 0).pushReg(TD_U64, 1).typed(OP_ADD, TD_U64);
    m.popReg(TD_U64, 0);                     // R0 += 1
    m.movi(TD_U64, 2, n);
    m.pushReg(TD_U64, 0).pushReg(TD_U64, 2).cmp(CMP_LT, TD_U64); // R0 < n ?
    m.branchLabel(loop);
    m.halt();

    VM vm;
    vm.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vm.module.addFunction(f.bytes().data(), f.bytes().size(), 8, 8);
    vm.module.freeze();
    if (!vm.trap.empty()) { std::printf("call bench asm error: %s\n", vm.trap.c_str()); return; }

    Thread* t = runModule(vm);
    auto t0 = Clock::now();
    // 重跑：重建线程，避免把解释器启动算进去 —— 用同一模块再跑一遍同一函数
    Process* pr = vm.newProcess();
    Thread* t2 = vm.spawnThread(pr, 0, nullptr, 0, true);
    vm.joinAll(t2);
    const double ms = msSince(t0);
    g_sink += loadRaw(t2->stack + 0, 8);
    std::printf("ReWrite  CALL  %8llu 次调用  %9.2f ms\n", (unsigned long long)n, ms);
    (void)t;
}

// ---------------- 基准 2：紧循环算术（不跨函数） ----------------
static void benchLoop(uint64_t n) {
    Asm m;
    m.stackInit(4096, 32);
    m.stackAlloc(64);
    m.movi(TD_U64, 0, 0);
    const uint32_t loop = m.here();
    m.movi(TD_U64, 1, 3);
    m.pushReg(TD_U64, 0).pushReg(TD_U64, 1).typed(OP_MUL, TD_U64);
    m.movi(TD_U64, 1, 5);
    m.pushReg(TD_U64, 1).typed(OP_ADD, TD_U64);
    m.popReg(TD_U64, 0);
    m.movi(TD_U64, 1, 1);
    m.pushReg(TD_U64, 0).pushReg(TD_U64, 1).typed(OP_ADD, TD_U64);
    m.popReg(TD_U64, 0);
    m.movi(TD_U64, 2, n);
    m.pushReg(TD_U64, 0).pushReg(TD_U64, 2).cmp(CMP_LT, TD_U64);
    m.branchLabel(loop);
    m.halt();

    VM vm;
    vm.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vm.module.freeze();

    Thread* t = runModule(vm);
    auto t0 = Clock::now();
    Process* pr = vm.newProcess();
    Thread* t2 = vm.spawnThread(pr, 0, nullptr, 0, true);
    vm.joinAll(t2);
    const double ms = msSince(t0);
    g_sink += loadRaw(t2->stack + 0, 8);
    std::printf("ReWrite  LOOP  %8llu 次迭代  %9.2f ms\n", (unsigned long long)n, ms);
    (void)t;
}

static void benchThreads(uint64_t perThread, int n) {
    Asm w;
    w.stackInit(512, 32);
    w.stackAlloc(64);
    w.getAddrs();
    w.popReg(TD_U64, 0); w.popReg(TD_U64, 1); w.popReg(TD_U64, 2); w.popReg(TD_U64, 3);
    w.store(TD_U64, 0, 0, 0);
    w.movi(TD_U64, 5, perThread);
    const uint32_t loop = w.here();
    w.movi(TD_U64, 4, 1);
    w.atomic(OP_ATOMIC_ADD, TD_U64, 4, 1, 0);
    w.pushReg(TD_U64, 5).pushImm(TD_U64, 1).typed(OP_SUB, TD_U64);
    w.popReg(TD_U64, 5);
    w.pushReg(TD_U64, 5).pushImm(TD_U64, 0).cmp(CMP_GT, TD_U64);
    w.branchLabel(loop);
    w.threadExit();

    Asm m;
    m.stackInit(4096, 64);
    m.stackAlloc(128);
    for (int i = 0; i < n; ++i) m.threadSpawn(1, 0, static_cast<uint32_t>(i * 8));
    for (int i = 0; i < n; ++i) m.threadJoin(static_cast<uint32_t>(i * 8));
    m.halt();

    VM vm;
    vm.module.addFunction(m.bytes().data(), m.bytes().size(), 0, 0);
    vm.module.addFunction(w.bytes().data(), w.bytes().size(), 0, 0);
    vm.module.freeze();
    Process* pr = vm.newProcess();
    Thread* t = vm.spawnThread(pr, 0, nullptr, 0, false);
    auto t0 = Clock::now();
    vm.joinAll(t);
    const double ms = msSince(t0);
    std::printf("ReWrite  THREAD %d 线程 × %llu 原子加  %9.2f ms  (counter=%llu)\n",
                n, (unsigned long long)perThread, ms,
                (unsigned long long)vm.mgr->counter.load());
}

int main(int argc, char** argv) {
    const uint64_t nCall = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 2000000;
    const uint64_t nLoop = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 20000000;
    std::printf("=== Jadeight2ReWrite 基准 ===\n");
    benchCall(nCall);
    benchLoop(nLoop);
    benchThreads(200000, 4);
    std::printf("sink=%llu\n", (unsigned long long)g_sink);
    return 0;
}
