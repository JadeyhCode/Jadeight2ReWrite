//mei cuo zhe yi qian shi yi ge dong hua ruan jian hou mian fa xian tai niu bi le jiu la chu lai dan gan le
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <sys/wait.h>
#include <csignal>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <ffi.h>
#include<vector>
#include<dlfcn.h>
#include <iostream>
#include <link.h>
#include <string>
#include <iomanip>
#include<cstdlib>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <elf.h>
#include<thread>
#include <memory>
#include <limits>
#include<cstring>
#include"fastjit.inc"//zhe ban xu ni ji zui da de gai jing jiu shi ba fast jit jia dao le tou weng mo reng dai ma li
struct ByteCode
{
    std::vector<uint8_t> byteCode;
};
struct save
{
    std::vector<ByteCode> byteList;
};
struct Process;
struct Data
{
    save* ByteCodeSave;
    Process* mainProcess;
    uint8_t* stack;
    uint64_t stackSize;
    uint64_t stackPtr=1;
    uint64_t run=0;//0 shi yun xin 1 shi tui chu,qi yu de dou shi tui chu
    uint64_t ip=1;
    uint64_t saveIp=1;
    uint64_t funcIP;
    uint64_t regs[8];
};
struct Process
{
    std::vector<Data*> threadList;
};
uint64_t interpret(Data* threadData)
{
    ByteCode* BytecodePtr=&threadData->ByteCodeSave[threadData->saveIp].byteList[threadData->funcIP];
    const void* interpretedPTR[256]{&&ITFNewStack};
    strat:
    if (threadData->run!=0)
    {
        return threadData->run;
    }
    goto *interpretedPTR[(*BytecodePtr).byteCode[threadData->ip]];
    ITFNewStack:
    threadData->stack=new uint8_t[(*BytecodePtr).byteCode[threadData->ip]+1];//zhe li hou mian hui gai cheng du qu 64 bit
    threadData->ip+=5;
    goto *interpretedPTR[(*BytecodePtr).byteCode[threadData->ip]];
}
int main()
{
    return 0;
}
