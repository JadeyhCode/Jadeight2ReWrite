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
    uint64_t stackPtr;
    uint64_t run=1;//1 shi yun xin 0 shi tui chu,qi yu de dou shi tui chu
    uint64_t ip;
    uint64_t saveIp;
    uint64_t regs[8];
};
struct Process
{
    std::vector<Data*> threadList;
};
uint8_t interpret(Data* threadData)
{

}
int main()
{
    return 0;
}
