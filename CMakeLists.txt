cmake_minimum_required(VERSION 3.22)
project(Jadeight2ReWrite CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ISA v3 说明见 isa.hpp：类型宽度/符号降级为参数，opcode 178 → 68（含异常三件套共 71），
# 原生多函数（save 函数目录 + 每线程帧栈）、原生线程（std::thread）、
# 原生进程（fork + MAP_SHARED）。
find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBFFI REQUIRED libffi)
find_package(Threads REQUIRED)

add_executable(Jadeight2 Jadeight2.cpp isa.hpp jit.hpp)
target_include_directories(Jadeight2 PRIVATE ${LIBFFI_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR})
target_link_libraries(Jadeight2 PRIVATE ${LIBFFI_LIBRARIES} dl Threads::Threads)

# 注：旧的 fastjit.inc 面向 Jadeight2 的展开式编码，已被 jit.hpp（ISA v3 模板 JIT）取代。
