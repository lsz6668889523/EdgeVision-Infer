cmake_minimum_required(VERSION 3.16)
project(EdgeVisionInfer VERSION 0.1.0 LANGUAGES CXX)

# Export compile_commands.json for clangd / VSCode IntelliSense
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build options (prepare cleanly for D2 ASan & D4 AVX2)
option(ENABLE_ASAN "Enable AddressSanitizer + UBSan" OFF)
option(ENABLE_AVX2 "Enable AVX2 and FMA SIMD instructions" OFF)
option(BUILD_TESTS "Build CTest unit tests" ON)

# Default to Release if not specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# Core static library target
add_library(edgevision_core STATIC
  src/core/version.cpp
)

target_include_directories(edgevision_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_compile_features(edgevision_core PUBLIC cxx_std_17)
set_target_properties(edgevision_core PROPERTIES
  CXX_EXTENSIONS OFF
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(edgevision_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(ENABLE_ASAN)
  message(STATUS "[EdgeVision] AddressSanitizer + UBSan ENABLED")
  target_compile_options(edgevision_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
  target_link_options(edgevision_core PUBLIC -fsanitize=address,undefined)
  target_compile_definitions(edgevision_core PUBLIC EDGEVISION_ASAN_ENABLED=1)
endif()

if(ENABLE_AVX2)
  message(STATUS "[EdgeVision] AVX2 + FMA ENABLED")
  target_compile_options(edgevision_core PUBLIC -mavx2 -mfma)
  target_compile_definitions(edgevision_core PUBLIC EDGEVISION_AVX2_ENABLED=1)
endif()

# CLI executable
add_executable(edgevision_cli
  src/main.cpp
)
target_link_libraries(edgevision_cli PRIVATE edgevision_core)

# Tests
if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
