cmake_minimum_required(VERSION 3.12)
project(Locus LANGUAGES CXX)

# ==========================================
#              COMPILER
# ==========================================

if(NOT CMAKE_C_COMPILER)
    find_program(GCC_14_PATH gcc-14)
    if(GCC_14_PATH)
        set(CMAKE_C_COMPILER "${GCC_14_PATH}")
    endif()
endif()

if(NOT CMAKE_CXX_COMPILER)
    find_program(GPP_14_PATH g++-14)
    if(GPP_14_PATH)
        set(CMAKE_CXX_COMPILER "${GPP_14_PATH}")
    endif()
endif()

message(STATUS "Using C compiler: ${CMAKE_C_COMPILER}")
message(STATUS "Using CXX compiler: ${CMAKE_CXX_COMPILER}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ==========================================
#               OPTIONS
# ==========================================
option(LOCUS_USE_ASAN "Enable AddressSanitizer" OFF)

# ==========================================
#          DETECT ARCHITECTURE
# ==========================================
message(STATUS "Detected architecture: ${CMAKE_SYSTEM_PROCESSOR}")

set(LOCUS_ARCH_X86 OFF)
set(LOCUS_ARCH_ARM OFF)

if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
    set(LOCUS_ARCH_X86 ON)
    message(STATUS "Building for x86_64")
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(LOCUS_ARCH_ARM ON)
    message(STATUS "Building for ARM64 (NEON)")
endif()

# ==========================================
#             COMMON FLAGS
# ==========================================
set(COMMON_FLAGS
    -O3
    -fno-omit-frame-pointer
)

if (LOCUS_USE_ASAN)
    message(STATUS "AddressSanitizer enabled")
    list(APPEND COMMON_FLAGS -fsanitize=address -O1 -g)
    add_link_options(-fsanitize=address)
endif()

add_compile_options(${COMMON_FLAGS})

# ==========================================
#         SIMD CONFIGURATION
# ==========================================
if (LOCUS_ARCH_X86)

    if (LOCUS_ENABLE_AVX2)
        message(STATUS "SIMD: AVX2 enabled")
        add_compile_options(-mavx2 -mfma)

    elseif (LOCUS_ENABLE_SSE)
        message(STATUS "SIMD: SSE4.2 enabled")
        add_compile_options(-msse4.2 -mno-avx -mno-avx2)

    else()
        message(STATUS "SIMD: scalar (no SIMD flags)")
    endif()

endif()

if (LOCUS_ARCH_ARM)
    message(STATUS "SIMD: NEON (ARMv8 default)")
    add_compile_options(-march=armv8-a)
endif()

# ==========================================
#               OPENMP
# ==========================================
find_package(OpenMP REQUIRED)

if (OpenMP_CXX_FOUND)
    message(STATUS "OpenMP enabled")
else()
    message(FATAL_ERROR "OpenMP NOT FOUND")
endif()

# ==========================================
#       CORE LIBRARY: LOCUS (STATIC)
# ==========================================

file(GLOB_RECURSE LOCUS_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/locuslib/*.cpp"
)

add_library(Locus STATIC ${LOCUS_SOURCES})

target_include_directories(Locus PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(Locus PUBLIC OpenMP::OpenMP_CXX)

set_target_properties(Locus PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ==========================================
#       HNSWLIB FOR TESTS
# ==========================================

#add_library(hnswlib INTERFACE)
#target_include_directories(hnswlib INTERFACE 
#    ${CMAKE_SOURCE_DIR}/hnswlib
#)

# ==========================================
#               SUBDIRS
# ==========================================
enable_testing()
add_subdirectory(tests)
add_subdirectory(benches)