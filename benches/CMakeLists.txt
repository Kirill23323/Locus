cmake_minimum_required(VERSION 3.12)

add_executable(benchmark_sift
    benchmark_sift.cpp
)

add_executable(benchmark_glove
    benchmark_glove.cpp
)

add_executable(benchmark_fashion
    benchmark_fashion.cpp
)

add_executable(benchmark_nytimes
    benchmark_nytimes.cpp
)

target_include_directories(benchmark_sift PRIVATE
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(benchmark_sift PRIVATE
    Locus
)

target_include_directories(benchmark_glove PRIVATE
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(benchmark_glove PRIVATE
    Locus
)

target_include_directories(benchmark_fashion PRIVATE
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(benchmark_fashion PRIVATE
    Locus
)

target_include_directories(benchmark_nytimes PRIVATE
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(benchmark_nytimes PRIVATE
    Locus
)

