cmake_minimum_required(VERSION 3.16)
project(simulating_iqp_kernels CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenMP paprallelization
find_package(OpenMP REQUIRED)

# CLI driver for iqp_kernel_simulated (used by test/test_iqp_simulated_vs_pennylane.py)
add_executable(exact_simulation_cli test/exact_simulation_cli.cpp)
target_include_directories(exact_simulation_cli PRIVATE src)
target_link_libraries(exact_simulation_cli PRIVATE OpenMP::OpenMP_CXX)

# CLI driver for sampling-based iqp_kernel 
add_executable(sampling_simulation_cli test/sampling_simulation_cli.cpp)
target_include_directories(sampling_simulation_cli PRIVATE src)
target_link_libraries(sampling_simulation_cli PRIVATE OpenMP::OpenMP_CXX)

# Kernel runner for dataset studies
add_executable(dataset_runner datasets/kernel_eval/dataset_runner.cpp)
target_include_directories(dataset_runner PRIVATE src)
target_link_libraries(dataset_runner PRIVATE OpenMP::OpenMP_CXX)

# Runtime comparison runner entrypoint
add_executable(runtime_runner test/runtime_eval.cpp)
target_include_directories(runtime_runner PRIVATE src)
target_link_libraries(runtime_runner PRIVATE OpenMP::OpenMP_CXX)

# Error eval
add_executable(error_kernels test/error_kernels.cpp)
target_include_directories(error_kernels PRIVATE src)
target_link_libraries(error_kernels PRIVATE OpenMP::OpenMP_CXX)


