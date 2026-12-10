# NOTES: this CMake is only for IDE indexing; for builds, run `bash develop.sh` or `python setup.py build`
cmake_minimum_required(VERSION 3.10)
project(mega_moe_910c LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -fPIC -idirafter /usr/include")

find_package(pybind11 REQUIRED)
find_package(Torch REQUIRED)

include_directories(
    csrc
    mega_moe/include
    build/deep-jit/include
    third-party/deep-jit/include
    ${ASCEND_HOME_PATH}/aarch64-linux/include
    ${TORCH_INCLUDE_DIRS} ${PYTHON_INCLUDE_DIRS}
    ${TORCH_NPU_INSTALL_PREFIX}/include
    ${TORCH_NPU_INSTALL_PREFIX}/include/third_party/acl/inc
)
link_directories(
    ${ASCEND_HOME_PATH}/lib64
    ${TORCH_INSTALL_PREFIX}/lib
    ${TORCH_NPU_INSTALL_PREFIX}/lib
)

pybind11_add_module(_C csrc/python_api.cpp)
target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES} torch_python ascendcl torch_npu opapi dl)
target_link_options(_C PRIVATE "-Wl,-Bsymbolic-functions")

add_executable(indexing EXCLUDE_FROM_ALL csrc/indexing/main.cpp)
