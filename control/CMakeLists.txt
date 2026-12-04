cmake_minimum_required(VERSION 3.22)

project(examples CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build)

set(PINOCCHIO_DIR "/home/scpv57/work/Doog_cfr/cpp/pinocchio")
find_package(Eigen3 REQUIRED)

add_executable(example1 example1.cpp)

target_include_directories(example1 PRIVATE
    "${PINOCCHIO_DIR}/include"
    "${PINOCCHIO_DIR}/build/include"
)
target_link_libraries(example1 PRIVATE
    Eigen3::Eigen
    "${PINOCCHIO_DIR}/build/src/libpinocchio_parsers.so.4.1.0"
    "${PINOCCHIO_DIR}/build/src/libpinocchio_default.so.4.1.0"
)

target_compile_definitions(example1 PRIVATE
  BOOST_MPL_LIMIT_LIST_SIZE=30
  BOOST_MPL_LIMIT_VECTOR_SIZE=30
  BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS
  BOOST_FUSION_INVOKE_MAX_ARITY=12
)