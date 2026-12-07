cmake_minimum_required(VERSION 3.18)

set(ROOT_FOLDER "${CMAKE_CURRENT_LIST_DIR}")

find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED)

# All dependencies are built in-tree and linked into the Python extension module:
# they must be position-independent on Linux (macOS is PIC by default).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Dependencies
include(FetchContent)
FetchContent_Declare(Eigen EXCLUDE_FROM_ALL
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip
  SOURCE_DIR "${ROOT_FOLDER}/deps/eigen-src"
)
FetchContent_Declare(nanobind
	GIT_REPOSITORY https://github.com/wjakob/nanobind.git
	GIT_TAG 116e098cfa96effca2a54e32e0ce5b93abe25393
	SOURCE_DIR "${ROOT_FOLDER}/deps/nanobind-src"
)
FetchContent_Declare(fabsim
	GIT_REPOSITORY https://github.com/DavidJourdan/fabsim.git
	GIT_TAG 54322da6ce1f51bb1e08c65d102be6737a7d0eda
	SOURCE_DIR "${ROOT_FOLDER}/deps/fabsim-src"
)
FetchContent_Declare(optim
	GIT_REPOSITORY https://github.com/DavidJourdan/optim.git
	GIT_TAG 2a2d48917a9b8d588e4174ad879212748ae5bfe4
	SOURCE_DIR "${ROOT_FOLDER}/deps/optim-src"
)
# optim falls back to Eigen's built-in linear solver when CHOLMOD (SuiteSparse) is absent;
# disabled by default so the project builds without extra system packages. Turn ON for a
# potentially faster static solve if suitesparse-dev is installed.
set(WITH_CHOLMOD OFF CACHE BOOL "Compile optim with the CHOLMOD solver")
FetchContent_Declare(TinyAD
  GIT_REPOSITORY https://github.com/patr-schm/TinyAD.git
  GIT_TAG 81fab13c3884b787c0f03bbbbb95b0f794e54434
  SOURCE_DIR "${ROOT_FOLDER}/deps/TinyAD-src"
)
# NOTE: the C++ libigl has no v2.6.1/v2.6.2 release tags (v2.6.0 -> v2.6.3).
# The libigl==2.6.1 pin in requirements.txt is the independently-versioned
# python bindings (PyPI project "libigl", repo libigl-python-bindings), NOT a
# C++ release. The production fabsim_py.so was built against v2.6.0 -- keep the
# C++ fetch pinned there.
FetchContent_Declare(libigl
  URL https://github.com/libigl/libigl/archive/refs/tags/v2.6.0.zip
  SOURCE_DIR "${ROOT_FOLDER}/deps/libigl-src"
)
FetchContent_MakeAvailable(eigen nanobind fabsim optim TinyAD libigl)

igl_include(restricted triangle)

nanobind_add_module(fabsim_py
	distance.cpp
	main.cpp
	data_to_mesh.cpp
	MuscleTissueElement.cpp
	MuscleTissueModel.cpp)
target_link_libraries(fabsim_py PRIVATE Eigen3::Eigen fabsim optim TinyAD igl::core igl_restricted::triangle)

# Optional CHOLMOD (supernodal) factorization for the implicit-Euler substep
# system M + dt^2 K. OFF by default: the release build must stay on Eigen's
# SimplicialLDLT so the committed milestone states keep regenerating
# bit-identically (the substep loop is bit-deterministic run-to-run). Turn ON
# for the speed lane once SuiteSparse headers are available
# (Debian: apt install libsuitesparse-dev / HPC: load the suitesparse module)
# -- then validate against the milestones: same factorization, different
# rounding.
option(WITH_CHOLMOD "Factor the implicit-Euler system with CHOLMOD supernodal LLT" OFF)
if(WITH_CHOLMOD)
  find_path(CHOLMOD_INCLUDE_DIR cholmod.h
            PATHS /usr/include/suitesparse /usr/include /usr/local/include/suitesparse)
  find_library(CHOLMOD_LIBRARY NAMES cholmod)
  if(NOT CHOLMOD_INCLUDE_DIR OR NOT CHOLMOD_LIBRARY)
    message(FATAL_ERROR "WITH_CHOLMOD=ON but SuiteSparse/CHOLMOD not found -- install libsuitesparse-dev")
  endif()
  target_include_directories(fabsim_py PRIVATE ${CHOLMOD_INCLUDE_DIR})
  target_link_libraries(fabsim_py PRIVATE ${CHOLMOD_LIBRARY})
  target_compile_definitions(fabsim_py PRIVATE FABSIM_CHOLMOD=1)
  message(STATUS "fabsim_py: substep solver = CHOLMOD supernodal LLT (${CHOLMOD_LIBRARY})")
endif()

set_target_properties(fabsim_py PROPERTIES
                             CXX_STANDARD 20
                             CXX_STANDARD_REQUIRED ON
                             CXX_EXTENSIONS ON)

set(CMAKE_INSTALL_PREFIX ${ROOT_FOLDER})
install(TARGETS fabsim_py
  LIBRARY 
  DESTINATION "${ROOT_FOLDER}")