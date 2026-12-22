cmake_minimum_required(VERSION 3.25)
# 3.25: numsim-cmake adds dependencies with FetchContent_Declare(SYSTEM), so
# numsim-cas's headers are system includes and do not trip our warnings.

project(NumSim_CodeGen
    VERSION 0.1.0
    DESCRIPTION "Code generation from numsim-cas symbolic expressions for MOOSE constitutive models"
    HOMEPAGE_URL "https://github.com/NumSim-Stack/numsim-codegen"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Shared NumSim CMake modules: ../numsim-cmake when present, else the pinned tag.
include(cmake/numsim_bootstrap.cmake)
include(NumSimOptimization)
numsim_optimization()
include(NumSimDependency)
include(NumSimWarnings)

# ─── Options ────────────────────────────────────────────────────────────────

option(NUMSIM_CODEGEN_BUILD_TESTS "Build numsim-codegen tests" ON)
option(NUMSIM_CODEGEN_BUILD_EXAMPLES "Build numsim-codegen examples" ON)
option(NUMSIM_CODEGEN_USE_LOCAL_CAS "Use a local numsim-cas checkout (set NUMSIM_CAS_SOURCE_DIR)" OFF)
option(NUMSIM_CODEGEN_BUILD_CAS_PARSER "Build numsim-cas with its string parser and the parser test" OFF)
option(NUMSIM_CODEGEN_BUILD_MATLAW "Build the material-law front-end (.matlaw reader and numsim_matlaw); turns the numsim-cas string parser on" ${PROJECT_IS_TOP_LEVEL})
if(NUMSIM_CODEGEN_BUILD_MATLAW)
    set(NUMSIM_CODEGEN_BUILD_CAS_PARSER ON)
endif()
option(NUMSIM_CODEGEN_WERROR "Treat first-party warnings as errors (forced on in Debug)" OFF)

# First-party warning set (numsim_codegen_warnings INTERFACE target). Defined
# early so every first-party compiled target can link it PRIVATE.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/warnings.cmake)

# GoogleTest before CPM: with CPM's CMAKE_POLICY_DEFAULT_CMP0126=NEW, a fetched
# googletest keeps FetchContent's gtest_SOURCE_DIR and misses its own sources.
if(NUMSIM_CODEGEN_BUILD_TESTS)
    include(NumSimGoogleTest)
    numsim_googletest()
endif()

# ─── Dependency manager: CPM ───────────────────────────────────────────────
#
# CPM fetches the header-only test dependencies (Eigen, the Phase B e2e
# siblings) without running their CMake (DOWNLOAD_ONLY), which
# numsim_dependency cannot express.
#
# CPM.cmake is downloaded once at configure time and reused thereafter.
# This is the pattern CPM's own README recommends — avoids vendoring a
# 1300-line third-party file in our tree, keeps bumping to a one-line
# change, and stays reproducible via the SHA256 pin below.
#
# To bump CPM:
#   1. Pick a new release at https://github.com/cpm-cmake/CPM.cmake/releases
#   2. Update CPM_DOWNLOAD_VERSION and CPM_HASH_SHA256 below.
#      (curl -sL <url> | sha256sum  for the hash.)
#
# CPM_SOURCE_CACHE (env var or -D) — share the downloaded CPM.cmake AND
# all CPM-fetched dependencies across projects on the same machine.
# Recommended for local dev:  export CPM_SOURCE_CACHE=$HOME/.cache/CPM

set(CPM_DOWNLOAD_VERSION 0.42.3)
set(CPM_HASH_SHA256
    a609e875fd532b067174250f6abbc3dac22fe2d64869783fb1e80bda1625c844)

if(CPM_SOURCE_CACHE)
    set(CPM_DOWNLOAD_LOCATION
        "${CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
elseif(DEFINED ENV{CPM_SOURCE_CACHE})
    set(CPM_DOWNLOAD_LOCATION
        "$ENV{CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
else()
    set(CPM_DOWNLOAD_LOCATION
        "${CMAKE_BINARY_DIR}/cmake/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
endif()

# Verify the cached file's hash on every configure (not just on initial
# download). A truncated download (interrupted ctrl-C), disk corruption,
# or tampering with a shared CPM_SOURCE_CACHE would otherwise be trusted
# silently. file(SHA256) on a ~60 KB file is sub-millisecond, so the cost
# is negligible.
set(_numsim_cpm_cache_ok FALSE)
if(EXISTS "${CPM_DOWNLOAD_LOCATION}")
    file(SHA256 "${CPM_DOWNLOAD_LOCATION}" _numsim_cpm_cached_hash)
    if(_numsim_cpm_cached_hash STREQUAL "${CPM_HASH_SHA256}")
        set(_numsim_cpm_cache_ok TRUE)
    else()
        message(STATUS
            "Cached CPM.cmake at ${CPM_DOWNLOAD_LOCATION} has wrong hash; re-downloading")
        file(REMOVE "${CPM_DOWNLOAD_LOCATION}")
    endif()
endif()

if(NOT _numsim_cpm_cache_ok)
    message(STATUS
        "Downloading CPM.cmake v${CPM_DOWNLOAD_VERSION} to ${CPM_DOWNLOAD_LOCATION}")
    file(DOWNLOAD
        "https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake"
        "${CPM_DOWNLOAD_LOCATION}"
        EXPECTED_HASH SHA256=${CPM_HASH_SHA256})
endif()

include("${CPM_DOWNLOAD_LOCATION}")

# ─── numsim-cas dependency ──────────────────────────────────────────────────
#
# Pinned to a commit: bump it deliberately (issues #13, #21). numsim_dependency
# never uses an installed copy here; -DFETCHCONTENT_SOURCE_DIR_NUMSIM_CAS=<dir>
# or NUMSIM_CODEGEN_USE_LOCAL_CAS builds against a local checkout instead.
if(NUMSIM_CODEGEN_USE_LOCAL_CAS)
    if(NOT NUMSIM_CAS_SOURCE_DIR)
        message(FATAL_ERROR "NUMSIM_CODEGEN_USE_LOCAL_CAS=ON requires NUMSIM_CAS_SOURCE_DIR to be set")
    endif()
    message(STATUS "Using local numsim-cas at ${NUMSIM_CAS_SOURCE_DIR}")
    set(FETCHCONTENT_SOURCE_DIR_NUMSIM_CAS "${NUMSIM_CAS_SOURCE_DIR}")
endif()
include(cmake/numsim_cas_pin.cmake)
# numsim_dependency keeps the value an earlier configure cached: a parser that
# is turned on later must still reach numsim-cas.
if(NUMSIM_CODEGEN_BUILD_CAS_PARSER)
    set(NUMSIM_CAS_BUILD_PARSER ON CACHE STRING "numsim_cas: set by numsim_dependency" FORCE)
endif()
numsim_dependency(numsim_cas
    TARGET NumSim_CAS
    GIT_REPOSITORY https://github.com/NumSim-Stack/numsim-cas.git
    GIT_TAG ${NUMSIM_CODEGEN_CAS_PIN}
    NO_FIND_PACKAGE
    OPTIONS NUMSIM_CAS_BUILD_TESTS=OFF NUMSIM_CAS_BUILD_EXAMPLES=OFF
            NUMSIM_CAS_BUILD_BENCHMARK=OFF NUMSIM_CAS_INSTALL_LIBRARY=OFF
            NUMSIM_CAS_BUILD_PARSER=${NUMSIM_CODEGEN_BUILD_CAS_PARSER})
# A parent project may have added numsim-cas before, without its parser.
if(NUMSIM_CODEGEN_BUILD_CAS_PARSER AND NOT TARGET NumSim_CAS::Parser)
    message(FATAL_ERROR "numsim-cas was added without its string parser "
                        "(NumSim_CAS::Parser); configure it with "
                        "-DNUMSIM_CAS_BUILD_PARSER=ON")
endif()

# ─── Library ────────────────────────────────────────────────────────────────
#
# Two-target layout:
#   numsim_codegen_headers — INTERFACE façade. Public recipe/role/codegen-emit
#                            headers. Pulls only lightweight deps (numsim-cas,
#                            tmech). Safe for any consuming TU to include.
#   numsim_codegen         — STATIC core. Backend implementations live here as
#                            .cpp translation units. Future heavy deps (inja,
#                            nlohmann/json — see issue #20) will link PRIVATE
#                            here, never escaping into the public ABI.
#
# Downstream users link `numsim::codegen` and get both transitively. The split
# exists so heavy template libraries never appear in the umbrella header.

add_library(numsim_codegen_headers INTERFACE)
# `numsim::codegen_headers` is the type-only alias for downstream consumers
# that want the recipe/role/codegen-emit API without linking the STATIC
# backend implementations. Useful for headers-only adapter libraries and
# for the future Layer-2 `CompiledModel` work tracked in #18.
add_library(numsim::codegen_headers ALIAS numsim_codegen_headers)

target_include_directories(numsim_codegen_headers
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(numsim_codegen_headers INTERFACE NumSim_CAS)
target_compile_features(numsim_codegen_headers INTERFACE cxx_std_23)

# NOTE: the ∂(tensor)/∂(scalar) seam (detail::diff_tensor_wrt_scalar, cas#275)
# self-detects the overload via __has_include of the CAS visitor header — see
# include/numsim_codegen/passes/internal/algorithmic_tangent.h. No compile
# definition is set here: an unconditional macro would make that inline
# function's body differ between TUs that do and don't see it (an ODR hazard),
# and would also lie if the pin ever drifted to a CAS without the overload.

add_library(numsim_codegen STATIC
    src/derivatives.cpp
    src/integration.cpp
    src/targets/standalone_cxx.cpp
    src/targets/moose_material.cpp
    src/targets/numsim_material.cpp
    src/targets/calculix_external.cpp
    src/targets/target_factory.cpp)
add_library(numsim::codegen ALIAS numsim_codegen)
target_link_libraries(numsim_codegen
    PUBLIC numsim_codegen_headers
    PRIVATE numsim_codegen_warnings)

# POSITION_INDEPENDENT_CODE ON: downstream MOOSE apps and similar consumers
# typically build as shared libraries / plugins. Linking a non-PIC STATIC
# into a .so fails on x86_64 with R_X86_64_32 relocation errors.
#
# Hidden visibility + inlines-hidden: prepares the STATIC for the future
# inja + nlohmann/json PRIVATE link (#20) — symbols from those deps must
# not leak into consumers' dynamic-symbol tables.
set_target_properties(numsim_codegen PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

# ─── Material-law front-end ─────────────────────────────────────────────────
#
# Reader, checker and writer of `.matlaw` documents and their translation into
# a recipe (docs/matlaw.md). The numsim-cas string parser stays a PRIVATE
# dependency.
if(NUMSIM_CODEGEN_BUILD_MATLAW)
    add_library(numsim_codegen_matlaw STATIC
        src/matlaw/text.cpp
        src/matlaw/reader.cpp
        src/matlaw/stateful.cpp
        src/matlaw/rate_expression.cpp
        src/matlaw/expression.cpp
        src/matlaw/analysis.cpp
        src/matlaw/typing.cpp
        src/matlaw/values.cpp
        src/matlaw/build_model.cpp
        src/matlaw/cost.cpp
        )
    add_library(numsim::codegen_matlaw ALIAS numsim_codegen_matlaw)
    target_link_libraries(numsim_codegen_matlaw
        PUBLIC numsim_codegen
        PRIVATE NumSim_CAS::Parser numsim_codegen_warnings)
    set_target_properties(numsim_codegen_matlaw PROPERTIES
        POSITION_INDEPENDENT_CODE ON)
    add_subdirectory(tools)
endif()

# ─── Tests ──────────────────────────────────────────────────────────────────

if(NUMSIM_CODEGEN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ─── Examples ───────────────────────────────────────────────────────────────

if(NUMSIM_CODEGEN_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# ─── Install ────────────────────────────────────────────────────────────────
# CMake package config / export targets are deferred until numsim-cas itself
# exports installable targets (currently it does not expose NumSim_CAS in an
# export set, which blocks install(EXPORT) here). When that lands, switch
# to install(TARGETS ... EXPORT NumSimCodegenTargets) and emit a config file.

# issue #133: the installed tree is NOT consumer-ready — no export set /
# package config (blocked upstream, see above), and the dependency headers
# (numsim-cas, tmech) are not installed alongside, so the tree cannot be
# consumed even by hand. Shipping that unconditionally was worse than not
# installing: `make install` of a superproject embedding this repo via
# add_subdirectory also picked these rules up with no opt-out. Gate them
# behind an explicitly experimental option until the find_package story
# lands; supported consumption is add_subdirectory / FetchContent / CPM.
option(NUMSIM_CODEGEN_INSTALL
    "Install headers + static lib (EXPERIMENTAL: no CMake package config \
yet; installed headers still require numsim-cas/tmech includes)" OFF)

if(NUMSIM_CODEGEN_INSTALL)
    include(GNUInstallDirs)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    # Only the STATIC target produces an installable archive. The INTERFACE
    # `numsim_codegen_headers` target has no binary artifact — its headers
    # are already installed via `install(DIRECTORY include/ ...)` above. It
    # will get added to install(TARGETS ... EXPORT ...) once the export-set
    # story lands (see the comment block above).
    install(TARGETS numsim_codegen
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    install(FILES LICENSE
        DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/doc/numsim-codegen)
endif()
