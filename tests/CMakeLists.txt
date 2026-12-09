# GoogleTest comes from numsim_googletest() in the top-level CMakeLists.txt.

add_executable(numsim_codegen_tests
    main.cpp
    CodegenContextTest.cpp
    ScalarCodeEmitTest.cpp
    TensorCodeEmitTest.cpp
    DotProductEmitTest.cpp
    SpectralCodeEmitTest.cpp
    SpectralMirrorTest.cpp
    RecipeTest.cpp
    MooseTargetTest.cpp
    RoleFlexibilityTest.cpp
    RecipeRegistrySmokeTest.cpp
    PassFrameworkTest.cpp
    StateVariableTest.cpp
    TimeIntegrationTest.cpp
    LocalJacobianTest.cpp
    IntegrationTest.cpp
    LocalNewtonTest.cpp
    AlgorithmicTangentTest.cpp
    LinearAlgebraEmitterTest.cpp
    NumSimMaterialTargetTest.cpp
    TargetFactoryTest.cpp
    CanEmitTest.cpp
    NegativePathTest.cpp
    CalculiXTargetTest.cpp
)

target_link_libraries(numsim_codegen_tests
    PRIVATE
        numsim::codegen
        numsim_codegen_warnings
        GTest::gtest
)
# The registry smoke test consumes examples/recipe_registry.h directly.
target_include_directories(numsim_codegen_tests
    PRIVATE ${CMAKE_SOURCE_DIR}/examples)

include(GoogleTest)
gtest_discover_tests(numsim_codegen_tests)

# ─── Compile-check test ────────────────────────────────────────────────────
#
# Round-trip test: build a small recipe, run it to generate a header,
# compile a driver that #include's the generated header, run the driver.
# Catches codegen bugs that produce syntactically invalid C++ or
# semantically wrong math — the regular unit tests only check strings.

add_executable(generate_compile_check_recipe
    generated/generate_compile_check_recipe.cpp)
target_link_libraries(generate_compile_check_recipe
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(GENERATED_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/CompileCheck.h)
set(GENERATED_HARDENING_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/HardeningCheck.h)
set(GENERATED_NEWTON_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/NewtonCheck.h)
set(GENERATED_AUTOCAT_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/AutocatalyticCheck.h)
# Phase 3b-2b (issue #35): coupled-Newton compile-check header. Its generated
# code uses Eigen for the dense solve (see below).
set(GENERATED_COUPLED_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/CoupledCheck.h)
# CAS f3e799e catch-up (#275/#285): piecewise tensor-output compile-check —
# exercises the tensor_if_then_else materialized-ternary emission vs tmech.
set(GENERATED_PIECEWISE_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/PiecewiseCheck.h)
# Review #87 t2s coverage: the tensor_to_scalar_if_then_else sibling, reachable
# only as a subterm (lifted into a tensor output via with_tensor_mul).
set(GENERATED_PIECEWISE_T2S_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/PiecewiseT2sCheck.h)
# Verification spine (#90): nonlinear-stress consistent-tangent FD compile-check.
set(GENERATED_TANGENT_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/TangentCheck.h)
# #142: tensor_to_scalar OUTPUT compile-check — scalar-from-tensor outputs
# (trace, von-Mises-like) emitted as `double &<name>_out` parameters.
set(GENERATED_T2S_OUTPUT_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/T2sOutputCheck.h)
# Issue #8: user symbols named like generated identifiers (t0/t1 CSE temps,
# T0/T1 template parameters) — compiling this header IS the regression gate.
set(GENERATED_RESERVED_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/ReservedNamesCheck.h)

add_custom_command(
    OUTPUT ${GENERATED_HEADER} ${GENERATED_HARDENING_HEADER}
           ${GENERATED_NEWTON_HEADER} ${GENERATED_AUTOCAT_HEADER}
           ${GENERATED_COUPLED_HEADER} ${GENERATED_PIECEWISE_HEADER}
           ${GENERATED_PIECEWISE_T2S_HEADER} ${GENERATED_TANGENT_HEADER}
           ${GENERATED_T2S_OUTPUT_HEADER}
           ${GENERATED_RESERVED_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND $<TARGET_FILE:generate_compile_check_recipe>
            ${GENERATED_HEADER} ${GENERATED_HARDENING_HEADER}
            ${GENERATED_NEWTON_HEADER} ${GENERATED_AUTOCAT_HEADER}
            ${GENERATED_COUPLED_HEADER} ${GENERATED_PIECEWISE_HEADER}
            ${GENERATED_PIECEWISE_T2S_HEADER} ${GENERATED_TANGENT_HEADER}
            ${GENERATED_T2S_OUTPUT_HEADER}
            ${GENERATED_RESERVED_HEADER}
    DEPENDS generate_compile_check_recipe
    COMMENT "Generating compile-check headers via numsim-codegen"
    VERBATIM)

# Phase 3b-2b: the coupled-Newton generated code includes <Eigen/Dense>. The CI
# runners don't ship libeigen3-dev, so fetch Eigen (header-only — DOWNLOAD_ONLY,
# no Eigen CMake configure) and expose just its include dir to the driver.
# Commit-SHA pin (issue #141); SHA = tag 3.4.0. CPM auto-disables shallow
# clones for commit-hash tags (see the numsim-cas pin comment in the
# top-level CMakeLists.txt), so no GIT_SHALLOW here.
CPMAddPackage(
    NAME eigen3
    GITLAB_REPOSITORY libeigen/eigen
    GIT_TAG 3147391d946bb4b6c68edd901f2add6ac1f31f8c # 3.4.0
    DOWNLOAD_ONLY YES)

add_executable(compile_check_driver
    generated/compile_check_driver.cpp
    ${GENERATED_HEADER}
    ${GENERATED_HARDENING_HEADER}
    ${GENERATED_NEWTON_HEADER}
    ${GENERATED_AUTOCAT_HEADER}
    ${GENERATED_COUPLED_HEADER}
    ${GENERATED_PIECEWISE_HEADER}
    ${GENERATED_PIECEWISE_T2S_HEADER}
    ${GENERATED_TANGENT_HEADER}
    ${GENERATED_T2S_OUTPUT_HEADER}
    ${GENERATED_RESERVED_HEADER})
target_include_directories(compile_check_driver
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated ${eigen3_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_link_libraries(compile_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)

gtest_discover_tests(compile_check_driver)

# ─── Spectral lowering end-to-end gate (#105, slice 5) ───────────────────────
# Generate log(A) and its tangent d log(A)/dA as tmech-only C++, then compile
# and run it, checking both against the CAS evaluator — including at eigenvalue
# coalescence (b=I), where the divided-difference guard must stay finite. This
# is the compile-and-run gate behind the symbolic spectral tangent.
add_executable(generate_spectral_check
    generated/generate_spectral_check.cpp)
target_link_libraries(generate_spectral_check
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(GENERATED_SPECTRAL_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/SpectralCheck.h)
add_custom_command(
    OUTPUT ${GENERATED_SPECTRAL_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND $<TARGET_FILE:generate_spectral_check> ${GENERATED_SPECTRAL_HEADER}
    DEPENDS generate_spectral_check
    COMMENT "Generating spectral e2e header via numsim-codegen"
    VERBATIM)

add_executable(spectral_check_driver
    generated/spectral_check_driver.cpp
    ${GENERATED_SPECTRAL_HEADER})
target_include_directories(spectral_check_driver
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(spectral_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)

gtest_discover_tests(spectral_check_driver)

# ─── MOOSE Hencky material end-to-end gate (#105 follow-up) ──────────────────
# Emit the Hencky hyperelastic material (spectral stress + exact consistent
# tangent) via the StandaloneCxx target, compile it, and FD-verify the tangent
# (distinct + near-identity) plus finiteness at coalescence. Proves the spectral
# lowering composes into a real generated constitutive material.
add_executable(generate_hencky_check
    generated/generate_hencky_check.cpp)
target_include_directories(generate_hencky_check
    PRIVATE ${CMAKE_SOURCE_DIR}/examples)
target_link_libraries(generate_hencky_check
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(GENERATED_HENCKY_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/HenckyCheck.h)
add_custom_command(
    OUTPUT ${GENERATED_HENCKY_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND $<TARGET_FILE:generate_hencky_check> ${GENERATED_HENCKY_HEADER}
    DEPENDS generate_hencky_check
    COMMENT "Generating Hencky material header via numsim-codegen"
    VERBATIM)

add_executable(hencky_check_driver
    generated/hencky_check_driver.cpp
    ${GENERATED_HENCKY_HEADER})
target_include_directories(hencky_check_driver
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(hencky_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)

gtest_discover_tests(hencky_check_driver)

# ─── First-PK SVK (P, F) end-to-end gate ─────────────────────────────────────
# Emit the first-Piola SVK example (P = F·S + consistent tangent dP/dF) via the
# StandaloneCxx target, compile it, and FD-verify dP/dF in general (non-symmetric)
# directions. The strain enters through C = FᵀF, so this is the end-to-end
# regression for the tmech-v1.1.1 lazy-operand fix.
add_executable(generate_fpsvk_check
    generated/generate_fpsvk_check.cpp)
target_include_directories(generate_fpsvk_check
    PRIVATE ${CMAKE_SOURCE_DIR}/examples)
target_link_libraries(generate_fpsvk_check
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(GENERATED_FPSVK_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/FpSvkCheck.h)
add_custom_command(
    OUTPUT ${GENERATED_FPSVK_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND $<TARGET_FILE:generate_fpsvk_check> ${GENERATED_FPSVK_HEADER}
    DEPENDS generate_fpsvk_check
    COMMENT "Generating first-PK SVK material header via numsim-codegen"
    VERBATIM)

add_executable(fpsvk_check_driver
    generated/fpsvk_check_driver.cpp
    ${GENERATED_FPSVK_HEADER})
target_include_directories(fpsvk_check_driver
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(fpsvk_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)

gtest_discover_tests(fpsvk_check_driver)

# ─── St. Venant–Kirchhoff (S, E) end-to-end gate ─────────────────────────────
# Emit the shipped St. Venant–Kirchhoff example (2nd-PK stress S + consistent
# tangent dS/dE) via the StandaloneCxx target, compile it, and FD-verify the
# tangent in every symmetric direction. Demonstrates selecting the (2nd-PK,
# Green–Lagrange) conjugate pair by making E the differentiation input — the
# tangent MOOSE's total-Lagrangian kernels consume. Uses only diff(tensor,
# tensor) (no spectral machinery), so it lives on the primary path.
add_executable(generate_svk_check
    generated/generate_svk_check.cpp)
target_include_directories(generate_svk_check
    PRIVATE ${CMAKE_SOURCE_DIR}/examples)
target_link_libraries(generate_svk_check
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(GENERATED_SVK_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/SvkCheck.h)
add_custom_command(
    OUTPUT ${GENERATED_SVK_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND $<TARGET_FILE:generate_svk_check> ${GENERATED_SVK_HEADER}
    DEPENDS generate_svk_check
    COMMENT "Generating St. Venant–Kirchhoff material header via numsim-codegen"
    VERBATIM)

add_executable(svk_check_driver
    generated/svk_check_driver.cpp
    ${GENERATED_SVK_HEADER})
target_include_directories(svk_check_driver
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(svk_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)

gtest_discover_tests(svk_check_driver)

# ─── #108 material-compiler front-end end-to-end gate ────────────────────────
# Emit the ENERGY-DERIVED St. Venant–Kirchhoff material (S=∂ψ/∂E, tangent
# ∂²ψ/∂E², both derived by cas::diff of the potential), compile it, and verify
# the derived stress against the independently hand-written closed form plus the
# derived tangent against FD. Proves the material compiler produces the material
# a human would have written by hand.
add_executable(generate_energy_check
    generated/generate_energy_check.cpp)
target_include_directories(generate_energy_check
    PRIVATE ${CMAKE_SOURCE_DIR}/examples)
target_link_libraries(generate_energy_check
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(GENERATED_SVK_ENERGY_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/SvkEnergyCheck.h)
set(GENERATED_NL_ENERGY_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/NlEnergyCheck.h)
set(GENERATED_NS_ENERGY_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/NsEnergyCheck.h)
add_custom_command(
    OUTPUT ${GENERATED_SVK_ENERGY_HEADER} ${GENERATED_NL_ENERGY_HEADER}
           ${GENERATED_NS_ENERGY_HEADER}
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND $<TARGET_FILE:generate_energy_check>
            ${GENERATED_SVK_ENERGY_HEADER} ${GENERATED_NL_ENERGY_HEADER}
            ${GENERATED_NS_ENERGY_HEADER}
    DEPENDS generate_energy_check
    COMMENT "Generating energy-derived material headers via numsim-codegen"
    VERBATIM)

add_executable(energy_check_driver
    generated/energy_check_driver.cpp
    ${GENERATED_SVK_ENERGY_HEADER} ${GENERATED_NL_ENERGY_HEADER}
    ${GENERATED_NS_ENERGY_HEADER})
target_include_directories(energy_check_driver
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(energy_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)

gtest_discover_tests(energy_check_driver)

# A full contraction to a scalar (dot_product) used non-linearly: generated,
# compiled, and compared with finite differences for both index orders.
add_executable(generate_dot_product_check
    generated/generate_dot_product_check.cpp)
target_link_libraries(generate_dot_product_check
    PRIVATE numsim::codegen numsim_codegen_warnings)
set(_ncg_dot_out ${CMAKE_CURRENT_BINARY_DIR}/generated/dot_product)
set(_ncg_dot_headers
    ${_ncg_dot_out}/DotStraight.h ${_ncg_dot_out}/DotSwapped.h
    ${_ncg_dot_out}/DotPower.h ${_ncg_dot_out}/DotLog.h)
add_custom_command(
    OUTPUT ${_ncg_dot_headers}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_ncg_dot_out}
    COMMAND $<TARGET_FILE:generate_dot_product_check> ${_ncg_dot_out}
    DEPENDS generate_dot_product_check
    COMMENT "Generating materials with a contraction to a scalar"
    VERBATIM)
add_executable(dot_product_check_driver
    generated/dot_product_check_driver.cpp ${_ncg_dot_headers})
target_include_directories(dot_product_check_driver PRIVATE ${_ncg_dot_out})
target_link_libraries(dot_product_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)
gtest_discover_tests(dot_product_check_driver)

# ─── numsim-materials end-to-end gate (Phase B) ──────────────────────────────
#
# The string-asserting NumSimMaterialTargetTest proves the emitted TEXT matches
# the rk_integrator contract; it CANNOT prove the emitted code compiles and runs
# against the real solver. This gate does: it generates NumSimMaterialTarget rate
# materials (linear dα/dt=K·α and nonlinear dα/dt=K·α²), compiles them against
# the REAL numsim-materials + numsim-core headers, runs them through the real
# rk_integrator, and verifies both convergence (closed-form) and the emitted
# rate / rate_derivative VALUES — closing the dominant gap behind #89.
#
# Source resolution (in order):
#   1. a local checkout at NUMSIM_MATERIALS_DIR / NUMSIM_CORE_DIR if it has the
#      headers (fast path for dev — no download);
#   2. else, if NUMSIM_CODEGEN_FETCH_MATERIALS=ON, CPM-fetch them (DOWNLOAD_ONLY:
#      headers only, so numsim-materials' own CMake / FetchContents never run and
#      cannot collide with our tmech/Eigen). CI sets this ON.
#   3. else SKIP.
#
# Pins: numsim-core is a release, numsim-materials a commit of its `main`.
# Both are immutable SHAs so CI stays reproducible; a local checkout at
# another commit only warns (#140).
set(NUMSIM_MATERIALS_DIR "${CMAKE_SOURCE_DIR}/../numsim-materials"
    CACHE PATH "numsim-materials checkout (header-only) for the Phase B e2e gate")
set(NUMSIM_CORE_DIR "${CMAKE_SOURCE_DIR}/../numsim-core"
    CACHE PATH "numsim-core checkout (header-only) for the Phase B e2e gate")
option(NUMSIM_CODEGEN_FETCH_MATERIALS
    "CPM-fetch numsim-materials/numsim-core for the Phase B e2e gate when no \
local checkout is present (headers only)" OFF)
# Single source of truth.
set(_ncg_materials_pin "37aa50bc7eddc29fff2cbb4a82f766dd4ffe6cac") # main, 2026-11-26
set(_ncg_core_pin      "055fce46fb54dcf39288d3e855546b08b021afea") # v1.5.0; tensor history needs the numsim-core#17 fix (#92)

set(_ncg_materials_inc "")
set(_ncg_core_inc "")
if(EXISTS "${NUMSIM_MATERIALS_DIR}/include/numsim-materials/solvers/rk_integrator.h"
   AND EXISTS "${NUMSIM_CORE_DIR}/include/numsim-core/input_parameter_controller.h")
    set(_ncg_materials_inc "${NUMSIM_MATERIALS_DIR}/include")
    set(_ncg_core_inc "${NUMSIM_CORE_DIR}/include")
    message(STATUS "Phase B e2e gate: using local checkouts "
                   "(${NUMSIM_MATERIALS_DIR})")
    # issue #140: a local checkout SILENTLY overrides the CI pins, so local
    # ctest and CI can disagree about the same commit (observed live: a J2
    # unload-retention failure against a numsim-materials feature branch
    # while the pinned contract passes). Warn loudly when the checkout's
    # HEAD is not the pinned SHA so a red/green divergence is explainable
    # at configure time rather than after a confusing test failure.
    find_package(Git QUIET)
    if(Git_FOUND)
        include(${CMAKE_SOURCE_DIR}/cmake/ncg_pin_drift.cmake)
        _ncg_warn_on_pin_drift("${NUMSIM_MATERIALS_DIR}"
            "${_ncg_materials_pin}" "numsim-materials")
        _ncg_warn_on_pin_drift("${NUMSIM_CORE_DIR}"
            "${_ncg_core_pin}" "numsim-core")
    endif()
elseif(NUMSIM_CODEGEN_FETCH_MATERIALS)
    # DOWNLOAD_ONLY: fetch sources without running their CMake (header-only use).
    CPMAddPackage(NAME numsim_materials_e2e
        GITHUB_REPOSITORY NumSim-Stack/numsim-materials
        GIT_TAG ${_ncg_materials_pin} DOWNLOAD_ONLY YES)
    CPMAddPackage(NAME numsim_core_e2e
        GITHUB_REPOSITORY NumSim-Stack/numsim-core
        GIT_TAG ${_ncg_core_pin} DOWNLOAD_ONLY YES)
    set(_ncg_materials_inc "${numsim_materials_e2e_SOURCE_DIR}/include")
    set(_ncg_core_inc "${numsim_core_e2e_SOURCE_DIR}/include")
    message(STATUS "Phase B e2e gate: CPM-fetched siblings (pinned)")
endif()

if(_ncg_materials_inc AND _ncg_core_inc)
    add_executable(generate_numsim_material_check
        generated/generate_numsim_material_check.cpp)
    target_link_libraries(generate_numsim_material_check
        PRIVATE numsim::codegen numsim_codegen_warnings)

    set(GENERATED_LINEAR_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/LinearHardening.h)
    set(GENERATED_NONLINEAR_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/NonlinearDecay.h)
    set(GENERATED_VISCO_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/Viscoelastic.h)
    set(GENERATED_RETURNMAP_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/ReturnMap.h)
    set(GENERATED_RETURNMAP_CUBIC_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/ReturnMapCubic.h)
    set(GENERATED_J2_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/J2Return.h)
    set(GENERATED_J2_VOCE_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/J2Voce.h)
    set(GENERATED_J2_SWIFT_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/J2Swift.h)
    set(GENERATED_J2PATHDEP_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/J2PathDep.h)
    set(GENERATED_J2DERIVED_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/J2ReturnDerived.h)
    add_custom_command(
        OUTPUT ${GENERATED_LINEAR_HEADER} ${GENERATED_NONLINEAR_HEADER}
               ${GENERATED_VISCO_HEADER} ${GENERATED_RETURNMAP_HEADER}
               ${GENERATED_RETURNMAP_CUBIC_HEADER} ${GENERATED_J2_HEADER}
               ${GENERATED_J2_VOCE_HEADER} ${GENERATED_J2_SWIFT_HEADER}
               ${GENERATED_J2PATHDEP_HEADER} ${GENERATED_J2DERIVED_HEADER}
        COMMAND ${CMAKE_COMMAND} -E make_directory
                ${CMAKE_CURRENT_BINARY_DIR}/generated
        COMMAND $<TARGET_FILE:generate_numsim_material_check>
                ${GENERATED_LINEAR_HEADER} ${GENERATED_NONLINEAR_HEADER}
                ${GENERATED_VISCO_HEADER} ${GENERATED_RETURNMAP_HEADER}
                ${GENERATED_RETURNMAP_CUBIC_HEADER} ${GENERATED_J2_HEADER}
                ${GENERATED_J2_VOCE_HEADER} ${GENERATED_J2_SWIFT_HEADER}
                ${GENERATED_J2PATHDEP_HEADER} ${GENERATED_J2DERIVED_HEADER}
        DEPENDS generate_numsim_material_check
        COMMENT "Generating numsim-materials rate materials via NumSimMaterialTarget"
        VERBATIM)

    add_executable(numsim_material_check_driver
        generated/numsim_material_check_driver.cpp
        ${GENERATED_LINEAR_HEADER} ${GENERATED_NONLINEAR_HEADER}
        ${GENERATED_VISCO_HEADER} ${GENERATED_RETURNMAP_HEADER}
        ${GENERATED_RETURNMAP_CUBIC_HEADER} ${GENERATED_J2_HEADER}
        ${GENERATED_J2_VOCE_HEADER} ${GENERATED_J2_SWIFT_HEADER}
        ${GENERATED_J2PATHDEP_HEADER} ${GENERATED_J2DERIVED_HEADER})
    # numsim-materials, numsim-core, Eigen and tmech are header-only and included
    # as SYSTEM so their warnings stay silent under the first-party -Werror gate.
    # tmech (via cas's CPM) is needed for the tensor-stress material/test.
    target_include_directories(numsim_material_check_driver SYSTEM PRIVATE
        ${_ncg_materials_inc}
        ${_ncg_core_inc}
        ${eigen3_SOURCE_DIR}
        ${tmech_SOURCE_DIR}/include)
    target_include_directories(numsim_material_check_driver PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
    # The generated material is first-party emitted code — gate it -Wall -Wextra.
    target_link_libraries(numsim_material_check_driver
        PRIVATE numsim_codegen_warnings_light GTest::gtest GTest::gtest_main)
    gtest_discover_tests(numsim_material_check_driver)

    # Stateless (elastic / hyperelastic) materials: no integrator or solver; the
    # driver compares them with numsim-materials' hand-written equivalents.
    add_executable(generate_numsim_stateless_check
        generated/generate_numsim_stateless_check.cpp)
    target_link_libraries(generate_numsim_stateless_check
        PRIVATE numsim::codegen numsim_codegen_warnings)
    set(GENERATED_STATELESS_LINEAR_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/StatelessLinearElastic.h)
    set(GENERATED_STATELESS_SVK_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/StatelessSaintVenant.h)
    set(GENERATED_STATELESS_NEOHOOKE_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/StatelessNeoHooke.h)
    set(GENERATED_STATELESS_FOURIER_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/StatelessFourier.h)
    set(GENERATED_STATELESS_MIXED_HEADER
        ${CMAKE_CURRENT_BINARY_DIR}/generated/StatelessMixedRank.h)
    add_custom_command(
        OUTPUT ${GENERATED_STATELESS_LINEAR_HEADER}
               ${GENERATED_STATELESS_SVK_HEADER}
               ${GENERATED_STATELESS_NEOHOOKE_HEADER}
               ${GENERATED_STATELESS_FOURIER_HEADER}
               ${GENERATED_STATELESS_MIXED_HEADER}
        COMMAND ${CMAKE_COMMAND} -E make_directory
                ${CMAKE_CURRENT_BINARY_DIR}/generated
        COMMAND $<TARGET_FILE:generate_numsim_stateless_check>
                ${GENERATED_STATELESS_LINEAR_HEADER}
                ${GENERATED_STATELESS_SVK_HEADER}
                ${GENERATED_STATELESS_NEOHOOKE_HEADER}
                ${GENERATED_STATELESS_FOURIER_HEADER}
                ${GENERATED_STATELESS_MIXED_HEADER}
        DEPENDS generate_numsim_stateless_check
        COMMENT "Generating stateless numsim-materials materials via NumSimMaterialTarget"
        VERBATIM)
    add_executable(numsim_stateless_check_driver
        generated/numsim_stateless_check_driver.cpp
        ${GENERATED_STATELESS_LINEAR_HEADER} ${GENERATED_STATELESS_SVK_HEADER}
        ${GENERATED_STATELESS_NEOHOOKE_HEADER} ${GENERATED_STATELESS_FOURIER_HEADER}
        ${GENERATED_STATELESS_MIXED_HEADER})
    target_include_directories(numsim_stateless_check_driver SYSTEM PRIVATE
        ${_ncg_materials_inc}
        ${_ncg_core_inc}
        ${eigen3_SOURCE_DIR}
        ${tmech_SOURCE_DIR}/include)
    target_include_directories(numsim_stateless_check_driver PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_link_libraries(numsim_stateless_check_driver
        PRIVATE numsim_codegen_warnings_light GTest::gtest GTest::gtest_main)
    gtest_discover_tests(numsim_stateless_check_driver)

    # Material-law front-end: numsim_matlaw generates the example laws from
    # their text; the driver compares them with a C++ recipe, with the
    # hand-written neo_hooke and with finite differences.
    if(NUMSIM_CODEGEN_BUILD_CAS_PARSER)
        add_executable(generate_matlaw_check generated/generate_matlaw_check.cpp)
        target_link_libraries(generate_matlaw_check
            PRIVATE numsim::codegen numsim_codegen_warnings)
        set(_ncg_matlaw_out ${CMAKE_CURRENT_BINARY_DIR}/generated/matlaw)
        set(_ncg_matlaw_examples ${CMAKE_SOURCE_DIR}/examples/matlaw)
        set(_ncg_matlaw_headers
            ${_ncg_matlaw_out}/include/materials/NeoHooke.h
            ${_ncg_matlaw_out}/include/materials/MooneyRivlin.h
            ${_ncg_matlaw_out}/include/materials/Yeoh.h
            ${_ncg_matlaw_out}/include/materials/AllFunctions.h)
        add_custom_command(
            OUTPUT ${_ncg_matlaw_headers}
                   ${_ncg_matlaw_out}/include/materials/NeoHookeRecipe.h
            COMMAND $<TARGET_FILE:numsim_matlaw>
                    ${_ncg_matlaw_examples}/neo_hooke.matlaw
                    --target numsim_material --out ${_ncg_matlaw_out} --force
            COMMAND $<TARGET_FILE:numsim_matlaw>
                    ${_ncg_matlaw_examples}/mooney_rivlin.matlaw
                    --target numsim_material --out ${_ncg_matlaw_out} --force
            COMMAND $<TARGET_FILE:numsim_matlaw>
                    ${_ncg_matlaw_examples}/yeoh.matlaw
                    --target numsim_material --out ${_ncg_matlaw_out} --force
            COMMAND $<TARGET_FILE:numsim_matlaw>
                    ${CMAKE_CURRENT_SOURCE_DIR}/matlaw/all_functions.matlaw
                    --target numsim_material --out ${_ncg_matlaw_out} --force
            COMMAND $<TARGET_FILE:generate_matlaw_check>
                    ${_ncg_matlaw_out}/include/materials/NeoHookeRecipe.h
            DEPENDS numsim_matlaw generate_matlaw_check
                    ${CMAKE_CURRENT_SOURCE_DIR}/matlaw/all_functions.matlaw
                    ${_ncg_matlaw_examples}/neo_hooke.matlaw
                    ${_ncg_matlaw_examples}/mooney_rivlin.matlaw
                    ${_ncg_matlaw_examples}/yeoh.matlaw
            COMMENT "Generating the example material laws via numsim_matlaw"
            VERBATIM)
        add_executable(matlaw_check_driver
            generated/matlaw_check_driver.cpp
            ${_ncg_matlaw_headers}
            ${_ncg_matlaw_out}/include/materials/NeoHookeRecipe.h)
        target_include_directories(matlaw_check_driver SYSTEM PRIVATE
            ${_ncg_materials_inc}
            ${_ncg_core_inc}
            ${eigen3_SOURCE_DIR}
            ${tmech_SOURCE_DIR}/include)
        target_include_directories(matlaw_check_driver PRIVATE
            ${_ncg_matlaw_out}/include/materials)
        target_link_libraries(matlaw_check_driver
            PRIVATE numsim_codegen_warnings_light GTest::gtest GTest::gtest_main)
        gtest_discover_tests(matlaw_check_driver)
    endif()
    message(STATUS "Phase B e2e gate ENABLED")
else()
    message(STATUS "Phase B e2e gate SKIPPED: no local checkout at "
                   "${NUMSIM_MATERIALS_DIR} / ${NUMSIM_CORE_DIR} and "
                   "NUMSIM_CODEGEN_FETCH_MATERIALS=OFF")
endif()

# ─── MOOSE-stub compile gate (#132) ──────────────────────────────────────────
#
# MooseMaterialTarget's emitted .h/.C pairs were never compiled anywhere — the
# string-asserting MooseTargetTest cannot catch emitted code that is not valid
# C++. This gate generates representative materials (see
# generated/generate_moose_check.cpp for the recipe list) and compiles every
# emitted .C as its own TU against the minimal MOOSE API stubs in
# tests/moose_stub/ (Material, InputParameters, MaterialProperty,
# RankTwoTensor/RankFourTensor (contiguous Real storage, element accessor only,
# like the real classes),
# libmesh warning brackets). The driver additionally runs one quadrature-point
# evaluation through the stubs and value-checks the results (issue #12).
add_executable(generate_moose_check generated/generate_moose_check.cpp)
target_link_libraries(generate_moose_check
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(_ncg_moose_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/generated/moose)
# One entry per recipe emitted by generate_moose_check — keep in sync.
set(_ncg_moose_units
    MooseShearCheck
    MooseTangentCheck
    MooseSpectralCheck
    MooseNewtonCheck
    MooseCoupledCheck
    MooseMixedCheck)
set(_ncg_moose_sources "")
set(_ncg_moose_headers "")
foreach(_ncg_moose_unit IN LISTS _ncg_moose_units)
    list(APPEND _ncg_moose_sources ${_ncg_moose_gen_dir}/${_ncg_moose_unit}.C)
    list(APPEND _ncg_moose_headers ${_ncg_moose_gen_dir}/${_ncg_moose_unit}.h)
endforeach()

add_custom_command(
    OUTPUT ${_ncg_moose_sources} ${_ncg_moose_headers}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_ncg_moose_gen_dir}
    COMMAND $<TARGET_FILE:generate_moose_check> ${_ncg_moose_gen_dir}
    DEPENDS generate_moose_check
    COMMENT "Generating MOOSE materials via MooseMaterialTarget"
    VERBATIM)

# Every emitted .C is a real compiled TU of this target — that compilation is
# the gate. numsim::codegen provides tmech + the shipped spectral runtime
# header (same as the other generated-code drivers); Eigen is SYSTEM for the
# coupled recipe's dense solve.
add_executable(moose_check_driver
    generated/moose_check_driver.cpp
    ${_ncg_moose_sources}
    ${_ncg_moose_headers})
target_include_directories(moose_check_driver PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/moose_stub
    ${_ncg_moose_gen_dir})
target_include_directories(moose_check_driver SYSTEM PRIVATE
    ${eigen3_SOURCE_DIR})
target_link_libraries(moose_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)

gtest_discover_tests(moose_check_driver)

# ─── CalculiX external-behaviour end-to-end gate ─────────────────────────────
#
# Emit full isotropic linear elasticity as (a) a StandaloneCxx header (for the
# FD tangent + stress oracle) and (b) a CalculiXExternal `NCG_UMAT` .cpp, then
# compile a driver that calls the emitted `NCG_UMAT` exactly as `ccx` would
# (via its external/dlopen ABI) and checks stre(6)/stiff(21) against an
# INDEPENDENT isotropic oracle. Proves the abq_std Voigt boundary + column-major
# stiff packing with zero external deps — the correctness lock behind the real
# `ccx` run (examples/calculix/).
add_executable(generate_calculix_check
    generated/generate_calculix_check.cpp)
target_link_libraries(generate_calculix_check
    PRIVATE numsim::codegen numsim_codegen_warnings)

set(GENERATED_ELASTIC_HEADER
    ${CMAKE_CURRENT_BINARY_DIR}/generated/LinearElastic.h)
set(GENERATED_ELASTIC_EXT
    ${CMAKE_CURRENT_BINARY_DIR}/generated/LinearElastic_ext.cpp)
set(GENERATED_ELASTIC_THROW_EXT
    ${CMAKE_CURRENT_BINARY_DIR}/generated/LinearElasticThrow_ext.cpp)
set(GENERATED_SHADOW_EXT
    ${CMAKE_CURRENT_BINARY_DIR}/generated/ShadowNames_ext.cpp)
add_custom_command(
    OUTPUT ${GENERATED_ELASTIC_HEADER} ${GENERATED_ELASTIC_EXT}
           ${GENERATED_ELASTIC_THROW_EXT} ${GENERATED_SHADOW_EXT}
    COMMAND ${CMAKE_COMMAND} -E make_directory
            ${CMAKE_CURRENT_BINARY_DIR}/generated
    COMMAND $<TARGET_FILE:generate_calculix_check>
            ${GENERATED_ELASTIC_HEADER} ${GENERATED_ELASTIC_EXT}
            ${GENERATED_ELASTIC_THROW_EXT} ${GENERATED_SHADOW_EXT}
    DEPENDS generate_calculix_check
    COMMENT "Generating CalculiX external material + standalone header"
    VERBATIM)

add_executable(calculix_check_driver
    generated/calculix_check_driver.cpp
    ${GENERATED_ELASTIC_HEADER}
    ${GENERATED_ELASTIC_EXT})
target_include_directories(calculix_check_driver
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated
            ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_link_libraries(calculix_check_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)
gtest_discover_tests(calculix_check_driver)

# The extern "C" entry must not let an exception reach ccx: a plugin whose
# recipe call throws has to answer with zeroed outputs and PNEWDT = 0.25.
add_executable(calculix_throw_driver
    generated/calculix_throw_driver.cpp
    ${GENERATED_ELASTIC_THROW_EXT})
target_link_libraries(calculix_throw_driver
    PRIVATE numsim::codegen numsim_codegen_warnings_light
            GTest::gtest GTest::gtest_main)
gtest_discover_tests(calculix_throw_driver)

# Compile-only: recipe parameters named like the plugin's own locals must not
# collide with them.
add_library(calculix_shadow_names OBJECT ${GENERATED_SHADOW_EXT})
target_link_libraries(calculix_shadow_names
    PRIVATE numsim::codegen numsim_codegen_warnings_light)

# ─── Header-purity guard ───────────────────────────────────────────────────
#
# Public headers under include/ must never #include heavy template libraries
# that should stay PRIVATE to the STATIC backend implementations. This is
# the structural invariant that lets the inja + nlohmann/json adoption in
# #20 happen without exploding consuming-TU compile times. Adding new
# disallowed names here is cheaper than a separate CI workflow and runs in
# every matrix configuration via `ctest`.
add_test(
    NAME HeaderPurity
    COMMAND ${CMAKE_COMMAND}
        "-DSEARCH_ROOT=${CMAKE_SOURCE_DIR}/include"
        "-DDISALLOWED_PATTERN=inja|nlohmann/json"
        -P ${CMAKE_SOURCE_DIR}/cmake/check_header_purity.cmake
)
# The script exits non-zero on violation via message(FATAL_ERROR) — that's
# what fails the test. The FAIL_REGULAR_EXPRESSION below is belt-and-braces
# so even a future non-fatal `message(WARNING ...)` still trips ctest.
set_tests_properties(HeaderPurity PROPERTIES
    FAIL_REGULAR_EXPRESSION "HeaderPurity violation")

# ─── Harness self-tests (no ccx needed) ──────────────────────────────────────
# The fake ccx executables are shell scripts, so not on Windows (ccx runs on Linux only in CI).
find_program(NUMSIM_PYTHON3 python3)
if(NUMSIM_PYTHON3 AND NOT WIN32)
  add_test(NAME calculix_harness_selftest
           COMMAND ${NUMSIM_PYTHON3} -I
                   ${CMAKE_CURRENT_SOURCE_DIR}/calculix/test_harness_selftest.py)
endif()

# Sibling-drift warning logic (issue #140), exercised against real git
# checkouts: clean / drifted / dirty / untracked-only / worktree / non-git /
# non-git nested in another repo / missing.
add_test(
    NAME PinDriftWarning
    COMMAND ${CMAKE_COMMAND}
        "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        -P ${CMAKE_SOURCE_DIR}/cmake/check_pin_drift.cmake
)

# ─── numsim-cas parser linkage ───────────────────────────────────────────────
if(NUMSIM_CODEGEN_BUILD_CAS_PARSER)
    add_executable(numsim_cas_parser_test CasParserTest.cpp main.cpp)
    target_link_libraries(numsim_cas_parser_test
        PRIVATE numsim::codegen NumSim_CAS::Parser
                numsim_codegen_warnings GTest::gtest)
    gtest_discover_tests(numsim_cas_parser_test)

    # Material-law front-end: reader, writer, diagnostics, limits, fuzzing.
    add_executable(numsim_matlaw_tests MatlawTest.cpp main.cpp)
    target_link_libraries(numsim_matlaw_tests
        PRIVATE numsim::codegen_matlaw numsim_codegen_warnings GTest::gtest)
    target_compile_definitions(numsim_matlaw_tests
        PRIVATE NUMSIM_CODEGEN_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    gtest_discover_tests(numsim_matlaw_tests)

    # numsim_matlaw as a separate process: exit codes, JSON, files.
    foreach(_ncg_case IN ITEMS
            describe check invalid_law usage generate generation_error)
        add_test(NAME numsim_matlaw_cli_${_ncg_case}
            COMMAND ${CMAKE_COMMAND}
                -DTOOL=$<TARGET_FILE:numsim_matlaw>
                -DEXAMPLES=${CMAKE_SOURCE_DIR}/examples/matlaw
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/matlaw_cli
                -DCASE=${_ncg_case}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/matlaw/cli_test.cmake)
    endforeach()
endif()
