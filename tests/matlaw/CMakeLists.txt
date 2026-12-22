# Tests of the material-law front-end (docs/matlaw.md).
add_executable(numsim_matlaw_tests
    IntegrationPlanTest.cpp
    StatefulParityTest.cpp
    StatefulReaderTest.cpp
    MaterialDerivativesTest.cpp
    MatlawDocumentTest.cpp
    MatlawReaderTest.cpp
    MatlawExpressionTest.cpp
    MatlawAnalysisTest.cpp
    MatlawTypingTest.cpp
    MatlawBuildTest.cpp
    MatlawCostTest.cpp
    MatlawValuesTest.cpp
    )
# The tests reach the layers below the public headers as well.
target_include_directories(numsim_matlaw_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src/matlaw)
target_compile_definitions(numsim_matlaw_tests
    PRIVATE NUMSIM_CODEGEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
target_link_libraries(numsim_matlaw_tests
    PRIVATE numsim::codegen_matlaw numsim_codegen_warnings
            GTest::gtest GTest::gtest_main)
gtest_discover_tests(numsim_matlaw_tests)

# End-to-end gate: the laws below are generated from their text and compiled
# against numsim-materials; the driver compares them with a C++ recipe, with
# the hand-written neo_hooke and with finite differences.
if(_ncg_matlaw_e2e)
    add_executable(generate_matlaw_check generate_matlaw_check.cpp)
    target_link_libraries(generate_matlaw_check
        PRIVATE numsim::codegen_matlaw numsim_codegen_warnings)
    set(_ncg_matlaw_out ${CMAKE_CURRENT_BINARY_DIR}/generated)
    set(_ncg_matlaw_laws
        ${PROJECT_SOURCE_DIR}/examples/matlaw/neo_hooke.matlaw
        ${PROJECT_SOURCE_DIR}/examples/matlaw/mooney_rivlin.matlaw
        ${PROJECT_SOURCE_DIR}/examples/matlaw/yeoh.matlaw
        ${CMAKE_CURRENT_SOURCE_DIR}/all_functions.matlaw
        ${CMAKE_CURRENT_SOURCE_DIR}/awkward_names.matlaw)
    set(_ncg_matlaw_headers
        ${_ncg_matlaw_out}/matlaw_NeoHooke.h
        ${_ncg_matlaw_out}/matlaw_MooneyRivlin.h
        ${_ncg_matlaw_out}/matlaw_Yeoh.h
        ${_ncg_matlaw_out}/matlaw_AllFunctions.h
        ${_ncg_matlaw_out}/matlaw_double.h
        ${_ncg_matlaw_out}/ScalarRates.h
        ${_ncg_matlaw_out}/NeoHookeRecipe.h)
    add_custom_command(
        OUTPUT ${_ncg_matlaw_headers}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${_ncg_matlaw_out}
        COMMAND $<TARGET_FILE:generate_matlaw_check> ${_ncg_matlaw_out}
                ${_ncg_matlaw_laws}
        DEPENDS generate_matlaw_check ${_ncg_matlaw_laws}
        COMMENT "Generating materials from material-law documents"
        VERBATIM)
    add_executable(matlaw_check_driver
        matlaw_check_driver.cpp ${_ncg_matlaw_headers})
    target_include_directories(matlaw_check_driver SYSTEM PRIVATE
        ${_ncg_materials_inc}
        ${_ncg_core_inc}
        ${eigen3_SOURCE_DIR}
        ${tmech_SOURCE_DIR}/include)
    target_include_directories(matlaw_check_driver PRIVATE ${_ncg_matlaw_out})
    target_link_libraries(matlaw_check_driver
        PRIVATE numsim_codegen_warnings_light GTest::gtest GTest::gtest_main)
    gtest_discover_tests(matlaw_check_driver)
endif()

# The output writer of numsim_matlaw on its own: rollback at every step,
# planted links, runs at the same time.
find_package(Threads REQUIRED)
add_executable(numsim_matlaw_output_tests
    MatlawOutputTest.cpp ${PROJECT_SOURCE_DIR}/tools/output.cpp)
target_link_libraries(numsim_matlaw_output_tests
    PRIVATE numsim_codegen_warnings GTest::gtest GTest::gtest_main
            Threads::Threads)
gtest_discover_tests(numsim_matlaw_output_tests)

# Running out of memory in the library, at every step: a binary of its own,
# as it replaces the global allocation functions.
add_executable(numsim_matlaw_memory_tests MatlawMemoryTest.cpp)
target_link_libraries(numsim_matlaw_memory_tests
    PRIVATE numsim::codegen_matlaw numsim_codegen_warnings
            GTest::gtest GTest::gtest_main)
gtest_discover_tests(numsim_matlaw_memory_tests)

# numsim_matlaw as a separate process: exit codes, JSON, files.
foreach(_ncg_case IN ITEMS
        describe check invalid_law usage generate generation_error limits
        concurrent)
    add_test(NAME numsim_matlaw_cli_${_ncg_case}
        COMMAND ${CMAKE_COMMAND}
            -DTOOL=$<TARGET_FILE:numsim_matlaw>
            -DEXAMPLES=${PROJECT_SOURCE_DIR}/examples/matlaw
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli
            -DCASE=${_ncg_case}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.cmake)
endforeach()

add_test(NAME numsim_matlaw_cli_stateful
    COMMAND ${CMAKE_COMMAND} -DTOOL=$<TARGET_FILE:numsim_matlaw>
        -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli
        -P ${CMAKE_CURRENT_SOURCE_DIR}/stateful_cli.cmake)

# Compile the actual CLI artifacts. The standalone kernels work without a
# Materials checkout. Exercise the graph adapter in the Materials gate too.
set(_stateful_dir ${CMAKE_CURRENT_BINARY_DIR}/stateful)
function(generate_rate_fixture name law)
    set(header kernel.h)
    if("material-graph" IN_LIST ARGN)
        set(header equations.h)
    endif()
    set(dir ${_stateful_dir}/${name})
    set(input ${CMAKE_CURRENT_SOURCE_DIR}/${law}.matlaw)
    add_custom_command(
        OUTPUT ${dir}/${header} ${dir}/point.h ${dir}/manifest.json ${dir}/alias.h
        COMMAND $<TARGET_FILE:numsim_matlaw> --stateful ${input}
            --out ${dir} --force ${ARGN}
        COMMAND ${CMAKE_COMMAND} -DDIR=${dir} -DNAME=${name}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/fixture_alias.cmake
        DEPENDS numsim_matlaw ${input} ${CMAKE_CURRENT_SOURCE_DIR}/fixture_alias.cmake
        VERBATIM)
endfunction()
generate_rate_fixture(be relaxation --tangent stress:strain)
generate_rate_fixture(slow slow --tangent stress:strain)
generate_rate_fixture(fe relaxation --scheme forward-euler --tangent stress:strain)
generate_rate_fixture(mixed mixed --equation r=forward-euler)
add_executable(stateful_check_driver kernel_driver.cpp
    ${_stateful_dir}/be/kernel.h ${_stateful_dir}/fe/kernel.h
    ${_stateful_dir}/mixed/kernel.h ${_stateful_dir}/slow/kernel.h)
target_include_directories(stateful_check_driver PRIVATE ${_stateful_dir})
target_link_libraries(stateful_check_driver PRIVATE
    numsim_codegen_warnings_light GTest::gtest GTest::gtest_main)
if(_ncg_matlaw_e2e)
    generate_rate_fixture(retry retry)
    generate_rate_fixture(coupled coupled)
    generate_rate_fixture(graph_be relaxation --target material-graph --tangent stress:strain)
    generate_rate_fixture(graph_fe relaxation --target material-graph --scheme forward-euler --tangent stress:strain)
    generate_rate_fixture(graph_extreme extreme --target material-graph --tangent good:strain)
    generate_rate_fixture(graph_retry retry --target material-graph --tangent stress:strain)
    generate_rate_fixture(graph_coupled coupled --target material-graph --tangent stress:strain)
    generate_rate_fixture(graph_mixed mixed --target material-graph --equation r=forward-euler --tangent response:strain)
    target_sources(stateful_check_driver PRIVATE point_driver.cpp graph_driver.cpp graph_equations_test.cpp
        ${_stateful_dir}/coupled/kernel.h
        ${_stateful_dir}/graph_be/point.h ${_stateful_dir}/graph_fe/point.h
        ${_stateful_dir}/graph_retry/point.h ${_stateful_dir}/graph_coupled/point.h
        ${_stateful_dir}/graph_mixed/point.h ${_stateful_dir}/graph_extreme/point.h
        ${_stateful_dir}/retry/point.h)
    target_include_directories(stateful_check_driver SYSTEM PRIVATE
        ${_ncg_materials_inc} ${_ncg_core_inc}
        ${eigen3_SOURCE_DIR} ${tmech_SOURCE_DIR}/include)
endif()
gtest_discover_tests(stateful_check_driver)

if(NUMSIM_PYTHON3)
    add_executable(inspection_probe inspection_probe.cpp)
    add_dependencies(inspection_probe stateful_check_driver)
    target_include_directories(inspection_probe PRIVATE ${_stateful_dir})
    target_link_libraries(inspection_probe PRIVATE numsim_codegen_warnings_light)
    add_test(NAME numsim_matlaw_inspection
        COMMAND ${NUMSIM_PYTHON3} -I ${CMAKE_CURRENT_SOURCE_DIR}/verify_inspection.py
            $<TARGET_FILE:numsim_matlaw> $<TARGET_FILE:inspection_probe>)
endif()
