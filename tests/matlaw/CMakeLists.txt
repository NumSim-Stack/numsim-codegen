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
