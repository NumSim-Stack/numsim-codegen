# Tests of the material-law front-end (docs/matlaw.md).
add_executable(numsim_matlaw_tests
    MatlawDocumentTest.cpp
    MatlawReaderTest.cpp
    MatlawExpressionTest.cpp
    )
# The tests reach the layers below the public headers as well.
target_include_directories(numsim_matlaw_tests
    PRIVATE ${PROJECT_SOURCE_DIR}/src/matlaw)
target_link_libraries(numsim_matlaw_tests
    PRIVATE numsim::codegen_matlaw numsim_codegen_warnings
            GTest::gtest GTest::gtest_main)
gtest_discover_tests(numsim_matlaw_tests)

