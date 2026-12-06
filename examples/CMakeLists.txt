add_executable(linear_elasticity linear_elasticity.cpp)
target_link_libraries(linear_elasticity PRIVATE numsim::codegen)

add_executable(moose_linear_elastic moose_linear_elastic.cpp)
target_link_libraries(moose_linear_elastic PRIVATE numsim::codegen)

add_executable(recipe_registry_gen recipe_registry_gen.cpp)
target_link_libraries(recipe_registry_gen PRIVATE numsim::codegen)

if(NUMSIM_CODEGEN_BUILD_TESTS)
    # issue #135: an out-of-scope recipe must be skipped, not abort the run.
    # numsim_material rejects every shipped recipe, so the run must reach the
    # LAST catalogue entry (J2PlasticityTrial), report the skips, and exit 3
    # (nothing emitted; ctest ignores the code when a regex is set, so the
    # exit-3 contract has its own WILL_FAIL-free check below). The standalone
    # target must still emit everything and exit 0.
    add_test(NAME recipe_registry_gen_skips_unsupported
        COMMAND recipe_registry_gen ${CMAKE_CURRENT_BINARY_DIR}/registry_nm numsim_material)
    set_tests_properties(recipe_registry_gen_skips_unsupported PROPERTIES
        PASS_REGULAR_EXPRESSION "J2PlasticityTrial -> NumSimMaterial SKIPPED \\(.*\n0 emitted, [0-9]+ skipped")
    add_test(NAME recipe_registry_gen_standalone_all
        COMMAND recipe_registry_gen ${CMAKE_CURRENT_BINARY_DIR}/registry_sa standalone)
    set_tests_properties(recipe_registry_gen_standalone_all PROPERTIES
        PASS_REGULAR_EXPRESSION "[1-9][0-9]* emitted, 0 skipped")
    add_test(NAME recipe_registry_gen_nothing_emitted_exits_3
        COMMAND ${CMAKE_COMMAND}
            -DGEN=$<TARGET_FILE:recipe_registry_gen>
            -DOUT=${CMAKE_CURRENT_BINARY_DIR}/registry_nm3
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_exit3.cmake)
endif()

add_executable(resin_curing resin_curing.cpp)
target_link_libraries(resin_curing PRIVATE numsim::codegen)

add_executable(elastic_tangent elastic_tangent.cpp)
target_link_libraries(elastic_tangent PRIVATE numsim::codegen)

add_executable(hencky_hyperelastic hencky_hyperelastic.cpp)
target_link_libraries(hencky_hyperelastic PRIVATE numsim::codegen)

add_executable(stvenant_kirchhoff stvenant_kirchhoff.cpp)
target_link_libraries(stvenant_kirchhoff PRIVATE numsim::codegen)

add_executable(first_piola_svk first_piola_svk.cpp)
target_link_libraries(first_piola_svk PRIVATE numsim::codegen)

add_executable(svk_from_energy svk_from_energy.cpp)
target_link_libraries(svk_from_energy PRIVATE numsim::codegen)

foreach(_ncg_example IN ITEMS
        linear_elasticity
        moose_linear_elastic
        recipe_registry_gen
        resin_curing
        elastic_tangent
        hencky_hyperelastic
        stvenant_kirchhoff
        first_piola_svk
        svk_from_energy)
    numsim_target_warnings(${_ncg_example})
    # Partial aggregate init of recipe types is intended (see cmake/warnings.cmake).
    target_compile_options(${_ncg_example} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wno-missing-field-initializers>)
endforeach()
