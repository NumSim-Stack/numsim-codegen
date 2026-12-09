# numsim_matlaw: a material law written as text -> generated material code.
add_executable(numsim_matlaw numsim_matlaw.cpp)
target_link_libraries(numsim_matlaw
    PRIVATE numsim::codegen_matlaw numsim_codegen_warnings)
target_compile_definitions(numsim_matlaw
    PRIVATE NUMSIM_CODEGEN_VERSION="${PROJECT_VERSION}")
