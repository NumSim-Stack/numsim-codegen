# numsim_matlaw: a material law written as text -> generated material code.
find_package(Threads REQUIRED)
add_executable(numsim_matlaw numsim_matlaw.cpp output.cpp
    stateful_engine.cpp stateful_kernel.cpp point_adapter.cpp
    graph_adapter.cpp graph_equations.cpp
    inspection.cpp inspection_dag.cpp)
target_include_directories(numsim_matlaw
    PRIVATE ${PROJECT_SOURCE_DIR}/src/matlaw)
target_link_libraries(numsim_matlaw
    PRIVATE numsim::codegen_matlaw numsim_codegen_warnings Threads::Threads)
target_compile_definitions(numsim_matlaw
    PRIVATE NUMSIM_CODEGEN_VERSION="${PROJECT_VERSION}")
