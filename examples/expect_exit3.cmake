# Runs recipe_registry_gen on a target that rejects every shipped recipe and
# requires exit code 3 ("nothing could be emitted"). Invoked via cmake -P.
execute_process(COMMAND ${GEN} ${OUT} numsim_material
                RESULT_VARIABLE rc OUTPUT_QUIET ERROR_QUIET)
if(NOT rc EQUAL 3)
  message(FATAL_ERROR "expected exit code 3, got '${rc}'")
endif()
