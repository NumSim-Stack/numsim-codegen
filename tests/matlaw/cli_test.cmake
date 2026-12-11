# Drives numsim_matlaw as a separate process and checks exit code, streams and
# files. Usage:
#   cmake -DTOOL=<numsim_matlaw> -DEXAMPLES=<examples/matlaw> -DWORK=<dir>
#         -DCASE=<name> -P cli_test.cmake
# Exit codes of the tool: 0 ok, 1 usage, 2 invalid law, 3 internal/generation.
cmake_minimum_required(VERSION 3.25)

foreach(_var TOOL EXAMPLES WORK CASE)
    if(NOT DEFINED ${_var})
        message(FATAL_ERROR "cli_test.cmake: -D${_var}= is required")
    endif()
endforeach()

set(dir "${WORK}/${CASE}")
file(REMOVE_RECURSE "${dir}")
file(MAKE_DIRECTORY "${dir}")
set(neo "${EXAMPLES}/neo_hooke.matlaw")

# run(<expected exit code> <arguments...>): sets `out` and `err`.
function(run expected)
    execute_process(COMMAND "${TOOL}" ${ARGN}
        WORKING_DIRECTORY "${dir}"
        RESULT_VARIABLE code OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(NOT code STREQUAL "${expected}")
        message(FATAL_ERROR "numsim_matlaw ${ARGN}: exit ${code}, expected "
            "${expected}\nstdout: ${stdout}\nstderr: ${stderr}")
    endif()
    set(out "${stdout}" PARENT_SCOPE)
    set(err "${stderr}" PARENT_SCOPE)
endfunction()

function(expect_match text regex)
    if(NOT "${text}" MATCHES "${regex}")
        message(FATAL_ERROR "expected a match of '${regex}' in:\n${text}")
    endif()
endfunction()

# expect_json(<json text> <expected value> <path...>): also proves it parses.
function(expect_json json expected)
    string(JSON value ERROR_VARIABLE error GET "${json}" ${ARGN})
    if(error)
        message(FATAL_ERROR "JSON ${ARGN}: ${error}\n${json}")
    endif()
    if(NOT value STREQUAL "${expected}")
        message(FATAL_ERROR "JSON ${ARGN}: '${value}', expected '${expected}'")
    endif()
endfunction()

# The files below a directory, sorted, hidden ones included.
function(files_below directory result)
    file(GLOB_RECURSE found LIST_DIRECTORIES true RELATIVE "${directory}"
        "${directory}/*" "${directory}/.*")
    list(SORT found)
    set(${result} "${found}" PARENT_SCOPE)
endfunction()

# A file with line feeds only: file(WRITE) writes CR LF on Windows.
function(write_lf file text)
    file(CONFIGURE OUTPUT "${file}" CONTENT "${text}" @ONLY NEWLINE_STYLE LF)
endfunction()

if(CASE STREQUAL "describe")
    run(0 --describe)
    expect_json("${out}" "numsim_matlaw" tool)
    expect_json("${out}" "1" format_versions 0)
    expect_json("${out}" "numsim_material" targets 0)
    expect_json("${out}" "finite_strain" kinematics 0 name)
    expect_json("${out}" "F" kinematics 0 input)
    expect_json("${out}" "abs" functions 0)
    expect_json("${out}" "262144" limits input_bytes)
    expect_json("${out}" "500" limits expression_tokens)
    expect_json("${out}" "5000" limits document_tokens)
    expect_json("${out}" "invalid law" exit_codes 2)
    run(0 --version)
    expect_match("${out}" "^numsim_matlaw [0-9.]+ \\(format 1\\)")
    run(0 --help)
    expect_match("${out}" "exit codes: 0 ok, 1 usage, 2 invalid law, 3")

elseif(CASE STREQUAL "check")
    run(0 "${neo}" --check --diagnostics-json diag.json)
    expect_json("${out}" "ON" ok)
    expect_json("${out}" "NeoHooke" law)
    expect_json("${out}" "2" parameters)
    expect_json("${out}" "1" warnings)
    expect_match("${err}" "neo_hooke.matlaw:15:29: warning: .*\\[unguarded-domain\\]")
    file(READ "${dir}/diag.json" diag)
    expect_json("${diag}" "ON" ok)
    expect_json("${diag}" "warning" diagnostics 0 severity)
    # --check writes nothing but the diagnostics asked for.
    files_below("${dir}" written)
    if(NOT written STREQUAL "diag.json")
        message(FATAL_ERROR "--check wrote: ${written}")
    endif()

    # A document of exactly the size limit is read, one byte more is not.
    set(law "matlaw 1\nname Big\nkinematics finite_strain\nenergy = tr(F)\n#")
    string(LENGTH "${law}" used)
    math(EXPR fill "262144 - ${used} - 1")
    string(REPEAT "x" ${fill} filler)
    write_lf("${dir}/limit.matlaw" "${law}${filler}\n")
    file(SIZE "${dir}/limit.matlaw" size)
    if(NOT size EQUAL 262144)
        message(FATAL_ERROR "limit.matlaw has ${size} bytes")
    endif()
    run(0 limit.matlaw --check)
    expect_json("${out}" "Big" law)
    write_lf("${dir}/over.matlaw" "${law}${filler}x\n")
    run(2 over.matlaw --check)
    expect_match("${err}" "^over.matlaw: error: .*262144 bytes.*\\[input-too-large\\]\n$")

    # What the derived stress computes at the defaults is a warning of its own;
    # those of the law are not repeated.
    write_lf("${dir}/derived.matlaw" "matlaw 1\nname Derived\nkinematics finite_strain\nparameter p = 0\nenergy = dot(F) + sqrt(p*dot(F))\n")
    run(0 derived.matlaw --check)
    expect_json("${out}" "2" warnings)
    expect_match("${err}" "derived.matlaw: warning: in the derived stress or tangent: with the default values")

elseif(CASE STREQUAL "invalid_law")
    file(WRITE "${dir}/bad.matlaw"
        "matlaw 1\nname Bad\nkinematics finite_strain\nenergy = mu*tr(F)\n")
    foreach(mode --check --print-canonical)
        run(2 bad.matlaw ${mode} --diagnostics-json diag.json)
        expect_match("${err}"
            "^bad.matlaw:4:10: error: 'mu' is neither F, a parameter nor a definition \\[undefined-name\\]\n$")
        if(NOT out STREQUAL "")
            message(FATAL_ERROR "stdout of a refused law: ${out}")
        endif()
        file(READ "${dir}/diag.json" diag)
        expect_json("${diag}" "OFF" ok)
        expect_json("${diag}" "error" diagnostics 0 severity)
        expect_json("${diag}" "undefined-name" diagnostics 0 code)
        expect_json("${diag}" "bad.matlaw" diagnostics 0 file)
        expect_json("${diag}" "4" diagnostics 0 line)
        expect_json("${diag}" "10" diagnostics 0 column)
    endforeach()
    # A malformed version line is refused with its line.
    file(WRITE "${dir}/version.matlaw" "# law\nmatlaw one\n")
    run(2 version.matlaw --check)
    expect_match("${err}" "^version.matlaw:2:8: error: .*\\[malformed-version\\]")
    # A constant that is not a number never reaches a generated stress.
    foreach(energy "pow(10, 400)*tr(F)" "(0/0)*tr(F)" "0*log(0)*tr(F)"
            "(1/0 - 1/0)*tr(F)" "tr(F)/0" "0/det(F - F) + tr(F)")
        file(WRITE "${dir}/constant.matlaw"
            "matlaw 1\nname Bad\nkinematics finite_strain\nenergy = ${energy}\n")
        run(2 constant.matlaw --check)
        expect_match("${err}"
            "^constant.matlaw:4:[0-9]+: error: .*\\[(division-by-zero|non-finite-constant)\\]\n$")
    endforeach()
    file(WRITE "${dir}/zero.matlaw"
        "matlaw 1\nname Bad\nkinematics finite_strain\nenergy = 0*tr(F)\n")
    run(2 zero.matlaw --check)
    expect_match("${err}" "\\[energy-independent-of-input\\]\n$")

elseif(CASE STREQUAL "usage")
    run(1)
    expect_match("${err}" "usage:")
    run(1 "${neo}")
    run(1 --check)
    run(1 "${neo}" --frobnicate)
    run(1 "${neo}" --check --print-canonical)
    run(1 "${neo}" "${neo}" --check)
    run(1 "${neo}" --check --target moose)
    expect_match("${err}" "unknown target 'moose'")
    run(1 "${neo}" --check --target ../x)
    run(1 --describe "${neo}")
    run(1 missing.matlaw --check)
    expect_match("${err}" "cannot read 'missing.matlaw'")
    run(1 "${dir}" --check)

elseif(CASE STREQUAL "generation_error")
    # The diagnostics file cannot be written.
    run(3 "${neo}" --check --diagnostics-json no/such/dir/diag.json)

    # A law that passes the checks and has no derivative: det(skew(F)) is zero
    # whatever F is. The failure is a diagnostic, found by --check.
    file(WRITE "${dir}/singular.matlaw"
        "matlaw 1\nname S\nkinematics finite_strain\nenergy = det(skew(F)) + tr(F)\n")
    run(3 singular.matlaw --check --diagnostics-json diag.json)
    expect_match("${err}" "\\[generation-failed\\]\n$")
    file(READ "${dir}/diag.json" diag)
    expect_json("${diag}" "OFF" ok)
    expect_json("${diag}" "generation-failed" diagnostics 0 code)

else()
    message(FATAL_ERROR "cli_test.cmake: unknown case '${CASE}'")
endif()
