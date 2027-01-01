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

# expect_json_null(<json text> <path...>): the value is a JSON null.
function(expect_json_null json)
    string(JSON type ERROR_VARIABLE error TYPE "${json}" ${ARGN})
    if(error OR NOT type STREQUAL "NULL")
        message(FATAL_ERROR "JSON ${ARGN}: type '${type}' ${error}, expected null")
    endif()
endfunction()

# The files below a directory, sorted, hidden ones included.
function(files_below directory result)
    file(GLOB_RECURSE found LIST_DIRECTORIES true RELATIVE "${directory}"
        "${directory}/*" "${directory}/.*")
    list(SORT found)
    set(${result} "${found}" PARENT_SCOPE)
endfunction()

function(expect_empty directory)
    files_below("${directory}" found)
    if(found)
        message(FATAL_ERROR "${directory} is not empty: ${found}")
    endif()
endfunction()

# A file with line feeds only: file(WRITE) writes CR LF on Windows.
function(write_lf file text)
    file(CONFIGURE OUTPUT "${file}" CONTENT "${text}" @ONLY NEWLINE_STYLE LF)
endfunction()

function(expect_same a b)
    file(SHA256 "${a}" ha)
    file(SHA256 "${b}" hb)
    if(NOT ha STREQUAL hb)
        message(FATAL_ERROR "${a} and ${b} differ")
    endif()
endfunction()

if(CASE STREQUAL "describe")
    run(0 --describe)
    expect_json("${out}" "numsim_matlaw" tool)
    expect_json("${out}" "1" format_versions 0)
    expect_json("${out}" "numsim_material" targets 0)
    expect_json("${out}" "include/numsim_matlaw/matlaw_<name>.h" output header)
    expect_json("${out}" "p_<parameter>" output parameter_key)
    expect_json("${out}" "finite_strain" kinematics 0 name)
    expect_json("${out}" "F" kinematics 0 input)
    expect_json("${out}" "strain_energy" kinematics 0 strain_energy)
    expect_json("${out}" "reference_volume" kinematics 0 strain_energy_convention)
    expect_json("${out}" "abs" functions 0)
    expect_json("${out}" "262144" limits input_bytes)
    expect_json("${out}" "500" limits expression_tokens)
    expect_json("${out}" "5000" limits document_tokens)
    expect_json("${out}" "50000" limits derivative_cost)
    expect_json("${out}" "100000" limits derived_nodes)
    expect_json("${out}" "262144" defaults max_output_bytes)
    expect_json("${out}" "60" defaults time_limit)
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
    foreach(mode --check --print-canonical "--out;gen")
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
    if(EXISTS "${dir}/gen")
        message(FATAL_ERROR "a refused law left output behind")
    endif()
    # A malformed version line is refused with its line.
    file(WRITE "${dir}/version.matlaw" "# law\nmatlaw one\n")
    run(2 version.matlaw --check)
    expect_match("${err}" "^version.matlaw:2:8: error: .*\\[malformed-version\\]")
    # A constant that is not a number never reaches a generated stress.
    foreach(energy "pow(10, 400)*tr(F)" "(0/0)*tr(F)" "0*log(0)*tr(F)"
            "(1/0 - 1/0)*tr(F)" "tr(F)/0" "0/det(F - F) + tr(F)")
        file(WRITE "${dir}/constant.matlaw"
            "matlaw 1\nname Bad\nkinematics finite_strain\nenergy = ${energy}\n")
        run(2 constant.matlaw --out gen)
        expect_match("${err}"
            "^constant.matlaw:4:[0-9]+: error: .*\\[(division-by-zero|non-finite-constant)\\]\n$")
    endforeach()
    file(WRITE "${dir}/zero.matlaw"
        "matlaw 1\nname Bad\nkinematics finite_strain\nenergy = 0*tr(F)\n")
    run(2 zero.matlaw --out gen)
    expect_match("${err}" "\\[energy-independent-of-input\\]\n$")
    if(EXISTS "${dir}/gen")
        message(FATAL_ERROR "a refused law left output behind")
    endif()

elseif(CASE STREQUAL "usage")
    run(1)
    expect_match("${err}" "usage:")
    run(1 "${neo}")
    run(1 --check)
    run(1 "${neo}" --frobnicate)
    run(1 "${neo}" --out)
    run(1 "${neo}" --out gen --check)
    run(1 "${neo}" --check --print-canonical)
    run(1 "${neo}" --check --force)
    run(1 "${neo}" "${neo}" --check)
    run(1 "${neo}" --out gen --target moose)
    expect_match("${err}" "unknown target 'moose'")
    run(1 "${neo}" --out gen --target ../x)
    run(1 --describe "${neo}")
    run(1 missing.matlaw --check)
    expect_match("${err}" "cannot read 'missing.matlaw'")
    run(1 "${dir}" --check)
    if(EXISTS "${dir}/gen")
        message(FATAL_ERROR "a usage error left output behind")
    endif()

elseif(CASE STREQUAL "generate")
    set(header include/numsim_matlaw/matlaw_NeoHooke.h)
    run(0 "${neo}" --target numsim_material --out a)
    expect_json("${out}" "ON" ok)
    expect_json("${out}" "NeoHooke" law)
    expect_json("${out}" "numsim_material" target)
    expect_json("${out}" "matlaw_NeoHooke" class)
    expect_json("${out}" "${header}" files 0)
    expect_json("${out}" "matlaw_NeoHooke.config.json" files 1)
    expect_json("${out}" "matlaw_NeoHooke.law.json" files 2)
    # Exactly these, and no temporary left.
    files_below("${dir}/a" written)
    if(NOT written STREQUAL "include;include/numsim_matlaw;${header};matlaw_NeoHooke.config.json;matlaw_NeoHooke.law.json")
        message(FATAL_ERROR "unexpected output files: ${written}")
    endif()
    file(READ "${dir}/a/matlaw_NeoHooke.config.json" config)
    expect_json("${config}" "matlaw_NeoHooke" materials 0 type)
    expect_json("${config}" "4" materials 0 p_mu)
    expect_json("${config}" "7.5" materials 0 p_lambda)
    file(READ "${dir}/a/matlaw_NeoHooke.law.json" law)
    expect_json("${law}" "1" format)
    expect_json("${law}" "NeoHooke" name)
    expect_json("${law}" "matlaw_NeoHooke" class)
    expect_json("${law}" "finite_strain" kinematics)
    expect_json("${law}" "numsim_material" target)
    expect_json("${law}" "deformation_gradient" input)
    expect_json("${law}" "stress" stress)
    expect_json("${law}" "tangent" tangent)
    expect_json("${law}" "strain_energy" strain_energy)
    expect_json("${law}" "strain_energy_density" strain_energy_role)
    expect_json("${law}" "reference_volume" strain_energy_convention)
    expect_json("${law}" "mu" parameters 0 name)
    expect_json("${law}" "p_mu" parameters 0 key)
    expect_json("${law}" "4" parameters 0 default)
    expect_json("${law}" "0" parameters 0 min)
    expect_json_null("${law}" parameters 0 max)
    expect_json_null("${law}" parameters 1 min)
    expect_json_null("${law}" parameters 1 max)
    expect_json("${law}" "shear modulus" parameters 0 doc)
    file(READ "${dir}/a/${header}" text)
    expect_match("${text}" "class matlaw_NeoHooke final")

    # Existing output is kept unless --force is given.
    file(WRITE "${dir}/a/matlaw_NeoHooke.config.json" "mine")
    run(1 "${neo}" --out a)
    expect_match("${err}" "matlaw_NeoHooke.h exists; pass --force")
    file(READ "${dir}/a/matlaw_NeoHooke.config.json" kept)
    if(NOT kept STREQUAL "mine")
        message(FATAL_ERROR "an existing file was replaced without --force")
    endif()
    run(0 "${neo}" --out a --force)

    # The same law gives the same bytes; the canonical form gives them too.
    run(0 "${neo}" --out b)
    run(0 "${neo}" --print-canonical)
    file(WRITE "${dir}/canonical.matlaw" "${out}")
    run(0 canonical.matlaw --print-canonical)
    file(WRITE "${dir}/canonical2.matlaw" "${out}")
    expect_same("${dir}/canonical.matlaw" "${dir}/canonical2.matlaw")
    run(0 canonical.matlaw --out c)
    foreach(f ${header} matlaw_NeoHooke.config.json matlaw_NeoHooke.law.json)
        expect_same("${dir}/a/${f}" "${dir}/b/${f}")
        expect_same("${dir}/a/${f}" "${dir}/c/${f}")
    endforeach()

    # Standard input.
    execute_process(COMMAND "${TOOL}" - --check INPUT_FILE "${neo}"
        RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
    if(NOT code EQUAL 0)
        message(FATAL_ERROR "reading standard input: exit ${code}\n${err}")
    endif()
    expect_json("${out}" "NeoHooke" law)

    # No name of a law reaches a file or the code as written: a law named
    # like a standard header, with a parameter named like a key of the
    # configuration.
    file(WRITE "${dir}/stdio.matlaw"
        "matlaw 1\nname stdio\nkinematics finite_strain\n"
        "parameter type = 2\nparameter name = 3\nparameter NULL = 4\n"
        "energy = type*name*NULL*dot(F)\n")
    run(0 stdio.matlaw --out names)
    files_below("${dir}/names" written)
    if(NOT written STREQUAL "include;include/numsim_matlaw;include/numsim_matlaw/matlaw_stdio.h;matlaw_stdio.config.json;matlaw_stdio.law.json")
        message(FATAL_ERROR "unexpected output files: ${written}")
    endif()
    file(READ "${dir}/names/matlaw_stdio.config.json" config)
    expect_json("${config}" "matlaw_stdio" materials 0 type)
    expect_json("${config}" "2" materials 0 p_type)
    expect_json("${config}" "3" materials 0 p_name)
    string(REGEX MATCHALL "\"type\"" keys "${config}")
    list(LENGTH keys count)
    if(NOT count EQUAL 1)
        message(FATAL_ERROR "the key \"type\" is given ${count} times:\n${config}")
    endif()

elseif(CASE STREQUAL "generation_error")
    # --out names a file: nothing can be written below it, and the failure
    # is in the diagnostics file.
    file(WRITE "${dir}/occupied" "not a directory")
    run(3 "${neo}" --out occupied --force --diagnostics-json diag.json)
    file(READ "${dir}/occupied" kept)
    if(NOT kept STREQUAL "not a directory")
        message(FATAL_ERROR "the file named by --out was touched")
    endif()
    file(READ "${dir}/diag.json" diag)
    expect_json("${diag}" "OFF" ok)
    expect_json("${diag}" "output-failed" diagnostics 1 code)
    expect_json("${diag}" "error" diagnostics 1 severity)
    # The diagnostics file cannot be written.
    run(3 "${neo}" --check --diagnostics-json no/such/dir/diag.json)

    # The determinant of the odd-dimensional skew tensor is identically zero.
    # TensCAS differentiates it without an inverse.
    file(WRITE "${dir}/singular.matlaw"
        "matlaw 1\nname S\nkinematics finite_strain\nenergy = det(skew(F)) + tr(F)\n")
    run(0 singular.matlaw --check)

    # A finite energy can still produce a non-finite folded derivative
    # coefficient. Both generation paths diagnose it before writing output.
    file(WRITE "${dir}/nonfinite.matlaw"
        "matlaw 1\nname S\nkinematics finite_strain\nenergy = 1e308*dot(F)\n")
    run(2 nonfinite.matlaw --check)
    expect_match("${err}" "\\[non-finite-constant\\]\n$")
    run(2 nonfinite.matlaw --out nonfinite --diagnostics-json diag.json)
    if(EXISTS "${dir}/nonfinite")
        message(FATAL_ERROR "a failed generation left files")
    endif()
    file(READ "${dir}/diag.json" diag)
    expect_json("${diag}" "OFF" ok)
    expect_json("${diag}" "non-finite-constant" diagnostics 0 code)

    # A file that differs from an output file only in case is never replaced.
    file(MAKE_DIRECTORY "${dir}/twin")
    file(WRITE "${dir}/twin/MATLAW_neohooke.LAW.json" "mine")
    run(1 "${neo}" --out twin --force)
    files_below("${dir}/twin" written)
    if(NOT written STREQUAL "MATLAW_neohooke.LAW.json")
        message(FATAL_ERROR "written beside a file of the same name: ${written}")
    endif()
    expect_match("${err}" "only in case")

    if(UNIX)
        # A link below --out must not lead the write elsewhere, and nothing
        # is created before that is known.
        file(MAKE_DIRECTORY "${dir}/elsewhere" "${dir}/gen")
        file(CREATE_LINK "${dir}/elsewhere" "${dir}/gen/include" SYMBOLIC)
        run(3 "${neo}" --out gen --force --diagnostics-json diag.json)
        expect_empty("${dir}/elsewhere")
        files_below("${dir}/gen" written)
        if(NOT written STREQUAL "include")
            message(FATAL_ERROR "a refused run left files: ${written}")
        endif()
        file(READ "${dir}/diag.json" diag)
        expect_json("${diag}" "output-failed" diagnostics 1 code)
        # The same one level down, with a link that leads nowhere.
        file(MAKE_DIRECTORY "${dir}/gen1/include")
        file(CREATE_LINK "${dir}/nowhere" "${dir}/gen1/include/numsim_matlaw" SYMBOLIC)
        run(3 "${neo}" --out gen1 --force)
        if(EXISTS "${dir}/nowhere")
            message(FATAL_ERROR "a dangling link was written through")
        endif()
        # An existing link in the place of a file is replaced, not written
        # through: with a target and without one.
        file(MAKE_DIRECTORY "${dir}/gen2")
        file(WRITE "${dir}/target.txt" "untouched")
        file(CREATE_LINK "${dir}/target.txt" "${dir}/gen2/matlaw_NeoHooke.law.json" SYMBOLIC)
        file(CREATE_LINK "${dir}/nowhere" "${dir}/gen2/matlaw_NeoHooke.config.json" SYMBOLIC)
        run(1 "${neo}" --out gen2)
        run(0 "${neo}" --out gen2 --force)
        file(READ "${dir}/target.txt" kept)
        if(NOT kept STREQUAL "untouched")
            message(FATAL_ERROR "written through a link to outside --out")
        endif()
        if(EXISTS "${dir}/nowhere" OR IS_SYMLINK "${dir}/gen2/matlaw_NeoHooke.config.json")
            message(FATAL_ERROR "a dangling link was written through")
        endif()
        # A link that leads nowhere is an existing file all the same.
        file(MAKE_DIRECTORY "${dir}/gen3")
        file(CREATE_LINK "${dir}/nowhere" "${dir}/gen3/matlaw_NeoHooke.config.json" SYMBOLIC)
        run(1 "${neo}" --out gen3)
        if(NOT IS_SYMLINK "${dir}/gen3/matlaw_NeoHooke.config.json")
            message(FATAL_ERROR "a link was replaced without --force")
        endif()
        # A directory that cannot be written to: the run fails and leaves
        # nothing, here or elsewhere. (A superuser can write anywhere.)
        execute_process(COMMAND id -u OUTPUT_VARIABLE uid
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(NOT uid STREQUAL "0")
            file(MAKE_DIRECTORY "${dir}/readonly/include")
            file(CHMOD "${dir}/readonly/include" PERMISSIONS OWNER_READ OWNER_EXECUTE)
            run(3 "${neo}" --out readonly --diagnostics-json diag.json)
            file(CHMOD "${dir}/readonly/include" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
            files_below("${dir}/readonly" written)
            if(NOT written STREQUAL "include")
                message(FATAL_ERROR "a failed run left files: ${written}")
            endif()
            file(READ "${dir}/diag.json" diag)
            expect_json("${diag}" "output-failed" diagnostics 1 code)
            # The header can be written, the files beside it cannot.
            file(MAKE_DIRECTORY "${dir}/half/include/numsim_matlaw")
            file(CHMOD "${dir}/half" PERMISSIONS OWNER_READ OWNER_EXECUTE)
            run(3 "${neo}" --out half)
            file(CHMOD "${dir}/half" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
            files_below("${dir}/half" written)
            if(NOT written STREQUAL "include;include/numsim_matlaw")
                message(FATAL_ERROR "a failed run left files: ${written}")
            endif()
        endif()
    endif()

elseif(CASE STREQUAL "limits")
    # A product of n factors that depend on F.
    function(product_law file factors)
        set(energy "(det(F)+1)")
        foreach(i RANGE 2 ${factors})
            string(APPEND energy "*(det(F)+${i})")
        endforeach()
        file(WRITE "${file}"
            "matlaw 1\nname Product\nkinematics finite_strain\nenergy = ${energy}\n")
    endfunction()

    # The estimate refuses a law whose tangent would be megabytes: at once,
    # and in every mode.
    product_law("${dir}/p50.matlaw" 50)
    foreach(mode --check "--out;gen")
        run(2 p50.matlaw ${mode} --diagnostics-json diag.json)
        expect_match("${err}" "^p50.matlaw:4:10: error: .*\\[law-too-costly\\]\n$")
        file(READ "${dir}/diag.json" diag)
        expect_json("${diag}" "law-too-costly" diagnostics 0 code)
    endforeach()
    # With 130 factors it is too long to be looked at.
    product_law("${dir}/p130.matlaw" 130)
    run(2 p130.matlaw --out gen)
    expect_match("${err}" "\\[expression-too-long\\]")
    file(WRITE "${dir}/chain.matlaw"
        "matlaw 1\nname Chain\nkinematics finite_strain\nlet a0 = tr(F)\n")
    foreach(i RANGE 1 10)
        math(EXPR before "${i} - 1")
        file(APPEND "${dir}/chain.matlaw" "let a${i} = exp(a${before})*a${before}\n")
    endforeach()
    file(APPEND "${dir}/chain.matlaw" "energy = a10\n")
    run(2 chain.matlaw --out gen)
    expect_match("${err}" "\\[law-too-costly\\]")
    if(EXISTS "${dir}/gen")
        message(FATAL_ERROR "a refused law left output behind")
    endif()

    # What the estimate lets through is held by the size of the output. The
    # limit is measured on what is generated, not assumed.
    product_law("${dir}/p12.matlaw" 12)
    run(0 p12.matlaw --out measure --max-output-bytes 0)
    file(SIZE "${dir}/measure/include/numsim_matlaw/matlaw_Product.h" size)
    math(EXPR below "${size} - 1")
    run(2 p12.matlaw --out gen --max-output-bytes ${below} --diagnostics-json diag.json)
    expect_match("${err}" "matlaw_Product.h would have ${size} bytes; the limit is ${below} .*\\[law-too-costly\\]")
    file(READ "${dir}/diag.json" diag)
    expect_json("${diag}" "OFF" ok)
    expect_json("${diag}" "law-too-costly" diagnostics 0 code)
    # --check generates as well and finds the same.
    run(2 p12.matlaw --check --max-output-bytes ${below})
    expect_match("${err}" "matlaw_Product.h would have ${size} bytes; the limit is ${below} .*\\[law-too-costly\\]")
    run(1 p12.matlaw --out gen --max-output-bytes many)
    run(1 p12.matlaw --out gen --max-output-bytes -1)
    run(1 p12.matlaw --out gen --time-limit -1)
    run(1 p12.matlaw --out gen --time-limit nan)
    run(1 p12.matlaw --out gen --time-limit inf)
    run(1 p12.matlaw --out gen --memory-limit x)
    if(EXISTS "${dir}/gen")
        message(FATAL_ERROR "a refused law left output behind")
    endif()
    # A limit equal to the size lets it pass; 0 lifts the limit.
    run(0 p12.matlaw --out exact --max-output-bytes ${size})
    run(0 p12.matlaw --out small)

    # Give the watchdog a budget well below the time even a fast runner takes
    # to parse and generate this admitted product. The output must stay absent.
    product_law("${dir}/p28.matlaw" 28)
    run(3 p28.matlaw --out late --max-output-bytes 0 --time-limit 0.0001
        --diagnostics-json diag.json)
    expect_match("${err}" "the time limit of (0[.]0001|1e-0?4) seconds was reached; nothing was written")
    if(EXISTS "${dir}/late")
        message(FATAL_ERROR "a run that was stopped left output behind")
    endif()
    file(READ "${dir}/diag.json" diag)
    expect_json("${diag}" "OFF" ok)
    expect_json("${diag}" "time-limit" diagnostics 0 code)
    run(3 p28.matlaw --check --time-limit 0.0001)

    # The memory limit, where the platform has one.
    run(0 --describe)
    string(JSON memory GET "${out}" defaults memory_limit_mb)
    if(memory)
        expect_json("${out}" "2048" defaults memory_limit_mb)
        run(3 p28.matlaw --out starved --max-output-bytes 0 --memory-limit 8
            --diagnostics-json diag.json)
        if(EXISTS "${dir}/starved")
            message(FATAL_ERROR "a run out of memory left output behind")
        endif()
        # Out of memory is not a mistake in the law, wherever it happens.
        file(READ "${dir}/diag.json" diag)
        expect_json("${diag}" "memory-limit" diagnostics 0 code)
        run(3 p28.matlaw --check --memory-limit 1 --diagnostics-json diag.json)
        expect_match("${err}" "\\[memory-limit\\]\n$")
        file(READ "${dir}/diag.json" diag)
        expect_json("${diag}" "memory-limit" diagnostics 0 code)
        # Wherever the memory runs out, it is reported as such: p28 needs some
        # 23 MB, so the small caps run out of memory and the largest does not.
        set(starved 0)
        foreach(megabytes RANGE 8 40 4)
            execute_process(COMMAND "${TOOL}" p28.matlaw --check
                --max-output-bytes 0 --memory-limit ${megabytes}
                WORKING_DIRECTORY "${dir}" RESULT_VARIABLE code
                OUTPUT_QUIET ERROR_VARIABLE stderr)
            if(code EQUAL 0)
                set(last_exit 0)
            elseif(stderr MATCHES "\\[memory-limit\\]\n$")
                math(EXPR starved "${starved} + 1")
                set(last_exit ${code})
            else()
                message(FATAL_ERROR "--memory-limit ${megabytes}: exit ${code}\n${stderr}")
            endif()
        endforeach()
        if(starved EQUAL 0 OR NOT last_exit EQUAL 0)
            message(FATAL_ERROR "memory caps of 8 to 40 MB: ${starved} ran out of memory, the last exit ${last_exit}")
        endif()
    endif()

elseif(CASE STREQUAL "concurrent")
    # Runs on one directory at the same time do not mix their files: without
    # --force one writes and the other finds its files, with --force the
    # files are all of one run.
    file(READ "${neo}" law)
    string(REGEX REPLACE "(parameter mu +=) 4 " "\\1 5 " other "${law}")
    if(other STREQUAL law)
        message(FATAL_ERROR "neo_hooke.matlaw no longer sets mu = 4")
    endif()
    file(WRITE "${dir}/other.matlaw" "${other}")
    if(NOT UNIX)
        # Windows has neither the lock nor held signals (docs/matlaw.md).
        return()
    endif()
    run(0 "${neo}" --out four)
    run(0 other.matlaw --out five)
    set(outputs include/numsim_matlaw/matlaw_NeoHooke.h
        matlaw_NeoHooke.config.json matlaw_NeoHooke.law.json)
    foreach(trial RANGE 1 30)
        math(EXPR odd "${trial} % 2")
        set(force)
        set(expected "0;1")
        if(odd)
            set(force --force)
            set(expected "0;0")
        endif()
        # Two processes side by side, not a pipeline: in a pipeline the first
        # can die of SIGPIPE when it writes after the second has ended.
        execute_process(
            COMMAND sh -c "\"$0\" \"$1\" --out \"$3\" $4 >/dev/null & a=$!; \"$0\" \"$2\" --out \"$3\" $4 >/dev/null & b=$!; wait $a; x=$?; wait $b; echo \"$x;$?\""
                "${TOOL}" "${neo}" other.matlaw race${trial} "${force}"
            WORKING_DIRECTORY "${dir}" OUTPUT_VARIABLE codes
            ERROR_VARIABLE stderr OUTPUT_STRIP_TRAILING_WHITESPACE)
        list(SORT codes)
        if(NOT codes STREQUAL expected)
            message(FATAL_ERROR "trial ${trial}: exit codes ${codes}\n${stderr}")
        endif()
        files_below("${dir}/race${trial}" written)
        if(NOT written STREQUAL "include;include/numsim_matlaw;${outputs}")
            message(FATAL_ERROR "trial ${trial}: ${written}")
        endif()
        file(SHA256 "${dir}/race${trial}/matlaw_NeoHooke.law.json" which)
        file(SHA256 "${dir}/four/matlaw_NeoHooke.law.json" four)
        set(reference five)
        if(which STREQUAL four)
            set(reference four)
        endif()
        foreach(f ${outputs})
            expect_same("${dir}/race${trial}/${f}" "${dir}/${reference}/${f}")
        endforeach()
    endforeach()

    # A directory that may be written but not read cannot be locked: the run
    # goes on without the lock. (Root reads everything, so nothing to see.)
    file(MAKE_DIRECTORY "${dir}/writeonly")
    execute_process(COMMAND chmod 0300 "${dir}/writeonly")
    execute_process(COMMAND "${TOOL}" "${neo}" --out writeonly
        WORKING_DIRECTORY "${dir}" RESULT_VARIABLE code
        OUTPUT_QUIET ERROR_VARIABLE stderr)
    execute_process(COMMAND chmod 0700 "${dir}/writeonly")
    if(NOT code EQUAL 0)
        message(FATAL_ERROR "a directory without read permission: exit ${code}\n${stderr}")
    endif()
    files_below("${dir}/writeonly" written)
    if(NOT written STREQUAL "include;include/numsim_matlaw;${outputs}")
        message(FATAL_ERROR "write-only directory: ${written}")
    endif()

    # The time limit stops counting when writing begins: a run that waits
    # for another one on the same directory is not ended by it.
    find_program(FLOCK flock)
    if(UNIX AND FLOCK)
        file(MAKE_DIRECTORY "${dir}/held" "${dir}/held2")
        execute_process(
            COMMAND "${FLOCK}" "${dir}/held" sleep 3
            COMMAND "${TOOL}" "${neo}" --out held --time-limit 1
            WORKING_DIRECTORY "${dir}" RESULTS_VARIABLE codes
            OUTPUT_QUIET ERROR_VARIABLE stderr)
        if(NOT codes STREQUAL "0;0")
            message(FATAL_ERROR "a run that waited for the lock: ${codes}\n${stderr}")
        endif()
        # A signal while the run waits for the lock ends it at once, with
        # nothing written.
        execute_process(
            COMMAND sh -c "\"$0\" \"$1\" sleep 3 & sleep 0.2; \"$2\" \"$3\" --out held2 & tool=$!; sleep 1; kill -TERM $tool; wait $tool; echo $?"
                "${FLOCK}" "${dir}/held2" "${TOOL}" "${neo}"
            WORKING_DIRECTORY "${dir}" OUTPUT_VARIABLE status
            ERROR_VARIABLE stderr)
        string(STRIP "${status}" status)
        files_below("${dir}/held2" written)
        if(NOT status EQUAL 143 OR written)
            message(FATAL_ERROR "a run ended by a signal while waiting: ${written} (${status})\n${stderr}")
        endif()
    endif()

else()
    message(FATAL_ERROR "cli_test.cmake: unknown case '${CASE}'")
endif()
