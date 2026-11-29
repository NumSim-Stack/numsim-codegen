# Regression test for cmake/ncg_pin_drift.cmake (issue #140): builds real git
# checkouts under WORK_DIR and asserts which ones draw a drift warning.
# Run: cmake -DWORK_DIR=<scratch> -P check_pin_drift.cmake
find_package(Git REQUIRED)
include(${CMAKE_CURRENT_LIST_DIR}/ncg_pin_drift.cmake)

set(_root "${WORK_DIR}/pin_drift")
file(REMOVE_RECURSE "${_root}")
file(MAKE_DIRECTORY "${_root}")

# Fails through `_message`: `message` is overridden below to count warnings,
# so a plain message(FATAL_ERROR) here would be swallowed.
function(_git _dir)
    execute_process(COMMAND ${GIT_EXECUTABLE}
        -c user.email=t@example.com -c user.name=t -c commit.gpgsign=false
        -C "${_dir}" ${ARGN}
        RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _rc EQUAL 0)
        _message(FATAL_ERROR "check_pin_drift: git ${ARGN} failed: ${_err}")
    endif()
    set(_git_out "${_out}" PARENT_SCOPE)
endfunction()

# Count warnings instead of printing them.
set_property(GLOBAL PROPERTY NCG_WARNINGS 0)
macro(message _mode)
    if("${_mode}" STREQUAL "WARNING")
        get_property(_n GLOBAL PROPERTY NCG_WARNINGS)
        math(EXPR _n "${_n}+1")
        set_property(GLOBAL PROPERTY NCG_WARNINGS ${_n})
    endif()
endmacro()

function(_expect _name _dir _pin _want)
    set_property(GLOBAL PROPERTY NCG_WARNINGS 0)
    _ncg_warn_on_pin_drift("${_dir}" "${_pin}" "${_name}")
    get_property(_warnings GLOBAL PROPERTY NCG_WARNINGS)
    if(NOT _warnings EQUAL _want)
        _message(FATAL_ERROR
            "pin_drift ${_name}: expected ${_want} warning(s), got ${_warnings}")
    endif()
endfunction()

# Checkout at the pin, clean.
file(MAKE_DIRECTORY "${_root}/clean")
_git("${_root}/clean" init -q)
file(WRITE "${_root}/clean/f" "1\n")
_git("${_root}/clean" add f)
_git("${_root}/clean" commit -q -m c)
_git("${_root}/clean" rev-parse HEAD)
set(_pin "${_git_out}")
_expect(clean "${_root}/clean" "${_pin}" 0)

# Wrong pin -> drift warning.
_expect(drifted "${_root}/clean" "0000000000000000000000000000000000000000" 1)

# Untracked clutter only -> silent; tracked modification -> warning.
file(WRITE "${_root}/clean/untracked" "x\n")
_expect(untracked "${_root}/clean" "${_pin}" 0)
file(APPEND "${_root}/clean/f" "2\n")
_expect(dirty "${_root}/clean" "${_pin}" 1)
_git("${_root}/clean" checkout -q -- f)

# Linked worktree at the pin -> silent (its .git is a file).
_git("${_root}/clean" worktree add -q "${_root}/wtree" -b wt)
_expect(worktree "${_root}/wtree" "${_pin}" 0)

# Not a git checkout at all -> silent.
file(MAKE_DIRECTORY "${_root}/plain")
file(WRITE "${_root}/plain/f" "x\n")
_expect(plain "${_root}/plain" "${_pin}" 0)

# Plain directory NESTED in another git repo: must not report the enclosing
# repo's HEAD as the sibling's.
file(MAKE_DIRECTORY "${_root}/clean/vendor/sibling")
file(WRITE "${_root}/clean/vendor/sibling/f" "x\n")
_expect(nested "${_root}/clean/vendor/sibling" "0000000000000000000000000000000000000000" 0)

# Nonexistent path -> silent.
_expect(missing "${_root}/does-not-exist" "${_pin}" 0)
