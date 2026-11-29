# Configure-time sibling-drift warning for the Phase B e2e gate (issue #140).
# Requires GIT_EXECUTABLE (find_package(Git)).
# A function keeps the dir/pin/name association structural — no
# delimiter-packed strings that a pathological path could desync.
function(_ncg_warn_on_pin_drift _ncg_dir _ncg_pin _ncg_name)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} -C "${_ncg_dir}" rev-parse HEAD
        OUTPUT_VARIABLE _ncg_head
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET RESULT_VARIABLE _ncg_rc)
    if(NOT _ncg_rc EQUAL 0)
        return() # not a git checkout (tarball, etc.) — nothing to say
    endif()
    # A plain directory NESTED inside some other git repo (tarball unpacked
    # under a dotfiles/monorepo checkout) makes `rev-parse HEAD` report the
    # ENCLOSING repo's HEAD — a bogus "drift" naming the wrong SHA. Only
    # trust git when the checkout IS the repo root (worktrees and
    # submodules report their own root).
    execute_process(
        COMMAND ${GIT_EXECUTABLE} -C "${_ncg_dir}" rev-parse --show-toplevel
        OUTPUT_VARIABLE _ncg_top
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET RESULT_VARIABLE _ncg_rc)
    get_filename_component(_ncg_top "${_ncg_top}" REALPATH)
    get_filename_component(_ncg_real "${_ncg_dir}" REALPATH)
    if(NOT _ncg_rc EQUAL 0 OR NOT _ncg_top STREQUAL _ncg_real)
        return()
    endif()
    if(NOT _ncg_head STREQUAL "${_ncg_pin}")
        message(WARNING
            "Phase B e2e gate: local ${_ncg_name} checkout is at "
            "${_ncg_head}, NOT the CI pin ${_ncg_pin}. Local test "
            "results may diverge from CI (issue #140). Check out the "
            "pin, or configure with -DNUMSIM_MATERIALS_DIR= "
            "-DNUMSIM_CORE_DIR= pointing at nonexistent paths plus "
            "-DNUMSIM_CODEGEN_FETCH_MATERIALS=ON to test the pinned "
            "contract.")
        return()
    endif()
    # At the pin but DIRTY reproduces the same divergence silently.
    # --untracked-files=no: stray untracked clutter (scratch files,
    # non-ignored build dirs) doesn't change the headers the build
    # consumes — warning on it would just train people to ignore
    # the signal. Only tracked-content modifications count.
    execute_process(
        COMMAND ${GIT_EXECUTABLE} -C "${_ncg_dir}" status --porcelain
                --untracked-files=no
        OUTPUT_VARIABLE _ncg_dirty
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET RESULT_VARIABLE _ncg_rc)
    if(_ncg_rc EQUAL 0 AND NOT _ncg_dirty STREQUAL "")
        message(WARNING
            "Phase B e2e gate: local ${_ncg_name} checkout is at the "
            "CI pin but has uncommitted changes — local test results "
            "may still diverge from CI (issue #140).")
    endif()
endfunction()
