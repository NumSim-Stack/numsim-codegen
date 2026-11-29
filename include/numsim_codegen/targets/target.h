#ifndef NUMSIM_CODEGEN_TARGETS_TARGET_H
#define NUMSIM_CODEGEN_TARGETS_TARGET_H

#include <numsim_codegen/recipe.h>

#include <expected>
#include <stdexcept>
#include <string>
#include <vector>

namespace numsim::codegen {

// Multi-file output bundle: a target may emit one or more source files
// (e.g. MOOSE produces a .h + .C pair; standalone C++ produces a single
// inline header). Backends construct EmittedFile entries and the user
// writes them to disk in the target's conventional install layout.
struct EmittedFile {
  enum class Kind {
    Header,        // C++ header — typically lives in include/...
    Source,        // C++ source — typically lives in src/...
    Other,         // anything else (build snippet, CMake fragment, etc.)
  };

  std::string filename;        // basename, no directory
  std::string contents;        // full source text
  std::string install_subdir;  // suggested relative install directory,
                               // e.g. "include/materials" or "src/materials".
                               // Empty if the target has no convention.
  Kind kind = Kind::Other;
};

// Abstract backend interface. Each target framework (MOOSE, Abaqus UMAT,
// ANSYS USERMAT, ...) provides one concrete Target subclass. The recipe
// is target-agnostic; the Target interprets it.
class Target {
public:
  virtual ~Target() = default;

  // Generate the source files for this constitutive model in the target's
  // framework conventions.
  [[nodiscard]] virtual auto emit(ConstitutiveModel const &model) const
      -> std::vector<EmittedFile> = 0;

  // Capability query (#137): would emit() succeed on this recipe? On rejection
  // the error carries EXACTLY the message emit() throws (std::exception::what()),
  // one message, two transports, so a generic driver can skip-and-report
  // without catching exceptions.
  //
  // The default implementation is a DRY RUN: it calls emit() and discards the
  // result, translating a std::runtime_error into the unexpected value. The verdict
  // therefore agrees with emit() by construction, for every guard a target has
  // now or gains later (emit-time validation, name collisions, unbound leaves,
  // non-finite defaults, pass-level CAS failures included): there is no second
  // list of checks to keep in sync. emit() is const and pure (builds strings,
  // writes nothing), so the query has no side effects; its cost is one
  // emission. Only std::runtime_error (what every target throws for a
  // recipe it cannot emit) is translated: std::logic_error, std::bad_alloc and
  // non-std exceptions are defects, not recipe verdicts, and propagate.
  //
  // A target may override to reject cheaply before the full emission (the
  // shipped targets do for their up-front shape guards), but an override must
  // return the same message emit() throws and must end by delegating to
  // Target::can_emit so the dry run still decides.
  [[nodiscard]] virtual auto can_emit(ConstitutiveModel const &model) const
      -> std::expected<void, std::string> {
    try {
      [[maybe_unused]] auto const discarded = emit(model);
    } catch (std::runtime_error const &e) {
      return std::unexpected(std::string(e.what()));
    }
    return {};
  }

  // Human-readable name of the target framework — used in error messages
  // and diagnostics.
  [[nodiscard]] virtual auto target_name() const -> std::string = 0;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_TARGETS_TARGET_H
