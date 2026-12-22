// numsim_matlaw: turns a material-law document (.matlaw) into generated
// material code. See docs/matlaw.md.
//
// Exit codes: 0 ok, 1 usage (arguments, unreadable input, existing output
// without --force), 2 invalid law, 3 internal or generation error (also a run
// that hit its time or memory limit).

#include "detail.h"
#include "output.h"
#include "run_limits.h"
#include "stateful_engine.h"

#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/matlaw/matlaw.h>
#include <numsim_codegen/targets/target_factory.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <new>
#include <string_view>
#include <vector>

#ifndef NUMSIM_CODEGEN_VERSION
#define NUMSIM_CODEGEN_VERSION "unknown"
#endif

namespace fs = std::filesystem;
namespace matlaw = numsim::codegen::matlaw;
using matlaw::detail::json_string;
using numsim_matlaw::output_file;

namespace {

constexpr int exit_ok = 0;
constexpr int exit_usage = 1;
constexpr int exit_invalid_law = 2;
constexpr int exit_internal = 3;

constexpr std::array<std::string_view, 1> supported_targets{"numsim_material"};

// Generated headers go here, below --out; a law is included as
// "numsim_matlaw/matlaw_<Name>.h" with <out>/include on the include path.
constexpr std::string_view header_directory = "include/numsim_matlaw";

constexpr std::size_t default_max_output_bytes = 262144;
constexpr double default_time_limit = 60.0;
constexpr unsigned long default_memory_limit_mb = 2048;

constexpr char const *usage_text =
    "usage:\n"
    "  numsim_matlaw LAW.matlaw --out DIR [--target numsim_material] [--force]\n"
    "                [--max-output-bytes N] [common options]\n"
    "  numsim_matlaw LAW.matlaw --check [--max-output-bytes N] [common options]\n"
    "  numsim_matlaw LAW.matlaw --print-canonical [common options]\n"
    "  numsim_matlaw --describe\n"
    "  numsim_matlaw --stateful --describe\n"
    "  numsim_matlaw --stateful LAW.matlaw (--check | --inspect | --out DIR)\n"
    "                [--target material-point|material-graph] [--scheme METHOD]\n"
    "                [--equation STATE=METHOD]... [--tangent OUTPUT:INPUT]\n"
    "                [--max-output-bytes N] [--force] [common options]\n"
    "  numsim_matlaw --help | --version\n"
    "\n"
    "common options: [--diagnostics-json FILE] [--time-limit SECONDS]\n"
    "                [--memory-limit MEGABYTES]\n"
    "LAW.matlaw may be `-` for standard input. A limit of 0 is no limit;\n"
    "defaults: 262144 bytes for one generated file, 60 seconds, 2048 MB.\n"
    "exit codes: 0 ok, 1 usage, 2 invalid law, 3 internal or generation "
    "error\n";

struct options {
  std::string law_path;
  std::string target = "numsim_material";
  std::string out_dir;
  std::string diagnostics_json;
  std::size_t max_output_bytes = default_max_output_bytes;
  double time_limit = default_time_limit;
  unsigned long memory_limit_mb = default_memory_limit_mb;
  bool stateful = false;
  unsigned targets = 0;
  numsim_matlaw::stateful_options binding;
  bool has_law = false;
  bool has_out = false;
  bool force = false;
  bool check = false;
  bool describe = false;
  bool print_canonical = false;
  bool help = false;
  bool version = false;
};

int usage_error(std::string_view message) {
  std::cerr << "numsim_matlaw: " << message << "\n" << usage_text;
  return exit_usage;
}

// Returns an error message, or nullopt.
std::optional<std::string> parse_arguments(int argc, char **argv, options &o) {
  for (int i = 1; i < argc; ++i) {
    std::string_view const arg = argv[i];
    auto const value = [&](std::string &into) -> bool {
      if (i + 1 >= argc) return false;
      into = argv[++i];
      return true;
    };
    // A plain non-negative number in full.
    auto const number = [&](auto &into) -> bool {
      std::string text;
      if (!value(text) || text.empty() || text.front() == '-') return false;
      auto const r =
          std::from_chars(text.data(), text.data() + text.size(), into);
      return r.ec == std::errc{} && r.ptr == text.data() + text.size();
    };
    if (arg == "--help" || arg == "-h") {
      o.help = true;
    } else if (arg == "--version") {
      o.version = true;
    } else if (arg == "--describe") {
      o.describe = true;
    } else if (arg == "--check") {
      o.check = true;
    } else if (arg == "--print-canonical") {
      o.print_canonical = true;
    } else if (arg == "--force") {
      o.force = true;
    } else if (arg == "--stateful") {
      o.stateful = true;
    } else if (arg == "--inspect") {
      o.binding.inspect = true;
    } else if (arg == "--tangent") {
      if (!value(o.binding.tangents.emplace_back()))
        return "--tangent needs OUTPUT:INPUT";
    } else if (arg == "--scheme") {
      auto &opt = o.binding.scheme;
      if (opt || !value(opt.emplace()))
        return std::string(arg) + " needs exactly one value";
    } else if (arg == "--equation") {
      if (!value(o.binding.equations.emplace_back()))
        return "--equation needs STATE=METHOD";
    } else if (arg == "--target") {
      ++o.targets;
      if (!value(o.target)) return "--target needs a value";
    } else if (arg == "--out") {
      if (!value(o.out_dir)) return "--out needs a value";
      o.has_out = true;
    } else if (arg == "--diagnostics-json") {
      if (!value(o.diagnostics_json)) return "--diagnostics-json needs a value";
    } else if (arg == "--max-output-bytes") {
      if (!number(o.max_output_bytes))
        return "--max-output-bytes needs a number of bytes";
    } else if (arg == "--time-limit") {
      if (!number(o.time_limit) || !std::isfinite(o.time_limit) ||
          o.time_limit > 1e6)
        return "--time-limit needs a number of seconds";
    } else if (arg == "--memory-limit") {
      if (!number(o.memory_limit_mb) || o.memory_limit_mb > 1000000UL)
        return "--memory-limit needs a number of megabytes";
    } else if (arg.size() > 1 && arg.starts_with("-")) {
      return "unknown option '" + std::string(arg) + "'";
    } else if (o.has_law) {
      return "more than one law file";
    } else {
      o.law_path = arg;
      o.has_law = true;
    }
  }
  return std::nullopt;
}

std::string describe_json() {
  std::string out = "{\n";
  out += "  \"tool\": \"numsim_matlaw\",\n";
  out += "  \"version\": " + json_string(NUMSIM_CODEGEN_VERSION) + ",\n";
  out += "  \"format_versions\": [" + std::to_string(matlaw::format_version) +
         "],\n";
  out += "  \"file_extension\": \".matlaw\",\n";
  out += "  \"targets\": [";
  for (std::size_t i = 0; i < supported_targets.size(); ++i)
    out += (i ? ", " : "") + json_string(supported_targets[i]);
  out += "],\n";
  out += "  \"output\": {\"header\": \"" + std::string(header_directory) +
         "/matlaw_<name>.h\", \"class\": "
         "\"numsim::materials::generated::matlaw_<name>\", "
         "\"parameter_key\": \"p_<parameter>\"},\n";
  out += "  \"kinematics\": [\n";
  out += "    {\"name\": \"finite_strain\", \"input\": " +
         json_string(matlaw::deformation_gradient_symbol) +
         ", \"rank\": 2, \"dimension\": 3, \"material_input\": " +
         json_string(matlaw::input_name) + ", \"stress\": " +
         json_string(matlaw::stress_name) + ", \"tangent\": " +
         json_string(matlaw::tangent_name) + ", \"strain_energy\": \"strain_energy\", \"strain_energy_role\": \"strain_energy_density\", \"strain_energy_convention\": \"reference_volume\"}\n";
  out += "  ],\n";
  out += "  \"functions\": [";
  bool first = true;
  for (auto const name : matlaw::functions()) {
    out += (first ? "" : ", ") + json_string(name);
    first = false;
  }
  out += "],\n";
  using lim = matlaw::limits;
  out += "  \"limits\": {\"input_bytes\": " + std::to_string(lim::input_bytes) +
         ", \"parameters\": " + std::to_string(lim::parameters) +
         ", \"definitions\": " + std::to_string(lim::definitions) +
         ", \"name_length\": " + std::to_string(lim::name_length) +
         ", \"doc_length\": " + std::to_string(lim::doc_length) +
         ", \"expression_bytes\": " + std::to_string(lim::expression_bytes) +
         ", \"expression_tokens\": " + std::to_string(lim::expression_tokens) +
         ", \"document_tokens\": " + std::to_string(lim::document_tokens) +
         ", \"nesting\": " + std::to_string(lim::nesting) +
         ", \"expanded_nesting\": " + std::to_string(lim::expanded_nesting) +
         ", \"expanded_tokens\": " + std::to_string(lim::expanded_tokens) +
         ", \"derivative_cost\": " + std::to_string(lim::derivative_cost) +
         ", \"derived_nodes\": " + std::to_string(lim::derived_nodes) +
         "},\n";
  out += "  \"defaults\": {\"max_output_bytes\": " +
         std::to_string(default_max_output_bytes) + ", \"time_limit\": " +
         matlaw::format_number(default_time_limit) + ", \"memory_limit_mb\": " +
         (numsim_matlaw::memory_limit_supported()
              ? std::to_string(default_memory_limit_mb)
              : std::string("null")) +
         "},\n";
  out += "  \"exit_codes\": {\"0\": \"ok\", \"1\": \"usage\", \"2\": \"invalid "
         "law\", \"3\": \"internal or generation error\"}\n";
  out += "}\n";
  return out;
}

// Reads at most one byte more than the format allows, so that a document over
// the limit is reported by the reader and never held in full.
bool read_input(std::string const &path, std::string &text) {
  std::size_t const cap = matlaw::limits::input_bytes + 1;
  auto const slurp = [&](std::istream &is) {
    text.resize(cap);
    is.read(text.data(), static_cast<std::streamsize>(text.size()));
    text.resize(static_cast<std::size_t>(is.gcount()));
    return !is.bad();
  };
  if (path == "-") return slurp(std::cin);
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) return false;
  std::ifstream is(path, std::ios::binary);
  return is && slurp(is);
}

// Parameters and fixed names of the generated material, for a caller that
// wires or identifies it.
std::string law_json(matlaw::law const &law, std::string_view target) {
  std::string out = "{\n";
  out += "  \"format\": " + std::to_string(law.version) + ",\n";
  out += "  \"name\": " + json_string(law.name) + ",\n";
  out += "  \"class\": " + json_string(matlaw::model_name(law.name)) + ",\n";
  out += "  \"kinematics\": " + json_string(law.kinematics) + ",\n";
  out += "  \"target\": " + json_string(target) + ",\n";
  out += "  \"input\": " + json_string(matlaw::input_name) + ",\n";
  out += "  \"stress\": " + json_string(matlaw::stress_name) + ",\n";
  out += "  \"tangent\": " + json_string(matlaw::tangent_name) + ",\n";
  out += "  \"strain_energy\": \"strain_energy\",\n  \"strain_energy_role\": \"strain_energy_density\",\n  \"strain_energy_convention\": \"reference_volume\",\n";
  out += "  \"parameters\": [";
  bool first = true;
  for (auto const &p : law.parameters) {
    out += first ? "\n" : ",\n";
    first = false;
    out += "    {\"name\": " + json_string(p.name) + ", \"key\": " +
           json_string(matlaw::parameter_key(p.name)) +
           ", \"default\": " + matlaw::format_number(p.default_value) +
           ", \"min\": " + (p.min ? matlaw::format_number(*p.min) : "null") +
           ", \"max\": " + (p.max ? matlaw::format_number(*p.max) : "null") +
           ", \"doc\": " + json_string(p.doc) + "}";
  }
  out += first ? "]\n}\n" : "\n  ]\n}\n";
  return out;
}

// One run on one law: its diagnostics, and how it ends.
class session {
public:
  explicit session(options const &o) : m_o(o) {}

  // The watchdog to stop before the diagnostics file is written, so that the
  // two never write it at the same time.
  void watch(numsim_matlaw::watchdog *timer) { m_timer = timer; }

  void add(matlaw::diagnostic d) {
    std::cerr << matlaw::format_diagnostic(d) << "\n";
    if (d.level == matlaw::severity::warning) ++m_warnings;
    m_diagnostics.push_back(std::move(d));
  }
  void error(std::string_view code, std::string message) {
    add({matlaw::severity::error, std::string(code), m_o.law_path, 0, 0,
         std::move(message)});
  }
  [[nodiscard]] std::size_t warnings() const { return m_warnings; }

  // Writes the diagnostics file and gives the exit code.
  [[nodiscard]] int finish(int code) const {
    if (m_timer != nullptr) m_timer->disarm();
    if (m_o.diagnostics_json.empty()) return code;
    std::ofstream os(m_o.diagnostics_json, std::ios::binary | std::ios::trunc);
    os << matlaw::diagnostics_to_json(m_diagnostics);
    os.flush();
    if (os) return code;
    std::cerr << "numsim_matlaw: cannot write " << m_o.diagnostics_json << "\n";
    return exit_internal;
  }

private:
  options const &m_o;
  numsim_matlaw::watchdog *m_timer = nullptr;
  std::vector<matlaw::diagnostic> m_diagnostics;
  std::size_t m_warnings = 0;
};

// What the watchdog leaves behind when the time is up. Everything is prepared
// before the memory limit is set: the watchdog thread must not allocate.
struct expiry {
  std::string message; // for standard error, with its line break
  std::string json;    // the diagnostics file, empty without one
  std::string path;
};

expiry prepare_expiry(options const &o) {
  expiry e;
  std::string const message = "the time limit of " +
                              matlaw::format_number(o.time_limit) +
                              " seconds was reached; nothing was written";
  e.message = "numsim_matlaw: " + message + "\n";
  if (!o.diagnostics_json.empty()) {
    matlaw::diagnostic const d{matlaw::severity::error, "time-limit",
                               o.law_path, 0, 0, message};
    e.json = matlaw::diagnostics_to_json({&d, 1});
    e.path = o.diagnostics_json;
  }
  return e;
}

void report_expiry(void *context) {
  auto const &e = *static_cast<expiry const *>(context);
  numsim_matlaw::write_all(numsim_matlaw::standard_error, e.message);
  if (!e.path.empty()) (void)numsim_matlaw::replace_file(e.path, e.json);
}

// Codes of a failure that is not a mistake in the law.
bool is_internal(matlaw::diagnostic const &d) {
  return d.code == "generation-failed" || d.code == "internal-error";
}

// Stress, tangent and the generated files, in memory. Returns an exit code
// when something fails.
std::optional<int> generate(matlaw::law const &law, options const &o,
                            session &run, std::vector<output_file> &files) {
  auto built = matlaw::build_model(law, o.law_path);
  bool internal = false;
  // The reader gave the warnings that have a place in the law; those of the
  // derived stress and tangent have none.
  for (auto const &d : built.diagnostics) {
    if (d.level != matlaw::severity::error && d.line != 0) continue;
    internal = internal || is_internal(d);
    run.add(d);
  }
  if (!built.ok()) return internal ? exit_internal : exit_invalid_law;

  std::string const stem = matlaw::model_name(law.name);
  try {
    auto const target = numsim::codegen::make_target(o.target);
    for (auto &f : target->emit(*built.model)) {
      // Generated names derive from the validated law name only.
      if (!f.filename.starts_with(stem + ".") ||
          f.filename.find_first_of("/\\") != std::string::npos) {
        run.error("generation-failed",
                  "the target produced an unexpected file name");
        return exit_internal;
      }
      if (o.max_output_bytes != 0 && f.contents.size() > o.max_output_bytes) {
        run.error("law-too-costly",
                  "the generated " + f.filename + " would have " +
                      std::to_string(f.contents.size()) +
                      " bytes; the limit is " +
                      std::to_string(o.max_output_bytes) +
                      " (--max-output-bytes)");
        return exit_invalid_law;
      }
      bool const header =
          f.kind == numsim::codegen::EmittedFile::Kind::Header;
      files.push_back({header ? fs::path(header_directory) / f.filename
                              : fs::path(f.filename),
                       std::move(f.contents)});
    }
  } catch (std::bad_alloc const &) {
    throw;
  } catch (std::exception const &e) {
    run.error("generation-failed",
              std::string("generation failed: ") + e.what());
    return exit_internal;
  }
  files.push_back({fs::path(stem + ".law.json"), law_json(law, o.target)});
  return std::nullopt;
}

std::optional<int> publish(options const &o, session &run,
                           std::vector<output_file> const &files,
                           numsim_matlaw::watchdog *timer) {
  // From here on files appear; the time limit covers what came before.
  if (timer != nullptr)
    timer->disarm();
  auto const written = numsim_matlaw::write_outputs(o.out_dir, files, o.force);
  if (written.status == numsim_matlaw::write_status::exists) {
    if (o.stateful)
      run.error("output-exists", written.message);
    else
      std::cerr << "numsim_matlaw: " << written.message << "\n";
    return run.finish(exit_usage);
  }
  if (written.status == numsim_matlaw::write_status::failed) {
    run.error("output-failed", written.message);
    return run.finish(exit_internal);
  }

  return std::nullopt;
}

int write(matlaw::law const &law, options const &o, session &run,
          std::vector<output_file> const &files,
          numsim_matlaw::watchdog *timer) {
  if (auto failed = publish(o, run, files, timer)) return *failed;
  std::string const stem = matlaw::model_name(law.name);
  std::string report = "{\"ok\": true, \"law\": " + json_string(law.name) +
                       ", \"target\": " + json_string(o.target) +
                       ", \"class\": " + json_string(stem) + ", \"files\": [";
  for (std::size_t i = 0; i < files.size(); ++i)
    report += (i ? ", " : "") + json_string(files[i].relative.generic_string());
  report += "], \"warnings\": " + std::to_string(run.warnings()) + "}\n";
  int const code = run.finish(exit_ok);
  if (code == exit_ok) std::cout << report;
  return code;
}

// Diagnostics are written independently, even on timeout. Keep that file
// separate from both the input and the complete generated bundle.
bool diagnostics_conflict(options const &o) {
  if (o.diagnostics_json.empty())
    return false;
  auto const path = fs::absolute(o.diagnostics_json);
  if (fs::is_symlink(path))
    return true;
  auto const aliases = [&](fs::path const &other) {
    std::error_code ec;
    if (fs::equivalent(path, other, ec))
      return true;
    auto a = fs::weakly_canonical(path).generic_string();
    auto b = fs::weakly_canonical(fs::absolute(other)).generic_string();
    auto fold = [](char c) {
      return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
    };
    return std::ranges::equal(a, b, {}, fold, fold);
  };
  if (o.law_path != "-" && aliases(o.law_path))
    return true;
  if (o.has_out)
    for (auto file : {"kernel.h", "equations.h", "point.h", "manifest.json"})
      if (aliases(fs::path(o.out_dir) / file))
        return true;
  return false;
}

int run(int argc, char **argv) {
  options o;
  if (auto const error = parse_arguments(argc, argv, o))
    return usage_error(*error);
  if (o.help) {
    std::cout << usage_text;
    return exit_ok;
  }
  if (o.version) {
    std::cout << "numsim_matlaw " << NUMSIM_CODEGEN_VERSION << " (format "
              << matlaw::format_version << ")\n";
    return exit_ok;
  }
  bool const has_binding = o.binding.scheme || !o.binding.tangents.empty() ||
                           !o.binding.equations.empty();
  if (o.binding.inspect &&
      (!o.stateful || o.describe || o.has_out || o.check || o.print_canonical))
    return usage_error(
        "--inspect requires --stateful and a law as its only mode");
  if (!o.binding.inspect && o.binding.tangents.size() > 1)
    return usage_error("multiple tangents require --inspect");
  if (has_binding && !o.stateful)
    return usage_error("integration and tangent options require --stateful");
  if (o.stateful && o.targets > 1)
    return usage_error("multiple targets");
  if (o.stateful && !o.targets)
    o.target = "material-point";
  if (o.describe) {
    if (o.has_law || o.has_out || o.check || o.print_canonical)
      return usage_error("--describe takes no other argument");
    if (o.stateful && (has_binding || o.targets || o.force))
      return usage_error("--stateful --describe takes no binding options");
    std::cout << (o.stateful ? numsim_matlaw::stateful_capabilities()
                             : describe_json());
    return exit_ok;
  }
  if (!o.has_law) return usage_error("no law file given");
  int const modes = int(o.check) + int(o.print_canonical) + int(o.has_out) +
                    int(o.binding.inspect);
  if (modes == 0)
    return usage_error("one of --out, --check or --print-canonical is needed");
  if (modes > 1)
    return usage_error("--out, --check and --print-canonical exclude each "
                       "other");
  if (o.force && !o.has_out) return usage_error("--force needs --out");
  if (o.stateful && o.print_canonical)
    return usage_error("--stateful requires --check or --out");
  if (!o.stateful &&
      std::find(supported_targets.begin(), supported_targets.end(), o.target) ==
          supported_targets.end())
    return usage_error("unknown target '" + o.target + "'");
  if (o.has_out && o.out_dir.empty())
    return usage_error("--out is empty");

  if (o.stateful && diagnostics_conflict(o))
    return usage_error("use a separate, non-symlink diagnostics file");
  std::string text;
  if (!read_input(o.law_path, text))
    return usage_error("cannot read '" + o.law_path + "'");

  // The watchdog first: its thread needs memory of its own.
  expiry on_expiry = prepare_expiry(o);
  std::optional<numsim_matlaw::watchdog> timer;
  if (o.time_limit > 0.0)
    timer.emplace(o.time_limit, exit_internal, &report_expiry, &on_expiry);
  numsim_matlaw::memory_cap cap(o.memory_limit_mb);

  session run(o);
  run.watch(timer ? &*timer : nullptr);
  try {
    if (o.stateful) {
      auto artifact = numsim_matlaw::compile_stateful(text, o.law_path,
                                                      o.target, o.binding);
      for (auto &d : artifact.diagnostics)
        run.add(std::move(d));
      if (artifact.files.empty())
        return run.finish(exit_invalid_law);
      for (auto const &f : artifact.files) {
        if (o.max_output_bytes && f.contents.size() > o.max_output_bytes) {
          run.error("output-too-large",
                    f.relative.string() + " exceeds --max-output-bytes");
          return run.finish(exit_invalid_law);
        }
      }
      // Finish the diagnostics sink before publishing a successful bundle.
      // A publication failure can still replace it with an error report.
      if (auto code = run.finish(exit_ok); code != exit_ok)
        return code;
      if (o.has_out) {
        if (auto failed = publish(o, run, artifact.files, nullptr))
          return *failed;
      }
      std::cout << artifact.files.back().contents;
      return exit_ok;
    }
    auto const parsed = matlaw::parse_matlaw(text, o.law_path);
    for (auto const &d : parsed.diagnostics) run.add(d);
    if (!parsed.ok()) return run.finish(exit_invalid_law);

    auto const &law = *parsed.document;
    if (o.print_canonical) {
      int const code = run.finish(exit_ok);
      if (code == exit_ok) std::cout << matlaw::write_matlaw(law);
      return code;
    }
    // --check generates as well, and writes nothing.
    std::vector<output_file> files;
    if (auto const failed = generate(law, o, run, files))
      return run.finish(*failed);
    if (o.check) {
      int const code = run.finish(exit_ok);
      if (code == exit_ok)
        std::cout << "{\"ok\": true, \"law\": " << json_string(law.name)
                  << ", \"parameters\": " << law.parameters.size()
                  << ", \"definitions\": " << law.definitions.size()
                  << ", \"warnings\": " << run.warnings() << "}\n";
      return code;
    }
    return write(law, o, run, files, timer ? &*timer : nullptr);
  } catch (std::bad_alloc const &) {
    bool const capped = cap.applied();
    cap.lift(); // reporting needs memory as well
    run.error("memory-limit",
              capped ? "the run needs more memory than its limit of " +
                           std::to_string(o.memory_limit_mb) +
                           " MB (--memory-limit); nothing was written"
                     : "the run ran out of memory; nothing was written");
  } catch (std::exception const &e) {
    run.error("internal-error", std::string("unexpected failure: ") + e.what());
  }
  return run.finish(exit_internal);
}

} // namespace

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (std::exception const &e) {
    std::cerr << "numsim_matlaw: internal error: " << e.what() << "\n";
  } catch (...) {
    std::cerr << "numsim_matlaw: internal error\n";
  }
  return exit_internal;
}
