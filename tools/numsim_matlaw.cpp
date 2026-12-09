// numsim_matlaw: turns a material-law document (.matlaw) into generated
// material code. See docs/matlaw.md.
//
// Exit codes: 0 ok, 1 usage (arguments, unreadable input, existing output
// without --force), 2 invalid law, 3 internal or generation error.

#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/matlaw/matlaw.h>
#include <numsim_codegen/targets/target_factory.h>

#include <algorithm>
#include <array>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifndef NUMSIM_CODEGEN_VERSION
#define NUMSIM_CODEGEN_VERSION "unknown"
#endif

namespace fs = std::filesystem;
namespace matlaw = numsim::codegen::matlaw;

namespace {

constexpr int exit_ok = 0;
constexpr int exit_usage = 1;
constexpr int exit_invalid_law = 2;
constexpr int exit_internal = 3;

constexpr std::array<std::string_view, 1> supported_targets{"numsim_material"};

constexpr char const *usage_text =
    "usage:\n"
    "  numsim_matlaw LAW.matlaw --out DIR [--target numsim_material] [--force]\n"
    "                [--diagnostics-json FILE]\n"
    "  numsim_matlaw LAW.matlaw --check [--diagnostics-json FILE]\n"
    "  numsim_matlaw LAW.matlaw --print-canonical [--diagnostics-json FILE]\n"
    "  numsim_matlaw --describe\n"
    "  numsim_matlaw --help | --version\n"
    "\n"
    "LAW.matlaw may be `-` for standard input.\n"
    "exit codes: 0 ok, 1 usage, 2 invalid law, 3 internal or generation "
    "error\n";

struct options {
  std::string law_path;
  std::string target = "numsim_material";
  std::string out_dir;
  std::string diagnostics_json;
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
    } else if (arg == "--target") {
      if (!value(o.target)) return "--target needs a value";
    } else if (arg == "--out") {
      if (!value(o.out_dir)) return "--out needs a value";
      o.has_out = true;
    } else if (arg == "--diagnostics-json") {
      if (!value(o.diagnostics_json)) return "--diagnostics-json needs a value";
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
  out += "  \"version\": " + matlaw::json_string(NUMSIM_CODEGEN_VERSION) + ",\n";
  out += "  \"format_versions\": [" + std::to_string(matlaw::format_version) +
         "],\n";
  out += "  \"file_extension\": \".matlaw\",\n";
  out += "  \"targets\": [";
  for (std::size_t i = 0; i < supported_targets.size(); ++i)
    out += (i ? ", " : "") + matlaw::json_string(supported_targets[i]);
  out += "],\n";
  out += "  \"kinematics\": [\n";
  out += "    {\"name\": \"finite_strain\", \"input\": " +
         matlaw::json_string(matlaw::deformation_gradient_symbol) +
         ", \"rank\": 2, \"dimension\": 3, \"material_input\": " +
         matlaw::json_string(matlaw::input_name) + ", \"stress\": " +
         matlaw::json_string(matlaw::stress_name) + ", \"tangent\": " +
         matlaw::json_string(matlaw::tangent_name) + "}\n";
  out += "  ],\n";
  out += "  \"functions\": [";
  bool first = true;
  for (auto const name : matlaw::functions()) {
    out += (first ? "" : ", ") + matlaw::json_string(name);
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
         ", \"nesting\": " + std::to_string(lim::nesting) +
         ", \"expanded_nesting\": " + std::to_string(lim::expanded_nesting) +
         ", \"expanded_tokens\": " + std::to_string(lim::expanded_tokens) +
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
    is.read(text.data(), static_cast<std::streamsize>(cap));
    text.resize(static_cast<std::size_t>(is.gcount()));
    return !is.bad();
  };
  if (path == "-") return slurp(std::cin);
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) return false;
  std::ifstream is(path, std::ios::binary);
  return is && slurp(is);
}

bool write_file(fs::path const &path, std::string_view contents) {
  std::ofstream os(path, std::ios::binary | std::ios::trunc);
  if (!os) return false;
  os.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  os.flush();
  return static_cast<bool>(os);
}

// Parameters and fixed names of the generated material, for a caller that
// wires or identifies it.
std::string law_json(matlaw::law const &law, std::string_view target) {
  std::string out = "{\n";
  out += "  \"format\": " + std::to_string(law.version) + ",\n";
  out += "  \"name\": " + matlaw::json_string(law.name) + ",\n";
  out += "  \"kinematics\": " + matlaw::json_string(law.kinematics) + ",\n";
  out += "  \"target\": " + matlaw::json_string(target) + ",\n";
  out += "  \"input\": " + matlaw::json_string(matlaw::input_name) + ",\n";
  out += "  \"stress\": " + matlaw::json_string(matlaw::stress_name) + ",\n";
  out += "  \"tangent\": " + matlaw::json_string(matlaw::tangent_name) + ",\n";
  out += "  \"parameters\": [";
  bool first = true;
  for (auto const &p : law.parameters) {
    out += first ? "\n" : ",\n";
    first = false;
    out += "    {\"name\": " + matlaw::json_string(p.name) +
           ", \"default\": " + matlaw::format_number(p.default_value) +
           ", \"min\": " + (p.min ? matlaw::format_number(*p.min) : "null") +
           ", \"max\": " + (p.max ? matlaw::format_number(*p.max) : "null") +
           ", \"doc\": " + matlaw::json_string(p.doc) + "}";
  }
  out += first ? "]\n}\n" : "\n  ]\n}\n";
  return out;
}

// True when `path` (existing) lies in the existing directory `root`.
bool is_inside(fs::path const &root, fs::path const &path) {
  std::error_code ec;
  auto const r = fs::canonical(root, ec);
  if (ec) return false;
  auto const p = fs::canonical(path, ec);
  if (ec) return false;
  auto const m = std::mismatch(r.begin(), r.end(), p.begin(), p.end());
  return m.first == r.end();
}

struct output_file {
  fs::path relative;
  std::string contents;
};

int generate(matlaw::law const &law, options const &o, std::size_t warnings) {
  auto built = matlaw::build_model(law, o.law_path);
  if (!built.ok()) {
    for (auto const &d : built.diagnostics)
      if (d.level == matlaw::severity::error)
        std::cerr << matlaw::format_diagnostic(d) << "\n";
    return exit_internal;
  }

  std::vector<output_file> files;
  try {
    auto const target = numsim::codegen::make_target(o.target);
    for (auto &f : target->emit(*built.model)) {
      // Generated names derive from the validated law name only.
      if (!f.filename.starts_with(law.name) ||
          f.filename.find_first_of("/\\") != std::string::npos ||
          f.install_subdir.find("..") != std::string::npos ||
          fs::path(f.install_subdir).is_absolute()) {
        std::cerr << "numsim_matlaw: the target produced an unexpected file "
                     "name\n";
        return exit_internal;
      }
      // Backstop: this call is written with a floating-point exponent, which
      // tmech does not accept.
      if (f.contents.find("tmech::pow(") != std::string::npos) {
        std::cerr << "numsim_matlaw: the law needs the power of a tensor, "
                     "which the target cannot generate yet\n";
        return exit_internal;
      }
      files.push_back({fs::path(f.install_subdir) / f.filename,
                       std::move(f.contents)});
    }
  } catch (std::exception const &e) {
    std::cerr << "numsim_matlaw: generation failed: " << e.what() << "\n";
    return exit_internal;
  }
  files.push_back({fs::path(law.name + ".law.json"), law_json(law, o.target)});

  fs::path const root = o.out_dir;
  std::error_code ec;
  if (!o.force) {
    for (auto const &f : files) {
      if (fs::exists(fs::symlink_status(root / f.relative, ec))) {
        std::cerr << "numsim_matlaw: " << (root / f.relative).string()
                  << " exists; pass --force to replace it\n";
        return exit_usage;
      }
    }
  }
  fs::create_directories(root, ec);
  if (ec) {
    std::cerr << "numsim_matlaw: cannot create " << root.string() << ": "
              << ec.message() << "\n";
    return exit_internal;
  }
  for (auto const &f : files) {
    fs::path const path = root / f.relative;
    fs::create_directories(path.parent_path(), ec);
    // A symbolic link below --out must not lead the write elsewhere.
    if (ec || !is_inside(root, path.parent_path())) {
      std::cerr << "numsim_matlaw: cannot write below " << root.string()
                << ": " << path.string() << "\n";
      return exit_internal;
    }
    fs::remove(path, ec); // never write through an existing link
    if (!write_file(path, f.contents)) {
      std::cerr << "numsim_matlaw: cannot write " << path.string() << "\n";
      return exit_internal;
    }
  }

  std::string report = "{\"ok\": true, \"law\": " + matlaw::json_string(law.name) +
                       ", \"target\": " + matlaw::json_string(o.target) +
                       ", \"files\": [";
  for (std::size_t i = 0; i < files.size(); ++i)
    report += (i ? ", " : "") +
              matlaw::json_string(files[i].relative.generic_string());
  report += "], \"warnings\": " + std::to_string(warnings) + "}\n";
  std::cout << report;
  return exit_ok;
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
  if (o.describe) {
    if (o.has_law || o.has_out || o.check || o.print_canonical)
      return usage_error("--describe takes no other argument");
    std::cout << describe_json();
    return exit_ok;
  }
  if (!o.has_law) return usage_error("no law file given");
  int const modes = int(o.check) + int(o.print_canonical) + int(o.has_out);
  if (modes == 0)
    return usage_error("one of --out, --check or --print-canonical is needed");
  if (modes > 1)
    return usage_error("--out, --check and --print-canonical exclude each "
                       "other");
  if (o.force && !o.has_out) return usage_error("--force needs --out");
  if (std::find(supported_targets.begin(), supported_targets.end(), o.target) ==
      supported_targets.end())
    return usage_error("unknown target '" + o.target + "'");
  if (o.has_out && o.out_dir.empty()) return usage_error("--out is empty");

  std::string text;
  if (!read_input(o.law_path, text))
    return usage_error("cannot read '" + o.law_path + "'");

  auto const parsed = matlaw::parse_matlaw(text, o.law_path);
  std::size_t warnings = 0;
  for (auto const &d : parsed.diagnostics) {
    std::cerr << matlaw::format_diagnostic(d) << "\n";
    if (d.level == matlaw::severity::warning) ++warnings;
  }
  if (!o.diagnostics_json.empty() &&
      !write_file(o.diagnostics_json,
                  matlaw::diagnostics_to_json(parsed.diagnostics))) {
    std::cerr << "numsim_matlaw: cannot write " << o.diagnostics_json << "\n";
    return exit_internal;
  }
  if (!parsed.ok()) return exit_invalid_law;

  auto const &law = *parsed.document;
  if (o.check) {
    std::cout << "{\"ok\": true, \"law\": " << matlaw::json_string(law.name)
              << ", \"parameters\": " << law.parameters.size()
              << ", \"definitions\": " << law.definitions.size()
              << ", \"warnings\": " << warnings << "}\n";
    return exit_ok;
  }
  if (o.print_canonical) {
    std::cout << matlaw::write_matlaw(law);
    return exit_ok;
  }
  return generate(law, o, warnings);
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
