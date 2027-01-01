#include "stateful_engine.h"

#include "detail.h"
#include "graph_adapter.h"
#include "graph_equations.h"
#include "inspection.h"
#include "point_adapter.h"
#include "stateful_kernel.h"
#include <numsim_codegen/matlaw/stateful.h>

#include <cstdint>
#include <format>
#include <stdexcept>

namespace numsim_matlaw {
namespace {
namespace ir = numsim::codegen::physics_ir;
namespace matlaw = numsim::codegen::matlaw;
using matlaw::detail::json_string;

// Non-cryptographic cache fingerprints. Include the emitted code in the
// kernel key to invalidate it even between unreleased compiler revisions.
std::string fingerprint(std::string_view text) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (char c : text) {
    hash ^= static_cast<unsigned char>(c);
    hash *= 1099511628211ULL;
  }
  return std::format("fnv1a64:{:016x}", hash);
}

std::string binding_fields(matlaw::stateful_result const &law,
                           ir::resolved_integration const &plan,
                           std::string const &source, std::string_view target,
                           std::string_view ns = {},
                           std::string_view key = {}) {
  auto const &model = law.instance->model;
  std::string out =
      R"({"ok":true,"schema_version":1,"format_version":2,"target":)" +
      json_string(target) + R"(,"compiler_version":)" +
      json_string(NUMSIM_CODEGEN_VERSION);
  if (target == "material-graph")
    out += R"(,"derivative_provider":"materials")";
  if (!ns.empty())
    out += R"(,"namespace":)" + json_string(ns);
  out += R"(,"law":)" + json_string(plan.instance) +
         R"(,"source_fingerprint":)" + json_string(source) +
         R"(,"plan_fingerprint":)" +
         json_string(fingerprint(plan.canonical_plan()));
  if (!key.empty())
    out += R"(,"kernel_key":)" + json_string(key);
  out += R"(,"scheme":)" + json_string(plan.scheme) +
         R"(,"equation_schemes":{)" +
         join(plan.equation_schemes,
              [](auto const &e) {
                return json_string(e.first) + ":" + json_string(e.second);
              }) +
         "}";
  out +=
      R"(,"requires_dt":true,"inputs":[)" +
      join(model.inputs(), [](auto const &s) { return json_string(s.name); }) +
      R"(],"parameters":[)" +
      join(model.parameters(),
           [&](auto const &p) {
             if (p.is_time_step)
               return std::string{};
             return R"({"name":)" + json_string(p.name) + R"(,"value":)" +
                    matlaw::format_number(plan.parameters.at(p.name)) + "}";
           }) +
      R"(],"outputs":[)" +
      join(model.outputs(), [](auto const &o) { return json_string(o.name); }) +
      R"(],"states":[)" +
      join(model.state_variables(),
           [&](numsim::codegen::StateVariable const &s) {
             auto const &initial = std::get<ir::scalar>(s.initial_value)
                                       .get<numsim::tenscas::scalar_constant>()
                                       .value();
             return R"({"name":)" + json_string(s.name) + R"(,"initial":)" +
                    matlaw::format_number(std::get<double>(initial.raw())) +
                    R"(,"committed":)" +
                    json_string(model.symbols()[s.old_symbol_idx].name) + "}";
           }) +
      "]";
  out += R"(,"equations":[)" +
         join(model.state_variables(),
              [&](numsim::codegen::StateVariable const &s) {
                ir::symbol_id const id{plan.instance, "rate", s.name};
                auto const &span = law.sources.at(id);
                return R"({"id":)" +
                       json_string(plan.instance + ".rate." + s.name) +
                       R"(,"state":)" + json_string(s.name) + R"(,"scheme":)" +
                       json_string(plan.equation_schemes.at(s.name)) +
                       std::format(
                           R"(,"line":{},"column":{},"end_column":{}}})",
                           span.begin.line, span.begin.column, span.end.column);
              }) +
         "]";
  return out;
}

std::string manifest(matlaw::stateful_result const &law,
                     ir::resolved_integration const &plan,
                     std::string const &source, std::string const &key,
                     std::string const &ns, std::string const &target,
                     std::optional<ir::derivative_request> const &tangent) {
  auto out = binding_fields(law, plan, source, target, ns, key);
  out += R"(,"tangent":)";
  if (tangent)
    out += R"({"kind":"effective","output":)" + json_string(tangent->output) +
           R"(,"input":)" + json_string(tangent->direction) + "}";
  else
    out += "null";
  if (target == "material-graph")
    out += R"(,"files":["equations.h","point.h","manifest.json"]})";
  else
    out += R"(,"files":["kernel.h","point.h","manifest.json"]})";
  return out + "\n";
}

auto split(std::string const &arg, char separator) {
  auto const i = arg.find(separator);
  if (!i || i == std::string::npos || i + 1 == arg.size() ||
      arg.find(separator, i + 1) != std::string::npos)
    throw std::invalid_argument("invalid selection " + arg);
  return std::pair{arg.substr(0, i), arg.substr(i + 1)};
}
} // namespace

std::string stateful_capabilities() {
  return R"({"schema_version":1,"format_version":2,"compiler_version":)" +
         json_string(NUMSIM_CODEGEN_VERSION) +
         R"(,"targets":["material-point","material-graph"],"schemes":["backward-euler","forward-euler"],"default_scheme":"backward-euler","equation_schemes":true,"derivatives":["effective"],"max_tangents":1,"inspection":{"schema_version":1,"max_tangents":32},"scalar_only":true,"max_states":32,"max_input_bytes":)" +
         std::to_string(matlaw::limits::input_bytes) + "}\n";
}

stateful_artifact compile_stateful(std::string_view text,
                                   std::string const &file,
                                   std::string const &target,
                                   stateful_options const &options) {
  auto law = matlaw::detail::read_stateful_source(text, file);
  if (!law.ok())
    return {std::move(law.diagnostics), {}};
  auto &instance = *law.instance;
  std::string code = "unsupported-target";
  try {
    bool const graph = target == "material-graph";
    if (!graph && target != "material-point")
      throw std::invalid_argument(
          "stateful laws require --target material-point or material-graph");
    code = "invalid-integration";
    auto &integration = instance.integration;
    if (options.scheme) {
      if (options.scheme->empty())
        throw std::invalid_argument("empty integration scheme");
      integration.scheme = *options.scheme;
    }
    for (auto const &selection : options.equations) {
      auto [name, method] = split(selection, '=');
      if (!integration.equation_schemes.emplace(name, method).second)
        throw std::invalid_argument("duplicate selection for " + name);
    }
    auto plan = ir::resolve_integration(instance);
    auto const source = fingerprint(text);
    code = "unsupported-derivative";
    std::vector<ir::derivative_request> requests;
    if (options.tangents.size() > (options.inspect ? 32u : 1u))
      throw std::invalid_argument("too many tangent requests");
    for (auto const &selection : options.tangents) {
      auto [output, input] = split(selection, ':');
      if (!law.units.contains({instance.id, "output", output}) ||
          !law.units.contains({instance.id, "input", input}))
        throw std::invalid_argument("unknown output or input in " + selection);
      requests.emplace_back(instance.id, output, input,
                            ir::derivative_kind::effective);
    }
    if (options.inspect) {
      code = "inspection-failed";
      auto json = binding_fields(law, plan, source, target) +
                  inspection_fields(law, plan, requests) + "}\n";
      return {{}, {{"inspection.json", std::move(json)}}};
    }
    std::optional<ir::derivative_request> tangent;
    if (!requests.empty())
      tangent = requests.front();
    else
      code = "invalid-integration";
    auto const identity = plan.kernel_key(
        source, target + "/v1/" NUMSIM_CODEGEN_VERSION "/" +
                    (tangent ? options.tangents.front() : std::string{}));
    auto const ns = "matlaw_generated_" + fingerprint(identity).substr(8);
    std::string kernel, adapter;
    if (graph) {
      auto const rates = plan.inspect_rates();
      kernel = graph_equations(instance, plan, rates, ns);
      code = "unsupported-target";
      adapter = graph_adapter(instance, rates, ns);
    } else {
      kernel = stateful_kernel(instance, plan, tangent, ns);
      code = "unsupported-target";
      adapter = point_adapter(instance, tangent, ns);
    }
    auto key =
        fingerprint(identity + fingerprint(kernel) + fingerprint(adapter));
    auto metadata = manifest(law, plan, source, key, ns, target, tangent);
    return {{},
            {{graph ? "equations.h" : "kernel.h", std::move(kernel)},
             {"point.h", std::move(adapter)},
             {"manifest.json", std::move(metadata)}}};
  } catch (std::bad_alloc const &) {
    throw;
  } catch (std::exception const &e) {
    return {{{matlaw::severity::error, code, file, 0, 0, e.what()}}, {}};
  }
}
} // namespace numsim_matlaw
