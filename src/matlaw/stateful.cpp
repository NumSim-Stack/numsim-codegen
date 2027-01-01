#include "rate_expression.h"
#include "statement.h"
#include <numsim_codegen/matlaw/stateful.h>

#include <algorithm>
#include <new>
#include <set>

namespace numsim::codegen::matlaw {
namespace detail {
namespace {
using physics_ir::dimension;
using physics_ir::symbol_id;
using units = std::optional<dimension>;

// Fail at the first invalid statement. No partially bound recipe escapes.
struct invalid_statement {};

class stateful_reader {
  stateful_result result;
  sink out;
  std::string_view source;
  source_position at{1, 1}, law_at{};
  rate_symbols symbols;
  std::map<std::string, ConstitutiveModel::ScalarStateVariableHandle> states;
  std::set<std::string> rates;
  std::size_t tokens = 0;
  bool version = false;

  [[noreturn]] void error(std::string_view code, std::string message) {
    out.error(code, at, std::move(message));
    throw invalid_statement{};
  }

  void expect(cursor &c, char symbol) {
    c.skip_space();
    at = c.position();
    if (c.at_end() || c.peek() != symbol)
      error("malformed-statement", std::string("expected '") + symbol + "'");
    c.advance();
    c.skip_space();
  }

  void finish(cursor &c) {
    c.skip_space();
    at = c.position();
    if (!c.at_end())
      error("malformed-statement", "unexpected text after declaration");
  }

  std::string identifier(cursor &c) {
    c.skip_space();
    at = c.position();
    auto name = c.word();
    if (name.empty() || name.size() > limits::name_length ||
        !is_alpha(name.front()) || name.back() == '_' || name.contains("__") ||
        !SymbolValidationPass::is_valid_cxx_identifier(name))
      error("invalid-name", "expected a valid scalar law identifier");
    // Exclude macro-style names (ERANGE, M_PIf, SYS_read) while allowing
    // indexed scalar symbols such as E1. Eigen pulls in system headers.
    auto const prefix = std::string_view(name).substr(0, name.find('_'));
    bool const macro =
        prefix.find_first_of("abcdefghijklmnopqrstuvwxyz") ==
            std::string_view::npos &&
        !std::ranges::all_of(std::string_view(name).substr(1), is_digit);
    if (macro || name == "dt" || name == "old" || name == "rate" ||
        name.starts_with("material_ir_") || name.ends_with("_old") ||
        name.ends_with("_out") || name.ends_with("_residual") ||
        name.ends_with("_jacobian") || name == "std" || name == "Eigen" ||
        name == "math_errhandling" || name == "errno" || name == "stdin" ||
        name == "stdout" || name == "stderr" || name == "linux" ||
        name == "unix" || name == "assert")
      error("reserved-name", "reserved identifier " + name);
    c.skip_space();
    return name;
  }

  units read_units(cursor &c) {
    if (c.at_end() || c.peek() == '=')
      return {};
    at = c.position();
    if (c.word() != "unit")
      error("malformed-statement", "expected unit or '='");
    c.skip_space();
    at = c.position();
    auto const u = c.word();
    c.skip_space();
    if (u == "1")
      return physics_ir::dimensionless;
    if (u == "s")
      return dimension{0, 0, 1};
    if (u == "Hz")
      return dimension{0, 0, -1};
    if (u == "Pa")
      return physics_ir::pressure;
    error("unsupported-unit", "expected 1, s, Hz or Pa");
  }

  void statement_line(statement const &line) {
    cursor c(line);
    c.skip_space();
    at = c.position();
    auto const start = at;
    auto const kind = c.word();
    c.skip_space();
    if (!version) {
      if (kind != "matlaw" ||
          c.chunk() != std::to_string(stateful_format_version))
        error("unsupported-version", "expected matlaw 2");
      finish(c);
      version = true;
      return;
    }
    if (!result.instance) {
      if (kind != "name")
        error("missing-statement", "expected name after matlaw 2");
      auto name = identifier(c);
      finish(c);
      law_at = start;
      result.instance.emplace(
          name, ConstitutiveModel(name),
          std::map<std::string, physics_ir::input_direction>{}, name);
      return;
    }
    auto &binding = *result.instance;
    auto &model = binding.model;
    bool const rate = kind == "rate";
    bool const output = kind == "output";
    if (rate) {
      expect(c, '(');
    } else {
      if (!output && kind != "parameter" && kind != "input" && kind != "state")
        error("unsupported-statement",
              "expected a scalar declaration or a continuous rate");
      if (!output && (!rates.empty() || !model.outputs().empty()))
        error("statement-order",
              "declare inputs, parameters and states before equations");
      if (c.word() != "scalar")
        error("unsupported-type", "only scalar declarations are supported");
    }
    auto name = identifier(c);
    auto const name_at = at;
    symbol_id id{binding.id, kind, name};
    units unit;
    if (rate) {
      if (!states.contains(name))
        error("undefined-state", "no state named " + name);
      if (!rates.insert(name).second)
        error("duplicate-rate", "duplicate rate for " + name);
      expect(c, ')');
      unit = symbols.at(name).units;
      if (unit)
        --(*unit)[2]; // d(state)/dt
    } else {
      if (symbols.contains(name) || result.sources.contains(id))
        error("duplicate-name", "duplicate declaration of " + name);
      unit = read_units(c);
    }

    if (kind == "input") {
      finish(c);
      binding.inputs.emplace(name, physics_ir::input_direction{name});
      symbols.emplace(name, rate_value{model.add_scalar_input(name), unit, {}});
    } else {
      expect(c, '=');
      at = c.position();
      if (rate || output) {
        auto expr =
            rate_expression(std::string_view(line.text).substr(c.offset()), at,
                            symbols, tokens, out);
        if (!expr)
          throw invalid_statement{};
        if (unit && expr->units && unit != expr->units)
          error("incompatible-units",
                "expression has incompatible dimensions for " + name);
        if (rate)
          model.add_scalar_evolution_equation(states.at(name), expr->value);
        else
          model.add_output(name, expr->value);
      } else {
        double value{};
        if (!read_number(out, c, value))
          throw invalid_statement{};
        finish(c);
        at = name_at;
        if (kind == "parameter") {
          if (model.parameters().size() >= limits::parameters)
            error("too-many-parameters", "too many parameters");
          symbols.emplace(
              name, rate_value{model.add_parameter(name, value), unit, {}});
        } else {
          if (states.size() >= 32)
            error("too-many-states", "at most 32 scalar states");
          auto state = model.add_scalar_state_variable(
              name, tenscas::make_expression<tenscas::scalar_constant>(value));
          symbols.emplace(name,
                          rate_value{state.current, unit, state.previous});
          states.emplace(name, state);
        }
      }
    }
    result.sources.emplace(id,
                           source_span{start, c.position(line.text.size())});
    result.units.emplace(id, unit);
  }

  void read(std::string_view text) {
    if (text.size() > limits::input_bytes)
      error("input-too-large", "document exceeds the input limit");
    if (text.starts_with("\xEF\xBB\xBF"))
      text.remove_prefix(3);
    std::size_t number = 0;
    while (!text.empty()) {
      ++number;
      auto line = text.substr(0, text.find('\n'));
      text.remove_prefix(std::min(text.size(), line.size() + 1));
      line = line.substr(0, line.find('#'));
      while (!line.empty() && is_space(line.back()))
        line.remove_suffix(1);
      if (line.empty())
        continue;
      at = {number, 1};
      if (result.sources.size() >= limits::parameters + limits::definitions)
        error("too-many-statements", "too many declarations and equations");
      statement current{std::string(line), {}};
      for (std::size_t i = 0; i < line.size(); ++i) {
        at = {number, i + 1};
        if (line[i] != '\t' && (line[i] < ' ' || line[i] > '~'))
          error("invalid-character",
                "expected printable ASCII outside comments");
        current.where.push_back(at);
      }
      statement_line(current);
    }
    if (!result.instance || states.empty())
      error("missing-statement",
            "expected a named matlaw 2 law with scalar states");
    for (auto const &[name, state] : states)
      if (!rates.contains(name)) {
        at = result.sources.at({result.instance->id, "state", name}).begin;
        error("missing-rate", "missing rate for " + name);
      }
    result.instance->integration.source = source;
  }

public:
  explicit stateful_reader(std::string_view filename)
      : out(std::string(filename), result.diagnostics), source(filename) {}
  stateful_result run(std::string_view text, bool preflight_default) {
    try {
      read(text);
      if (preflight_default) {
        at = law_at;
        (void)physics_ir::resolve_integration(*result.instance)
            .emit_compute_function();
      }
      return std::move(result);
    } catch (invalid_statement const &) {
    } catch (std::bad_alloc const &) {
      throw;
    } catch (std::exception const &e) {
      out.error("invalid-binding", at, e.what());
    }
    return {std::nullopt, std::move(result.diagnostics), {}, {}};
  }
};
} // namespace
stateful_result read_stateful_source(std::string_view text,
                                     std::string_view filename) {
  return stateful_reader(filename).run(text, false);
}
} // namespace detail

stateful_result bind_stateful(std::string_view text,
                              std::string_view filename) {
  return detail::stateful_reader(filename).run(text, true);
}
} // namespace numsim::codegen::matlaw
