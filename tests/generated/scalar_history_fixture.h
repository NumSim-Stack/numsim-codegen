#ifndef NUMSIM_CODEGEN_TESTS_SCALAR_HISTORY_FIXTURE_H
#define NUMSIM_CODEGEN_TESTS_SCALAR_HISTORY_FIXTURE_H

#include <numsim_tenscas/scalar/scalar_operators.h>
#include <numsim_codegen/physics_ir/integration.h>

#include <algorithm>
#include <stdexcept>

namespace scalar_history_fixture {
inline auto rate_binding(std::string id, std::string scheme = {}) {
  using namespace numsim::tenscas;
  using namespace numsim::codegen;
  ConstitutiveModel model("ScalarHistoryCheck");
  auto u = model.add_scalar_input("load");
  auto x = model.add_scalar_state_variable(
      "x", make_expression<scalar_constant>(1.0));
  model.add_scalar_evolution_equation(x, u + x.current);
  auto const &symbols = model.scalar_symbol_map();
  auto const dt = std::ranges::find_if(symbols, [](auto const &symbol) {
    return symbol.first == state_time_step_name;
  });
  if (dt == symbols.end())
    throw std::logic_error("rate binding did not register dt");
  model.add_output("response", u + dt->second * x.current);
  return physics_ir::material_instance{std::move(id),
                                       std::move(model),
                                       {{"load", {"load"}}},
                                       "point",
                                       {},
                                       {.scheme = std::move(scheme)}};
}
} // namespace scalar_history_fixture

#endif
