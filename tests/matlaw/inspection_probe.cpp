#include <array>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>

#include "be/kernel.h"
#include "be/alias.h"
#include "fe/kernel.h"
#include "fe/alias.h"
#include "mixed/kernel.h"
#include "mixed/alias.h"

namespace {

template <class Evaluate, std::size_t States>
void probe(Evaluate evaluate, double strain, double dt,
           std::array<double, States> const &committed) {
  std::array<double, 1> output{};
  std::array<double, States> trial{};
  double tangent{};
  evaluate({strain}, committed, dt, output, trial, tangent);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
            << output[0] << ' ' << tangent;
  for (auto state : trial)
    std::cout << ' ' << state;
  std::cout << '\n';
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 5 && argc != 7)
    return 2;
  std::string_view const method = argv[1];
  double const strain = std::stod(argv[2]);
  double const dt = std::stod(argv[3]);
  double const q = std::stod(argv[4]);
  if (method == "be" && argc == 5)
    probe(be::evaluate, strain, dt, std::array{q});
  else if (method == "fe" && argc == 5)
    probe(fe::evaluate, strain, dt, std::array{q});
  else if (method == "mixed" && argc == 7)
    probe(mixed::evaluate, strain, dt,
          std::array{q, std::stod(argv[5]), std::stod(argv[6])});
  else
    return 2;
}
