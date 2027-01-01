#ifndef NUMSIM_CODEGEN_TOOLS_INSPECTION_DAG_H
#define NUMSIM_CODEGEN_TOOLS_INSPECTION_DAG_H

#include <numsim_codegen/physics_ir/material.h>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace numsim_matlaw {

// Serializes the real scalar operations supported by stateful inspection.
// Node indices are shared across roots, with operands preceding their users.
class inspection_dag {
public:
  void alias(numsim::codegen::physics_ir::scalar const &symbol,
             std::string name);
  [[nodiscard]] std::size_t
  add(numsim::codegen::physics_ir::scalar const &expr);
  [[nodiscard]] std::string json() const;

private:
  using scalar = numsim::codegen::physics_ir::scalar;

  std::size_t visit(scalar const &expr, std::size_t depth);
  std::size_t decode(scalar const &expr, std::size_t child_depth);
  std::size_t symbol(std::string const &name);
  std::size_t constant(double value);
  std::size_t operation(std::string_view op,
                        std::vector<std::size_t> const &args);
  std::size_t intern(std::string node);
  template <class Node>
  std::size_t nary(Node const &node, std::size_t depth, std::string_view op,
                   double identity);

  std::unordered_map<std::string, std::string> m_aliases;
  std::unordered_set<std::string> m_seen_symbols;
  // Keep the nodes alive while caching by pointer identity. The serialized
  // nodes also share equivalent operands built in separate CAS trees.
  std::unordered_map<std::shared_ptr<numsim::tenscas::scalar_expression const>,
                     std::size_t>
      m_visited;
  std::unordered_map<std::string, std::size_t> m_indices;
  std::vector<std::string> m_nodes;
};

} // namespace numsim_matlaw

#endif // NUMSIM_CODEGEN_TOOLS_INSPECTION_DAG_H
