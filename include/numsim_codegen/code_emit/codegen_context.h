#ifndef NUMSIM_CODEGEN_CONTEXT_H
#define NUMSIM_CODEGEN_CONTEXT_H

#include <numsim_tenscas/core/expression.h>
#include <numsim_tenscas/core/expression_holder.h>
#include <numsim_tenscas/scalar/scalar_expression.h>
#include <numsim_tenscas/tensor/tensor_expression.h>
#include <numsim_tenscas/tensor_to_scalar/tensor_to_scalar_expression.h>

#include <cassert>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace numsim::codegen {

// Shared state for the three per-domain code emitters. Tracks the CSE table
// (by value: structurally equal subtrees of different trees share one
// result), the list of generated statements in topological order, and the
// symbol table mapping declared inputs / parameters to their C++ names.
class CodeGenContext {
public:
  // A single generated assignment line. The codegen always uses `auto` for
  // the LHS — tmech expression templates produce types the user cannot
  // spell, so an explicit type field would be more brittle than helpful.
  struct Statement {
    std::string lhs; // e.g. "t5"
    std::string rhs; // e.g. "lam * t3"
    // Reads no symbol (input, parameter, state), so its value never changes.
    bool constant = false;
    std::size_t dim = 0; // tensor shape; rank 0 is a scalar
    std::size_t rank = 0;
  };

  // What an emitter produced for a subtree: its C++ expression, and whether
  // that reads no symbol.
  struct Emitted {
    std::string text;
    bool constant = false;
  };

  // Register a named external symbol (input, parameter, history variable).
  // The codegen will use this name verbatim when it encounters the symbol's
  // expression node, rather than allocating a temporary.
  void register_symbol_scalar(
      tenscas::expression_holder<tenscas::scalar_expression> const &expr,
      std::string const &name) {
    assert(expr.is_valid());
    m_named_symbols[&expr.get()] = name;
  }

  void register_symbol_tensor(
      tenscas::expression_holder<tenscas::tensor_expression> const &expr,
      std::string const &name) {
    assert(expr.is_valid());
    m_named_symbols[&expr.get()] = name;
  }

  // Reserve an identifier so fresh_name() will never produce it (issue #8):
  // a user symbol named `t0` would otherwise be REDECLARED by the first
  // generated temporary (`auto t0 = ...;`). Callers seed every declared
  // name (symbols, outputs + `<name>_out`) before emission. Reserving a
  // name never changes the numbering of non-colliding temporaries — the
  // counter only skips over reserved candidates.
  void reserve_name(std::string name) { m_reserved.insert(std::move(name)); }

  [[nodiscard]] auto find_named(void const *ptr) const -> std::string const * {
    if (auto it = m_named_symbols.find(ptr); it != m_named_symbols.end()) {
      return &it->second;
    }
    return nullptr;
  }

  // Value-keyed CSE: the C++ expression already emitted for a subtree equal to
  // `expr` (TensCAS hash + ==), whichever tree, output or pass it came from.
  template <typename ExprBase>
  [[nodiscard]] auto find_value(
      tenscas::expression_holder<ExprBase> const &expr) const -> Emitted const * {
    tenscas::expression const *node = &expr.get();
    if (auto it = m_value_table.find(node); it != m_value_table.end()) {
      return &it->second;
    }
    return nullptr;
  }

  // Record the emitted C++ expression for `expr`, and the constness and shape
  // of the statement that declares it. The table holds the node, so a later
  // lookup never compares against a destroyed tree.
  template <typename ExprBase>
  void remember_value(tenscas::expression_holder<ExprBase> const &expr,
                      std::string result, bool constant, std::size_t dim = 0,
                      std::size_t rank = 0) {
    assert(expr.is_valid());
    if (!m_statements.empty() && m_statements.back().lhs == result) {
      auto &s = m_statements.back();
      s.constant = constant;
      s.dim = dim;
      s.rank = rank;
    }
    m_value_table.try_emplace(
        std::shared_ptr<tenscas::expression const>(expr.data()),
        Emitted{std::move(result), constant});
  }

  // Count of symbol reads so far; an emitter compares it before and after a
  // subtree to tell whether the subtree is constant.
  void read_variable() { ++m_variable_reads; }
  [[nodiscard]] auto variable_reads() const -> std::size_t {
    return m_variable_reads;
  }

  // Allocate a fresh temporary name and emit an `auto tN = rhs;` statement.
  // Deduplication is the caller's: emitters look a subtree up by value first.
  auto emit_temporary(std::string rhs) -> std::string {
    auto name = fresh_name();
    m_statements.push_back({name, std::move(rhs)});
    return name;
  }

  // String-keyed shared temporary: dedupes by an arbitrary string key, so two
  // DIFFERENT nodes that need the same derived value share one statement. Used
  // for the shared spectral decomposition: the eigenvalue node (t2s domain) and
  // the eigenprojection node (tensor domain) over the same tensor argument are
  // distinct pointers, but must emit a single `spectral_decompose(A)` — they
  // key it by the argument's emitted name. Returns the existing temp on a hit.
  auto emit_shared(std::string const &key, std::string rhs) -> std::string {
    if (auto it = m_shared_table.find(key); it != m_shared_table.end()) {
      return it->second;
    }
    auto name = fresh_name();
    m_statements.push_back({name, std::move(rhs)});
    m_shared_table[key] = name;
    return name;
  }

  // Declare a reserved recipe symbol after the temporaries it depends on.
  void emit_local(std::string const &name, std::string rhs) {
    m_statements.push_back({name, std::move(rhs)});
  }

  // Render the accumulated statements as a sequence of `auto tN = ...;` lines.
  [[nodiscard]] auto
  render_statements(std::string const &indent = "  ") const -> std::string {
    std::ostringstream os;
    for (auto const &s : m_statements) {
      os << indent << "auto " << s.lhs << " = " << s.rhs << ";\n";
    }
    return os.str();
  }

  // Capture an expression that runs inside a conditional block. Existing
  // outer temporaries remain available, but new ones cannot escape the block.
  template <typename Emit>
  auto capture_expression(Emit &&emit) -> std::pair<std::string, std::string> {
    auto outer_values = m_value_table;
    auto outer_shared = m_shared_table;
    auto const first = m_statements.size();
    auto restore = [&] {
      m_statements.resize(first);
      m_value_table.swap(outer_values);
      m_shared_table.swap(outer_shared);
    };
    try {
      auto value = emit();
      std::ostringstream statements;
      for (std::size_t i = first; i < m_statements.size(); ++i) {
        auto const &s = m_statements[i];
        statements << "    auto " << s.lhs << " = " << s.rhs << ";\n";
      }
      auto code = std::move(statements).str();
      restore();
      return {std::move(code), std::move(value)};
    } catch (...) {
      restore();
      throw;
    }
  }

  [[nodiscard]] auto statements() const -> std::vector<Statement> const & {
    return m_statements;
  }

  void replace_statements(std::vector<Statement> statements) {
    m_statements = std::move(statements);
  }

  // Applies `f` to every remembered C++ expression, e.g. after statements
  // were moved elsewhere under another name.
  template <typename F> void rewrite_values(F &&f) {
    for (auto &entry : m_value_table) {
      entry.second.text = f(entry.second.text);
    }
  }

  [[nodiscard]] auto temporary_count() const -> std::size_t {
    return m_statements.size();
  }

  // Clear statements and CSE table for a new emission pass. The temporary
  // counter is intentionally NOT reset — that way, if two rendered outputs
  // ever end up in the same scope (e.g. concatenated into one function),
  // their names cannot collide. Reserved names are likewise preserved:
  // they describe the DECLARED identifiers of the surrounding function
  // (like the symbol registrations), which stay in scope across the
  // per-block reset() calls within one emission. Call full_reset() if you
  // genuinely want the counter zeroed and the reservations dropped.
  void reset() {
    m_statements.clear();
    m_value_table.clear();
    m_shared_table.clear();
    // m_counter, m_named_symbols and m_reserved deliberately preserved.
  }

  void full_reset() {
    reset();
    m_counter = 0;
    m_named_symbols.clear();
    m_reserved.clear();
  }

private:
  // Transparent hash/equality over cas nodes, so lookups take a raw pointer.
  struct ValueHash {
    using is_transparent = void;
    auto operator()(tenscas::expression const *e) const -> std::size_t {
      return e->hash_value();
    }
    auto operator()(std::shared_ptr<tenscas::expression const> const &e) const
        -> std::size_t {
      return e->hash_value();
    }
  };
  struct ValueEqual {
    using is_transparent = void;
    static auto ptr(tenscas::expression const *e) { return e; }
    static auto ptr(std::shared_ptr<tenscas::expression const> const &e) {
      return e.get();
    }
    auto operator()(auto const &a, auto const &b) const -> bool {
      return *ptr(a) == *ptr(b);
    }
  };

  auto fresh_name() -> std::string {
    for (;;) {
      auto name = "t" + std::to_string(m_counter++);
      if (!m_reserved.contains(name)) {
        return name;
      }
    }
  }

  std::vector<Statement> m_statements;
  std::unordered_map<std::shared_ptr<tenscas::expression const>, Emitted, ValueHash,
                     ValueEqual>
      m_value_table;
  std::size_t m_variable_reads = 0;
  std::unordered_map<std::string, std::string> m_shared_table;
  std::unordered_map<void const *, std::string> m_named_symbols;
  std::unordered_set<std::string> m_reserved;
  int m_counter = 0;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_CONTEXT_H
