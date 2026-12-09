// Types of the expressions of a material law, through the numsim-cas parser.
#include "typing.h"

#include <numsim_cas/parser/parse_error.h>
#include <numsim_cas/parser/parser.h>
#include <numsim_cas/tensor_to_scalar/visitors/tensor_to_scalar_substitution.h>

#include <algorithm>
#include <new>
#include <string>

namespace numsim::codegen::matlaw::detail {

namespace {

// The message of a numsim-cas error without its position and its internals.
std::string parser_message(std::string_view what) {
  auto const newline = what.find('\n');
  if (newline != std::string_view::npos) what = what.substr(0, newline);
  if (what.starts_with("parse error at ")) {
    auto const colon = what.find(": ", 15);
    if (colon != std::string_view::npos) what = what.substr(colon + 2);
  }
  if (what.find("::") != std::string_view::npos ||
      what.starts_with("parse error"))
    return "this is not an expression of format version 1";
  std::string message(what);
  if (message.starts_with("operator '*' is not defined"))
    message += " (a tensor product is written inner_product(A, [2], B, [1]); "
               "a tensor cannot be scaled by an expression of a tensor)";
  return message;
}

// Replaces leaves of a parsed expression in one pass. What is put in is not
// walked again, so a definition used twice stays one shared subexpression.
class replacement {
public:
  void add(scalar_h from, scalar_h to) {
    m_scalars.emplace_back(std::move(from), std::move(to));
  }
  void add(tensor_h from, tensor_h to) {
    m_tensors.emplace_back(std::move(from), std::move(to));
  }
  void add(t2s_h from, t2s_h to) {
    m_t2s.emplace_back(std::move(from), std::move(to));
  }

  [[nodiscard]] value apply(value const &in) {
    return std::visit([&](auto const &e) -> value { return apply(e); }, in);
  }
  [[nodiscard]] scalar_h apply(scalar_h const &e) { return m_scalar.apply(e); }
  [[nodiscard]] tensor_h apply(tensor_h const &e) { return m_tensor.apply(e); }
  [[nodiscard]] t2s_h apply(t2s_h const &e) { return m_t2s_visitor.apply(e); }

private:
  template <class Holder>
  static Holder const *
  find(std::vector<std::pair<Holder, Holder>> const &pairs, Holder const &e) {
    if (!e.is_valid()) return nullptr;
    for (auto const &[from, to] : pairs)
      if (e == from) return &to;
    return nullptr;
  }

  struct scalar_visitor final : cas::scalar_rebuild_visitor {
    explicit scalar_visitor(replacement &r) : owner(r) {}
    scalar_h apply(scalar_h const &e) override {
      if (auto const *to = find(owner.m_scalars, e)) return *to;
      return cas::scalar_rebuild_visitor::apply(e);
    }
    replacement &owner;
  };
  struct tensor_visitor final : cas::tensor_rebuild_visitor {
    explicit tensor_visitor(replacement &r) : owner(r) {}
    tensor_h apply(tensor_h const &e) override {
      if (auto const *to = find(owner.m_tensors, e)) return *to;
      return cas::tensor_rebuild_visitor::apply(e);
    }
    scalar_h apply_scalar(scalar_h const &e) override { return owner.apply(e); }
    t2s_h apply_t2s(t2s_h const &e) override { return owner.apply(e); }
    replacement &owner;
  };
  struct t2s_visitor final : cas::tensor_to_scalar_rebuild_visitor {
    explicit t2s_visitor(replacement &r) : owner(r) {}
    t2s_h apply(t2s_h const &e) override {
      if (auto const *to = find(owner.m_t2s, e)) return *to;
      return cas::tensor_to_scalar_rebuild_visitor::apply(e);
    }
    scalar_h apply_scalar(scalar_h const &e) override { return owner.apply(e); }
    tensor_h apply_tensor(tensor_h const &e) override { return owner.apply(e); }
    replacement &owner;
  };

  std::vector<std::pair<scalar_h, scalar_h>> m_scalars;
  std::vector<std::pair<tensor_h, tensor_h>> m_tensors;
  std::vector<std::pair<t2s_h, t2s_h>> m_t2s;
  scalar_visitor m_scalar{*this};
  tensor_visitor m_tensor{*this};
  t2s_visitor m_t2s_visitor{*this};
};

// `names` is sorted, and holds every name of the expression.
bound_name const &find(std::vector<bound_name> const &names,
                       std::string_view name) {
  return *std::lower_bound(
      names.begin(), names.end(), name,
      [](bound_name const &b, std::string_view n) { return b.name < n; });
}

// Stand-in of a symbol in the parser input. The parser sees none of the
// names of a law, and it has scalar and tensor leaves only: a name standing
// for a scalar function of a tensor is the trace of a stand-in tensor.
std::string stand_in(bound_name const &s) {
  std::string const id = std::to_string(s.id);
  if (std::holds_alternative<scalar_h>(*s.expr)) return "_s" + id;
  if (std::holds_alternative<tensor_h>(*s.expr)) return "_t" + id;
  return "tr(_q" + id + ")";
}

// The tokens [first, last) as parser input; `back` maps its bytes to the
// bytes of `text`.
std::string rewrite(std::string_view text, std::vector<token> const &tokens,
                    std::vector<bound_name> const &names, std::size_t first,
                    std::size_t last, std::vector<std::size_t> *back) {
  std::string source;
  if (first >= last) return source;
  std::size_t copied = tokens[first].begin;
  auto const copy_until = [&](std::size_t end) {
    for (; copied < end; ++copied) {
      source.push_back(text[copied]);
      if (back != nullptr) back->push_back(copied);
    }
  };
  auto const put = [&](token const &t, std::string const &spelled) {
    copy_until(t.begin);
    source += spelled;
    if (back != nullptr) back->insert(back->end(), spelled.size(), t.begin);
    copied = t.end;
  };
  for (std::size_t i = first; i < last; ++i) {
    auto const &t = tokens[i];
    auto const word = spelling(text, t);
    if (t.what == token::kind::number) {
      // The parser reads digits with an optional fraction only, and digits
      // alone as an integer of machine size.
      bool const integer = word.find_first_not_of("0123456789") ==
                           std::string_view::npos;
      if (integer && word.size() <= 9) continue;
      if (word.find_first_of("eE") == std::string_view::npos &&
          word.front() != '.' && !integer)
        continue;
      std::string plain = plain_number(number_value(text, t));
      if (plain.find('.') == std::string::npos && plain.size() > 9)
        plain += ".0";
      put(t, plain);
    } else if (t.what == token::kind::identifier &&
               !(i + 1 < tokens.size() && is_punct(text, tokens[i + 1], '('))) {
      put(t, stand_in(find(names, word)));
    }
  }
  copy_until(tokens[last - 1].end);
  return source;
}

} // namespace

// Runs the numsim-cas parser and replaces its leaves by what they stand for.
std::optional<lex_error>
type_expression(std::string_view text, std::vector<token> const &tokens,
                syntax_tree const &tree, std::vector<bound_name> const &names,
                value &out) {
  std::vector<std::size_t> back;
  std::size_t failed_at = 0;
  try {
    cas::parser::symbol_table table;
    replacement leaves;
    for (auto const &s : names) {
      std::string const id = std::to_string(s.id);
      if (auto const *scalar = std::get_if<scalar_h>(s.expr)) {
        leaves.add(table.get_or_declare_scalar("_s" + id), *scalar);
      } else if (auto const *tensor = std::get_if<tensor_h>(s.expr)) {
        leaves.add(
            table.get_or_declare_tensor("_t" + id, tensor_rank, tensor_dim),
            *tensor);
      } else {
        (void)table.get_or_declare_tensor("_q" + id, tensor_rank, tensor_dim);
        leaves.add(cas::parser::parse_t2s(stand_in(s), table),
                   std::get<t2s_h>(*s.expr));
      }
    }
    auto const part = [&](node const &n) -> value {
      failed_at = tokens[n.first].begin;
      return leaves.apply(std::visit(
          [](auto const &e) -> value { return e; },
          cas::parser::parse(
              rewrite(text, tokens, names, n.first, n.last, nullptr), table)));
    };
    // Functions of a tensor that the target cannot generate.
    for (auto const &n : tree.nodes) {
      if (n.what != node::kind::call || n.children.size() != 1) continue;
      auto const name = spelling(text, tokens[n.token]);
      auto const &argument = tree.nodes[n.children[0]];
      if ((name != "log" && name != "log10" && name != "exp" &&
           name != "sqrt") ||
          argument.constant)
        continue;
      if (std::holds_alternative<tensor_h>(part(argument)))
        return lex_error{tokens[n.token].begin, "unsupported-function",
                         std::string(name) +
                             " of a tensor is not part of format version 1; "
                             "its argument must be scalar-valued"};
    }
    failed_at = 0;
    std::string const source =
        rewrite(text, tokens, names, 0, tokens.size(), &back);
    out = leaves.apply(std::visit([](auto const &e) -> value { return e; },
                                  cas::parser::parse(source, table)));
    return std::nullopt;
  } catch (cas::parser::parse_error const &e) {
    std::size_t offset = failed_at;
    if (failed_at == 0 && e.has_position() && !back.empty())
      offset = e.position() < back.size() ? back[e.position()] : text.size();
    return lex_error{offset, "invalid-expression", parser_message(e.what())};
  } catch (std::bad_alloc const &) {
    throw; // not a mistake in the law
  } catch (std::exception const &e) {
    return lex_error{failed_at, "invalid-expression", parser_message(e.what())};
  }
}

} // namespace numsim::codegen::matlaw::detail
