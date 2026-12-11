#ifndef NUMSIM_CODEGEN_CONSTANT_POOL_H
#define NUMSIM_CODEGEN_CONSTANT_POOL_H

#include <numsim_codegen/code_emit/codegen_context.h>

#include <cctype>
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace numsim::codegen {

// Values that read no symbol, taken out of the statements of generated
// callbacks so a target can compute each once (e.g. as a member of the
// generated class). Equal values from several callbacks share one entry.
class ConstantPool {
public:
  struct Member {
    std::string name; // e.g. "m_c0"
    std::string rhs;  // reads only literals and earlier members
    std::size_t dim = 0;
    std::size_t rank = 0; // 0: scalar
  };

  // `taken`: member base names (without "m_") the generated class uses already.
  explicit ConstantPool(std::set<std::string> taken)
      : m_taken(std::move(taken)) {}

  // Moves the constant statements of `ctx` into the pool and renames their
  // uses in the statements left behind. Returns the renames, for the caller's
  // own strings that read the statements (see rename()).
  auto hoist(CodeGenContext &ctx) -> std::map<std::string, std::string> {
    std::map<std::string, std::string> renames;
    std::set<std::string> kept_names;
    std::vector<CodeGenContext::Statement> kept;
    for (auto statement : ctx.statements()) {
      statement.rhs = rename(statement.rhs, renames);
      if (!statement.constant || reads_any(statement.rhs, kept_names)) {
        kept_names.insert(statement.lhs);
        kept.push_back(std::move(statement));
        continue;
      }
      auto key = std::tuple{statement.dim, statement.rank, statement.rhs};
      auto it = m_by_value.find(key);
      if (it == m_by_value.end()) {
        auto name = "m_" + fresh_base();
        m_members.push_back(
            {name, statement.rhs, statement.dim, statement.rank});
        it = m_by_value.emplace(std::move(key), std::move(name)).first;
      }
      renames[statement.lhs] = it->second;
    }
    ctx.replace_statements(std::move(kept));
    return renames;
  }

  [[nodiscard]] auto members() const -> std::vector<Member> const & {
    return m_members;
  }

  // `text` with every identifier that `renames` maps replaced.
  static auto
  rename(std::string const &text,
         std::map<std::string, std::string> const &renames) -> std::string {
    if (renames.empty()) {
      return text;
    }
    std::string out;
    for_each_token(text, [&](std::string_view token, bool identifier) {
      auto const it =
          identifier ? renames.find(std::string(token)) : renames.end();
      out += it != renames.end() ? std::string_view(it->second) : token;
    });
    return out;
  }

private:
  static auto is_identifier_char(char c) -> bool {
    return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
  }

  // Splits `text` into identifiers and the runs between them. A digit run
  // glued to a letter or '_' is part of the identifier; a number is not one.
  template <typename F>
  static void for_each_token(std::string const &text, F &&f) {
    std::size_t i = 0;
    while (i < text.size()) {
      auto j = i;
      bool const identifier =
          std::isalpha(static_cast<unsigned char>(text[i])) != 0 ||
          text[i] == '_';
      if (identifier || std::isdigit(static_cast<unsigned char>(text[i]))) {
        while (j < text.size() && is_identifier_char(text[j]))
          ++j;
      } else {
        while (j < text.size() && !is_identifier_char(text[j]))
          ++j;
      }
      f(std::string_view(text).substr(i, j - i), identifier);
      i = j;
    }
  }

  static auto reads_any(std::string const &text,
                        std::set<std::string> const &names) -> bool {
    bool found = false;
    for_each_token(text, [&](std::string_view token, bool identifier) {
      found = found || (identifier && names.contains(std::string(token)));
    });
    return found;
  }

  auto fresh_base() -> std::string {
    for (;;) {
      auto base = "c" + std::to_string(m_counter++);
      if (m_taken.insert(base).second) {
        return base;
      }
    }
  }

  std::set<std::string> m_taken;
  std::vector<Member> m_members;
  std::map<std::tuple<std::size_t, std::size_t, std::string>, std::string>
      m_by_value;
  std::size_t m_counter = 0;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_CONSTANT_POOL_H
