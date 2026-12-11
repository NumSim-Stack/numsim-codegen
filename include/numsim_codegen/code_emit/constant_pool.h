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
// callbacks so a target can compute each once (e.g. in one static object per
// generated class). Equal values from several callbacks share one entry.
class ConstantPool {
public:
  struct Member {
    std::string name; // e.g. "c0"
    std::string rhs;  // reads only literals and earlier members, by name
    std::size_t dim = 0;
    std::size_t rank = 0; // 0: scalar
  };

  // `access`: what the callbacks write before a member name to read it, e.g.
  // "constants::get().".
  explicit ConstantPool(std::string access) : m_access(std::move(access)) {}

  // Moves the constant statements of `ctx` into the pool and renames their
  // uses in the statements left behind and in the value table of `ctx`.
  // Returns the renames, for the caller's own strings that read the
  // statements (see rename()).
  auto hoist(CodeGenContext &ctx) -> std::map<std::string, std::string> {
    std::map<std::string, std::string> renames; // for the callbacks
    std::map<std::string, std::string> members; // inside the pool
    std::set<std::string> kept_names;
    std::vector<CodeGenContext::Statement> kept;
    for (auto statement : ctx.statements()) {
      if (!statement.constant || reads_any(statement.rhs, kept_names)) {
        statement.rhs = rename(statement.rhs, renames);
        kept_names.insert(statement.lhs);
        kept.push_back(std::move(statement));
        continue;
      }
      auto key = std::tuple{statement.dim, statement.rank,
                            rename(statement.rhs, members)};
      auto it = m_by_value.find(key);
      if (it == m_by_value.end()) {
        auto name = "c" + std::to_string(m_members.size());
        m_members.push_back(
            {name, std::get<2>(key), statement.dim, statement.rank});
        it = m_by_value.emplace(std::move(key), std::move(name)).first;
      }
      members[statement.lhs] = it->second;
      renames[statement.lhs] = m_access + it->second;
    }
    ctx.replace_statements(std::move(kept));
    ctx.rewrite_values(
        [&](std::string const &text) { return rename(text, renames); });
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

  std::string m_access;
  std::vector<Member> m_members;
  std::map<std::tuple<std::size_t, std::size_t, std::string>, std::string>
      m_by_value;
};

} // namespace numsim::codegen

#endif // NUMSIM_CODEGEN_CONSTANT_POOL_H
