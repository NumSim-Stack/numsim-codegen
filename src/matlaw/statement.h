#ifndef NUMSIM_CODEGEN_SRC_MATLAW_STATEMENT_H
#define NUMSIM_CODEGEN_SRC_MATLAW_STATEMENT_H

#include "detail.h"

namespace numsim::codegen::matlaw::detail {

// One logical statement: its bytes and where each came from.
struct statement {
  std::string text;
  origin where;
  [[nodiscard]] bool blank() const {
    for (char const c : text)
      if (!is_space(c)) return false;
    return true;
  }
};

// Cursor over a statement.
class cursor {
public:
  explicit cursor(statement const &s) : m_s(s) {}

  void skip_space() {
    while (m_i < m_s.text.size() && is_space(m_s.text[m_i])) ++m_i;
  }
  [[nodiscard]] bool at_end() const { return m_i >= m_s.text.size(); }
  [[nodiscard]] char peek() const { return m_s.text[m_i]; }
  void advance() { ++m_i; }
  [[nodiscard]] std::size_t offset() const { return m_i; }

  // Position of the current byte; one past the last byte at the end.
  [[nodiscard]] source_position position() const { return position(m_i); }
  [[nodiscard]] source_position position(std::size_t i) const {
    if (m_s.where.empty()) return {};
    if (i < m_s.where.size()) return m_s.where[i];
    auto p = m_s.where.back();
    ++p.column;
    return p;
  }

  [[nodiscard]] std::string word() {
    std::size_t const begin = m_i;
    while (!at_end() && is_word(peek())) ++m_i;
    return m_s.text.substr(begin, m_i - begin);
  }

  // The bytes up to the next space.
  [[nodiscard]] std::string chunk() {
    std::size_t const begin = m_i;
    while (!at_end() && !is_space(peek())) ++m_i;
    return m_s.text.substr(begin, m_i - begin);
  }

  [[nodiscard]] statement const &source() const { return m_s; }

private:
  statement const &m_s;
  std::size_t m_i = 0;
};

// digits [. digits] | . digits, optional exponent, optional sign in front.
inline bool is_number_syntax(std::string_view s) {
  std::size_t i = 0;
  if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
  std::size_t digits = 0;
  while (i < s.size() && is_digit(s[i])) ++i, ++digits;
  if (i < s.size() && s[i] == '.') {
    ++i;
    while (i < s.size() && is_digit(s[i])) ++i, ++digits;
  }
  if (digits == 0) return false;
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
    std::size_t exponent_digits = 0;
    while (i < s.size() && is_digit(s[i])) ++i, ++exponent_digits;
    if (exponent_digits == 0) return false;
  }
  return i == s.size();
}

bool read_number(sink &out, cursor &c, double &value);

} // namespace numsim::codegen::matlaw::detail
#endif
