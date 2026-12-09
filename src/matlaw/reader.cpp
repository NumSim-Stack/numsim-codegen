// Statement-level reader of a material-law document.
#include "detail.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <string>

namespace numsim::codegen::matlaw {

namespace detail {

namespace {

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
bool is_number_syntax(std::string_view s) {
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

class reader {
public:
  reader(std::string_view text, sink &out, origins &where)
      : m_text(text), m_out(out), m_where(where) {}

  law run() {
    if (m_text.size() > limits::input_bytes) {
      m_out.error("input-too-large", {},
                  "the document is larger than the limit of " +
                      std::to_string(limits::input_bytes) + " bytes");
      return std::move(m_law);
    }
    if (m_text.starts_with("\xEF\xBB\xBF")) m_pos = 3; // UTF-8 byte order mark
    statement s;
    while (next_statement(s)) {
      if (s.blank()) continue;
      if (!m_seen_version) {
        if (!read_version(s)) return std::move(m_law);
        m_seen_version = true;
        continue;
      }
      read_statement(s);
    }
    source_position const end{m_line == 0 ? 1 : m_line, 1};
    // A statement that was refused may be the one that seems missing.
    if (m_dropped_statement) return std::move(m_law);
    if (!m_seen_version) {
      m_out.error("missing-version", end,
                  "the document is empty; its first statement must be "
                  "`matlaw 1`");
      return std::move(m_law);
    }
    if (!m_seen_name)
      m_out.error("missing-statement", end, "the document has no `name`");
    if (!m_seen_kinematics)
      m_out.error("missing-statement", end, "the document has no `kinematics`");
    if (!m_seen_energy)
      m_out.error("missing-statement", end, "the document has no `energy`");
    return std::move(m_law);
  }

private:
  // Reads physical lines up to the end of one statement (continuation lines
  // joined). Returns false at the end of the document.
  bool next_statement(statement &s) {
    s.text.clear();
    s.where.clear();
    if (m_pos >= m_text.size()) return false;
    bool bad = false;
    for (;;) {
      ++m_line;
      std::size_t const begin = m_pos;
      std::size_t end = m_text.find('\n', begin);
      if (end == std::string_view::npos) end = m_text.size();
      m_pos = end < m_text.size() ? end + 1 : end;

      // The comment starts at the first '#' outside a quoted string.
      std::size_t stop = end;
      bool quoted = false;
      std::size_t quote = begin;
      for (std::size_t i = begin; i < end; ++i) {
        if (m_text[i] == '"') {
          quoted = !quoted;
          quote = i;
        }
        if (m_text[i] == '#' && !quoted) {
          stop = i;
          break;
        }
      }
      while (stop > begin && (is_space(m_text[stop - 1]))) --stop;

      bool const continued = stop > begin && m_text[stop - 1] == '\\';
      std::size_t const content_end = continued ? stop - 1 : stop;
      for (std::size_t i = begin; i < content_end; ++i) {
        char const c = m_text[i];
        source_position const at{m_line, i - begin + 1};
        auto const code = static_cast<unsigned char>(c);
        if (c != '\t' && (code < 0x20U || code > 0x7EU)) {
          if (!bad) {
            char hex[8];
            std::snprintf(hex, sizeof hex, "0x%02X", static_cast<unsigned>(code));
            m_out.error("invalid-character", at,
                        std::string("byte ") + hex +
                            " is not allowed outside a comment; a document is "
                            "printable ASCII");
          }
          bad = true;
        }
        s.text.push_back(c);
        s.where.push_back(at);
      }
      if (!continued) break;
      if (quoted) {
        if (!bad)
          m_out.error("unterminated-string",
                      source_position{m_line, quote - begin + 1},
                      "a text ends on the line it starts on; it cannot be "
                      "continued with `\\`");
        bad = true; // the lines it runs over are dropped with it
      }
      // The line break of a continuation counts as one space.
      source_position const at{m_line, stop - begin};
      s.text.push_back(' ');
      s.where.push_back(at);
      if (m_pos >= m_text.size()) {
        m_out.error("dangling-continuation", at,
                    "the last line ends with `\\` but nothing follows");
        bad = true;
        break;
      }
    }
    if (bad) {
      m_dropped_statement = true;
      s.text.clear();
      s.where.clear();
    }
    return true;
  }

  bool read_version(statement const &s) {
    cursor c(s);
    c.skip_space();
    auto const start = c.position();
    if (c.word() != "matlaw") {
      m_out.error("missing-version", start,
                  "the first statement must be `matlaw 1` (the format "
                  "version)");
      return false;
    }
    c.skip_space();
    auto const at = c.position();
    std::string const number = c.chunk();
    c.skip_space();
    bool digits = !number.empty() && number.size() <= 9 &&
                  (number.size() == 1 || number.front() != '0');
    for (char const ch : number) digits = digits && is_digit(ch);
    if (!digits || !c.at_end()) {
      m_out.error("malformed-version", at,
                  "expected `matlaw <version>` with an integer version, e.g. "
                  "`matlaw 1`");
      return false;
    }
    int version = 0;
    std::from_chars(number.data(), number.data() + number.size(), version);
    if (version != format_version) {
      m_out.error("unsupported-version", at,
                  "format version " + number +
                      " is not supported; this reader reads version " +
                      std::to_string(format_version));
      return false;
    }
    m_law.version = version;
    return true;
  }

  void read_statement(statement const &s) {
    cursor c(s);
    c.skip_space();
    auto const start = c.position();
    std::string const key = c.word();
    if (key.empty() || (!c.at_end() && !is_space(c.peek()) && c.peek() != '=')) {
      m_out.error("malformed-statement", start,
                  "a statement starts with a key: name, kinematics, "
                  "parameter, let or energy");
      m_dropped_statement = true;
      return;
    }
    if (key == "matlaw") {
      m_out.error("duplicate-statement", start,
                  "`matlaw` is given more than once");
    } else if (key == "name") {
      read_header_value(c, start, key, m_seen_name, m_law.name,
                        m_law.name_position);
    } else if (key == "kinematics") {
      read_header_value(c, start, key, m_seen_kinematics, m_law.kinematics,
                        m_law.kinematics_position);
    } else if (key == "parameter") {
      read_parameter(c, start);
    } else if (key == "let") {
      read_definition(c, start);
    } else if (key == "energy") {
      read_energy(c, start);
    } else {
      m_out.error("unknown-key", start,
                  "unknown key '" + key +
                      "'; format version 1 has name, kinematics, parameter, "
                      "let and energy");
      m_dropped_statement = true;
    }
  }

  // Statements come in the order: name/kinematics, parameters, definitions,
  // energy.
  bool in_order(int stage, source_position at, std::string_view key) {
    if (m_seen_energy) {
      m_out.error("statement-order", at,
                  "`" + std::string(key) +
                      "` after `energy`; `energy` is the last statement");
      return false;
    }
    if (stage < m_stage) {
      static constexpr char const *later[] = {"", "parameter", "let"};
      m_out.error("statement-order", at,
                  "`" + std::string(key) + "` after the first `" +
                      later[m_stage] +
                      "`; the order is name and kinematics, parameters, "
                      "definitions, energy");
      return false;
    }
    m_stage = stage;
    return true;
  }

  void read_header_value(cursor &c, source_position start, std::string_view key,
                         bool &seen, std::string &value,
                         source_position &value_position) {
    if (seen) {
      m_out.error("duplicate-statement", start,
                  "`" + std::string(key) + "` is given more than once");
      return;
    }
    seen = true;
    if (!in_order(0, start, key)) return;
    c.skip_space();
    auto const at = c.position();
    std::string const word = c.word();
    c.skip_space();
    if (word.empty() || !c.at_end()) {
      m_out.error("malformed-statement", at,
                  "expected `" + std::string(key) + " <identifier>`");
      return;
    }
    value = word;
    value_position = at;
  }

  // `<identifier> =`; leaves the cursor behind the '='.
  bool read_name_and_equals(cursor &c, std::string_view key, std::string &name,
                            source_position &name_position) {
    c.skip_space();
    name_position = c.position();
    name = c.word();
    if (name.empty() || (!c.at_end() && !is_space(c.peek()) && c.peek() != '=')) {
      m_out.error("malformed-statement", name_position,
                  "expected `" + std::string(key) + " <identifier> = ...`");
      return false;
    }
    c.skip_space();
    if (c.at_end() || c.peek() != '=') {
      m_out.error("malformed-statement", c.position(),
                  "expected `=` after `" + std::string(key) + " " + name + "`");
      return false;
    }
    c.advance();
    return true;
  }

  bool read_number(cursor &c, double &value) {
    c.skip_space();
    auto const at = c.position();
    std::string const token = c.chunk();
    if (!is_number_syntax(token)) {
      m_out.error("invalid-number", at,
                  token.empty() ? std::string("expected a number")
                                : "'" + token + "' is not a number");
      return false;
    }
    std::string_view digits = token;
    if (digits.front() == '+') digits.remove_prefix(1);
    auto const r =
        std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (r.ec != std::errc{} || r.ptr != digits.data() + digits.size() ||
        !std::isfinite(value)) {
      m_out.error("invalid-number", at,
                  "'" + token + "' is outside the range of a double");
      return false;
    }
    return true;
  }

  void read_parameter(cursor &c, source_position start) {
    if (!in_order(1, start, "parameter")) return;
    parameter p;
    if (!read_name_and_equals(c, "parameter", p.name, p.position)) return;
    if (!read_number(c, p.default_value)) return;
    bool has_doc = false;
    for (;;) {
      c.skip_space();
      if (c.at_end()) break;
      auto const at = c.position();
      std::string const attribute = c.word();
      if (attribute == "min" || attribute == "max") {
        auto &slot = attribute == "min" ? p.min : p.max;
        if (slot) {
          m_out.error("malformed-statement", at,
                      "`" + attribute + "` is given more than once");
          return;
        }
        double value = 0.0;
        if (!read_number(c, value)) return;
        slot = value;
      } else if (attribute == "doc") {
        if (has_doc) {
          m_out.error("malformed-statement", at,
                      "`doc` is given more than once");
          return;
        }
        has_doc = true;
        if (!read_string(c, p.doc)) return;
      } else {
        m_out.error("malformed-statement", at,
                    "expected `min <number>`, `max <number>` or `doc "
                    "\"text\"` after the default value");
        return;
      }
    }
    if (m_law.parameters.size() >= limits::parameters) {
      if (!m_too_many_parameters)
        m_out.error("too-many-parameters", start,
                    "more than " + std::to_string(limits::parameters) +
                        " parameters");
      m_too_many_parameters = true;
      return;
    }
    m_law.parameters.push_back(std::move(p));
  }

  bool read_string(cursor &c, std::string &value) {
    c.skip_space();
    auto const at = c.position();
    if (c.at_end() || c.peek() != '"') {
      m_out.error("malformed-statement", at,
                  "expected a double-quoted text after `doc`");
      return false;
    }
    c.advance();
    std::size_t const begin = c.offset();
    while (!c.at_end() && c.peek() != '"') c.advance();
    if (c.at_end()) {
      m_out.error("unterminated-string", at, "the text has no closing '\"'");
      return false;
    }
    value = c.source().text.substr(begin, c.offset() - begin);
    c.advance();
    if (!c.at_end() && !is_space(c.peek())) {
      m_out.error("malformed-statement", c.position(),
                  "unexpected text after the closing '\"'");
      return false;
    }
    return true;
  }

  // The rest of the statement as an expression, whitespace collapsed.
  void read_expression(cursor &c, std::string &text, origin &where,
                       source_position &position) {
    c.skip_space();
    position = c.position();
    bool pending_space = false;
    for (; !c.at_end(); c.advance()) {
      if (is_space(c.peek())) {
        pending_space = !text.empty();
        continue;
      }
      if (pending_space) {
        text.push_back(' ');
        where.push_back(c.position(c.offset() - 1));
      }
      pending_space = false;
      text.push_back(c.peek());
      where.push_back(c.position());
    }
  }

  void read_definition(cursor &c, source_position start) {
    if (!in_order(2, start, "let")) return;
    definition d;
    if (!read_name_and_equals(c, "let", d.name, d.position)) return;
    origin where;
    source_position at;
    read_expression(c, d.expression, where, at);
    if (d.expression.empty()) {
      m_out.error("empty-expression", at,
                  "definition '" + d.name + "' has no expression");
      return;
    }
    if (m_law.definitions.size() >= limits::definitions) {
      if (!m_too_many_definitions)
        m_out.error("too-many-definitions", start,
                    "more than " + std::to_string(limits::definitions) +
                        " definitions");
      m_too_many_definitions = true;
      return;
    }
    m_law.definitions.push_back(std::move(d));
    m_where.definitions.push_back(std::move(where));
  }

  void read_energy(cursor &c, source_position start) {
    if (m_seen_energy) {
      m_out.error("duplicate-statement", start,
                  "`energy` is given more than once");
      return;
    }
    m_seen_energy = true;
    c.skip_space();
    if (c.at_end() || c.peek() != '=') {
      m_out.error("malformed-statement", c.position(),
                  "expected `energy = <expression>`");
      return;
    }
    c.advance();
    read_expression(c, m_law.energy, m_where.energy, m_law.energy_position);
    if (m_law.energy.empty())
      m_out.error("empty-expression", m_law.energy_position,
                  "`energy` has no expression");
  }

  std::string_view m_text;
  sink &m_out;
  origins &m_where;
  law m_law;
  std::size_t m_pos = 0;
  std::size_t m_line = 0;
  int m_stage = 0;
  bool m_seen_version = false;
  bool m_seen_name = false;
  bool m_seen_kinematics = false;
  bool m_seen_energy = false;
  bool m_dropped_statement = false;
  bool m_too_many_parameters = false;
  bool m_too_many_definitions = false;
};

} // namespace

law read_document(std::string_view text, sink &out, origins &where) {
  return reader(text, out, where).run();
}

} // namespace detail

parse_result read_matlaw(std::string_view text, std::string_view filename) {
  parse_result result;
  detail::sink out{std::string(filename), result.diagnostics};
  detail::origins where;
  law document = detail::read_document(text, out, where);
  if (out.errors() == 0) result.document = std::move(document);
  detail::sort_diagnostics(result.diagnostics);
  return result;
}

} // namespace numsim::codegen::matlaw
