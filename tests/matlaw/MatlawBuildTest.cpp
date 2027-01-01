// A material law as a recipe: the model, the generated material, and the
// meaning of expressions in numbers.
#include "matlaw_test.h"

#include "analysis.h"

#include <numsim_codegen/matlaw/build_model.h>
#include <numsim_codegen/targets/numsim_material.h>

#include <numsim_tenscas/numsim_tenscas.h>

#include <cmath>
#include <map>

namespace numsim::codegen::matlaw {

namespace {

using test::read_file;
using test::with_body;

constexpr char const *example_files[] = {
    "examples/matlaw/neo_hooke.matlaw",
    "examples/matlaw/mooney_rivlin.matlaw",
    "examples/matlaw/yeoh.matlaw",
};

law expect_ok(std::string const &text) {
  return test::expect_ok(&parse_matlaw, text);
}

// Whatever the bytes, the reader returns: a law and no error, or errors.
void expect_well_behaved(std::string const &text, bool build) {
  parse_result r;
  ASSERT_NO_THROW(r = parse_matlaw(text, "fuzz.matlaw"));
  EXPECT_EQ(r.ok(), !has_errors(r.diagnostics));
  for (auto const &d : r.diagnostics) {
    EXPECT_FALSE(d.code.empty());
    EXPECT_FALSE(d.message.empty());
    EXPECT_EQ(d.file, "fuzz.matlaw");
  }
  ASSERT_NO_THROW((void)diagnostics_to_json(r.diagnostics));
  if (!r.ok()) return;
  std::string const canonical = write_matlaw(*r.document);
  auto const again = parse_matlaw(canonical);
  ASSERT_TRUE(again.ok()) << canonical;
  EXPECT_EQ(*again.document, *r.document);
  if (build) {
    ASSERT_NO_THROW((void)build_model(*r.document));
  }
}


// Leaves with values, to evaluate the energy of a law in numbers.
class valued_leaves final : public detail::leaf_source {
public:
  detail::scalar_h parameter(matlaw::parameter const &p) override {
    auto symbol = tenscas::make_expression<tenscas::scalar>("p_" + p.name);
    m_evaluator.set_scalar(symbol, p.default_value);
    return symbol;
  }
  detail::tensor_h input() override {
    auto symbol = tenscas::make_expression<tenscas::tensor>("F", 3, 2);
    auto data = std::make_shared<tenscas::tensor_data<double, 3, 2>>();
    static constexpr double gradient[9] = {1.10, 0.02,  -0.03, 0.04, 0.95,
                                           0.05, -0.01, 0.03,  1.07};
    std::copy(std::begin(gradient), std::end(gradient), data->raw_data());
    m_evaluator.set(symbol, std::move(data));
    return symbol;
  }
  std::string_view input_name() const override { return "F"; }

  double value(detail::t2s_h const &energy) { return m_evaluator.apply(energy); }

private:
  tenscas::tensor_to_scalar_evaluator<double> m_evaluator;
};

// tr(F) of the gradient above.
constexpr double trace_F = 1.10 + 0.95 + 1.07;

// The value of `expression + tr(F)` with a = 3, b = 4, c = 5, less tr(F).
double value_of(std::string const &expression) {
  auto const r = parse_matlaw(
      with_body("parameter a = 3\nparameter b = 4\nparameter c = 5\n"
                "energy = " + expression + " + tr(F) + 0*(a + b + c)\n"));
  EXPECT_TRUE(r.ok()) << expression;
  if (!r.ok()) return std::nan("");
  std::vector<diagnostic> diagnostics;
  detail::sink out{"pin", diagnostics};
  valued_leaves leaves;
  auto const energy = detail::analyze(*r.document, nullptr, out, &leaves);
  EXPECT_TRUE(energy.has_value()) << expression;
  return energy ? leaves.value(*energy) - trace_F : std::nan("");
}

} // namespace

TEST(MatlawBuild, EveryExampleIsValid) {
  for (auto const *file : example_files) {
    SCOPED_TRACE(file);
    auto const r = parse_matlaw(read_file(file), file);
    EXPECT_TRUE(r.ok());
    EXPECT_FALSE(has_errors(r.diagnostics));
  }
}

TEST(MatlawBuild, ExamplesRoundTrip) {
  for (auto const *file : example_files) {
    SCOPED_TRACE(file);
    auto const first = expect_ok(read_file(file));
    auto const text = write_matlaw(first);
    auto const second = expect_ok(text);
    EXPECT_EQ(first, second);
    EXPECT_EQ(write_matlaw(second), text);
  }
}

TEST(MatlawBuild, ModelOfTheNeoHookeExample) {
  auto const d = expect_ok(read_file("examples/matlaw/neo_hooke.matlaw"));
  auto const built = build_model(d);
  ASSERT_TRUE(built.ok());
  auto const &model = *built.model;
  EXPECT_EQ(model.name(), "matlaw_NeoHooke");
  EXPECT_EQ(model_name("NeoHooke"), "matlaw_NeoHooke");
  EXPECT_EQ(parameter_key("mu"), "p_mu");
  ASSERT_EQ(model.parameters().size(), 2u);
  EXPECT_EQ(model.parameters()[0].name, "p_mu");
  EXPECT_EQ(model.parameters()[0].default_value, 4.0);
  EXPECT_EQ(model.parameters()[0].doc, "shear modulus");
  EXPECT_EQ(model.parameters()[1].name, "p_lambda");
  ASSERT_EQ(model.inputs().size(), 1u);
  EXPECT_EQ(model.inputs()[0].name, "deformation_gradient");
  EXPECT_EQ(model.inputs()[0].rank, 2u);
  EXPECT_EQ(model.inputs()[0].dim, 3u);
  ASSERT_EQ(model.outputs().size(), 2u);
  EXPECT_EQ(model.outputs()[0].name, "strain_energy");
  EXPECT_EQ(model.outputs()[1].name, "stress");
  ASSERT_EQ(model.tangents().size(), 1u);
  EXPECT_EQ(model.tangents()[0].name, "tangent");
  EXPECT_EQ(model.tangents()[0].of_output, "stress");
  EXPECT_EQ(model.tangents()[0].wrt_input, "deformation_gradient");
  EXPECT_TRUE(NumSimMaterialTarget{}.can_emit(model).has_value());
}

// A law as text and the same energy as a C++ recipe generate the same code.
TEST(MatlawBuild, TextAndRecipeEmitTheSameMaterial) {
  using namespace numsim::tenscas;
  auto const built = build_model(expect_ok(
      "matlaw 1\nname Same\nkinematics finite_strain\n"
      "parameter mu = 4 doc \"shear modulus\"\nparameter lambda = 7.5\n"
      "let C = inner_product(trans(F), [2], F, [1])\nlet J = det(F)\n"
      "energy = mu*(trace(C) - 3) - mu*log(J) + lambda*pow(log(J), 2)\n"));
  ASSERT_TRUE(built.ok());

  ConstitutiveModel recipe("matlaw_Same");
  auto mu = recipe.add_parameter("p_mu", 4.0, "shear modulus");
  auto lambda = recipe.add_parameter("p_lambda", 7.5);
  auto F = recipe.add_tensor_input("deformation_gradient", 3, 2,
                                   roles::DeformationGradient);
  auto const C = inner_product(trans(F), sequence{2}, F, sequence{1});
  auto const J = det(F);
  auto const psi =
      mu * (trace(C) - 3) - mu * log(J) + lambda * pow(log(J), 2);
  recipe.add_output("strain_energy", psi, Role{"strain_energy_density", false, false, false, 0});
  recipe.add_hyperelastic_potential("stress", psi, F, "tangent");

  ASSERT_EQ(built.model->outputs().size(), 2u);
  EXPECT_EQ(built.model->outputs()[1].role, roles::FirstPiolaStress);

  auto const from_text = NumSimMaterialTarget{}.emit(*built.model);
  auto const from_recipe = NumSimMaterialTarget{}.emit(recipe);
  ASSERT_EQ(from_text.size(), from_recipe.size());
  for (std::size_t i = 0; i < from_text.size(); ++i) {
    EXPECT_EQ(from_text[i].filename, from_recipe[i].filename);
    EXPECT_EQ(from_text[i].contents, from_recipe[i].contents);
  }
}

TEST(MatlawBuild, MaterialBindingSurvivesCanonicalRoundTrip) {
  auto const text = read_file(example_files[0]);
  auto const first = bind_material(text, {}, "a.matlaw");
  auto const second =
      bind_material(write_matlaw(expect_ok(text)), {}, "b.matlaw");
  ASSERT_TRUE(first.material);
  ASSERT_TRUE(second.material);
  auto const &m = first.material->definition();
  auto const &n = second.material->definition();
  ASSERT_EQ(m.parameters.size(), 2u);
  ASSERT_EQ(n.parameters.size(), 2u);
  EXPECT_EQ(m.parameters[0].id,
            (physics_ir::symbol_id{"NeoHooke", "parameter", "mu"}));
  EXPECT_EQ(m.parameters[0].id, n.parameters[0].id);
  EXPECT_EQ(m.parameters[0].default_value, 4.0);
  EXPECT_EQ(m.parameters[0].min, 0.0);
  EXPECT_FALSE(m.parameters[0].max);
  EXPECT_FALSE(m.parameters[0].units);
  EXPECT_FALSE(m.units.energy_density);
  ASSERT_EQ(m.definitions.size(), 3u);
  EXPECT_EQ(m.definitions[0].id.name, "C");
  EXPECT_EQ(std::get<physics_ir::tensor>(m.definitions[0].value).get().rank(),
            2u);
  EXPECT_EQ(m.energy_density.id, n.energy_density.id);
  EXPECT_EQ(first.sources.at(m.parameters[0].id).begin.line, 8u);
  EXPECT_EQ(first.sources.at(m.parameters[0].id).end.column, 13u);
  auto const span = first.sources.at(m.energy_density.id);
  EXPECT_NE(span.begin.line, second.sources.at(n.energy_density.id).begin.line);
  EXPECT_EQ(span.end.column, text.rfind(")") - text.rfind("energy =") + 2);
  material_options options;
  options.scope = "matrix";
  options.units.energy_density = physics_ir::pressure;
  auto const other = bind_material(text, options);
  ASSERT_TRUE(other.material);
  EXPECT_NE(other.material->definition().parameters.at(0).id,
            m.parameters[0].id);
  EXPECT_EQ(other.material->definition().units.energy_density,
            physics_ir::pressure);
  auto const a = first.material->lower();
  auto const b = other.material->lower();
  ASSERT_TRUE(a.ok());
  ASSERT_TRUE(b.ok());
  auto const files = NumSimMaterialTarget{}.emit(*a.model);
  auto const again = NumSimMaterialTarget{}.emit(*b.model);
  ASSERT_EQ(files.size(), again.size());
  for (std::size_t i = 0; i < files.size(); ++i)
    EXPECT_EQ(files[i].contents, again[i].contents);
}

TEST(MatlawBuild, MaterialBindingRejectsInvalidContractsAtSource) {
  auto const text = read_file(example_files[0]);
  auto reject = [&](material_options const &options, std::string_view code,
                    std::size_t line) {
    auto const r = bind_material(text, options, "bad.matlaw");
    EXPECT_FALSE(r.material);
    EXPECT_TRUE(r.sources.empty());
    ASSERT_FALSE(r.diagnostics.empty());
    auto const &d = r.diagnostics.front();
    EXPECT_EQ(d.file, "bad.matlaw");
    EXPECT_EQ(d.line, line);
    EXPECT_EQ(d.code, code);
  };
  material_options options;
  options.schema_version = 2;
  reject(options, "unsupported-schema", 5);
  options = {};
  options.units.deformation_gradient = physics_ir::pressure;
  reject(options, "incompatible-units", 6);
  options = {};
  options.units.tangent = physics_ir::dimensionless;
  reject(options, "incompatible-units", 15);
  auto const bad = with_body("energy = tr(F) + missing\n");
  auto const parsed = parse_matlaw(bad);
  auto const bound = bind_material(bad);
  EXPECT_FALSE(bound.material);
  EXPECT_EQ(diagnostics_to_json(parsed.diagnostics),
            diagnostics_to_json(bound.diagnostics));
}

TEST(MatlawBuild, GenerationIsDeterministic) {
  for (auto const *file : example_files) {
    SCOPED_TRACE(file);
    auto const text = read_file(file);
    auto const first = build_model(expect_ok(text));
    auto const second = build_model(expect_ok(text));
    ASSERT_TRUE(first.ok());
    ASSERT_TRUE(second.ok());
    auto const a = NumSimMaterialTarget{}.emit(*first.model);
    auto const b = NumSimMaterialTarget{}.emit(*second.model);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
      EXPECT_EQ(a[i].contents, b[i].contents);
  }
}

TEST(MatlawBuild, InvalidLawGivesDiagnosticsNotAModel) {
  law d;
  d.name = "Law";
  d.kinematics = "finite_strain";
  d.energy = "tr(F) +";
  auto const built = build_model(d, "from-code");
  EXPECT_FALSE(built.ok());
  ASSERT_EQ(built.diagnostics.size(), 1u);
  EXPECT_EQ(built.diagnostics[0].code, "invalid-expression");
  EXPECT_EQ(built.diagnostics[0].file, "from-code");
}

TEST(MatlawBuild, ListIsSortedAndExercised) {
  auto const all = functions();
  EXPECT_TRUE(std::is_sorted(all.begin(), all.end()));
  EXPECT_EQ(std::adjacent_find(all.begin(), all.end()), all.end());
  ASSERT_EQ(kinematics().size(), 1u);
  EXPECT_EQ(kinematics()[0], "finite_strain");
}

// Every function of format version 1 inside a square that depends on F: its
// first and second derivative are derived and emitted. The end-to-end gate
// compiles tests/matlaw/all_functions.matlaw, which holds each of them too.
TEST(MatlawBuild, EveryFunctionGeneratesWhenUsedNonLinearly) {
  // A use of each function; x is a parameter, J a scalar function of F.
  std::map<std::string_view, std::string> const uses{
      {"abs", "J*abs(x)"}, {"acos", "J*acos(x)"}, {"acosh", "J*acosh(y)"},
      {"asin", "J*asin(x)"}, {"asinh", "J*asinh(x)"}, {"atan", "J*atan(x)"},
      {"atanh", "J*atanh(x)"}, {"cos", "J*cos(x)"}, {"cosh", "J*cosh(x)"},
      {"det", "det(C)"}, {"dev", "tr(inner_product(dev(C), [2], C, [1]))"},
      {"dot", "dot(F)"}, {"dot_product", "dot_product(F, [1, 2], C, [2, 1])"},
      {"exp", "exp(J/3)"}, {"first_invariant", "first_invariant(C)"},
      {"identity_tensor", "det(F + identity_tensor(3, 2))"},
      {"inner_product", "tr(inner_product(F, [2], C, [1]))"},
      {"inv", "tr(inv(C))"}, {"log", "log(J)"}, {"log10", "J*log10(y)"},
      {"max", "J*max(x, y)"}, {"min", "J*min(x, y)"}, {"norm", "norm(F)"},
      {"pow", "pow(J, x)"}, {"sign", "J*sign(x)"}, {"sin", "J*sin(x)"},
      {"sinh", "J*sinh(x)"}, {"skew", "dot(skew(F) + F)"},
      {"sqrt", "sqrt(J)"}, {"sym", "det(sym(F))"}, {"tan", "J*tan(x)"},
      {"tanh", "J*tanh(x)"}, {"third_invariant", "third_invariant(C)"},
      {"tr", "tr(C)"}, {"trace", "trace(C)"}, {"trans", "det(trans(F) + C)"},
      {"vol", "det(vol(C) + F)"}};
  auto const law_text = read_file("tests/matlaw/all_functions.matlaw");
  for (auto const name : functions()) {
    SCOPED_TRACE(std::string(name));
    ASSERT_TRUE(uses.contains(name));
    std::string const &use = uses.at(name);
    EXPECT_NE(use.find(std::string(name) + "("), std::string::npos);
    EXPECT_NE(law_text.find(std::string(name) + "("), std::string::npos);
    auto const built = build_model(expect_ok(with_body(
        "parameter x = 0.7\nparameter y = 1.3\nlet J = det(F)\n"
        "let C = inner_product(trans(F), [2], F, [1])\n"
        "energy = pow(" + use + ", 2)*tr(F) + 0*(x + y)*J*tr(C)\n")));
    ASSERT_TRUE(built.ok())
        << (built.diagnostics.empty()
                ? std::string()
                : format_diagnostic(built.diagnostics.front()));
    std::vector<EmittedFile> files;
    ASSERT_NO_THROW(files = NumSimMaterialTarget{}.emit(*built.model));
    ASSERT_FALSE(files.empty());
    EXPECT_NE(files.front().contents.find("class matlaw_Law"),
              std::string::npos);
  }
  auto const built = build_model(expect_ok(law_text));
  ASSERT_TRUE(built.ok());
  EXPECT_NO_THROW((void)NumSimMaterialTarget{}.emit(*built.model));
}

// What an expression of format version 1 means, in numbers: a file of that
// version gives the same material with every later reader and parser.
TEST(MatlawBuild, MeaningOfOperators) {
  auto const near = [](double value, double expected) {
    EXPECT_NEAR(value, expected, 1e-12 * (1.0 + std::fabs(expected)));
  };
  // a = 3, b = 4, c = 5
  near(value_of("-a^2"), -9.0);            // -(a^2)
  near(value_of("(-a)^2"), 9.0);
  near(value_of("a^a^2"), 19683.0);        // a^(a^2)
  near(value_of("2^3^2"), 512.0);
  near(value_of("(a^a)^2"), 729.0);
  near(value_of("a^-1"), 1.0 / 3.0);
  near(value_of("2^-1"), 0.5);
  near(value_of("b^-a^2"), std::pow(4.0, -9.0)); // b^(-(a^2))
  near(value_of("a/b/c"), 3.0 / 20.0);     // (a/b)/c
  near(value_of("a/b*c"), 3.75);           // (a/b)*c
  near(value_of("a - b - c"), -6.0);       // (a - b) - c
  near(value_of("a - b + c"), 4.0);
  near(value_of("2/3"), 2.0 / 3.0);        // real division
  near(value_of("2/3*a"), 2.0);
  near(value_of("7/2"), 3.5);
  near(value_of("a + b*c"), 23.0);
  near(value_of("(a + b)*c"), 35.0);
  near(value_of("a*b^2"), 48.0);
  near(value_of("-a*b"), -12.0);
  near(value_of("a*-b"), -12.0);
  near(value_of("a - -b"), 7.0);
  near(value_of("--a"), 3.0);
  near(value_of("pow(a, 2)^2"), 81.0);
  near(value_of("1.5e1*a + .5*b + 2.*c + 1E-1"), 45.0 + 2.0 + 10.0 + 0.1);
  near(value_of("100000000000000000000*a"), 3e20);
  // The same with a scalar function of F in place of a number.
  near(value_of("-tr(F)^2 + tr(F)^2"), 0.0);
  near(value_of("tr(F)/a/b - tr(F)/12"), 0.0);
  near(value_of("tr(F)^-1*tr(F)"), 1.0);
  near(value_of("2^-1*tr(F) - tr(F)/2"), 0.0);
  near(value_of("tr(F) - tr(F)/2 - tr(F)/2"), 0.0);
  near(value_of("tr(F)^2^2 - pow(tr(F), 4)"), 0.0);
  // A unary plus is not part of the format.
  test::expect_error(&parse_matlaw, with_body("energy = +tr(F)\n"),
                     "invalid-expression", 4, 10);
}

// Names that are keywords, macros or members of the generated class.
TEST(MatlawBuild, AnyNameGenerates) {
  auto const text = read_file("tests/matlaw/awkward_names.matlaw");
  auto const built = build_model(expect_ok(text));
  ASSERT_TRUE(built.ok());
  EXPECT_EQ(built.model->name(), "matlaw_double");
  std::vector<std::string> keys;
  for (auto const &p : built.model->parameters()) {
    EXPECT_TRUE(p.name.starts_with("p_")) << p.name;
    keys.push_back(p.name);
  }
  std::sort(keys.begin(), keys.end());
  EXPECT_EQ(std::adjacent_find(keys.begin(), keys.end()), keys.end());
  auto const files = NumSimMaterialTarget{}.emit(*built.model);
  // The configuration names each key once: "type" is the target's own.
  for (auto const &file : files) {
    if (!file.filename.ends_with(".json")) continue;
    std::size_t count = 0;
    for (std::size_t at = file.contents.find("\"type\"");
         at != std::string::npos; at = file.contents.find("\"type\"", at + 1))
      ++count;
    EXPECT_EQ(count, 1u) << file.contents;
    EXPECT_NE(file.contents.find("\"p_type\""), std::string::npos);
  }
}

// A failure of the differentiation or of the model is a diagnostic.
TEST(MatlawBuild, FailuresAreDiagnostics) {
  law d;
  d.name = "no name";
  d.kinematics = "finite_strain";
  d.energy = "tr(F)";
  build_result built;
  ASSERT_NO_THROW(built = build_model(d));
  EXPECT_FALSE(built.ok());
  ASSERT_FALSE(built.diagnostics.empty());
  EXPECT_EQ(built.diagnostics[0].code, "invalid-name");
}

TEST(MatlawBuild, MutatedDocuments) {
  std::vector<std::string> seeds;
  for (auto const *file : example_files) seeds.push_back(read_file(file));
  std::mt19937 gen(3);
  static constexpr std::string_view alphabet =
      "()[],+-*/^=#\"\\ \n\t_.0123456789abcFJCI{}<>!\r";
  std::size_t still_valid = 0;
  for (int i = 0; i < 4000; ++i) {
    std::string text = seeds[static_cast<std::size_t>(i) % seeds.size()];
    std::size_t const edits = 1 + gen() % 4;
    for (std::size_t e = 0; e < edits && !text.empty(); ++e) {
      std::size_t const at = gen() % text.size();
      switch (gen() % 6) {
      case 0: text.erase(at, 1 + gen() % 8); break;
      case 1: text.insert(at, 1, alphabet[gen() % alphabet.size()]); break;
      case 2: text[at] = alphabet[gen() % alphabet.size()]; break;
      case 3: text.insert(at, text.substr(gen() % text.size(), gen() % 40)); break;
      case 4: text.resize(at); break;
      default: text[at] = static_cast<char>(gen() % 256); break;
      }
    }
    bool const build = i % 20 == 0;
    expect_well_behaved(text, build);
    if (parse_matlaw(text).ok()) ++still_valid;
  }
  // Some mutations (in a comment, in spacing) leave a valid law.
  EXPECT_GT(still_valid, 0u);
}

// A law at the nesting limits goes through differentiation and emission.
TEST(MatlawBuild, DeepestAdmittedLawGenerates) {
  auto const nested = [](std::string const &open, std::size_t depth,
                         std::string const &inner) {
    std::string e;
    for (std::size_t i = 0; i < depth; ++i) e += open;
    return e + inner + std::string(depth, ')');
  };
  std::size_t const functions = 20;
  std::string const text = with_body(
      "let a = " +
      nested("(", limits::nesting - functions - 1,
             nested("sqrt(1+", functions, "tr(F)")) +
      "\nlet b = " +
      nested("-(", (limits::expanded_nesting - limits::nesting) / 2 - functions,
             nested("log(2+", functions, "a")) +
      "\nenergy = b\n");
  auto const built = build_model(expect_ok(text));
  ASSERT_TRUE(built.ok());
  EXPECT_NO_THROW((void)NumSimMaterialTarget{}.emit(*built.model));
  // One level more is refused.
  test::expect_error(&parse_matlaw,
                     with_body("energy = " +
                               nested("(", limits::nesting + 1, "tr(F)") + "\n"),
                     "nesting-too-deep", 4, 10 + limits::nesting);
}

} // namespace numsim::codegen::matlaw
