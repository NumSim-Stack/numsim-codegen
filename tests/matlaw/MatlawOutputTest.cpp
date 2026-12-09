// The output writer of numsim_matlaw: all files or none, never anywhere else,
// and runs on one directory that do not mix their files.
#include "../../tools/output.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <fstream>
#include <map>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

// Allocation that fails on request, to run out of memory at every step. GCC
// takes the replaced pair for a mismatch where it inlines them.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
namespace {
std::atomic<long> g_allocations_until_failure{-1};
} // namespace

void *operator new(std::size_t size) {
  if (g_allocations_until_failure.load() >= 0 &&
      g_allocations_until_failure.fetch_sub(1) == 0)
    throw std::bad_alloc();
  if (void *p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

namespace numsim_matlaw {

namespace {

namespace fs = std::filesystem;

// A fresh directory for one test.
fs::path scratch(std::string const &name) {
  auto const dir = fs::temp_directory_path() /
                   ("numsim_matlaw_output_test_" + name + "_" +
                    std::to_string(
#if defined(_WIN32)
                        0
#else
                        getpid()
#endif
                        ));
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

std::string read(fs::path const &p) {
  std::ifstream is(p, std::ios::binary);
  std::ostringstream os;
  os << is.rdbuf();
  return os.str();
}

void put(fs::path const &p, std::string const &text) {
  std::ofstream(p, std::ios::binary) << text;
}

// Every entry below `dir` with the contents of the files.
std::map<std::string, std::string> snapshot(fs::path const &dir) {
  std::map<std::string, std::string> all;
  for (auto const &e : fs::recursive_directory_iterator(dir)) {
    // Lexically: fs::relative would resolve a link to its target.
    auto const name = e.path().lexically_relative(dir).generic_string();
    all[name] = e.is_symlink()             ? "link"
                : e.is_directory()         ? "dir"
                                           : read(e.path());
  }
  return all;
}

std::vector<output_file> law_files(std::string const &tag) {
  return {{"include/numsim_matlaw/matlaw_X.h", "header " + tag},
          {"matlaw_X.config.json", "config " + tag},
          {"matlaw_X.law.json", "law " + tag}};
}

} // namespace

TEST(MatlawOutput, WritesTheFilesAndNothingElse) {
  auto const dir = scratch("plain");
  auto const r = write_outputs(dir / "out", law_files("a"), false);
  ASSERT_EQ(r.status, write_status::ok) << r.message;
  EXPECT_EQ(snapshot(dir / "out"),
            (std::map<std::string, std::string>{
                {"include", "dir"},
                {"include/numsim_matlaw", "dir"},
                {"include/numsim_matlaw/matlaw_X.h", "header a"},
                {"matlaw_X.config.json", "config a"},
                {"matlaw_X.law.json", "law a"}}));
  // Without force an existing file is kept; with it all are replaced.
  EXPECT_EQ(write_outputs(dir / "out", law_files("b"), false).status,
            write_status::exists);
  EXPECT_EQ(read(dir / "out/matlaw_X.law.json"), "law a");
  ASSERT_EQ(write_outputs(dir / "out", law_files("b"), true).status,
            write_status::ok);
  EXPECT_EQ(snapshot(dir / "out").at("matlaw_X.law.json"), "law b");
  EXPECT_EQ(snapshot(dir / "out").size(), 5u);
  fs::remove_all(dir);
}

// A move that fails half-way takes back the files already in place and the
// directories the run created: here the second file finds the first. (A
// replaced file coming back is shown by running out of memory, below.)
TEST(MatlawOutput, AFailureTakesBackWhatTheRunDid) {
  auto const dir = scratch("half");
  std::vector<output_file> twice{{"sub/a.txt", "one"}, {"sub/a.txt", "two"}};
  auto const r = write_outputs(dir / "new" / "out", twice, false);
  EXPECT_EQ(r.status, write_status::exists);
  EXPECT_TRUE(snapshot(dir).empty()) << "left behind: "
                                     << snapshot(dir).begin()->first;
  fs::remove_all(dir);
}

// Running out of memory at any step leaves the directory as it was, and is
// passed on.
TEST(MatlawOutput, RunningOutOfMemoryTakesEverythingBack) {
  auto const dir = scratch("memory");
  fs::create_directories(dir / "kept");
  ASSERT_EQ(write_outputs(dir / "kept", law_files("old"), false).status,
            write_status::ok);
  for (bool const force : {false, true}) {
    auto const before = snapshot(dir);
    bool finished = false;
    long steps = 0;
    for (long step = 0; step < 100000 && !finished; ++step) {
      g_allocations_until_failure = step;
      try {
        auto const r = write_outputs(dir / (force ? "kept" : "fresh/out"),
                                     law_files("new"), force);
        g_allocations_until_failure = -1;
        ASSERT_EQ(r.status, write_status::ok) << r.message;
        finished = true;
        steps = step;
      } catch (std::bad_alloc const &) {
        g_allocations_until_failure = -1;
        ASSERT_EQ(snapshot(dir), before) << "after allocation " << step;
      }
    }
    EXPECT_TRUE(finished);
    EXPECT_GT(steps, 10); // the failures reached into the writer
  }
  EXPECT_EQ(read(dir / "kept/matlaw_X.law.json"), "law new");
  EXPECT_EQ(read(dir / "fresh/out/matlaw_X.law.json"), "law new");
  fs::remove_all(dir);
}

#if !defined(_WIN32)
// A link planted where a temporary may go is neither followed nor removed.
TEST(MatlawOutput, PlantedLinksAreLeftAlone) {
  auto const dir = scratch("links");
  put(dir / "target.txt", "untouched");
  fs::create_directories(dir / "out");
  auto const pid = std::to_string(getpid());
  for (std::string const &name : std::vector<std::string>{
           ".matlaw_X.law.json.tmp", ".matlaw_X.law.json." + pid + "-0.tmp",
           ".matlaw_X.law.json." + pid + "-1.tmp",
           ".matlaw_X.config.json." + pid + "-0.tmp"})
    fs::create_symlink(dir / "target.txt", dir / "out" / name);
  ASSERT_EQ(write_outputs(dir / "out", law_files("a"), false).status,
            write_status::ok);
  EXPECT_EQ(read(dir / "target.txt"), "untouched");
  EXPECT_EQ(read(dir / "out/matlaw_X.law.json"), "law a");
  EXPECT_TRUE(
      fs::is_symlink(dir / "out" / (".matlaw_X.law.json." + pid + "-0.tmp")));
  EXPECT_TRUE(fs::is_symlink(dir / "out/.matlaw_X.law.json.tmp"));
  // Replacing goes the same way.
  ASSERT_EQ(write_outputs(dir / "out", law_files("b"), true).status,
            write_status::ok);
  EXPECT_EQ(read(dir / "target.txt"), "untouched");
  EXPECT_EQ(snapshot(dir / "out").size(), 9u);
  fs::remove_all(dir);
}

// Two runs on one directory at the same time: without force exactly one
// writes and the other finds its files; with force the files are all of one.
TEST(MatlawOutput, ConcurrentRunsDoNotMix) {
  auto const dir = scratch("race");
  for (int trial = 0; trial < 40; ++trial) {
    bool const force = trial % 2 == 1;
    auto const out = dir / std::to_string(trial);
    write_result a, b;
    std::thread first([&] { a = write_outputs(out, law_files("a"), force); });
    std::thread second([&] { b = write_outputs(out, law_files("b"), force); });
    first.join();
    second.join();
    auto const files = snapshot(out);
    ASSERT_EQ(files.size(), 5u) << "trial " << trial;
    std::string const tag = files.at("matlaw_X.law.json").substr(4);
    EXPECT_EQ(files.at("matlaw_X.config.json"), "config " + tag);
    EXPECT_EQ(files.at("include/numsim_matlaw/matlaw_X.h"), "header " + tag);
    if (force) {
      EXPECT_EQ(a.status, write_status::ok) << a.message;
      EXPECT_EQ(b.status, write_status::ok) << b.message;
    } else {
      EXPECT_EQ(int(a.status == write_status::ok) +
                    int(b.status == write_status::ok),
                1)
          << a.message << " / " << b.message;
      EXPECT_EQ(tag, a.status == write_status::ok ? "a" : "b");
    }
  }
  fs::remove_all(dir);
}
#endif

} // namespace numsim_matlaw
