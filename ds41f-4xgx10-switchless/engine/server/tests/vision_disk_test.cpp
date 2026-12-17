// From repo root: g++ -std=c++20 -O2 -Iengine engine/server/tests/vision_disk_test.cpp -o /tmp/vision_disk_test
#include "server/vision_disk.h"

#undef NDEBUG
#include <cassert>
#include <filesystem>

namespace fs = std::filesystem;
using srv::VisionDisk;

static mode_t mode(const fs::path& p) {
  struct stat s;
  assert(lstat(p.c_str(), &s) == 0);
  return s.st_mode & 0777;
}

static void age(const fs::path& p, time_t seconds) {
  timespec times[] = {{0, UTIME_OMIT}, {time(nullptr) - seconds, 0}};
  assert(utimensat(AT_FDCWD, p.c_str(), times, AT_SYMLINK_NOFOLLOW) == 0);
}

int main() {
  char tmp[] = "/tmp/dsgb10-vision-XXXXXX";
  assert(mkdtemp(tmp));
  const fs::path root(tmp), dir = root / "cache";
  const std::string path = dir.string();
  assert(unsetenv("DSGB10_VISION_CACHE_TTL_S") == 0);
  constexpr uint32_t n = 3;
  std::vector<uint16_t> data(n * fe::kImageDim, 0x3f80), out;
  const size_t bytes = data.size() * sizeof(uint16_t);
  const uint64_t one = bytes + 256;
  const auto digest = fe::sha256(data.data(), bytes);
  const auto a = fe::sha256("A", 1), b = fe::sha256("B", 1), c = fe::sha256("C", 1);
  auto got = a, other = a;
  other.back() ^= 1;
  auto put = [&](VisionDisk& d, auto key) { return d.put(key, n, data, digest); };
  auto hit = [&](VisionDisk& d, auto key) {
    out.clear();
    got = {};
    assert(d.get(key, n, out, got) && out == data && got == digest);
  };
  auto miss = [&](VisionDisk& d, auto key) {
    out = {42};
    got = a;
    assert(!d.get(key, n, out, got) && out == std::vector<uint16_t>{42} && got == a);
  };

  assert(!VisionDisk("", one, "e").enabled());
  fs::create_directories(root / "project/.git");
  assert(!VisionDisk((root / "project/cache").string(), one, "e").enabled());
  assert(!fs::exists(root / "project/cache"));
  VisionDisk off(path, 0, "e");
  assert(!off.enabled() && !put(off, a) && !fs::exists(dir));
  miss(off, a);
  {
    VisionDisk tiny((root / "tiny").string(), bytes, "e");
    assert(tiny.enabled() && !put(tiny, a) && fs::is_empty(root / "tiny"));  // header counts too
  }
  fs::path file;
  {
    VisionDisk d(path, 2 * one, "e");
    assert(d.enabled() && mode(dir) == 0700);
    assert(!VisionDisk(path, one, "e").enabled());  // nonblocking directory lock
    assert(!d.put(a, 0, data, digest) && !d.put(a, n + 1, data, digest) && !d.put(a, n, data, b));
    assert(!d.put({}, n, data, digest));
    assert(put(d, a));
    file = fs::directory_iterator(dir)->path();
    assert(mode(file) == 0600 && fs::file_size(file) <= one);
    miss(d, other);
    assert(!d.get(a, n + 1, out, got));
    hit(d, a);
    assert(put(d, b));
    hit(d, a);
  }
  {
    VisionDisk d(path, 2 * one, "e");
    assert(put(d, c));  // last access to A persisted; evict B, not A
    miss(d, b);
    hit(d, c);
    hit(d, a);
  }
  {
    VisionDisk d(path, one, "e");  // shrink on restart
    miss(d, c);
    hit(d, a);
  }
  {
    VisionDisk d(path, one, "different weights");
    miss(d, a);
    assert(put(d, a) && !fs::exists(file));  // same budget across epochs
    hit(d, a);
  }
  {
    VisionDisk d(path, one, "e");
    miss(d, a);
    assert(put(d, a));
    const int fd = open(file.c_str(), O_WRONLY);
    assert(fd >= 0 && pwrite(fd, "x", 1, off_t(fs::file_size(file)) - 1) == 1 && close(fd) == 0);
    miss(d, a);  // correct shape, corrupted bf16 payload
    assert(put(d, a));
    fs::resize_file(file, 0);
    miss(d, a);
    assert(put(d, a));
  }
  age(file, 86401);
  assert(setenv("DSGB10_VISION_CACHE_TTL_S", "0", 1) == 0);
  {
    VisionDisk d(path, one, "e");
    hit(d, a);
  }
  age(file, 86401);
  assert(unsetenv("DSGB10_VISION_CACHE_TTL_S") == 0);
  {
    VisionDisk d(path, one, "e");
    miss(d, a);
    assert(!fs::exists(file) && put(d, a));
  }
  const auto part = file.string() + ".part";
  fs::rename(file, part);
  {
    VisionDisk d(path, one, "e");
    miss(d, a);
    assert(!fs::exists(part) && put(d, a));
  }

  const auto unrelated = dir / "notes";
  const auto original_size = fs::file_size(file);
  {
    VisionDisk d(path, one, "e");
    hit(d, a);
    fs::rename(file, unrelated);
    fs::create_symlink(unrelated, file);  // replace entry after startup
    miss(d, a);
    assert(put(d, b) && fs::is_symlink(file));
  }
  {
    VisionDisk d(path, one, "e");
    assert(d.enabled());
    miss(d, a);
    assert(!put(d, a) && fs::is_symlink(file));
    hit(d, b);
  }
  fs::remove(file);
  fs::create_hard_link(unrelated, file);
  {
    VisionDisk d(path, one, "e");
    miss(d, a);
    assert(!put(d, a) && fs::hard_link_count(unrelated) == 2);
  }
  fs::remove(file);
  fs::copy_file(unrelated, file);
  assert(chmod(file.c_str(), 0644) == 0);
  {
    VisionDisk d(path, one, "e");
    miss(d, a);
    assert(!put(d, a) && mode(file) == 0644);
  }
  assert(chmod(file.c_str(), 0600) == 0);
  fs::resize_file(file, 0);
  fs::resize_file(file, 512);  // unrelated private file even though the name matches exactly
  {
    VisionDisk d(path, one, "e");
    miss(d, a);
    assert(!put(d, a) && fs::file_size(file) == 512 && fs::file_size(unrelated) == original_size);
  }
  fs::create_directory_symlink(dir, root / "alias");
  assert(!VisionDisk((root / "alias").string() + "/", one, "e").enabled());
  assert(!VisionDisk((root / "alias/sub").string(), one, "e").enabled() && !fs::exists(dir / "sub"));
  assert(chmod(dir.c_str(), 0755) == 0);
  assert(!VisionDisk(path, one, "e").enabled() && mode(dir) == 0755);
  fs::remove_all(root);
  std::puts("vision disk tests passed");
}
