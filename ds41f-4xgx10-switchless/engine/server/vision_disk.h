// Optional single-threaded, Linux-local LRU of bf16 encoder outputs. No lease state on disk.
#pragma once

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "common/frontend_protocol.h"
#include "common/sha256.h"

namespace srv {

class VisionDisk {
  using Digest = std::array<uint8_t, 32>;
  static constexpr uint32_t kMagic = 0x31525644;  // DVR1, little endian
  static constexpr std::string_view kPrefix = "dsgb10-vision-v1-";
  static constexpr size_t kMaxFiles = 65536;
  static constexpr uint64_t kSecond = 1000000000;
  struct Header {
    uint32_t magic, rows;
    Digest key, digest;
  };
  static_assert(sizeof(Header) == 72);
  struct File {
    int fd = -1;
    ~File() { if (fd >= 0) close(fd); }
  } dir_;
  struct Entry {
    uint64_t used, bytes;
    dev_t dev;
    ino_t ino;
  };
  std::map<std::string, Entry> index_;
  std::set<std::pair<uint64_t, std::string>> lru_;
  uint64_t used_ = 0, limit_, ttl_ = 86400;
  Digest epoch_;
  bool warned_ = false;

  bool warn(const char* message) noexcept {
    if (!warned_) std::fprintf(stderr, "vision disk cache: %s\n", message);
    warned_ = true;
    return false;
  }
  bool disable() noexcept {
    if (dir_.fd >= 0) close(dir_.fd);
    dir_.fd = -1;
    return warn("disabled (check private directory, lock and storage)");
  }

  // The operator supplies a directory, never a filename. O_NOFOLLOW on the last component
  // alone would still allow symlinks in ancestors or a trailing slash to redirect writes.
  bool open_dir(const std::string& path) {
    const size_t last = path.find_last_not_of('/');
    if (last == path.npos || path.front() != '/' || path.find('\0') != path.npos) return false;
    dir_.fd = open(path.front() == '/' ? "/" : ".", O_PATH | O_DIRECTORY | O_CLOEXEC);
    if (dir_.fd < 0) return false;
    for (size_t i = 0; i <= last;) {
      i = path.find_first_not_of('/', i);
      const size_t end = path.find('/', i);
      const std::string part = path.substr(i, end - i);
      if (part == "." || part == ".." || part == ".git") return false;
      const bool leaf = end > last;
      if (leaf && mkdirat(dir_.fd, part.c_str(), 0700) != 0 && errno != EEXIST) return false;
      const int next = openat(dir_.fd, part.c_str(), O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC | (leaf ? O_RDONLY : O_PATH));
      if (next < 0) return false;
      close(dir_.fd);
      dir_.fd = next;
      struct stat git;
      if (fstatat(dir_.fd, ".git", &git, AT_SYMLINK_NOFOLLOW) == 0 || errno != ENOENT) return false;
      if (leaf) break;
      i = end + 1;
    }
    struct stat s;
    return fstat(dir_.fd, &s) == 0 && s.st_uid == geteuid() && (s.st_mode & 0777) == 0700 &&
           flock(dir_.fd, LOCK_EX | LOCK_NB) == 0;
  }

  static bool valid(const struct stat& s) {
    return S_ISREG(s.st_mode) && s.st_uid == geteuid() && s.st_nlink == 1 && (s.st_mode & 07777) == 0600;
  }
  static bool same(const struct stat& s, const Entry& e) {
    return valid(s) && s.st_dev == e.dev && s.st_ino == e.ino;
  }
  bool still_named(int fd, const std::string& path) const {
    struct stat a, b;
    return fstat(fd, &a) == 0 && fstatat(dir_.fd, path.c_str(), &b, AT_SYMLINK_NOFOLLOW) == 0 &&
           a.st_dev == b.st_dev && a.st_ino == b.st_ino;
  }
  static uint64_t ns(timespec t) { return uint64_t(t.tv_sec) * kSecond + t.tv_nsec; }
  static uint64_t now() {
    timespec t{};
    clock_gettime(CLOCK_REALTIME, &t);
    return ns(t);
  }
  // Use the same clock on put and get: kernel-assigned write mtimes may lag by a tick.
  static bool touch(int fd, uint64_t used) {
    const timespec times[] = {{0, UTIME_OMIT}, {time_t(used / kSecond), long(used % kSecond)}};
    return futimens(fd, times) == 0;
  }
  bool expired(uint64_t used) const {
    const uint64_t t = now();
    return used > t || (ttl_ && (t - used) / kSecond >= ttl_);
  }
  static bool shape(uint32_t rows) { return rows >= 3 && rows <= fe::kMaxImageRows; }
  static uint64_t size(uint32_t rows) { return sizeof(Header) + uint64_t(rows) * fe::kImageDim * sizeof(uint16_t); }
  Digest key(const Digest& source, uint32_t rows) const {
    struct Key { Digest epoch, source; uint32_t rows; } k{epoch_, source, rows};
    static_assert(sizeof(k) == 68);
    return fe::sha256(&k, sizeof k);
  }
  static std::string name(const Digest& key) {
    constexpr char hex[] = "0123456789abcdef";
    std::string s(kPrefix);
    for (uint8_t b : key) {
      s += hex[b >> 4];
      s += hex[b & 15];
    }
    return s;
  }

  void remember(const std::string& path, const struct stat& s) {
    const Entry e{ns(s.st_mtim), uint64_t(s.st_size), s.st_dev, s.st_ino};
    if (!index_.emplace(path, e).second) return;
    lru_.emplace(e.used, path);
    used_ += e.bytes;
  }
  bool discard(const std::string& path) {
    auto it = index_.find(path);
    if (it == index_.end()) return true;
    const Entry& e = it->second;
    struct stat s;
    if (fstatat(dir_.fd, path.c_str(), &s, AT_SYMLINK_NOFOLLOW) == 0) {
      if (same(s, e) && unlinkat(dir_.fd, path.c_str(), 0) != 0) return warn("eviction failed");
    } else if (errno != ENOENT) return warn("stat failed");
    used_ -= e.bytes;
    lru_.erase({e.used, path});
    index_.erase(it);
    return true;
  }
  bool trim(uint64_t incoming) {
    while (used_ > limit_ - incoming || index_.size() + (incoming != 0) > kMaxFiles) {
      const std::string oldest = lru_.begin()->second;
      if (!discard(oldest)) return false;
    }
    return true;
  }

  // Scan all epochs under the same lock/budget. Only claim private files whose header
  // identifies their exact name. Rehash the (potentially large) payload only on a hit.
  bool scan() {
    const int fd = openat(dir_.fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return false;
    std::unique_ptr<DIR, int (*)(DIR*)> stream(fdopendir(fd), closedir);
    if (!stream) { close(fd); return false; }
    for (;;) {
      errno = 0;
      auto* d = readdir(stream.get());
      if (!d) return errno == 0;
      const std::string path(d->d_name);
      const bool temp = path.ends_with(".part");
      if (!path.starts_with(kPrefix) || path.size() != kPrefix.size() + 64 + (temp ? 5 : 0) ||
          path.find_first_not_of("0123456789abcdef", kPrefix.size()) < kPrefix.size() + 64) continue;
      struct stat s;
      if (fstatat(dir_.fd, path.c_str(), &s, AT_SYMLINK_NOFOLLOW) != 0) return false;
      if (!valid(s) || s.st_size < off_t(sizeof(Header))) continue;
      File f{openat(dir_.fd, path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_NOATIME)};
      Header h;
      if (f.fd < 0 || fstat(f.fd, &s) != 0 || !valid(s) || read(f.fd, &h, sizeof h) != sizeof h) return false;
      if (h.magic != kMagic || path != name(h.key) + (temp ? ".part" : "")) continue;
      remember(path, s);
      if (temp || !shape(h.rows) || size(h.rows) != uint64_t(s.st_size) || expired(ns(s.st_mtim))) {
        if (!discard(path)) return false;
      } else if (!trim(0)) return false;
    }
  }

 public:
  VisionDisk(const std::string& directory, uint64_t max_bytes, const std::string& epoch) noexcept
      : limit_(max_bytes), epoch_(fe::sha256(epoch.data(), epoch.size())) {
    if (directory.empty() || !max_bytes) return;
    if (const char* p = std::getenv("DSGB10_VISION_CACHE_TTL_S")) {
      uint64_t seconds = 0;
      const auto end = p + std::strlen(p);
      const auto result = std::from_chars(p, end, seconds);
      if (result.ec == std::errc{} && result.ptr == end) ttl_ = seconds;  // zero: no idle expiry
    }
    try {
      if (!open_dir(directory) || !scan()) disable();
    } catch (...) { disable(); }
  }
  VisionDisk(const VisionDisk&) = delete;
  VisionDisk& operator=(const VisionDisk&) = delete;
  bool enabled() const noexcept { return dir_.fd >= 0; }

  bool get(const Digest& source, uint32_t rows, std::vector<uint16_t>& out, Digest& rows_digest) noexcept try {
    if (!enabled() || !shape(rows) || source == Digest{}) return false;
    const Digest k = key(source, rows);
    const std::string path = name(k);
    auto it = index_.find(path);
    if (it == index_.end()) return false;
    Entry& e = it->second;
    File f{openat(dir_.fd, path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    struct stat s;
    Header h;
    if (f.fd < 0 || fstat(f.fd, &s) != 0) return warn("cannot open entry");
    if (!same(s, e) || uint64_t(s.st_size) != size(rows) || expired(ns(s.st_mtim)) ||
        read(f.fd, &h, sizeof h) != sizeof h || h.magic != kMagic || h.key != k || h.rows != rows) {
      discard(path);
      return false;
    }
    std::vector<uint16_t> data(rows * fe::kImageDim);
    const size_t bytes = data.size() * sizeof(uint16_t);
    if (read(f.fd, data.data(), bytes) != ssize_t(bytes) || fe::sha256(data.data(), bytes) != h.digest) {
      discard(path);
      return warn("invalid rows; treating as miss");
    }
    lru_.erase({e.used, path});
    e.used = now();
    lru_.emplace(e.used, path);
    if (!touch(f.fd, e.used)) warn("could not persist access time");
    out.swap(data);
    rows_digest = h.digest;
    return true;
  } catch (...) { return disable(); }

  bool put(const Digest& source, uint32_t rows, const std::vector<uint16_t>& data, const Digest& rows_digest) noexcept try {
    if (!enabled() || !shape(rows) || source == Digest{} || size(rows) > limit_ || data.size() != rows * fe::kImageDim)
      return false;
    const size_t bytes = data.size() * sizeof(uint16_t);
    if (fe::sha256(data.data(), bytes) != rows_digest) return false;
    const Header h{kMagic, rows, key(source, rows), rows_digest};
    const std::string path = name(h.key), tmp = path + ".part";
    struct stat s;
    // Never evict other keys for a known naming conflict. Only replace entries we own.
    if (!discard(path) || fstatat(dir_.fd, path.c_str(), &s, AT_SYMLINK_NOFOLLOW) == 0 || errno != ENOENT ||
        !trim(size(rows))) return false;
    File f{openat(dir_.fd, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600)};
    if (f.fd < 0) return warn("cannot create temporary file");
    if (write(f.fd, &h, sizeof h) != sizeof h || write(f.fd, data.data(), bytes) != ssize_t(bytes) ||
        !touch(f.fd, now()) || fdatasync(f.fd) != 0 || fstat(f.fd, &s) != 0 || !valid(s) || !still_named(f.fd, tmp) ||
        renameat2(dir_.fd, tmp.c_str(), dir_.fd, path.c_str(), RENAME_NOREPLACE) != 0) {
      if (still_named(f.fd, tmp)) unlinkat(dir_.fd, tmp.c_str(), 0);
      return warn("write failed");
    }
    remember(path, s);
    return true;
  } catch (...) { return disable(); }
};

}  // namespace srv
