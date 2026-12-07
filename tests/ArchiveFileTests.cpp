#include "common/amprPack.h"
#include "common/file.h"
#include "common/archive.h"
#include "common/stringUtils.h"
#include "ArchiveTestFixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <zarchive/zarchivecommon.h>

#if !defined(_WIN32) || defined(_GLIBCXX_GCC_GTHR_POSIX_H)
#include <pthread.h>
#endif

namespace {

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "ArchiveFileTests: failed: %s\n", text);
    std::abort();
  }
}

class TempDirectory {
public:
  TempDirectory() {
    const auto unique =
        std::chrono::steady_clock::now().time_since_epoch().count();
    m_path = std::filesystem::temp_directory_path() /
             ("kyty_zarchive_test_!_" + std::to_string(unique));
    Check(std::filesystem::create_directories(m_path),
          "create temporary directory");
  }

  ~TempDirectory() {
    std::error_code error;
    std::filesystem::remove_all(m_path, error);
  }

  [[nodiscard]] const std::filesystem::path &Path() const { return m_path; }

  KYTY_CLASS_NO_COPY(TempDirectory);

private:
  std::filesystem::path m_path;
};

template <typename T>
void SetValue(std::vector<std::byte> &bytes, size_t offset, T value) {
  value = _ZARCHIVE::_store(value);
  Check(offset <= bytes.size() && sizeof(value) <= bytes.size() - offset,
        "patch lies inside fixture");
  std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

void SetMemberNameOffset(std::vector<std::byte> &bytes,
                         const _ZARCHIVE::Footer &footer, uint32_t name_offset) {
  const auto entry_offset = footer.sectionFileTree.offset + sizeof(_ZARCHIVE::FileDirectoryEntry);
  uint32_t original = 0;
  std::memcpy(&original, bytes.data() + entry_offset, sizeof(original));
  SetValue(bytes, entry_offset, (_ZARCHIVE::_load(original) & 0x80000000u) | name_offset);
}

template <typename Edit>
std::filesystem::path MutateArchive(const std::filesystem::path &source,
                                   const char *name, Edit edit) {
  Common::File input(source, Common::File::Mode::Read);
  auto bytes = input.ReadWholeBuffer();
  _ZARCHIVE::Footer footer{};
  Check(bytes.size() >= sizeof(footer), "fixture has a footer");
  std::memcpy(&footer, bytes.data() + bytes.size() - sizeof(footer), sizeof(footer));
  _ZARCHIVE::Footer::Deserialize(&footer, &footer);
  edit(bytes, footer);
  _ZARCHIVE::Footer::Serialize(&footer, &footer);
  std::memcpy(bytes.data() + bytes.size() - sizeof(footer), &footer, sizeof(footer));
  const auto destination = source.parent_path() / name;
  Common::File output;
  Check(output.Create(destination), "create malformed archive fixture");
  uint32_t written = 0;
  output.Write(bytes.data(), static_cast<uint32_t>(bytes.size()), &written);
  Check(written == bytes.size(), "write malformed archive fixture");
  return destination;
}

void CheckMalformedArchives(const std::filesystem::path &source,
                            const std::vector<uint8_t> &payload) {
  const auto bad_name = MutateArchive(source, "bad-name.zar", [](auto &bytes, auto &footer) {
    SetMemberNameOffset(bytes, footer, static_cast<uint32_t>(footer.sectionNames.size));
  });
  Check(!Common::OpenArchive(bad_name), "reject name offset at the end of name table");

  const auto bad_length = MutateArchive(source, "bad-length.zar", [](auto &bytes, auto &footer) {
    SetMemberNameOffset(bytes, footer, static_cast<uint32_t>(footer.sectionNames.size - 1));
    bytes[footer.sectionNames.offset + footer.sectionNames.size - 1] = std::byte{0x80};
  });
  Check(!Common::OpenArchive(bad_length), "reject truncated extended name length");

  const auto bad_children = MutateArchive(source, "bad-children.zar", [](auto &bytes, auto &footer) {
    SetValue(bytes, footer.sectionFileTree.offset + sizeof(uint32_t), UINT32_MAX);
  });
  Check(!Common::OpenArchive(bad_children), "reject invalid directory children without throwing");

  const auto bad_range = MutateArchive(source, "bad-range.zar", [](auto &, auto &footer) {
    footer.sectionCompressedData.offset = std::numeric_limits<uint64_t>::max();
  });
  Check(!Common::OpenArchive(bad_range), "reject overflowing footer section range");

  const auto truncated = source.parent_path() / "truncated.zar";
  Check(std::filesystem::copy_file(source, truncated), "copy truncated archive fixture");
  std::filesystem::resize_file(truncated, std::filesystem::file_size(truncated) - 1);
  Check(!Common::OpenArchive(truncated), "reject missing footer byte");

  const auto corrupted = MutateArchive(source, "corrupt-data.zar", [](auto &bytes, auto &footer) {
    _ZARCHIVE::CompressionOffsetRecord record{};
    std::memcpy(&record, bytes.data() + footer.sectionOffsetRecords.offset, sizeof(record));
    _ZARCHIVE::CompressionOffsetRecord::Deserialize(&record, 1, &record);
    const auto second_block = footer.sectionCompressedData.offset + record.baseOffset + record.size[0] + 1;
    std::fill_n(bytes.data() + second_block, record.size[1] + 1, std::byte{});
  });
  Common::File damaged(Common::MakeArchivePath(corrupted, "assets/subdir/data.bin"),
                       Common::File::Mode::Read);
  Check(!damaged.IsInvalid(), "open archive with damaged compressed data");
  std::vector<uint8_t> bytes(payload.size());
  uint32_t read = 0;
  damaged.Read(bytes.data(), static_cast<uint32_t>(bytes.size()), &read);
  Check(read > 0 && read < 64 * 1024 && damaged.Tell() == read &&
            std::equal(bytes.begin(), bytes.begin() + read, payload.begin()),
        "report the valid prefix before a corrupt compressed block");
  Check(damaged.Seek(2 * 64 * 1024), "seek past corrupt compressed block");
  damaged.Read(bytes.data(), 97, &read);
  Check(read == 97 && std::equal(bytes.begin(), bytes.begin() + read,
                                 payload.begin() + 2 * 64 * 1024),
        "recover by reading an unaffected compressed block");
}

void WriteHostFile(const std::filesystem::path &path, const void *data, size_t size) {
  std::ofstream stream(path, std::ios::binary);
  stream.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
  Check(stream.good(), "write pack source file");
}

void CheckPackArchive(const std::filesystem::path &root, const std::vector<uint8_t> &payload) {
  const auto source = root / "pack-source";
  const auto unicode = Common::PathFromUtf8(ArchiveTests::UnicodeFilename);
  std::error_code error;
  Check(std::filesystem::create_directories(source / "assets/subdir", error) &&
            std::filesystem::create_directories(source / "empty", error),
        "create pack source tree");
  WriteHostFile(source / "eboot.bin", ArchiveTests::Eboot.data(), ArchiveTests::Eboot.size());
  WriteHostFile(source / "assets/subdir/data.bin", payload.data(), payload.size());
  WriteHostFile(source / unicode, nullptr, 0);
  uint64_t expected = ArchiveTests::Eboot.size() + payload.size();
#if !defined(_WIN32)
  std::filesystem::create_directory_symlink("assets", source / "linked", error);
  Check(!error, "link a pack source directory");
  expected += payload.size();
#endif

  const auto archive = root / "packed.zar";
  uint64_t done = 0;
  uint64_t total = 0;
  Check(Common::PackArchive(source, archive,
                            [&](uint64_t packed, uint64_t size) {
                              done = packed;
                              total = size;
                              return true;
                            }),
        "pack a host directory");
  Check(done == expected && total == expected, "report every packed byte");

  const auto packed = Common::MakeArchivePath(archive);
  const auto check_payload = [&](const std::filesystem::path &member) {
    Common::File file(packed / member, Common::File::Mode::Read);
    const auto data = file.ReadWholeBuffer();
    Check(data.size() == payload.size() &&
              std::memcmp(data.data(), payload.data(), payload.size()) == 0,
          "round-trip packed file contents");
  };
  check_payload("assets/subdir/data.bin");
#if !defined(_WIN32)
  check_payload("linked/subdir/data.bin");
#endif
  const auto empty_file = Common::File::GetInfo(packed / unicode);
  Check(empty_file && empty_file->is_file && empty_file->size == 0 &&
            Common::File::IsDirectoryExisting(packed / "empty"),
        "keep empty files and directories");

  const auto failed = root / "failed.zar";
  const auto rejected = [&](const std::filesystem::path &directory, bool proceed) {
    return !Common::PackArchive(directory, failed, [=](uint64_t, uint64_t) { return proceed; }) &&
           !std::filesystem::exists(failed, error);
  };
  Check(rejected(source, false), "cancelling removes the partial archive");
  Check(rejected(root / "missing", true), "reject a missing source directory");
#if defined(__linux__)
  // Archive names compare case-insensitively, so such a folder cannot be packed faithfully.
  WriteHostFile(source / "EBOOT.BIN", nullptr, 0);
  Check(rejected(source, true), "reject names that differ only in case");
#endif
}

#if !defined(_WIN32) || defined(_GLIBCXX_GCC_GTHR_POSIX_H)
void CheckCancellation(const std::filesystem::path &path,
                       const std::vector<uint8_t> &payload) {
  // Keep the file and destination on the parent thread: cancellation must only release the
  // reader thread's request and staging buffer after the worker has finished using them.
  struct CancelledRead {
    Common::File file;
    std::vector<uint8_t> data;
    std::atomic_bool ready = false;
    std::atomic_bool start = false;
    uint32_t bytes = 0;
  } read;
  Check(read.file.Open(path, Common::File::Mode::Read), "open cancellation fixture");
  read.data.resize(payload.size());
  pthread_t thread;
  Check(pthread_create(&thread, nullptr, [](void *opaque) -> void * {
    auto &read = *static_cast<CancelledRead *>(opaque);
    read.ready = true;
    while (!read.start.load()) {}
    read.file.Read(read.data.data(), static_cast<uint32_t>(read.data.size()), &read.bytes);
    pthread_testcancel();
    return nullptr;
  }, &read) == 0, "start cancellable archive reader");
  while (!read.ready.load()) {}
  Check(pthread_cancel(thread) == 0, "queue cancellation before the archive worker wait");
  read.start = true;
  void *result = nullptr;
  Check(pthread_join(thread, &result) == 0 && result == PTHREAD_CANCELED,
        "restore cancellation after the archive read");
  Check(read.bytes == payload.size() && read.data == payload,
        "finish worker reads and copies before releasing a cancelled caller");

  int previous = PTHREAD_CANCEL_ENABLE;
  int observed = PTHREAD_CANCEL_ENABLE;
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &previous);
  read.file.Seek(0);
  read.file.Read(read.data.data(), 97, &read.bytes);
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &observed);
  pthread_setcancelstate(previous, nullptr);
  Check(observed == PTHREAD_CANCEL_DISABLE && read.bytes == 97,
        "preserve a caller's disabled cancellation state");
}
#endif

} // namespace

void CheckAmprPack(const std::filesystem::path &root) {
  const auto dir = root / "ampr_pack_test";
  std::filesystem::create_directories(dir);

  auto wr16 = [](std::vector<uint8_t> &buf, size_t off, uint16_t v) {
    buf[off + 0] = static_cast<uint8_t>(v & 0xFF);
    buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFF);
  };
  auto wr32 = [](std::vector<uint8_t> &buf, size_t off, uint32_t v) {
    for (size_t i = 0; i < 4; ++i) {
      buf[off + i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFF);
    }
  };
  auto wr64 = [](std::vector<uint8_t> &buf, size_t off, uint64_t v) {
    for (size_t i = 0; i < 8; ++i) {
      buf[off + i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFF);
    }
  };
  auto crc32 = [](const uint8_t *data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
      crc ^= data[i];
      for (int k = 0; k < 8; ++k) {
        crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320u : (crc >> 1);
      }
    }
    return crc ^ 0xFFFFFFFFu;
  };
  auto fnv1a64 = [](std::string_view text) {
    uint64_t h = 14695981039346656037ull;
    for (char c : text) {
      h ^= static_cast<uint8_t>(c);
      h *= 1099511628211ull;
    }
    return h;
  };
  auto make_zstd_rle_frame = [](uint8_t byte_val, size_t len) {
    // Valid RFC 8878 zstd frame with RLE blocks (exercises ZSTD_decompressDCtx).
    std::vector<uint8_t> out;
    out.reserve(32);
    out.push_back(0x28);
    out.push_back(0xB5);
    out.push_back(0x2F);
    out.push_back(0xFD);
    out.push_back(0xA0); // Single_Segment_Flag=1, FCS=4 bytes
    for (int i = 0; i < 4; ++i) {
      out.push_back(static_cast<uint8_t>((len >> (i * 8)) & 0xFF));
    }
    size_t pos = 0;
    while (pos < len) {
      const size_t block = std::min<size_t>(128 * 1024, len - pos);
      const bool last = (pos + block == len);
      // Block_Type = 1 (RLE_Block) -> bits 1..2 = 01 -> value 2
      const uint32_t hdr = (static_cast<uint32_t>(block) << 3) | 2u | (last ? 1u : 0u);
      out.push_back(static_cast<uint8_t>(hdr & 0xFF));
      out.push_back(static_cast<uint8_t>((hdr >> 8) & 0xFF));
      out.push_back(static_cast<uint8_t>((hdr >> 16) & 0xFF));
      out.push_back(byte_val);
      pos += block;
    }
    return out;
  };

  constexpr size_t CHUNK_SZ = 256 * 1024;
  // Build a 600 KiB file (3 chunks: chunk0 raw on vol0, chunk1 zstd-RLE on vol1, chunk2 zstd-RLE on vol0)
  // plus a small file in a nested directory.
  const size_t big_size = 600 * 1024;
  std::vector<uint8_t> big_data(big_size);
  for (size_t i = 0; i < CHUNK_SZ; ++i) {
    big_data[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
  }
  std::fill(big_data.begin() + CHUNK_SZ, big_data.begin() + 2 * CHUNK_SZ, uint8_t{0x5A});
  std::fill(big_data.begin() + 2 * CHUNK_SZ, big_data.end(), uint8_t{0xC3});
  const std::string small_text = "ampr_small_payload";

  std::vector<uint8_t> vol0;
  std::vector<uint8_t> vol1;

  auto encode_chunk = [&](uint32_t vol, uint32_t codec, const uint8_t *src, size_t logical_len) {
    auto &vbuf = (vol == 0) ? vol0 : vol1;
    const uint32_t offset = static_cast<uint32_t>(vbuf.size());
    std::vector<uint8_t> encoded;
    if (codec == 0) {
      encoded.assign(src, src + logical_len);
    } else {
      encoded = make_zstd_rle_frame(src[0], logical_len);
    }
    vbuf.insert(vbuf.end(), encoded.begin(), encoded.end());
    const uint64_t stored_m1 = static_cast<uint64_t>(encoded.size() - 1);
    return (static_cast<uint64_t>(codec) << 62) | (stored_m1 << 44) |
           (static_cast<uint64_t>(vol) << 32) | static_cast<uint64_t>(offset);
  };

  std::vector<uint64_t> chunks;
  chunks.push_back(encode_chunk(0, 0, big_data.data(), CHUNK_SZ));
  chunks.push_back(encode_chunk(1, 1, big_data.data() + CHUNK_SZ, CHUNK_SZ));
  chunks.push_back(encode_chunk(0, 1, big_data.data() + 2 * CHUNK_SZ, big_size - 2 * CHUNK_SZ));
  chunks.push_back(encode_chunk(1, 0, reinterpret_cast<const uint8_t *>(small_text.data()),
                                small_text.size()));
  chunks.push_back(encode_chunk(1, 0, reinterpret_cast<const uint8_t *>(small_text.data()),
                                small_text.size()));
  chunks.push_back(encode_chunk(1, 0, reinterpret_cast<const uint8_t *>(small_text.data()),
                                small_text.size()));

  WriteHostFile(dir / "ampr_zstd-000.pak", vol0.data(), vol0.size());
  WriteHostFile(dir / "ampr_zstd-001.pak", vol1.data(), vol1.size());

  struct FileMeta {
    std::string path;
    uint64_t hash;
    uint64_t size;
    uint32_t first_chunk;
    uint32_t path_off;
  };
  std::vector<FileMeta> files = {
      {"assets/big.bin", fnv1a64("assets/big.bin"), big_size, 0, 0},
      {"assets/sub/small.txt", fnv1a64("assets/sub/small.txt"), small_text.size(), 3, 0},
      {"Foo", fnv1a64("Foo"), small_text.size(), 4, 0},
      {"foo/bar", fnv1a64("foo/bar"), small_text.size(), 5, 0},
  };
  std::sort(files.begin(), files.end(),
            [](const FileMeta &a, const FileMeta &b) { return a.hash < b.hash; });
  std::vector<uint8_t> strings;
  for (auto &f : files) {
    f.path_off = static_cast<uint32_t>(strings.size());
    strings.insert(strings.end(), f.path.begin(), f.path.end());
  }

  const uint64_t files_off = 128;
  const uint64_t chunks_off = files_off + files.size() * 32;
  const uint64_t volumes_off = chunks_off + chunks.size() * 8;
  const uint64_t strings_off = volumes_off + 2 * 8;
  const uint64_t total_size = strings_off + strings.size();
  std::vector<uint8_t> idx(total_size, 0);
  std::memcpy(idx.data(), "AMPRZPK1", 8);
  wr32(idx, 8, 1);
  wr32(idx, 12, 128);
  idx[16] = 18;
  wr32(idx, 20, 2);
  wr64(idx, 40, files.size());
  wr64(idx, 48, chunks.size());
  wr64(idx, 56, files_off);
  wr64(idx, 64, chunks_off);
  wr64(idx, 72, volumes_off);
  wr64(idx, 80, strings_off);
  wr64(idx, 88, strings.size());

  for (size_t i = 0; i < files.size(); ++i) {
    const size_t off = files_off + i * 32;
    wr64(idx, off, files[i].hash);
    wr64(idx, off + 8, files[i].size);
    wr32(idx, off + 16, files[i].first_chunk);
    wr32(idx, off + 20, files[i].path_off);
    wr16(idx, off + 24, static_cast<uint16_t>(files[i].path.size()));
  }
  for (size_t i = 0; i < chunks.size(); ++i) {
    wr64(idx, chunks_off + i * 8, chunks[i]);
  }
  wr64(idx, volumes_off, vol0.size());
  wr64(idx, volumes_off + 8, vol1.size());
  std::memcpy(idx.data() + strings_off, strings.data(), strings.size());

  const uint32_t body_crc = crc32(idx.data() + 128, total_size - 128);
  const uint32_t hdr_crc = crc32(idx.data(), 128);
  wr32(idx, 112, body_crc);
  wr32(idx, 116, hdr_crc);

  const auto index_path = dir / "ampr_zstd.index";
  WriteHostFile(index_path, idx.data(), idx.size());

  auto pack = Common::AmprPack::Open(index_path);
  Check(pack != nullptr, "open valid ampr_zstd.index");
  Check(Common::AmprPack::Open(index_path) == pack, "AmprPack::Open reuses cached instance");
  Check(pack->IsDir("assets") && pack->IsDir("assets/sub") && !pack->IsDir("assets/big.bin"),
        "ampr pack directory detection");
  Check(pack->IsDir("Assets/Sub") && pack->Find("ASSETS/SUB/SMALL.TXT").has_value(),
        "ampr pack case-insensitive fallback");
  const auto foo_dir_info = Common::GetArchiveInfo(Common::MakeArchivePath(index_path, "foo"));
  Check(foo_dir_info.has_value() && !foo_dir_info->is_file,
        "exact-case directory takes priority over case-insensitive file");
  const auto foo_file_info = Common::GetArchiveInfo(Common::MakeArchivePath(index_path, "Foo"));
  Check(foo_file_info.has_value() && foo_file_info->is_file,
        "exact-case file resolves as file");
  const auto sub_entries = pack->List("Assets/Sub");
  Check(sub_entries.size() == 1 && sub_entries[0].name == "small.txt" && sub_entries[0].is_file,
        "ampr pack directory listing");

  // Small sequential reads across chunk boundaries (exercises LRU cache hits).
  const auto big_archive_path = Common::MakeArchivePath(index_path, "assets/big.bin");
  Common::File f(big_archive_path, Common::File::Mode::Read);
  Check(!f.IsInvalid() && f.Size() == big_size, "open ampr pack member via Common::File");
  std::vector<uint8_t> readback(big_size);
  for (size_t pos = 0; pos < big_size;) {
    const uint32_t step = static_cast<uint32_t>(std::min<size_t>(4096, big_size - pos));
    uint32_t got = 0;
    f.Read(readback.data() + pos, step, &got);
    Check(got == step, "ampr sequential small read returned exact byte count");
    pos += got;
  }
  Check(std::memcmp(readback.data(), big_data.data(), big_size) == 0,
        "ampr sequential small reads match payload");

  // Multi-threaded concurrent reads across chunks and volumes.
  std::vector<std::thread> workers;
  for (int t = 0; t < 8; ++t) {
    workers.emplace_back([&, t] {
      Common::File tf(big_archive_path, Common::File::Mode::Read);
      Check(!tf.IsInvalid(), "worker open ampr member");
      std::vector<uint8_t> slice(65536);
      for (int iter = 0; iter < 16; ++iter) {
        const size_t off = ((t * 7 + iter * 13) * 16384) % (big_size - slice.size());
        Check(tf.Seek(off), "worker seek");
        uint32_t got = 0;
        tf.Read(slice.data(), static_cast<uint32_t>(slice.size()), &got);
        Check(got == slice.size(), "worker read exact size");
        Check(std::memcmp(slice.data(), big_data.data() + off, slice.size()) == 0,
              "worker read matches payload");
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }
}

int main() {
  TempDirectory temporary;
  const auto archive_path =
      temporary.Path() / std::filesystem::path(u8"game-テスト.zar");

  std::vector<uint8_t> payload(3 * 1024 * 1024 + 37);
  for (size_t index = 0; index < payload.size(); index++) {
    payload[index] = static_cast<uint8_t>((index * 37 + 11) & 0xff);
  }
  Check(ArchiveTests::CreateArchive(archive_path, payload), "create archive fixture");

  const auto native_file = Common::File::GetInfo(archive_path);
  const auto native_directory = Common::File::GetInfo(temporary.Path() / "");
  Check(native_file && native_file->is_file &&
            native_file->size == std::filesystem::file_size(archive_path),
        "query native file type and size together");
  Check(native_directory && !native_directory->is_file && native_directory->size == 0,
        "query native directory with trailing separator");
  Check(!Common::File::GetInfo(archive_path / "") && Common::File::Size(archive_path / "") == 0 &&
            !Common::File::GetInfo(temporary.Path() / "missing.bin"),
        "reject missing native paths and files with a trailing separator");

  const auto root = Common::MakeArchivePath(archive_path);
  auto reader_pin = Common::OpenArchive(archive_path);
  Check(reader_pin && Common::OpenArchive(root) == reader_pin,
        "mounted archive pin reuses the same reader and index");
  const auto archive_file = Common::File::GetInfo(root / "assets/subdir/data.bin");
  const auto archive_directory = Common::File::GetInfo(root / "assets/");
  Check(archive_file && archive_file->is_file && archive_file->size == payload.size(),
        "query archive member type and size together");
  const auto host_times = Common::File::GetTimes(archive_path);
  const auto member_times = Common::File::GetTimes(root / "assets/subdir/data.bin");
  Check(host_times && member_times && member_times->write_ns == host_times->write_ns,
        "archive members report the host archive time");
  Check(archive_directory && !archive_directory->is_file && archive_directory->size == 0 &&
            !Common::File::GetInfo(root / "missing.bin"),
        "distinguish archive directories from missing members");
  Check(Common::IsSupportedArchive(archive_path) &&
            Common::IsSupportedArchive("GAME.ZAR") &&
            !Common::IsSupportedArchive("game.zip"),
        "select an archive backend by supported extension");
  Check(!Common::IsArchivePath(temporary.Path() / "ordinary!" / "asset.bin"),
        "ordinary host paths with exclamation marks stay host paths");
  Check(Common::IsArchivePath(root), "recognize virtual archive root");
  Check(Common::GetArchiveHostPath(root) == archive_path,
        "recover host archive path");
  Check(Common::File::IsDirectoryExisting(root), "find archive root directory");
  Check(Common::File::IsFileExisting(root / "EBOOT.BIN"),
        "lookup is case insensitive");
  Check(!Common::File::IsFileExisting(root / "missing.bin"),
        "reject missing member");
  Check(Common::IsArchivePath(root / "../outside.bin"),
        "retain archive classification for invalid traversal");
  Check(!Common::File::IsFileExisting(root / "../outside.bin"),
        "reject leading parent traversal");
  Check(Common::File::IsFileExisting(root / "assets/../eboot.bin"),
        "normalize internal parent traversal");
  Check(Common::File::IsFileExisting(root / ArchiveTests::LongFilename),
        "decode extended-length archive names");
  Check(Common::File::IsFileExisting(root / Common::PathFromUtf8(ArchiveTests::UnicodeFilename)),
        "lookup Unicode archive member");

  const auto entries = Common::File::GetDirEntries(root);
  Check(std::ranges::any_of(entries,
                            [](const auto &entry) {
                              return entry.is_file && entry.name == "eboot.bin";
                            }),
        "enumerate root file");
  Check(std::ranges::any_of(entries,
                            [](const auto &entry) {
                              return !entry.is_file && entry.name == "assets";
                            }),
        "enumerate root directory");
  Check(std::ranges::any_of(entries, [](const auto &entry) {
          return entry.is_file && entry.name == ArchiveTests::UnicodeFilename;
        }), "enumerate Unicode member names as UTF-8");

  const auto data_path = root / "assets/subdir/data.bin";
  Check(Common::File::Size(data_path) == payload.size(), "report member size");
  Common::File file(data_path, Common::File::Mode::Read);
  Check(!file.IsInvalid() && file.GetTimes() && file.GetTimes()->write_ns == host_times->write_ns,
        "open archive member reports the host archive time");
  Check(file.Remaining() == payload.size(), "report initial remaining bytes");
  Check(file.Seek(64 * 1024 - 19), "seek before compression block boundary");
  std::vector<uint8_t> slice(97);
  uint32_t bytes_read = 0;
  file.Read(slice.data(), static_cast<uint32_t>(slice.size()), &bytes_read);
  Check(bytes_read == slice.size(), "read across compression block boundary");
  Check(
      std::equal(slice.begin(), slice.end(), payload.begin() + 64 * 1024 - 19),
      "preserve data across compression block boundary");

  Check(file.Seek(payload.size() - 9), "seek near member end");
  file.Read(slice.data(), static_cast<uint32_t>(slice.size()), &bytes_read);
  Check(bytes_read == 9, "truncate read at member end");
  Check(file.IsEOF(), "report member end of file");
  Check(file.Seek(payload.size() + 100), "allow seek past member end");
  Check(file.Remaining() == 0, "report no bytes remaining past member end");
  file.Read(slice.data(), static_cast<uint32_t>(slice.size()), &bytes_read);
  Check(bytes_read == 0, "read past member end returns no data");

  Check(file.Seek(0), "seek to member start");
  std::vector<uint8_t> full(payload.size());
  file.Read(full.data(), static_cast<uint32_t>(full.size()), &bytes_read);
  Check(bytes_read == full.size(), "read a multi-chunk member");
  Check(full == payload, "preserve a multi-chunk member");

  std::atomic_bool concurrent_reads_ok = true;
  std::vector<std::thread> readers;
  for (uint32_t worker = 0; worker < 8; worker++) {
    readers.emplace_back([&, worker] {
      Common::File concurrent_file(data_path, Common::File::Mode::Read);
      std::array<uint8_t, 4096> concurrent_data{};
      for (uint32_t iteration = 0; iteration < 16; iteration++) {
        const auto offset =
            static_cast<size_t>(worker * 7919 + iteration * 12347) %
            (payload.size() - concurrent_data.size());
        uint32_t concurrent_bytes_read = 0;
        if (concurrent_file.IsInvalid() || !concurrent_file.Seek(offset)) {
          concurrent_reads_ok = false;
          return;
        }
        concurrent_file.Read(concurrent_data.data(), concurrent_data.size(),
                             &concurrent_bytes_read);
        if (concurrent_bytes_read != concurrent_data.size() ||
            !std::equal(concurrent_data.begin(), concurrent_data.end(),
                        payload.begin() +
                            static_cast<std::ptrdiff_t>(offset))) {
          concurrent_reads_ok = false;
          return;
        }
      }
    });
  }
  for (auto &reader : readers) {
    reader.join();
  }
  Check(concurrent_reads_ok, "read concurrently through independent file handles");

#if !defined(_WIN32) || defined(_GLIBCXX_GCC_GTHR_POSIX_H)
  CheckCancellation(data_path, payload);
#endif

#if !defined(_WIN32)
  // Guest threads have much smaller stacks than std::thread's default stack.
  pthread_attr_t attributes;
  Check(pthread_attr_init(&attributes) == 0 &&
            pthread_attr_setstacksize(&attributes, 64 * 1024) == 0,
        "configure a guest-sized stack");
  struct SmallStackRead {
    const std::filesystem::path &path;
    const std::vector<uint8_t> &expected;
    bool passed = false;
  } small_stack{data_path, payload};
  pthread_t thread;
  Check(pthread_create(&thread, &attributes, [](void *opaque) -> void * {
    auto &test = *static_cast<SmallStackRead *>(opaque);
    Common::File input(test.path, Common::File::Mode::Read);
    auto data = input.ReadWholeBuffer();
    test.passed = data.size() == test.expected.size() &&
                  std::memcmp(data.data(), test.expected.data(), data.size()) == 0;
    return nullptr;
  }, &small_stack) == 0, "start guest-sized-stack reader");
  pthread_attr_destroy(&attributes);
  Check(pthread_join(thread, nullptr) == 0 && small_stack.passed,
        "decompress a multi-block file on a guest-sized stack");
#endif

  Common::File metadata(root / "sce_sys/param.json", Common::File::Mode::Read);
  const auto metadata_data = metadata.ReadWholeBuffer();
  const std::string metadata_text(
      reinterpret_cast<const char *>(metadata_data.data()),
      metadata_data.size());
  Check(metadata_text.find("Archive Test") != std::string::npos,
        "read metadata member");

  Common::File writable;
  Check(!writable.Open(data_path, Common::File::Mode::ReadWrite),
        "reject writable member open");
  Check(!Common::File::DeleteFile(data_path), "reject member deletion");
  Check(!Common::File::CreateDirectory(root / "new-dir"),
        "reject member directory creation");
  Check(!file.Truncate(0) && !file.Unlink(), "reject descriptor mutations");
  const auto host_file = temporary.Path() / "host.bin";
  Common::File host_fixture;
  Check(host_fixture.Create(host_file), "create host mutation fixture");
  host_fixture.Close();
  Check(!Common::File::RenameFile(data_path, host_file) &&
            !Common::File::RenameFile(host_file, data_path),
        "reject rename operations involving archives");

  CheckMalformedArchives(archive_path, payload);

  file.Close();
  metadata.Close();
  Check(Common::OpenArchive(archive_path) == reader_pin,
        "mount pin retains the archive reader after the last member closes");
  reader_pin.reset();
  std::error_code remove_error;
  Check(std::filesystem::remove(archive_path, remove_error) && !remove_error,
        "release archive handle after the final reader closes");
  const std::array<uint8_t, 3> replacement{42, 7, 19};
  Check(ArchiveTests::CreateArchive(archive_path, replacement), "replace a closed archive");
  Common::File replaced(data_path, Common::File::Mode::Read);
  const auto replaced_data = replaced.ReadWholeBuffer();
  Check(replaced_data.size() == replacement.size() &&
            std::memcmp(replaced_data.data(), replacement.data(), replacement.size()) == 0,
        "reopening after the final reader closes sees replacement contents");

  CheckPackArchive(temporary.Path(), payload);
  CheckAmprPack(temporary.Path());

  std::printf("ArchiveFileTests: all cases passed\n");
  return 0;
}
