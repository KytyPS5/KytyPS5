// kyty-pack — pack a game directory into a .zar the emulator boots directly.
//
// Why this exists: Kyty can already load `--game <dir|elf|zar>`, and
// Common::PackArchive() writes the zarchive format with zstd. The only caller
// is the Qt launcher's "Compress to ZAR" menu item, which is useless on a
// headless board. This is that same entry point as a CLI, so a whole game tree
// can be collapsed into ONE compressed file:
//
//   kyty-pack <game-dir> <out.zar>
//
// Measured on real game data: zstd reaches ~1.71:1 on the title's .ttpf
// packages, so a 541 GiB tree becomes a ~316 GiB archive that fits on the
// board's NVMe and removes the USB mount / sshfs tiers / dangling-symlink
// failure modes entirely.

#include "common/archive.h"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

bool IsSameOrInside(const std::filesystem::path& parent, const std::filesystem::path& child) {
	auto p = parent.begin();
	auto c = child.begin();
	for (; p != parent.end(); ++p, ++c) {
		if (c == child.end() || *p != *c) {
			return false;
		}
	}
	return true;
}

struct PackOutput {
	std::FILE* stream = nullptr;
#ifdef _WIN32
	std::filesystem::path path;
#else
	int         dir_fd = -1;
	std::string name;
#endif
};

bool CreatePackOutput(const std::filesystem::path& archive, PackOutput* out, std::string* why) {
#ifdef _WIN32
	HANDLE handle = CreateFileW(archive.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
	                            FILE_ATTRIBUTE_NORMAL, nullptr);
	if (handle == INVALID_HANDLE_VALUE) {
		const DWORD e = GetLastError();
		*why = (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) ? "file already exists"
		                                                                 : "cannot create file";
		return false;
	}
	const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(handle), _O_WRONLY | _O_BINARY);
	if (fd < 0) {
		CloseHandle(handle);
		::DeleteFileW(archive.c_str());
		*why = "cannot adopt the file handle";
		return false;
	}
	std::FILE* stream = _fdopen(fd, "wb");
	if (stream == nullptr) {
		const int saved = errno;
		_close(fd);
		::DeleteFileW(archive.c_str());
		*why = std::strerror(saved);
		return false;
	}
	out->stream = stream;
	out->path   = archive;
	return true;
#else
	const std::filesystem::path parent = archive.parent_path();
	const std::string           name   = archive.filename().string();
	if (parent.empty() || name.empty()) {
		*why = "output path has no file name";
		return false;
	}
	struct stat before {};
	if (::stat(parent.c_str(), &before) != 0) {
		*why = std::strerror(errno);
		return false;
	}
	const int dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (dir_fd < 0) {
		*why = std::strerror(errno);
		return false;
	}
	struct stat after {};
	if (::fstat(dir_fd, &after) != 0) {
		const int saved = errno;
		::close(dir_fd);
		*why = std::strerror(saved);
		return false;
	}
	if (after.st_dev != before.st_dev || after.st_ino != before.st_ino) {
		::close(dir_fd);
		*why = "the output directory changed while it was being opened";
		return false;
	}
	const int fd = ::openat(dir_fd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
	if (fd < 0) {
		const int saved = errno;
		::close(dir_fd);
		*why = std::strerror(saved);
		return false;
	}
	std::FILE* stream = ::fdopen(fd, "wb");
	if (stream == nullptr) {
		const int saved = errno;
		::unlinkat(dir_fd, name.c_str(), 0);
		::close(fd);
		::close(dir_fd);
		*why = std::strerror(saved);
		return false;
	}
	out->stream = stream;
	out->dir_fd = dir_fd;
	out->name   = name;
	return true;
#endif
}

bool RemovePackOutput(PackOutput* out) {
#ifdef _WIN32
	return ::DeleteFileW(out->path.c_str()) != 0;
#else
	return out->dir_fd >= 0 && !out->name.empty() &&
	       ::unlinkat(out->dir_fd, out->name.c_str(), 0) == 0;
#endif
}

void ReleasePackOutput(PackOutput* out) {
#ifndef _WIN32
	if (out->dir_fd >= 0) {
		::close(out->dir_fd);
		out->dir_fd = -1;
	}
#else
	(void)out;
#endif
}

bool PackOutputSize(std::FILE* stream, uint64_t* size) {
#ifdef _WIN32
	const auto length = _filelengthi64(_fileno(stream));
#else
	struct stat st {};
	if (::fstat(::fileno(stream), &st) != 0) {
		return false;
	}
	const auto length = static_cast<long long>(st.st_size);
#endif
	if (length < 0) {
		return false;
	}
	*size = static_cast<uint64_t>(length);
	return true;
}

} // namespace

int main(int argc, char** argv) {
	if (argc < 3) {
		::printf("usage: %s <game-dir> <out.zar>\n", argv[0]);
		::printf("\nPacks a game directory into a ZArchive the emulator can boot:\n");
		::printf("  kyty_emulator --game <out.zar> ...\n");
		return 2;
	}

	namespace fs = std::filesystem;

	const fs::path directory = argv[1];
	const fs::path archive   = argv[2];

	std::error_code error;
	if (!fs::is_directory(directory, error) || error) {
		::fprintf(stderr, "kyty-pack: %s is not a directory\n", argv[1]);
		return 1;
	}

	const fs::path canonical_dir = fs::weakly_canonical(directory, error);
	if (error) {
		::fprintf(stderr, "kyty-pack: cannot resolve %s: %s\n", argv[1], error.message().c_str());
		return 1;
	}
	const fs::path canonical_archive = fs::weakly_canonical(archive, error);
	if (error) {
		::fprintf(stderr, "kyty-pack: cannot resolve %s: %s\n", argv[2], error.message().c_str());
		return 1;
	}
	if (IsSameOrInside(canonical_dir, canonical_archive)) {
		::fprintf(stderr, "kyty-pack: %s is inside the input directory %s; the archive must be outside it\n",
		          argv[2], argv[1]);
		return 1;
	}

	std::string why;
	PackOutput output;
	// Bind creation to the directory that was validated. A path-based create could be redirected
	// by another process swapping an ancestor symlink after the containment check.
	if (!CreatePackOutput(canonical_archive, &output, &why)) {
		::fprintf(stderr, "kyty-pack: refusing to create %s: %s\n", argv[2], why.c_str());
		return 1;
	}

	std::function<Common::PackFileAction(const std::filesystem::path&)> filter;
#ifdef _WIN32
	filter = [canonical_archive](const fs::path& path) {
		std::error_code ec;
		const bool      same = fs::equivalent(path, canonical_archive, ec);
		if (ec) {
			return Common::PackFileAction::Error;
		}
		return same ? Common::PackFileAction::Skip : Common::PackFileAction::Include;
	};
#else
	struct stat output_stat {};
	if (::fstat(::fileno(output.stream), &output_stat) != 0) {
		::fprintf(stderr, "kyty-pack: cannot identify the output file: %s\n", std::strerror(errno));
		::fclose(output.stream);
		output.stream = nullptr;
		RemovePackOutput(&output);
		ReleasePackOutput(&output);
		return 1;
	}
	filter = [output_stat](const fs::path& path) {
		struct stat st {};
		if (::stat(path.c_str(), &st) != 0) {
			return Common::PackFileAction::Error;
		}
		if (st.st_dev == output_stat.st_dev && st.st_ino == output_stat.st_ino) {
			return Common::PackFileAction::Skip;
		}
		return Common::PackFileAction::Include;
	};
#endif

	::printf("kyty-pack: packing %s\n", directory.string().c_str());
	::printf("kyty-pack:   into   %s\n", archive.string().c_str());

	using clock = std::chrono::steady_clock;
	const auto start = clock::now();
	auto       last_print = start;

	bool ok = Common::PackArchive(
	    directory,
	    [&output](const void* data, uint32_t size) {
		    return std::fwrite(data, 1, size, output.stream) == size;
	    },
	    filter, [&](uint64_t done, uint64_t total) {
		    const auto now = clock::now();
		    // Print at most once a second so a multi-hour pack is still browsable.
		    if (std::chrono::duration_cast<std::chrono::seconds>(now - last_print).count() >= 1) {
			    last_print = now;
			    const double pct = total > 0 ? (100.0 * static_cast<double>(done) / static_cast<double>(total)) : 0.0;
			    ::printf("\rkyty-pack: %5.1f%%  %.1f / %.1f GiB",
			             pct,
			             static_cast<double>(done) / (1024.0 * 1024.0 * 1024.0),
			             static_cast<double>(total) / (1024.0 * 1024.0 * 1024.0));
			    ::fflush(stdout);
		    }
		    return true; // never cancel
	    });

	uint64_t archive_size = 0;
	if (ok) {
		if (std::fflush(output.stream) != 0 || !PackOutputSize(output.stream, &archive_size)) {
			ok = false;
		}
	}
	if (output.stream != nullptr && std::fclose(output.stream) != 0) {
		ok = false;
	}
	output.stream = nullptr;

	::printf("\n");
	if (!ok) {
		const bool removed = RemovePackOutput(&output);
		ReleasePackOutput(&output);
		if (removed) {
			::fprintf(stderr, "kyty-pack: FAILED - no archive was left behind\n");
		} else {
			::fprintf(stderr, "kyty-pack: FAILED - %s may remain; remove it before retrying\n", argv[2]);
		}
		return 1;
	}
	ReleasePackOutput(&output);

	const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(clock::now() - start);
	::printf("kyty-pack: done in %lld s, archive is %.1f GiB\n",
	         static_cast<long long>(elapsed.count()),
	         static_cast<double>(archive_size) / (1024.0 * 1024.0 * 1024.0));
	::printf("kyty-pack: boot it with: kyty_emulator --game %s ...\n", archive.string().c_str());
	return 0;
}
