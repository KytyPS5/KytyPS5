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
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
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

bool CreateOutputExclusively(const std::filesystem::path& path, std::string* why) {
#ifdef _WIN32
	HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
	                            FILE_ATTRIBUTE_NORMAL, nullptr);
	if (handle == INVALID_HANDLE_VALUE) {
		const DWORD e = GetLastError();
		*why = (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) ? "file already exists"
		                                                                 : "cannot create file";
		return false;
	}
	CloseHandle(handle);
	return true;
#else
	const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
	if (fd < 0) {
		*why = std::strerror(errno);
		return false;
	}
	::close(fd);
	return true;
#endif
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
	if (!CreateOutputExclusively(archive, &why)) {
		::fprintf(stderr, "kyty-pack: refusing to create %s: %s\n", argv[2], why.c_str());
		return 1;
	}

	::printf("kyty-pack: packing %s\n", directory.string().c_str());
	::printf("kyty-pack:   into   %s\n", archive.string().c_str());

	using clock = std::chrono::steady_clock;
	const auto start = clock::now();
	auto       last_print = start;

	const bool ok = Common::PackArchive(directory, archive, [&](uint64_t done, uint64_t total) {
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

	::printf("\n");
	if (!ok) {
		// PackArchive deletes the partial archive on failure, but that delete can itself fail.
		std::error_code remains_error;
		const bool remains = fs::exists(archive, remains_error);
		if (remains_error) {
			::fprintf(stderr, "kyty-pack: FAILED - could not confirm whether %s remains; check it before retrying\n",
			          argv[2]);
		} else if (remains) {
			::fprintf(stderr, "kyty-pack: FAILED - %s remains; remove it before retrying\n", argv[2]);
		} else {
			::fprintf(stderr, "kyty-pack: FAILED - no archive was left behind\n");
		}
		return 1;
	}

	const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(clock::now() - start);
	const auto size    = fs::file_size(archive, error);
	::printf("kyty-pack: done in %lld s, archive is %.1f GiB\n",
	         static_cast<long long>(elapsed.count()),
	         error ? 0.0 : static_cast<double>(size) / (1024.0 * 1024.0 * 1024.0));
	::printf("kyty-pack: boot it with: kyty_emulator --game %s ...\n", archive.string().c_str());
	return 0;
}
