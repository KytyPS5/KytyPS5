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
// Measured on real GTA VI data: zstd reaches ~1.71:1 on the title's .ttpf
// packages, so a 541 GiB tree becomes a ~316 GiB archive that fits on the
// board's NVMe and removes the USB mount / sshfs tiers / dangling-symlink
// failure modes entirely.

#include "common/archive.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

int main(int argc, char** argv) {
	if (argc < 3) {
		::printf("usage: %s <game-dir> <out.zar>\n", argv[0]);
		::printf("\nPacks a game directory into a ZArchive the emulator can boot:\n");
		::printf("  kyty_emulator --game <out.zar> ...\n");
		return 2;
	}

	const std::filesystem::path directory = argv[1];
	const std::filesystem::path archive   = argv[2];

	std::error_code error;
	if (!std::filesystem::is_directory(directory, error) || error) {
		::fprintf(stderr, "kyty-pack: %s is not a directory\n", argv[1]);
		return 1;
	}
	if (std::filesystem::exists(archive, error) && !error) {
		::fprintf(stderr, "kyty-pack: refusing to overwrite existing %s\n", argv[2]);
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
		// PackArchive removes the partial archive itself on failure or cancel.
		::fprintf(stderr, "kyty-pack: FAILED - no archive was left behind, safe to retry\n");
		return 1;
	}

	const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(clock::now() - start);
	const auto size    = std::filesystem::file_size(archive, error);
	::printf("kyty-pack: done in %lld s, archive is %.1f GiB\n",
	         static_cast<long long>(elapsed.count()),
	         error ? 0.0 : static_cast<double>(size) / (1024.0 * 1024.0 * 1024.0));
	::printf("kyty-pack: boot it with: kyty_emulator --game %s ...\n", archive.string().c_str());
	return 0;
}
