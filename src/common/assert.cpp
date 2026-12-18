#include "common/assert.h"

#include "common/subsystems.h"
#include "kytyGitVersion.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>

namespace Common {

static std::array<char, 256> g_game {};
static std::atomic<size_t>   g_game_size {0};

static constexpr unsigned char Utf8ContinuationMask = 0xc0u;
static constexpr unsigned char Utf8ContinuationByte = 0x80u;

void SetDbgReportGame(std::string_view game) {
	auto size = std::min(game.size(), g_game.size());
	while (size > 0 && size < game.size() &&
	       (static_cast<unsigned char>(game[size]) & Utf8ContinuationMask) ==
	           Utf8ContinuationByte) {
		--size;
	}
	std::replace_copy_if(
	    game.begin(), game.begin() + static_cast<std::ptrdiff_t>(size), g_game.begin(),
	    [](char c) { return c == '\n' || c == '\r'; }, ' ');
	g_game_size.store(size, std::memory_order_release);
}

[[noreturn]] static void DbgReport(const char* title, std::string_view text, const char* file,
                                   int line) {
	const auto game_size = g_game_size.load(std::memory_order_acquire);
	const auto game = game_size != 0
	                      ? fmt::format("Game: {}\n", std::string_view(g_game.data(), game_size))
	                      : std::string();
	Log::WriteToConsoleAndLog(fmt::format("--- Build ---\n{}\n{}{}\n{} in {}:{}\n",
	                                      KYTY_BUILD_LABEL, game, title, text, file, line));
	Subsystems::EmergencyShutdownActive();
	std::fflush(nullptr);
	std::_Exit(321);
}

void DbgExitIfHandler(const char* expr, const char* file, int line) {
	DbgReport("--- Fatal Error ---", fmt::format("Error: condition ({}) is true", expr), file,
	          line);
}

void DbgNotImplementedHandler(const char* expr, const char* file, int line) {
	DbgReport("--- Fatal Error ---", fmt::format("Not implemented ({})", expr), file, line);
}

void DbgExitHandler(const char* file, int line, std::string_view text) {
	DbgReport("--- Error ---", text, file, line);
}

} // namespace Common
