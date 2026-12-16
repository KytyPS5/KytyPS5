#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdlib>

namespace Libs {

LIB_NAME("TextToSpeech2", "TextToSpeech2");

namespace TextToSpeech2 {

// PPSA38500 (01.002.001) imports the TextToSpeech2 v1.1 entry points. The
// four-stub module did not register sceTextToSpeech2Speak (8ntsRd07EQA), so
// that import stayed unresolved. The firmware signatures are not public: each
// handler accepts up to four scratch arguments, logs them and returns OK, and
// none of them writes to guest memory.
//
// Two values can be overridden for experiments, read once on first use:
//   KYTY_TTS2_STATUS_RET=<n>   GetSpeechStatus value after a Speak (default 1)
//   KYTY_TTS2_SPEAK_RET=<n>    Speak value (default OK)
static std::atomic<uint32_t> s_speak_requested {0};
static std::atomic<uint64_t> s_status_calls {0};

static int EnvInt(const char* name, int fallback) {
	const char* e = std::getenv(name);
	return e != nullptr ? std::atoi(e) : fallback;
}

static int StatusReturnValue() {
	static const int value = EnvInt("KYTY_TTS2_STATUS_RET", 1);
	return value;
}

static int SpeakReturnValue() {
	static const int value = EnvInt("KYTY_TTS2_SPEAK_RET", OK);
	return value;
}

// NID +352WTlGCQI
static int KYTY_SYSV_ABI TextToSpeech2GetSystemStatus(uint64_t a0, uint64_t a1, uint64_t a2) {
	PRINT_NAME();
	LOGF("TextToSpeech2GetSystemStatus(a0=0x%016llx a1=0x%016llx a2=0x%016llx)\n",
	     (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2);
	return OK;
}

// NID 08JSg9p6bgQ
static int KYTY_SYSV_ABI TextToSpeech2GetSpeechStatus(uint64_t a0, uint64_t a1, uint64_t a2) {
	PRINT_NAME();

	const uint64_t n = s_status_calls.fetch_add(1, std::memory_order_relaxed);
	if (n < 8 || (n % 512) == 0) {
		LOGF("TextToSpeech2GetSpeechStatus(call=%llu a0=0x%016llx a1=0x%016llx a2=0x%016llx "
		     "speak_requested=%u)\n",
		     (unsigned long long)n, (unsigned long long)a0, (unsigned long long)a1,
		     (unsigned long long)a2, s_speak_requested.load(std::memory_order_relaxed));
	}

	if (s_speak_requested.load(std::memory_order_relaxed) == 0) {
		return OK;
	}

	return StatusReturnValue();
}

// NID 2jiIxUmcsGo
static int KYTY_SYSV_ABI TextToSpeech2Cancel() {
	PRINT_NAME();

	return OK;
}

// NID 8ntsRd07EQA — sceTextToSpeech2Speak
static int KYTY_SYSV_ABI TextToSpeech2Speak(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
	PRINT_NAME();

	const uint32_t n = s_speak_requested.fetch_add(1, std::memory_order_relaxed) + 1;
	LOGF("TextToSpeech2Speak(request #%u a0=0x%016llx a1=0x%016llx a2=0x%016llx a3=0x%016llx)\n",
	     n, (unsigned long long)a0, (unsigned long long)a1, (unsigned long long)a2,
	     (unsigned long long)a3);

	return SpeakReturnValue();
}

// NID LazJT1ZrQys
static int KYTY_SYSV_ABI TextToSpeech2RegisterTextConversionItem(uint64_t a0, uint64_t a1) {
	PRINT_NAME();

	return OK;
}

// NID QvASuIwj4XE
static int KYTY_SYSV_ABI TextToSpeech2InitializeInt(uint64_t a0) {
	PRINT_NAME();

	return OK;
}

// NID SoWHuVW0gpU — sceTextToSpeech2Terminate
static int KYTY_SYSV_ABI TextToSpeech2Terminate() {
	PRINT_NAME();

	return OK;
}

// NID UOjiprYwVNw
static int KYTY_SYSV_ABI TextToSpeech2Initialize() {
	PRINT_NAME();

	return OK;
}

// NID V7bIEgLJyXA
static int KYTY_SYSV_ABI TextToSpeech2GetAudioInt(uint64_t a0, uint64_t a1, uint64_t a2) {
	PRINT_NAME();

	return OK;
}

// NID Vsf5spUQbC4
static int KYTY_SYSV_ABI TextToSpeech2ConvertTextInt(uint64_t a0, uint64_t a1, uint64_t a2) {
	PRINT_NAME();

	return OK;
}

// NID X0HZNbSiqyg
static int KYTY_SYSV_ABI TextToSpeech2Open(uint64_t a0, uint64_t a1) {
	PRINT_NAME();
	LOGF("TextToSpeech2Open(a0=0x%016llx a1=0x%016llx)\n", (unsigned long long)a0,
	     (unsigned long long)a1);

	return OK;
}

// NID cQqkxb2WPGA
static int KYTY_SYSV_ABI TextToSpeech2OpenInt(uint64_t a0, uint64_t a1) {
	PRINT_NAME();

	return OK;
}

// NID jXPyR8BAzBQ
static int KYTY_SYSV_ABI TextToSpeech2SynthesizeInt(uint64_t a0, uint64_t a1, uint64_t a2) {
	PRINT_NAME();

	return OK;
}

// NID t4e879M-cSw
static int KYTY_SYSV_ABI TextToSpeech2Close(uint64_t a0) {
	PRINT_NAME();

	return OK;
}

} // namespace TextToSpeech2

LIB_DEFINE(InitTextToSpeech2_1) {
	LIB_FUNC("+352WTlGCQI", TextToSpeech2::TextToSpeech2GetSystemStatus);
	LIB_FUNC("08JSg9p6bgQ", TextToSpeech2::TextToSpeech2GetSpeechStatus);
	LIB_FUNC("2jiIxUmcsGo", TextToSpeech2::TextToSpeech2Cancel);
	LIB_FUNC("8ntsRd07EQA", TextToSpeech2::TextToSpeech2Speak);
	LIB_FUNC("LazJT1ZrQys", TextToSpeech2::TextToSpeech2RegisterTextConversionItem);
	LIB_FUNC("QvASuIwj4XE", TextToSpeech2::TextToSpeech2InitializeInt);
	LIB_FUNC("SoWHuVW0gpU", TextToSpeech2::TextToSpeech2Terminate);
	LIB_FUNC("UOjiprYwVNw", TextToSpeech2::TextToSpeech2Initialize);
	LIB_FUNC("V7bIEgLJyXA", TextToSpeech2::TextToSpeech2GetAudioInt);
	LIB_FUNC("Vsf5spUQbC4", TextToSpeech2::TextToSpeech2ConvertTextInt);
	LIB_FUNC("X0HZNbSiqyg", TextToSpeech2::TextToSpeech2Open);
	LIB_FUNC("cQqkxb2WPGA", TextToSpeech2::TextToSpeech2OpenInt);
	LIB_FUNC("jXPyR8BAzBQ", TextToSpeech2::TextToSpeech2SynthesizeInt);
	LIB_FUNC("t4e879M-cSw", TextToSpeech2::TextToSpeech2Close);
}

} // namespace Libs
