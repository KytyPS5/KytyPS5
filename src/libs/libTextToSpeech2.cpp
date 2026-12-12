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

// GTA VI's Screen Narration screen (the dark "SCREEN NARRATION (OFF) / CONTINUE"
// screen of the Navigation Experience flow) calls sceTextToSpeech2Speak
// (NID 8ntsRd07EQA) when CONTINUE is pressed and then waits for the speech to
// finish before it advances. With no HLE at all the game was waiting forever on
// a stub that returns 0 and never reports a terminal speech state, so the title
// sat on that screen indefinitely (verified 2+ hours with input reaching the
// window but the screen never advancing).
//
// The real signatures are unknown (firmware NID inventory: signature_status
// unknown), so every stub here accepts up to four scratch arguments and logs
// them, and the semantics are env-tunable so a test can flip them without a
// rebuild:
//   KYTY_TTS2_STATUS_RET=<n>   value GetSpeechStatus returns after a Speak
//                              request (default 1)
//   KYTY_TTS2_STATUS_WRITE=0   disable the out-param write heuristic
//   KYTY_TTS2_SPEAK_RET=<n>    value Speak returns (default OK)
static std::atomic<uint32_t> s_speak_requested {0};
static std::atomic<uint64_t> s_status_calls {0};

static int StatusReturnValue() {
	const char* e = std::getenv("KYTY_TTS2_STATUS_RET");
	return e != nullptr ? std::atoi(e) : 1;
}

static bool StatusWriteEnabled() {
	const char* e = std::getenv("KYTY_TTS2_STATUS_WRITE");
	return e == nullptr || std::atoi(e) != 0;
}

static int SpeakReturnValue() {
	const char* e = std::getenv("KYTY_TTS2_SPEAK_RET");
	return e != nullptr ? std::atoi(e) : OK;
}

static bool LooksLikeGuestPointer(uint64_t v) {
	// Guest userspace pointers under Kyty are direct-mapped host addresses
	// (typically >= 4 GiB); small values are handles/enums. Require 4-byte
	// alignment to avoid misaligned writes.
	return v >= 0x100000000ull && (v & 3u) == 0;
}

// NID +352WTlGCQI (not imported by the title; kept for completeness)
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

	// After a Speak request, report a terminal (non-speaking) state: write it
	// through a plausible out-param and return a configurable status value.
	if (StatusWriteEnabled()) {
		// The out-param lives in the first argument (per the recovered
		// sceTextToSpeech2GetSpeechStatus signature). Do not fall back to a1:
		// with a single out-param a1 is unspecified, and an aligned value that
		// passes the heuristic would be written to blind - fatally so if the
		// page is unmapped.
		const uint64_t p = a0;
		if (LooksLikeGuestPointer(p)) {
			*reinterpret_cast<volatile uint32_t*>(p) = 0;
		}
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

// NID X0HZNbSiqyg — return a non-zero handle (0 could be read as invalid).
static int KYTY_SYSV_ABI TextToSpeech2Open(uint64_t a0, uint64_t a1) {
	PRINT_NAME();
	LOGF("TextToSpeech2Open(a0=0x%016llx a1=0x%016llx) -> handle 1\n", (unsigned long long)a0,
	     (unsigned long long)a1);

	return 1;
}

// NID cQqkxb2WPGA
static int KYTY_SYSV_ABI TextToSpeech2OpenInt(uint64_t a0, uint64_t a1) {
	PRINT_NAME();

	return 1;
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
