#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <cstdint>
#include <cstring>

namespace Libs {

LIB_NAME("FaceTracker", "FaceTracker");

namespace FaceTracker {

constexpr int kErrInvalid             = 0x812a0001;
constexpr int kErrNullContext         = 0x812a0002;
constexpr int kErrNotInitialized      = 0x812a0003;
constexpr int kErrFull                = 0x812a0005;
constexpr int kErrNotFound            = 0x812a0006;

constexpr size_t kUserDb          = 0x1598;
constexpr size_t kTrackCount      = 0x1778;
constexpr size_t kTrackBase       = 0x1780;
constexpr size_t kInitFlag        = 0x180c;
constexpr size_t kRecordStride    = 0x1340;
constexpr size_t kRecordTrackId   = 0x18;
constexpr size_t kRecordUserId    = 0x24;
constexpr size_t kUserDbEntries   = 0x28;
constexpr size_t kUserDbFeatures  = 0x30;
constexpr size_t kUserDbCount     = 0x48;
constexpr size_t kUserEntryStride = 0xc;
constexpr size_t kFeatureStride   = 0x4100;
constexpr int    kMaxFeatureSize  = 0x4100;
constexpr size_t kFeatureElementStride = 0x410;
constexpr int    kFeatureElementCount  = 0x10;

static uint8_t* ctxByte(void* context, size_t off) {
	return static_cast<uint8_t*>(context) + off;
}

static int32_t ctxI32(void* context, size_t off) {
	int32_t v;
	std::memcpy(&v, ctxByte(context, off), sizeof(v));
	return v;
}

static void ctxStore(void* context, size_t off, const void* value) {
	std::memcpy(ctxByte(context, off), value, sizeof(value));
}

static uint8_t* userDb(void* context) {
	return ctxByte(context, kUserDb);
}

static int32_t userDbCount(void* context) {
	int32_t v;
	std::memcpy(&v, userDb(context) + kUserDbCount, sizeof(v));
	return v;
}

static uint8_t* userDbEntries(void* context) {
	uint8_t* p;
	std::memcpy(&p, userDb(context) + kUserDbEntries, sizeof(p));
	return p;
}

static uint8_t* userDbFeatures(void* context) {
	uint8_t* p;
	std::memcpy(&p, userDb(context) + kUserDbFeatures, sizeof(p));
	return p;
}

static bool entryUsed(uint8_t* entry) {
	return entry[0] != 0;
}

static int32_t entryUserId(uint8_t* entry) {
	int32_t v;
	std::memcpy(&v, entry + 8, sizeof(v));
	return v;
}

static int32_t trackCount(void* context) {
	return ctxI32(context, kTrackCount);
}

static uint8_t* trackRecord(void* context, int32_t index) {
	uint8_t* base;
	std::memcpy(&base, ctxByte(context, kTrackBase), sizeof(base));
	return base + static_cast<size_t>(index) * kRecordStride;
}

static int32_t recordI32(uint8_t* record, size_t off) {
	int32_t v;
	std::memcpy(&v, record + off, sizeof(v));
	return v;
}

static bool CheckContext(const void* context, int& error) {
	if (context == nullptr) {
		error = kErrNullContext;
		return false;
	}
	if (*static_cast<const uint8_t*>(static_cast<const uint8_t*>(context) + kInitFlag) == 0) {
		error = kErrNotInitialized;
		return false;
	}
	return true;
}

static int RegisterCallback(void* callback, void* user_arg, void* context, size_t cb_off,
                            size_t arg_off) {
	if (int error = 0; !CheckContext(context, error)) {
		return error;
	}
	ctxStore(context, cb_off, &callback);
	ctxStore(context, arg_off, &user_arg);
	return 0;
}

static int UserDbRegister(void* context, int user_id, const void* feature, int feature_size) {
	if (user_id <= 0 || feature == nullptr || feature_size > kMaxFeatureSize ||
	    feature_size <= 0) {
		return kErrInvalid;
	}
	const int32_t count = userDbCount(context);
	if (count <= 0) {
		return kErrFull;
	}
	uint8_t* entries = userDbEntries(context);
	int32_t  free_index = -1;
	bool     have_free  = false;
	for (int32_t i = 0; i < count; ++i) {
		uint8_t* entry = entries + static_cast<size_t>(i) * kUserEntryStride;
		if (!have_free && !entryUsed(entry)) {
			free_index = i;
			have_free  = true;
		}
		if (entryUserId(entry) == user_id) {
			return kErrInvalid;
		}
	}
	if (free_index < 0) {
		return kErrFull;
	}
	std::memcpy(userDbFeatures(context) + static_cast<size_t>(free_index) * kFeatureStride,
	            feature, static_cast<size_t>(feature_size));
	uint8_t* entry = entries + static_cast<size_t>(free_index) * kUserEntryStride;
	entry[0]        = 1;
	std::memcpy(entry + 8, &user_id, sizeof(user_id));
	return 0;
}

static void WipeFeature(uint8_t* block) {
	const uint64_t sentinel = 0x1ffffffff;
	const uint64_t zero     = 0;
	for (int i = 0; i < kFeatureElementCount; ++i) {
		uint8_t* element = block + static_cast<size_t>(i) * kFeatureElementStride;
		std::memset(element, 0, kFeatureElementStride);
		std::memcpy(element + 0x400, &sentinel, sizeof(sentinel));
		std::memcpy(element + 0x408, &zero, sizeof(zero));
	}
}

static int UserDbUnregister(void* context, int user_id) {
	if (user_id <= 0) {
		return kErrInvalid;
	}
	const int32_t count = userDbCount(context);
	if (count <= 0) {
		return kErrNotFound;
	}
	uint8_t* entries = userDbEntries(context);
	for (int32_t i = 0; i < count; ++i) {
		uint8_t* entry = entries + static_cast<size_t>(i) * kUserEntryStride;
		if (!entryUsed(entry) || entryUserId(entry) != user_id) {
			continue;
		}
		const int32_t neg = -1;
		std::memcpy(entry + 4, &neg, sizeof(neg));
		std::memcpy(entry + 8, &neg, sizeof(neg));
		entry[0] = 0;
		WipeFeature(userDbFeatures(context) + static_cast<size_t>(i) * kFeatureStride);
		return 0;
	}
	return kErrNotFound;
}

static int KYTY_SYSV_ABI RegisterStartTrackingCallback(void* callback, void* user_arg,
                                                        void* context) {
	return RegisterCallback(callback, user_arg, context, 0x1810, 0x1838);
}

static int KYTY_SYSV_ABI RegisterFixUserIdCallback(void* callback, void* user_arg,
                                                    void* context) {
	return RegisterCallback(callback, user_arg, context, 0x1818, 0x1840);
}

static int KYTY_SYSV_ABI RegisterStopTrackingCallback(void* callback, void* user_arg,
                                                       void* context) {
	return RegisterCallback(callback, user_arg, context, 0x1820, 0x1848);
}

static int KYTY_SYSV_ABI RegisterLostTargetCallback(void* callback, void* user_arg,
                                                     void* context) {
	return RegisterCallback(callback, user_arg, context, 0x1828, 0x1850);
}

static int KYTY_SYSV_ABI RegisterRecoveryFromLostTargetCallback(void* callback, void* user_arg,
                                                                void* context) {
	return RegisterCallback(callback, user_arg, context, 0x1830, 0x1858);
}

static int KYTY_SYSV_ABI NotImplemented() {
	return kErrNotInitialized;
}

static int KYTY_SYSV_ABI RegisterUser(int user_id, const void* feature, int feature_size,
                                      void* context) {
	if (int error = 0; !CheckContext(context, error)) {
		return error;
	}
	return UserDbRegister(context, user_id, feature, feature_size);
}

static int KYTY_SYSV_ABI UnregisterUser(int user_id, void* context) {
	if (int error = 0; !CheckContext(context, error)) {
		return error;
	}
	const int ret = UserDbUnregister(context, user_id);
	if (ret != 0) {
		return ret;
	}
	const int32_t count = trackCount(context);
	for (int32_t i = 0; i < count; ++i) {
		uint8_t* record = trackRecord(context, i);
		if (recordI32(record, kRecordUserId) == user_id) {
			const int32_t neg = -1;
			std::memcpy(record + kRecordUserId, &neg, sizeof(neg));
		}
	}
	return 0;
}

static int KYTY_SYSV_ABI GetUserFeature(int user_id, void** feature, int* feature_size,
                                        void* context) {
	if (int error = 0; !CheckContext(context, error)) {
		return error;
	}
	if (user_id <= 0 || feature == nullptr || feature_size == nullptr) {
		return kErrInvalid;
	}
	const int32_t count = userDbCount(context);
	if (count <= 0) {
		return kErrNotFound;
	}
	uint8_t* entries = userDbEntries(context);
	for (int32_t i = 0; i < count; ++i) {
		uint8_t* entry = entries + static_cast<size_t>(i) * kUserEntryStride;
		if (!entryUsed(entry) || entryUserId(entry) != user_id) {
			continue;
		}
		uint8_t* block = userDbFeatures(context) + static_cast<size_t>(i) * kFeatureStride;
		*feature       = block;
		*feature_size  = kMaxFeatureSize;
		return 0;
	}
	return kErrNotFound;
}

static int KYTY_SYSV_ABI GetUserIdByTrackId(int track_id, void* context) {
	if (int error = 0; !CheckContext(context, error)) {
		return error;
	}
	if (track_id < 0) {
		return kErrInvalid;
	}
	const int32_t count = trackCount(context);
	if (count <= 0) {
		return kErrNotFound;
	}
	for (int32_t i = 0; i < count; ++i) {
		uint8_t* record = trackRecord(context, i);
		if (recordI32(record, kRecordTrackId) == track_id) {
			return recordI32(record, kRecordUserId);
		}
	}
	return kErrNotFound;
}

static int KYTY_SYSV_ABI GetTrackIdByUserId(int user_id, void* context) {
	if (int error = 0; !CheckContext(context, error)) {
		return error;
	}
	if (user_id <= 0) {
		return kErrInvalid;
	}
	const int32_t count = trackCount(context);
	if (count <= 0) {
		return kErrNotFound;
	}
	for (int32_t i = 0; i < count; ++i) {
		uint8_t* record = trackRecord(context, i);
		if (recordI32(record, kRecordUserId) == user_id) {
			return recordI32(record, kRecordTrackId);
		}
	}
	return kErrNotFound;
}

static int KYTY_SYSV_ABI GetDefaultConfig(void* config) {
	if (config == nullptr) {
		return kErrInvalid;
	}
	// The default config embeds the face detection defaults; reproduce the same
	// constants the runtime writes.
	uint8_t  local_config[0x7e] = {};
	uint32_t* out               = reinterpret_cast<uint32_t*>(local_config);
	// Detection defaults mapped into the tracker config layout.
	out[0x00 / 4] = 0x3f574bc7; // param[0x08/4]
	out[0x04 / 4] = 0;          // param[0x10/4]
	out[0x08 / 4] = 13200;      // param[0x0c/4]
	out[0x0c / 4] = 0;
	out[0x10 / 4] = 0;
	out[0x14 / 4] = 2;          // param[0x1c/4]
	out[0x18 / 4] = 2;          // param[0x20/4]
	out[0x1c / 4] = 0;
	out[0x20 / 4] = 0;
	out[0x24 / 4] = 0x3f000000; // param[0x2c/4]
	out[0x28 / 4] = 1;          // param[0x30/4]
	out[0x2c / 4] = 0;
	out[0x30 / 4] = 0x20;
	out[0x34 / 4] = 4;
	out[0x38 / 4] = 0x3f574bc7;
	out[0x3c / 4] = 0x40000000;
	out[0x40 / 4] = 0x40000000;
	out[0x44 / 4] = 2;
	out[0x48 / 4] = 2;
	out[0x4c / 4] = 0x3e99999a;
	out[0x50 / 4] = 4;
	out[0x54 / 4] = 0x42b40000;
	out[0x58 / 4] = 5;
	out[0x5c / 4] = 0x42480000;
	out[0x60 / 4] = 0xa;
	local_config[0x64]          = 1;
	out[0x68 / 4] = 0xf;
	out[0x6c / 4] = 0x42500000;
	out[0x70 / 4] = 0x1e;
	out[0x74 / 4] = 0xf;
	out[0x78 / 4] = 5;
	const uint16_t tail = 0x101;
	std::memcpy(local_config + 0x7c, &tail, sizeof(tail));
	std::memcpy(config, local_config, sizeof(local_config));
	return OK;
}

} // namespace FaceTracker

LIB_DEFINE(InitFaceTracker_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("amMmIL1kj-k", FaceTracker::RegisterStartTrackingCallback);
	LIB_FUNC("glkVxMoEu-E", FaceTracker::RegisterFixUserIdCallback);
	LIB_FUNC("YPqj8Ky3WDY", FaceTracker::RegisterStopTrackingCallback);
	LIB_FUNC("knPtjtHAlek", FaceTracker::RegisterLostTargetCallback);
	LIB_FUNC("85RI6pMiI6c", FaceTracker::RegisterRecoveryFromLostTargetCallback);
	LIB_FUNC("bAKsVCOJMu8", FaceTracker::NotImplemented);
	LIB_FUNC("Tb-iOd+G2Zs", FaceTracker::NotImplemented);
	LIB_FUNC("i0DbE5x06fw", FaceTracker::NotImplemented);
	LIB_FUNC("VsVD7+SYlNc", FaceTracker::RegisterUser);
	LIB_FUNC("CAIoDnCFX70", FaceTracker::UnregisterUser);
	LIB_FUNC("XuqmYJfdEzI", FaceTracker::NotImplemented);
	LIB_FUNC("Ls+C7--QDuo", FaceTracker::GetUserFeature);
	LIB_FUNC("wG6+Pqh1prQ", FaceTracker::GetUserIdByTrackId);
	LIB_FUNC("GJQTuIKPCLM", FaceTracker::GetTrackIdByUserId);
	LIB_FUNC("N9K6D-eO6UI", FaceTracker::GetDefaultConfig);
	LIB_FUNC("zN4908PoI3k", FaceTracker::NotImplemented);
	LIB_FUNC("SknJO3Bt+-o", FaceTracker::NotImplemented);
	LIB_FUNC("kgoY4sueNqU", FaceTracker::NotImplemented);
	LIB_FUNC("ZHWeGLW4X34", FaceTracker::NotImplemented);
	LIB_FUNC("vnp7yntvlPY", FaceTracker::NotImplemented);
	LIB_FUNC("IV-ddS1D+U0", FaceTracker::NotImplemented);
}

} // namespace Libs
