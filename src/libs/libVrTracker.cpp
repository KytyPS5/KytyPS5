#include "common/abi.h"
#include "common/logging/log.h"
#include "kernel/pthread.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cstdint>
#include <mutex>

namespace Libs {

LIB_NAME("VrTracker", "VrTracker");

namespace VrTracker {

constexpr int NOT_INIT                 = static_cast<int>(0x81260801u);
constexpr int ALREADY_INITIALIZED      = static_cast<int>(0x81260802u);
constexpr int DEVICE_NOT_REGISTERED    = static_cast<int>(0x81260803u);
constexpr int DEVICE_ALREADY_REGISTERED = static_cast<int>(0x81260804u);
constexpr int ARGUMENT_INVALID         = static_cast<int>(0x81260806u);
constexpr int NOT_EXECUTE_GPU_SUBMIT   = static_cast<int>(0x81260815u);

constexpr uint32_t MEMORY_ALIGNMENT   = 0x10000;
constexpr uint32_t BASE_ONION_SIZE    = 0x400000;
constexpr uint32_t GARLIC_SIZE        = 0x3000000;
constexpr uint32_t WORK_SIZE          = 0x1000000;
constexpr uint32_t CALIBRATION_MANUAL = 0;
constexpr uint32_t CALIBRATION_AUTO   = 1;
constexpr int32_t  COMPUTE_PIPES      = 7;
constexpr int32_t  QUEUES_PER_PIPE    = 8;

constexpr uint32_t DEVICE_HMD = 0;
constexpr uint32_t DEVICE_GUN = 3;

struct CalibrationSettings {
	uint32_t hmd_position;
	uint32_t pad_position;
	uint32_t move_position;
	uint32_t gun_position;
	uint32_t reserved[4];
};

struct QueryMemoryParam {
	uint32_t size;
	uint32_t profile;
	uint32_t reserved[6];
	CalibrationSettings calibration_settings;
};

struct QueryMemoryResult {
	uint32_t size;
	uint32_t direct_memory_onion_size;
	uint32_t direct_memory_onion_alignment;
	uint32_t direct_memory_garlic_size;
	uint32_t direct_memory_garlic_alignment;
	uint32_t work_memory_size;
	uint32_t work_memory_alignment;
	uint32_t reserved[9];
};

struct InitParam {
	uint32_t size;
	uint32_t profile;
	uint32_t execution_mode;
	int32_t  hmd_thread_priority;
	int32_t  pad_thread_priority;
	int32_t  move_thread_priority;
	int32_t  gun_thread_priority;
	int32_t  reserved;
	uint64_t cpu_mask;
	CalibrationSettings calibration_settings;
	void*    direct_memory_onion;
	uint32_t direct_memory_onion_size;
	uint32_t direct_memory_onion_alignment;
	void*    direct_memory_garlic;
	uint32_t direct_memory_garlic_size;
	uint32_t direct_memory_garlic_alignment;
	void*    work_memory;
	uint32_t work_memory_size;
	uint32_t work_memory_alignment;
	int32_t  gpu_pipe_id;
	int32_t  gpu_queue_id;
};

struct RecalibrateParam {
	uint32_t size;
	uint32_t device_type;
	uint32_t calibration_type;
	uint32_t reserved[5];
};

static_assert(sizeof(QueryMemoryParam) == 0x40);
static_assert(sizeof(QueryMemoryResult) == 0x40);
static_assert(sizeof(InitParam) == 0x80);
static_assert(sizeof(RecalibrateParam) == 0x20);

static bool ValidCalibration(const CalibrationSettings& settings) {
	return settings.pad_position <= CALIBRATION_AUTO &&
	       settings.hmd_position <= CALIBRATION_MANUAL &&
	       settings.move_position <= CALIBRATION_AUTO &&
	       settings.gun_position <= CALIBRATION_AUTO;
}

static uint32_t OnionSize(const CalibrationSettings& settings) {
	return settings.move_position == CALIBRATION_AUTO ? BASE_ONION_SIZE * 2 : BASE_ONION_SIZE;
}

static std::atomic<bool> g_initialized {false};
static std::mutex         g_devices_mutex;
static int32_t            g_device_handles[DEVICE_GUN + 1] = {-1, -1, -1, -1};

static int KYTY_SYSV_ABI Init(const void* param) {
	PRINT_NAME();

	if (g_initialized.load()) {
		return ALREADY_INITIALIZED;
	}
	if (param == nullptr) {
		return ARGUMENT_INVALID;
	}
	const auto* init = static_cast<const InitParam*>(param);
	if (init->size < sizeof(InitParam) || init->size > 0x100 ||
	    !init->direct_memory_garlic || init->direct_memory_garlic_alignment != MEMORY_ALIGNMENT ||
	    init->direct_memory_garlic_size != GARLIC_SIZE || !init->direct_memory_onion ||
	    init->direct_memory_onion_alignment != MEMORY_ALIGNMENT ||
	    init->direct_memory_onion_size != OnionSize(init->calibration_settings) ||
	    !init->work_memory || init->work_memory_alignment != MEMORY_ALIGNMENT ||
	    init->work_memory_size != WORK_SIZE || init->gpu_pipe_id >= COMPUTE_PIPES ||
	    init->gpu_queue_id >= QUEUES_PER_PIPE || !ValidCalibration(init->calibration_settings)) {
		return ARGUMENT_INVALID;
	}
	return g_initialized.exchange(true) ? ALREADY_INITIALIZED : OK;
}

static int KYTY_SYSV_ABI Term() {
	bool expected = true;
	if (!g_initialized.compare_exchange_strong(expected, false)) {
		return NOT_INIT;
	}
	std::lock_guard lock(g_devices_mutex);
	for (auto& handle : g_device_handles) {
		handle = -1;
	}
	return OK;
}

static int KYTY_SYSV_ABI QueryMemory(const void* param, void* result) {
	if (param == nullptr || result == nullptr) {
		return ARGUMENT_INVALID;
	}
	const auto* query = static_cast<const QueryMemoryParam*>(param);
	auto*       out   = static_cast<QueryMemoryResult*>(result);
	if (query->size != sizeof(QueryMemoryParam) ||
	    (query->profile != 0 && query->profile != 100) ||
	    !ValidCalibration(query->calibration_settings)) {
		return ARGUMENT_INVALID;
	}
	out->direct_memory_onion_size      = OnionSize(query->calibration_settings);
	out->direct_memory_onion_alignment = MEMORY_ALIGNMENT;
	out->direct_memory_garlic_size     = GARLIC_SIZE;
	out->direct_memory_garlic_alignment = MEMORY_ALIGNMENT;
	out->work_memory_size              = WORK_SIZE;
	out->work_memory_alignment         = MEMORY_ALIGNMENT;
	return OK;
}

static int KYTY_SYSV_ABI GetTime(uint64_t* time) {
	if (!g_initialized.load()) {
		return NOT_INIT;
	}
	if (time == nullptr) {
		return ARGUMENT_INVALID;
	}
	*time = LibKernel::KernelGetProcessTime();
	return OK;
}

static int KYTY_SYSV_ABI RegisterDeviceInternal(int32_t device_type, int32_t handle, int32_t unk0,
                                                int) {
	if (!g_initialized.load()) {
		return NOT_INIT;
	}
	const auto type = static_cast<uint32_t>(device_type);
	// Negative handles collide with the -1 empty-slot sentinel.
	if (type > DEVICE_GUN || unk0 > 4 || handle < 0) {
		return ARGUMENT_INVALID;
	}
	std::lock_guard lock(g_devices_mutex);
	if (g_device_handles[type] != -1) {
		return DEVICE_ALREADY_REGISTERED;
	}
	g_device_handles[type] = handle;
	return OK;
}

static int KYTY_SYSV_ABI RegisterDevice(int32_t device_type, int32_t handle) {
	return RegisterDeviceInternal(device_type, handle, -1, 0);
}

static int KYTY_SYSV_ABI RegisterDevice2(int32_t device_type, int32_t handle) {
	return RegisterDeviceInternal(device_type, handle, -1, 1);
}

static int KYTY_SYSV_ABI UnregisterDevice(int32_t handle) {
	if (!g_initialized.load()) {
		return NOT_INIT;
	}
	if (handle < 0) {
		return ARGUMENT_INVALID;
	}
	std::lock_guard lock(g_devices_mutex);
	for (auto& registered : g_device_handles) {
		if (registered == handle) {
			registered = -1;
			return OK;
		}
	}
	return ARGUMENT_INVALID;
}

static int KYTY_SYSV_ABI Recalibrate(const void* param) {
	if (!g_initialized.load()) {
		return NOT_INIT;
	}
	if (param == nullptr) {
		return ARGUMENT_INVALID;
	}
	const auto* recalibrate = static_cast<const RecalibrateParam*>(param);
	if (recalibrate->size != sizeof(RecalibrateParam) || recalibrate->device_type > DEVICE_GUN) {
		return ARGUMENT_INVALID;
	}
	if (recalibrate->device_type == DEVICE_HMD) {
		return DEVICE_NOT_REGISTERED;
	}
	std::lock_guard lock(g_devices_mutex);
	return g_device_handles[recalibrate->device_type] == -1 ? DEVICE_NOT_REGISTERED : OK;
}

static int KYTY_SYSV_ABI SetDurationUntilStatusNotTracking(int32_t device_type, uint32_t) {
	if (!g_initialized.load()) {
		return NOT_INIT;
	}
	return static_cast<uint32_t>(device_type) > DEVICE_GUN ? ARGUMENT_INVALID : OK;
}

// The GPU submit path is a no-op: there is no tracking workload to run.
static int KYTY_SYSV_ABI GpuWaitAndCpuProcess() {
	return g_initialized.load() ? NOT_EXECUTE_GPU_SUBMIT : NOT_INIT;
}

static int KYTY_SYSV_ABI GpuSubmit() {
	return g_initialized.load() ? NOT_EXECUTE_GPU_SUBMIT : NOT_INIT;
}

static int KYTY_SYSV_ABI GpuWait() {
	return g_initialized.load() ? NOT_EXECUTE_GPU_SUBMIT : NOT_INIT;
}

static int KYTY_SYSV_ABI NoOp() {
	return OK;
}

static int KYTY_SYSV_ABI NotInit() {
	return NOT_INIT;
}

} // namespace VrTracker

LIB_DEFINE(InitVrTracker_1) {
	PRINT_NAME_ENABLE(true);

	LIB_FUNC("QkRl7pART9M", VrTracker::Init);
	LIB_FUNC("IBv4P3q1pQ0", VrTracker::Term);
	LIB_FUNC("K7yhYrsIBPc", VrTracker::QueryMemory);
	LIB_FUNC("XoeWzXlrnMw", VrTracker::GetTime);
	LIB_FUNC("sIh8GwcevaQ", VrTracker::RegisterDevice);
	LIB_FUNC("24kDA+A0Ox0", VrTracker::RegisterDevice2);
	LIB_FUNC("ufexf4aNiwg", VrTracker::RegisterDeviceInternal);
	LIB_FUNC("Q8skQqEwn5c", VrTracker::UnregisterDevice);
	LIB_FUNC("EUCaQtXXYNI", VrTracker::Recalibrate);
	LIB_FUNC("qBjnR0HtMYI", VrTracker::SetDurationUntilStatusNotTracking);
	LIB_FUNC("ARhgpXvwoR0", VrTracker::GpuWaitAndCpuProcess);
	LIB_FUNC("TVegDMLaBB8", VrTracker::GpuSubmit);
	LIB_FUNC("gkGuO9dd57M", VrTracker::GpuWait);
	LIB_FUNC("5IFOAYv-62g", VrTracker::NoOp);
	LIB_FUNC("76OBvrrQXUc", VrTracker::NotInit);
	LIB_FUNC("sBkAqyF5Gns", VrTracker::NoOp);
	LIB_FUNC("rvCywCbc7Pk", VrTracker::NoOp);
	LIB_FUNC("lm6T1Ur6JRk", VrTracker::NoOp);
	LIB_FUNC("zvyKP0Z3UvU", VrTracker::NoOp);
	LIB_FUNC("VItTwN8DmS8", VrTracker::NoOp);
	LIB_FUNC("CtWUbFgmq+I", VrTracker::NoOp);
	LIB_FUNC("E0P0sN-wy+4", VrTracker::NoOp);
	LIB_FUNC("bDGZVTwwZ1A", VrTracker::NoOp);
	LIB_FUNC("jGqEkPy0iLU", VrTracker::NoOp);
	LIB_FUNC("NhPkY3V8E+8", VrTracker::NoOp);
	LIB_FUNC("vpsLLotiSUg", VrTracker::NoOp);
	LIB_FUNC("lgWSHQ8p4i4", VrTracker::NoOp);
	LIB_FUNC("qa1+CeXKDPc", VrTracker::NoOp);
	LIB_FUNC("3YCwwpHkHIg", VrTracker::NoOp);
	LIB_FUNC("9fvHMUbsom4", VrTracker::NoOp);
	LIB_FUNC("5ucmy8hcSPk", VrTracker::NoOp);
	LIB_FUNC("9kB+RsZt84M", VrTracker::NoOp);
	LIB_FUNC("D6TJSfjTAk4", VrTracker::NoOp);
	LIB_FUNC("ERmwvjmfN+c", VrTracker::NoOp);
	LIB_FUNC("KFxq-AnEL34", VrTracker::NoOp);
	LIB_FUNC("SSi0OBa8RA0", VrTracker::NoOp);
	LIB_FUNC("hj7zLvyw+pw", VrTracker::NoOp);
	LIB_FUNC("mmzbIQNmT4o", VrTracker::NoOp);
	LIB_FUNC("tNJrfYsY3wY", VrTracker::NoOp);
}

} // namespace Libs
