#include "common/emulatorConfig.h"
#include "libs/audio.h"
#include "libs/audio_internal.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace {

namespace AudioOut2 = Libs::Audio::AudioOut2;

AudioOut2::AudioOut2UserHandle     g_user_handle = 0;
std::mutex                        g_device_mutex;
std::condition_variable           g_device_cv;
std::vector<int>                  g_live_devices;
std::vector<int>                  g_device_backed_handles;
std::vector<bool>                 g_output_blocking;
std::vector<std::vector<uint8_t>> g_output_pcm;
std::vector<std::array<float, 2>> g_output_gains;
size_t                            g_capture_bytes = 0;
int                               g_next_device  = 1;
int                               g_open_waiters = 0;
bool                              g_block_opens  = false;
bool                              g_block_outputs = false;
std::vector<int>                  g_blocked_output;
std::atomic_uint64_t              g_process_time {0};
std::atomic_bool                  g_process_time_frozen {false};
uint32_t                          g_sdk_version = 0x09000000;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "AudioOut2PortTests: failed: %s\n", text);
		std::abort();
	}
}

struct PortParam {
	uint16_t port_type;
	uint16_t pad;
	uint32_t data_format;
	uint32_t sampling_freq;
	uint32_t flags;
	uint64_t user_handle;
	uint32_t reserved[10];
};

struct ContextParam {
	uint32_t max_ports;
	uint32_t max_object_ports;
	uint32_t guarantee_object_ports;
	uint32_t queue_depth;
	uint32_t num_grains;
	uint32_t flags;
	uint32_t reserved[10];
};

struct PortState {
	uint16_t output;
	uint8_t  num_channels;
	uint8_t  pad1;
	int16_t  volume;
	uint16_t reroute_counter;
	uint32_t flags;
	uint32_t pad2;
	uint64_t reserved[6];
};

using Angle = std::array<int16_t, 2>;

struct SpeakerInfo {
	uint8_t               type;
	uint8_t               pad1;
	int16_t               pad2;
	uint32_t              available_bits;
	uint32_t              flags;
	uint32_t              pad3;
	std::array<Angle, 16> angles;
};

struct Attribute {
	uint32_t    attribute_id;
	int32_t     reserved;
	const void* value;
	size_t      value_size;
};

struct Pcm {
	const void* data;
};

const auto* AsParam(const PortParam* param) {
	return reinterpret_cast<const AudioOut2::AudioOut2PortParam*>(param);
}

const auto* AsParam(const ContextParam* param) {
	return reinterpret_cast<const AudioOut2::AudioOut2ContextParam*>(param);
}

auto* AsState(PortState* state) {
	return reinterpret_cast<AudioOut2::AudioOut2PortState*>(state);
}

auto* AsInfo(SpeakerInfo* info) {
	return reinterpret_cast<AudioOut2::AudioOut2SpeakerInfo*>(info);
}

const auto* AsAttribute(const Attribute* attribute) {
	return reinterpret_cast<const AudioOut2::AudioOut2Attribute*>(attribute);
}

PortParam MakeParam(uint32_t data_format = 0x200) {
	PortParam param {};
	param.data_format   = data_format;
	param.sampling_freq = 48000;
	param.user_handle   = g_user_handle;
	return param;
}

AudioOut2::AudioOut2ContextHandle
CreateContext(uint32_t queue_depth = 4, uint32_t max_object_ports = 0, uint32_t max_ports = 8) {
	ContextParam param {};
	param.max_ports                           = max_ports;
	param.max_object_ports                    = max_object_ports;
	param.queue_depth                         = queue_depth;
	param.num_grains                          = 512;
	AudioOut2::AudioOut2ContextHandle context = 0;
	Check(AudioOut2::AudioOut2ContextCreate(AsParam(&param), nullptr, 0, &context) == OK,
	      "context create failed");
	return context;
}

AudioOut2::AudioOut2PortHandle CreatePort(AudioOut2::AudioOut2ContextHandle context, const PortParam& param) {
	AudioOut2::AudioOut2PortHandle port = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK, "port create failed");
	return port;
}

void TestUserSupportedAttributes() {
	constexpr int invalid_param = static_cast<int32_t>(0x80268001u);
	constexpr int busy          = static_cast<int32_t>(0x80268007u);
	constexpr int invalid_user  = static_cast<int32_t>(0x80268010u);
	AudioOut2::AudioOut2UserHandle user = 0;
	Check(AudioOut2::AudioOut2UserCreate(1000, nullptr) == invalid_param,
	      "null user handle output was accepted");
	Check(AudioOut2::AudioOut2UserCreate(1000, &user) == OK, "user create failed");
	uint32_t context_attributes = UINT32_MAX;
	uint32_t port_attributes    = UINT32_MAX;
	Check(AudioOut2::AudioOut2UserGetSupportedAttributes(user, &context_attributes,
	                                                    &port_attributes) == OK &&
	          context_attributes == 0x13 && port_attributes == 0xe53,
	      "user capabilities do not match the system's attributes");
	g_sdk_version = 0x08000000;
	Check(AudioOut2::AudioOut2UserGetSupportedAttributes(user, &context_attributes,
	                                                    &port_attributes) == OK &&
	          context_attributes == 0x3 && port_attributes == 0x653,
	      "games compiled before 9.00 saw the attributes 9.00 added");
	g_sdk_version = 0x09000000;

	context_attributes = port_attributes = UINT32_MAX;
	Check(AudioOut2::AudioOut2UserGetSupportedAttributes(user, nullptr, &port_attributes) == OK &&
	          AudioOut2::AudioOut2UserGetSupportedAttributes(user, &context_attributes, nullptr) ==
	              OK &&
	          context_attributes == 0x13 && port_attributes == 0xe53,
	      "one null capability output was rejected or skipped the other");
	Check(AudioOut2::AudioOut2UserGetSupportedAttributes(user, nullptr, nullptr) == invalid_param,
	      "two null capability outputs were accepted");
	context_attributes = port_attributes = UINT32_MAX;
	for (const auto invalid: {AudioOut2::AudioOut2UserHandle {0}, UINTPTR_MAX}) {
		Check(AudioOut2::AudioOut2UserGetSupportedAttributes(invalid, &context_attributes,
		                                                    &port_attributes) == invalid_user &&
		          context_attributes == UINT32_MAX && port_attributes == UINT32_MAX,
		      "invalid user capabilities succeeded or modified outputs");
	}

	const auto context = CreateContext();
	auto param = MakeParam();
	param.user_handle = user;
	AudioOut2::AudioOut2PortHandle port = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
	      "user port create failed");
	Check(AudioOut2::AudioOut2UserDestroy(user) == busy,
	      "user was destroyed while owning a port");
	AudioOut2::AudioOut2ContextDestroy(context);
	Check(AudioOut2::AudioOut2UserDestroy(user) == OK, "unused user destroy failed");
	Check(AudioOut2::AudioOut2UserGetSupportedAttributes(user, &context_attributes,
	                                                    &port_attributes) == invalid_user &&
	          context_attributes == UINT32_MAX && port_attributes == UINT32_MAX &&
	          AudioOut2::AudioOut2UserDestroy(user) == invalid_param,
	      "destroyed user remained valid");

	const auto new_context = CreateContext();
	Check(AudioOut2::AudioOut2PortCreate(new_context, AsParam(&param), &port) == invalid_param,
	      "destroyed user acquired a port");
	AudioOut2::AudioOut2ContextDestroy(new_context);
}

void BlockDeviceOpens() {
	std::lock_guard lock(g_device_mutex);
	g_open_waiters = 0;
	g_block_opens  = true;
}

void WaitForDeviceOpens(int count) {
	std::unique_lock lock(g_device_mutex);
	g_device_cv.wait(lock, [count]() { return g_open_waiters >= count; });
}

void ReleaseDeviceOpens() {
	std::lock_guard lock(g_device_mutex);
	g_block_opens = false;
	g_device_cv.notify_all();
}

void BlockOutputs() {
	std::lock_guard lock(g_device_mutex);
	g_block_outputs = true;
}

void WaitForBlockedOutput() {
	std::unique_lock lock(g_device_mutex);
	g_device_cv.wait(lock, []() { return !g_blocked_output.empty(); });
}

void ReleaseOutputs() {
	std::lock_guard lock(g_device_mutex);
	g_block_outputs = false;
	g_device_cv.notify_all();
}

int LiveDeviceCount() {
	std::lock_guard lock(g_device_mutex);
	return static_cast<int>(g_live_devices.size());
}

void SetPcm(AudioOut2::AudioOut2PortHandle port, const void* data) {
	const Pcm       pcm {data};
	const Attribute attribute {0, 0, &pcm, sizeof(pcm)};
	Check(AudioOut2::AudioOut2PortSetAttributes(port, AsAttribute(&attribute), 1) == OK,
	      "setting PCM failed");
}

template <typename T>
void SetAttribute(AudioOut2::AudioOut2PortHandle port, uint32_t id, const T& value) {
	const Attribute attribute {id, 0, &value, sizeof(value)};
	Check(AudioOut2::AudioOut2PortSetAttributes(port, AsAttribute(&attribute), 1) == OK,
	      "setting attribute failed");
}

void ResetOutputCalls() {
	std::lock_guard lock(g_device_mutex);
	g_output_blocking.clear();
}

std::vector<bool> OutputCalls() {
	std::lock_guard lock(g_device_mutex);
	return g_output_blocking;
}

void CaptureOutputPcm(size_t bytes) {
	std::lock_guard lock(g_device_mutex);
	g_capture_bytes = bytes;
	g_output_pcm.clear();
}

std::vector<std::vector<uint8_t>> OutputPcm() {
	std::lock_guard lock(g_device_mutex);
	return g_output_pcm;
}

// A push sends only a grain that an advance reserved.
int AdvanceAndPush(AudioOut2::AudioOut2ContextHandle context, uint32_t blocking) {
	Check(AudioOut2::AudioOut2ContextAdvance(context) == OK, "context advance failed");
	return AudioOut2::AudioOut2ContextPush(context, blocking);
}

std::vector<std::vector<uint8_t>> PushPcm(AudioOut2::AudioOut2ContextHandle context, size_t bytes) {
	CaptureOutputPcm(bytes);
	Check(AdvanceAndPush(context, 1) == OK, "PCM push failed");
	auto output = OutputPcm();
	CaptureOutputPcm(0);
	return output;
}

void CheckSamples(const std::vector<uint8_t>& pcm, std::initializer_list<float> frame, const char* message) {
	Check(!pcm.empty() && pcm.size() % (frame.size() * sizeof(float)) == 0, "incorrect PCM size");
	for (size_t i = 0; i < pcm.size() / sizeof(float); i++) {
		float sample;
		std::memcpy(&sample, pcm.data() + i * sizeof(float), sizeof(float));
		Check(std::abs(sample - *(frame.begin() + i % frame.size())) < 0.000001f, message);
	}
}

float LastSample(const std::vector<uint8_t>& pcm, size_t channels, size_t ch) {
	float sample;
	std::memcpy(&sample, pcm.data() + pcm.size() - (channels - ch) * sizeof(float), sizeof(float));
	return sample;
}

void TestSlotReuse() {
	const auto context = CreateContext();
	const auto param   = MakeParam();
	for (int i = 0; i < 300; i++) {
		AudioOut2::AudioOut2PortHandle port = 0;
		Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
		      "port slot was not reusable");
		Check(port != 0, "port handle is zero");
		AudioOut2::AudioOut2PortDestroy(port);
	}
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestObjectPortCapacityPerContext() {
	constexpr int port_full    = static_cast<int32_t>(0x80268012u);
	constexpr int invalid_port = static_cast<int32_t>(0x80268009u);
	std::array<AudioOut2::AudioOut2ContextHandle, 3> contexts {};
	std::array<AudioOut2::AudioOut2PortHandle, 3>    last_ports {};
	auto                                             object = MakeParam(0x100);
	object.port_type                                        = 0x100;
	for (size_t i = 0; i < contexts.size(); i++) {
		contexts[i] = CreateContext(4, 512, 32);
		CreatePort(contexts[i], MakeParam());
		for (size_t j = 0; j < 512; j++) {
			AudioOut2::AudioOut2PortHandle port = 0;
			Check(AudioOut2::AudioOut2PortCreate(contexts[i], AsParam(&object), &port) == OK,
			      "context could not create all 512 object ports");
			last_ports[i] = port;
		}
		AudioOut2::AudioOut2PortHandle overflow = UINT64_MAX;
		Check(AudioOut2::AudioOut2PortCreate(contexts[i], AsParam(&object), &overflow) ==
		              port_full &&
		          overflow == UINT64_MAX,
		      "object capacity did not reject the 513th port without changing its output");
		CreatePort(contexts[i], MakeParam());
	}

	float center = 0;
	for (size_t i = 0; i < contexts.size(); i++) {
		const auto stale = last_ports[i];
		AudioOut2::AudioOut2PortDestroy(stale);
		last_ports[i] = CreatePort(contexts[i], object);
		Check(last_ports[i] != stale &&
		          AudioOut2::AudioOut2PortSetAttributes(stale, nullptr, 0) == invalid_port,
		      "reused object slot accepted its old handle");
		std::array<float, 512> pcm;
		pcm.fill(0.25f * static_cast<float>(i + 1));
		SetPcm(last_ports[i], pcm.data());
		const auto  output   = PushPcm(contexts[i], 512 * 2 * sizeof(float));
		if (i == 0) center = LastSample(output.at(0), 2, 0);
		Check(center > 0.1f, "centered object is silent");
		const float expected = center * float(i + 1);
		Check(output.size() == 1, "last object port did not reach its context's mixer");
		CheckSamples(output[0], {expected, expected}, "object audio crossed context boundaries");
	}

	AudioOut2::AudioOut2ContextDestroy(contexts[0]);
	Check(AudioOut2::AudioOut2PortSetAttributes(last_ports[0], nullptr, 0) == invalid_port,
	      "destroyed context retained its object handles");
	const auto replacement = CreateContext(4, 512);
	std::array<float, 512> quiet;
	quiet.fill(.25f / 512);
	for (size_t i = 0; i < 512; i++)
		SetPcm(CreatePort(replacement, object), quiet.data());
	const auto combined = PushPcm(replacement, 512 * 2 * sizeof(float));
	Check(std::abs(LastSample(combined.at(0), 2, 0) - center) < 1e-5f,
	      "512 simultaneous objects lost voices or changed gain");
	Check(AudioOut2::AudioOut2PortSetAttributes(last_ports[0], nullptr, 0) == invalid_port,
	      "reused context accepted an old object handle");
	for (size_t i = 1; i < contexts.size(); i++) {
		Check(AudioOut2::AudioOut2PortSetAttributes(last_ports[i], nullptr, 0) == OK,
		      "destroying another context invalidated a live object port");
		AudioOut2::AudioOut2ContextDestroy(contexts[i]);
	}
	AudioOut2::AudioOut2ContextDestroy(replacement);
	Check(LiveDeviceCount() == 0, "object capacity test leaked audio devices");
}

void TestContextPortLimits() {
	constexpr int port_full = static_cast<int32_t>(0x80268012u);
	ContextParam  param {};
	param.max_ports                           = 1;
	param.max_object_ports                    = 2;
	param.num_grains                          = 512;
	AudioOut2::AudioOut2ContextHandle context = 0;
	Check(AudioOut2::AudioOut2ContextCreate(AsParam(&param), nullptr, 0, &context) == OK,
	      "small context create failed");
	auto object             = MakeParam(0x100);
	object.port_type        = 0x100;
	const auto channel      = CreatePort(context, MakeParam());
	const auto first_object = CreatePort(context, object);
	CreatePort(context, object);
	AudioOut2::AudioOut2PortHandle overflow      = 0;
	const auto                     channel_param = MakeParam();
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&channel_param), &overflow) ==
	              port_full &&
	          AudioOut2::AudioOut2PortCreate(context, AsParam(&object), &overflow) == port_full,
	      "declared channel/object capacities were ignored");
	AudioOut2::AudioOut2PortDestroy(channel);
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&object), &overflow) == port_full,
	      "object port borrowed a channel slot");
	CreatePort(context, channel_param);
	AudioOut2::AudioOut2PortDestroy(first_object);
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&channel_param), &overflow) == port_full,
	      "channel port borrowed an object slot");
	CreatePort(context, object);
	AudioOut2::AudioOut2ContextDestroy(context);
	param.max_ports = param.max_object_ports = 0;
	Check(AudioOut2::AudioOut2ContextCreate(AsParam(&param), nullptr, 0, &context) == OK,
	      "empty context create failed");
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&channel_param), &overflow) ==
	              port_full &&
	          AudioOut2::AudioOut2PortCreate(context, AsParam(&object), &overflow) == port_full,
	      "zero port capacity was ignored");
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestContextCapacityParameters() {
	constexpr int invalid_param = static_cast<int32_t>(0x80268001u);
	ContextParam  param;
	std::memset(&param, 0xff, sizeof(param));
	Check(AudioOut2::AudioOut2ContextResetParam(
	          reinterpret_cast<AudioOut2::AudioOut2ContextParam*>(&param)) == OK &&
	          param.max_ports == 8 && param.max_object_ports == 0 &&
	          param.guarantee_object_ports == 0 && param.num_grains == 256 &&
	          param.queue_depth == 1 && param.flags == 0 &&
	          std::all_of(std::begin(param.reserved), std::end(param.reserved),
	                      [](uint32_t word) { return word == 0; }),
	      "context reset did not produce valid default parameters");
	const auto defaults = param;
	for (size_t i = 0; i < 3; i++) {
		param = defaults;
		if (i == 0) param.max_ports = 33;
		if (i == 1) param.max_object_ports = 513;
		if (i == 2) param.guarantee_object_ports = 1;
		size_t                            memory  = SIZE_MAX;
		AudioOut2::AudioOut2ContextHandle context = UINT64_MAX;
		Check(AudioOut2::AudioOut2ContextQueryMemory(AsParam(&param), &memory) == invalid_param &&
		          memory == SIZE_MAX &&
		          AudioOut2::AudioOut2ContextCreate(AsParam(&param), nullptr, 0, &context) ==
		              invalid_param &&
		          context == UINT64_MAX && LiveDeviceCount() == 0,
		      "invalid capacities allocated resources or modified outputs");
	}
}

void TestFullTableRecovers() {
	const auto                                  context = CreateContext();
	const auto                                  param   = MakeParam();
	std::vector<AudioOut2::AudioOut2PortHandle> ports;
	ports.reserve(8);

	for (int i = 0; i < 8; i++) {
		AudioOut2::AudioOut2PortHandle port = 0;
		Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
		      "port table filled early");
		ports.push_back(port);
	}

	AudioOut2::AudioOut2PortHandle overflow = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &overflow) != OK,
	      "full port table accepted another port");

	for (auto port: ports) {
		AudioOut2::AudioOut2PortDestroy(port);
	}

	AudioOut2::AudioOut2PortHandle port = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
	      "port table did not recover");
	AudioOut2::AudioOut2PortDestroy(port);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestConcurrentCreates() {
	constexpr int                               thread_count = 8;
	const auto                                  context      = CreateContext();
	const auto                                  param        = MakeParam(0x800);
	std::vector<AudioOut2::AudioOut2PortHandle> ports(thread_count);
	std::vector<int>                            results(thread_count);
	std::vector<std::thread>                    threads;

	BlockDeviceOpens();
	for (int i = 0; i < thread_count; i++) {
		threads.emplace_back([&, i]() {
			results[i] = AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &ports[i]);
		});
	}
	WaitForDeviceOpens(thread_count);
	AudioOut2::AudioOut2PortHandle overflow = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &overflow) ==
	              static_cast<int32_t>(0x80268012u) &&
	          overflow == 0,
	      "pending creates did not reserve their channel capacity");
	ReleaseDeviceOpens();
	for (auto& thread: threads) {
		thread.join();
	}

	for (int i = 0; i < thread_count; i++) {
		Check(results[i] == OK, "concurrent port create failed");
		PortState state {};
		AudioOut2::AudioOut2PortGetState(ports[i], AsState(&state));
		Check(state.num_channels == 8, "concurrent create lost its reserved slot");
		AudioOut2::AudioOut2PortDestroy(ports[i]);
	}
	Check(LiveDeviceCount() == 0, "concurrent create leaked a device");
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestContextDestroyCancelsPendingCreate() {
	const auto                     context = CreateContext();
	const auto                     param   = MakeParam();
	AudioOut2::AudioOut2PortHandle port    = 0;
	int                            result  = OK;

	BlockDeviceOpens();
	std::thread creator(
	    [&]() { result = AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port); });
	WaitForDeviceOpens(1);
	AudioOut2::AudioOut2ContextDestroy(context);
	const auto                     replacement        = CreateContext();
	AudioOut2::AudioOut2PortHandle replacement_port   = 0;
	int                            replacement_result = OK;
	std::thread                    replacement_creator([&]() {
		replacement_result =
		    AudioOut2::AudioOut2PortCreate(replacement, AsParam(&param), &replacement_port);
	});
	WaitForDeviceOpens(2);
	ReleaseDeviceOpens();
	creator.join();
	replacement_creator.join();

	Check(result != OK, "destroyed context retained a pending port create");
	Check(replacement_result == OK &&
	          AudioOut2::AudioOut2PortSetAttributes(replacement_port, nullptr, 0) == OK &&
	          LiveDeviceCount() == 1,
	      "cancelled create corrupted the replacement context or leaked a device");
	AudioOut2::AudioOut2ContextDestroy(replacement);
	Check(LiveDeviceCount() == 0, "cancelled port create leaked a device");
}

void TestSynchronousDevicePushBypassesModelledQueue() {
	const auto                     context = CreateContext(1);
	const auto                     param   = MakeParam();
	AudioOut2::AudioOut2PortHandle port    = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
	      "device port create failed");

	uint32_t pcm[512] {};
	SetPcm(port, pcm);
	ResetOutputCalls();

	const auto start = g_process_time.load();
	Check(AdvanceAndPush(context, 1) == OK, "first sync push failed");
	SetPcm(port, pcm);
	Check(AdvanceAndPush(context, 1) == OK && g_process_time - start < 10667,
	      "device-paced sync push was blocked by modelled queue");
	const auto calls = OutputCalls();
	Check(calls.size() == 2, "sync pushes did not reach the device backend");
	Check(calls[0] && calls[1], "sync pushes lost their blocking mode");

	AudioOut2::AudioOut2PortDestroy(port);
	AudioOut2::AudioOut2ContextDestroy(context);
}

// A synchronous push returns with a free queue entry, whether the device or the modelled queue
// paces it.
void TestSynchronousPushLeavesFreeEntry() {
	uint32_t pcm[512] {};
	uint32_t available = 0;
	for (const uint32_t depth: {1u, 2u}) {
		for (const bool with_pcm: {false, true}) {
			const auto context = CreateContext(depth);
			const auto port    = CreatePort(context, MakeParam());
			for (int push = 0; push < 2; push++) {
				if (with_pcm) {
					SetPcm(port, pcm);
				}
				Check(AdvanceAndPush(context, 1) == OK, "sync push failed");
				Check(AudioOut2::AudioOut2ContextGetQueueLevel(context, nullptr, &available) == OK,
				      "a sync push returned with a full queue");
			}
			AudioOut2::AudioOut2PortDestroy(port);
			AudioOut2::AudioOut2ContextDestroy(context);
		}
	}
}

void TestFloat12ChannelPortOutputsPcm() {
	const auto context = CreateContext();
	const auto param   = MakeParam(0x0c00);
	AudioOut2::AudioOut2PortHandle port = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
	      "12-channel port create failed");
	Check(LiveDeviceCount() == 1, "12-channel port did not open an audio device");

	PortState state {};
	Check(AudioOut2::AudioOut2PortGetState(port, AsState(&state)) == OK,
	      "12-channel port state query failed");
	Check(state.num_channels == 8, "12-channel port did not report the receiver's 8 channels");

	float pcm[512 * 12] {};
	SetPcm(port, pcm);
	ResetOutputCalls();
	Check(AdvanceAndPush(context, 1) == OK, "12-channel PCM push failed");
	const auto calls = OutputCalls();
	Check(calls.size() == 1 && calls[0], "12-channel PCM did not reach the device backend");

	AudioOut2::AudioOut2PortDestroy(port);
	Check(LiveDeviceCount() == 0, "12-channel port leaked its audio device");
	AudioOut2::AudioOut2ContextDestroy(context);
}

// A push to a full async queue succeeds, but without a reserved grain it commits and sends
// nothing: the queued grain stays, so a synchronous push waits for it to play, and the ports' PCM
// waits for the next grain.
void TestAsynchronousDevicePushKeepsQueueBounded() {
	const auto context = CreateContext(1);
	const auto param   = MakeParam();
	AudioOut2::AudioOut2PortHandle port = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
	      "device port create failed");

	uint32_t pcm[512] {};
	SetPcm(port, pcm);
	ResetOutputCalls();

	const auto start = g_process_time.load();
	Check(AdvanceAndPush(context, 0) == OK, "first async push failed");
	SetPcm(port, pcm);
	Check(AudioOut2::AudioOut2ContextPush(context, 0) == OK, "async push to a full queue failed");
	const auto calls = OutputCalls();
	Check(calls.size() == 1 && !calls[0], "unreserved async push reached the device backend");

	uint32_t queued    = 0;
	uint32_t available = 0;
	Check(AudioOut2::AudioOut2ContextGetQueueLevel(context, &queued, &available) ==
	          static_cast<int>(0x80268008u),
	      "a full queue's level query did not report NOT_READY");
	Check(queued == 1 && available == 0, "async queue level does not match committed grains");

	Check(AudioOut2::AudioOut2ContextPush(context, 1) == OK && g_process_time - start >= 10667,
	      "unreserved sync push dropped the queued grain");
	Check(AdvanceAndPush(context, 0) == OK && OutputCalls().size() == 2,
	      "unreserved pushes dropped the ports' PCM");

	AudioOut2::AudioOut2PortDestroy(port);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestHandleWithoutPcmDoesNotBypassQueue() {
	const auto context = CreateContext(1);
	const auto param   = MakeParam();
	AudioOut2::AudioOut2PortHandle port = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &port) == OK,
	      "device port create failed");
	ResetOutputCalls();

	// The push waits for its 512-sample grain to drain from the queue.
	const auto start = g_process_time.load();
	Check(AdvanceAndPush(context, 1) == OK, "empty sync push failed");
	Check(g_process_time - start >= 10667, "handle without PCM bypassed queue backpressure");
	Check(OutputCalls().empty(), "empty push reached the device backend");

	AudioOut2::AudioOut2PortDestroy(port);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestPushConsumesPcm() {
	const auto context = CreateContext();
	const auto port    = CreatePort(context, MakeParam());
	uint32_t   pcm[512] {};
	SetPcm(port, pcm);
	ResetOutputCalls();
	Check(AdvanceAndPush(context, 1) == OK, "push with PCM failed");
	Check(AdvanceAndPush(context, 1) == OK, "push without new PCM failed");
	SetPcm(port, pcm);
	SetPcm(port, nullptr);
	Check(AdvanceAndPush(context, 1) == OK, "push after clearing PCM failed");
	Check(OutputCalls().size() == 1, "a push replayed PCM the game did not set again");

	AudioOut2::AudioOut2PortDestroy(port);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestAdvanceKeepsPortState() {
	const auto         context = CreateContext(16);
	const auto         port    = CreatePort(context, MakeParam());
	std::vector<float> pcm(512 * 2);
	const std::array   first_gain {0.5f, 0.25f};
	const std::array   second_gain {1.0f, 0.75f};
	const auto         set     = [&](float value, const std::array<float, 2>& gain) {
		std::fill(pcm.begin(), pcm.end(), value);
		SetPcm(port, pcm.data());
		SetAttribute(port, 1, gain);
	};
	const auto advance = [&]() {
		Check(AudioOut2::AudioOut2ContextAdvance(context) == OK, "context advance failed");
	};
	const auto push = [&]() {
		CaptureOutputPcm(pcm.size() * sizeof(float));
		Check(AudioOut2::AudioOut2ContextPush(context, 1) == OK, "context push failed");
		return OutputPcm();
	};
	const auto check_gain = [](const std::array<float, 2>& gain, const char* message) {
		std::lock_guard lock(g_device_mutex);
		Check(g_output_gains.size() == 1 && g_output_gains[0] == gain, message);
	};

	set(0.25f, first_gain);
	advance();
	set(0.5f, second_gain);
	auto output = push();
	Check(output.size() == 1, "a push did not play its one reserved grain");
	CheckSamples(output[0], {0.25f}, "PCM set after an advance replaced the advanced grain");
	check_gain(first_gain, "a gain set after an advance changed the advanced grain");

	advance();
	set(0.75f, first_gain);
	advance();
	output = push();
	Check(output.size() == 2, "a push did not play both reserved grains");
	CheckSamples(output[0], {0.5f}, "the next advance lost the PCM set before it");
	CheckSamples(output[1], {0.75f}, "the last reserved grain has the wrong PCM");

	advance();
	set(0.25f, first_gain);
	advance();
	set(-0.25f, second_gain);
	output = push();
	Check(output.size() == 2, "the silence before a later grain was dropped");
	CheckSamples(output[0], {0.0f}, "a grain without PCM took the PCM of a later one");
	CheckSamples(output[1], {0.25f}, "the reserved grains played out of order");
	advance();
	output = push();
	Check(output.size() == 1, "PCM set after the last advance was lost");
	CheckSamples(output[0], {-0.25f}, "PCM set after the last advance is wrong");

	advance();
	set(-0.5f, second_gain);
	output = push();
	Check(output.size() == 1, "PCM set between an advance and its push did not play");
	CheckSamples(output[0], {-0.5f}, "PCM set between an advance and its push is wrong");
	check_gain(second_gain, "PCM set after an advance played with the gain of the advance");

	advance();
	advance();
	set(0.5f, first_gain);
	output = push();
	Check(output.size() == 2, "the silence before PCM set after the last advance was dropped");
	CheckSamples(output[0], {0.0f}, "an earlier grain took the PCM set after the last advance");
	CheckSamples(output[1], {0.5f}, "the last reserved grain lost the PCM set after it");

	CaptureOutputPcm(0);
	AudioOut2::AudioOut2PortDestroy(port);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestQueueDrainsAtExactGrainRate() {
	// Reserved grains wait for their push, which commits them all. Three 512-sample grains then
	// play in exactly 32000 us.
	const auto context = CreateContext();
	g_process_time_frozen = true;
	auto start            = g_process_time.load();
	for (int advance = 0; advance < 3; advance++) {
		Check(AudioOut2::AudioOut2ContextAdvance(context) == OK, "context advance failed");
	}
	const auto queued_after = [&](uint64_t micros) {
		g_process_time  = start + micros;
		uint32_t queued = 0;
		Check(AudioOut2::AudioOut2ContextGetQueueLevel(context, &queued, nullptr) == OK,
		      "queue-level query failed");
		return queued;
	};
	Check(queued_after(32000) == 3, "reserved grains drained before their push");
	start += 32000;
	Check(AudioOut2::AudioOut2ContextPush(context, 0) == OK, "async push failed");
	Check(queued_after(31999) == 1, "the third grain drained before it finished playing");
	Check(queued_after(32000) == 0, "three grains did not drain in their playing time");
	g_process_time_frozen = false;
	AudioOut2::AudioOut2ContextDestroy(context);
}

// The query rejects two null outputs and an unknown context, leaving the outputs alone, and
// writes both levels, reserved grains included, before it reports NOT_READY for a queue with no
// free entry; an advance then fails the same way. A push to an unknown context or with a blocking
// mode above 1 is an invalid parameter, as is an advance of an unknown context.
void TestQueueLevelResults() {
	constexpr int invalid_param = static_cast<int>(0x80268001u);
	constexpr int not_ready     = static_cast<int>(0x80268008u);
	const auto    context       = CreateContext(2);
	g_process_time_frozen       = true;
	uint32_t queued = 7, available = 7;
	Check(AudioOut2::AudioOut2ContextGetQueueLevel(context, nullptr, nullptr) == invalid_param,
	      "two null outputs were accepted");
	Check(AudioOut2::AudioOut2ContextGetQueueLevel(context, nullptr, &available) == OK &&
	          available == 2,
	      "an empty queue's free entries were wrong");
	Check(AudioOut2::AudioOut2ContextPush(context, 2) == invalid_param,
	      "a push accepted blocking mode 2");
	Check(AudioOut2::AudioOut2ContextPush(context, 0) == OK &&
	          AudioOut2::AudioOut2ContextGetQueueLevel(context, nullptr, &available) == OK &&
	          available == 2,
	      "a push without a reservation queued a grain");
	Check(AudioOut2::AudioOut2ContextAdvance(context) == OK &&
	          AudioOut2::AudioOut2ContextAdvance(context) == OK,
	      "advances with free entries failed");
	Check(AudioOut2::AudioOut2ContextGetQueueLevel(context, &queued, &available) == not_ready &&
	          queued == 2 && available == 0,
	      "a full queue did not report NOT_READY with its levels");
	Check(AudioOut2::AudioOut2ContextAdvance(context) == not_ready,
	      "an advance reserved a grain in a full queue");
	g_process_time_frozen = false;
	AudioOut2::AudioOut2ContextDestroy(context);
	queued = available = 7;
	Check(AudioOut2::AudioOut2ContextGetQueueLevel(context, &queued, &available) ==
	              invalid_param &&
	          queued == 7 && available == 7,
	      "a destroyed context answered the level query");
	Check(AudioOut2::AudioOut2ContextPush(context, 0) == invalid_param &&
	          AudioOut2::AudioOut2ContextPush(context, 1) == invalid_param &&
	          AudioOut2::AudioOut2ContextAdvance(context) == invalid_param,
	      "a destroyed context accepted a push or an advance");
}

void TestPcmCopiedBeforeScratchBufferReuse() {
	const auto context = CreateContext();
	const auto param   = MakeParam();
	AudioOut2::AudioOut2PortHandle first = 0;
	AudioOut2::AudioOut2PortHandle second = 0;
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &first) == OK,
	      "first port create failed");
	Check(AudioOut2::AudioOut2PortCreate(context, AsParam(&param), &second) == OK,
	      "second port create failed");

	std::vector<float> scratch(512 * 2);
	std::vector<float> first_pcm(scratch.size(), 0.25f);
	std::vector<float> second_pcm(scratch.size(), -0.5f);
	std::copy(first_pcm.begin(), first_pcm.end(), scratch.begin());
	SetPcm(first, scratch.data());
	std::copy(second_pcm.begin(), second_pcm.end(), scratch.begin());
	SetPcm(second, scratch.data());
	std::fill(scratch.begin(), scratch.end(), 0.0f);

	const auto pcm_bytes = scratch.size() * sizeof(float);
	CaptureOutputPcm(pcm_bytes);
	Check(AdvanceAndPush(context, 1) == OK, "shared-buffer push failed");
	const auto output = OutputPcm();
	Check(output.size() == 2, "shared-buffer push did not output both ports");
	Check(std::memcmp(output[0].data(), first_pcm.data(), pcm_bytes) == 0,
	      "first port lost PCM when scratch buffer was reused");
	Check(std::memcmp(output[1].data(), second_pcm.data(), pcm_bytes) == 0,
	      "second port lost PCM when scratch buffer was reused");

	CaptureOutputPcm(0);
	AudioOut2::AudioOut2PortDestroy(first);
	AudioOut2::AudioOut2PortDestroy(second);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestPortGainAndValidation() {
	const auto context = CreateContext();
	const auto port = CreatePort(context, MakeParam());
	std::vector<float> pcm(512 * 2, 0.25f);
	auto check_output = [&](const std::array<float, 2>& gain, float expected_pcm) {
		CheckSamples(PushPcm(context, pcm.size() * sizeof(float)).at(0), {expected_pcm},
		             "gain modified stored PCM");
		std::lock_guard lock(g_device_mutex);
		Check(g_output_gains.size() == 1 && g_output_gains[0] == gain,
		      "incorrect per-channel gain forwarded to backend");
	};
	SetPcm(port, pcm.data());
	check_output({1.0f, 1.0f}, 0.25f);
	for (const std::array<float, 2> gain: {std::array {2.0f, 0.5f}, {0.0f, 0.0f}, {1.0f, 1.0f}}) {
		SetAttribute(port, 1, gain);
		SetPcm(port, pcm.data());
		check_output(gain, 0.25f);
	}

	const std::array gain {0.5f, 0.25f};
	SetAttribute(port, 1, gain);
	std::fill(pcm.begin(), pcm.end(), 0.75f);
	SetPcm(port, pcm.data());
	check_output(gain, 0.75f);

	const std::vector<float> replacement_pcm(pcm.size(), -0.25f);
	const Pcm                replacement {replacement_pcm.data()};
	for (const float invalid: {-1.0f, std::numeric_limits<float>::infinity(),
	                           std::numeric_limits<float>::quiet_NaN()}) {
		SetPcm(port, pcm.data());
		const std::array invalid_gain {1.0f, invalid};
		const Attribute attributes[] {{0, 0, &replacement, sizeof(replacement)},
		                              {1, 0, &invalid_gain, sizeof(invalid_gain)}};
		Check(AudioOut2::AudioOut2PortSetAttributes(port, AsAttribute(attributes), 2) ==
		          static_cast<int32_t>(0x80268001u), "invalid gain was accepted");
		check_output(gain, 0.75f);
	}
	for (const Attribute attribute: {Attribute {1, 0, nullptr, sizeof(gain)},
	                                Attribute {1, 0, &gain, sizeof(float)}}) {
		Check(AudioOut2::AudioOut2PortSetAttributes(port, AsAttribute(&attribute), 1) ==
		          static_cast<int32_t>(0x80268001u), "malformed gain was accepted");
	}
	SetPcm(port, pcm.data());
	const Attribute duplicates[] {{0, 0, &replacement, sizeof(replacement)},
	                              {1, 0, &gain, sizeof(gain)}, {1, 0, &gain, sizeof(gain)}};
	Check(AudioOut2::AudioOut2PortSetAttributes(port, AsAttribute(duplicates), 3) ==
	          static_cast<int32_t>(0x80268001u), "duplicate gain attributes were accepted");
	check_output(gain, 0.75f);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestObjectGainAndAmbisonics() {
	for (const auto format: {0x100u, 0x101u}) {
		const auto context = CreateContext(1, 1);
		auto param = MakeParam(format);
		param.port_type = 0x100;
		const auto object = CreatePort(context, param);
		Check(LiveDeviceCount() == 1, "object-only context did not create one output device");
		std::vector<float> floating(512, 0.5f);
		std::vector<int16_t> integer(512, 16384);
		const void* pcm = format == 0x100 ? static_cast<const void*>(floating.data()) : integer.data();
		constexpr auto output_bytes = 512 * 2 * sizeof(float);
		SetPcm(object, pcm);
		std::fill(floating.begin(), floating.end(), 0.0f);
		std::fill(integer.begin(), integer.end(), 0);
		SetAttribute(object, 1, 0.0f);
		SetAttribute(object, 8, 65u);
		const auto output = PushPcm(context, output_bytes);
		Check(output.size() == 1, "object-only push did not output exactly once");
		const float center = LastSample(output[0], 2, 0);
		Check(center > 0.1f, "object PCM ownership or attribute freeze failed");
		CheckSamples(output[0], {center, center}, "default object is asymmetric");
		std::fill(floating.begin(), floating.end(), 0.5f);
		std::fill(integer.begin(), integer.end(), 16384);
		auto render = [&](uint32_t channel) {
			const Pcm input {pcm};
			const float gain = 0.5f;
			const Attribute attributes[] {{0, 0, &input, sizeof(input)},
			                              {1, 0, &gain, sizeof(gain)},
			                              {8, 0, &channel, sizeof(channel)}};
			Check(AudioOut2::AudioOut2PortSetAttributes(object, AsAttribute(attributes), 3) == OK,
			      "object attributes could not be set atomically with PCM first");
			const auto samples = PushPcm(context, output_bytes).at(0);
			return std::array {LastSample(samples, 2, 0), LastSample(samples, 2, 1)};
		};
		const auto mono = render(UINT32_MAX);
		Check(std::abs(mono[0] - 0.5f * center) < 1e-5f, "object gain ignored");
		const auto w = render(0), acn_w = render(64);
		Check(w[0] > 0.05f && std::abs(w[0] - w[1]) < 1e-5f &&
		          std::abs(w[0] - std::sqrt(2.0f) * acn_w[0]) < 1e-4f,
		      "wrong B-format W scaling");
		const auto y = render(2), acn_y = render(65);
		Check(y[0] > 0.05f && std::abs(y[0] + y[1]) < 1e-4f && std::abs(y[0] - acn_y[0]) < 1e-4f,
		      "wrong B-format left/right axis");
		const auto high = render(99);
		Check(std::isfinite(high[0]) && std::isfinite(high[1]), "invalid fifth-order decode");
		SetAttribute(object, 8, UINT32_MAX);
		SetAttribute(object, 1, 0.0f);
		SetPcm(object, pcm);
		Check(std::abs(LastSample(PushPcm(context, output_bytes).at(0), 2, 0)) < 1e-6f,
		      "zero gain did not mute object");
		// A refused advance keeps the attributes the PCM locked.
		Check(AudioOut2::AudioOut2ContextAdvance(context) == OK, "context advance failed");
		SetPcm(object, pcm);
		AudioOut2::AudioOut2ContextAdvance(context);
		SetAttribute(object, 1, 1.0f);
		CaptureOutputPcm(output_bytes);
		Check(AudioOut2::AudioOut2ContextPush(context, 1) == OK, "object push failed");
		CheckSamples(OutputPcm().at(0), {0.0f}, "object gain did not persist through a refused advance");
		CaptureOutputPcm(0);
		AudioOut2::AudioOut2ContextDestroy(context);
		Check(LiveDeviceCount() == 0, "object context leaked its output device");
	}
}

void TestObjectBusRouting() {
	const auto context = CreateContext(1, 2);
	const auto other_context = CreateContext(1, 1);
	AudioOut2::AudioOut2UserHandle other_user = 0;
	Check(AudioOut2::AudioOut2UserCreate(2000, &other_user) == OK, "second user create failed");
	const auto first = CreatePort(context, MakeParam());
	const auto second = CreatePort(context, MakeParam());
	std::vector<float> bed(512 * 2, 0.125f);
	SetPcm(first, bed.data());
	SetPcm(second, bed.data());
	auto param = MakeParam(0x100);
	param.port_type = 0x100;
	const auto object = CreatePort(context, param);
	param.user_handle = other_user;
	const auto other_user_object = CreatePort(context, param);
	std::vector<float> object_pcm(512, 0.25f);
	SetPcm(object, object_pcm.data());
	SetPcm(other_user_object, object_pcm.data());
	SetPcm(CreatePort(other_context, param), std::vector<float>(512, 1.0f).data());
	constexpr auto bytes = 512 * 2 * sizeof(float);
	const auto output = PushPcm(context, bytes);
	Check(output.size() == 3, "object bus was missing or queued more than once");
	CheckSamples(output[0], {0.125f}, "objects modified first bed");
	CheckSamples(output[1], {0.125f}, "objects modified second bed");
	const float mix = LastSample(output[2], 2, 0);
	Check(mix > 0.1f, "object bus is silent");
	CheckSamples(output[2], {mix}, "MAIN objects failed to mix across users or leaked contexts");
	SetPcm(object, object_pcm.data());
	SetPcm(other_user_object, object_pcm.data());
	CheckSamples(PushPcm(context, bytes).at(0), {mix}, "object output depended on bed PCM");
	AudioOut2::AudioOut2ContextDestroy(context);
	Check(LiveDeviceCount() == 1, "context destroy closed another context's object device");
	CheckSamples(PushPcm(other_context, bytes).at(0), {2 * mix},
	             "other context lost its object PCM");
	AudioOut2::AudioOut2ContextDestroy(other_context);
	Check(AudioOut2::AudioOut2UserDestroy(other_user) == OK, "second user destroy failed");
	Check(LiveDeviceCount() == 0, "object bus device leaked");
}

void TestBlockedPushOnlyHoldsItsContext() {
	const auto blocked      = CreateContext(4, 1);
	const auto other        = CreateContext();
	const auto blocked_port = CreatePort(blocked, MakeParam());
	const auto other_port   = CreatePort(other, MakeParam());
	auto       object_param = MakeParam(0x100);
	object_param.port_type  = 0x100;
	std::vector<float> pcm(512 * 2, 0.25f);
	SetPcm(blocked_port, pcm.data());
	SetPcm(CreatePort(blocked, object_param), pcm.data());
	CaptureOutputPcm(pcm.size() * sizeof(float));

	BlockOutputs();
	std::thread pusher([&]() { Check(AdvanceAndPush(blocked, 1) == OK, "blocked push failed"); });
	WaitForBlockedOutput();
	std::fill(pcm.begin(), pcm.end(), 0.5f);
	SetPcm(blocked_port, pcm.data());
	SetAttribute(blocked_port, 1, std::array {0.5f, 0.5f});
	SetPcm(other_port, pcm.data());
	Check(AdvanceAndPush(other, 1) == OK, "push stalled behind another context");
	// Give each destroyer time to close a device of the blocked output; the backend fails if it does.
	std::thread port_destroyer([&]() { AudioOut2::AudioOut2PortDestroy(blocked_port); });
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	std::thread context_destroyer([&]() { AudioOut2::AudioOut2ContextDestroy(blocked); });
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	ReleaseOutputs();
	pusher.join();
	port_destroyer.join();
	context_destroyer.join();

	const auto output = OutputPcm();
	Check(output.size() == 3, "pushes did not reach the backend once each");
	CheckSamples(output[0], {0.5f}, "other context missed its PCM");
	CheckSamples(output[1], {0.25f}, "PCM changed while its push was in flight");
	Check(g_output_gains[0] == std::array {1.0f, 1.0f}, "gains changed while their push was in flight");
	Check(LiveDeviceCount() == 1, "destroyed port or context kept its device");
	CaptureOutputPcm(0);
	AudioOut2::AudioOut2ContextDestroy(other);
}

void TestAdvanceKeepsObjectPosition() {
	const auto context = CreateContext(4, 1);
	auto       param   = MakeParam(0x100);
	param.port_type    = 0x100;
	const auto               object = CreatePort(context, param);
	const std::vector<float> pcm(512, 0.5f);
	for (const float x: {-1.0f, 1.0f}) {
		SetAttribute(object, 3, std::array {x, 0.0f, 1.0f});
		SetPcm(object, pcm.data());
		Check(AudioOut2::AudioOut2ContextAdvance(context) == OK, "context advance failed");
	}
	CaptureOutputPcm(512 * 2 * sizeof(float));
	Check(AudioOut2::AudioOut2ContextPush(context, 1) == OK, "context push failed");
	const auto output = OutputPcm();
	Check(output.size() == 2, "a push did not play both reserved object grains");
	Check(LastSample(output[0], 2, 0) > 2 * LastSample(output[0], 2, 1),
	      "an object position set after an advance moved the advanced grain");
	Check(LastSample(output[1], 2, 1) > 2 * LastSample(output[1], 2, 0),
	      "the last reserved object grain has the wrong position");
	CaptureOutputPcm(0);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestPushTakesOnlyItsGrains() {
	const auto         context = CreateContext();
	const auto         port    = CreatePort(context, MakeParam());
	std::vector<float> pcm(512 * 2);
	const auto         advance = [&](AudioOut2::AudioOut2PortHandle target, float value) {
		std::fill(pcm.begin(), pcm.end(), value);
		SetPcm(target, pcm.data());
		Check(AudioOut2::AudioOut2ContextAdvance(context) == OK, "context advance failed");
	};
	advance(port, 0.25f);
	advance(port, 0.5f);
	CaptureOutputPcm(pcm.size() * sizeof(float));
	BlockOutputs();
	std::thread pusher([&]() {
		Check(AudioOut2::AudioOut2ContextPush(context, 1) == OK, "blocked push failed");
	});
	WaitForBlockedOutput();
	advance(CreatePort(context, MakeParam()), 0.75f);
	ReleaseOutputs();
	pusher.join();
	auto output = OutputPcm();
	Check(output.size() == 2, "a push took a grain that was reserved after it");
	CheckSamples(output[0], {0.25f}, "the first reserved grain is wrong");
	CheckSamples(output[1], {0.5f}, "the second reserved grain is wrong");

	CaptureOutputPcm(pcm.size() * sizeof(float));
	Check(AudioOut2::AudioOut2ContextPush(context, 1) == OK, "second push failed");
	output = OutputPcm();
	Check(output.size() == 1, "the grain of a new port was lost");
	CheckSamples(output[0], {0.75f}, "the grain of a new port is wrong");
	CaptureOutputPcm(0);
	AudioOut2::AudioOut2ContextDestroy(context);
}

void TestSystemState() {
	struct SystemState {
		float    loudness;
		uint32_t pad;
		uint64_t reserved[7];
	} state;
	std::memset(&state, 0xab, sizeof(state));
	auto* result = reinterpret_cast<AudioOut2::AudioOut2SystemState*>(&state);
	Check(AudioOut2::AudioOut2GetSystemState(result) == OK && state.loudness == -70.0f &&
	          state.pad == 0xabababab && state.reserved[6] == 0xababababababababull,
	      "system state did not write only the -70 loudness");
	Check(AudioOut2::AudioOut2GetSystemState(nullptr) == static_cast<int32_t>(0x80268001u),
	      "null system state was accepted");
}

void SetAudioOutput(Config::AudioOutput output, bool spatial = false) {
	Config::ConfigOptions options;
	options.audio_output = output;
	options.audio_3d_enabled = spatial;
	Config::Load(options);
}

void TestSpatialLayouts() {
	for (auto output: {Config::AudioOutput::TV, Config::AudioOutput::SoundBar,
	                   Config::AudioOutput::AVReceiver}) {
		SetAudioOutput(output);
		const size_t channels       = Libs::Audio::AudioInternal::GetMainOutput().channels;
		const auto   ctx            = CreateContext(2, 1);
		auto         param          = MakeParam(0x100);
		param.port_type             = 0x100;
		const auto             port = CreatePort(ctx, param);
		std::array<float, 512> pcm;
		pcm.fill(0.25f);
		auto render = [&](float x, float z, float spread) {
			SetAttribute(port, 3, std::array {x, 0.0f, z});
			SetAttribute(port, 4, spread);
			SetPcm(port, pcm.data());
			return PushPcm(ctx, pcm.size() * channels * sizeof(float)).at(0);
		};
		const auto left = render(-1, 1, 0), right = render(1, 1, 0);
		Check(LastSample(left, channels, 0) > 2 * LastSample(left, channels, 1) &&
		          LastSample(right, channels, 1) > 2 * LastSample(right, channels, 0),
		      "objects failed to move across front speakers");
		const auto wide = render(1, 1, 7);
		Check(std::abs(LastSample(wide, channels, 0) - LastSample(wide, channels, 1)) < 1e-4f,
		      "full spread did not envelop the listener");
		if (channels > 2) {
			const auto back = render(-1, -1, 0);
			Check(LastSample(back, channels, 4) > LastSample(back, channels, 0),
			      "rear-left source failed to reach surround speakers");
		}
		AudioOut2::AudioOut2ContextDestroy(ctx);
	}
}

void TestHeadphoneRendering() {
	for (const bool spatial: {false, true}) {
		SetAudioOutput(Config::AudioOutput::Headphones, spatial);
		const auto ctx   = CreateContext(1, 1);
		auto       param = MakeParam(0x100);
		param.port_type  = 0x100;
		const auto  port = CreatePort(ctx, param);
		PortState   state {};
		SpeakerInfo info {};
		Check(AudioOut2::AudioOut2PortGetState(port, AsState(&state)) == OK &&
		          state.flags == unsigned(spatial) && state.num_channels == (spatial ? 8 : 2),
		      "wrong 3D headphone port state");
		Check(AudioOut2::AudioOut2GetSpeakerInfo(AsInfo(&info), 1) == OK && info.type == 3 &&
		          info.flags == unsigned(spatial) &&
		          info.available_bits == (spatial ? 0xffu : 3u) &&
		          info.angles[0][0] == (spatial ? 30 : 90),
		      "wrong headphone speaker layout");
		uint32_t mask;
		for (const bool modern: {false, true}) {
			g_sdk_version = modern ? 0x09000000 : 0x08000000;
			Check(AudioOut2::AudioOut2UserGetSupportedAttributes(g_user_handle, nullptr, &mask) ==
			              OK &&
			          mask == ((spatial ? 0x3f7fu : 0xe53u) & (modern ? ~0u : 0x7ffu)),
			      "wrong 3D attribute mask");
		}
		std::array<float, 512> pcm {};
		pcm[64] = 0.5f;
		SetAttribute(port, 3, std::array {-1.f, 0.f, 0.f});
		SetPcm(port, pcm.data());
		const auto              bytes = PushPcm(ctx, 512 * 2 * sizeof(float)).at(0);
		std::array<float, 1024> samples;
		std::memcpy(samples.data(), bytes.data(), bytes.size());
		std::array<float, 2> energy {};
		std::array<int, 2>   taps {};
		for (size_t i = 0; i < samples.size(); ++i) {
			energy[i % 2] += samples[i] * samples[i];
			taps[i % 2] += std::abs(samples[i]) > 1e-5f;
		}
		Check(taps[0] > 8 && taps[1] > 8 && energy[0] > energy[1] && energy[1] > 0,
		      "headphones did not convolve the impulse for both ears");
		AudioOut2::AudioOut2ContextDestroy(ctx);
	}
}

void TestSpeakerArrayCoefficients() {
	using namespace AudioOut2;
	constexpr int invalid = static_cast<int32_t>(0x80268001u);
	// The game chooses the ordering. Here right precedes left.
	std::array<AudioOut2Position, 2> speakers {{{1, 0, 1}, {-1, 0, 1}}};
	std::vector<uint8_t>             memory(AudioOut2GetSpeakerArrayMemorySize(2, 0, 1));
	AudioOut2SpeakerArrayParam       params {speakers.data(), 2, 0, memory.data(), memory.size()};
	float                            acn_w = 0, acn_y = 0;
	for (uint32_t ordering: {0u, 1u}) {
		AudioOut2AmbisonicsDecodeParam decode {ordering};
		AudioOut2SpeakerArrayHandle    handle {};
		Check(AudioOut2SpeakerArrayCreate(&handle, &params, &decode) == OK,
		      "speaker array create failed");
		auto original = speakers;
		speakers.fill({});
		std::array<float, 2> gains {};
		auto                 pan = [&](AudioOut2Position p, float spread, bool height) {
			Check(AudioOut2GetSpeakerArrayCoefficients(handle, p, spread, gains.data(), 2, height,
			                                           .1f) == OK,
			      "VBAP query failed");
			Check(std::abs(std::hypot(gains[0], gains[1]) - 1) < 1e-5f, "panning changed power");
		};
		pan(original[0], 0, false);
		Check(gains[0] > .999f && gains[1] < .001f, "VBAP lost copied speaker directions or order");
		pan(original[1], 0, false);
		Check(gains[1] > .999f && gains[0] < .001f, "VBAP failed to isolate the left speaker");
		pan(original[1], 6.284f, false);
		Check(std::abs(gains[0] - gains[1]) < 1e-5f, "full spread was directional");
		pan({0, 1, 0}, 0, true);
		Check(std::abs(gains[0] - gains[1]) < 1e-5f,
		      "height-aware source overhead was directional");
		pan({}, 0, false);
		Check(std::abs(gains[0] - gains[1]) < 1e-5f, "near-field source was directional");
		auto ambi = [&](uint32_t channel) {
			Check(AudioOut2GetSpeakerArrayAmbisonicsCoefficients(handle, channel, gains.data(),
			                                                     2) == OK,
			      "ambisonics query failed");
		};
		ambi(ordering ? 0 : 64);
		Check(gains[0] > 0 && std::abs(gains[0] - gains[1]) < 1e-4f,
		      "W did not feed both speakers equally");
		if (ordering)
			Check(std::abs(gains[0] - std::sqrt(2.f) * acn_w) < 1e-4f, "wrong FuMa W scale");
		else
			acn_w = gains[0];
		ambi(ordering ? 2 : 65);
		Check(gains[1] > .1f && std::abs(gains[0] + gains[1]) < 1e-4f, "wrong left/right harmonic");
		if (ordering)
			Check(std::abs(gains[1] - acn_y) < 1e-4f, "FuMa and ACN axes differ");
		else
			acn_y = gains[1];
		ambi(ordering ? 15 : 99);
		Check(std::isfinite(gains[0]) && std::isfinite(gains[1]), "nonfinite higher-order decoder");
		Check(AudioOut2GetSpeakerArrayAmbisonicsCoefficients(handle, ordering ? 64 : 0,
		                                                     gains.data(), 2) == invalid &&
		          AudioOut2GetSpeakerArrayCoefficients(handle, {}, 0, gains.data(), 1, 0, .1f) ==
		              invalid,
		      "invalid coefficient query accepted");
		Check(AudioOut2SpeakerArrayDestroy(handle) == OK &&
		          AudioOut2SpeakerArrayDestroy(handle) == invalid,
		      "destroyed speaker array remained live");
		speakers = original;
	}
	std::array<AudioOut2Position, 4> tetra {{{1, 1, 1}, {-1, -1, 1}, {-1, 1, -1}, {1, -1, -1}}};
	std::vector<uint8_t>             work(AudioOut2GetSpeakerArrayMemorySize(4, 1, 0));
	params = {tetra.data(), 4, 1, work.data(), work.size()};
	AudioOut2SpeakerArrayHandle handle {};
	Check(AudioOut2SpeakerArrayCreate(&handle, &params, nullptr) == OK,
	      "3D speaker array create failed");
	std::array<float, 4> gains {};
	for (size_t i = 0; i < tetra.size(); ++i) {
		Check(AudioOut2GetSpeakerArrayCoefficients(handle, tetra[i], 0, gains.data(), 4, 1, .1f) ==
		              OK &&
		          gains[i] > .9999f,
		      "3D VBAP did not reproduce a speaker direction");
	}
	Check(AudioOut2GetSpeakerArrayCoefficients(handle, {1, -1, 1}, 0, gains.data(), 4, 0, .1f) ==
	              OK &&
	          gains[0] > .5f && gains[1] > .5f && gains[2] < 1e-5f && gains[3] > .5f,
	      "3D VBAP selected the wrong face");
	Check(AudioOut2GetSpeakerArrayAmbisonicsCoefficients(handle, 64, gains.data(), 4) == invalid,
	      "VBAP-only array returned a decoder");
	AudioOut2SpeakerArrayDestroy(handle);

	std::array<AudioOut2Position, 4> open {{{1, 0, 1}, {-1, 0, 1}, {0, 0, -1}, {0, 1, 0}}};
	params.positions       = open.data();
	params.correction_type = 1;
	params.correction_gain = 1;
	Check(AudioOut2SpeakerArrayCreate(&handle, &params, nullptr) == OK, "open hull create failed");
	Check(AudioOut2GetSpeakerArrayCoefficients(handle, {0, -1, 0}, 0, gains.data(), 4, 1, .1f) ==
	              OK &&
	          std::abs(gains[0] - 1 / std::sqrt(3.f)) < 1e-5f && gains[0] == gains[1] &&
	          gains[0] == gains[2] && gains[3] == 0,
	      "virtual bottom did not reach just the horizontal tier");
	AudioOut2SpeakerArrayDestroy(handle);
}

void TestAudioOutputs() {
	struct Expected {
		Config::AudioOutput output;
		uint8_t             type;
		uint8_t             headphone_type; // With FOLLOW_HEADPHONE_CONNECT
		uint32_t            bits;
		uint16_t            port_output;
		uint8_t             channels;
	};
	constexpr std::array<Expected, 4> cases {{
	    {Config::AudioOutput::TV, 0, 0, 0x3, 1, 2},
	    {Config::AudioOutput::AVReceiver, 1, 1, 0xff, 1, 8},
	    {Config::AudioOutput::SoundBar, 2, 2, 0x3f, 1, 6},
	    {Config::AudioOutput::Headphones, 0, 3, 0x3, 0x40, 2},
	}};
	const auto context  = CreateContext(4, 1);
	const auto stereo   = CreatePort(context, MakeParam(0x200));
	const auto surround = CreatePort(context, MakeParam(0x800));
	auto       param    = MakeParam(0x100);
	param.port_type     = 0x100;
	const auto object   = CreatePort(context, param);
	param.port_type     = 3;
	const auto pad      = CreatePort(context, param);
	param.port_type     = 2;
	const auto voice    = CreatePort(context, param);
	param.port_type     = 4;
	const auto personal = CreatePort(context, param);
	param.port_type     = 5;
	const auto aux      = CreatePort(context, param);
	param.port_type     = 6;
	const auto vibrator = CreatePort(context, param);
	const auto check_port = [](AudioOut2::AudioOut2PortHandle port, uint16_t output,
	                           uint8_t channels, int16_t volume, const char* message) {
		PortState state {};
		Check(AudioOut2::AudioOut2PortGetState(port, AsState(&state)) == OK &&
		          state.output == output && state.num_channels == channels &&
		          state.volume == volume,
		      message);
	};

	for (const auto& expected: cases) {
		SetAudioOutput(expected.output);
		for (const uint32_t flags: {0u, 1u}) {
			SpeakerInfo info {};
			Check(AudioOut2::AudioOut2GetSpeakerInfo(AsInfo(&info), flags) == OK,
			      "speaker info failed");
			const auto    type  = flags != 0 ? expected.headphone_type : expected.type;
			const int16_t front = type == 3 ? 90 : 30;
			Check(info.type == type && info.available_bits == expected.bits && info.flags == 0,
			      "speaker type or layout does not match the audio output");
			Check(info.angles[0] == Angle {front, 0} &&
			          info.angles[1] == Angle {static_cast<int16_t>(-front), 0},
			      "front speakers are not at their default angles");
			Check(info.angles[3] == Angle {-360, -360} && info.angles[8] == Angle {-360, -360},
			      "LFE or an absent speaker has an angle");
			Check((expected.bits & 0x10) == 0 || info.angles[4] == Angle {90, 0},
			      "side left speaker is not at 90 degrees");
		}
		check_port(stereo, expected.port_output, 2, -1,
		           "stereo main port state does not match the audio output");
		check_port(surround, expected.port_output, expected.channels, -1,
		           "8-channel main port is not limited to the output's channels");
		check_port(object, expected.port_output, expected.channels, -1,
		           "object port does not report the output's channels");
		check_port(pad, 4, 1, 127, "pad speaker port is not on the controller");
		check_port(vibrator, 4, 1, -1, "vibration port is not on the controller");
		check_port(voice, expected.port_output, 1, -1, "voice port did not follow the main output");
		check_port(aux, 1, 1, -1, "aux port is not on the primary output");
		// Personal ports play only on headphones without mix-to-main.
		const bool headphones = expected.port_output == 0x40;
		check_port(personal, headphones ? 0x40 : 0, headphones ? 1 : 0, -1,
		           "personal port state does not match the audio output");
	}

	Check(AudioOut2::AudioOut2GetSpeakerInfo(nullptr, 0) == static_cast<int32_t>(0x8026800Cu),
	      "null speaker info was accepted");
	SpeakerInfo info {};
	Check(AudioOut2::AudioOut2GetSpeakerInfo(AsInfo(&info), 2) ==
	          static_cast<int32_t>(0x80268001u),
	      "unknown speaker info flags were accepted");
	for (const auto port: {stereo, surround, object, pad, voice, personal, aux, vibrator}) {
		AudioOut2::AudioOut2PortDestroy(port);
	}
	AudioOut2::AudioOut2ContextDestroy(context);
}

} // namespace

namespace Libs::Audio::AudioInternal {

int AudioOutOpen(int type, uint32_t /*samples_num*/, uint32_t /*freq*/, Format /*format*/) {
	std::unique_lock lock(g_device_mutex);
	const int        handle = g_next_device++;
	g_live_devices.push_back(handle);
	if (type != 10) {
		g_device_backed_handles.push_back(handle);
	}
	g_open_waiters++;
	g_device_cv.notify_all();
	g_device_cv.wait(lock, []() { return !g_block_opens; });
	return handle;
}

void AudioOutClose(int handle) {
	std::lock_guard lock(g_device_mutex);
	const auto      it = std::find(g_live_devices.begin(), g_live_devices.end(), handle);
	Check(std::find(g_blocked_output.begin(), g_blocked_output.end(), handle) == g_blocked_output.end(),
	      "device closed during its output");
	if (it != g_live_devices.end()) {
		g_live_devices.erase(it);
	}
	const auto device_it =
	    std::find(g_device_backed_handles.begin(), g_device_backed_handles.end(), handle);
	if (device_it != g_device_backed_handles.end()) {
		g_device_backed_handles.erase(device_it);
	}
}

bool AudioOutHasDevice(int handle) {
	std::lock_guard lock(g_device_mutex);
	return std::find(g_device_backed_handles.begin(), g_device_backed_handles.end(), handle) !=
	       g_device_backed_handles.end();
}

uint32_t AudioOutOutputs(const OutputParam* params, uint32_t num, bool blocking) {
	std::unique_lock lock(g_device_mutex);
	g_output_blocking.push_back(blocking);
	if (g_block_outputs && g_blocked_output.empty()) {
		for (uint32_t i = 0; i < num; i++) {
			g_blocked_output.push_back(params[i].handle);
		}
		g_device_cv.notify_all();
		g_device_cv.wait(lock, []() { return !g_block_outputs; });
		g_blocked_output.clear();
	}
	g_output_gains.clear();
	if (g_capture_bytes != 0) {
		for (uint32_t i = 0; i < num; i++) {
			const auto* bytes = static_cast<const uint8_t*>(params[i].data);
			g_output_pcm.emplace_back(bytes, bytes + g_capture_bytes);
			g_output_gains.push_back(params[i].gains != nullptr
			                             ? std::array {params[i].gains[0], params[i].gains[1]}
			                             : std::array {1.0f, 1.0f});
		}
	}
	return 0;
}

} // namespace Libs::Audio::AudioInternal

namespace Libs::LibKernel {

uint64_t KYTY_SYSV_ABI KernelGetProcessTime() {
	return g_process_time_frozen ? g_process_time.load() : g_process_time.fetch_add(1000);
}

int KYTY_SYSV_ABI KernelGetProsperoCompiledSdkVersion(uint32_t* version) {
	*version = g_sdk_version;
	return OK;
}

} // namespace Libs::LibKernel

int main() {
	Config::Initialize();
	// The other cases read 8-channel port states, which a 7.1 receiver reports unclamped.
	SetAudioOutput(Config::AudioOutput::AVReceiver);
	Check(AudioOut2::AudioOut2UserCreate(1000, &g_user_handle) == OK, "test user create failed");
	TestUserSupportedAttributes();
	TestSlotReuse();
	SetAudioOutput(Config::AudioOutput::TV);
	TestObjectPortCapacityPerContext();
	SetAudioOutput(Config::AudioOutput::AVReceiver);
	TestContextPortLimits();
	TestContextCapacityParameters();
	TestFullTableRecovers();
	TestConcurrentCreates();
	TestContextDestroyCancelsPendingCreate();
	TestSynchronousDevicePushBypassesModelledQueue();
	TestSynchronousPushLeavesFreeEntry();
	TestFloat12ChannelPortOutputsPcm();
	TestAsynchronousDevicePushKeepsQueueBounded();
	TestHandleWithoutPcmDoesNotBypassQueue();
	TestPushConsumesPcm();
	TestAdvanceKeepsPortState();
	TestQueueDrainsAtExactGrainRate();
	TestQueueLevelResults();
	TestPcmCopiedBeforeScratchBufferReuse();
	TestPortGainAndValidation();
	SetAudioOutput(Config::AudioOutput::TV);
	TestObjectGainAndAmbisonics();
	TestObjectBusRouting();
	TestBlockedPushOnlyHoldsItsContext();
	TestAdvanceKeepsObjectPosition();
	TestPushTakesOnlyItsGrains();
	TestSpatialLayouts();
	TestHeadphoneRendering();
	TestSpeakerArrayCoefficients();
	TestAudioOutputs();
	TestSystemState();
	Check(AudioOut2::AudioOut2UserDestroy(g_user_handle) == OK, "test user destroy failed");
	std::printf("AudioOut2PortTests: all cases passed\n");
	return 0;
}
