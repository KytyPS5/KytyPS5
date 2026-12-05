// Exercise sampler controls and rendering without a host audio device.
#include "libs/ngs2.cpp"

#include <bit>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <numbers>
#include <thread>

using namespace Libs::Audio::Ngs2;

namespace {

void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "Ngs2SamplerTests: %s\n", message);
		std::abort();
	}
}

struct Fixture {
	Ngs2Internal      system;
	Ngs2RackInternal  rack {};
	Ngs2VoiceInternal voice;

	Fixture(uint32_t rate, uint32_t channels = 1, Ngs2RackType type = Ngs2RackType::Sampler,
	        uint32_t waveform_type = 0x12) {
		system.option.sample_rate = 48000;
		system.option.num_grain_samples = 256;
		rack.ngs                  = &system;
		rack.type                 = type;
		voice.rack                = &rack;
		SetCapacity(4);
		struct Setup {
			Ngs2VoiceParamHeader header {40, 0, 0x10000000};
			Ngs2WaveformFormat   format;
			uint32_t             flags = 0, reserved = 0;
		} setup;
		setup.header.id = type == Ngs2RackType::Sampler ? 0x10000000 : 0x40010000;
		setup.format    = {waveform_type, channels, rate};
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &setup.header) == OK,
		      "sampler setup failed");
		voice.SetEvent(1);
	}

	void SetCapacity(uint32_t capacity) {
		if (rack.type == Ngs2RackType::Sampler) {
			rack.option.sampler.max_waveform_blocks = capacity;
		} else {
			rack.option.custom_sampler.max_waveform_blocks = capacity;
			rack.option.custom_sampler.custom_rack_option.state_size = sizeof(Ngs2CustomSamplerVoiceState);
			rack.option.custom_sampler.custom_rack_option.num_buffers = 1;
		}
	}

	Ngs2SamplerVoiceState State() {
		Ngs2SamplerVoiceState state {};
		if (rack.type == Ngs2RackType::CustomSampler) {
			Ngs2CustomSamplerVoiceState custom {};
			Check(Ngs2VoiceGetState(reinterpret_cast<uintptr_t>(&voice), &custom.voice_state,
			                       sizeof(custom)) == OK, "custom sampler state failed");
			state.voice_state = custom.voice_state;
			state.num_decoded_samples = custom.num_decoded_samples;
			state.decoded_data_size = custom.decoded_data_size;
			state.waveform_data = custom.waveform_data;
			state.user_data = custom.user_data;
		} else {
			Check(Ngs2VoiceGetState(reinterpret_cast<uintptr_t>(&voice), &state.voice_state,
			                       sizeof(state)) == OK, "sampler state failed");
		}
		return state;
	}

	int QueueBlocks(const void* data, const Ngs2WaveformBlock* blocks, uint32_t count,
	                uint32_t flags) {
		struct Blocks {
			Ngs2VoiceParamHeader     header {32, 0, 0x10000001};
			const void*              data;
			uint32_t                 flags, count;
			const Ngs2WaveformBlock* blocks;
		} param {{32, 0, 0x10000001}, data, flags, count, blocks};
		param.header.id = rack.type == Ngs2RackType::Sampler ? 0x10000001 : 0x40010001;
		return Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &param.header);
	}

	void Queue(const int16_t* data, uint32_t frames, uint32_t flags, uint32_t repeats = 0,
	           uint32_t skip = 0) {
		const Ngs2WaveformBlock block {
		    0, size_t(frames + skip) * voice.channels * sizeof(int16_t), repeats, skip, frames, 0,
		    123};
		Check(QueueBlocks(data, &block, 1, flags) == OK, "sampler queue failed");
	}

	void Render(uint32_t frames) {
		voice.rendered = false;
		Ngs2RenderVoice(voice, {}, frames);
		Ngs2PublishVoiceState(voice);
	}

	void Pitch(float ratio) {
		struct {
			Ngs2VoiceParamHeader header;
			float                ratio;
			uint32_t             reserved = 0;
		} param {{16, 0, rack.type == Ngs2RackType::Sampler ? 0x10000005u : 0x40010005u}, ratio};
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &param.header) == OK,
		      "pitch control failed");
	}
};

// The resampler plays a source 3 samples late. Rendering those 3 samples of a voice whose list
// stays open makes its next grain start with the source's first sample.
void RenderLag(Ngs2VoiceInternal& voice) {
	voice.rendered = false;
	Ngs2RenderVoice(voice, {}, 3);
}

// Whether every byte from `first` to `last` is `value`.
template <typename It>
bool AllBytes(It first, It last, uint8_t value) {
	return std::all_of(first, last, [value](uint8_t b) { return b == value; });
}

void TestStereoPan() {
	Ngs2PanWork work;
	Check(Ngs2PanInit(&work, nullptr, 360.0f, 2) == OK, "pan init failed");
	Check(work.speaker_angles[0] == 270.0f && work.speaker_angles[1] == 90.0f,
	      "pan init did not install the default speaker positions");
	auto pan = [&](float angle, float distance = 1.0f) {
		const Ngs2PanParam   param {angle, distance, 1.0f, 1.0f};
		std::array<float, 2> matrix {};
		Check(Ngs2PanGetVolumeMatrix(&work, &param, 1, 2, matrix.data()) == OK,
		      "pan matrix failed");
		return matrix;
	};
	const auto left  = pan(270.0f);
	const auto right = pan(90.0f);
	Check(std::abs(left[0] - 1.0f) < 1e-6f && std::abs(left[1]) < 1e-6f,
	      "270 degrees should be hard left");
	Check(std::abs(right[1] - 1.0f) < 1e-6f && std::abs(right[0]) < 1e-6f,
	      "90 degrees should be hard right");
	const auto centre = pan(0.0f);
	Check(std::abs(centre[0] - centre[1]) < 1e-6f &&
	          std::abs(centre[0] - std::numbers::sqrt2_v<float> / 2.0f) < 1e-6f,
	      "0 degrees should be centred");
	const auto opposite = pan(90.0f, -1.0f);
	Check(std::abs(opposite[0] - left[0]) < 1e-6f && std::abs(opposite[1] - left[1]) < 1e-6f,
	      "negative pan distance did not reverse direction");

	// L is across zero from R; positions need not use the default 180-degree separation.
	const float speakers[] = {320.0f, 40.0f};
	Check(Ngs2PanInit(&work, speakers, 360.0f, 2) == OK, "custom pan init failed");
	const auto custom_left  = pan(320.0f);
	const auto custom_right = pan(40.0f);
	Check(std::abs(custom_left[0] - 1.0f) < 1e-6f && std::abs(custom_left[1]) < 1e-6f &&
	          std::abs(custom_right[1] - 1.0f) < 1e-6f && std::abs(custom_right[0]) < 1e-6f,
	      "custom speaker positions were ignored");
	const auto front = pan(0.0f);
	const auto rear  = pan(180.0f);
	Check(std::abs(front[0] - front[1]) < 1e-6f && std::abs(rear[0] - rear[1]) < 1e-6f,
	      "custom speaker arcs did not meet at their midpoints");
	for (float angle: {-40.0f, 320.0f, 680.0f}) {
		const auto wrapped = pan(angle);
		Check(std::abs(wrapped[0] - custom_left[0]) < 1e-6f &&
		          std::abs(wrapped[1] - custom_left[1]) < 1e-6f,
		      "source pan angle did not wrap across zero");
	}
	const float wrapped_speakers[] = {-40.0f, 400.0f};
	Check(Ngs2PanInit(&work, wrapped_speakers, 360.0f, 2) == OK, "wrapped speaker pan init failed");
	const auto wrapped_front = pan(0.0f);
	Check(std::abs(wrapped_front[0] - front[0]) < 1e-6f &&
	          std::abs(wrapped_front[1] - front[1]) < 1e-6f,
	      "speaker angles did not wrap across zero");

	// All gains for one destination must be adjacent, even for a non-square input matrix.
	const Ngs2PanParam params[] = {
	    {320.0f, 1.0f, 0.25f, 0.0f}, {40.0f, 1.0f, 0.75f, 0.0f}, {320.0f, 1.0f, 0.5f, 0.0f}};
	float matrix[6] {};
	Check(Ngs2PanGetVolumeMatrix(&work, params, 3, 2, matrix) == OK,
	      "multi-input pan matrix failed");
	const float expected[] = {0.25f, 0.0f, 0.5f, 0.0f, 0.75f, 0.0f};
	for (size_t i = 0; i < std::size(matrix); i++) {
		Check(std::abs(matrix[i] - expected[i]) < 1e-6f,
		      "pan matrix channel order or FBW level is incorrect");
	}

	const auto      degrees           = pan(17.0f, 0.4f);
	constexpr float radians           = 2.0f * std::numbers::pi_v<float>;
	const float     radian_speakers[] = {-40.0f / 360.0f * radians, 400.0f / 360.0f * radians};
	Check(Ngs2PanInit(&work, radian_speakers, radians, 2) == OK, "radian pan init failed");
	const auto in_radians = pan(17.0f / 360.0f * radians, 0.4f);
	Check(std::abs(degrees[0] - in_radians[0]) < 1e-6f &&
	          std::abs(degrees[1] - in_radians[1]) < 1e-6f,
	      "degree and radian panning disagree");
	Check(Ngs2PanInit(&work, nullptr, radians, 2) == OK &&
	          std::abs(work.speaker_angles[0] - 0.75f * radians) < 1e-6f &&
	          std::abs(work.speaker_angles[1] - 0.25f * radians) < 1e-6f,
	      "default speaker angles did not use the requested units");

	const float narrow_and_large_layouts[][2] = {
	    {100.0f, std::nextafter(100.0f, 101.0f)}, {0.0f, -1e-20f}, {1e20f, 40.0f}};
	for (const auto& speakers: narrow_and_large_layouts) {
		Check(Ngs2PanInit(&work, speakers, 360.0f, 2) == OK,
		      "distinct finite speaker positions were rejected");
		const auto endpoint_left  = pan(speakers[0]);
		const auto endpoint_right = pan(speakers[1]);
		Check(std::abs(endpoint_left[0] - 1.0f) < 1e-6f && std::abs(endpoint_left[1]) < 1e-6f &&
		          std::abs(endpoint_right[1] - 1.0f) < 1e-6f && std::abs(endpoint_right[0]) < 1e-6f,
		      "speaker angle normalization lost distinct endpoints");
	}

	const float duplicate_speakers[] = {0.0f, 360.0f};
	Check(Ngs2PanInit(&work, duplicate_speakers, 360.0f, 2) == static_cast<int32_t>(0x804a8451u),
	      "coincident speaker positions were accepted");
}

void TestWaveformQueueCapacity() {
	constexpr int32_t full = static_cast<int32_t>(0x804a8054u);
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		for (uint32_t capacity: {1u, 4u, 16u}) {
			// A twin without the rejected requests plays on alongside.
			Fixture f(48000, 1, rack), twin(48000, 1, rack);
			const int16_t pcm[] = {8192, 16384};
			const int16_t replacement[] = {24576, 4096};
			std::vector<Ngs2WaveformBlock> blocks(capacity + 1);
			for (uint32_t i = 0; i < blocks.size(); ++i) {
				blocks[i] = {0, sizeof(pcm), 0, 0, 2, 0, i + 1};
			}
			for (auto* fixture: {&f, &twin}) {
				fixture->SetCapacity(capacity);
				fixture->system.option.num_grain_samples = 1;
				Check(fixture->QueueBlocks(pcm, blocks.data(), capacity, 1) == OK,
				      "configured waveform capacity was not available");
				fixture->Render(1);
			}
			Check(f.QueueBlocks(replacement, blocks.data(), 1, 0) == full,
			      "full waveform queue accepted another guest buffer");
			Check(f.QueueBlocks(replacement, blocks.data(), capacity + 1, 4) == full,
			      "a CLEAR of more blocks than the capacity was not rejected as full");
			Check(f.voice.blocks.size() == capacity && f.voice.accepts_blocks &&
			          f.voice.decoded_samples == 1 && f.voice.decoded_bytes == sizeof(int16_t),
			      "rejected waveform request changed playback or stream continuity");
			for (uint32_t i = 0; i < capacity; ++i) {
				Check(f.voice.blocks[i].data == reinterpret_cast<const uint8_t*>(pcm) &&
				          f.voice.blocks[i].info.user_data == i + 1 &&
				          f.voice.blocks[i].data_cursor == (i == 0 ? sizeof(int16_t) : 0u),
				      "rejected waveform request replaced an outstanding block");
			}
			f.Render(4);
			twin.Render(4);
			Check(f.voice.samples == std::vector<float> {0, 0, 0.25f, 0.5f} &&
			          f.voice.samples == twin.voice.samples &&
			          f.voice.blocks.size() == twin.voice.blocks.size() &&
			          f.voice.blocks.size() < capacity,
			      "queue rejection changed partially played source audio");
			const auto left = f.voice.blocks.size();
			Check(f.QueueBlocks(replacement, blocks.data(), 1, 1) == OK &&
			          f.voice.blocks.size() == left + 1,
			      "completed waveform block did not release its queue slot");
			const auto progress = f.State();
			Check(f.QueueBlocks(replacement, blocks.data(), 1, 5) == OK &&
			          f.voice.blocks.size() == 1 &&
			          f.voice.decoded_samples == progress.num_decoded_samples &&
			          f.voice.decoded_bytes == progress.decoded_data_size,
			      "CLEAR failed to replace a full queue while preserving progress");
			// The replacement plays once, after the samples the history kept.
			f.Render(8);
			const std::array<float, 3> played {0.75f, 0.125f, 0};
			Check(!std::ranges::search(f.voice.samples, played).empty() &&
			          std::ranges::count(f.voice.samples, 0.75f) == 1,
			      "CLEAR retained an old source");
		}
	}
}

struct PcmRing {
	static constexpr uint32_t block_frames = 7, block_count = 64;
	Fixture& fixture;
	std::array<std::array<int16_t, block_frames * 2>, 4> buffers {};
	uint32_t next_block = 0, completed = 0;

	void QueueNext(uint32_t slot) {
		auto& buffer = buffers[slot];
		for (uint32_t i = 0; i < block_frames; ++i) {
			buffer[2 * i] = static_cast<int16_t>(100 + (next_block * block_frames + i) * 16);
			buffer[2 * i + 1] = -buffer[2 * i];
		}
		const Ngs2WaveformBlock block {0, sizeof(buffer), 0, 0, block_frames, 0, slot};
		++next_block;
		Check(fixture.QueueBlocks(buffer.data(), &block, 1, next_block == block_count ? 0 : 1) == OK,
		      "released ring buffer could not be queued again");
	}
};

void KYTY_SYSV_ABI RefillPcmRing(const Ngs2VoiceCallbackInfo* info) {
	auto& ring = *reinterpret_cast<PcmRing*>(info->data);
	const auto slot = ring.completed++ % ring.buffers.size();
	Check(info->flag == 1 && info->attributes == 0 && info->user == slot &&
	          info->block_data == ring.buffers[slot].data() &&
	          info->size == sizeof(ring.buffers[slot]),
	      "ring completion callback released the wrong source buffer");
	for (const auto& block: ring.fixture.voice.blocks) {
		Check(block.data != reinterpret_cast<const uint8_t*>(ring.buffers[slot].data()),
		      "completion callback retained the buffer about to be overwritten");
	}
	if (ring.next_block < PcmRing::block_count) {
		ring.QueueNext(static_cast<uint32_t>(slot));
	}
}

void TestWaveformRingReuse() {
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		Fixture f(48000, 2, rack);
		PcmRing ring {f};
		f.voice.callback = reinterpret_cast<uintptr_t>(&RefillPcmRing);
		f.voice.callback_data = reinterpret_cast<uintptr_t>(&ring);
		f.voice.callback_flags = 1;
		for (uint32_t slot = 0; slot < ring.buffers.size(); ++slot) {
			ring.QueueNext(slot);
		}
		constexpr std::array<uint32_t, 6> grains {1, 16, 3, 29, 2, 11};
		constexpr auto total_frames = PcmRing::block_frames * PcmRing::block_count;
		// The output lags the source by 3 samples, and the reader reads as many as it outputs.
		uint32_t rendered = 0, grain_index = 0;
		while (rendered < total_frames + 3) {
			const auto grain =
			    std::min(grains[grain_index++ % grains.size()], total_frames + 3 - rendered);
			f.Render(grain);
			for (uint32_t i = 0; i < grain; ++i) {
				const uint32_t frame    = rendered + i;
				const float    expected = frame < 3 ? 0.0f : (100 + (frame - 3) * 16) / 32768.0f;
				Check(f.voice.samples[i] == expected && f.voice.samples[grain + i] == -expected,
				      "ring buffer reuse replayed overwritten data or mixed stereo channels");
			}
			rendered += grain;
			// The last grain ends the voice, whose state then reads as zeros.
			const auto decoded = f.voice.decoded_samples;
			const auto read    = std::min(rendered, total_frames);
			Check(f.voice.blocks.size() <= ring.buffers.size() &&
			          decoded >= read && decoded - read < 256 &&
			          f.voice.decoded_bytes == decoded * 4 &&
			          ring.completed == decoded / PcmRing::block_frames,
			      "ring playback lost queue capacity or decoded progress");
			if (decoded < total_frames) {
				const auto slot = (decoded / PcmRing::block_frames) % ring.buffers.size();
				Check(f.voice.WaveformData() == reinterpret_cast<const uint8_t*>(
				          ring.buffers[slot].data() + (decoded % PcmRing::block_frames) * 2),
				      "ring read address did not track the active source buffer");
			}
		}
		Check(f.voice.blocks.empty() && f.voice.state == Ngs2VoicePlayState::Empty &&
		          ring.completed == PcmRing::block_count,
		      "finite ring stream did not release all buffers and finish");
	}
}

void TestProgressDrivenWaveformRing() {
	const auto source_sample = [](uint64_t frame) {
		return static_cast<int16_t>(static_cast<int32_t>((frame * 43) % 32768) - 16384);
	};
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		// The ring plays as the whole source queued as one block.
		Fixture              f(44100, 2, rack), reference(44100, 2, rack);
		std::vector<int16_t> whole(32768 * 2);
		for (uint32_t i = 0; i < 32768; ++i) {
			whole[i * 2]     = source_sample(i);
			whole[i * 2 + 1] = static_cast<int16_t>(-whole[i * 2]);
		}
		reference.Queue(whole.data(), 32768, 1);
		std::array<std::array<int16_t, 1024 * 2>, 4> buffers {};
		uint64_t submitted = 0, decoded_bytes = 0;
		uint32_t slot = 0;
		const auto refill = [&](uint32_t frames) {
			auto& buffer = buffers[slot];
			for (const auto& block: f.voice.blocks) {
				Check(block.data != reinterpret_cast<const uint8_t*>(buffer.data()),
				      "decoded progress allowed the guest to overwrite an outstanding ring buffer");
			}
			for (uint32_t i = 0; i < frames; ++i) {
				buffer[i * 2] = source_sample(submitted + i);
				buffer[i * 2 + 1] = -buffer[i * 2];
			}
			const Ngs2WaveformBlock block {0, frames * 4u, 0, 0, frames, 0, slot};
			Check(f.QueueBlocks(buffer.data(), &block, 1, 1) == OK,
			      "progress-driven ring exhausted its waveform slots");
			submitted += frames;
			slot = (slot + 1) % buffers.size();
		};
		refill(1024);
		for (uint32_t grain = 0; grain < 128; ++grain) {
			f.Render(256);
			reference.Render(256);
			Check(f.voice.samples == reference.voice.samples &&
			          std::ranges::any_of(f.voice.samples, [](float s) { return s != 0.0f; }),
			      "progress-driven ring replayed overwritten music samples");
			const auto state = f.State();
			const auto delta = state.decoded_data_size - decoded_bytes;
			Check(state.decoded_data_size >= decoded_bytes && delta <= sizeof(buffers[0]) &&
			          delta % 4 == 0 && state.num_decoded_samples * 4 == state.decoded_data_size &&
			          state.num_decoded_samples <= submitted,
			      "published sampler progress does not describe decoded source data");
			decoded_bytes = state.decoded_data_size;
			if (delta != 0) {
				refill(static_cast<uint32_t>(delta / 4));
			}
		}
		Check(decoded_bytes > 28 * sizeof(buffers[0]), "ring test did not exercise repeated buffer reuse");
	}
}

void TestStreamingResample() {
	// Two blocks play as one: the reader carries its history and phase across their boundary.
	Fixture              f(44100, 2), whole(44100, 2);
	std::vector<int16_t> pcm(441 * 2);
	for (int i = 0; i < 441; ++i) {
		pcm[i * 2]     = static_cast<int16_t>(i * 32);
		pcm[i * 2 + 1] = static_cast<int16_t>(-i * 32);
	}
	f.Queue(pcm.data(), 200, 1);
	f.Queue(pcm.data() + 400, 241, 0);
	whole.Queue(pcm.data(), 441, 0);
	for (uint32_t grain = 0; grain < 4; ++grain) {
		// Three grains read 440 of the 441 samples; the fourth runs short and ends the voice.
		Check(f.voice.state == Ngs2VoicePlayState::Playing, "streaming voice ended early");
		f.Render(160);
		whole.Render(160);
		Check(f.voice.samples == whole.voice.samples,
		      "resampling discontinuity across grain or block boundary");
		for (uint32_t i = 0; i < 160; ++i) {
			Check(f.voice.samples[160 + i] == -f.voice.samples[i], "stereo channels were mixed");
		}
	}
	Check(f.voice.blocks.empty(), "final streaming block did not finish");
	Check(f.voice.state == Ngs2VoicePlayState::Empty, "finished voice remained active");
	Check(f.voice.decoded_samples == 441 && f.voice.decoded_bytes == pcm.size() * 2,
	      "streaming progress does not match consumed source data");
}

// One encoded mono block with one nonzero spectral coefficient.
constexpr std::array<uint8_t, 36> ATRAC9_MONO_BLOCK {0, 0, 0x04, 0x20, 0x04, 0xc0, 0, 0, 0x1f, 0xc0};

void TestAtrac9Vibration() {
	using namespace Libs::Audio::Ajm;
	for (uint8_t index: {7, 6}) {
		const int channels = index - 5;
		std::array<uint8_t, 4> config {0xfe, static_cast<uint8_t>(0x70 | (index << 1)), 0x03, 0xf0};
		const auto original = config;
		AjmAt9Decoder decoder(channels, 48000, AjmSampleEncoding::Float, 0);
		const auto initialized = decoder.Initialize(config.data(), config.size());
		AjmSidebandDecAt9CodecInfo info {};
		decoder.WriteCodecInfo(&info, sizeof(info), initialized);
		Check(initialized.result == OK && initialized.format.channel_num == channels &&
		          initialized.format.sampling_frequency == 48000 && info.frame_samples == 256 &&
		          info.frames_in_super_frame == 4 && info.super_frame_size == 128 &&
		          config == original,
		      "ATRAC9 vibration config returned incorrect geometry or changed input");
		Atrac9CodecInfo parsed {};
		Check(AjmAt9GetCodecInfo(config.data(), parsed) && parsed.channels == channels &&
		          parsed.samplingRate == 48000 && parsed.frameSamples == 256 &&
		          parsed.framesInSuperframe == 4 && parsed.superframeSize == 128,
		      "vibration codec info differs from decoder metadata");

		// Enlarge the superframe for the synthetic blocks and compare ordinary mono/dual mono.
		config[2] = 0x0b;
		Check(decoder.Initialize(config.data(), config.size()).result == OK,
		      "ATRAC9 fixture initialization failed");
		config[1] -= 12;
		auto reference = std::unique_ptr<void, decltype(&Atrac9ReleaseHandle)>(
		    Atrac9GetHandle(), Atrac9ReleaseHandle);
		Check(reference != nullptr && Atrac9InitDecoder(reference.get(), config.data()) == 0,
		      "ATRAC9 reference initialization failed");
		std::array<uint8_t, 384> encoded {};
		for (int frame = 0; frame < 4; ++frame) {
			for (int channel = 0; channel < channels; ++channel) {
				auto block = encoded.begin() + (frame * channels + channel) * ATRAC9_MONO_BLOCK.size();
				std::copy(ATRAC9_MONO_BLOCK.begin(), ATRAC9_MONO_BLOCK.end(), block);
				if (frame != 0) *block |= 0x80;
			}
		}
		std::vector<float> actual(4 * 256 * channels), expected(actual.size());
		size_t offset = 0;
		for (int frame = 0; frame < 4; ++frame) {
			int used = 0;
			Check(Atrac9DecodeF32(reference.get(), encoded.data() + offset,
			                       expected.data() + frame * 256 * channels, &used, 0) == 0 &&
			          used == channels * ATRAC9_MONO_BLOCK.size(),
			      "ATRAC9 reference decoding failed");
			offset += used;
		}
		for (int pass = 0; pass < 2; ++pass) {
			if (pass != 0) decoder.Reset();
			const auto decoded = decoder.Decode(encoded.data(), encoded.size(), actual.data(),
			                                      actual.size() * sizeof(float), true, nullptr);
			Check(decoded.result == OK && decoded.frames == 4 &&
			          decoded.input_consumed == encoded.size() &&
			          decoded.output_written == actual.size() * sizeof(float) &&
			          actual == expected && std::ranges::any_of(actual, [](float sample) {
				          return std::abs(sample) > 0.00001f;
			          }),
			      "ATRAC9 vibration decoding or reset differs from mono/dual mono");
		}
		{
			auto invalid = original;
			invalid[0] = 0;
			Check(decoder.Initialize(invalid.data(), invalid.size()).result != OK &&
			          !AjmAt9GetCodecInfo(invalid.data(), parsed),
			      "ATRAC9 vibration accepted an invalid header");
			invalid = original;
			invalid[1] |= 1;
			Check(decoder.Initialize(invalid.data(), invalid.size()).result != OK &&
			          !AjmAt9GetCodecInfo(invalid.data(), parsed),
			      "ATRAC9 vibration accepted an unsupported extension");
		}
	}
}

void TestAtrac9Discrete() {
	using namespace Libs::Audio::Ajm;
	constexpr std::array<uint8_t, 4> captured {0x30, 0x72, 0xc0, 0xfe};
	struct Geometry { uint32_t channels, rate_index, rate, samples, frames, bytes; };
	for (const auto [channels, rate_index, rate, samples, frames, bytes]:
	     {Geometry {12, 7, 48000, 256, 4, 64}, Geometry {16, 4, 24000, 128, 1, 96},
	      Geometry {64, 1, 12000, 64, 4, 96}}) {
		const uint32_t word = 0x30000000u | (rate_index << 20u) | ((channels - 1u) << 14u) |
		                      ((bytes - 1u) << 2u) | (frames == 4 ? 2u : 0u);
		std::array<uint8_t, 4> config {uint8_t(word >> 24u), uint8_t(word >> 16u),
		                               uint8_t(word >> 8u), uint8_t(word)};
		const auto original = config;
		AjmAt9Decoder decoder(channels, rate, AjmSampleEncoding::S16, 0);
		const auto initialized = decoder.Initialize(config.data(), config.size());
		AjmSidebandDecAt9CodecInfo info {};
		decoder.WriteCodecInfo(&info, sizeof(info), initialized);
		Atrac9CodecInfo parsed {};
		Check(initialized.result == OK && initialized.format.channel_num == channels &&
		          initialized.format.sampling_frequency == rate && info.frame_samples == samples &&
		          info.frames_in_super_frame == frames && info.super_frame_size == bytes * frames * channels &&
		          AjmAt9GetCodecInfo(config.data(), parsed) && parsed.channels == channels &&
		          parsed.samplingRate == rate && parsed.frameSamples == samples &&
		          parsed.framesInSuperframe == frames && parsed.superframeSize == bytes * frames * channels &&
		          config == original && (channels != 12 || config == captured),
		      "ATRAC9 discrete metadata or channel limit is incorrect");
	}

	// The existing mono fixture's constant gradient/scalefactors give 24 nine-bit
	// coefficients. Ignored extension bits vary frame lengths independently of PCM.
	std::array<std::array<std::vector<uint8_t>, 4>, 12> blocks;
	std::array<size_t, 12> channel_bytes {};
	std::array<size_t, 4> frame_ends {};
	std::vector<uint8_t> encoded;
	for (unsigned frame = 0; frame < 4; ++frame) {
		for (unsigned channel = 0; channel < 12; ++channel) {
			auto& block = blocks[channel][frame];
			unsigned position = 0;
			auto put = [&](unsigned value, unsigned bits) {
				for (unsigned bit = bits; bit != 0; --bit) {
					if (position % 8 == 0) block.push_back(0);
					block.back() |= ((value >> (bit - 1)) & 1u) << (7u - position++ % 8u);
				}
			};
			put(frame != 0, 1); // First frame, fresh band parameters, three bands, no BEX.
			put(0, 6);
			put(0, 14); // Gradient mode/start/end, then constant value 16.
			put(16, 5);
			put(16, 5);
			put(0, 4);
			put(1, 1); // Optional ignored extension payload of 0/8/16/24 bits.
			put(0, 2);
			put((channel % 4) * 8, 5);
			put(0, (channel % 4) * 8);
			put(1, 2); // CLC scale factors: two bits each, base 24.
			put(0, 2);
			put(24, 5);
			for (unsigned unit = 0; unit < 10; ++unit) put(0, 2);
			const int coefficient = int((channel + 1) * (frame + 1) * 4);
			put(unsigned(channel % 2 ? -coefficient : coefficient) & 0x1ffu, 9);
			for (unsigned coefficient = 1; coefficient < 24; ++coefficient) put(0, 9);
			encoded.insert(encoded.end(), block.begin(), block.end());
			channel_bytes[channel] += block.size();
			if (frame == 3) {
				Check(channel_bytes[channel] < 256, "ATRAC9 test channel has no padding");
				encoded.insert(encoded.end(), 256 - channel_bytes[channel], 0x01);
			}
		}
		frame_ends[frame] = encoded.size();
	}
	Check(encoded.size() == 3072 && blocks[0][0].size() != blocks[3][0].size(),
	      "ATRAC9 discrete fixture did not exercise distinct channel padding");

	for (auto encoding: {AjmSampleEncoding::S16, AjmSampleEncoding::S32,
	                     AjmSampleEncoding::Float}) {
		const size_t sample_bytes = AjmBytesPerSample(encoding);
		const size_t row_bytes = 12 * sample_bytes;
		const size_t frame_bytes = 256 * row_bytes;
		std::vector<uint8_t> expected(4 * frame_bytes), mono(256 * sample_bytes);
		for (unsigned channel = 0; channel < 12; ++channel) {
			auto reference = std::unique_ptr<void, decltype(&Atrac9ReleaseHandle)>(
			    Atrac9GetHandle(), Atrac9ReleaseHandle);
			std::array<uint8_t, 4> mono_config {0xfe, 0x70, 0x07, 0xf0};
			Check(reference && Atrac9InitDecoder(reference.get(), mono_config.data()) == 0,
			      "ATRAC9 discrete mono reference initialization failed");
			for (unsigned frame = 0; frame < 4; ++frame) {
				int used = 0, result = -1;
				std::array<uint8_t, 64> input {}; // LibAtrac9's bit reader peeks past the final byte.
				std::copy(blocks[channel][frame].begin(), blocks[channel][frame].end(), input.begin());
				switch (encoding) {
					case AjmSampleEncoding::S16:
						result = Atrac9Decode(reference.get(), input.data(),
						                      reinterpret_cast<int16_t*>(mono.data()), &used, 0);
						break;
					case AjmSampleEncoding::S32:
						result = Atrac9DecodeS32(reference.get(), input.data(),
						                         reinterpret_cast<int32_t*>(mono.data()), &used, 0);
						break;
					case AjmSampleEncoding::Float:
						result = Atrac9DecodeF32(reference.get(), input.data(),
						                         reinterpret_cast<float*>(mono.data()), &used, 0);
						break;
				}
				Check(result == 0 && used == blocks[channel][frame].size(),
				      "ATRAC9 discrete mono reference did not consume its exact frame");
				for (unsigned sample = 0; sample < 256; ++sample) {
					std::memcpy(expected.data() + (frame * 256 + sample) * row_bytes +
					                channel * sample_bytes,
					            mono.data() + sample * sample_bytes, sample_bytes);
				}
			}
		}
		Check(std::ranges::any_of(expected, [](uint8_t byte) { return byte != 0; }),
		      "ATRAC9 discrete reference unexpectedly contains only silence");
		AjmAt9Decoder decoder(12, 48000, encoding, 0);
		Check(decoder.Initialize(captured.data(), captured.size()).result == OK,
		      "ATRAC9 discrete decoder initialization failed");
		std::vector<uint8_t> actual(expected.size() + 32, 0xa5);
		auto decode = [&](size_t input_size, size_t output_size) {
			return decoder.Decode(encoded.data(), input_size, actual.data() + 16,
			                      output_size, true, nullptr);
		};
		const auto partial = decode(encoded.size() - 1, expected.size());
		const auto short_output = decode(encoded.size(), frame_bytes - 1);
		Check(partial.result == AJM_RESULT_PARTIAL_INPUT && partial.frames == 0 &&
		          partial.input_consumed == 0 && partial.output_written == 0 &&
		          short_output.result == AJM_RESULT_NOT_ENOUGH_ROOM && short_output.frames == 0 &&
		          short_output.input_consumed == 0 && short_output.output_written == 0 &&
		          std::ranges::all_of(actual, [](uint8_t byte) { return byte == 0xa5; }),
		      "ATRAC9 discrete partial input/output consumed data or wrote PCM");
		for (unsigned pass = 0; pass < 2; ++pass) {
			if (pass != 0) decoder.Reset();
			const auto result = decode(encoded.size(), expected.size());
			Check(result.result == OK && result.frames == 4 &&
			          result.input_consumed == encoded.size() &&
			          result.output_written == expected.size() && result.total_decoded_samples == 1024 &&
			          std::equal(expected.begin(), expected.end(), actual.begin() + 16) &&
			          std::all_of(actual.begin(), actual.begin() + 16, [](auto b) { return b == 0xa5; }) &&
			          std::all_of(actual.end() - 16, actual.end(), [](auto b) { return b == 0xa5; }),
			      "ATRAC9 discrete interleave, per-channel padding, reset or PCM bounds differ");
		}
		decoder.Reset();
		size_t offset = 0;
		for (unsigned frame = 0; frame < 4; ++frame) {
			const auto result = decoder.Decode(encoded.data() + offset, encoded.size() - offset,
			                                   actual.data() + 16, frame_bytes, false, nullptr);
			Check(result.result == OK && result.frames == 1 &&
			          result.input_consumed == frame_ends[frame] - offset &&
			          result.output_written == frame_bytes &&
			          std::equal(expected.begin() + frame * frame_bytes,
			                     expected.begin() + (frame + 1) * frame_bytes, actual.begin() + 16),
			      "ATRAC9 discrete split calls lost channel histories or padding position");
			offset = frame_ends[frame];
		}
		decoder.Reset();
		AjmGaplessState gapless;
		gapless.Set({700, 17, 0}, true);
		const auto trimmed = decoder.Decode(encoded.data(), encoded.size(), actual.data() + 16,
		                                    700 * row_bytes, true, &gapless);
		Check(trimmed.result == OK && trimmed.frames == 4 &&
		          trimmed.input_consumed == encoded.size() && trimmed.output_written == 700 * row_bytes &&
		          trimmed.total_decoded_samples == 700 && gapless.IsEnd() &&
		          std::equal(expected.begin() + 17 * row_bytes,
		                     expected.begin() + 717 * row_bytes, actual.begin() + 16),
		      "ATRAC9 discrete gapless trim or superframe drain changed channel order");
	}
	for (auto invalid: {std::array<uint8_t, 4> {0x31, 0x72, 0xc0, 0xfe},
	                   std::array<uint8_t, 4> {0x30, 0xf2, 0xc0, 0xfe},
	                   std::array<uint8_t, 4> {0x30, 0x62, 0xc0, 0xfe},
	                   std::array<uint8_t, 4> {0x30, 0x72, 0xe0, 0xfe},
	                   std::array<uint8_t, 4> {0x30, 0x72, 0xc1, 0x82},
	                   std::array<uint8_t, 4> {0x30, 0x72, 0xc0, 0xfd},
	                   std::array<uint8_t, 4> {0x30, 0x72, 0xc0, 0xff}}) {
		Atrac9CodecInfo info {};
		AjmAt9Decoder decoder(12, 48000, AjmSampleEncoding::S16, 0);
		Check(!AjmAt9GetCodecInfo(invalid.data(), info) &&
		          decoder.Initialize(invalid.data(), invalid.size()).result != OK,
		      "ATRAC9 discrete accepted unsupported configuration fields");
	}
}

void TestWaveformBlockGeometry() {
	// 24 kHz ATRAC9: frames of 128 samples, superframes of 4 frames in 192 bytes.
	const Ngs2WaveformFormat format {NGS2_WAVEFORM_TYPE_ATRAC9, 1, 24000, 0xfe4005f0};
	Ngs2WaveformBlock        block {};
	// Whether the block for `n` samples from `pos` has this offset, size and skip.
	auto is = [&](const Ngs2WaveformFormat& f, uint32_t pos, uint32_t n, size_t offset, size_t size,
	              uint32_t skip) {
		return Ngs2CalcWaveformBlock(&f, pos, n, &block) == OK && block.data_offset == offset &&
		       block.data_size == size && block.num_skip_samples == skip && block.num_samples == n;
	};
	// The skip holds the one-frame decoder delay, which can carry the end into the next superframe.
	Check(is(format, 513, 1, 192, 192, 129) && is(format, 400, 100, 0, 384, 528) &&
	          is(format, 0, 0, 0, 192, 128),
	      "ATRAC9 block calculation lost the decoder delay or the source offset");
	// Channel counts and sample rates are not checked. 0x3072c0fe holds 12 streams of 4 frames in
	// 64 bytes at 48 kHz.
	const Ngs2WaveformFormat streams {NGS2_WAVEFORM_TYPE_ATRAC9, 13, 0, 0x3072c0fe};
	Check(is(streams, 0, 256, 0, 3072, 256),
	      "block calculation checked the format or lost the streams of a multi-stream config");
	// Sample rate indexes 0 and 6 (44.1 kHz) and an unknown sync byte have no frames.
	for (const uint32_t config: {0xfe0005f0u, 0xfe6005f0u, 0x004005f0u}) {
		const Ngs2WaveformFormat frameless {NGS2_WAVEFORM_TYPE_ATRAC9, 1, 24000, config};
		Check(Ngs2CalcWaveformBlock(&frameless, 0, 1, &block) == NGS2_ERROR_UNKNOWN_WAVEFORM_FORMAT,
		      "an ATRAC9 config without frames was given a block");
	}
	Check(Ngs2CalcWaveformBlock(&format, 0, 1, nullptr) == NGS2_ERROR_INVALID_OUT_ADDRESS,
	      "block calculation without an output block did not fail");
	const Ngs2WaveformFormat pcm {0x12, 2, 48000};
	Check(Ngs2CalcWaveformBlock(&pcm, 4096, 4096, &block) == OK &&
	          block.data_offset == 16384 && block.data_size == 16384 &&
	          block.num_skip_samples == 0 && block.num_samples == 4096,
	      "PCM block calculation omitted the sample frames");
	Fixture f(24000);
	const int16_t silence = 0;
	f.Queue(&silence, 0, 0, UINT32_MAX);
	// A first grain of one output at half speed reads nothing; one of four reads.
	f.Render(4);
	Check(f.voice.blocks.empty() && f.voice.state == Ngs2VoicePlayState::Empty,
	      "empty repeated block kept the sampler active");
}

void TestSubmixerSetupAndRouting() {
	Fixture f(48000, 2);
	Ngs2RackInternal submixer_rack {};
	submixer_rack.ngs                         = &f.system;
	submixer_rack.type                        = Ngs2RackType::Submixer;
	submixer_rack.option.submixer.max_channels = 8;
	Ngs2VoiceInternal submixer;
	submixer.rack = &submixer_rack;
	submixer.ports.resize(1);
	submixer.matrices.resize(1);
	Ngs2RackInternal mastering_rack {};
	mastering_rack.ngs  = &f.system;
	mastering_rack.type = Ngs2RackType::Mastering;
	Ngs2VoiceInternal mastering;
	mastering.rack     = &mastering_rack;
	mastering.channels = 2;
	mastering.state    = Ngs2VoicePlayState::Playing;
	submixer.state         = Ngs2VoicePlayState::Playing;
	submixer.ports[0].dest = &mastering;
	submixer.matrices[0]  = {1.0f};
	f.voice.ports.push_back({&submixer, 0, 1.0f, -1});
	const int16_t pcm[] = {8192, -8192, 16384, -16384};
	f.Queue(pcm, 2, 1);
	const std::vector<Ngs2VoiceInternal*> voices {&f.voice, &submixer, &mastering};
	Ngs2RenderVoice(mastering, voices, 1);
	Check(!submixer.has_samples && !mastering.has_samples && f.voice.decoded_samples == 0,
	      "unconfigured zero-channel submixer claimed to produce samples");
	Ngs2SubmixerVoiceSetupParam setup {{16, 0, 0x20000000}, 2, 0};
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&submixer), &setup.header) == OK &&
	          submixer.channels == 2 && submixer.state == Ngs2VoicePlayState::Empty &&
	          submixer.ports[0].dest == nullptr && submixer.matrices[0].empty(),
	      "submixer setup did not establish channels and clear old routing");
	submixer.state = Ngs2VoicePlayState::Playing;
	submixer.ports[0] = {&mastering, 0, 1.0f, 0};
	submixer.matrices[0] = {1.0f, 0.0f, 0.0f, 1.0f};
	// The first frame plays at output 3, the second at the start of the next grain.
	for (const auto [index, expected]: {std::pair {3u, 0.25f}, std::pair {0u, 0.5f}}) {
		for (auto* voice: voices) {
			voice->rendered = false;
		}
		Ngs2RenderVoice(mastering, voices, 4);
		Check(mastering.has_samples && mastering.samples[index] == expected &&
		          mastering.samples[4 + index] == -expected,
		      "submixer lost routed samples across render grains");
	}
}

uint32_t g_side_chain_flags = 0;

void KYTY_SYSV_ABI MultiplyBySideChain(Ngs2UserFxProcessContext* context) {
	Check(context->num_channels == 1 && context->grain_samples == 4 &&
	          context->user_data[0] == 7,
	      "user FX context did not describe the custom voice");
	g_side_chain_flags = context->flags;
	for (uint32_t i = 0; i < context->grain_samples; ++i) {
		context->channels[0][i] *= context->channels[1][i];
	}
}

void TestCustomSideChainUserFx() {
	Fixture          main(48000), side(48000);
	Ngs2RackInternal custom_rack {};
	auto&            custom = custom_rack.option.custom_submixer.custom_rack_option;
	custom_rack.ngs         = &main.system;
	custom_rack.type        = Ngs2RackType::CustomSubmixer;
	custom.num_buffers      = 2;
	custom.num_modules      = 1;
	custom.module[0]        = {nullptr, 0x19, 0, 1, 0};
	custom.module[1]        = custom.module[0];
	Ngs2VoiceInternal voice;
	voice.rack = &custom_rack;
	voice.ports.resize(1);
	voice.modules.resize(1);
	struct {
		Ngs2VoiceParamHeader header {24, 0, 0x40020000};
		uint32_t             inputs = 1, outputs = 1, flags = 0, reserved = 0;
	} setup;
	struct {
		Ngs2VoiceParamHeader header;
		void                 KYTY_SYSV_ABI (*handler)(Ngs2UserFxProcessContext*);
		uintptr_t            user_data[3];
	} fx {{40, 0, 0x40001920}, MultiplyBySideChain, {7, 0, 0}};
	// The control's bits 5-7 are not read.
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &setup.header) == OK &&
	          Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &fx.header) == OK,
	      "custom submixer user FX setup failed");
	// Another module id, or an index past the modules even where the option holds the id, is
	// rejected and applies nothing.
	auto rejected    = fx;
	rejected.handler = nullptr;
	for (uint32_t id: {0x40009900u, 0x40001901u}) {
		rejected.header.id = id;
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &rejected.header) ==
		              NGS2_ERROR_INVALID_VOICE_PARAM_ID &&
		          voice.modules[0].handler == MultiplyBySideChain,
		      "a custom control for another module was applied");
	}
	voice.state = Ngs2VoicePlayState::Playing;
	main.voice.ports.push_back({&voice, 0, 1.0f, -1});
	side.voice.ports.push_back({&voice, 1, 1.0f, -1});
	const int16_t main_pcm = 8192, side_pcm = 16384;
	main.Queue(&main_pcm, 1, 0);
	side.Queue(&side_pcm, 1, 0);
	Ngs2RenderVoice(voice, {&main.voice, &side.voice, &voice}, 4);
	Check(voice.has_samples && voice.samples[3] == 0.125f && voice.samples[4 + 3] == 0.5f &&
	          g_side_chain_flags == 1,
	      "user FX did not receive the side-chain buffer after the source channels");
}

// A system created through the API, so that render finds its handle, with `grain`-sample grains.
struct RenderSystem {
	std::unique_ptr<std::byte[]> storage;
	uintptr_t                    handle = 0;

	explicit RenderSystem(uint32_t grain) {
		auto option              = Ngs2DefaultSystemOption();
		option.num_grain_samples = grain;
		Ngs2ContextBufferInfo buffer {};
		Check(Ngs2SystemQueryBufferSize(&option, &buffer) == OK, "system size query failed");
		storage            = std::make_unique<std::byte[]>(buffer.host_buffer_size);
		buffer.host_buffer = storage.get();
		Check(Ngs2SystemCreate(&option, &buffer, &handle) == OK, "render system creation failed");
	}

	~RenderSystem() {
		Check(Ngs2SystemDestroy(handle, nullptr) == OK, "render system cleanup failed");
	}

	Ngs2Internal& Internal() { return *reinterpret_cast<Ngs2Internal*>(handle); }
};

struct RenderRack {
	std::unique_ptr<std::byte[]> storage;
	uintptr_t handle = 0;

	RenderRack(Ngs2Internal& system, uint32_t id, const Ngs2RackOption& option) {
		Ngs2ContextBufferInfo buffer {};
		Check(Ngs2RackQueryBufferSize(id, &option, &buffer) == OK, "rack size query failed");
		storage = std::make_unique<std::byte[]>(buffer.host_buffer_size);
		buffer.host_buffer = storage.get();
		Check(Ngs2RackCreate(reinterpret_cast<uintptr_t>(&system), id, &option, &buffer,
		                     &handle) == OK, "render rack creation failed");
	}

	~RenderRack() { Check(Ngs2RackDestroy(handle, nullptr) == OK, "render rack cleanup failed"); }

	Ngs2VoiceInternal& Voice() {
		return *reinterpret_cast<Ngs2VoiceInternal*>(reinterpret_cast<Ngs2RackInternal*>(handle) + 1);
	}
};

void TestPcm16RenderOutput() {
	RenderSystem render(4);
	auto&        system = render.Internal();
	Ngs2RackOptionUnion sampler_option {}, mastering_option {};
	Ngs2FillDefaultRackOption(0x1000, &sampler_option);
	Ngs2FillDefaultRackOption(0x3000, &mastering_option);
	sampler_option.common.max_voices = 2;
	sampler_option.common.max_ports  = 1;
	RenderRack sampler(system, 0x1000, sampler_option.common);
	RenderRack master(system, 0x3000, mastering_option.common);
	const auto system_handle = reinterpret_cast<uintptr_t>(&system);
	auto* samplers = &sampler.Voice();
	auto& mastering = master.Voice();
	mastering.channels = 1;
	mastering.state    = Ngs2VoicePlayState::Playing;
	const int16_t source[2][4] = {{16384, -16384, 32767, -32768},
	                              {8192, -8192, 32767, -32768}};
	for (uint32_t i = 0; i < 2; ++i) {
		samplers[i].SetupSampler({0x12, 1, 48000});
		samplers[i].blocks.push_back(
		    {reinterpret_cast<const uint8_t*>(source[i]), {0, sizeof(source[i]), 0, 0, 4}});
		samplers[i].ports[0].dest = &mastering;
		samplers[i].SetEvent(1);
		RenderLag(samplers[i]);
	}
	int16_t output_samples[4] = {};
	Ngs2RenderBufferInfo output {output_samples, sizeof(output_samples), 0x12, 1};
	Check(Ngs2SystemRender(system_handle, &output, 1) == OK && output_samples[0] == 24575 &&
	          output_samples[1] == -24575 && output_samples[2] == 32767 &&
	          output_samples[3] == -32767,
	      "PCM16 output did not truncate the mixed voices into -32767..32767");
	Check(Ngs2SystemRender(system_handle, &output, 1) == OK &&
	          std::ranges::all_of(output_samples, [](int16_t sample) { return sample == 0; }),
	      "PCM16 output retained samples from the previous render");
}

void TestInt16Conversion() {
	struct Case {
		float   sample;
		int16_t expected;
	};
	for (const auto [sample, expected]:
	     {Case {0.75f, 24575}, Case {-6e-5f, -1}, Case {1.5f, 32767}, Case {-1.0f, -32767},
	      Case {-2.0f, -32767}, Case {std::numeric_limits<float>::quiet_NaN(), 0}}) {
		Check(Ngs2ToInt16(sample) == expected, "a sample converted to the wrong int16 value");
	}
}

// Two mastering voices into one render buffer: an int16 buffer holds one voice's grain, a float
// buffer their sum.
void TestMasteringVoicesShareOutput() {
	RenderSystem render(4);
	auto&        system = render.Internal();
	Ngs2RackOptionUnion sampler_option {}, mastering_option {};
	Ngs2FillDefaultRackOption(0x1000, &sampler_option);
	Ngs2FillDefaultRackOption(0x3000, &mastering_option);
	sampler_option.common.max_voices   = 2;
	sampler_option.common.max_ports    = 1;
	mastering_option.common.max_voices = 2;
	RenderRack sampler(system, 0x1000, sampler_option.common);
	RenderRack master(system, 0x3000, mastering_option.common);
	const auto system_handle = reinterpret_cast<uintptr_t>(&system);
	auto*      samplers      = &sampler.Voice();
	auto*      masters       = &master.Voice();
	// Voice 0 plays L 0.25 and R 0.125, voice 1 mono 0.5.
	const int16_t stereo[8] = {8192, 4096, 8192, 4096, 8192, 4096, 8192, 4096};
	const int16_t mono[4]   = {16384, 16384, 16384, 16384};
	auto          play      = [&] {
		samplers[0].SetupSampler({0x12, 2, 48000});
		samplers[0].blocks.push_back(
		    {reinterpret_cast<const uint8_t*>(stereo), {0, sizeof(stereo), 0, 0, 4}});
		samplers[1].SetupSampler({0x12, 1, 48000});
		samplers[1].blocks.push_back(
		    {reinterpret_cast<const uint8_t*>(mono), {0, sizeof(mono), 0, 0, 4}});
		for (uint32_t i = 0; i < 2; ++i) {
			samplers[i].ports[0].dest = masters + i;
			samplers[i].SetEvent(1);
			RenderLag(samplers[i]);
			masters[i].channels = 2 - i;
			masters[i].state    = Ngs2VoicePlayState::Playing;
		}
	};
	// Whether every frame of a 2ch grain holds `left` and `right`.
	auto frames_are = [](const auto* pcm, auto left, auto right) {
		bool same = true;
		for (uint32_t i = 0; i < 4; ++i) {
			same = same && pcm[i * 2] == left && pcm[i * 2 + 1] == right;
		}
		return same;
	};
	play();
	int16_t pcm16[8] {};
	int16_t unused[8];
	std::ranges::fill(unused, int16_t {0x7f7f});
	const Ngs2RenderBufferInfo buffers16[2] = {{pcm16, sizeof(pcm16), 0x12, 2},
	                                           {unused, sizeof(unused), 0x12, 2}};
	Check(Ngs2SystemRender(system_handle, buffers16, 2) == OK &&
	          (frames_are(pcm16, 8191, 4095) || frames_are(pcm16, 16383, 0)) &&
	          std::ranges::all_of(unused, [](int16_t sample) { return sample == 0; }),
	      "an int16 buffer did not hold one voice's grain or a buffer without voices was kept");
	play();
	float                      pcm[8];
	const Ngs2RenderBufferInfo buffer {pcm, sizeof(pcm), 0x18, 2};
	Check(Ngs2SystemRender(system_handle, &buffer, 1) == OK && frames_are(pcm, 0.75f, 0.125f),
	      "a float buffer did not sum the voices");
}

void TestPatchToRackHandle() {
	Ngs2Internal system;
	Ngs2RackOptionUnion sampler_option {}, mastering_option {};
	Ngs2FillDefaultRackOption(0x1000, &sampler_option);
	Ngs2FillDefaultRackOption(0x3000, &mastering_option);
	sampler_option.common.max_voices = 1;
	RenderRack sampler(system, 0x1000, sampler_option.common);
	RenderRack master(system, 0x3000, mastering_option.common);
	auto& source = sampler.Voice();
	Ngs2VoicePatchParam patch {{24, 0, 5}, 0, 0, master.handle};
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&source), &patch.header) == OK &&
	          source.ports[0].dest == &master.Voice(),
	      "patch to a rack handle did not connect to its voice #0");
}

Ngs2RackOptionUnion SingleVoiceRackOption(uint32_t rack_id) {
	Ngs2RackOptionUnion option {};
	Ngs2FillDefaultRackOption(rack_id, &option);
	option.common.max_voices = 1;
	return option;
}

// A sampler voice feeding a mastering voice, rendered in grains of 4 samples.
struct MasteringRender {
	RenderSystem         render_system;
	Ngs2Internal&        system;
	RenderRack           sampler;
	RenderRack           master;
	Ngs2VoiceInternal&   source;
	Ngs2VoiceInternal&   voice;
	std::vector<int16_t> input;
	// Set by Play until the first render renders the source's 3 samples of lag.
	bool lagging = false;

	MasteringRender()
	    : render_system(4), system(render_system.Internal()),
	      sampler(system, 0x1000, SingleVoiceRackOption(0x1000).common),
	      master(system, 0x3000, SingleVoiceRackOption(0x3000).common), source(sampler.Voice()),
	      voice(master.Voice()) {}

	int Control(uint32_t cid, uint32_t first, uint32_t second = 0, uint16_t size = 16) {
		struct {
			Ngs2VoiceParamHeader header;
			uint32_t             values[2];
		} param {{size, 0, 0x30000000u | cid}, {first, second}};
		return Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &param.header);
	}

	// Sets the mastering voice up for `channels` inputs and plays it.
	int Setup(uint32_t channels) {
		const int result = Control(0, channels);
		voice.SetEvent(1);
		return result;
	}

	int Gain(float fbw, float lfe) {
		return Control(4, std::bit_cast<uint32_t>(fbw), std::bit_cast<uint32_t>(lfe));
	}

	int Limiter(uint32_t enable_flag, float threshold) {
		return Control(3, enable_flag, std::bit_cast<uint32_t>(threshold));
	}

	int Matrix(uint32_t type, const float* levels, uint32_t count, uint16_t size = 24) {
		Ngs2VoiceMatrixLevelsParam param {{size, 0, 0x30000001}, type, count, levels};
		return Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &param.header);
	}

	Ngs2MasteringVoiceState State() {
		Ngs2MasteringVoiceState state {};
		Check(Ngs2VoiceGetState(reinterpret_cast<uintptr_t>(&voice), &state.voice_state,
		                        sizeof(state)) == OK,
		      "mastering state query failed");
		return state;
	}

	// Plays `frames` copies of `frame` into the mastering voice.
	void Play(const std::vector<int16_t>& frame, uint32_t frames) {
		source.SetupSampler({0x12, static_cast<uint32_t>(frame.size()), 48000});
		input.clear();
		for (uint32_t i = 0; i < frames; ++i) {
			input.insert(input.end(), frame.begin(), frame.end());
		}
		source.blocks.push_back({reinterpret_cast<const uint8_t*>(input.data()),
		                         {0, input.size() * sizeof(int16_t), 0, 0, frames}});
		source.ports[0].dest = &voice;
		source.SetEvent(1);
		lagging = true;
	}

	// Renders one grain into a float buffer of `channels` interleaved channels.
	int Render(float* pcm, uint32_t channels) {
		if (std::exchange(lagging, false)) {
			RenderLag(source);
		}
		Ngs2RenderBufferInfo output {
		    pcm, system.option.num_grain_samples * channels * sizeof(float), 0x18, channels};
		return Ngs2SystemRender(reinterpret_cast<uintptr_t>(&system), &output, 1);
	}
};

void TestMasteringGainRamp() {
	MasteringRender m;
	float           pcm[32];
	auto check = [&](const std::array<float, 4>& fbw, const std::array<float, 4>& lfe,
	                 const char* message) {
		for (uint32_t i = 0; i < 4; ++i) {
			for (uint32_t c = 0; c < 8; ++c) {
				Check(pcm[i * 8 + c] == (c == 3 ? lfe[i] : fbw[i]), message);
			}
		}
	};
	// The first grain of a gain starts at the clamped gains, even without input.
	Check(m.Setup(8) == OK && m.Gain(40.0f, -0.5f) == OK && m.Render(pcm, 8) == OK &&
	          std::ranges::all_of(pcm, [](float sample) { return sample == 0.0f; }),
	      "silent 7.1ch mastering voice failed to render");
	m.Play(std::vector<int16_t>(8, 8192), 20);
	Check(m.Gain(-40.0f, 1.5f) == OK && m.Render(pcm, 8) == OK,
	      "7.1ch mastering voice failed to render a gain change");
	check({8.0f, 4.0f, 0.0f, -4.0f}, {-0.125f, 0.0f, 0.125f, 0.25f},
	      "mastering gain did not ramp from the previous grain's clamped full band and LFE levels");
	// Setup disables the gain, but a gain set before the next grain ramps from the previous one.
	Check(m.Control(0, 8) == OK && m.Gain(3.0f, 3.0f) == OK && m.Render(pcm, 8) == OK,
	      "7.1ch mastering voice failed to render after Setup");
	check({-8.0f, -5.8125f, -3.625f, -1.4375f}, {0.375f, 0.46875f, 0.5625f, 0.65625f},
	      "a gain set right after Setup did not ramp from the gain before Setup");
	// A grain without the gain plays at unity, and the next gain starts without a ramp.
	Check(m.Setup(8) == OK && m.Render(pcm, 8) == OK, "7.1ch mastering voice failed to render");
	check({0.25f, 0.25f, 0.25f, 0.25f}, {0.25f, 0.25f, 0.25f, 0.25f},
	      "Setup did not disable the gain");
	Check(m.Gain(2.0f, 2.0f) == OK && m.Render(pcm, 8) == OK,
	      "7.1ch mastering voice failed to render");
	check({0.5f, 0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f, 0.5f},
	      "a gain after a grain without gain ramped");
	// Every PLAY, also on a playing voice, restarts the gain without a ramp.
	Check(m.Setup(8) == OK && m.Gain(3.0f, 3.0f) == OK && m.Render(pcm, 8) == OK,
	      "7.1ch mastering voice failed to render after a repeated PLAY");
	check({0.75f, 0.75f, 0.75f, 0.75f}, {0.75f, 0.75f, 0.75f, 0.75f},
	      "the first gain after PLAY on a playing voice ramped");
}

void TestMasteringLfeDesignRate() {
	constexpr std::array<std::array<uint32_t, 2>, 12> rates = {{{11025, 11025},
	                                                            {11026, 12000},
	                                                            {12001, 22050},
	                                                            {22051, 24000},
	                                                            {24001, 44100},
	                                                            {44101, 48000},
	                                                            {48001, 88200},
	                                                            {96000, 88200},
	                                                            {96001, 176400},
	                                                            {176401, 192000},
	                                                            {192000, 192000},
	                                                            {192001, 11025}}};
	for (const auto& [rate, design_rate]: rates) {
		Check(Ngs2MasteringLfeDesignRate(rate) == design_rate,
		      "a system rate selected the wrong LFE filter design rate");
	}
	// A 96 kHz system uses the 88200 Hz design of the 120 Hz filter.
	Ngs2VoiceInternal::Mastering mastering;
	Ngs2SetMasteringLfe(mastering, 120, 96000);
	const auto& [first, second] = mastering.lfe;
	Check(std::abs(first.gain / 2.71270006e-10f - 1.0f) < 1e-6f &&
	          std::abs(first.a1 - 1.98911059f) < 1e-6f &&
	          std::abs(first.a2 + 0.989155829f) < 1e-6f && second.gain == 1.0f &&
	          std::abs(second.a1 - 1.99539697f) < 1e-6f &&
	          std::abs(second.a2 + 0.995493948f) < 1e-6f,
	      "a 96 kHz system did not use the 88200 Hz LFE filter design");
}

// The coefficients {gain, a1, a2} of both LFE sections.
using LfeCoefficients = std::array<std::array<float, 3>, 2>;

// Two LFE sections filtering one sample at a time.
struct LfeReference {
	std::array<std::array<float, 4>, 2> history {};

	float Filter(const LfeCoefficients& k, float x) {
		for (size_t s = 0; s < 2; ++s) {
			auto& h                = history[s];
			const auto [g, a1, a2] = k[s];
			const float y          = g * x + 2.0f * g * h[0] + g * h[1] + a1 * h[2] + a2 * h[3];
			h                      = {x, h[0], y, h[2]};
			x                      = y;
		}
		return x;
	}
};

void TestMasteringLfeFilter() {
	// The 48 kHz filters of 80 Hz and 120 Hz.
	constexpr LfeCoefficients lfe_80 = {
	    {{6.09809425e-10f, 1.9866643f, -0.986732125f}, {1.0f, 1.99433744f, -0.994482934f}}};
	constexpr LfeCoefficients lfe_120 = {
	    {{3.07265147e-09f, 1.98001206f, -0.98016417f}, {1.0f, 1.9914093f, -0.991736054f}}};
	MasteringRender m;
	// 5.1ch: L 0.25 throughout, LFE impulses of 0.5 at frames 0 and 20.
	m.Play({8192, 0, 0, 0, 0, 0}, 32);
	m.input[0 * 6 + 3] = m.input[20 * 6 + 3] = 16384;
	float        pcm[24];
	LfeReference reference;
	// Checks a grain whose LFE starts with `first`, filtered by `k` unless it is null.
	auto check = [&](const LfeCoefficients* k, float first, const char* message) {
		for (uint32_t i = 0; i < 4; ++i) {
			const float x        = i == 0 ? first : 0.0f;
			const float expected = k == nullptr ? x : reference.Filter(*k, x);
			Check(pcm[i * 6] == 0.25f &&
			          std::abs(pcm[i * 6 + 3] - expected) <= 1e-5f * std::abs(expected),
			      message);
		}
	};
	// The enable flag is clamped to 1 and fc to 80..120 Hz, up to 80 Hz selecting 80 Hz.
	Check(m.Setup(6) == OK && m.Control(2, 7, 0) == OK && m.Render(pcm, 6) == OK,
	      "5.1ch mastering voice failed to render with the LFE filter");
	check(&lfe_80, 0.5f, "the LFE filter did not run the clamped 80 Hz filter on channel 3");
	// A changed cutoff keeps the history; fc above 80 Hz selects 120 Hz.
	Check(m.Control(2, 1, 100) == OK && m.Render(pcm, 6) == OK,
	      "5.1ch mastering voice failed to render an LFE change");
	check(&lfe_120, 0.0f, "an LFE cutoff change did not keep the history with the 120 Hz filter");
	// A cleared enable flag leaves channel 3 and freezes the history.
	Check(m.Control(2, 0, 100) == OK && m.Render(pcm, 6) == OK,
	      "5.1ch mastering voice failed to render a disabled LFE filter");
	check(nullptr, 0.0f, "a disabled LFE filter changed channel 3");
	Check(m.Control(2, 1, 1000) == OK && m.Render(pcm, 6) == OK,
	      "5.1ch mastering voice failed to render a re-enabled LFE filter");
	check(&lfe_120, 0.0f, "a re-enabled LFE filter did not go on from the frozen history");
	// A voice without channel 3 leaves the history.
	const auto history = m.voice.mastering->lfe;
	Check(m.Control(0, 3) == OK && m.Control(2, 1, 120) == OK && m.Render(pcm, 3) == OK &&
	          std::memcmp(&history, &m.voice.mastering->lfe, sizeof(history)) == 0,
	      "the LFE filter ran on a voice without channel 3");
	// PLAY zeroes the history.
	reference = {};
	Check(m.Setup(6) == OK && m.Control(2, 1, 120) == OK && m.Render(pcm, 6) == OK,
	      "5.1ch mastering voice failed to render after PLAY");
	check(&lfe_120, 0.5f, "PLAY did not zero the LFE filter history");
	// Setup turns the filter off.
	Check(m.Control(0, 6) == OK && m.Render(pcm, 6) == OK,
	      "5.1ch mastering voice failed to render");
	check(nullptr, 0.0f, "Setup did not turn the LFE filter off");
	// After a grain without the filter, its control zeroes the history.
	reference = {};
	Check(m.Control(2, 1, 120) == OK && m.Render(pcm, 6) == OK,
	      "5.1ch mastering voice failed to render a restarted LFE filter");
	check(&lfe_120, 0.0f, "an LFE filter after a grain without it kept its history");
}

void TestMasteringLimiter() {
	MasteringRender m;
	// 5.1ch: L 0.125 and LFE 0.5, the LFE at 0.0625 in frames 36..67.
	m.Play({4096, 0, 0, 16384, 0, 0}, 4888);
	for (uint32_t i = 36; i < 68; ++i) {
		m.input[i * 6 + 3] = 2048;
	}
	float        pcm[64 * 6];
	const double attack  = std::exp(-1.0f / 480.0f);
	const double release = std::exp(-1.0f / 4800.0f);
	// Checks `count` frames from `frame` on against a gain going from `gain` toward `target` with
	// coefficient `a`, channel 0 playing `left` and channel 3 `lfe`.
	auto follows = [&](uint32_t frame, uint32_t count, double& gain, double target, double a,
	                   float left, float lfe) {
		bool ok = true;
		for (uint32_t i = frame; i < frame + count; ++i) {
			gain = a * gain + (1.0 - a) * target;
			ok   = ok && std::abs(pcm[i * 6] - left * gain) <= 1e-6 &&
			       std::abs(pcm[i * 6 + 3] - lfe * gain) <= 1e-6;
		}
		return ok;
	};
	// A grain at the threshold 0.25 from unity gain: the LFE's peak limits every channel.
	auto fresh = [&] {
		double gain = 1.0;
		return follows(0, 4, gain, 0.5, attack, 0.125f, 0.5f);
	};
	auto unlimited = [&] {
		return pcm[0] == 0.125f && pcm[3] == 0.5f && pcm[18] == 0.125f && pcm[21] == 0.5f;
	};
	auto state = [&](float peak, float press) {
		const auto s = m.State();
		return s.limiter_peak_level == peak && s.limiter_press_level == press;
	};
	Check(m.Setup(6) == OK && m.Limiter(1, 0.25f) == OK && m.Render(pcm, 6) == OK && fresh(),
	      "the limiter did not limit every channel by their common peak");
	// Each block of 32 samples sets its own target: the first one attacks, the second releases.
	m.system.option.num_grain_samples = 64;
	double gain                       = m.State().limiter_press_level;
	Check(m.Render(pcm, 6) == OK && follows(0, 32, gain, 0.5, attack, 0.125f, 0.5f) &&
	          follows(32, 32, gain, 1.0, release, 0.125f, 0.0625f) &&
	          state(0.125f, m.voice.mastering->limiter_gain),
	      "the limiter did not attack and release by blocks of 32 samples");
	m.system.option.num_grain_samples = 4;
	// A cleared enable flag passes the audio at unity gain, from which the limiter restarts.
	Check(m.Limiter(0, 0.25f) == OK && m.Render(pcm, 6) == OK && unlimited() && state(0.0f, 1.0f),
	      "a bypassed limiter changed the audio or its state");
	Check(m.Limiter(1, 0.25f) == OK && m.Render(pcm, 6) == OK && fresh(),
	      "a re-enabled limiter did not start at unity gain");
	m.voice.SetEvent(1);
	Check(m.Render(pcm, 6) == OK && fresh(), "PLAY did not restore unity limiter gain");
	// Setup turns the limiter off and clears its state; a grain without it restores unity gain.
	Check(m.Control(0, 6) == OK && m.Render(pcm, 6) == OK && unlimited() && state(0.0f, 0.0f),
	      "Setup did not turn the limiter off or clear its state");
	Check(m.Limiter(1, 0.25f) == OK && m.Render(pcm, 6) == OK && fresh(),
	      "a limiter after a grain without it did not start at unity gain");
	// From unity gain toward 0.75, steps of four samples stop moving the gain in block 150, which
	// then takes the target.
	m.voice.SetEvent(1);
	m.system.option.num_grain_samples = 32;
	Check(m.Limiter(1, 0.375f) == OK, "the limiter control failed");
	for (uint32_t i = 0; i < 149; ++i) {
		Check(m.Render(pcm, 6) == OK, "5.1ch mastering voice failed to render");
	}
	const float settling = m.State().limiter_press_level;
	Check(settling != 0.75f && std::abs(settling - 0.75f) < 0.01f && m.Render(pcm, 6) == OK &&
	          state(0.5f, 0.75f),
	      "the limiter gain did not settle on its target in block 150");
	// The threshold is clamped to 0..1 and kept when NaN; time constants are whole samples.
	m.system.option.sample_rate = 22050;
	const auto& mastering       = *m.voice.mastering;
	Check(m.Limiter(1, 3.0f) == OK && mastering.limiter_threshold == 1.0f &&
	          mastering.limiter_attack == std::exp(-1.0f / 220.0f) &&
	          mastering.limiter_release == std::exp(-1.0f / 2205.0f) && m.Limiter(1, -1.0f) == OK &&
	          mastering.limiter_threshold == 0.0f &&
	          m.Limiter(1, std::numeric_limits<float>::quiet_NaN()) == OK &&
	          std::isnan(mastering.limiter_threshold),
	      "the limiter threshold or time constants were wrong");
}

void TestMasteringPeakMeters() {
	MasteringRender m;
	m.system.option.num_grain_samples = 64;
	// 5.1ch at L 0.5, R 0.25, C 0.125, LFE 0.0625, SL 0.03125, SR -0.25, and a quarter of that in
	// grains 2..9, 11, 12 and 16.
	m.Play({16384, 8192, 4096, 2048, 1024, -8192}, 17 * 64);
	for (uint32_t grain: {2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 16}) {
		for (uint32_t i = grain * 64 * 6; i < (grain + 1) * 64 * 6; ++i) {
			m.input[i] /= 4;
		}
	}
	// The input meter reads every channel, the output meter the stereo downmix after a gain of 0.5.
	struct Peaks {
		std::array<float, 6> input;
		std::array<float, 2> output;
	};
	constexpr float h    = std::numbers::sqrt2_v<float> / 2;
	const Peaks     loud = {{0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.25f},
	                        {(0.5f + 0.125f * h + 0.03125f * h) * 0.5f,
	                         std::abs(0.25f + 0.125f * h - 0.25f * h) * 0.5f}};
	// The loud peaks with the input meter's scaled by `input` and the output meter's by `output`.
	auto scaled = [&](float input, float output) {
		auto peaks = loud;
		std::ranges::for_each(peaks.input, [&](float& peak) { peak *= input; });
		std::ranges::for_each(peaks.output, [&](float& peak) { peak *= output; });
		return peaks;
	};
	const Peaks quiet = scaled(0.25f, 0.25f);
	const Peaks none  = scaled(0.0f, 0.0f);
	float       pcm[64 * 2];
	// Renders a grain and checks both meters, every other channel reading zero.
	auto render = [&](const Peaks& expected) {
		Check(m.Render(pcm, 2) == OK, "5.1ch mastering voice failed to render");
		const auto state = m.State();
		bool       ok    = true;
		for (size_t c = 0; c < 37; ++c) {
			const float in  = c < 6 ? expected.input[c] : 0.0f;
			const float out = c < 2 ? expected.output[c] : 0.0f;
			ok              = ok && std::abs(state.input_peak_height[c] - in) <= 1e-5f * in &&
			                  std::abs(state.output_peak_height[c] - out) <= 1e-5f * out;
		}
		return ok;
	};
	Check(m.Setup(6) == OK && m.Control(6, 3) == NGS2_ERROR_INVALID_PEAK_METER_DETECT_TYPE &&
	          render(none),
	      "a peak meter detect type above 2 was accepted");
	Check(m.Control(6, 1) == OK && m.Gain(0.5f, 0.5f) == OK && render(loud),
	      "the peak meters did not read before the converter and after the gain");
	// The window holds 8 grains, and the same detect type keeps it.
	for (uint32_t i = 0; i < 6; ++i) {
		Check(render(loud), "the peak meter window dropped a grain early");
	}
	Check(m.Control(6, 1) == OK && render(loud), "repeating the detect type restarted the window");
	Check(render(quiet), "the peak meter window kept a grain past its 8 blocks");
	// A detect type change restarts the window; RMS takes the energy of every sample in it.
	const float rms = std::sqrt(17.0f / 32.0f);
	Check(m.Control(6, 2) == OK && render(loud), "a detect type change did not restart the window");
	Check(render(scaled(rms, rms)), "the RMS did not average the window's samples");
	m.voice.SetEvent(1);
	Check(render(quiet), "PLAY did not restart the peak meter window");
	Check(m.Control(6, 0) == OK && render(none), "detect type 0 reported peaks");
	Check(m.Control(6, 1) == OK && render(loud), "peak meters did not restart after detect type 0");
	// Setup clears the reports and turns the meters off; a grain without them restarts the window.
	Check(m.Control(0, 6) == OK && m.State().input_peak_height[0] == 0.0f && render(none),
	      "Setup did not clear or turn off the peak meters");
	Check(m.Control(6, 1) == OK && render(scaled(0.25f, 0.5f)),
	      "peak meters after a grain without them kept their window");
}

void TestMasteringDownmix() {
	MasteringRender m;
	constexpr float h = std::numbers::sqrt2_v<float> / 2;
	// 5.1ch: L 0.25, R 0.125, C 0.0625, LFE 0.5, SL 0.03125, SR 0.015625.
	m.Play({8192, 4096, 2048, 16384, 1024, 512}, 16);
	float pcm[8];
	auto  check = [&](const std::array<float, 4>& left, const std::array<float, 4>& right,
	                  const char* message) {
		for (uint32_t i = 0; i < 4; ++i) {
			Check(pcm[i * 2] == left[i] && pcm[i * 2 + 1] == right[i], message);
		}
	};
	// Game levels are dst-major: R feeds L twice, SL feeds R four times.
	float levels[12] = {};
	levels[0 * 6 + 1] = 2.0f;
	levels[1 * 6 + 4] = 4.0f;
	Check(m.Setup(6) == OK && m.Matrix(9, levels, 12) == OK && m.Render(pcm, 2) == OK,
	      "5.1ch mastering voice failed to render into stereo");
	check({0.25f, 0.25f, 0.25f, 0.25f}, {0.125f, 0.125f, 0.125f, 0.125f},
	      "5.1ch -> 2.0ch matrix levels were not read dst-major");
	// A changed level ramps over one grain; a level that is never positive is skipped.
	levels[0 * 6 + 1] = 0.0f;
	levels[1 * 6 + 0] = -1.0f;
	Check(m.Matrix(9, levels, 12) == OK && m.Render(pcm, 2) == OK,
	      "5.1ch mastering voice failed to render a matrix change");
	check({0.25f, 0.1875f, 0.125f, 0.0625f}, {0.125f, 0.125f, 0.125f, 0.125f},
	      "5.1ch -> 2.0ch matrix change did not ramp or mixed a negative level");
	// Setup restores the default levels, ramping from the previous grain's.
	Check(m.Control(0, 6) == OK && m.Render(pcm, 2) == OK && pcm[0] == 0.0f && pcm[1] == 0.125f,
	      "Setup did not ramp from the previous matrix levels");
	Check(m.Render(pcm, 2) == OK, "5.1ch mastering voice failed to render after Setup");
	const float left  = 0.25f + h * 0.0625f + h * 0.03125f;
	const float right = 0.125f + h * 0.0625f + h * 0.015625f;
	check({left, left, left, left}, {right, right, right, right},
	      "5.1ch -> 2.0ch default levels were wrong");
	Check(std::all_of(m.voice.samples.begin() + 2 * 4, m.voice.samples.end(),
	                  [](float sample) { return sample == 0.0f; }),
	      "the converter did not zero the channels past the output");
}

void TestMasteringMonoStereoConversion() {
	MasteringRender m;
	m.Play({8192}, 4);
	float pcm[8];
	Check(m.Setup(1) == OK && m.Render(pcm, 2) == OK, "mono mastering voice failed to render");
	for (uint32_t i = 0; i < 4; ++i) {
		Check(pcm[i * 2] == 0.25f && pcm[i * 2 + 1] == 0.0f,
		      "mono mastering voice did not play in the first output channel only");
	}
	const float downmix = 0.75f * std::numbers::sqrt2_v<float> / 2;
	m.Play({8192, 16384}, 4);
	Check(m.Setup(2) == OK && m.Render(pcm, 1) == OK &&
	          std::all_of(pcm, pcm + 4, [&](float sample) { return sample == downmix; }),
	      "stereo mastering voice did not downmix into a mono output");
}

void TestMasteringUntypedConversions() {
	MasteringRender m;
	constexpr float h = std::numbers::sqrt2_v<float> / 2;
	// 3ch L 0.25, R 0.125, C 0.0625: the centre folds into L and R and channel 2 stays silent.
	m.Play({8192, 4096, 2048}, 4);
	float pcm[32];
	Check(m.Setup(3) == OK && m.Render(pcm, 8) == OK, "3ch mastering voice failed to render");
	for (uint32_t i = 0; i < 4; ++i) {
		Check(pcm[i * 8] == 0.25f + h * 0.0625f && pcm[i * 8 + 1] == 0.125f + h * 0.0625f &&
		          std::all_of(pcm + i * 8 + 2, pcm + i * 8 + 8,
		                      [](float sample) { return sample == 0.0f; }),
		      "3ch -> 3ch default levels were wrong");
	}
	// 4ch L, R, SL 0.0625, SR 0.03125 into stereo: each surround joins its side at -3 dB.
	m.Play({8192, 4096, 2048, 1024}, 4);
	Check(m.Setup(4) == OK && m.Render(pcm, 2) == OK, "4ch mastering voice failed to render");
	for (uint32_t i = 0; i < 4; ++i) {
		Check(pcm[i * 2] == 0.25f + h * 0.0625f && pcm[i * 2 + 1] == 0.125f + h * 0.03125f,
		      "4ch -> 2ch default levels were wrong");
	}
}

void TestMasteringMatrixSpill() {
	MasteringRender m;
	m.Play({8192, 4096}, 12);
	// The 2.0ch -> 1.0ch levels are followed by the 2.0ch -> 2.0ch ones, here swapping L and R.
	// The array holds as many levels as the converter, so an uncut count reads only from it.
	std::array<float, NGS2_MASTERING_DEFAULT_LEVELS.size()> levels {};
	levels[3] = levels[4] = 1.0f;
	float pcm[8];
	Check(m.Setup(2) == OK && m.Matrix(4, levels.data(), 0x10002) == OK &&
	          m.Render(pcm, 2) == OK && pcm[0] == 0.25f && pcm[1] == 0.125f,
	      "a level count was not cut to 16 bits");
	Check(m.Matrix(4, levels.data(), 6) == OK && m.Render(pcm, 2) == OK &&
	          m.Render(pcm, 2) == OK && pcm[0] == 0.125f && pcm[1] == 0.25f,
	      "extra 2.0ch -> 1.0ch levels did not overwrite the 2.0ch -> 2.0ch levels");
}

void TestMasteringOutputRange() {
	MasteringRender m;
	m.Play({8192, -8192}, 8);
	float pcm[8];
	Check(m.Setup(2) == OK && m.Control(5, 1) == OK && m.Render(pcm, 2) == OK &&
	          std::ranges::all_of(pcm, [](float sample) { return sample == 0.0f; }),
	      "an output id past the render buffers failed or produced output");
	Check(m.Control(5, 99) == OK && m.voice.output_id == 32, "output id was not clamped to 32");
	Check(m.Control(5, 0) == OK && m.Render(pcm, 2) == OK && pcm[0] == 0.25f && pcm[1] == -0.25f,
	      "mastering voice did not play into render buffer 0");
}

// Port commands need a port of the voice's rack and matrix levels a matrix; a mastering voice has
// neither. A failing command keeps every command of its call from applying.
void TestVoiceCommandIndexes() {
	MasteringRender m;
	auto run = [](Ngs2VoiceInternal& voice, std::initializer_list<Ngs2VoiceCommand> commands) {
		return Ngs2VoiceRunCommands(reinterpret_cast<uintptr_t>(&voice), std::data(commands),
		                            commands.size());
	};
	Check(run(m.voice, {{6, 0, 1}}) == NGS2_ERROR_INVALID_VOICE_OUTPUT_INDEX &&
	          run(m.voice, {{7, 0, 3}}) == NGS2_ERROR_INVALID_VOICE_OUTPUT_INDEX &&
	          run(m.voice, {{5, 0, 0x11}}) == NGS2_ERROR_INVALID_VOICE_MATRIX_INDEX,
	      "a port or matrix command on a mastering voice did not fail");
	Ngs2VoiceMatrixLevelsParam matrix {{sizeof(Ngs2VoiceMatrixLevelsParam), 0, 1}};
	Ngs2VoicePortVolumeParam   volume {{sizeof(Ngs2VoicePortVolumeParam), 0, 2}};
	Ngs2VoicePortMatrixParam   port_matrix {{sizeof(Ngs2VoicePortMatrixParam), 0, 3}};
	Ngs2VoicePatchParam        patch {{sizeof(Ngs2VoicePatchParam), 0, 5}};
	const auto                 handle = reinterpret_cast<uintptr_t>(&m.voice);
	Check(Ngs2VoiceControl(handle, &matrix.header) == NGS2_ERROR_INVALID_VOICE_MATRIX_INDEX &&
	          Ngs2VoiceControl(handle, &volume.header) == NGS2_ERROR_INVALID_VOICE_OUTPUT_INDEX &&
	          Ngs2VoiceControl(handle, &port_matrix.header) ==
	              NGS2_ERROR_INVALID_VOICE_OUTPUT_INDEX &&
	          Ngs2VoiceControl(handle, &patch.header) == NGS2_ERROR_INVALID_VOICE_OUTPUT_INDEX,
	      "a matrix or port parameter on a mastering voice did not fail");
	const auto past = static_cast<uint32_t>(m.source.ports.size()) << 24u;
	Check(run(m.source, {{6, 0, 1, 0, {.f = 0.5f}}, {past | 6, 0, 1}}) ==
	              NGS2_ERROR_INVALID_VOICE_OUTPUT_INDEX &&
	          m.source.ports[0].volume == 1.0f,
	      "a command applied although a later one failed");
	Check(run(m.source, {{6, 0, 1, 0, {.f = 0.5f}}}) == OK && m.source.ports[0].volume == 0.5f,
	      "a port volume command did not apply");
}

// A render checks the system handle, then the buffer array, then each buffer in index order, and
// returns the first failure.
void TestRenderBufferChecks() {
	Ngs2Internal unregistered;
	Check(Ngs2SystemRender(reinterpret_cast<uintptr_t>(&unregistered), nullptr, 33) ==
	          NGS2_ERROR_INVALID_SYSTEM_HANDLE,
	      "a render of an unknown system handle did not fail first");

	RenderSystem system(4);
	const auto   handle = system.handle;
	// Room for 38 channels of one 4-sample grain.
	std::array<float, 38 * 4> pcm {};
	auto*                     data   = pcm.data();
	auto                      render = [&](std::initializer_list<Ngs2RenderBufferInfo> buffers) {
		return Ngs2SystemRender(handle, std::data(buffers), static_cast<uint32_t>(buffers.size()));
	};
	std::array<Ngs2RenderBufferInfo, 33> many;
	many.fill({data, 32, 0x18, 2});
	Check(Ngs2SystemRender(handle, nullptr, 33) == NGS2_ERROR_INVALID_RENDER_BUFFER_ADDRESS &&
	          Ngs2SystemRender(handle, many.data(), 33) == NGS2_ERROR_INVALID_NUM_BUFFERS &&
	          Ngs2SystemRender(handle, many.data(), 32) == OK,
	      "render did not take up to 32 buffers from a non-null array");
	for (const uint32_t type: {0x14u, 0x1au}) {
		Check(render({{data, 32, type, 2}}) == NGS2_ERROR_INVALID_WAVEFORM_TYPE,
		      "a render buffer type other than int16 or float was accepted");
	}
	Check(render({{data, 32, 0x18, 0}}) == NGS2_ERROR_INVALID_NUM_CHANNELS &&
	          render({{data, sizeof(pcm), 0x18, 38}}) == OK,
	      "a render buffer without channels was accepted or one of 38 channels was rejected");
	// Two channels of one grain of 2- or 4-byte samples; a larger buffer passes.
	for (const uint32_t type: {0x12u, 0x13u, 0x18u, 0x19u}) {
		const size_t need = type < 0x18 ? 16 : 32;
		Check(render({{data, need - 1, type, 2}}) == NGS2_ERROR_INVALID_RENDER_BUFFER_SIZE &&
		          render({{data, need, type, 2}}) == OK && render({{data, need + 1, type, 2}}) == OK,
		      "a render buffer was not checked to hold one grain");
	}
	Check(render({{data, 31, 0x18, 2}, {data, 32, 0x10, 2}}) ==
	              NGS2_ERROR_INVALID_RENDER_BUFFER_SIZE &&
	          render({{nullptr, 32, 0x10, 0}}) == NGS2_ERROR_INVALID_WAVEFORM_TYPE &&
	          render({{nullptr, 32, 0x18, 0}}) == NGS2_ERROR_INVALID_NUM_CHANNELS &&
	          render({{nullptr, 0, 0x18, 2}}) == NGS2_ERROR_INVALID_RENDER_BUFFER_ADDRESS,
	      "render buffers were not checked in index order, by type, channels, address and size");
}

// A failed render renders and writes nothing.
void TestFailedRender() {
	MasteringRender m;
	m.Play({8192}, 12);
	std::array<int16_t, 4> pcm;
	pcm.fill(0x7f7f);
	const Ngs2RenderBufferInfo buffers[2] = {{pcm.data(), sizeof(pcm), 0x12, 1},
	                                         {pcm.data(), sizeof(pcm), 0x10, 1}};
	Check(m.Setup(1) == OK &&
	          Ngs2SystemRender(m.render_system.handle, buffers, 2) ==
	              NGS2_ERROR_INVALID_WAVEFORM_TYPE &&
	          m.source.decoded_samples == 0 &&
	          std::ranges::all_of(pcm, [](int16_t s) { return s == 0x7f7f; }),
	      "a failed render rendered its voices or wrote a buffer");
}

// A voice writes one grain of frames and keeps the rest of its buffer, a buffer no voice wrote is
// zeroed over its whole size, and a big-endian buffer keeps its bytes.
void TestRenderBufferWrites() {
	MasteringRender m;
	m.Play({8192}, 8);
	const auto handle = m.render_system.handle;
	auto       fill   = [](auto& data) { std::memset(data.data(), 0x7f, sizeof(data)); };
	// Whether bytes `from` on of `data` all equal `value`.
	auto bytes_are = [](const auto& data, size_t from, uint8_t value) {
		const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
		return std::all_of(bytes + from, bytes + sizeof(data),
		                   [&](uint8_t byte) { return byte == value; });
	};
	// The mono voice into 2-channel buffers 16 bytes longer than one grain.
	std::array<int16_t, 16> pcm16;
	std::array<float, 12>   pcm;
	std::array<float, 8>    unused;
	fill(pcm16);
	fill(unused);
	const Ngs2RenderBufferInfo buffers[2] = {{pcm16.data(), sizeof(pcm16), 0x12, 2},
	                                         {unused.data(), sizeof(unused), 0x18, 1}};
	Check(m.Setup(1) == OK && Ngs2SystemRender(handle, buffers, 2) == OK &&
	          bytes_are(pcm16, 16, 0x7f) && bytes_are(unused, 0, 0),
	      "an int16 buffer lost its tail or a buffer no voice wrote was not zeroed in full");
	fill(pcm);
	Ngs2RenderBufferInfo output {pcm.data(), sizeof(pcm), 0x18, 2};
	Check(Ngs2SystemRender(handle, &output, 1) == OK && bytes_are(pcm, 32, 0x7f),
	      "a float buffer lost its tail");
	fill(pcm);
	output.waveform_type = 0x19;
	Check(Ngs2SystemRender(handle, &output, 1) == OK && bytes_are(pcm, 0, 0x7f),
	      "a big-endian buffer was written");
	// The first writer copies: silence at a negative gain stays -0.
	output.waveform_type = 0x18;
	Check(m.Gain(-1.0f, -1.0f) == OK && Ngs2SystemRender(handle, &output, 1) == OK,
	      "silent mastering voice failed to render");
	for (uint32_t i = 0; i < 4; ++i) {
		Check(pcm[i * 2] == 0.0f && std::signbit(pcm[i * 2]),
		      "the first float writer added its samples instead of copying them");
	}
}

void TestMasteringControlErrors() {
	MasteringRender m;
	const float     levels[64] = {};
	Check(m.Control(0, 8) == OK &&
	          m.Control(0, 0, 0, 15) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE &&
	          m.Control(2, 0, 0, 15) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE &&
	          m.Control(3, 0, 0, 15) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE &&
	          m.Control(6, 0, 0, 15) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE &&
	          m.Control(4, 0, 0, 15) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE &&
	          m.Control(5, 0, 0, 15) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE &&
	          m.Matrix(5, levels, 4, 23) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE,
	      "undersized mastering controls were accepted or checked after their values");
	Check(m.Control(0, 0) == NGS2_ERROR_INVALID_NUM_CHANNELS &&
	          m.Control(0, 9) == NGS2_ERROR_INVALID_NUM_CHANNELS && m.voice.channels == 8,
	      "mastering setup accepted a channel count outside 1..maxChannels");
	Check(m.Matrix(16, levels, 4) == NGS2_ERROR_INVALID_MATRIX_TYPE &&
	          m.Matrix(15, levels, 64) == OK && m.Matrix(3, levels, 8) == OK,
	      "mastering matrix type range was wrong");
	Check(m.Control(7, 0) == NGS2_ERROR_INVALID_VOICE_CONTROL_ID &&
	          m.Control(7, 0, 0, 8) == NGS2_ERROR_INVALID_VOICE_CONTROL_ID &&
	          m.Control(0x8000, 0) == NGS2_ERROR_INVALID_VOICE_CONTROL_ID &&
	          m.Control(0xffff, 0, 0, 8) == NGS2_ERROR_INVALID_VOICE_CONTROL_ID,
	      "unknown mastering control was not rejected by id");
}

int32_t KYTY_SYSV_ABI RejectRackBuffer(Ngs2ContextBufferInfo* /*buffer*/) {
	Check(false, "a rack buffer was allocated or freed for a rejected option");
	return -1;
}

void TestMasteringRackOptionRanges() {
	Ngs2Internal              system;
	const auto                system_handle = reinterpret_cast<uintptr_t>(&system);
	const Ngs2BufferAllocator allocator {RejectRackBuffer, RejectRackBuffer, 0};
	// The rack buffer is sized for a valid option.
	auto                  option = SingleVoiceRackOption(0x3000);
	Ngs2ContextBufferInfo buffer {};
	Check(Ngs2RackQueryBufferSize(0x3000, &option.common, &buffer) == OK,
	      "mastering rack size query failed");
	const auto storage = std::make_unique<std::byte[]>(buffer.host_buffer_size);
	buffer.host_buffer = storage.get();
	struct Case {
		uint32_t max_channels, blocks;
		int32_t  error;
	};
	for (const auto [max_channels, blocks, error]:
	     {Case {0, 8, NGS2_ERROR_INVALID_NUM_CHANNELS},
	      Case {38, 8, NGS2_ERROR_INVALID_NUM_CHANNELS},
	      Case {8, 0, NGS2_ERROR_INVALID_PEAK_METER_NUM_BLOCKS},
	      Case {8, 257, NGS2_ERROR_INVALID_PEAK_METER_NUM_BLOCKS}}) {
		option.mastering.max_channels          = max_channels;
		option.mastering.num_peak_meter_blocks = blocks;
		Ngs2ContextBufferInfo query {};
		uintptr_t             handle = 0;
		Check(Ngs2RackQueryBufferSize(0x3000, &option.common, &query) == error &&
		          Ngs2RackCreate(system_handle, 0x3000, &option.common, &buffer, &handle) ==
		              error &&
		          Ngs2RackCreateWithAllocator(system_handle, 0x3000, &option.common, &allocator,
		                                      &handle) == error &&
		          handle == 0,
		      "mastering rack accepted a channel count outside 1..37 or a peak meter block count "
		      "outside 1..256");
	}
	option.mastering.max_channels          = 37;
	option.mastering.num_peak_meter_blocks = 256;
	RenderRack rack(system, 0x3000, option.common);
	Check(rack.Voice().mastering->meter_blocks.size() == 2 * 37 * 256,
	      "a peak meter window was not sized for every channel and block");
}

void TestRackGetVoiceHandleErrors() {
	Ngs2Internal system;
	auto         option = SingleVoiceRackOption(0x1000);
	option.common.max_voices = 3;
	RenderRack rack(system, 0x1000, option.common);
	// The handle of a destroyed rack, whose buffer is still allocated.
	std::unique_ptr<std::byte[]> storage;
	uintptr_t                    destroyed = 0;
	{
		RenderRack dead(system, 0x1000, option.common);
		destroyed = dead.handle;
		storage   = std::move(dead.storage);
	}
	Check(Ngs2RackDestroy(destroyed, nullptr) == NGS2_ERROR_INVALID_RACK_HANDLE,
	      "a destroyed rack was destroyed again");
	constexpr uintptr_t sentinel = 0x5a5a;
	uintptr_t           handle   = sentinel;
	Check(Ngs2RackGetVoiceHandle(destroyed, 0, &handle) == NGS2_ERROR_INVALID_RACK_HANDLE &&
	          Ngs2RackGetVoiceHandle(0, 0, &handle) == NGS2_ERROR_INVALID_RACK_HANDLE &&
	          Ngs2RackGetVoiceHandle(destroyed, 0, nullptr) == NGS2_ERROR_INVALID_RACK_HANDLE &&
	          Ngs2RackGetVoiceHandle(rack.handle, 3, nullptr) == NGS2_ERROR_INVALID_OUT_ADDRESS &&
	          Ngs2RackGetVoiceHandle(rack.handle, 3, &handle) == NGS2_ERROR_INVALID_VOICE_INDEX &&
	          handle == sentinel,
	      "voice handle lookup did not reject the rack, the out address and the index in order");
	Check(Ngs2RackGetVoiceHandle(rack.handle, 2, &handle) == OK &&
	          handle == reinterpret_cast<uintptr_t>(&rack.Voice() + 2),
	      "voice handle lookup did not return the last voice");
}

// The context buffers the test allocator freed.
std::vector<Ngs2ContextBufferInfo> g_freed_buffers;

int32_t KYTY_SYSV_ABI AllocContextBuffer(Ngs2ContextBufferInfo* buffer) {
	buffer->host_buffer = std::malloc(buffer->host_buffer_size);
	return OK;
}

// Frees the buffer, overwrites its argument and fails.
int32_t KYTY_SYSV_ABI FreeContextBuffer(Ngs2ContextBufferInfo* buffer) {
	g_freed_buffers.push_back(*buffer);
	std::free(buffer->host_buffer);
	*buffer = {};
	return -1;
}

bool SameBuffer(const Ngs2ContextBufferInfo& a, const Ngs2ContextBufferInfo& b) {
	return std::memcmp(&a, &b, sizeof(a)) == 0;
}

void TestSystemDestroy() {
	const Ngs2BufferAllocator allocator {AllocContextBuffer, FreeContextBuffer, 0x77};
	auto                      sampler_option = SingleVoiceRackOption(0x1000);
	auto                      master_option  = SingleVoiceRackOption(0x3000);
	uintptr_t                 system = 0, sampler = 0, master = 0, kept = 0;
	Check(Ngs2SystemCreateWithAllocator(nullptr, &allocator, &system) == OK &&
	          Ngs2RackCreateWithAllocator(system, 0x1000, &sampler_option.common, &allocator,
	                                      &sampler) == OK &&
	          Ngs2RackCreateWithAllocator(system, 0x3000, &master_option.common, &allocator,
	                                      &master) == OK &&
	          Ngs2RackCreateWithAllocator(system, 0x3000, &master_option.common, &allocator,
	                                      &kept) == OK,
	      "allocator system or rack creation failed");
	auto*                 rack         = reinterpret_cast<Ngs2RackInternal*>(sampler);
	auto&                 voice        = *reinterpret_cast<Ngs2VoiceInternal*>(rack + 1);
	const auto            voice_handle = reinterpret_cast<uintptr_t>(&voice);
	Ngs2ContextBufferInfo sentinel;
	std::memset(&sentinel, 0x5a, sizeof(sentinel));

	// Destroying a rack disconnects the voices patched into it and ignores the free result.
	Ngs2VoicePatchParam patch {{24, 0, 5}, 0, 0, master};
	Check(Ngs2VoiceControl(voice_handle, &patch.header) == OK && voice.ports[0].dest != nullptr,
	      "patch to the mastering rack failed");
	const auto master_buffer = reinterpret_cast<const Ngs2RackInternal*>(master)->buffer_info;
	auto       out           = sentinel;
	Check(Ngs2RackDestroy(master, &out) == OK && SameBuffer(out, master_buffer) &&
	          g_freed_buffers.size() == 1 && SameBuffer(g_freed_buffers[0], master_buffer) &&
	          voice.ports[0].dest == nullptr,
	      "rack destroy did not copy and free its buffer or kept a patch into the rack");
	out = sentinel;
	Check(Ngs2RackDestroy(master, &out) == NGS2_ERROR_INVALID_RACK_HANDLE &&
	          SameBuffer(out, sentinel) && g_freed_buffers.size() == 1,
	      "a destroyed rack was destroyed again or its out-info was written");

	// Destroying the system frees its buffer and detaches its racks, not another system's.
	uintptr_t other = 0, other_rack = 0;
	Check(Ngs2SystemCreateWithAllocator(nullptr, &allocator, &other) == OK &&
	          Ngs2RackCreateWithAllocator(other, 0x1000, &sampler_option.common, &allocator,
	                                      &other_rack) == OK,
	      "second allocator system or rack creation failed");
	patch.dest_handle = kept;
	Check(Ngs2VoiceControl(voice_handle, &patch.header) == OK && voice.ports[0].dest != nullptr,
	      "patch to the kept mastering rack failed");
	const auto system_buffer = reinterpret_cast<const Ngs2Internal*>(system)->buffer_info;
	out                      = sentinel;
	Check(Ngs2SystemDestroy(system, &out) == OK && SameBuffer(out, system_buffer) &&
	          g_freed_buffers.size() == 2 && SameBuffer(g_freed_buffers[1], system_buffer),
	      "system destroy did not copy and free its buffer");
	out = sentinel;
	Check(Ngs2SystemDestroy(system, &out) == NGS2_ERROR_INVALID_SYSTEM_HANDLE &&
	          SameBuffer(out, sentinel) && g_freed_buffers.size() == 2,
	      "a destroyed system was destroyed again or its out-info was written");
	Ngs2SystemInfo info {};
	Check(Ngs2SystemGetInfo(other, &info, sizeof(info)) == OK && info.rack_count == 1,
	      "destroying a system detached another system's rack");

	// The racks stay valid handles on a placeholder system, disconnected from their patches, and
	// their voice calls apply.
	Ngs2VoiceEventParam   play {{sizeof(Ngs2VoiceEventParam), 0, 6}, 1};
	Ngs2SamplerVoiceState state {};
	Check(rack->ngs == &g_detached_system && voice.ports[0].dest == nullptr &&
	          Ngs2VoiceControl(voice_handle, &play.header) == OK &&
	          Ngs2VoiceGetState(voice_handle, &state.voice_state, sizeof(state)) == OK &&
	          (state.voice_state.state_flags & 1) != 0,
	      "a rack of a destroyed system was not detached, kept its patch or ignored a voice call");
	Check(Ngs2RackDestroy(kept, nullptr) == OK && Ngs2RackDestroy(sampler, nullptr) == OK &&
	          Ngs2RackDestroy(other_rack, nullptr) == OK &&
	          Ngs2SystemDestroy(other, nullptr) == OK && g_freed_buffers.size() == 6,
	      "a rack of a destroyed system was not destroyed with its buffer");
}

// Runs `call` on another thread and `meanwhile` on this one, then fails unless `call` returned
// within 5 s.
template <typename Call, typename Meanwhile>
void RunOnOtherThread(Call call, Meanwhile meanwhile, const char* message) {
	std::packaged_task<void()> task(call);
	auto                       done = task.get_future();
	std::thread                thread(std::move(task));
	meanwhile();
	Check(done.wait_for(std::chrono::seconds(5)) == std::future_status::ready, message);
	thread.join();
}

void TestUserLocks() {
	const Ngs2BufferAllocator allocator {AllocContextBuffer, FreeContextBuffer, 0};
	auto                      option = SingleVoiceRackOption(0x1000);
	uintptr_t                 system = 0, rack = 0;
	Check(Ngs2SystemCreateWithAllocator(nullptr, &allocator, &system) == OK &&
	          Ngs2RackCreateWithAllocator(system, 0x1000, &option.common, &allocator, &rack) == OK,
	      "allocator system or rack creation failed");
	auto*                      internal    = reinterpret_cast<Ngs2RackInternal*>(rack);
	const auto&                system_lock = reinterpret_cast<Ngs2Internal*>(system)->user_lock;
	const auto&                rack_lock   = internal->user_lock;
	float                      pcm[512];
	const Ngs2RenderBufferInfo output {pcm, sizeof(pcm), 0x18, 2};

	// Held locks do not block rendering on other threads, which cannot release them.
	Check(Ngs2SystemLock(system) == OK &&
	          system_lock.owner == Common::Thread::GetThreadIdUnique() &&
	          Ngs2SystemLock(system) == OK && Ngs2RackLock(rack) == OK,
	      "user lock failed or did not record its owner");
	auto render = [&] {
		Check(Ngs2SystemRender(system, &output, 1) == OK && Ngs2SystemUnlock(system) == OK &&
		          Ngs2RackUnlock(rack) == OK,
		      "a render failed under a user lock");
	};
	RunOnOtherThread(render, [] {}, "a held user lock blocked rendering");
	Check(system_lock.depth == 2 && rack_lock.depth == 1, "another thread released a user lock");
	Check(Ngs2SystemUnlock(system) == OK && system_lock.depth == 1 &&
	          Ngs2SystemUnlock(system) == OK && system_lock.depth == 0 &&
	          Ngs2SystemUnlock(system) == OK && system_lock.depth == 0,
	      "user lock depth was not counted");

	// Another thread takes a held lock only once it is released.
	std::atomic_bool released = false;
	Check(Ngs2SystemLock(system) == OK, "user lock failed");
	auto lock = [&] {
		Check(Ngs2SystemLock(system) == OK && released, "a held user lock was taken");
		Ngs2SystemUnlock(system);
	};
	auto release = [&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		released = true;
		Ngs2SystemUnlock(system);
	};
	RunOnOtherThread(lock, release, "a released user lock was not taken");

	// Locks held across destroys are released through valid handles only.
	Check(Ngs2SystemLock(system) == OK && Ngs2SystemDestroy(system, nullptr) == OK,
	      "a locked system was not destroyed");
	Check(Ngs2RackUnlock(rack) == OK && rack_lock.depth == 0 && Ngs2RackLock(rack) == OK &&
	          Ngs2RackDestroy(rack, nullptr) == OK &&
	          Ngs2RackUnlock(rack) == NGS2_ERROR_INVALID_RACK_HANDLE &&
	          Ngs2RackLock(rack) == NGS2_ERROR_INVALID_RACK_HANDLE &&
	          Ngs2RackLock(0) == NGS2_ERROR_INVALID_RACK_HANDLE,
	      "a rack lock held across its system's destroy was not released, or a destroyed rack was "
	      "locked");
}

void TestMasteringVoiceState() {
	MasteringRender m;
	alignas(Ngs2MasteringVoiceState) std::array<uint8_t, 0x140> storage;
	storage.fill(0xa5);
	auto*      state  = reinterpret_cast<Ngs2VoiceState*>(storage.data());
	const auto handle = reinterpret_cast<uintptr_t>(&m.voice);
	// An undersized buffer gets only the header.
	Check(m.Setup(2) == OK &&
	          Ngs2VoiceGetState(handle, state, 0x137) == NGS2_ERROR_INVALID_OUT_SIZE &&
	          state->state_flags == 1 && state->error_code == 0 &&
	          AllBytes(storage.begin() + 8, storage.end(), 0xa5),
	      "undersized mastering state buffer was accepted or written past its header");
	Check(Ngs2VoiceGetState(handle, state, storage.size()) == OK && state->state_flags == 1 &&
	          state->error_code == 0 && AllBytes(storage.begin() + 8, storage.begin() + 0x138, 0) &&
	          AllBytes(storage.begin() + 0x138, storage.end(), 0xa5),
	      "mastering state was not filled or was written past its size");
	// Between PLAY and the next render the limiter and the peak meters report nothing.
	float pcm[4 * 2];
	auto  reports = [&] {
		const auto s = m.State();
		return s.limiter_peak_level != 0.0f && s.input_peak_height[0] != 0.0f &&
		       s.output_peak_height[0] != 0.0f;
	};
	m.Play({16384, 8192}, 64);
	Check(m.Limiter(1, 0.25f) == OK && m.Control(6, 1) == OK && m.Render(pcm, 2) == OK && reports(),
	      "the mastering limiter or peak meters reported nothing");
	m.voice.SetEvent(1);
	storage.fill(0xa5);
	Check(Ngs2VoiceGetState(handle, state, storage.size()) == OK && state->state_flags == 1 &&
	          state->error_code == 0 && AllBytes(storage.begin() + 8, storage.begin() + 0x138, 0),
	      "a played mastering voice reported its modules before its first render");
	Check(m.Render(pcm, 2) == OK && reports(),
	      "a played mastering voice reported nothing after its first render");
}

struct ReverbControl {
	Ngs2VoiceParamHeader header {96, 0, 0x20010001};
	float                wet = 1.0f, dry = 0.0f;
	int32_t              room = 0, room_hf = 0;
	uint32_t             reflection_pattern = 0;
	float                decay_time = 1.0f, hf_ratio = 1.0f;
	int32_t              reflections       = 0;
	float                reflections_delay = 0.0f;
	int32_t              reverb            = -10000;
	float    reverb_delay = 0.0f, diffusion = 100.0f, density = 100.0f, hf_reference = 5000.0f;
	uint32_t channel_mask = 0, reserved[7] {};
};
static_assert(sizeof(ReverbControl) == 96);

struct ReverbFixture {
	Fixture           source;
	Ngs2RackInternal  rack {};
	Ngs2VoiceInternal voice;

	explicit ReverbFixture(uint32_t channels = 1): source(48000, channels) {
		rack.ngs   = &source.system;
		rack.type  = Ngs2RackType::Reverb;
		voice.rack = &rack;
		Setup();
		source.voice.ports.push_back({&voice, 0, 1.0f, -1});
	}

	void Setup() {
		struct {
			Ngs2VoiceParamHeader header {24, 0, 0x20010000};
			uint32_t             input, output, flags = 0, reserved = 0;
		} setup {{24, 0, 0x20010000}, source.voice.channels, source.voice.channels};
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &setup.header) == OK,
		      "reverb setup failed");
		Event(1);
	}

	void Control(const ReverbControl& param) {
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &param.header) == OK,
		      "reverb I3DL2 control failed");
	}

	void Event(uint32_t event) {
		Ngs2VoiceEventParam param {{sizeof(Ngs2VoiceEventParam), 0, 6}, event};
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&voice), &param.header) == OK,
		      "reverb event failed");
	}

	const std::vector<float>& Render(uint32_t grain) {
		source.voice.rendered = voice.rendered = false;
		Ngs2RenderVoice(voice, {&source.voice, &voice}, grain);
		return voice.samples;
	}
};

void TestReverbMaskAndLevels() {
	ReverbFixture f(6);
	ReverbControl param;
	param.wet               = 2.0f;
	param.dry               = 3.0f;
	param.channel_mask      = 0x8; // The stock presets exclude the LFE channel.
	param.reflections_delay = 0.001f;
	f.Control(param);
	const int16_t impulse[6] = {8192, 0, 0, 8192, 0, 0};
	f.source.Queue(impulse, 1, 0);
	// The impulse plays at output 3, its reflection 48 samples later.
	const auto& output = f.Render(128);
	Check(output[3] == 0.75f && output[3 * 128 + 3] == 0.75f && output[51] == 0.5f &&
	          output[3 * 128 + 51] == 0.0f,
	      "reverb lost gain above one, dry mixing or the preset LFE mask");

	ReverbFixture clipped;
	param.channel_mask = 0;
	param.wet = param.dry = 64.0f;
	clipped.Control(param);
	clipped.source.Queue(impulse, 1, 0);
	const auto& limited = clipped.Render(128);
	Check(limited[3] == 8.0f && limited[51] == 8.0f,
	      "reverb wet/dry gains did not clamp to the PS5 maximum of 32");

	ReverbFixture toggled;
	param                   = {};
	param.reflections_delay = 0.02f;
	toggled.Control(param);
	toggled.source.Queue(impulse, 1, 0);
	toggled.Render(64);
	param.channel_mask = 1;
	toggled.Control(param);
	param.channel_mask = 0;
	toggled.Control(param);
	const auto& cleared = toggled.Render(2048);
	Check(std::ranges::all_of(cleared, [](float v) { return v == 0.0f; }),
	      "unmasking a channel replayed its old reflection");
}

void TestReverbRoomFilter() {
	std::vector<int16_t> sine(48000);
	for (size_t i = 0; i < sine.size(); ++i) {
		sine[i] =
		    static_cast<int16_t>(8192.0 * std::sin(2.0 * std::numbers::pi * 5000 * i / 48000));
	}
	auto energy = [&](int32_t room_hf, float reference) {
		ReverbFixture f;
		ReverbControl param;
		param.room_hf      = room_hf;
		param.hf_reference = reference;
		f.Control(param);
		f.source.Queue(sine.data(), sine.size(), 0);
		const auto& output = f.Render(sine.size());
		double      energy = 0.0;
		for (size_t i = sine.size() / 2; i < sine.size(); ++i) {
			energy += double(output[i]) * output[i];
		}
		return energy;
	};
	const double bright = energy(0, 5000.0f);
	const double dark   = energy(-6000, 5000.0f);
	Check(std::abs(std::sqrt(dark / bright) - 0.001) < 0.00003,
	      "roomHF did not attenuate early reflections at HFReference");
	Check(energy(-2000, 1000.0f) < energy(-2000, 5000.0f) * 0.1,
	      "HFReference did not move the room filter response");

	ReverbFixture extreme;
	ReverbControl param;
	param.room_hf      = -10000;
	param.hf_reference = 20.0f;
	extreme.Control(param);
	const int16_t impulse = 8192;
	extreme.source.Queue(&impulse, 1, 0);
	const auto& output = extreme.Render(32);
	Check(output[3] > 0.0f && std::ranges::all_of(output, [](float v) { return std::isfinite(v); }),
	      "extreme room filtering rounded its input coefficient to zero");
}

void TestReverbLifecycleAndDecayRange() {
	const int16_t impulse = 8192;
	for (uint32_t event: {2u, 4u, 8u}) {
		ReverbFixture f;
		ReverbControl param;
		param.reflections_delay = 0.02f;
		f.Control(param);
		f.source.Queue(&impulse, 1, 0);
		f.Render(64);
		f.Event(event);
		f.Render(64); // Include a stopped render before restarting the effect.
		f.Event(1);
		const auto& output = f.Render(2048);
		Check(std::ranges::all_of(output, [](float v) { return v == 0.0f; }),
		      "restarted reverb replayed reflections from a terminated voice");
	}
	ReverbFixture reset;
	ReverbControl param;
	param.wet = 2.0f;
	param.dry = 3.0f;
	reset.Control(param);
	reset.Setup();
	reset.source.Queue(&impulse, 1, 0);
	const auto& defaults = reset.Render(4096);
	Check(std::ranges::all_of(defaults, [](float v) { return v == 0.0f; }),
	      "reverb setup did not restore the silent default preset");

	auto tail = [&](float ratio) {
		ReverbFixture f;
		ReverbControl param;
		param.reflections = -10000;
		param.reverb      = 0;
		param.hf_ratio    = ratio;
		f.Control(param);
		f.source.Queue(&impulse, 1, 0);
		return f.Render(8192);
	};
	const auto damped = tail(0.01f), brighter = tail(0.1f);
	float      difference = 0.0f;
	for (size_t i = 0; i < damped.size(); ++i) {
		Check(std::isfinite(damped[i]), "minimum HF decay ratio produced nonfinite audio");
		difference = std::max(difference, std::abs(damped[i] - brighter[i]));
	}
	Check(difference > 0.001f, "valid PS5 HF decay ratios below 0.1 were clamped away");
}

void TestReverbDryLevel() {
	Fixture          f(48000);
	Ngs2RackInternal reverb_rack {};
	reverb_rack.ngs  = &f.system;
	reverb_rack.type = Ngs2RackType::Reverb;
	Ngs2VoiceInternal reverb;
	reverb.rack = &reverb_rack;
	f.voice.ports.push_back({&reverb, 0, 1.0f, -1});
	const int16_t pcm = 8192;
	f.Queue(&pcm, 1, 0);
	struct {
		Ngs2VoiceParamHeader header {24, 24, 0x20010000};
		uint32_t             channels[4] = {1, 1, 0, 0};
		Ngs2VoiceParamHeader levels_header {96, 0, 0x20010001};
		float                levels[22] = {0.0f, 0.4f};
	} setup;
	Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&reverb), &setup.header);
	reverb.SetEvent(1);
	Ngs2RenderVoice(reverb, {&f.voice, &reverb}, 4);
	Check(reverb.has_samples && reverb.samples[3] == 0.25f * 0.4f,
	      "reverb did not pass its dry signal");
}

// Geometry flags: source cone=1, Doppler=2, volume matrix=4, Audio3d attributes=8.
void TestGeomStereoPlacement() {
	Ngs2GeomListenerParam listener;
	Ngs2GeomListenerWork  work;
	Ngs2GeomResetListenerParam(&listener);
	Check(listener.orient_front.z == -1.0f && listener.sound_speed == 340.29f,
	      "geometry listener defaults are incorrect");

	auto place = [&](float x, float z, uint32_t format = 2) {
		Ngs2GeomSourceParam source;
		Ngs2GeomResetSourceParam(&source);
		source.matrix_format = format;
		source.position      = {x, 0.0f, z};
		Ngs2GeomAttribute attrib;
		Check(Ngs2GeomApply(&work, &source, &attrib, 4) == OK, "geom apply failed");
		for (uint32_t i = format; i < 64; ++i) {
			Check(attrib.level[i] == 0.0f, "geometry emitted more than one input row");
		}
		return attrib;
	};
	for (uint32_t flags: {0u, 1u}) {
		// No flag means right-handed; bit 0 explicitly selects left-handed coordinates.
		listener.orient_front.z = flags == 0 ? -1.0f : 1.0f;
		Check(Ngs2GeomCalcListener(&listener, &work, flags) == OK, "geom listener failed");
		auto attrib = place(0.0f, listener.orient_front.z);
		Check(std::abs(attrib.level[0] - attrib.level[1]) < 0.001f && attrib.level[0] > 0.5f,
		      "source ahead should be centred");
		attrib = place(1.0f, 0.0f);
		Check(attrib.level[1] > 0.99f && std::abs(attrib.level[0]) < 0.001f,
		      "source on the right should pan right in either coordinate system");
		attrib = place(-1.0f, 0.0f);
		Check(attrib.level[0] > 0.99f && std::abs(attrib.level[1]) < 0.001f,
		      "source on the left should pan left in either coordinate system");
		Check(place(1.0f, 0.0f, 1).level[0] == 1.0f && place(-1.0f, 0.0f, 1).level[0] == 1.0f,
		      "mono geometry output depends on stereo pan direction");
		const auto near = place(2.0f, 0.0f);
		Check(place(20.0f, 0.0f).level[1] < near.level[1], "a distant source should be quieter");
	}
	listener.position     = {10.0f, 0.0f, 0.0f};
	listener.orient_front = {1.0f, 0.0f, 0.0f};
	Check(Ngs2GeomCalcListener(&listener, &work, 0) == OK, "rotated listener failed");
	Check(place(10.0f, 1.0f).level[1] > 0.99f, "listener position or rotation was ignored");
}

void TestGeomRolloffAndFlags() {
	Ngs2GeomListenerParam listener;
	Ngs2GeomListenerWork  work;
	Ngs2GeomResetListenerParam(&listener);
	Check(Ngs2GeomCalcListener(&listener, &work, 0) == OK, "geom listener failed");
	Ngs2GeomSourceParam source;
	Ngs2GeomResetSourceParam(&source);
	Ngs2GeomAttribute attrib;
	// The six models are inverse, linear, exponential, then their clamped variants.
	const float at_five[3]   = {1.0f / 3.0f, 7.0f / 9.0f, std::sqrt(0.2f)};
	const float at_twenty[6] = {2.0f / 21.0f, 0.0f, std::sqrt(0.05f),
	                            2.0f / 11.0f, 0.5f, std::sqrt(0.1f)};
	for (uint32_t model = 0; model < 6; ++model) {
		source.rolloff  = {model, 10.0f, 0.5f, 1.0f};
		source.position = {0.0f, 0.0f, -5.0f};
		Check(Ngs2GeomApply(&work, &source, &attrib, 8) == OK &&
		          std::abs(attrib.a3d_attrib.volume - at_five[model % 3]) < 1e-6f,
		      "geometry selected the wrong rolloff equation");
		source.position.z = -20.0f;
		Check(Ngs2GeomApply(&work, &source, &attrib, 8) == OK &&
		          std::abs(attrib.a3d_attrib.volume - at_twenty[model]) < 1e-6f,
		      "geometry confused clamped and unclamped rolloff models");
	}

	source.rolloff.rolloff_factor = 0.0f;
	source.position               = {0.0f, 0.0f, -1.0f};
	source.direction              = {0.0f, 0.0f, -1.0f};
	source.cone                   = {1.0f, 30.0f, 0.0f, 60.0f};
	source.velocity               = {0.0f, 0.0f, 5.0f};
	Check(Ngs2GeomApply(&work, &source, &attrib, 4) == OK && attrib.pitch_ratio == 1.0f &&
	          attrib.a3d_attrib.volume == 0.0f && attrib.a3d_attrib.position.z == 0.0f &&
	          attrib.level[0] > 0.5f && attrib.level[1] > 0.5f,
	      "matrix-only geometry applied disabled cone, Doppler, or Audio3d flags");
	Check(Ngs2GeomApply(&work, &source, &attrib, 8) == OK && attrib.a3d_attrib.volume == 1.0f,
	      "disabled source cone changed Audio3d volume");
	for (float value: attrib.level) {
		Check(value == 0.0f, "Audio3d-only geometry calculated a volume matrix");
	}
	Check(Ngs2GeomApply(&work, &source, &attrib, 1 | 8) == OK && attrib.a3d_attrib.volume == 0.0f,
	      "enabled source cone did not attenuate a listener behind the source");
	source.cone.outer_angle = 360.0f;
	// acos and the conversion to degrees can round just below the outer cone boundary.
	Check(Ngs2GeomApply(&work, &source, &attrib, 1 | 8) == OK &&
	          std::abs(attrib.a3d_attrib.volume) < 1e-6f,
	      "360-degree outer cone bypassed source directionality");
	source.cone      = {2.0f, 360.0f, 2.0f, 360.0f};
	source.max_level = 0.75f;
	Check(Ngs2GeomApply(&work, &source, &attrib, 1 | 8) == OK && attrib.a3d_attrib.volume == 0.75f,
	      "source cone amplification exceeded the maximum level");
	source.cone      = {-1.0f, 0.0f, 1.0f, 360.0f};
	source.direction = {1.0f, 0.0f, 0.0f};
	source.max_level = 1.0f;
	Check(Ngs2GeomApply(&work, &source, &attrib, 1 | 8) == OK &&
	          std::abs(attrib.a3d_attrib.volume - 0.5f) < 1e-6f,
	      "cone levels were not clamped before interpolation");
	source.position  = {};
	source.rolloff   = {0, 100.0f, 1.0f, 1.0f};
	source.min_level = source.max_level = 0.0f;
	Check(Ngs2GeomApply(&work, &source, &attrib, 8) == OK && attrib.a3d_attrib.volume == 0.0f,
	      "a muted colocated source produced a non-finite volume");
}

void TestGeomDoppler() {
	Ngs2GeomListenerParam listener;
	Ngs2GeomListenerWork  work;
	Ngs2GeomResetListenerParam(&listener);
	Check(Ngs2GeomCalcListener(&listener, &work, 0) == OK, "geom listener failed");

	auto pitch = [&](float source_vz, float listener_vz, uint32_t flags = 2,
	                 float doppler_factor = 1.0f) {
		Ngs2GeomListenerWork moving = work;
		moving.velocity             = {0.0f, 0.0f, listener_vz};
		Ngs2GeomSourceParam source;
		Ngs2GeomResetSourceParam(&source);
		source.position       = {0.0f, 0.0f, 10.0f};
		source.velocity       = {0.0f, 0.0f, source_vz};
		source.doppler_factor = doppler_factor;
		Ngs2GeomAttribute attrib;
		Check(Ngs2GeomApply(&moving, &source, &attrib, flags) == OK, "geom apply failed");
		return attrib.pitch_ratio;
	};
	Check(pitch(-5.0f, 0.0f) > 1.0f, "approaching source should raise pitch");
	Check(pitch(5.0f, 0.0f) < 1.0f, "receding source should lower pitch");
	Check(pitch(0.0f, 5.0f) > 1.0f, "approaching listener should raise pitch");
	Check(pitch(0.0f, -5.0f) < 1.0f, "receding listener should lower pitch");
	Check(pitch(-5.0f, 5.0f, 0) == 1.0f, "disabled Doppler changed pitch");
	Check(pitch(-1000.0f, 0.0f) == 4.0f, "Doppler exceeded the pitch ratio limit");
	Check(std::abs(pitch(-0.5f, 0.0f, 2, work.sound_speed) - 2.0f) < 1e-6f,
	      "a large Doppler factor incorrectly capped subsonic velocity");
}

void TestReverbTail() {
	Ngs2ReverbState reverb;
	reverb.params = {0.6f, 0.4f, -1000, -602, -302, 2.91f, 1.3f, 0.015f, 0.022f};
	reverb.Prepare(2, 48000);
	const uint32_t     grain = 256;
	std::vector<float> block(2 * grain, 0.0f);
	Check(!reverb.Process(block, grain, false), "idle reverb produced output");

	block[0]     = 1.0f;
	block[grain] = 1.0f;
	Check(reverb.Process(block, grain, true), "reverb dropped its input");
	Check(std::abs(block[0] - 0.4f) < 1e-6f, "reverb changed the dry level");

	float early = 0.0f, late = 0.0f;
	for (int g = 1; g < 1400; ++g) {
		std::ranges::fill(block, 0.0f);
		const bool out  = reverb.Process(block, grain, false);
		float      peak = 0.0f;
		for (float v: block) {
			Check(std::isfinite(v) && std::abs(v) < 1.0f, "reverb tail is unstable");
			peak = std::max(peak, std::abs(v));
		}
		if (g == 20) {
			early = peak;
		}
		if (g == 400) {
			late = peak;
		}
		if (!out) {
			Check(g > 600, "reverb tail ended too early");
			Check(late > 0.0f && late < early, "reverb tail did not decay");
			return;
		}
	}
	Check(false, "reverb tail never ended");
}

void TestCustomMasteringChannelMixer() {
	RenderSystem render(6);
	auto&        system = render.Internal();
	Ngs2RackOptionUnion sampler_option {};
	Ngs2FillDefaultRackOption(0x1000, &sampler_option);
	sampler_option.common.max_voices = 1;
	sampler_option.common.max_ports = 1;
	Ngs2CustomMasteringRackOption master_option {};
	auto& custom = master_option.custom_rack_option;
	custom.rack_option.size = sizeof(master_option);
	custom.rack_option.max_voices = 1;
	custom.rack_option.max_voice_channels = 6;
	custom.num_buffers = 1;
	custom.num_modules = 2;
	custom.module[0].module_id = 0x17;
	// The voice writes its render buffer through the Output module.
	custom.module[1].module_id = 0x1a;
	RenderRack sampler(system, 0x1000, sampler_option.common);
	RenderRack master(system, 0x4003, custom.rack_option);
	auto& source = sampler.Voice();
	auto& output = master.Voice();
	output.channels = 6;
	output.SetEvent(1);
	struct {
		Ngs2VoiceParamHeader header {5484, 0, 0x40001700};
		float levels[37][37] {};
	} matrix;
	constexpr float center = 0.70710677f;
	matrix.levels[0][0] = matrix.levels[1][1] = 1.0f;
	matrix.levels[0][2] = matrix.levels[1][2] = center;
	matrix.levels[0][4] = matrix.levels[1][5] = center;
	int16_t impulses[6][6] {};
	for (uint32_t c = 0; c < 6; ++c) impulses[c][c] = 8192;
	for (unsigned pass = 0; pass < 2; ++pass) {
		if (pass == 1) {
			std::memset(matrix.levels, 0, sizeof(matrix.levels));
			matrix.levels[0][1] = 64.0f;
			matrix.levels[1][0] = -64.0f;
		}
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&output), &matrix.header) == OK,
		      "custom channel mixer control failed");
		source.SetupSampler({0x12, 6, 48000});
		source.blocks.push_back({reinterpret_cast<const uint8_t*>(impulses),
		                         {0, sizeof(impulses), 0, 0, 6}});
		source.ports[0].dest = &output;
		source.SetEvent(1);
		RenderLag(source);
		std::array<float, 14> pcm;
		pcm.fill(99.0f);
		Ngs2RenderBufferInfo buffer {pcm.data() + 1, 12 * sizeof(float), 0x18, 2};
		Check(Ngs2SystemRender(reinterpret_cast<uintptr_t>(&system), &buffer, 1) == OK,
		      "custom mastering rejected stereo output");
		const std::array<float, 12> expected = pass == 0
		    ? std::array<float, 12> {0.25f, 0, 0, 0.25f, center / 4, center / 4,
		                             0, 0, center / 4, 0, 0, center / 4}
		    : std::array<float, 12> {0, -8, 8, 0};
		Check(pcm.front() == 99 && pcm.back() == 99 &&
		          std::equal(expected.begin(), expected.end(), pcm.begin() + 1),
		      "custom mixer lost channel routing, in-place input, clamping or output bounds");
	}
}

// A custom mastering voice writes only through an Output module, from that module's buffer, also
// without input.
void TestCustomMasteringOutputModule() {
	RenderSystem render(4);
	auto&        system         = render.Internal();
	auto         sampler_option = SingleVoiceRackOption(0x1000);
	sampler_option.common.max_ports = 2;
	Ngs2CustomMasteringRackOption option {};
	auto&                         custom  = option.custom_rack_option;
	custom.rack_option.size               = sizeof(option);
	custom.rack_option.max_voices         = 1;
	custom.rack_option.max_voice_channels = 1;
	custom.num_buffers                    = 2;
	custom.num_modules                    = 1;
	custom.module[0]                      = {nullptr, 0x1a, 1, 0, 1};
	RenderRack with_output(system, 0x4003, custom.rack_option);
	custom.module[0] = {nullptr, 0x17, 0, 0, 0};
	RenderRack without_output(system, 0x4003, custom.rack_option);
	RenderRack sampler(system, 0x1000, sampler_option.common);
	auto&      writer = with_output.Voice();
	auto&      mixer  = without_output.Voice();
	auto&      source = sampler.Voice();
	for (auto* voice: {&writer, &mixer}) {
		voice->channels = 1;
		voice->SetEvent(1);
	}
	mixer.output_id         = 1;
	const int16_t frames[4] = {8192, 8192, 8192, 8192};
	source.SetupSampler({0x12, 1, 48000});
	source.blocks.push_back(
	    {reinterpret_cast<const uint8_t*>(frames), {0, sizeof(frames), 0, 0, 4}});
	// The writer takes the source into buffer 1, the one its Output module writes.
	source.ports[0] = {&writer, 1, 1.0f, -1};
	source.ports[1] = {&mixer, 0, 1.0f, -1};
	source.SetEvent(1);
	RenderLag(source);
	std::array<float, 4> written, mixed;
	std::memset(written.data(), 0x7f, sizeof(written));
	std::memset(mixed.data(), 0x7f, sizeof(mixed));
	const Ngs2RenderBufferInfo buffers[2] = {{written.data(), sizeof(written), 0x18, 1},
	                                         {mixed.data(), sizeof(mixed), 0x18, 1}};
	Check(Ngs2SystemRender(render.handle, buffers, 2) == OK &&
	          std::ranges::all_of(written, [](float sample) { return sample == 0.25f; }) &&
	          std::ranges::all_of(mixed, [](float sample) { return sample == 0.0f; }),
	      "a custom mastering voice did not write its Output module's buffer, or one without an "
	      "Output module wrote");
	// The source has ended; the writer overwrites one grain of the int16 buffer with silence.
	std::array<int16_t, 12> pcm16;
	pcm16.fill(0x7f7f);
	const Ngs2RenderBufferInfo output {pcm16.data(), sizeof(pcm16), 0x12, 1};
	Check(Ngs2SystemRender(render.handle, &output, 1) == OK &&
	          std::all_of(pcm16.begin(), pcm16.begin() + 4, [](int16_t s) { return s == 0; }) &&
	          std::all_of(pcm16.begin() + 4, pcm16.end(), [](int16_t s) { return s == 0x7f7f; }),
	      "a silent custom mastering voice with an Output module did not write its grain");
}

void TestCustomVoiceStateCapacity() {
	for (auto type: {Ngs2RackType::CustomSampler, Ngs2RackType::CustomMastering}) {
		Fixture f(48000, 1, Ngs2RackType::CustomSampler);
		f.rack.type = type;
		f.rack.option.custom_sampler.custom_rack_option.state_size = 212;
		Ngs2PublishVoiceState(f.voice);
		f.voice.decoded_samples = 37;
		f.voice.decoded_bytes = 128;
		alignas(Ngs2CustomSamplerVoiceState) std::array<uint8_t, 384> storage;
		auto* state = reinterpret_cast<Ngs2VoiceState*>(storage.data() + 8);
		const auto   handle    = reinterpret_cast<uintptr_t>(&f.voice);
		const auto*  sampler   = reinterpret_cast<const Ngs2CustomSamplerVoiceState*>(state);
		const size_t base_size = type == Ngs2RackType::CustomSampler
		                             ? sizeof(Ngs2CustomSamplerVoiceState)
		                             : sizeof(Ngs2CustomMasteringVoiceState);
		for (size_t capacity: {212u, 368u}) {
			storage.fill(0xa5);
			Check(Ngs2VoiceGetState(handle, state, capacity) == OK && state->state_flags == 3 &&
			          state->error_code == 0 &&
			          AllBytes(storage.begin(), storage.begin() + 8, 0xa5) &&
			          AllBytes(storage.begin() + 220, storage.end(), 0xa5),
			      "oversized custom state buffer was rejected or written past its configured size");
			Check(type == Ngs2RackType::CustomMastering ||
			          (sampler->num_decoded_samples == 37 && sampler->decoded_data_size == 128),
			      "custom sampler state omitted playback progress");
			Check(AllBytes(storage.begin() + 8 + base_size, storage.begin() + 220, 0),
			      "configured custom state extension was not initialized");
		}
		// A buffer smaller than the configured size gets the header, and the fixed part when it
		// fits; a custom mastering voice's fixed part is zero after the header.
		for (size_t capacity: {base_size - 1, size_t {211}}) {
			storage.fill(0xa5);
			const size_t written = capacity < base_size ? 8 : base_size;
			Check(Ngs2VoiceGetState(handle, state, capacity) == static_cast<int32_t>(0x804a8011u) &&
			          state->state_flags == 3 && state->error_code == 0 &&
			          AllBytes(storage.begin(), storage.begin() + 8, 0xa5) &&
			          AllBytes(storage.begin() + 8 + written, storage.end(), 0xa5),
			      "undersized custom state buffer was accepted or written past its fixed part");
		}
		Check(type == Ngs2RackType::CustomSampler
		          ? sampler->num_decoded_samples == 37 && sampler->decoded_data_size == 128
				  : AllBytes(storage.begin() + 16, storage.begin() + 24, 0),
		      "undersized custom state buffer did not get its fixed part");
	}
}

void TestPitchLoopAndSkip() {
	Fixture       f(24000);
	const int16_t pcm[] = {-30000, 8192, 16384};
	f.Queue(pcm, 2, 0, 2, 1);
	f.Pitch(2.0f);
	f.Render(10);
	// The skip prefix plays on every pass.
	const float expected[] = {
	    0, 0, 0, -30000 / 32768.0f, 0.25f, 0.5f, -30000 / 32768.0f, 0.25f, 0.5f, 0};
	for (size_t i = 0; i < 10; ++i) {
		Check(std::abs(f.voice.samples[i] - expected[i]) < 0.00001f,
		      "pitch, repeat count, or skipped samples incorrect");
	}
}

void TestPitchClamps() {
	// The pitch is the float ratio of the rates times the pitch ratio clamped to [0, 4], truncated
	// to 1/16384 and saturated below 4.0; NaN and negative ratios give 0, which holds the source
	// and never ends. A grain of 4 outputs moves the phase by 4 pitch steps and reads their whole
	// samples.
	struct Case {
		uint32_t rate;
		float    ratio;
		uint32_t pitch;
	};
	constexpr float infinity = std::numeric_limits<float>::infinity();
	for (const auto [rate, ratio, pitch]:
	     {Case {48000, 5.0f, 0xffff}, Case {48000, infinity, 0xffff}, Case {48000, 4.0f, 0xffff},
	      Case {24000, 6.0f, 0x8000}, Case {48000, 3.9999f, 0xfffe}, Case {44100, 1.0f, 0x3acc},
	      Case {32000, 3.194f, 34887}, Case {48000, std::numeric_limits<float>::quiet_NaN(), 0},
	      Case {48000, -1.0f, 0}}) {
		Fixture              f(rate);
		std::vector<int16_t> pcm(64, 8192);
		f.Queue(pcm.data(), 64, 0);
		f.Pitch(ratio);
		for (uint32_t grain = 1; grain <= 3; ++grain) {
			f.Render(4);
			Check(f.voice.resample_phase == ((grain * 4 * pitch) & 0x3fffu) &&
			          f.voice.frame_cursor == (grain * 4 * pitch) >> 14u &&
			          f.voice.state == Ngs2VoicePlayState::Playing,
			      "the pitch was not truncated, saturated or zeroed as a float ratio");
		}
	}
}

void TestStarvationAndPause() {
	Fixture       f(48000);
	const int16_t pcm[] = {16384, 8192};
	f.Queue(pcm, 2, 1);
	f.Render(6);
	Check(f.voice.state == Ngs2VoicePlayState::Playing, "stream starvation stopped voice");
	Check(f.voice.samples[3] == 0.5f && f.voice.samples[4] == 0.25f && f.voice.samples[5] == 0.0f,
	      "starved output was not silent");
	f.Queue(pcm, 2, 0);
	f.voice.SetEvent(16);
	f.Render(2);
	Check(!f.voice.has_samples && f.voice.blocks.front().data_cursor == 0,
	      "paused voice consumed data");
	// The starvation kept no history, so the refill plays from its second sample.
	f.voice.SetEvent(32);
	f.Render(2);
	Check(f.voice.samples[0] == 0.25f && f.voice.samples[1] == 0.0f,
	      "stream failed to resume after starvation/pause");
}

void TestPcmByteUnitStreaming() {
	Fixture                 f(48000);
	const int16_t           pcm[] = {0, 4096, 8192, 12288, 16384, 20480, 24576, 28672};
	const Ngs2WaveformBlock first {0, 4, 0, 1, 5, 0, 0}, rest {4, 12, 0, 0, 99, 0, 0};
	Check(f.QueueBlocks(pcm, &first, 1, 1) == OK && f.QueueBlocks(pcm, &rest, 1, 0x12) == OK &&
	          f.voice.WaveformData() == reinterpret_cast<const uint8_t*>(pcm),
	      "byte-unit stream was rejected or its read address passed the skip prefix");
	f.Render(11);
	Check(f.voice.samples ==
	              std::vector<float> {0, 0, 0, 0, 0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0, 0} &&
	          f.voice.blocks.empty() && f.voice.decoded_samples == 5,
	      "byte-unit stream did not play exactly its duration across data-only blocks");
}

void TestPcmSkipAcrossBlocks() {
	// The skip prefix plays on into a block of data alone added without the data-only flag, and
	// does not count as decoded.
	Fixture                 f(48000);
	const int16_t           pcm[] = {1, 2, 3, 8192, 16384};
	const Ngs2WaveformBlock first {0, 4, 0, 3, 2, 0, 0}, rest {4, 6, 0, 0, 0, 0, 0};
	Check(f.QueueBlocks(pcm, &first, 1, 1) == OK && f.QueueBlocks(pcm, &rest, 1, 0x10) == OK &&
	          f.voice.blocks.size() == 2,
	      "a data-only block without the flag was rejected or joined across NOJOINT");
	f.Render(9);
	Check(f.voice.samples == std::vector<float> {0, 0, 0, 1 / 32768.0f, 2 / 32768.0f, 3 / 32768.0f,
	                                             0.25f, 0.5f, 0} &&
	          f.voice.decoded_samples == 2 && f.voice.decoded_bytes == sizeof(pcm) &&
	          f.voice.blocks.empty(),
	      "skip spanning blocks did not play or miscounted decoded data");
}

void TestPcmSkipPlaysAndDataOnlyBlocks() {
	const int16_t pcm[] = {4096, 8192, 12288, 16384, 20480, 24576, 28672, -4096};
	// A block of skip samples alone plays them.
	Fixture                 skip(48000);
	const Ngs2WaveformBlock skip_only {0, 6, 0, 3, 0, 0, 0};
	Check(skip.QueueBlocks(pcm, &skip_only, 1, 0) == OK, "a skip-only block was rejected");
	skip.Render(7);
	Check(skip.voice.samples == std::vector<float> {0, 0, 0, 0.125f, 0.25f, 0.375f, 0},
	      "a skip-only block did not play its skip samples");
	// Only a contiguous data-only block of the same user data that does not repeat joins.
	Fixture join(48000);
	join.SetCapacity(8);
	const Ngs2WaveformBlock pieces[] = {{0, 2, 0, 0, 4, 0, 7},
	                                    {2, 2, 0, 0, 0, 0, 7},
	                                    {4, 2, 0, 0, 1, 0, 7},
	                                    {6, 2, 0, 0, 0, 0, 8},
	                                    {8, 0, 1, 0, 0, 0, 8}};
	Check(join.QueueBlocks(pcm, pieces, 5, 1) == OK && join.voice.blocks.size() == 4 &&
	          join.voice.blocks.front().info.data_size == 4,
	      "data-only blocks did not join by samples, user data and repeats");
	// A data-only block after a finished extent is dropped.
	Fixture drop(48000);
	// One sample per grain keeps the playing block at the front until its last sample.
	drop.system.option.num_grain_samples = 1;
	const Ngs2WaveformBlock ended[] = {
	    {0, 4, 0, 0, 1, 0, 0}, {6, 2, 0, 0, 0, 0, 0}, {4, 2, 0, 0, 1, 0, 0}};
	Check(drop.QueueBlocks(pcm, ended, 3, 1) == OK, "blocks after an extent were rejected");
	drop.Render(6);
	Check(drop.voice.samples == std::vector<float> {0, 0, 0, 0.125f, 0.375f, 0} &&
	          drop.voice.decoded_samples == 2,
	      "a data-only block after its extent played");
	// A canceled block of skip samples behind the playing block plays nothing.
	const Ngs2WaveformBlock queued[] = {{0, 16, 0, 0, 8, 0, 0}, {0, 4, 0, 2, 0, 0, 0}};
	Check(drop.QueueBlocks(pcm, queued, 2, 1) == OK, "blocks before a cancel were rejected");
	drop.Render(1);
	Check(drop.QueueBlocks(pcm, ended + 2, 1, 8) == OK, "a canceling addition was rejected");
	// The starved voice kept no history, so its refill played from the second sample.
	drop.Render(9);
	Check(drop.voice.samples ==
	          std::vector<float> {0.375f, 0.5f, 0.625f, 0.75f, 0.875f, -0.125f, 0.375f, 0, 0},
	      "a canceled block played its skip");
}

void TestPcmBlocksEndWithTheirData() {
	// The Last Oricru queues blocks holding fewer frames than they declare, even none.
	Fixture                 f(48000, 2);
	const int16_t           pcm[] = {4096, -4096, 8192, -8192, 12288, -12288};
	const Ngs2WaveformBlock blocks[] = {
	    {0, 0, 0, 0, 16385, 0, 0}, {0, 8, 0, 0, 4, 0, 0}, {8, 4, 0, 0, 3, 0, 0}};
	Check(f.QueueBlocks(pcm, blocks, 3, 0) == OK, "partially filled blocks were rejected");
	f.Render(6);
	Check(f.voice.samples == std::vector<float> {0, 0, 0, 0.125f, 0.25f, 0.375f, 0, 0, 0, -0.125f,
	                                             -0.25f, -0.375f} &&
	          f.voice.blocks.empty() && f.voice.decoded_samples == 3,
	      "partially filled blocks did not play their data back to back");
}

std::vector<uint8_t> HexBytes(std::string_view hex) {
	auto                 nibble = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
	std::vector<uint8_t> bytes;
	for (size_t i = 0; i + 1 < hex.size(); i += 2) {
		bytes.push_back(static_cast<uint8_t>(nibble(hex[i]) << 4 | nibble(hex[i + 1])));
	}
	return bytes;
}

// Every PCM type plays two interleaved stereo frames of its sample size as they convert.
void TestPcmWaveformTypes() {
	struct Frames {
		uint32_t                type;
		const char*             bytes;
		std::array<uint32_t, 4> bits;
	};
	const Frames frames[] = {
	    {0x10, "7f80ff01", {0x3f7e0000, 0xbf800000, 0xbc000000, 0x3c000000}},
	    {0x11, "ff000180", {0x3f7e0000, 0xbf800000, 0xbf7e0000, 0x00000000}},
	    {0x12, "ff7f0080ffff0100", {0x3f7ffe00, 0xbf800000, 0xb8000000, 0x38000000}},
	    {0x13, "7fff8000ffff0001", {0x3f7ffe00, 0xbf800000, 0xb8000000, 0x38000000}},
	    {0x14, "ffff7f000080ffffff010000", {0x3f7ffffe, 0xbf800000, 0xb4000000, 0x34000000}},
	    {0x15, "7fffff800000ffffff000001", {0x3f7ffffe, 0xbf800000, 0xb4000000, 0x34000000}},
	    {0x16,
		 "ffffff7f00000080bfffff7f03000001",
		 {0x3f800000, 0xbf800000, 0x3f7fffff, 0x3c000002}},
	    {0x17,
		 "7fffffff800000007fffffbf01000003",
		 {0x3f800000, 0xbf800000, 0x3f7fffff, 0x3c000002}},
	    {0x18,
		 "0000c03f0100807f000000800000c0ff",
		 {0x3fc00000, 0x7f800001, 0x80000000, 0xffc00000}},
	    {0x19,
		 "3fc000007f800001800000007fc00000",
		 {0x3fc00000, 0x7f800001, 0x80000000, 0x7fc00000}},
	    {0x1a,
		 "0100000000009036000000f0ffffef47000000200000f47f0000000000000080",
		 {0x00000001, 0x7f800000, 0x7fe00001, 0x80000000}},
	    {0x1b,
		 "3690000000000001c7effffff00000007ff40000200000008000000000000000",
		 {0x00000001, 0xff800000, 0x7fe00001, 0x80000000}}};
	for (const auto& [type, hex, bits]: frames) {
		Fixture                 f(48000, 2, Ngs2RackType::Sampler, type);
		const auto              data = HexBytes(hex);
		const Ngs2WaveformBlock block {0, data.size(), 0, 0, 2, 0, 0};
		Check(f.QueueBlocks(data.data(), &block, 1, 0) == OK && Ngs2DecodeFrame(f.voice) &&
		          f.voice.frame_samples == 2 && f.voice.blocks.empty() &&
		          f.voice.decoded_bytes == data.size(),
		      "a PCM type did not play two stereo frames of its sample size");
		for (size_t i = 0; i < bits.size(); ++i) {
			Check(std::bit_cast<uint32_t>(f.voice.decoded_frame[i]) == bits[i],
			      "a PCM type decoded its frames to the wrong floats");
		}
	}
	// 8-channel doubles take 64 bytes a frame: offset and size wrap at 2^32.
	const Ngs2WaveformFormat wide {0x1a, 8, 48000};
	Ngs2WaveformBlock        block {};
	Check(Ngs2CalcWaveformBlock(&wide, (1u << 26u) + 1, (1u << 26u) + 2, &block) == OK &&
	          block.data_offset == 64 && block.data_size == 128,
	      "PCM block offsets and sizes did not wrap at 32 bits");
	for (const uint32_t type: {0x0fu, 0x20u}) {
		const Ngs2WaveformFormat other {type, 2, 48000};
		Check(Ngs2CalcWaveformBlock(&other, 0, 1, &block) == NGS2_ERROR_UNKNOWN_WAVEFORM_FORMAT,
		      "a block was calculated for a type that is not PCM");
	}
}

// RIFF ATRAC9 headers up to the data chunk body, which no parse reads: 6 channels with a 60-byte
// smpl chunk before data, and 2 and 4 channels in 768-byte superframes with data right after fact.
constexpr std::string_view SIX_CHANNEL_ATRAC9 =
    "524946464019880057415645666d742034000000feff060080bb00007c92000020030000220000040f060000"
    "d242e147ba368d4d88fc61654f8c836c01000000fe7618f000000000666163740c0000009531ae0000010000"
    "00010000736d706c3c0000000000000000000000000000003c00000000000000000000000000000001000000"
    "1800000000000000000000005440040028b28f00000000000000000064617461a0188800";
constexpr std::string_view STEREO_ATRAC9 =
    "524946465c0e220057415645666d742034000000feff020080bb0000a08c0000000300002200000403000000"
    "d242e147ba368d4d88fc61654f8c836c01000000fe7417f000000000666163740c00000080662d0000010000"
    "0001000064617461000e2200";
constexpr std::string_view FOUR_CHANNEL_ATRAC9 =
    "524946465cf55e0057415645666d742034000000feff040080bb0000a08c0000000300002200000433000000"
    "d242e147ba368d4d88fc61654f8c836c01000000fe7a17f000000000666163740c000000b79a7e0000010000"
    "000100006461746100f55e00";

// The 6-channel header with an unknown chunk in place of smpl, which the walk skips.
std::vector<uint8_t> SixChannelAtrac9() {
	auto bytes = HexBytes(SIX_CHANNEL_ATRAC9);
	std::memcpy(bytes.data() + 92, "junk", 4);
	return bytes;
}

// Parses the first `size` bytes into an info whose bytes all start as 0xab.
int32_t ParseWaveform(const std::vector<uint8_t>& bytes, size_t size, Ngs2WaveformInfo& info) {
	std::memset(&info, 0xab, sizeof(info));
	return Ngs2ParseWaveformData(bytes.data(), size, &info);
}

// Whether every byte of the info from `from` on is still 0xab.
bool Untouched(const Ngs2WaveformInfo& info, size_t from) {
	const auto* bytes = reinterpret_cast<const uint8_t*>(&info);
	return std::all_of(bytes + from, bytes + sizeof(info), [](uint8_t b) { return b == 0xab; });
}

// The format and geometry come from fmt, the sample count from fact[0] and the data extent from
// the data chunk; one block holds every sample behind the one-frame delay, and the blocks after
// it are not written.
void TestParseAtrac9Headers() {
	struct Header {
		std::vector<uint8_t> bytes;
		Ngs2WaveformFormat   format;
		uint32_t             data_offset, data_size, num_samples, unit_size;
	};
	const Header headers[] = {
	    {SixChannelAtrac9(), {0x40, 6, 48000, 0xfe7618f0}, 168, 8919200, 11415957, 200},
	    {HexBytes(STEREO_ATRAC9), {0x40, 2, 48000, 0xfe7417f0}, 100, 2231808, 2975360, 192},
	    {HexBytes(FOUR_CHANNEL_ATRAC9), {0x40, 4, 48000, 0xfe7a17f0}, 100, 6223104, 8297143, 192},
	};
	for (const auto& [bytes, format, data_offset, data_size, num_samples, unit_size]: headers) {
		Ngs2WaveformInfo info;
		const auto&      block = info.blocks[0];
		Check(ParseWaveform(bytes, bytes.size(), info) == OK &&
		          std::memcmp(&info.format, &format, sizeof(format)) == 0 &&
		          info.data_offset == data_offset && info.data_size == data_size &&
		          info.loop_begin_position == 0 && info.loop_end_position == 0 &&
		          info.num_samples == num_samples && info.audio_unit_size == unit_size &&
		          info.num_audio_unit_samples == 256 && info.num_audio_unit_per_frame == 4 &&
		          info.audio_frame_size == unit_size * 4 && info.num_audio_frame_samples == 1024 &&
		          info.num_delay_samples == 256 && info.num_blocks == 1,
		      "an ATRAC9 header parsed to the wrong waveform info");
		Check(block.data_offset == data_offset && block.data_size == data_size &&
		          block.num_repeats == 0 && block.num_skip_samples == 256 &&
		          block.num_samples == num_samples && block.reserved == 0 && block.user_data == 0 &&
		          Untouched(info, offsetof(Ngs2WaveformInfo, blocks) + sizeof(Ngs2WaveformBlock)),
		      "an ATRAC9 header parsed to the wrong block");
	}
}

// Each chunk is the first of its id, found by a walk from offset 12. A missing chunk or a read past
// the data fails with 0x804A8430, a format other than ATRAC9 with 0x804A8432, and a failed parse
// clears only the waveform type and channel count.
void TestParseWaveformErrors() {
	constexpr int32_t DATA    = NGS2_ERROR_INVALID_WAVEFORM_DATA;
	constexpr int32_t UNKNOWN = NGS2_ERROR_UNKNOWN_WAVEFORM_FORMAT;
	struct Case {
		std::vector<std::pair<uint32_t, uint32_t>> words; // little-endian words at byte offsets
		int32_t                                    result;
		size_t                                     size        = 168; // bytes parsed
		uint32_t                                   num_samples = 11415957;
		uint32_t                                   data_size   = 8919200;
		uint32_t                                   delay       = 256;
		size_t                                     block_size  = 8919200;
	};
	const Case cases[] = {
	    // Every read lies inside the data; the data chunk body is never read.
	    {{}, DATA, 3},
	    {{}, DATA, 11},
	    {{}, DATA, 167},
	    // The magic is RIFF; the form type is not checked.
	    {{{0, 0x58464952}}, DATA},
	    {{{8, 0x58585858}}, OK},
	    // A list size below 4 bounds nothing, one of 4 to 16 fails before the format is checked,
	    // and the list size minus 4 must lie past each next chunk header.
	    {{{4, 0}}, OK},
	    {{{4, 16}, {20, 0x00060002}}, DATA},
	    {{{4, 17}, {20, 0x00060002}}, UNKNOWN},
	    {{{4, 164}}, DATA},
	    {{{4, 165}}, OK},
	    {{{12, 0x20746d78}}, DATA},
	    {{{72, 0x74636178}}, DATA},
	    {{{160, 0x61746178}}, DATA},
	    // Odd sizes are padded and the first match wins, also with size 0. A zero-size chunk before
	    // the match fails the walk, also with a data header right behind it, as does a walk past
	    // 4 GiB.
	    {{{76, 11}}, OK},
	    {{{96, 59}}, OK},
	    {{{92, 0x74636166}}, OK},
	    {{{164, 0}}, OK, 168, 11415957, 0},
	    {{{96, 0}, {100, 0x61746164}}, DATA},
	    {{{96, 0xfffffff8}}, DATA},
	    // An extensible format of 40 bytes or more with a subformat other than PCM is ATRAC9 at
	    // 52 bytes or with the ATRAC9 subformat.
	    {{{20, 0x00060002}}, UNKNOWN},
	    {{{16, 39}}, UNKNOWN},
	    {{{16, 40}, {44, 0}}, UNKNOWN},
	    {{{44, 0x12345678}}, OK},
	    {{{44, 0x00000001}, {48, 0x00100000}, {52, 0xaa000080}, {56, 0x719b3800}}, UNKNOWN},
	    // The geometry follows the config: 12 streams of 64-byte frames, 128-sample frames at
	    // 24 kHz, and no superframe samples, which fails.
	    {{{64, 0xfec07230}}, OK, 168, 11415957, 8919200, 256, 34249728},
	    {{{64, 0xf01846fe}}, OK, 168, 11415957, 8919200, 128, 17838400},
	    {{{64, 0xf01866fe}}, UNKNOWN},
	    {{{64, 0xf0187600}}, UNKNOWN},
	    // The sample count is fact[0]; the delay and the skip are one frame whatever fact holds.
	    {{{80, 1000}, {84, 1000}, {88, 7}}, OK, 168, 1000, 8919200, 256, 1600},
	};
	const auto six = SixChannelAtrac9();
	for (const auto& [words, result, size, num_samples, data_size, delay, block_size]: cases) {
		auto bytes = six;
		for (const auto& [offset, word]: words) {
			std::memcpy(bytes.data() + offset, &word, sizeof(word));
		}
		Ngs2WaveformInfo info;
		const auto       code = ParseWaveform(bytes, size, info);
		if (result != OK) {
			Check(code == result && info.format.waveform_type == 0 &&
			          info.format.num_channels == 0 && Untouched(info, 8),
			      "a malformed header did not fail");
			continue;
		}
		const auto& block = info.blocks[0];
		Check(code == OK && info.num_samples == num_samples && info.data_size == data_size &&
		          info.num_delay_samples == delay && block.data_offset == 168 &&
		          block.data_size == block_size && block.num_skip_samples == delay &&
		          block.num_samples == num_samples,
		      "a header variant parsed to the wrong waveform info");
	}
	Ngs2WaveformInfo info;
	std::memset(&info, 0xab, sizeof(info));
	Check(Ngs2ParseWaveformData(six.data(), six.size(), nullptr) ==
	              NGS2_ERROR_INVALID_OUT_ADDRESS &&
	          Ngs2ParseWaveformData(nullptr, six.size(), &info) == DATA &&
	          info.format.waveform_type == 0 && info.format.num_channels == 0 && Untouched(info, 8),
	      "a parse without info or data did not fail");
}

// A 24-bit stereo frame that straddles its block's end is gathered from the following data-only
// blocks, waits for them while they are missing and silences the voice if one has samples.
void TestPcmFrameGather() {
	// Frames 0-3: (+max, -1), (-1 lsb, +1 lsb), (0x123456, +max), (-1, +1 lsb).
	const auto                 pcm  = HexBytes("ffff7f000080ffffff010000563412ffff7f000080010000");
	auto                       bits = [](uint32_t value) { return std::bit_cast<float>(value); };
	const std::array<float, 8> expected = {bits(0x3f7ffffe), bits(0xb4000000), bits(0x3e11a2b0),
	                                       bits(0xbf800000), bits(0xbf800000), bits(0x34000000),
	                                       bits(0x3f7ffffe), bits(0x34000000)};
	// The blocks lie apart, so they do not join: 14 bytes of the first two frames and two bytes
	// of frame 2, one byte, then the rest of frame 2 and frame 3. One repeat plays once, so the
	// extent continues past the first block.
	std::array<uint8_t, 44> data {};
	std::copy_n(pcm.begin(), 14, data.begin());
	data[20] = pcm[14];
	std::copy_n(pcm.begin() + 15, 9, data.begin() + 24);
	const Ngs2WaveformBlock split[] = {
	    {0, 14, 1, 0, 4, 0, 0}, {20, 1, 0, 0, 0, 0, 0}, {24, 9, 0, 0, 0, 0, 0}};
	Fixture gather(48000, 2, Ngs2RackType::Sampler, 0x14);
	Check(gather.QueueBlocks(data.data(), split, 3, 0) == OK, "split blocks were rejected");
	gather.Render(7);
	Check(gather.voice.samples == std::vector<float> {0, 0, 0, expected[0], expected[1], expected[2],
	                                                  expected[3], 0, 0, 0, expected[4],
	                                                  expected[5], expected[6], expected[7]} &&
	          gather.voice.blocks.empty() &&
	          gather.voice.decoded_samples == 4 && gather.voice.decoded_bytes == 24,
	      "a frame across data-only blocks was not gathered or the next frame lost its place");

	// A block without bytes for the frame is passed over, even with samples, and then starts
	// their extent. Bytes 20-23 of `tail` hold the rest of frame 2, bytes 32-43 the frames
	// (0.5, 0.25) and (0.125, 0.0625).
	std::array<uint8_t, 44> tail = data;
	std::copy_n(pcm.begin() + 14, 4, tail.begin() + 20);
	std::ranges::copy(HexBytes("000040000020000010000008"), tail.begin() + 32);
	const Ngs2WaveformBlock after {20, 4, 0, 0, 0, 0, 0};
	const Ngs2WaveformBlock passed[] = {
	    {0, 14, 0, 0, 3, 0, 0}, {16, 0, 0, 0, 5, 0, 0}, after, {32, 12, 0, 0, 0, 0, 0}};
	Fixture pass(48000, 2, Ngs2RackType::Sampler, 0x14);
	Check(pass.QueueBlocks(tail.data(), passed, 4, 0) == OK,
	      "blocks around an empty block were rejected");
	pass.Render(10);
	Check(pass.voice.samples == std::vector<float> {0, 0, 0, expected[0], expected[1], expected[2],
	                                                0.5f, 0.125f, 0, 0, 0, 0, 0, expected[4],
	                                                expected[5], expected[6], 0.25f, 0.0625f, 0, 0},
	      "an empty block with samples stopped the gather or did not start their extent");

	// A data-only block that the extent ends in is dropped, whatever its repeats.
	Fixture                 drop(48000, 2, Ngs2RackType::Sampler, 0x14);
	const Ngs2WaveformBlock looped[] = {{0, 14, 0, 0, 3, 0, 0}, {20, 4, 2, 0, 0, 0, 0}};
	Check(drop.QueueBlocks(tail.data(), looped, 2, 0) == OK, "a repeating block was rejected");
	drop.Render(7);
	Check(drop.voice.samples == std::vector<float> {0, 0, 0, expected[0], expected[1], expected[2],
	                                                0, 0, 0, 0, expected[4], expected[5],
	                                                expected[6], 0} &&
	          drop.voice.decoded_bytes == 18,
	      "a data-only block after the extent's end played its repeats");

	// Until the rest of frame 2 is queued the voice starves on its history; then it plays it.
	Fixture wait(48000, 2, Ngs2RackType::Sampler, 0x14);
	Check(wait.QueueBlocks(data.data(), split, 1, 1) == OK, "the first block was rejected");
	wait.Render(3);
	wait.Render(1);
	Check(wait.voice.samples == std::vector<float> {expected[0], expected[4]} &&
	          wait.voice.state == Ngs2VoicePlayState::Playing && wait.voice.blocks.size() == 1,
	      "the frames before a straddling frame did not play while it waited");
	Check(wait.QueueBlocks(tail.data(), &after, 1, 0) == OK, "the frame's rest was rejected");
	wait.Render(3);
	Check(wait.voice.samples ==
	          std::vector<float> {expected[1], expected[2], 0, expected[5], expected[6], 0},
	      "the frame completed by a later block did not play");

	// A block with samples cannot complete the frame: the grain is silent, frames 0 and 1
	// included, and the cursor stays, so later grains are too. No error is reported.
	Fixture                 broken(48000, 2, Ngs2RackType::Sampler, 0x14);
	const Ngs2WaveformBlock extent[] = {{0, 14, 0, 0, 4, 0, 0}, {20, 6, 0, 0, 1, 0, 0}};
	Check(broken.QueueBlocks(tail.data(), extent, 2, 1) == OK, "blocks were rejected");
	for (uint32_t grain = 0; grain < 2; ++grain) {
		broken.Render(4);
		Check(std::ranges::all_of(broken.voice.samples, [](float s) { return s == 0.0f; }) &&
		          !broken.voice.has_samples && broken.voice.blocks.size() == 2 &&
		          broken.voice.blocks.front().data_cursor == 12 &&
		          broken.voice.state == Ngs2VoicePlayState::Playing &&
		          broken.State().voice_state.error_code == 0,
		      "a frame continued into a block with samples played or moved on");
	}
	// CANCEL drops the block with samples; the rest of frame 2 then completes it. The silenced
	// grains kept no history, so playback goes on from frame 3.
	const Ngs2WaveformBlock rest[] = {after, {27, 6, 0, 0, 0, 0, 0}};
	Check(broken.QueueBlocks(tail.data(), rest, 2, 8) == OK, "the frame's rest was rejected");
	broken.Render(2);
	Check(broken.voice.samples == std::vector<float> {expected[3], 0, expected[7], 0},
	      "a voice silenced by a broken frame stayed silent after the frame was completed");
}

std::vector<uintptr_t> g_block_end_users;

void KYTY_SYSV_ABI RecordBlockEndUser(const Ngs2VoiceCallbackInfo* info) {
	g_block_end_users.push_back(info->user);
}

void TestDecodedDataSizeAndEmptyBlockCallbacks() {
	const int16_t pcm[] = {4096, 8192, 12288, 16384, 20480};
	// Each pass counts the data its extent leaves unread.
	Fixture                 rest(48000);
	const Ngs2WaveformBlock looped {0, 8, 2, 0, 2, 0, 0};
	// A callback mask without a handler calls nothing.
	Ngs2VoiceCallbackParam callback {{sizeof(Ngs2VoiceCallbackParam), 0, 7}, 0, 0, 3};
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&rest.voice), &callback.header) == OK &&
	          rest.QueueBlocks(pcm, &looped, 1, 0) == OK,
	      "a looping block was rejected");
	rest.Render(5);
	Check(rest.voice.decoded_bytes == 16,
	      "an extent end did not count the unread rest of its block");
	// A dropped data-only block counts its whole data; one without data reports nothing.
	Fixture drop(48000);
	drop.voice.callback       = reinterpret_cast<uintptr_t>(&RecordBlockEndUser);
	drop.voice.callback_flags = 1;
	const Ngs2WaveformBlock blocks[] = {
	    {0, 4, 0, 0, 2, 0, 1}, {4, 6, 0, 0, 0, 0, 2}, {4, 0, 0, 0, 0, 0, 3}};
	Check(drop.QueueBlocks(pcm, blocks, 3, 0) == OK, "blocks after an extent were rejected");
	drop.Render(3);
	Check(drop.voice.decoded_bytes == 10 && g_block_end_users == std::vector<uintptr_t> {1, 2},
	      "a dropped data-only block was not counted or a block without data reported its end");
}

void TestMonoRateAndRouting() {
	Fixture              f(22050);
	std::vector<int16_t> pcm(441, 16384);
	f.Queue(pcm.data(), 441, 0);
	Ngs2RackInternal mastering_rack {};
	mastering_rack.ngs  = &f.system;
	mastering_rack.type = Ngs2RackType::Mastering;
	Ngs2VoiceInternal mastering;
	mastering.rack     = &mastering_rack;
	mastering.channels = 2;
	mastering.state    = Ngs2VoicePlayState::Playing;
	f.voice.matrices   = {{0.5f, 0.25f}};
	f.voice.ports.push_back({&mastering, 0, 1.0f, 0});
	// Three grains read 440 of the 441 samples; the fourth runs short and ends the voice.
	for (int i = 0; i < 4; ++i) {
		Check(f.voice.state == Ngs2VoicePlayState::Playing, "22.05 kHz effect ended early");
		mastering.rendered = false;
		f.voice.rendered   = false;
		Ngs2RenderVoice(mastering, {&f.voice, &mastering}, 320);
		Check(mastering.has_samples, "standard sampler did not reach mastering voice");
		for (uint32_t j = 0; j < 320; ++j) {
			// Past the first 4 source samples of history the constant source resamples to 0.5
			// within the table's rounding.
			const bool steady = (i != 0 || j >= 12) && i != 3;
			Check(mastering.samples[320 + j] == mastering.samples[j] * 0.5f &&
			          (!steady || std::abs(mastering.samples[j] - 0.25f) < 1e-6f),
			      "mono PCM routing matrix was not applied");
		}
	}
	Check(f.voice.decoded_samples == 441 && f.voice.blocks.empty() &&
	          f.voice.state == Ngs2VoicePlayState::Empty,
	      "22.05 kHz effect duration was incorrect");
}

void TestDefaultMatrix() {
	struct Case {
		uint32_t           src_channels;
		int32_t            matrix;
		uint32_t           dst_channels;
		std::vector<float> expected;
	};
	constexpr float minus_3db = std::numbers::sqrt2_v<float> / 2;
	const int16_t   pcm[]     = {8192, -16384};
	for (const auto& c: {Case {1, -1, 2, {0.25f * minus_3db, 0.25f * minus_3db}},
	                     Case {1, 0, 2, {0.25f * minus_3db, 0.25f * minus_3db}},
	                     Case {2, -1, 1, {0.25f * minus_3db + -0.5f * minus_3db}},
	                     Case {1, -1, 6, {0, 0, 0.25f, 0, 0, 0}}}) {
		Fixture          f(48000, c.src_channels);
		Ngs2RackInternal rack {};
		rack.ngs  = &f.system;
		rack.type = Ngs2RackType::Mastering;
		Ngs2VoiceInternal dest;
		dest.rack     = &rack;
		dest.channels = c.dst_channels;
		dest.state    = Ngs2VoicePlayState::Playing;
		f.voice.matrices.resize(1);
		f.voice.ports.push_back({&dest, 0, 1.0f, c.matrix});
		f.Queue(pcm, 1, 0);
		Ngs2RenderVoice(dest, {&f.voice, &dest}, 4);
		// The frame plays at output 3 of each channel.
		std::vector<float> lagged(c.expected.size() * 4);
		for (size_t i = 0; i < c.expected.size(); ++i) {
			lagged[i * 4 + 3] = c.expected[i];
		}
		Check(dest.samples == lagged, "default port mix produced the wrong channel levels");
	}
}

void TestMatrixOutputChannels() {
	Fixture f(48000, 2);
	Ngs2RackInternal mastering_rack {};
	mastering_rack.ngs  = &f.system;
	mastering_rack.type = Ngs2RackType::Mastering;
	Ngs2VoiceInternal mastering;
	mastering.rack     = &mastering_rack;
	mastering.channels = 8;
	mastering.state    = Ngs2VoicePlayState::Playing;
	f.voice.matrices   = {{1.0f, 0.0f, 0.0f, 1.0f}};
	f.voice.ports.push_back({&mastering, 0, 1.0f, 0});
	const int16_t pcm[] = {8192, -8192};
	f.Queue(pcm, 1, 0);
	Ngs2RenderVoice(mastering, {&f.voice, &mastering}, 4);
	Check(mastering.samples[3] == 0.25f && mastering.samples[4 + 3] == -0.25f,
	      "stereo matrix did not route its output channels");
	Check(std::all_of(mastering.samples.begin() + 2 * 4, mastering.samples.end(),
	                  [](float sample) { return sample == 0.0f; }),
	      "matrix routed audio to an unspecified output channel");
}

void TestCustomPcmStillPlays() {
	Fixture       f(48000, 1, Ngs2RackType::CustomSampler);
	const int16_t pcm[] = {8192, -16384};
	f.Queue(pcm, 2, 0);
	f.Render(6);
	Check(f.voice.samples == std::vector<float> {0, 0, 0, 0.25f, -0.5f, 0} &&
	          f.voice.blocks.empty(),
	      "custom PCM sampler regressed");
}

void TestSamplerReuseResetsRouting() {
	for (auto type: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		Fixture          f(48000, 1, type);
		Ngs2RackInternal mastering_rack {};
		mastering_rack.ngs  = &f.system;
		mastering_rack.type = Ngs2RackType::Mastering;
		Ngs2VoiceInternal mastering;
		mastering.rack     = &mastering_rack;
		mastering.channels = 2;
		mastering.state    = Ngs2VoicePlayState::Playing;
		f.voice.ports.push_back({&mastering, 1, 0.25f, 0});
		f.voice.matrices = {{0.5f, 0.25f}};
		f.voice.SetupSampler({0x12, 2, 48000});
		Check(f.voice.ports.size() == 1 && f.voice.ports[0].dest == nullptr &&
		          f.voice.ports[0].input == 0 && f.voice.ports[0].volume == 1.0f &&
		          f.voice.ports[0].matrix == -1 && f.voice.matrices.size() == 1 &&
		          f.voice.matrices[0].empty(),
		      "sampler setup retained routing from the previous channel layout");
		const int16_t pcm[] = {8192, 16384, -8192, -16384};
		f.Queue(pcm, 2, 0);
		f.Render(1);
		Check(!f.voice.has_samples && f.voice.blocks.front().data_cursor == 0,
		      "sampler setup started the new waveform without a play event");
		f.voice.ports[0].dest = &mastering;
		f.voice.SetEvent(1);
		f.voice.rendered = false;
		Ngs2RenderVoice(mastering, {&f.voice, &mastering}, 5);
		Check(mastering.samples ==
		          std::vector<float> {0, 0, 0, 0.25f, -0.25f, 0, 0, 0, 0.5f, -0.5f},
		      "reused stereo sampler did not restore default channel routing");
	}
}

void TestDeferredSamplerSetup() {
	Fixture f(48000);
	struct Setup {
		Ngs2VoiceParamHeader header {40, 0, 0x10000000};
		Ngs2WaveformFormat   format;
		uint32_t             flags = 0, reserved = 0;
	} setup;
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f.voice), &setup.header) == OK,
	      "deferred stream setup failed");
	Check(f.voice.state == Ngs2VoicePlayState::Empty && f.voice.channels == 0 &&
	          f.voice.sample_rate == 0 && f.voice.decoder == nullptr,
	      "deferred stream setup did not clear the sampler");
	setup.format = {0x12, 1, 48000};
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f.voice), &setup.header) == OK,
	      "sampler setup after deferred stream failed");
	const int16_t pcm = 8192;
	f.Queue(&pcm, 1, 0);
	f.voice.SetEvent(1);
	f.Render(4);
	Check(f.voice.samples[3] == 0.25f,
	      "sampler did not play after deferred stream setup");
}

// This War of Mine clears a sampler with a zero waveform type and leaves the rest of the format
// uninitialized; those bytes must not reject the setup or leak into the voice.
void TestDeferredSamplerSetupIgnoresUninitializedFormat() {
	Fixture f(48000);
	struct Setup {
		Ngs2VoiceParamHeader header {40, 0, 0x10000000};
		Ngs2WaveformFormat   format;
		uint32_t             flags = 0, reserved = 0;
	} setup;
	setup.format = {0, 0, 203026416, 0xbc653adf, 217248423, 3169728434};
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f.voice), &setup.header) == OK,
	      "a deferred setup with uninitialized fields was rejected");
	Check(f.voice.state == Ngs2VoicePlayState::Empty && f.voice.channels == 0 &&
	          f.voice.sample_rate == 0 && f.voice.waveform_type == 0 &&
	          f.voice.decoder == nullptr,
	      "a deferred setup leaked uninitialized format fields");
	setup.format = {0x12, 1, 48000};
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f.voice), &setup.header) == OK,
	      "sampler setup after a deferred uninitialized format failed");
	const int16_t pcm = 8192;
	f.Queue(&pcm, 1, 0);
	f.voice.SetEvent(1);
	f.Render(4);
	Check(f.voice.samples[3] == 0.25f,
	      "sampler did not play after a deferred uninitialized format");
}

// A zero waveform type defers the setup; any other format must name a rate and channel count and
// cannot ask for gapless frame trimming yet.
void TestSamplerSetupGuard() {
	const Ngs2WaveformFormat deferred {};
	Check(Ngs2SamplerSetupIsDeferred(deferred) && !Ngs2SamplerSetupIsRejected(deferred),
	      "an all-zero format was not deferred");

	const Ngs2WaveformFormat pcm {0x12, 2, 48000};
	Check(!Ngs2SamplerSetupIsDeferred(pcm) && !Ngs2SamplerSetupIsRejected(pcm),
	      "a complete PCM format was rejected");

	const Ngs2WaveformFormat configured {0x12, 2, 48000, 0x1234};
	Check(!Ngs2SamplerSetupIsDeferred(configured) && !Ngs2SamplerSetupIsRejected(configured),
	      "a configured format was treated as deferred");

	const Ngs2WaveformFormat uninitialized {0, 0, 203026416, 0xbc653adf, 217248423,
	                                        3169728434};
	Check(Ngs2SamplerSetupIsDeferred(uninitialized) && !Ngs2SamplerSetupIsRejected(uninitialized),
	      "a zero waveform type with uninitialized fields was not deferred");

	const Ngs2WaveformFormat type_zero {0, 2, 48000};
	Check(Ngs2SamplerSetupIsDeferred(type_zero) && !Ngs2SamplerSetupIsRejected(type_zero),
	      "a zero waveform type with a channel count was not deferred");

	struct Rejected {
		Ngs2WaveformFormat format;
		const char*        message;
	};
	const Rejected rejected[] = {
	    {{0x12, 2, 48000, 0, 1, 0}, "a non-zero frame offset did not hit the guard"},
	    {{0x12, 2, 48000, 0, 0, 1}, "a non-zero frame margin did not hit the guard"},
	    {{0x12, 2, 0, 0}, "a zero sample rate did not hit the guard"},
	    {{0x12, 0, 48000, 0}, "a zero channel count did not hit the guard"},
	    {{0x40, 1, 24000, 0xfe4005f0, 0, 1}, "an ATRAC9 frame margin did not hit the guard"},
	};
	for (const auto& c: rejected) {
		Check(!Ngs2SamplerSetupIsDeferred(c.format) && Ngs2SamplerSetupIsRejected(c.format),
		      c.message);
	}
}

void TestClearReopensClosedList() {
	Fixture       f(48000);
	const int16_t first = 8192, second = -16384;
	f.Queue(&first, 1, 0);
	f.Queue(&second, 1, 4);
	f.Render(4);
	Check(f.voice.samples[3] == -0.5f, "CLEAR did not reopen a closed waveform list");
}

std::vector<uint32_t> g_block_attributes;

void KYTY_SYSV_ABI RecordBlockAttributes(const Ngs2VoiceCallbackInfo* info) {
	g_block_attributes.push_back(info->attributes);
}

uint64_t g_callback_size;
uint32_t g_callback_repeats;

void KYTY_SYSV_ABI RecordCallbackTail(const Ngs2VoiceCallbackInfo* info) {
	std::memcpy(&g_callback_size, reinterpret_cast<const uint8_t*>(info) + 0x28, 8);
	std::memcpy(&g_callback_repeats, reinterpret_cast<const uint8_t*>(info) + 0x30, 4);
}

void TestBlockCallbackLayout() {
	// A block callback reports the data size in 8 bytes at 0x28 and the repeat count at 0x30.
	Fixture f(48000);
	f.voice.callback       = reinterpret_cast<uintptr_t>(&RecordCallbackTail);
	f.voice.callback_flags = 2;
	const int16_t pcm[]    = {8192, 16384};
	f.Queue(pcm, 2, 0, 2);
	f.Render(2);
	Check(g_callback_size == sizeof(pcm) && g_callback_repeats == 1,
	      "the loop callback did not report its data size or repeat count at their offsets");
}

void TestCancelKeepsOnlyTheFrontBlock() {
	Fixture f(48000);
	f.system.option.num_grain_samples = 1;
	f.voice.callback       = reinterpret_cast<uintptr_t>(&RecordBlockAttributes);
	f.voice.callback_flags = 1;
	const int16_t pcm[] = {8192, 16384, -8192, -16384};
	// The front block holds more than the samples a reader fetches ahead of the output.
	const int16_t front[] = {2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384};
	f.Queue(front, 8, 1, 2);
	f.Queue(pcm + 2, 1, 1);
	f.Render(1);
	// Cancel during the first pass of the looping block.
	f.Queue(pcm + 3, 1, 9);
	f.Render(19);
	// Outputs 1 to 19 play the source from 2 samples before its start.
	std::vector<float> expected {0, 0};
	for (uint32_t i = 0; i < 16; ++i) {
		expected.push_back(front[i % 8] / 32768.0f);
	}
	expected.push_back(-0.5f);
	Check(f.voice.samples == expected,
	      "CANCEL did not keep the playing block and drop the queued one");
	Check(g_block_attributes == std::vector<uint32_t> {0, 0},
	      "a dropped block reported a callback or a block reported an attribute");

	// The front block stays even before it starts.
	Fixture idle(48000);
	idle.system.option.num_grain_samples = 1;
	idle.Queue(pcm, 1, 1);
	idle.Queue(pcm + 1, 1, 1);
	idle.Queue(pcm + 2, 1, 8);
	idle.Render(5);
	Check(idle.voice.samples == std::vector<float> {0, 0, 0, 0.25f, -0.25f},
	      "CANCEL dropped a front block that had not started");

	// Only the front block takes capacity, even in an empty list, and added data joins it.
	Fixture                 join(48000);
	const Ngs2WaveformBlock queued[] = {{0, 2, 0, 0, 1, 0, 7}, {4, 2, 0, 0, 1, 0, 7}};
	const Ngs2WaveformBlock tail {2, 2, 0, 0, 0, 0, 7};
	join.SetCapacity(2);
	Check(join.QueueBlocks(pcm, queued, 2, 9) == static_cast<int32_t>(0x804a8054u) &&
	          join.QueueBlocks(pcm, queued, 2, 1) == OK &&
	          join.QueueBlocks(pcm, &tail, 1, 9) == OK && join.voice.blocks.size() == 1 &&
	          join.voice.blocks.front().info.data_size == 4,
	      "CANCEL did not reserve the front slot of an empty list or join added data to it");
	Check(join.QueueBlocks(pcm, queued, 2, 9) == static_cast<int32_t>(0x804a8054u) &&
	          join.QueueBlocks(pcm, queued + 1, 1, 9) == OK && join.voice.blocks.size() == 2,
	      "CANCEL did not reserve exactly the front block's slot");
	Check(join.QueueBlocks(pcm, nullptr, 0, 9) == OK && join.voice.blocks.size() == 1,
	      "an empty CANCEL did not drop the blocks behind the front one");
}

void TestWaveformBlockAdditionErrors() {
	constexpr int32_t full = static_cast<int32_t>(0x804a8054u);
	Fixture           f(48000);
	const int16_t     pcm[] = {8192, 16384};
	struct Blocks {
		Ngs2VoiceParamHeader     header {31, 0, 0x10000001};
		const void*              data  = nullptr;
		uint32_t                 flags = 1, count = 1;
		const Ngs2WaveformBlock* blocks = nullptr;
	} param;
	const Ngs2WaveformBlock block {0, 2, 0, 0, 1, 0, 0};
	param.blocks = &block;
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f.voice), &param.header) ==
	              static_cast<int32_t>(0x804a8361u) &&
	          f.voice.blocks.empty(),
	      "a short waveform block param was accepted");
	Check(f.QueueBlocks(pcm, nullptr, 1, 1) == static_cast<int32_t>(0x804a8058u) &&
	          f.voice.blocks.empty(),
	      "a missing waveform block array was accepted");
	// Bits above NOJOINT are ignored.
	Check(f.QueueBlocks(pcm, &block, 1, 0x21) == OK && f.voice.blocks.size() == 1 &&
	          f.voice.accepts_blocks,
	      "unknown waveform block flags changed the addition");
	// An addition without CONTINUE closes the list until CLEAR or SETUP; CANCEL does not reopen it.
	Check(f.QueueBlocks(pcm, nullptr, 0, 0) == OK && !f.voice.accepts_blocks &&
	          f.QueueBlocks(pcm, &block, 1, 1) == full && f.QueueBlocks(pcm, &block, 1, 9) == full,
	      "a closed waveform list accepted blocks");
	f.voice.SetupSampler({0x12, 1, 48000});
	Check(f.QueueBlocks(pcm, &block, 1, 1) == OK, "SETUP did not reopen a closed waveform list");
}

void TestSetupQuery() {
	Fixture  f(48000, 2);
	uint32_t info[2] = {99, 99};
	Ngs2VoiceQueryInfo(reinterpret_cast<uintptr_t>(&f.voice), 0x4001, info, sizeof(info));
	Check(info[0] == 2 && info[1] == 0, "setup query did not report the voice channels");
}

void TestPortInfo() {
	Fixture           f(48000);
	Ngs2VoiceInternal dest;
	f.voice.ports.push_back({&dest, 1, 0.5f, 0});
	struct {
		int32_t   matrix;
		float     volume;
		uint32_t  delay_samples, input;
		uintptr_t dest;
	} info {99, 99, 99, 99, 99};
	Ngs2VoiceGetPortInfo(reinterpret_cast<uintptr_t>(&f.voice), 0, &info, sizeof(info));
	Check(info.matrix == 0 && info.volume == 0.5f && info.delay_samples == 0 && info.input == 1 &&
	          info.dest == reinterpret_cast<uintptr_t>(&dest),
	      "port info did not report the port routing and volume");
}

// Until the next render a played voice reads as in use with nothing played, also when it was
// playing.
void TestPlayStateBeforeRender() {
	Fixture       f(48000);
	const int16_t pcm[] = {8192, -16384, 4096, 2048};
	f.voice.SetEvent(8);
	f.Render(1);
	f.Queue(pcm, 2, 0);
	Ngs2VoiceEventParam event {{sizeof(Ngs2VoiceEventParam), 0, 6}, 1};
	const auto handle = reinterpret_cast<uintptr_t>(&f.voice);
	Ngs2VoiceControl(handle, &event.header);
	uint32_t flags = 0;
	Ngs2VoiceGetStateFlags(handle, &flags);
	Check(flags == 1, "play must reserve the voice before rendering starts playback");
	auto nothing_played = [](const Ngs2SamplerVoiceState& state) {
		return state.voice_state.state_flags == 1 && state.voice_state.error_code == 0 &&
		       state.num_decoded_samples == 0 && state.decoded_data_size == 0 &&
		       state.waveform_data == nullptr && state.user_data == 0;
	};
	Check(nothing_played(f.State()),
	      "a played voice reported its waveform before its first render");
	f.Render(5);
	Check(f.voice.samples[3] == 0.25f && f.voice.samples[4] == -0.5f,
	      "one-shot effect was dropped before its first render");

	Fixture playing(48000);
	playing.system.option.num_grain_samples = 1;
	playing.Queue(pcm, 4, 1);
	playing.Render(1);
	const auto playing_handle = reinterpret_cast<uintptr_t>(&playing.voice);
	Ngs2VoiceControl(playing_handle, &event.header);
	Ngs2VoiceGetStateFlags(playing_handle, &flags);
	Check(flags == 1 && nothing_played(playing.State()),
	      "a playing voice played again reported playback before the next render");
	playing.Render(1);
	const auto state = playing.State();
	Check(state.voice_state.state_flags == 3 && state.num_decoded_samples == 2 &&
	          state.user_data == 123 && state.waveform_data == pcm + 2,
	      "a playing voice played again did not report playback after the next render");
}

// A voice that is not in use reads as zeros of the requested size, whatever it has queued.
void TestIdleVoiceStateReadsZero() {
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		Fixture       f(48000, 1, rack);
		const int16_t pcm[]  = {8192, 16384, 24576};
		const auto    handle = reinterpret_cast<uintptr_t>(&f.voice);
		alignas(Ngs2SamplerVoiceState) std::array<uint8_t, 64> storage;
		auto* state = reinterpret_cast<Ngs2VoiceState*>(storage.data());
		auto  idle  = [&] {
			storage.fill(0xa5);
			return Ngs2VoiceGetState(handle, state, 56) == OK &&
			       AllBytes(storage.begin(), storage.begin() + 56, 0) &&
			       AllBytes(storage.begin() + 56, storage.end(), 0xa5);
		};
		f.Queue(pcm, 3, 1);
		f.Render(1);
		f.voice.SetEvent(8);
		f.Render(1);
		Check(idle(), "a killed voice reported its queued waveform");
		// Setup ends a voice too; the blocks queued after it do not start it.
		f.voice.SetEvent(1);
		f.Render(1);
		f.voice.SetupSampler({0x12, 1, 48000});
		f.Render(1);
		f.Queue(pcm, 3, 1);
		Check(idle(), "a voice set up without PLAY reported its queued waveform");
	}
}

// A buffer smaller than the header is rejected; the header is written before the sampler part's
// size is checked; the sampler part is 56 bytes, with envelope and peak meter heights of 0.0.
void TestSamplerVoiceStateSizes() {
	const int16_t pcm[] = {8192, 16384, 24576};
	Fixture       f(48000);
	f.system.option.num_grain_samples = 1;
	f.Queue(pcm, 3, 1);
	f.Render(1);
	const auto handle = reinterpret_cast<uintptr_t>(&f.voice);
	alignas(Ngs2SamplerVoiceState) std::array<uint8_t, 64> storage;
	auto*      state     = reinterpret_cast<Ngs2VoiceState*>(storage.data());
	const auto untouched = [&](size_t from) {
		return AllBytes(storage.begin() + from, storage.end(), 0xa5);
	};
	storage.fill(0xa5);
	Check(Ngs2VoiceGetState(handle, state, 4) == NGS2_ERROR_INVALID_OUT_SIZE && untouched(0),
	      "a state buffer smaller than its header was accepted or written");
	Check(Ngs2VoiceGetState(handle, nullptr, 56) == NGS2_ERROR_INVALID_OUT_ADDRESS &&
	          Ngs2VoiceGetStateFlags(handle, nullptr) == NGS2_ERROR_INVALID_OUT_ADDRESS,
	      "a state query without an output buffer was accepted");
	Check(Ngs2VoiceGetState(handle, state, 8) == OK && state->state_flags == 3 &&
	          state->error_code == 0 && untouched(8),
	      "a header-sized state buffer did not get only the header");
	Check(Ngs2VoiceGetState(handle, state, 16) == NGS2_ERROR_INVALID_OUT_SIZE &&
	          state->state_flags == 3 && state->error_code == 0 && untouched(8),
	      "an undersized sampler state buffer was accepted or got more than the header");
	const auto& sampler = *reinterpret_cast<const Ngs2SamplerVoiceState*>(storage.data());
	Check(Ngs2VoiceGetState(handle, state, storage.size()) == OK &&
	          sampler.voice_state.state_flags == 3 && sampler.envelope_height == 0.0f &&
	          sampler.peak_height == 0.0f && sampler.reserved == 0 &&
	          sampler.num_decoded_samples == 1 && sampler.decoded_data_size == 2 &&
	          sampler.user_data == 123 && sampler.waveform_data == pcm + 1 && untouched(56),
	      "the sampler state was not filled or was written past its 56 bytes");
}

void TestStatePublication() {
	RenderSystem render(256);
	Ngs2RackOptionUnion option {};
	Ngs2FillDefaultRackOption(0x1000, &option);
	option.common.max_voices = 1;
	alignas(Ngs2RackInternal) alignas(Ngs2VoiceInternal)
	    std::byte         storage[sizeof(Ngs2RackInternal) + sizeof(Ngs2VoiceInternal)];
	Ngs2ContextBufferInfo buffer {storage, sizeof(storage)};
	uintptr_t             rack_handle   = 0;
	const auto            system_handle = render.handle;
	Check(Ngs2RackCreate(system_handle, 0x1000, &option.common, &buffer, &rack_handle) == OK,
	      "state publication rack creation failed");
	auto& voice =
	    *reinterpret_cast<Ngs2VoiceInternal*>(reinterpret_cast<Ngs2RackInternal*>(rack_handle) + 1);
	voice.SetupSampler({0x12, 1, 48000});
	const auto handle      = reinterpret_cast<uintptr_t>(&voice);
	auto       check_flags = [&](uint32_t expected) {
		uint32_t              flags = 0;
		Ngs2SamplerVoiceState state {};
		Ngs2VoiceGetStateFlags(handle, &flags);
		Ngs2VoiceGetState(handle, &state.voice_state, sizeof(state));
		Check(flags == expected && state.voice_state.state_flags == expected,
		      "voice state was published at the wrong render boundary");
	};
	struct Transition {
		uint32_t event, before_render, after_render;
	};
	const Transition     transitions[] = {{1, 1, 3}, {16, 3, 5}, {32, 5, 3}, {2, 3, 0},
	                                      {1, 1, 3}, {16, 3, 5}, {2, 5, 0},  {1, 1, 3},
	                                      {4, 3, 0}, {1, 1, 3},  {8, 3, 0}};
	for (const auto& transition: transitions) {
		Ngs2VoiceEventParam event {{sizeof(Ngs2VoiceEventParam), 0, 6}, transition.event};
		Ngs2VoiceControl(handle, &event.header);
		check_flags(transition.before_render);
		Ngs2SystemRender(system_handle, nullptr, 0);
		check_flags(transition.after_render);
	}
	Check(Ngs2RackDestroy(rack_handle, nullptr) == OK, "state publication rack cleanup failed");
}

void TestStopThenPlayBeforeRender() {
	Fixture       f(48000);
	const int16_t pcm[] = {16384, -8192};
	f.Queue(pcm, 2, 0);
	f.voice.SetEvent(2);
	f.voice.SetEvent(1);
	Check(f.voice.state_flags == 1, "stopped voice could not restart");
	f.voice.SetEvent(8);
	f.voice.SetEvent(1);
	Check(f.voice.state_flags == 1, "kill/play commands lost their ordering");
	f.Render(5);
	Check(f.voice.samples[3] == 0.5f && f.voice.samples[4] == -0.25f,
	      "restarted voice produced no audio");
}

int SetFilter(Fixture& f, uint32_t index, uint32_t location, const Ngs2FilterParam& filter,
              uint16_t size = 56) {
	struct Param {
		Ngs2VoiceParamHeader   header;
		Ngs2SamplerFilterParam filter;
	} param {{size, 0, 0x1000000a}, {index, location, filter, 0}};
	f.rack.option.sampler.max_filters = 8;
	return Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f.voice), &param.header);
}

Ngs2FilterParam Direct(float i0, float i1, float i2, float o1, float o2, uint64_t mask = 0) {
	return {mask, 11, {.direct = {i0, i1, i2, o1, o2}}};
}

void SetLowPass(Fixture& f, float frequency = 1000.0f, uint64_t mask = 0) {
	Check(SetFilter(f, 0, 1, {mask, 1, {.fcq = {frequency, 0.70710678f, 1.0f, 0, 0}}}) == OK,
	      "filter ABI command failed");
}

void TestFilterHistoryAndChannels() {
	Fixture whole(48000, 2), split(48000, 2);
	SetLowPass(whole, 1000, 1);
	SetLowPass(split, 1000, 1);
	std::vector<int16_t> pcm(256 * 2, 0);
	pcm[0] = pcm[1] = 16384;
	whole.Queue(pcm.data(), 256, 0);
	split.Queue(pcm.data(), 32, 1);
	split.Queue(pcm.data() + 64, 224, 0);
	whole.Render(256);
	for (uint32_t g = 0; g < 8; ++g) {
		// Games resend unchanged parameters; this must not reset the delay line.
		SetLowPass(split, 1000, 1);
		split.Render(32);
		for (uint32_t c = 0; c < 2; ++c) {
			for (uint32_t i = 0; i < 32; ++i) {
				Check(std::abs(split.voice.samples[c * 32 + i] -
				               whole.voice.samples[c * 256 + g * 32 + i]) < 1e-7,
				      "filter history changed at a grain/block/control boundary");
			}
		}
	}
	Check(whole.voice.samples[3] == 0.5f && whole.voice.samples[4] == 0.0f &&
	          whole.voice.samples[256 + 3] > 0.0f && whole.voice.samples[256 + 3] < 0.5f,
	      "channel mask must bypass selected channels and filter the others");
	Fixture stereo(48000, 2);
	SetLowPass(stereo);
	pcm[1] = 0;
	stereo.Queue(pcm.data(), 256, 0);
	stereo.Render(256);
	for (size_t i = 256; i < 512; ++i) {
		Check(stereo.voice.samples[i] == 0.0f, "filter leaked history between channels");
	}
	stereo.voice.SetupSampler({0x12, 2, 48000});
	Check(stereo.voice.filters.empty(), "reused voice retained old filters");
}

void TestFilterControlLayout() {
	// The filter is designed at the 48 kHz system rate, not the source rate.
	Fixture f(22050, 2);
	f.rack.option.sampler.max_filters = 8;
	// A 56-byte control command with nonzero reserved words and trailing padding.
	alignas(8) uint32_t words[] = {56,         0x1000000a, 0,          1, 0, 0, 1,
	                               0x45d58800, 0x3fd55555, 0x3f800000, 7, 7, 7, 7};
	Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f.voice),
	                       reinterpret_cast<const Ngs2VoiceParamHeader*>(words)) == OK &&
	          f.voice.filters.size() == 1 && f.voice.filters[0].location == 1,
	      "FCQ filter command was not recognized");
	const double omega    = (2.0 * std::numbers::pi) * 6833.0 / 48000.0;
	const double q        = static_cast<double>(std::bit_cast<float>(0x3fd55555u));
	const double expected = (1 - std::cos(omega)) / (2 * (1 + std::sin(omega) / (2 * q)));
	Check(std::abs(f.voice.filters[0].i0 - expected) < 1e-6,
	      "FCQ fields were read at the wrong offsets");
	words[4] = 2; // Bypass channel 1 in the low half of the 64-bit mask.
	words[5] = 1; // Bypass channel 32 in the high half.
	Fixture wide(48000, 33);
	wide.rack.option.sampler.max_filters = 8;
	Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&wide.voice),
	                 reinterpret_cast<const Ngs2VoiceParamHeader*>(words));
	const std::vector<int16_t> pcm(33, 16384);
	wide.Queue(pcm.data(), 1, 1);
	wide.Render(4);
	Check(wide.voice.samples[1 * 4 + 3] == 0.5f && wide.voice.samples[32 * 4 + 3] == 0.5f &&
	          std::abs(wide.voice.samples[3] - expected * 0.5) < 1e-6,
	      "channel mask was not decoded as a 64-bit bypass mask");
}

// The magnitude of the response of `filter` at `hz` of a 48 kHz rate.
double FilterResponse(const Ngs2SamplerFilter& filter, double hz) {
	const auto z = std::polar(1.0, -2 * std::numbers::pi * hz / 48000);
	return std::abs((double(filter.i0) + double(filter.i1) * z + double(filter.i2) * z * z) /
	                (1.0 - double(filter.o1) * z - double(filter.o2) * z * z));
}

void TestFilterDesigns() {
	Fixture     f(48000);
	const auto& filters = f.voice.filters;
	auto        design  = [&](uint32_t type, float fc, float q, float level) {
		Check(SetFilter(f, 0, 0, {0, type, {.fcq = {fc, q, level, 0, 0}}}) == OK,
		      "filter design control failed");
		return std::array {filters[0].i0, filters[0].i1, filters[0].i2, filters[0].o1,
		                   filters[0].o2};
	};
	struct Case {
		uint32_t type;
		double   hz, expected;
	};
	// At a 1 kHz cutoff with Q 2 and level 4.
	constexpr double half_power = std::numbers::sqrt2 / 2;
	const Case       cases[]    = {{1, 1000, 2},  {2, 1000, 2}, {3, 1000, 2},          {4, 1000, 1},
	                               {5, 1000, 0},  {6, 0, 4},    {6, 500, 5.826},       {7, 1000, 2},
	                               {7, 24000, 4}, {8, 1000, 4}, {10, 1000, half_power}};
	for (const auto& c: cases) {
		design(c.type, 1000, 2, 4);
		Check(std::abs(FilterResponse(filters[0], c.hz) - c.expected) <
		          1e-3 * std::max(1.0, c.expected),
		      "a filter type had the wrong response");
	}
	// The cutoff, Q and level are clamped.
	Check(design(1, 0, 2, 1) == design(1, 1, 2, 1) &&
	          design(1, 1000, 0, 1) == design(1, 1000, 1e-5f, 1) &&
	          design(1, 1000, 100, 1) == design(1, 1000, 32, 1) &&
	          design(6, 1000, 2, -1) == design(6, 1000, 2, 0),
	      "a filter design was not clamped");
	design(1, 30000, 2, 1);
	Check(std::abs(FilterResponse(filters[0], 0.499 * 48000) - 2) < 1e-3,
	      "a cutoff above half the rate was not clamped");
	// The one-pole low-pass sums its denominator terms in this order.
	const float w = 500.0f / 48000 * 2 * std::numbers::pi_v<float>;
	const float s = std::sin(w), c = std::cos(w), inverse = 1 / ((s + c) + 1);
	Check(design(9, 500, 2, 4) ==
	          std::array {s * inverse, s * inverse, 0.0f, -((s - c) - 1) * inverse, 0.0f},
	      "the one-pole low-pass rounded differently");
	// A rejected control changes no filter; a longer one is accepted.
	for (uint32_t index: {0u, 1u}) {
		Check(SetFilter(f, index, 0, {0, 1, {}}, 0x37) == NGS2_ERROR_INVALID_VOICE_CONTROL_SIZE &&
		          SetFilter(f, index, 0, {0, 12, {}}) == NGS2_ERROR_INVALID_FILTER_TYPE &&
		          SetFilter(f, index, 2, {0, 1, {}}) == NGS2_ERROR_INVALID_MODULE_LOCATION &&
		          filters.size() == 1 && filters[0].type == 9 && filters[0].location == 0,
		      "an invalid filter size, type or location was applied");
	}
	Check(SetFilter(f, 8, 0, {0, 1, {}}) == NGS2_ERROR_INVALID_VOICE_PARAM_ID &&
	          SetFilter(f, 1, 1, {0, 1, {}}, 0x40) == OK && filters.size() == 2,
	      "a filter index past the maximum was applied or a longer control was rejected");
}

void TestFilterRecurrence() {
	Fixture       f(48000, 2);
	const int16_t pcm[] = {8192, 16384, 16384, -8192, 0, 0, 0, 0, 0, 0};
	f.Queue(pcm, 5, 1);
	// OFF passes both channels through, its history following them.
	Check(SetFilter(f, 0, 0, {0, 0, {}}) == OK, "filter OFF control failed");
	f.Render(5);
	Check(f.voice.samples == std::vector<float> {0, 0, 0, 0.25f, 0.5f, 0, 0, 0, 0.5f, -0.25f},
	      "filter OFF changed the audio");
	// y = x1 + 2 * x2 + 4 * y1 + 8 * y2 with channel 1 masked, then unmasked.
	Check(SetFilter(f, 0, 0, Direct(0, 1, 2, 4, 8, 2)) == OK, "masked DIRECT control failed");
	f.Render(1);
	Check(f.voice.samples == std::vector<float> {5.0f, 0.0f},
	      "a filter did not go on from the input history of OFF");
	Check(SetFilter(f, 0, 0, Direct(0, 1, 2, 4, 8)) == OK, "DIRECT control failed");
	f.Render(1);
	Check(f.voice.samples == std::vector<float> {25.0f, -2.5f},
	      "a filter did not run y = i0 * x + i1 * x1 + i2 * x2 + o1 * y1 + o2 * y2 or unmasked "
	      "a channel without its input history");
	f.voice.SetEvent(1);
	f.Render(1);
	Check(f.voice.samples == std::vector<float> {0.0f, 0.0f},
	      "PLAY did not zero the filter history");
	// The input history of OFF follows a starved grain to zero. The refill plays from its second
	// sample.
	Fixture       starved(48000);
	const int16_t steps[] = {16384, 16384, 8192, 8192};
	Check(SetFilter(starved, 0, 0, {0, 0, {}}) == OK, "filter OFF control failed");
	starved.Queue(steps, 2, 1);
	starved.Render(2);
	starved.Render(6);
	Check(SetFilter(starved, 0, 0, Direct(1, 1, 0, 0, 0)) == OK, "DIRECT control failed");
	starved.Queue(steps + 2, 2, 0);
	starved.Render(1);
	Check(starved.voice.samples[0] == 0.25f, "a starved grain left a stale input history");
}

void TestFilterLocations() {
	Fixture f(48000);
	// The front filter runs first even at a higher index.
	const int16_t pcm[] = {16384, 0};
	f.Queue(pcm, 2, 1);
	Check(SetFilter(f, 0, 1, {0, 0, {}}) == OK &&
	          SetFilter(f, 1, 0, Direct(0.5f, 0, 0, 0, 0)) == OK,
	      "front and rear filter controls failed");
	f.Render(4);
	Check(SetFilter(f, 0, 1, Direct(0, 1, 0, 0, 0)) == OK &&
	          SetFilter(f, 1, 0, Direct(1, 0, 0, 0, 0)) == OK,
	      "front and rear filter changes failed");
	f.Render(1);
	Check(f.voice.samples[0] == 0.25f, "the rear filter did not run after the front one");
	// Location 2 + N filters the send of port N alone.
	Fixture          source(48000);
	Ngs2RackInternal rack {};
	rack.ngs  = &source.system;
	rack.type = Ngs2RackType::Mastering;
	Ngs2VoiceInternal sends[2];
	for (auto& send: sends) {
		send.rack     = &rack;
		send.channels = 1;
		send.state    = Ngs2VoicePlayState::Playing;
	}
	source.voice.ports = {{&sends[0], 0, 1.0f, -1}, {&sends[1], 0, 1.0f, -1}};
	Check(SetFilter(source, 0, 3, Direct(0.5f, 0, 0, 0, 0)) == OK &&
	          SetFilter(source, 1, 4, {0, 0, {}}) == NGS2_ERROR_INVALID_MODULE_LOCATION,
	      "the pre-send locations were not those of the ports");
	source.Queue(pcm, 1, 0);
	const std::vector<Ngs2VoiceInternal*> voices {&source.voice, &sends[0], &sends[1]};
	Ngs2RenderVoice(sends[0], voices, 4);
	Ngs2RenderVoice(sends[1], voices, 4);
	Check(source.voice.samples[3] == 0.5f && sends[0].samples[3] == 0.5f &&
	          sends[1].samples[3] == 0.25f,
	      "a pre-send filter did not filter only its port's send");
	// y = x + 0.5 * y1 before a send: it runs on while the send is muted, then rings on into the
	// send once the source starves.
	Fixture pre(48000);
	pre.voice.ports = {{&sends[0], 0, 1.0f, -1}};
	Check(SetFilter(pre, 0, 2, Direct(1, 0, 0, 0.5f, 0)) == OK, "pre-send filter control failed");
	const std::vector<int16_t> steps(8, 16384);
	pre.Queue(steps.data(), 8, 1);
	for (float volume: {1.0f, 0.0f, 0.0f, 1.0f}) {
		pre.voice.ports[0].volume = volume;
		pre.voice.rendered = sends[0].rendered = false;
		Ngs2RenderVoice(sends[0], {&pre.voice, &sends[0]}, 4);
	}
	Check(sends[0].samples == std::vector<float> {0.2490234375f, 0.12451171875f, 0.062255859375f,
	                                              0.0311279296875f},
	      "a muted send froze its pre-send filter or a starved source froze its tail");
}

struct LoopCallbacks {
	std::vector<std::pair<uint32_t, uint32_t>> events;
	bool                                       pause = false;
};

void KYTY_SYSV_ABI RecordLoopCallback(const Ngs2VoiceCallbackInfo* info) {
	auto& log = *reinterpret_cast<LoopCallbacks*>(info->data);
	log.events.emplace_back(info->flag, info->repeats);
	Check(info->user == 123 && info->attributes == 0, "loop callback metadata changed");
	if (log.pause && info->flag == 2) {
		reinterpret_cast<Ngs2VoiceInternal*>(info->voice)->SetEvent(16);
	}
}

void TestLoopCallbacksAndExit(Ngs2RackType type) {
	const int16_t pcm[] = {8192, 16384, 24576};
	Fixture       f(48000, 1, type);
	LoopCallbacks log;
	f.voice.callback       = reinterpret_cast<uintptr_t>(&RecordLoopCallback);
	f.voice.callback_data  = reinterpret_cast<uintptr_t>(&log);
	f.voice.callback_flags = 3;
	f.Queue(pcm, 2, 0, 2);
	f.Render(6);
	// The end reports no repeat count; each loop reports the passes so far.
	Check(log.events == std::vector<std::pair<uint32_t, uint32_t>> {{2, 1}, {1, 0}},
	      "loop and completion callbacks reported the wrong repeat counts");
	Check(f.voice.blocks.empty(), "finite loop did not complete");

	Fixture active(48000, 1, type);
	log.events.clear();
	log.pause                   = true;
	active.voice.callback       = reinterpret_cast<uintptr_t>(&RecordLoopCallback);
	active.voice.callback_data  = reinterpret_cast<uintptr_t>(&log);
	active.voice.callback_flags = 2;
	active.Queue(pcm, 2, 1, UINT32_MAX);
	active.Queue(pcm + 2, 1, 0);
	// An endless block loops on past 2^32 - 1 passes.
	active.voice.blocks.front().repeated_count = UINT32_MAX - 1;
	// The pause stops the grain at the loop's end, before its 3 outputs of lag.
	active.Render(3);
	Check(log.events.size() == 1 && active.voice.decoded_samples == 2 &&
	          active.voice.blocks.front().data_cursor == 0 &&
	          active.voice.samples == std::vector<float> {0, 0, 0},
	      "loop callback pause consumed another iteration");
	Ngs2VoiceParamHeader exit_loop {sizeof(Ngs2VoiceParamHeader), 0,
	                                type == Ngs2RackType::Sampler ? 0x10000004u : 0x40010004u};
	Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&active.voice), &exit_loop);
	active.voice.SetEvent(32);
	active.Render(5);
	Check(active.voice.samples == std::vector<float> {0.25f, 0.5f, 0.25f, 0.5f, 0.75f} &&
	          active.voice.blocks.empty() && log.events.size() == 1,
	      "exiting infinite loop lost its final iteration or ignored callback flags");

	// Exit loop passes over a block of one repeat, which does not loop.
	Fixture pending(48000, 1, type);
	pending.Queue(pcm, 1, 1, 1);
	pending.Queue(pcm + 1, 1, 1, UINT32_MAX);
	pending.Queue(pcm + 2, 1, 0);
	Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&pending.voice), &exit_loop);
	pending.Render(6);
	Check(pending.voice.samples == std::vector<float> {0, 0, 0, 0.25f, 0.5f, 0.75f} &&
	          pending.voice.blocks.empty(),
	      "exiting a pending loop skipped its first iteration or chose a one-pass block");
	Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&pending.voice), &exit_loop);
}

void TestAtrac9Looping() {
	// Four encoded mono frames with one nonzero spectral coefficient, then superframe padding.
	// The block skips one frame plus one sample and ends inside the third frame.
	std::array<uint8_t, 192> encoded {};
	for (size_t i = 0; i < 4; ++i) {
		std::copy(ATRAC9_MONO_BLOCK.begin(), ATRAC9_MONO_BLOCK.end(),
		          encoded.begin() + i * ATRAC9_MONO_BLOCK.size());
		if (i != 0) encoded[i * ATRAC9_MONO_BLOCK.size()] |= 0x80;
	}
	// Twice the pitch plays the 24 kHz stream at the system rate, which copies it 3 samples late.
	const auto make_voice = [&](uint32_t repeats, LoopCallbacks& log, float ratio = 2.0f) {
		auto f = std::make_unique<Fixture>(24000);
		f->voice.SetupSampler({NGS2_WAVEFORM_TYPE_ATRAC9, 1, 24000, 0xfe4005f0});
		f->voice.state          = Ngs2VoicePlayState::Playing;
		f->voice.callback       = reinterpret_cast<uintptr_t>(&RecordLoopCallback);
		f->voice.callback_data  = reinterpret_cast<uintptr_t>(&log);
		f->voice.callback_flags = 3;
		f->Pitch(ratio);
		const Ngs2WaveformBlock block {0, encoded.size(), repeats, 129, 137, 0, 123};
		struct Blocks {
			Ngs2VoiceParamHeader     header {32, 0, 0x10000001};
			const uint8_t*           data;
			uint32_t                 flags, count;
			const Ngs2WaveformBlock* blocks;
		} param {{32, 0, 0x10000001}, encoded.data(), 0, 1, &block};
		Check(Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&f->voice), &param.header) == OK,
		      "compressed loop queue failed");
		return f;
	};
	LoopCallbacks baseline_log, finite_log, split_log, whole_log, halves_log, infinite_log;
	auto baseline = make_voice(0, baseline_log);
	baseline->Render(140);
	const std::vector<float> reference(baseline->voice.samples.begin() + 3,
	                                   baseline->voice.samples.end());
	Check(std::ranges::any_of(reference, [](float sample) { return std::abs(sample) > 0.00001f; }),
	      "synthetic compressed fixture produced no decoded signal");
	auto finite = make_voice(3, finite_log);
	finite->Render(415);
	Check(finite->voice.state == Ngs2VoicePlayState::Empty &&
	          finite->voice.decoded_samples == 411 && finite->voice.decoded_bytes == 576 &&
	          finite_log.events == std::vector<std::pair<uint32_t, uint32_t>> {{2, 1}, {2, 2}, {1, 0}},
	      "compressed finite loop lost samples, input progress, or completion callbacks");
	for (size_t i = 0; i < 3; ++i) {
		Check(std::equal(reference.begin(), reference.end(),
		                 finite->voice.samples.begin() + 3 + i * 137),
		      "compressed loop did not restore decoder history and skip samples");
	}
	auto split = make_voice(3, split_log);
	split->Render(200);
	auto joined = split->voice.samples;
	split->Render(215);
	joined.insert(joined.end(), split->voice.samples.begin(), split->voice.samples.end());
	Check(joined == finite->voice.samples && split_log.events == finite_log.events,
	      "compressed loop changed across render grains");
	// At half speed the loop boundaries resample as one stream, whatever the grains.
	auto whole = make_voice(3, whole_log, 1.0f);
	whole->Render(830);
	auto halves = make_voice(3, halves_log, 1.0f);
	halves->Render(273);
	auto rejoined = halves->voice.samples;
	halves->Render(557);
	rejoined.insert(rejoined.end(), halves->voice.samples.begin(), halves->voice.samples.end());
	Check(rejoined == whole->voice.samples && halves_log.events == whole_log.events &&
	          whole->voice.state == Ngs2VoicePlayState::Empty,
	      "a resampled compressed loop changed across render grains");
	auto infinite = make_voice(UINT32_MAX, infinite_log, 1.0f);
	infinite->Render(300);
	Check(infinite->voice.state == Ngs2VoicePlayState::Playing &&
	          infinite->voice.blocks.front().info.num_repeats == UINT32_MAX,
	      "compressed infinite loop did not rewind");
	Ngs2VoiceParamHeader exit_loop {sizeof(Ngs2VoiceParamHeader), 0, 0x10000004};
	Ngs2VoiceControl(reinterpret_cast<uintptr_t>(&infinite->voice), &exit_loop);
	// 274 samples are read after 548 outputs; the next one runs short and ends the voice.
	infinite->Render(250);
	Check(infinite->voice.state == Ngs2VoicePlayState::Empty &&
	          infinite->voice.decoded_samples == 274 &&
	          infinite_log.events == std::vector<std::pair<uint32_t, uint32_t>> {{2, 1}, {1, 0}},
	      "compressed loop exit failed to finish the active iteration");
}

// A block from CalcWaveformBlock plays the decoded samples from its position on: the decoder drops
// no samples itself, so the skip holds the decoder delay.
void TestAtrac9CalculatedBlockPlayback() {
	// Two superframes of four encoded mono frames, each with one nonzero spectral coefficient after
	// its first frame, then superframe padding.
	std::array<uint8_t, 384> encoded {};
	for (size_t i = 0; i < 8; ++i) {
		const auto frame = encoded.begin() + i / 4 * 192 + i % 4 * ATRAC9_MONO_BLOCK.size();
		std::copy(ATRAC9_MONO_BLOCK.begin(), ATRAC9_MONO_BLOCK.end(), frame);
		if (i % 4 != 0) *frame |= 0x80;
	}
	const Ngs2WaveformFormat format {NGS2_WAVEFORM_TYPE_ATRAC9, 1, 24000, 0xfe4005f0};

	auto play = [&](const Ngs2WaveformBlock& block, uint32_t frames) {
		auto f = std::make_unique<Fixture>(24000);
		f->voice.SetupSampler(format);
		f->voice.state = Ngs2VoicePlayState::Playing;
		Check(f->QueueBlocks(encoded.data(), &block, 1, 0) == OK, "ATRAC9 block queue failed");
		f->Render(frames);
		return f->voice.samples;
	};
	// The whole stream, at two output samples per decoded sample. Block sample 400 is decoded
	// sample 528, past the one-frame delay, and its 100 samples end in the second superframe.
	const auto        whole = play({0, encoded.size(), 0, 0, 1024}, 2048);
	Ngs2WaveformBlock block {};
	Check(Ngs2CalcWaveformBlock(&format, 400, 100, &block) == OK, "ATRAC9 block failed");
	// Past the 8 outputs that resample the block's 4 samples of zero history, it plays as the
	// whole stream.
	const auto part = play(block, 200);
	const auto from = whole.begin() + 2 * 528;
	Check(std::any_of(from, from + 200, [](float sample) { return sample != 0.0f; }) &&
	          std::equal(part.begin() + 8, part.end(), from + 8),
	      "a calculated ATRAC9 block did not play from its sample position");
}

void TestAtrac9WaveformJoining() {
	std::array<uint8_t, 192> encoded {};
	for (size_t i = 0; i < 4; ++i) {
		std::copy(ATRAC9_MONO_BLOCK.begin(), ATRAC9_MONO_BLOCK.end(),
		          encoded.begin() + i * ATRAC9_MONO_BLOCK.size());
		if (i != 0) encoded[i * ATRAC9_MONO_BLOCK.size()] |= 0x80;
	}
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		Fixture reference(24000, 1, rack);
		reference.voice.SetupSampler({NGS2_WAVEFORM_TYPE_ATRAC9, 1, 24000, 0xfe4005f0});
		reference.voice.state = Ngs2VoicePlayState::Playing;
		const Ngs2WaveformBlock whole {0, encoded.size(), 0, 0, 512, 0, 123};
		Check(reference.QueueBlocks(encoded.data(), &whole, 1, 0) == OK,
		      "compressed reference block could not be queued");
		reference.Render(1024);
		for (bool nojoin: {false, true}) {
			Fixture f(24000, 1, rack);
			f.SetCapacity(1);
			f.voice.SetupSampler({NGS2_WAVEFORM_TYPE_ATRAC9, 1, 24000, 0xfe4005f0});
			f.voice.state = Ngs2VoicePlayState::Playing;
			LoopCallbacks callbacks;
			f.voice.callback = reinterpret_cast<uintptr_t>(&RecordLoopCallback);
			f.voice.callback_data = reinterpret_cast<uintptr_t>(&callbacks);
			f.voice.callback_flags = 1;
			const Ngs2WaveformBlock first {0, 36, 0, 0, 512, 0, 123};
			const Ngs2WaveformBlock rest {36, encoded.size() - 36, 99, 99, 99, 0, 123};
			Check(f.QueueBlocks(encoded.data(), &first, 1, 1) == OK,
			      "compressed stream start could not be queued");
			const uint32_t flags = nojoin ? 0x12 : 2;
			// The capacity counts the added blocks before any of them joins.
			Check(f.QueueBlocks(encoded.data(), &rest, 1, flags) ==
			              static_cast<int32_t>(0x804a8054u) &&
			          f.voice.blocks.size() == 1 && f.voice.blocks.front().info.data_size == 36 &&
			          f.voice.accepts_blocks,
			      "a block added to a full stream was accepted or changed the stream");
			f.SetCapacity(2);
			Check(f.QueueBlocks(encoded.data(), &rest, 1, flags) == OK &&
			          f.voice.blocks.size() == (nojoin ? 2u : 1u),
			      "consecutive ONLY_DATA blocks did not follow the joining flag");
			f.Render(1024);
			Check(f.voice.samples == reference.voice.samples && f.voice.decoded_samples == 512 &&
			          f.voice.decoded_bytes == encoded.size() && f.voice.blocks.empty() &&
			          callbacks.events.size() == (nojoin ? 2u : 1u),
			      "compressed joining changed audio, progress, or block completion callbacks");
		}
		Fixture full(24000, 1, rack);
		full.SetCapacity(2);
		full.voice.SetupSampler({NGS2_WAVEFORM_TYPE_ATRAC9, 1, 24000, 0xfe4005f0});
		const Ngs2WaveformBlock initial[] = {{0, 36, 0, 0, 512}, {36, 36, 0, 0, 512}};
		const Ngs2WaveformBlock addition[] = {{72, 36}, {144, 48}};
		Check(full.QueueBlocks(encoded.data(), initial, 2, 1) == OK &&
		          full.QueueBlocks(encoded.data(), addition, 2, 2) ==
		              static_cast<int32_t>(0x804a8054u) &&
		          full.voice.blocks.size() == 2 && full.voice.blocks.back().info.data_size == 36 &&
		          full.voice.accepts_blocks,
		      "an addition beyond the free capacity extended or closed the stream");
	}
}

void TestWaveformReadAddress() {
	Fixture       f(48000, 2);
	f.system.option.num_grain_samples = 1;
	const int16_t pcm[] = {-100, -100, 8192, 4096, 16384, 8192};
	f.Queue(pcm, 2, 1, 2, 1);
	const auto next_data = [&]() {
		Ngs2SamplerVoiceState state {};
		Ngs2VoiceGetState(reinterpret_cast<uintptr_t>(&f.voice), &state.voice_state, sizeof(state));
		return state.waveform_data;
	};
	Check(next_data() == nullptr, "a played voice reported a read address before its first render");
	f.Render(1);
	Check(next_data() == pcm + 2, "read address did not advance by a stereo frame");
	f.Render(2);
	Check(next_data() == pcm, "read address did not wrap at a loop boundary");
	f.Render(3);
	Check(f.voice.blocks.empty() && next_data() == pcm + 6,
	      "starved read address did not preserve the consumed waveform end");
	f.Queue(pcm + 2, 2, 0);
	Check(next_data() == pcm + 2, "refilled read address retained the previous waveform end");
	f.Render(2);
	Check(next_data() == pcm + 6, "completed read address did not preserve waveform end");
	f.voice.SetupSampler({0x12, 2, 48000});
	Check(next_data() == nullptr, "setup retained an old waveform address");
}

struct CallbackEvent {
	Ngs2VoiceInternal* voice;
	uint32_t           event;
	uint32_t           calls = 0;
	uint32_t           trigger = 1;
};

void KYTY_SYSV_ABI ApplyCallbackEvent(const Ngs2VoiceCallbackInfo* info) {
	auto& context = *reinterpret_cast<CallbackEvent*>(info->data);
	if (++context.calls == context.trigger) {
		context.voice->SetEvent(context.event);
	}
}

void TestCallbackStopsConsumption() {
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		for (uint32_t event: {2u, 4u, 8u, 16u}) {
			Fixture       f(48000, 1, rack);
			const int16_t pcm[] = {8192, 16384};
			f.Queue(pcm, 1, 1);
			f.Queue(pcm + 1, 1, 1);
			CallbackEvent context {&f.voice, event};
			f.voice.callback       = reinterpret_cast<uintptr_t>(&ApplyCallbackEvent);
			f.voice.callback_data  = reinterpret_cast<uintptr_t>(&context);
			f.voice.callback_flags = 1;
			f.Render(2);
			Check(f.voice.state != Ngs2VoicePlayState::Playing && context.calls == 1,
			      "completion callback failed to interrupt playback");
			Check(f.voice.samples[0] == 0.0f && f.voice.samples[1] == 0.0f &&
			          f.voice.decoded_samples == 1 && f.voice.blocks.size() == 1 &&
			          f.voice.blocks.front().data_cursor == 0,
			      "callback pause/stop consumed the next queued block");
			if (event == 16) {
				f.voice.SetEvent(32);
				f.Render(4);
				Check(f.voice.samples == std::vector<float> {0, 0.25f, 0.5f, 0} &&
				          f.voice.decoded_samples == 2,
				      "callback pause failed to preserve queued audio for resume");
			}
		}
	}
}

void TestCallbackPauseDuringLargeStep() {
	Fixture       f(48000);
	const int16_t pcm[] = {8192, 16384, 24576, 4096};
	f.Queue(pcm, 1, 1);
	f.Queue(pcm + 1, 1, 1);
	f.Queue(pcm + 2, 2, 1);
	f.Pitch(2.5f);
	CallbackEvent context {&f.voice, 16};
	f.voice.callback       = reinterpret_cast<uintptr_t>(&ApplyCallbackEvent);
	f.voice.callback_data  = reinterpret_cast<uintptr_t>(&context);
	f.voice.callback_flags = 1;
	f.Render(2);
	Check(context.calls == 1 && f.voice.decoded_samples == 1 && f.voice.blocks.size() == 2,
	      "pause advanced across additional blocks in a large resampling step");
	f.voice.SetEvent(32);
	f.Render(2);
	Check(context.calls == 3 && f.voice.decoded_samples == 4 && f.voice.blocks.empty(),
	      "resume did not read on through the next short blocks");
}

struct CallbackReplacement {
	Fixture& fixture;
	bool setup;
	uint32_t trigger, calls = 0;
	const std::array<int16_t, 4> pcm {16384, 8192, 4096, 2048};
};

void KYTY_SYSV_ABI ReplaceCallbackSource(const Ngs2VoiceCallbackInfo* info) {
	auto& replacement = *reinterpret_cast<CallbackReplacement*>(info->data);
	if (++replacement.calls != replacement.trigger) {
		return;
	}
	auto& f = replacement.fixture;
	f.voice.callback_flags = 0;
	if (replacement.setup) {
		f.voice.SetupSampler({0x12, 1, 48000});
	}
	f.Queue(replacement.pcm.data(), 2, replacement.setup ? 0 : 4);
	f.voice.SetEvent(1);
}

void TestCallbackReplacesSource() {
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		for (bool setup: {false, true}) {
			for (uint32_t trigger: {1u, 2u}) {
				Fixture f(48000, 2, rack);
				f.system.option.num_grain_samples = 1;
				CallbackReplacement replacement {f, setup, trigger};
				const int16_t pcm[] = {8192, 4096};
				for (uint32_t i = 0; i < trigger; ++i) {
					f.Queue(pcm, 1, 1);
				}
				f.voice.callback = reinterpret_cast<uintptr_t>(&ReplaceCallbackSource);
				f.voice.callback_data = reinterpret_cast<uintptr_t>(&replacement);
				f.voice.callback_flags = 1;
				f.Render(4);
				Check(!f.voice.has_samples && f.voice.samples.size() == (setup ? 4u : 8u) &&
				          std::ranges::all_of(f.voice.samples, [](float value) { return value == 0; }) &&
				          f.voice.blocks.size() == 1 && f.voice.blocks.front().data_cursor == 0,
				      "callback source replacement used an old frame or channel layout");
				// PLAY restarted the history, so the new source plays 3 samples late.
				f.Render(6);
				const std::vector<float> expected =
				    setup ? std::vector<float> {0, 0, 0, 0.5f, 0.25f, 0}
				          : std::vector<float> {0, 0, 0, 0.5f, 0.125f, 0, 0, 0, 0, 0.25f, 0.0625f, 0};
				Check(f.voice.samples == expected && f.voice.state == Ngs2VoicePlayState::Empty,
				      "callback replacement failed to play the new source on the next render");
			}
		}
	}
}

void TestUpstreamCustomSamplerControls() {
	Fixture f(24000, 1, Ngs2RackType::CustomSampler);
	const int16_t pcm[] = {8192, 16384, 24576, 4096};
	f.Queue(pcm, 4, 1);
	// At half speed every other output is a source sample, the first one at output 6.
	f.Render(8);
	Check(f.voice.samples[6] == 0.25f, "custom sampler source rate was rejected");
	f.Queue(pcm + 2, 2, 4);
	Check(f.voice.blocks.size() == 1 &&
	          f.voice.blocks.front().data == reinterpret_cast<const uint8_t*>(pcm + 2),
	      "replacement blocks retained old data");
	f.Pitch(0.0f);
	f.Render(2);
	Check(f.voice.samples[0] == 0.5f && f.voice.samples[1] == 0.5f &&
	          f.voice.blocks.front().data_cursor == 0,
	      "zero custom sampler pitch advanced playback");
	f.Pitch(4.0f);
	f.Render(1);
	Check(f.voice.blocks.empty(), "custom sampler pitch did not advance playback");
}

void TestFilterTailDuringStarvation() {
	// A refill after starvation plays from its second sample without the lag: the reference plays
	// the samples the stream plays, its second impulse 3 samples early.
	Fixture reference(48000), stream(48000);
	SetLowPass(reference);
	SetLowPass(stream);
	std::vector<int16_t> pcm(128, 0), played(128, 0);
	pcm[0] = pcm[64] = played[0] = played[61] = 16384;
	reference.Queue(played.data(), 128, 1);
	reference.Render(128);
	stream.Queue(pcm.data(), 1, 1);
	stream.Render(1);
	Check(stream.voice.samples[0] == reference.voice.samples[0], "initial filter sample differs");
	stream.Render(63);
	Check(stream.voice.has_samples, "starved filter tail was not available for routing");
	for (size_t i = 0; i < 63; ++i) {
		Check(std::abs(stream.voice.samples[i] - reference.voice.samples[i + 1]) < 1e-7f,
		      "filter tail changed at a starvation/grain boundary");
	}
	stream.Queue(pcm.data() + 63, 64, 1);
	stream.Render(64);
	for (size_t i = 0; i < 64; ++i) {
		Check(std::abs(stream.voice.samples[i] - reference.voice.samples[i + 64]) < 1e-7f,
		      "refilled stream reused stale filter history");
	}
	stream.Render(8192);
	stream.Render(32);
	Check(!stream.voice.has_samples && !stream.voice.filters[0].HasTail(),
	      "fully decayed filter kept a silent stream active");
}

// Queues `frames` mono floats as one block.
void QueueFloats(Fixture& f, const float* data, uint32_t frames, uint32_t flags) {
	const Ngs2WaveformBlock block {0, frames * sizeof(float), 0, 0, frames, 0, 0};
	Check(f.QueueBlocks(data, &block, 1, flags) == OK, "float block queue failed");
}

std::vector<float> Ramp(uint32_t frames) {
	std::vector<float> ramp(frames);
	std::iota(ramp.begin(), ramp.end(), 1.0f);
	return ramp;
}

float Bits(uint32_t value) {
	return std::bit_cast<float>(value);
}

// The first `count` outputs of the last grain.
std::vector<float> Head(const Fixture& f, uint32_t count) {
	return {f.voice.samples.begin(), f.voice.samples.begin() + count};
}

// A starved grain keeps only the samples its window read past its advance, so a refill does not
// go on seamlessly: without history its first sample is never played.
void TestResamplerStarvation() {
	const auto ramp = Ramp(1000);
	for (auto rack: {Ngs2RackType::Sampler, Ngs2RackType::CustomSampler}) {
		struct Case {
			float              ratio;
			uint32_t           first;
			std::vector<float> starved, refilled;
		};
		// The grain that runs short and the first grain after the rest is queued: at the system
		// rate 100 samples keep no history and the refill drops sample 101; 126 keep 2, one of
		// which plays in the empty grain, and the refill drops sample 127.
		const Case cases[] = {
		    {1.0f, 100, {62, 63, 64, 65, 66, 67}, {102, 103, 104, 105, 106, 107}},
		    {1.0f, 126, {62, 63, 64, 65, 66, 67}, {128, 129, 130, 131, 132, 133}},
		    {0.73f,
		     100,
		     {Bits(0x4232e000), Bits(0x4235ca00), Bits(0x4238b601), Bits(0x423ba200),
		      Bits(0x423e8e01), Bits(0x42417800)},
		     {Bits(0x42cc4fff), Bits(0x42cdc500), Bits(0x42cf3b00), Bits(0x42d0b100),
		      Bits(0x42d22701), Bits(0x42d39c00)}}};
		for (const auto& c: cases) {
			Fixture f(48000, 1, rack, 0x18);
			QueueFloats(f, ramp.data(), c.first, 1);
			f.Pitch(c.ratio);
			f.Render(64);
			f.Render(64);
			Check(Head(f, 6) == c.starved && f.voice.state == Ngs2VoicePlayState::Playing,
			      "a grain before starvation lost samples");
			f.Render(64);
			Check(f.voice.history_samples == 0 && f.voice.state == Ngs2VoicePlayState::Playing,
			      "a starved grain kept samples it did not read");
			const Ngs2WaveformBlock rest {c.first * sizeof(float), 600 * sizeof(float), 0, 0,
			                              600, 0, 0};
			Check(f.QueueBlocks(ramp.data(), &rest, 1, 1) == OK, "refill queue failed");
			f.Render(64);
			Check(Head(f, 6) == c.refilled, "a refill after starvation played seamlessly");
		}
		// An empty grain plays the kept samples and then silence.
		Fixture idle(48000, 1, rack, 0x18);
		QueueFloats(idle, ramp.data(), 126, 1);
		idle.Render(64);
		idle.Render(64);
		idle.Render(64);
		Check(idle.voice.has_samples && idle.voice.samples[0] == 126 &&
		          std::all_of(idle.voice.samples.begin() + 1, idle.voice.samples.end(),
		                      [](float s) { return s == 0.0f; }),
		      "a starved grain did not play its kept samples");
		idle.Render(64);
		Check(!idle.voice.has_samples, "starved stream produced audio without a filter");
	}
}

// The 4-tap table interpolates in 512 phases between the middle samples of a 4-sample window,
// each product and sum rounded to float in the order (x0 t0 + x1 t1) + (x2 t2 + x3 t3).
void TestResamplerKernel() {
	// An impulse at half speed and at 1.5 times the system rate.
	const auto impulse = [](uint32_t rate, float ratio, uint32_t count) {
		Fixture               f(rate, 1, Ngs2RackType::Sampler, 0x18);
		std::array<float, 64> data {1.0f};
		QueueFloats(f, data.data(), 64, 0);
		f.Pitch(ratio);
		f.Render(64);
		return Head(f, count);
	};
	const float tap = Bits(0xbcf876cd), half = Bits(0x3f07c3b6);
	Check(impulse(24000, 1.0f, 12) ==
	              std::vector<float> {0, 0, 0, tap, 0, half, 1, half, 0, tap, 0, 0} &&
	          impulse(48000, 1.5f, 8) == std::vector<float> {0, tap, 1, tap, 0, 0, 0, 0},
	      "an impulse did not resample through the 4-tap table");
	// A stereo ramp at 44.1 kHz: the phase carries across grains, channels resample alike.
	Fixture            ramp(48000, 2, Ngs2RackType::Sampler, 0x18);
	std::vector<float> stereo(600);
	for (uint32_t i = 0; i < 300; ++i) {
		stereo[i * 2]     = float(i + 1);
		stereo[i * 2 + 1] = -float(i + 1);
	}
	const Ngs2WaveformBlock block {0, stereo.size() * sizeof(float), 0, 0, 300, 0, 0};
	Check(ramp.QueueBlocks(stereo.data(), &block, 1, 0) == OK, "stereo ramp queue failed");
	ramp.Pitch(0.91875f);
	ramp.Render(64);
	const std::vector<float> first {0,
	                                0,
	                                Bits(0xbd4c5287),
	                                Bits(0x3f405849),
	                                Bits(0x3fd64000),
	                                Bits(0x4025e000),
	                                Bits(0x4060c001),
	                                Bits(0x408dc000),
	                                Bits(0x40ab3000),
	                                Bits(0x40c89000),
	                                Bits(0x40e5f000),
	                                Bits(0x4101b000)};
	Check(Head(ramp, 12) == first && ramp.voice.resample_phase == 0x3300 &&
	          std::equal(ramp.voice.samples.begin(), ramp.voice.samples.begin() + 64,
	                     ramp.voice.samples.begin() + 64, [](float l, float r) { return r == -l; }),
	      "a 44.1 kHz ramp did not resample through the 4-tap table");
	ramp.Render(64);
	Check(Head(ramp, 4) == std::vector<float> {Bits(0x42633001), Bits(0x4266dbff),
	                                           Bits(0x426a8801), Bits(0x426e3600)} &&
	          ramp.voice.resample_phase == 0x2600,
	      "the resampling phase did not carry across grains");
	// Back at the system rate with a phase left, the voice goes on interpolating.
	ramp.Pitch(1.0f);
	ramp.Render(64);
	Check(Head(ramp, 4) == std::vector<float> {115.59375f, 116.59375f, 117.59375f, 118.59375f},
	      "the system rate copied the source at a phase between samples");
}

// The output lags the source by 3 samples: setup and every PLAY start the history with 4 zero
// samples, CLEAR keeps it. At the system rate and phase 0 the source is copied exactly.
void TestResamplerHistory() {
	Fixture f(48000, 1, Ngs2RackType::Sampler, 0x18);
	auto    ramp = Ramp(8);
	ramp[2]      = std::numeric_limits<float>::infinity();
	QueueFloats(f, ramp.data(), 8, 1);
	f.Render(8);
	Check(f.voice.samples ==
	          std::vector<float> {0, 0, 0, 1, 2, std::numeric_limits<float>::infinity(), 4, 5},
	      "the system rate did not copy the source 3 samples late");
	// CLEAR keeps the last 4 samples read, so 3 of the old source play first.
	const auto second = Ramp(64);
	const auto next   = Ramp(200);
	const Ngs2WaveformBlock replacement {100 * sizeof(float), 64 * sizeof(float), 0, 0, 64, 0, 0};
	Check(f.QueueBlocks(next.data(), &replacement, 1, 5) == OK, "CLEAR failed");
	f.Render(4);
	Check(f.voice.samples == std::vector<float> {6, 7, 8, 101},
	      "CLEAR restarted the resampler history");
	// PLAY restarts it, also on a playing voice.
	f.voice.SetEvent(1);
	f.Render(4);
	Check(Head(f, 3) == std::vector<float> {0, 0, 0} && f.voice.resample_phase == 0,
	      "PLAY kept the resampler history");
	// Setup restarts the phase, history and pitch.
	f.Pitch(0.91875f);
	f.Render(4);
	Check(f.voice.resample_phase != 0, "a pitch below the system rate left no phase");
	f.voice.SetupSampler({0x18, 1, 48000});
	f.voice.state = Ngs2VoicePlayState::Playing;
	QueueFloats(f, second.data(), 64, 0);
	f.Render(4);
	Check(f.voice.samples == std::vector<float> {0, 0, 0, 1} && f.voice.resample_phase == 0,
	      "setup kept the resampler phase, history or pitch");
}

// A closed list ends in the first grain whose read runs short; the last samples play out first if
// they fall in that grain.
void TestResamplerEnd() {
	const auto ramp = Ramp(128);
	// Data that ends exactly with a grain's read plays its last 3 samples in the next grain.
	Fixture exact(48000, 1, Ngs2RackType::Sampler, 0x18);
	QueueFloats(exact, ramp.data(), 128, 0);
	exact.Render(64);
	exact.Render(64);
	Check(exact.voice.state == Ngs2VoicePlayState::Playing && exact.voice.blocks.empty(),
	      "a voice ended in the grain that read its last sample");
	exact.Render(64);
	Check(exact.voice.state == Ngs2VoicePlayState::Empty &&
	          Head(exact, 5) == std::vector<float> {126, 127, 128, 0, 0},
	      "a voice did not play its last 3 samples in the grain it ended");
	// One sample short of that, the grain that reads the last sample ends the voice before its
	// last 2 samples play.
	Fixture cut(48000, 1, Ngs2RackType::Sampler, 0x18);
	QueueFloats(cut, ramp.data(), 127, 0);
	cut.Render(64);
	cut.Render(64);
	Check(cut.voice.state == Ngs2VoicePlayState::Empty && cut.voice.samples.back() == 125,
	      "a voice did not end in the grain its read ran short");
	// At half speed the end rings through the outer taps.
	Fixture half(24000, 1, Ngs2RackType::Sampler, 0x18);
	QueueFloats(half, ramp.data(), 100, 0);
	for (uint32_t grain = 0; grain < 4; ++grain) {
		Check(half.voice.state == Ngs2VoicePlayState::Playing, "a half-speed voice ended early");
		half.Render(64);
	}
	const std::vector<float> tail {94,  Bits(0x42bcffff), 95,  95.5f, 96, 96.5f, 97, 97.5f,
	                               98,  98.5f,            99,  Bits(0x42cd206e), 100,
	                               Bits(0x42481f0e),      0,   Bits(0xc0421cd0)};
	Check(half.voice.state == Ngs2VoicePlayState::Empty && Head(half, 16) == tail &&
	          std::all_of(half.voice.samples.begin() + 16, half.voice.samples.end(),
	                      [](float s) { return s == 0.0f; }),
	      "a half-speed voice did not ring out its end through the outer taps");
}

void TestFiniteFilterTail() {
	// A voice ends in the grain its data runs out, filtered, and its filter tail ends with it.
	Fixture f(48000);
	SetLowPass(f);
	const int16_t impulse = 16384;
	f.Queue(&impulse, 1, 0);
	f.Render(4);
	Check(f.voice.state == Ngs2VoicePlayState::Empty && f.voice.samples[3] != 0,
	      "a finite voice did not end with its last grain filtered");
	f.Render(4);
	Check(!f.voice.has_samples, "a finished voice kept its filter tail");
}

} // namespace

int main() {
	TestProgressDrivenWaveformRing();
	TestStereoPan();
	TestWaveformQueueCapacity();
	TestWaveformRingReuse();
	TestAtrac9Vibration();
	TestAtrac9Discrete();
	TestPcm16RenderOutput();
	TestInt16Conversion();
	TestMasteringVoicesShareOutput();
	TestPatchToRackHandle();
	TestMasteringGainRamp();
	TestMasteringLfeDesignRate();
	TestMasteringLfeFilter();
	TestMasteringLimiter();
	TestMasteringPeakMeters();
	TestMasteringDownmix();
	TestMasteringMonoStereoConversion();
	TestMasteringUntypedConversions();
	TestMasteringMatrixSpill();
	TestMasteringOutputRange();
	TestVoiceCommandIndexes();
	TestRenderBufferChecks();
	TestFailedRender();
	TestRenderBufferWrites();
	TestMasteringControlErrors();
	TestMasteringRackOptionRanges();
	TestMasteringVoiceState();
	TestRackGetVoiceHandleErrors();
	TestSystemDestroy();
	TestUserLocks();
	TestReverbDryLevel();
	TestReverbMaskAndLevels();
	TestReverbRoomFilter();
	TestReverbLifecycleAndDecayRange();
	TestReverbTail();
	TestGeomStereoPlacement();
	TestGeomDoppler();
	TestGeomRolloffAndFlags();
	TestCustomMasteringChannelMixer();
	TestCustomMasteringOutputModule();
	TestCustomVoiceStateCapacity();
	TestSubmixerSetupAndRouting();
	TestCustomSideChainUserFx();
	TestWaveformBlockGeometry();
	TestResamplerStarvation();
	TestSamplerReuseResetsRouting();
	TestDeferredSamplerSetup();
	TestDeferredSamplerSetupIgnoresUninitializedFormat();
	TestSamplerSetupGuard();
	TestLoopCallbacksAndExit(Ngs2RackType::Sampler);
	TestLoopCallbacksAndExit(Ngs2RackType::CustomSampler);
	TestAtrac9Looping();
	TestAtrac9WaveformJoining();
	TestAtrac9CalculatedBlockPlayback();
	TestWaveformReadAddress();
	TestFilterTailDuringStarvation();
	TestFiniteFilterTail();
	TestFilterHistoryAndChannels();
	TestFilterControlLayout();
	TestFilterDesigns();
	TestFilterRecurrence();
	TestFilterLocations();
	TestUpstreamCustomSamplerControls();
	TestCallbackStopsConsumption();
	TestCallbackPauseDuringLargeStep();
	TestCallbackReplacesSource();
	TestStreamingResample();
	TestResamplerKernel();
	TestResamplerHistory();
	TestResamplerEnd();
	TestPitchLoopAndSkip();
	TestPitchClamps();
	TestStarvationAndPause();
	TestPcmByteUnitStreaming();
	TestPcmSkipAcrossBlocks();
	TestPcmSkipPlaysAndDataOnlyBlocks();
	TestPcmBlocksEndWithTheirData();
	TestPcmWaveformTypes();
	TestParseAtrac9Headers();
	TestParseWaveformErrors();
	TestPcmFrameGather();
	TestDecodedDataSizeAndEmptyBlockCallbacks();
	TestMonoRateAndRouting();
	TestDefaultMatrix();
	TestMatrixOutputChannels();
	TestCustomPcmStillPlays();
	TestClearReopensClosedList();
	TestBlockCallbackLayout();
	TestCancelKeepsOnlyTheFrontBlock();
	TestWaveformBlockAdditionErrors();
	TestSetupQuery();
	TestPortInfo();
	TestPlayStateBeforeRender();
	TestIdleVoiceStateReadsZero();
	TestSamplerVoiceStateSizes();
	TestStatePublication();
	TestStopThenPlayBeforeRender();
	std::puts("Ngs2SamplerTests: all cases passed");
}
