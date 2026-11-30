#include "emulator.h"

#include "common/abi.h"
#include "common/archive.h"
#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/pkg/overlayArchiveReader.h"
#include "common/pkg/overlayIdentity.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/ps5Package.h"
#include "common/profiler.h"
#include "common/singleton.h"
#include "common/stringUtils.h"
#include "common/subsystems.h"
#include "common/systemInfo.h"
#include "common/threads.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/presentation/window.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "kytyGitVersion.h"
#include "libs/agc.h"
#include "libs/audio.h"
#include "libs/controller.h"
#include "libs/libs.h"
#include "libs/network.h"
#include "loader/additionalContent.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <cstdlib>
#include <filesystem>
#include <thread>

namespace Emulator {

static void PrintSystemInfo() {
	const Common::SystemInfo info = Common::GetSystemInfo();

#if defined(__APPLE__)
	static constexpr auto platform_name = "macOS";
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static constexpr auto platform_name = "Windows";
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	static constexpr auto platform_name = "Linux";
#else
	static constexpr auto platform_name = "Unknown";
#endif

	LOGF("Build\n"
	     "  version: %s\n\n"
	     "Host\n"
	     "  os:      %s\n"
	     "  cpu:     %s\n"
	     "  threads: %u\n\n",
	     KYTY_BUILD_LABEL, platform_name, info.ProcessorName.c_str(),
	     std::thread::hardware_concurrency());
}

static void KytyClose() {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	rt->Clear();

	LOGF("done!\n");

	Common::Subsystems::EmergencyShutdownActive();
}

static void MountOrCreateDir(const std::filesystem::path& dir, const std::string& point) {
	if (!Common::File::IsDirectoryExisting(dir)) {
		Common::File::CreateDirectories(dir);
	}

	EXIT_NOT_IMPLEMENTED(!Common::File::IsDirectoryExisting(dir));

	Libs::LibKernel::FileSystem::Mount(dir, point);
	auto dir_text = Common::PathToString(dir);
	LOGF("Mounted %s -> %s\n", point.c_str(), dir_text.c_str());
}

static void MountSandboxDirs() {
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) {
		title_id = "UNKNOWN";
	}

	MountOrCreateDir("_DownloadData/" + title_id, "/download0");
	MountOrCreateDir("_TempData/" + title_id, "/temp0");
	MountOrCreateDir("_TempData/" + title_id, "/temp");
}

static void Init(const Config::ConfigOptions& cfg, const std::filesystem::path& param_json,
                 Common::Subsystems& subsystems) {
	EXIT_IF(!Common::Thread::IsMainThread());

	subsystems.Initialize<Config::Lifecycle>();
	Config::Load(cfg);
	subsystems.Initialize<Log::Lifecycle>();

	if (Common::File::IsFileExisting(param_json)) {
		Loader::SystemContentLoadParamSfo(param_json);
	}
	if (cfg.splash_enabled) {
		Libs::Graphics::InitializeSplashScreen(param_json.parent_path());
	}

	// Initialization order is explicit; destruction is automatic and reversed.
	subsystems.Initialize<Libs::LibKernel::PthreadLifecycle>();
	subsystems.Initialize<Profiler::Lifecycle>();
	subsystems.Initialize<Libs::Network::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::Memory::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::FileSystem::Lifecycle>();
	subsystems.Initialize<Libs::Controller::Lifecycle>();
	subsystems.Initialize<Libs::Audio::Lifecycle>();
	subsystems.Initialize<Libs::Graphics::Lifecycle>();
}

static void LoadElf(const std::filesystem::path& elf, bool dbg_print_reloc = false,
                    const std::filesystem::path& save_name = {}) {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	auto* program = rt->LoadProgram(
	    Libs::LibKernel::FileSystem::GetRealFilename(Common::PathToGenericString(elf)));

	if (dbg_print_reloc) {
		program->dbg_print_reloc = true;
	}

	if (!save_name.empty()) {
		rt->SaveProgram(program, Libs::LibKernel::FileSystem::GetRealFilename(
		                             Common::PathToGenericString(save_name)));
	}
}

static void Execute(const std::filesystem::path& game_patch) {
	std::thread([game_patch] {
		Common::Singleton<Loader::RuntimeLinker>::Instance()->Execute(game_patch);
	}).detach();
	Libs::Graphics::WindowRun();
	std::quick_exit(0);
}

void Run(const RunOptions& options) {
	if (options.app0_dir.empty()) {
		EXIT("app0 directory is required\n");
	}

	if (options.elf.empty()) {
		EXIT("ELF is required\n");
	}

	const auto         param_json = options.app0_dir / "sce_sys" / "param.json";
	Common::Subsystems subsystems(true);
	Init(options.config, param_json, subsystems);

	PrintSystemInfo();
	std::string title_id;
	Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id);
	if (title_id.empty()) {
		std::string content_id;
		if (Loader::SystemContentParamSfoGetString("CONTENT_ID", &content_id) &&
		    content_id.size() == 36 && content_id[6] == '-' && content_id[16] == '_') {
			title_id = content_id.substr(7, 9);
		}
	}
	if (!title_id.empty()) {
		Log::WriteToConsoleAndLog(fmt::format("Title ID: {}\n", title_id));
	}

	int ok = atexit(KytyClose);
	EXIT_NOT_IMPLEMENTED(ok != 0);

	// Guest threads are still running, so skip KytyClose() and only flush emergency state.
	ok = at_quick_exit(Common::Subsystems::EmergencyShutdownActive);
	EXIT_NOT_IMPLEMENTED(ok != 0);

	// /hostapp mounts the same folder writable.
	// When --update is supplied, mount the registered overlay (update wins over
	// base) instead of the base folder directly. Both packages stay untouched.
	std::filesystem::path app0_mount = options.app0_dir;
	std::shared_ptr<Common::ArchiveReader> overlay_holder;
	if (!options.update_pkg.empty()) {
		if (!Common::IsArchivePath(options.app0_dir)) {
			EXIT(" --update requires --game to be an archive (.pkg/.zar), got a directory\n");
		}
		if (!Common::File::IsFileExisting(options.update_pkg)) {
			EXIT(" --update package not found\n");
		}
		// A base and an update must belong to the same title.  The check uses the
		// non-throwing metadata helper so the emulator entry point keeps building
		// without C++ exceptions.
		{
			std::string base_title;
			std::string update_title;
			const auto base_path = Common::GetArchiveHostPath(options.app0_dir);
			if (Common::Pkg::Ps5Package::TryReadTitleId(base_path, base_title) &&
			    Common::Pkg::Ps5Package::TryReadTitleId(options.update_pkg, update_title) &&
			    !Common::Pkg::Ps5Package::TitleIdsMatch(base_title, update_title)) {
				EXIT(" --update is not compatible with --game: title '%s' does not match '%s'\n",
				     update_title.c_str(), base_title.c_str());
			}
		}
		auto identity = Common::Pkg::OverlayIdentity::Make(
		    Common::GetArchiveHostPath(options.app0_dir), options.update_pkg);
		auto base_reader = Common::OpenArchive(options.app0_dir);
		auto update_reader = Common::OpenArchive(options.update_pkg);
		if (!base_reader) {
			EXIT(" base package cannot be mounted (unsupported or corrupt; see log)\n");
		}
		if (!update_reader) {
			EXIT(" update package cannot be mounted (unsupported or corrupt; see log)\n");
		}
		// TODO: validate title/content association here once PS5 update metadata
		// semantics are confirmed against real fixtures. Mismatches must be
		// rejected, never silently mounted.
		auto overlay = Common::Pkg::OverlayArchiveReader::FromReaders(
		    std::move(identity), {update_reader, base_reader});
		if (!overlay) {
			EXIT(" failed to construct base/update overlay\n");
		}
		const auto overlay_path = overlay->Identity().ToOverlayPath();
		Common::Pkg::OverlayIdentity::RegisterOverlay(
		    overlay->Identity().Fingerprint(), overlay);
		LOGF("Mounted overlay %s over base %s + update %s\n",
		     Common::PathToString(overlay_path).c_str(),
		     Common::PathToString(options.app0_dir).c_str(),
		     Common::PathToString(options.update_pkg).c_str());
		app0_mount = overlay_path;
		overlay_holder = std::move(overlay);
	}
	Libs::LibKernel::FileSystem::Mount(app0_mount, "/app0", true);
	Libs::LibKernel::FileSystem::Mount(options.app0_dir, "/hostapp");

	MountSandboxDirs();

	Loader::AddContentLoad(options.addcont_dir, options.addcont, title_id);
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();
	Libs::InitAll(rt->Symbols());

	LoadElf(options.elf);

	Execute(options.game_patch);
}

} // namespace Emulator
