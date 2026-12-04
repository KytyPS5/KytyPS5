#include "libs/dialog.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

namespace Loader::Timer {
double GetTimeMs() {
	return 0.0;
}
} // namespace Loader::Timer

namespace {
namespace Save = Libs::Dialog::SaveDataDialog;

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
constexpr const char* NULL_DEVICE = "NUL";
#else
constexpr const char* NULL_DEVICE = "/dev/null";
#endif

struct BaseParam {
	uint64_t size;
	uint8_t  reserved[36];
	uint32_t magic;
};

struct Items {
	int32_t     user_id;
	uint32_t    pad0;
	const void* title_id;
	const void* dir_names;
	uint32_t    dir_names_num;
	uint32_t    pad1;
	const void* new_item;
	int32_t     focus_pos;
	uint32_t    pad2;
	const void* focus_dir_name;
	int32_t     item_style;
	uint8_t     reserved[36];
};

struct UserMessage {
	int32_t     button_type;
	int32_t     message_type;
	const char* message;
	uint8_t     reserved[32];
};

struct Param {
	BaseParam    base;
	int32_t      size;
	int32_t      mode;
	int32_t      display_type;
	uint32_t     pad0;
	void*        animation;
	Items*       items;
	UserMessage* user_message;
	void*        system_message;
	void*        error_code;
	void*        progress_bar;
	void*        user_data;
	void*        option;
	void*        wizard;
	uint8_t      reserved[16];
};

static_assert(sizeof(BaseParam) == 48);
static_assert(sizeof(Items) == 96);
static_assert(sizeof(Param) == 152);
static_assert(offsetof(Param, items) == 72);
static_assert(offsetof(Param, user_data) == 112);

bool CheckLatestStatus(const char* stage) {
	const int updated = Save::SaveDataDialogUpdateStatus();
	const int current = Save::SaveDataDialogGetStatus();
	if (updated != current) {
		std::fprintf(stderr,
		             "SaveDataDialogTests: %s: UpdateStatus returned %d but the current "
		             "status is %d\n",
		             stage, updated, current);
		return false;
	}
	return true;
}

bool CheckStatus(int actual, int expected, const char* stage) {
	if (actual != expected) {
		std::fprintf(stderr, "SaveDataDialogTests: %s: expected %d, got %d\n", stage, expected,
		             actual);
		return false;
	}
	return true;
}

bool TestRunningThenFinished(Param& param) {
	bool passed = CheckStatus(Save::SaveDataDialogOpen(&param), 0, "Open");
	for (int poll = 0; poll < 3; ++poll) {
		passed =
		    CheckStatus(Save::SaveDataDialogGetStatus(), 2, "peek before first update") && passed;
	}
	passed = CheckStatus(Save::SaveDataDialogUpdateStatus(), 2, "first update") && passed;
	for (int poll = 0; poll < 3; ++poll) {
		passed =
		    CheckStatus(Save::SaveDataDialogGetStatus(), 2, "peek after first update") && passed;
	}
	passed = CheckStatus(Save::SaveDataDialogUpdateStatus(), 3, "second update") && passed;
	passed = CheckStatus(Save::SaveDataDialogGetStatus(), 3, "finished peek") && passed;
	passed = CheckStatus(Save::SaveDataDialogUpdateStatus(), 3, "finished update") && passed;
	return passed;
}

bool TestCloseAndReset(Param& param) {
	bool passed = CheckStatus(Save::SaveDataDialogOpen(&param), 0, "Open before Close");
	passed =
	    CheckStatus(Save::SaveDataDialogClose(nullptr), 0, "Close before first poll") && passed;
	passed = CheckStatus(Save::SaveDataDialogUpdateStatus(), 3, "poll after Close") && passed;
	passed = CheckStatus(Save::SaveDataDialogGetStatus(), 3, "peek after Close") && passed;
	passed = TestRunningThenFinished(param) && passed;

	passed = CheckStatus(Save::SaveDataDialogOpen(&param), 0, "Open before Terminate") && passed;
	passed = CheckStatus(Save::SaveDataDialogUpdateStatus(), 2, "poll before Terminate") && passed;
	passed = CheckStatus(Save::SaveDataDialogTerminate(), 0, "Terminate while running") && passed;
	passed = CheckStatus(Save::SaveDataDialogGetStatus(), 0, "peek after Terminate") && passed;
	passed = CheckStatus(Save::SaveDataDialogUpdateStatus(), 0, "poll after Terminate") && passed;
	passed = CheckStatus(Save::SaveDataDialogInitialize(), 0, "reinitialize") && passed;
	passed = CheckStatus(Save::SaveDataDialogUpdateStatus(), 1, "initialized update") && passed;
	passed = TestRunningThenFinished(param) && passed;
	return passed;
}

struct MsgUserMessage {
	int32_t     button_type;
	uint32_t    pad;
	const char* msg;
	void*       buttons_param;
	uint8_t     reserved[24];
};

struct MsgParam {
	BaseParam       base;
	uint64_t        size;
	int32_t         mode;
	uint32_t        pad0;
	MsgUserMessage* user_msg_param;
	void*           prog_bar_param;
	void*           sys_msg_param;
	int32_t         user_id;
	uint8_t         reserved[40];
	uint32_t        pad1;
};

static_assert(offsetof(MsgParam, mode) == 0x38);
static_assert(offsetof(MsgParam, user_msg_param) == 0x40);
static_assert(offsetof(MsgUserMessage, msg) == 8);

bool CheckText(const MsgParam* param, const char* expected, const char* stage) {
	const auto text = Libs::Dialog::MsgDialog::UserMessageText(param);
	if (text != expected) {
		std::fprintf(stderr, "SaveDataDialogTests: %s: expected \"%s\", got \"%s\"\n", stage,
		             expected, text.c_str());
		return false;
	}
	return true;
}

bool CheckOpenOutput(const MsgParam& param, const std::filesystem::path& console, const std::string& text,
                     const char* stage) {
	if (std::freopen(console.string().c_str(), "wb", stdout) == nullptr ||
	    Libs::Dialog::MsgDialog::MsgDialogOpen(&param) != 0) {
		std::fprintf(stderr, "SaveDataDialogTests: %s: MsgDialogOpen did not run\n", stage);
		return false;
	}
	std::fflush(stdout);
	std::ifstream     file(console, std::ios::binary);
	const std::string output {std::istreambuf_iterator<char>(file), {}};
	const std::string line = "Message dialog: " + text + (text.empty() ? "" : "\n");
	if ((output.find(line) != std::string::npos) == text.empty()) {
		std::fprintf(stderr, "SaveDataDialogTests: %s: console output \"%s\"\n", stage,
		             output.c_str());
		return false;
	}
	return true;
}

std::filesystem::path CreateCaptureFolder() {
	const auto folder = [](auto count) {
		return std::filesystem::temp_directory_path() / ("kyty_msg_dialog_" + std::to_string(count));
	};
	auto count = std::chrono::steady_clock::now().time_since_epoch().count();
	while (!std::filesystem::create_directory(folder(count))) {
		++count;
	}
	return folder(count);
}

bool TestMsgDialogUserText() {
	constexpr int32_t mode_user_msg     = 1;
	constexpr int32_t mode_progress_bar = 2;
	const auto        folder            = CreateCaptureFolder();
	const auto        console           = folder / "console.txt";
	MsgUserMessage    user {};
	user.msg = "Unable to launch: missing base entitlement.";
	MsgParam param {};
	param.size           = sizeof(MsgParam);
	param.mode           = mode_user_msg;
	param.user_msg_param = &user;
	bool passed          = CheckText(&param, user.msg, "user message");
	passed               = CheckOpenOutput(param, console, user.msg, "user message") && passed;
	passed               = CheckText(nullptr, "", "null dialog param") && passed;
	param.mode           = mode_progress_bar;
	passed               = CheckText(&param, "", "progress bar mode") && passed;
	passed               = CheckOpenOutput(param, console, "", "progress bar mode") && passed;
	param.mode           = mode_user_msg;
	user.msg             = nullptr;
	passed               = CheckText(&param, "", "null message") && passed;
	param.user_msg_param = nullptr;
	passed               = CheckText(&param, "", "null user message param") && passed;
	std::freopen(NULL_DEVICE, "wb", stdout);
	std::filesystem::remove_all(folder);
	return passed;
}
} // namespace

int main(int argc, char** argv) {
	const bool consistency_only = argc == 2 && std::strcmp(argv[1], "--consistency-only") == 0;
	if (argc != 1 && !consistency_only) {
		std::fprintf(stderr, "usage: SaveDataDialogTests [--consistency-only]\n");
		return 2;
	}
	Items items {};
	items.user_id       = 1000;
	items.dir_names_num = 1; // No save-data information is displayed with a null dir_names.
	UserMessage message {};
	message.message = "Status polling";
	Param param {};
	param.base.size = sizeof(BaseParam);
	param.base.magic =
	    static_cast<uint32_t>(0xc0d1a109u + reinterpret_cast<uintptr_t>(&param.base));
	param.size         = sizeof(Param);
	param.mode         = 2; // USER_MSG
	param.display_type = 1; // SAVE
	param.items        = &items;
	param.user_message = &message;

	if (Libs::Dialog::CommonDialog::CommonDialogInitialize() != 0 ||
	    Save::SaveDataDialogInitialize() != 0) {
		return 2;
	}
	bool passed = CheckLatestStatus("initialized");
	if (Save::SaveDataDialogOpen(&param) != 0) {
		return 2;
	}
	passed = CheckLatestStatus("first poll after Open") && passed;
	passed = CheckLatestStatus("second poll after Open") && passed;
	if (!consistency_only) {
		passed = TestRunningThenFinished(param) && passed;
		passed = TestCloseAndReset(param) && passed;
	}
	Save::SaveDataDialogTerminate();
	passed = CheckLatestStatus("terminated") && passed;
	passed = (consistency_only || TestMsgDialogUserText()) && passed;
	return passed ? 0 : 1;
}
