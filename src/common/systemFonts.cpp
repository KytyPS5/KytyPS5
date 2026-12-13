#include "common/systemFonts.h"

namespace Common {

namespace {

struct ScriptFont {
	std::string_view locale;
	const char*      path;
};

constexpr std::string_view CJK = "cjk";

constexpr ScriptFont SCRIPT_FONTS[] = {
    {"ja-JP", "C:/Windows/Fonts/meiryo.ttc"},
    {"ja-JP", "C:/Windows/Fonts/YuGothM.ttc"},
    {"ja-JP", "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"},
    {"zh-Hans", "C:/Windows/Fonts/msyh.ttc"},
    {"zh-Hans", "/System/Library/Fonts/PingFang.ttc"},
    {"zh-Hant", "C:/Windows/Fonts/msjh.ttc"},
    {"zh-Hant", "/System/Library/Fonts/PingFang.ttc"},
    {"ko-KR", "C:/Windows/Fonts/malgun.ttf"},
    {"ko-KR", "/System/Library/Fonts/AppleSDGothicNeo.ttc"},
    {CJK, "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"},
    {CJK, "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"},
    {CJK, "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"},
    {"th-TH", "C:/Windows/Fonts/leelawui.ttf"},
    {"th-TH", "C:/Windows/Fonts/tahoma.ttf"},
    {"th-TH", "/System/Library/Fonts/Supplemental/Ayuthaya.ttf"},
    {"th-TH", "/usr/share/fonts/truetype/tlwg/Garuda.ttf"},
    {"th-TH", "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"},
    {"th-TH", "/usr/share/fonts/noto/NotoSansThai-Regular.ttf"},
    {"ar-AE", "C:/Windows/Fonts/tahoma.ttf"},
    {"ar-AE", "/System/Library/Fonts/Supplemental/Arial.ttf"},
    {"ar-AE", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"},
    {"ar-AE", "/usr/share/fonts/TTF/DejaVuSans.ttf"},
    {"ar-AE", "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"},
    {"ar-AE", "/usr/share/fonts/noto/NotoSansArabic-Regular.ttf"},
};

} // namespace

std::vector<const char*> ScriptFonts(std::string_view locale) {
	const bool cjk = locale == "ja-JP" || locale == "ko-KR" || locale.starts_with("zh-");

	std::vector<const char*> paths;
	for (const auto& font: SCRIPT_FONTS) {
		if (locale.empty() || font.locale == locale || (cjk && font.locale == CJK)) {
			paths.push_back(font.path);
		}
	}
	return paths;
}

} // namespace Common
