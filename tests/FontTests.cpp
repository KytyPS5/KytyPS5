#include "common/abi.h"
#include "common/emulatorConfig.h"
#include "common/stringUtils.h"
#include "common/systemFonts.h"
#include "loader/symbolDatabase.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <vector>

namespace Libs {
void InitFont_1(Loader::SymbolDatabase* symbols);
} // namespace Libs

namespace {

struct GlyphDetail {
	uint16_t    detail_id;
	uint16_t    reserved;
	uint16_t    form_options;
	uint8_t     glyph_form;
	uint8_t     metrics_form;
	const void* memory;
	void*       reserved2;
	void*       reserved1;
};

struct GlyphOutline {
	int16_t  contours_count;
	int16_t  points_count;
	uint32_t flags;
	float (*points)[2];
	uint8_t*  point_tags;
	uint16_t* contour_indexes;
};

struct GlyphMetrics {
	float width;
	float height;
	float horizontal_bearing_x;
	float horizontal_bearing_y;
	float horizontal_advance;
	float vertical[3];
};

TEST(Font, GlyphRefersOutlineOnlyForOutlineGlyphs) {
	std::ifstream              file(KYTY_NOTO_SANS_DIR "/NotoSans-Regular.ttf", std::ios::binary);
	const std::vector<uint8_t> data {std::istreambuf_iterator<char>(file), {}};
	ASSERT_FALSE(data.empty());

	Loader::SymbolDatabase symbols;
	Libs::InitFont_1(&symbols);
	const auto find = [&](const char* nid) {
		return symbols.FindByNid(nid, Loader::SymbolType::Func)->vaddr;
	};
	const auto open_memory =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, const void*, uint32_t, const void*, void**)>(
	        find("KXUpebrFk1U"));
	const auto set_scale =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, float, float)>(find("N1EBMeGhf7E"));
	const auto get_metrics =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, uint32_t, GlyphMetrics*)>(find("L97d+3OgMlE"));
	const auto generate =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, uint32_t, const GlyphDetail*, void**)>(
	        find("C-4Qw5Srlyw"));
	const auto refers_outline =
	    reinterpret_cast<const GlyphOutline*(KYTY_SYSV_ABI*)(void*)>(find("R1T4i+DOhNY"));

	void* font = nullptr;
	ASSERT_EQ(open_memory(nullptr, data.data(), static_cast<uint32_t>(data.size()), nullptr, &font),
	          0);
	ASSERT_EQ(set_scale(font, 48.0f, 64.0f), 0);

	const GlyphDetail outline_detail {0x0fd3, 0, 0, 1, 1};
	const GlyphDetail private_detail {0x0fd3, 0, 0, 0, 0};
	void*             l_glyph       = nullptr;
	void*             o_glyph       = nullptr;
	void*             null_glyph    = nullptr;
	void*             private_glyph = nullptr;
	ASSERT_EQ(generate(font, 'L', &outline_detail, &l_glyph), 0);
	ASSERT_EQ(generate(font, 'O', &outline_detail, &o_glyph), 0);
	ASSERT_EQ(generate(font, 'L', nullptr, &null_glyph), 0);
	ASSERT_EQ(generate(font, 'L', &private_detail, &private_glyph), 0);

	// L is one contour of six on-curve corners, without its start point repeated.
	const auto* l = refers_outline(l_glyph);
	ASSERT_NE(l, nullptr);
	EXPECT_EQ(l->flags, 0u);
	ASSERT_EQ(l->contours_count, 1);
	ASSERT_EQ(l->points_count, 6);
	EXPECT_EQ(l->contour_indexes[0], 5);
	EXPECT_TRUE(std::all_of(l->point_tags, l->point_tags + 6, [](uint8_t t) { return t == 1; }));

	// Pixels with y up from the baseline origin: the corners span the glyph's metrics box.
	GlyphMetrics metrics {};
	ASSERT_EQ(get_metrics(font, 'L', &metrics), 0);
	const auto [min_x, max_x] = std::minmax_element(
	    l->points, l->points + 6, [](const auto& a, const auto& b) { return a[0] < b[0]; });
	const auto [min_y, max_y] = std::minmax_element(
	    l->points, l->points + 6, [](const auto& a, const auto& b) { return a[1] < b[1]; });
	EXPECT_FLOAT_EQ((*min_x)[0], metrics.horizontal_bearing_x);
	EXPECT_FLOAT_EQ((*max_y)[1], metrics.horizontal_bearing_y);
	EXPECT_FLOAT_EQ((*max_x)[0] - (*min_x)[0], metrics.width);
	EXPECT_FLOAT_EQ((*max_y)[1] - (*min_y)[1], metrics.height);

	// O is two curved contours that start on-curve and do not repeat their start point.
	const auto* o = refers_outline(o_glyph);
	ASSERT_NE(o, nullptr);
	ASSERT_EQ(o->contours_count, 2);
	EXPECT_LT(o->contour_indexes[0], o->contour_indexes[1]);
	EXPECT_EQ(o->contour_indexes[1], o->points_count - 1);
	EXPECT_NE(std::find(o->point_tags, o->point_tags + o->points_count, 0),
	          o->point_tags + o->points_count);
	const int begins[] = {0, o->contour_indexes[0] + 1};
	for (int c = 0; c < 2; c++) {
		const auto& first = o->points[begins[c]];
		const auto& last  = o->points[o->contour_indexes[c]];
		EXPECT_EQ(o->point_tags[begins[c]], 1);
		EXPECT_FALSE(first[0] == last[0] && first[1] == last[1]);
	}

	EXPECT_EQ(refers_outline(null_glyph), nullptr);
	EXPECT_EQ(refers_outline(private_glyph), nullptr);
	EXPECT_EQ(refers_outline(&metrics), nullptr);
}

TEST(Font, NullHandleAndCharacterAreRejected) {
	constexpr int FONT_ERROR_INVALID_PARAMETER   = static_cast<int>(0x80460002u);
	constexpr int FONT_ERROR_INVALID_FONT_HANDLE = static_cast<int>(0x80460005u);

	Loader::SymbolDatabase symbols;
	Libs::InitFont_1(&symbols);
	const auto find = [&](const char* nid) {
		return symbols.FindByNid(nid, Loader::SymbolType::Func)->vaddr;
	};
	const auto close_font = reinterpret_cast<int(KYTY_SYSV_ABI*)(void*)>(find("vzHs3C8lWJk"));
	const auto bidi_level =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(const void*, int*)>(find("6DFUkCwQLa8"));

	EXPECT_EQ(close_font(nullptr), FONT_ERROR_INVALID_FONT_HANDLE);
	int level = -1;
	EXPECT_EQ(bidi_level(&level, nullptr), FONT_ERROR_INVALID_PARAMETER);
	EXPECT_EQ(bidi_level(nullptr, &level), FONT_ERROR_INVALID_PARAMETER);
	EXPECT_EQ(level, 0);
}

TEST(Font, BrokenGameFontsAreRejected) {
	constexpr int FONT_ERROR_NO_SUPPORT_CODE = static_cast<int>(0x80460041u);

	Loader::SymbolDatabase symbols;
	Libs::InitFont_1(&symbols);
	const auto open_memory =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, const void*, uint32_t, const void*, void**)>(
	        symbols.FindByNid("KXUpebrFk1U", Loader::SymbolType::Func)->vaddr);
	const auto get_kerning =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, uint32_t, uint32_t, float*)>(
	        symbols.FindByNid("sDuhHGNhHvE", Loader::SymbolType::Func)->vaddr);

	void* font = nullptr;
	for (const uint8_t offset: {0x10, 0x7f, 0xff}) {
		const uint8_t collection[16] = {'t', 't', 'c', 'f', 0, 1, 0, 0, 0, 0, 0, 1, offset};
		EXPECT_EQ(open_memory(nullptr, collection, sizeof(collection), nullptr, &font), 0);
	}

	std::ifstream        file(KYTY_NOTO_SANS_DIR "/NotoSans-Regular.ttf", std::ios::binary);
	std::vector<uint8_t> data {std::istreambuf_iterator<char>(file), {}};
	const uint8_t        ascii_group[] = {0, 0, 0, 0x20, 0, 0, 0, 0x7e, 0, 0, 0, 3};
	const auto           group         = std::search(data.begin(), data.end(), std::begin(ascii_group),
	                                                 std::end(ascii_group));
	ASSERT_NE(group, data.end());
	const auto kerning_result = [&](std::array<uint8_t, 4> first_glyph, uint32_t left,
	                                uint32_t right) {
		std::copy(first_glyph.begin(), first_glyph.end(), group + 8);
		EXPECT_EQ(
		    open_memory(nullptr, data.data(), static_cast<uint32_t>(data.size()), nullptr, &font),
		    0);
		float kerning[4] {};
		return get_kerning(font, left, right, kerning);
	};
	EXPECT_EQ(kerning_result({0xff, 0xff, 0xff, 0xe1}, 'A', 'B'), 0);
	EXPECT_EQ(kerning_result({0xff, 0xff, 0xff, 0xe1}, '?', '?'), FONT_ERROR_NO_SUPPORT_CODE);
	EXPECT_EQ(kerning_result({0, 0, 0xff, 0}, 'A', 'B'), FONT_ERROR_NO_SUPPORT_CODE);
}

TEST(Font, SystemFontDrawsOtherScripts) {
	constexpr int      FONT_ERROR_NO_SUPPORT_CODE = static_cast<int>(0x80460041u);
	constexpr uint32_t SYSTEM_FONT_SET            = 0x18070044u;
	constexpr uint32_t OPEN_MODE                  = 1u;
	constexpr uint32_t HIRAGANA_A                 = 0x3042u;
	constexpr float    EM_SIZE                    = 48.0f;

	std::error_code error;
	const auto      fonts = Common::ScriptFonts("ja-JP");
	if (std::none_of(fonts.begin(), fonts.end(), [&](const char* path) {
		    return std::filesystem::is_regular_file(path, error);
	    })) {
		GTEST_SKIP() << "no Japanese font is installed";
	}
	std::ifstream              file(KYTY_NOTO_SANS_DIR "/NotoSans-Regular.ttf", std::ios::binary);
	const std::vector<uint8_t> data {std::istreambuf_iterator<char>(file), {}};
	Config::Initialize();

	Loader::SymbolDatabase symbols;
	Libs::InitFont_1(&symbols);
	const auto find = [&](const char* nid) {
		return symbols.FindByNid(nid, Loader::SymbolType::Func)->vaddr;
	};
	const auto open_set =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, uint32_t, uint32_t, const void*, void**)>(
	        find("cKYtVmeSTcw"));
	const auto open_memory =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, const void*, uint32_t, const void*, void**)>(
	        find("KXUpebrFk1U"));
	const auto set_scale =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, float, float)>(find("N1EBMeGhf7E"));
	const auto get_metrics =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, uint32_t, GlyphMetrics*)>(find("L97d+3OgMlE"));
	const auto get_kerning =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, uint32_t, uint32_t, float*)>(
	        find("sDuhHGNhHvE"));
	const auto generate =
	    reinterpret_cast<int(KYTY_SYSV_ABI*)(void*, uint32_t, const GlyphDetail*, void**)>(
	        find("C-4Qw5Srlyw"));
	const auto refers_outline =
	    reinterpret_cast<const GlyphOutline*(KYTY_SYSV_ABI*)(void*)>(find("R1T4i+DOhNY"));

	void* system_font = nullptr;
	void* game_font   = nullptr;
	ASSERT_EQ(open_set(nullptr, SYSTEM_FONT_SET, OPEN_MODE, nullptr, &system_font), 0);
	ASSERT_EQ(open_memory(nullptr, data.data(), static_cast<uint32_t>(data.size()), nullptr,
	                      &game_font),
	          0);
	const auto draws_question_mark = [&](void* font) {
		const GlyphDetail outline_detail {0x0fd3, 0, 0, 1, 1};
		void*             kana     = nullptr;
		void*             question = nullptr;
		EXPECT_EQ(set_scale(font, EM_SIZE, EM_SIZE), 0);
		EXPECT_EQ(generate(font, HIRAGANA_A, &outline_detail, &kana), 0);
		EXPECT_EQ(generate(font, '?', &outline_detail, &question), 0);
		const auto* drawn    = refers_outline(kana);
		const auto* fallback = refers_outline(question);
		EXPECT_GT(drawn->points_count, 0);
		return drawn->points_count == fallback->points_count;
	};
	EXPECT_FALSE(draws_question_mark(system_font));
	EXPECT_TRUE(draws_question_mark(game_font));

	GlyphMetrics metrics {};
	EXPECT_EQ(get_metrics(system_font, HIRAGANA_A, &metrics), 0);
	EXPECT_FLOAT_EQ(metrics.horizontal_advance, EM_SIZE);

	float kerning[4] {};
	EXPECT_EQ(get_kerning(system_font, 'A', HIRAGANA_A, kerning), 0);
	EXPECT_EQ(get_kerning(game_font, 'A', HIRAGANA_A, kerning), FONT_ERROR_NO_SUPPORT_CODE);
	Config::Shutdown();
}

} // namespace

int main(int argc, char** argv) {
	testing::InitGoogleTest(&argc, argv);
	const auto assets = Common::PathFromUtf8(SDL_GetBasePath()) / "assets" / "fonts";
	std::filesystem::create_directories(assets);
	std::filesystem::copy_file(KYTY_NOTO_SANS_DIR "/NotoSans-Regular.ttf",
	                           assets / "NotoSans-Regular.ttf",
	                           std::filesystem::copy_options::overwrite_existing);
	return RUN_ALL_TESTS();
}
