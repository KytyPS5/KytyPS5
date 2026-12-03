#include "common/abi.h"
#include "common/common.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

namespace Libs {

LIB_NAME("FontFt", "FontFt");

namespace FontFt {

// sceFontSelectLibraryFt/sceFontSelectRendererFt return a pointer to a
// selection descriptor: { u32 reserved, u32 object_size }. The library
// selection describes a 0x38-byte object, the renderer one a 0x100-byte
// object, matching the layout used by SharpEmu.
struct SelectionState {
	uint32_t reserved;
	uint32_t object_size;
};
static_assert(sizeof(SelectionState) == 8);

void* KYTY_SYSV_ABI FontSelectLibraryFt(int value) {
	PRINT_NAME();

	static SelectionState s_selection {};
	(void)value;
	s_selection.reserved    = 0;
	s_selection.object_size = 0x38;

	return &s_selection;
}

void* KYTY_SYSV_ABI FontSelectRendererFt(int value) {
	PRINT_NAME();

	static SelectionState s_selection {};
	(void)value;
	s_selection.reserved    = 0;
	s_selection.object_size = 0x100;

	return &s_selection;
}

} // namespace FontFt

LIB_DEFINE(InitFontFt_1) {
	LIB_FUNC("oM+XCzVG3oM", FontFt::FontSelectLibraryFt);
	LIB_FUNC("Xx974EW-QFY", FontFt::FontSelectRendererFt);
}

} // namespace Libs
