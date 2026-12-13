#pragma once

#include <string_view>
#include <vector>

namespace Common {

[[nodiscard]] std::vector<const char*> ScriptFonts(std::string_view locale);

} // namespace Common
