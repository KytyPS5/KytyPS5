#include "libs/guestPrintf.h"
#include "libs/vaContext.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

constexpr char Untouched = '#';
constexpr size_t BufferSize = 12;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "GuestPrintfTests: failed: %s\n", text);
    std::abort();
  }
}

int Snprintf(char *destination, size_t size, const char *format,
             uint64_t argument) {
  alignas(16) Libs::VaContext context{};
  context.reg_save_area.gp[0] = reinterpret_cast<uint64_t>(destination);
  context.reg_save_area.gp[1] = size;
  context.reg_save_area.gp[2] = reinterpret_cast<uint64_t>(format);
  context.reg_save_area.gp[3] = argument;
  context.va_list.reg_save_area = &context.reg_save_area;
  context.va_list.gp_offset = offsetof(Libs::VaRegSave, gp);
  context.va_list.fp_offset = offsetof(Libs::VaRegSave, fp);
  return Libs::GetGuestSnprintfCtxFunc()(&context);
}

void TestWritten(size_t size, const char *format, uint64_t argument,
                 int length, std::string_view expected, const char *text) {
  std::array<char, BufferSize> buffer;
  buffer.fill(Untouched);
  Check(Snprintf(buffer.data(), size, format, argument) == length, text);
  Check(std::string_view(buffer.data(), buffer.size()) == expected, text);
}

} // namespace

int main() {
  using namespace std::string_view_literals;
  TestWritten(BufferSize, "abc%d", 7, 4, "abc7\0#######"sv, "output that fits");
  TestWritten(5, "abc%d", 7, 4, "abc7\0#######"sv,
              "output that fills the buffer");
  TestWritten(4, "abc%d", 7, 4, "abc\0########"sv,
              "output one character too long");
  TestWritten(1, "abc%d", 7, 4, "\0###########"sv,
              "a buffer for the terminator only");
  TestWritten(0, "abc%d", 7, 4, "############"sv, "a buffer of size 0");
  TestWritten(BufferSize, "a%cb", 0, 3, "a\0b\0########"sv,
              "output after a NUL character");
  Check(Snprintf(nullptr, 0, "abc%d", 7) == 4, "a null buffer of size 0");
  std::puts("GuestPrintfTests: ok");
  return 0;
}
