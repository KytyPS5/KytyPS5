#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <cstddef>
#include <cstdint>

namespace Loader::X64InstructionEmulator {

[[nodiscard]] bool TryEmulate(void* native_context);
// Completes a faulting load into EAX with `value` and resumes after it.
void CompleteLoad(void* native_context, size_t length, uint32_t value);
// Completes a faulting instruction that only loads or compares memory, with the bytes `read` gives,
// and resumes after it. Returns false, with nothing changed, for others or when `read` fails.
[[nodiscard]] bool TryEmulateLoad(void* native_context, uint64_t fault_address,
                                  bool (*read)(uint64_t address, void* data, uint64_t size));

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
