#include "common/pkg/kraken/storedArraysDecode.h"

namespace Common::Pkg::Kraken {
namespace {

[[noreturn]] void Corrupt(const char* message)
{
    PkgFail(PkgError::Corrupt, message);
}

} // namespace

// Decodes one stored array whose declared length is authoritative (no
// expected count).  Returns bytes consumed including the header.
std::size_t DecodeStoredArrayDeclared(std::span<const uint8_t> input,
                                      std::vector<uint8_t>& out)
{
    if (input.empty()) {
        Corrupt("stored array is empty");
    }
    const uint8_t first = input[0];
    if (((first >> 4) & 0x7) != 0) {
        Corrupt("stored array has a non-stored entropy type");
    }
    std::size_t header = 0;
    std::size_t length = 0;
    if ((first & 0x80) != 0) {
        if (input.size() < 2) {
            Corrupt("short-form stored array truncated");
        }
        length = (static_cast<std::size_t>(first & 0x0F) << 8) | input[1];
        header = 2;
    } else {
        if (input.size() < 3) {
            Corrupt("long-form stored array truncated");
        }
        length = (static_cast<std::size_t>(input[0]) << 16) |
                 (static_cast<std::size_t>(input[1]) << 8) |
                 static_cast<std::size_t>(input[2]);
        length &= 0x3FFFF;
        header = 3;
    }
    if (input.size() < header + length) {
        Corrupt("stored array overruns input");
    }
    out.assign(input.begin() + static_cast<std::ptrdiff_t>(header),
               input.begin() + static_cast<std::ptrdiff_t>(header + length));
    return header + length;
}

std::size_t DecodeStoredArray(std::span<const uint8_t> input, std::size_t want,
                              std::vector<uint8_t>& out)
{
    if (input.empty()) {
        Corrupt("stored array is empty");
    }

    const uint8_t first = input[0];
    if (((first >> 4) & 0x7) != 0) {
        Corrupt("stored array has a non-stored entropy type");
    }

    std::size_t header = 0;
    std::size_t length = 0;
    if ((first & 0x80) != 0) {
        // Short form: 12-bit source length in the first two bytes.
        if (input.size() < 2) {
            Corrupt("short-form stored array truncated");
        }
        length = (static_cast<std::size_t>(first & 0x0F) << 8) | input[1];
        header = 2;
    } else {
        // Long form: 18-bit length in a 3-byte header.
        if (input.size() < 3) {
            Corrupt("long-form stored array truncated");
        }
        length = (static_cast<std::size_t>(input[0]) << 16) |
                 (static_cast<std::size_t>(input[1]) << 8) |
                 static_cast<std::size_t>(input[2]);
        length &= 0x3FFFF;
        header = 3;
    }

    if (length != want) {
        Corrupt("stored array size mismatch");
    }
    if (input.size() < header + length) {
        Corrupt("stored array overruns input");
    }

    out.assign(input.begin() + static_cast<std::ptrdiff_t>(header),
               input.begin() + static_cast<std::ptrdiff_t>(header + length));
    return header + length;
}

StoredArraysResult DecodeStoredArrays(std::span<const uint8_t> payload)
{
    if (payload.size() < kTrailingEnd) {
        Corrupt("target payload is shorter than the observed trailing region");
    }

    StoredArraysResult result;

    struct ArraySpec {
        std::size_t begin;
        std::size_t end;
        std::size_t want;
        std::vector<uint8_t>* out;
    };
    const ArraySpec specs[] = {
        {kCmdBegin,  kCmdEnd,  kCmdCount,  &result.cmd},
        {kOffsBegin, kOffsEnd, kOffsCount, &result.offs},
        {kLenBegin,  kLenEnd,  kLenCount,  &result.len},
    };

    for (const ArraySpec& spec : specs) {
        const std::size_t range = spec.end - spec.begin;
        const std::span<const uint8_t> window =
            payload.subspan(spec.begin, range);
        const std::size_t consumed = DecodeStoredArray(window, spec.want, *spec.out);
        if (consumed != range) {
            Corrupt("stored array did not consume its whole byte range");
        }
    }

    result.trailing = payload.subspan(kTrailingBegin,
                                      kTrailingEnd - kTrailingBegin);
    return result;
}

StoredArraysResult DecodeStoredArraysChained(std::span<const uint8_t> payload,
                                             std::size_t begin)
{
    StoredArraysResult result;
    std::size_t cursor = begin;
    std::vector<uint8_t>* const targets[] = {&result.cmd, &result.offs,
                                             &result.len};
    for (std::vector<uint8_t>* target : targets) {
        if (cursor >= payload.size()) {
            Corrupt("stored array chain runs past the payload");
        }
        const std::span<const uint8_t> window = payload.subspan(cursor);
        const std::size_t consumed = DecodeStoredArrayDeclared(window, *target);
        if (consumed == 0 || cursor + consumed > payload.size()) {
            Corrupt("stored array chain runs past the payload");
        }
        cursor += consumed;
    }
    result.trailing = payload.subspan(cursor);
    return result;
}

} // namespace Common::Pkg::Kraken
