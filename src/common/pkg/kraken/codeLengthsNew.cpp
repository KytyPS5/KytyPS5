// Original work for KytyPS5 (independent Kraken research track).
// No code from ooz, pkg-to-anyps5, PS5PCEM, LibProsperoPKG or any GPL-3.0
// licensed source was read, copied, ported or adapted.

#include "common/pkg/kraken/codeLengthsNew.h"

#include "common/pkg/packageError.h"

#include <string>

namespace Common::Pkg::Kraken {

namespace {

[[noreturn]] void Corrupt(const char* message) {
    PkgFail(PkgError::Corrupt, message);
}

std::string HexByte(size_t value) {
    constexpr char kDigits[] = "0123456789abcdef";
    std::string out = "0x";
    out.push_back(kDigits[(value >> 4) & 0x0Fu]);
    out.push_back(kDigits[value & 0x0Fu]);
    return out;
}

} // namespace

size_t AbsoluteBitPos(const ForwardBitReader& bits) {
    // Refill() preloads whole bytes into the 64-bit window; the number of bits
    // already consumed is therefore bytes pulled in minus bits still unused.
    return bits.BytePos() * 8 - bits.BitsBuffered();
}

std::string FormatBitPosition(size_t absoluteBit) {
    return "byte " + std::to_string(absoluteBit / 8) + " (" +
           HexByte(absoluteBit / 8) + "), bit " +
           std::to_string(absoluteBit % 8) + ", absolute bit " +
           std::to_string(absoluteBit);
}

std::string NewFormProbe::Describe() const {
    std::string out = "new-form code lengths unsupported at ";
    out += FormatBitPosition(stopBit);
    out += "; decoded so far: section started at " +
           FormatBitPosition(sectionStartBit);
    if (selectorRead) {
        out += ", form selector = ";
        out += (form == CodeLengthForm::NewGolomb) ? "NewGolomb" : "OldRunLength";
    } else {
        out += ", no form selector consumed";
    }
    out += "; stop reason: ";
    out += stopReason;
    return out;
}

EntropyArrayHeaderInfo ReadEntropyArrayHeader(ForwardBitReader& bits) {
    EntropyArrayHeaderInfo info;
    info.codeLengthStartBit = AbsoluteBitPos(bits);

    uint32_t first = 0;
    if (!bits.Take(8, first)) {
        Corrupt("entropy array header truncated");
    }
    info.firstByte = static_cast<uint8_t>(first);
    info.type = static_cast<uint8_t>((first >> 4) & 0x07u);

    // Project convention: bit 7 set = compact/short, clear = long. This is the
    // same selector sense used by entropyArray.cpp for stored arrays, and is
    // NOT claimed as a recovered format fact (docs §8.8 leaves placement
    // open). Only the documented header SIZE depends on it.
    const bool shortForm = (first & 0x80u) != 0;
    info.longForm = !shortForm;

    switch (info.type) {
        case 0: // Stored / raw: 2-byte short header, 3-byte long header.
            info.headerBytes = shortForm ? 2u : 3u;
            info.hasCodeLengths = false;
            break;
        case 2: // Huffman, 2-way: 3-byte compact, 5-byte long.
        case 4: // Huffman, 4-way: same header sizes.
            info.headerBytes = shortForm ? 3u : 5u;
            info.hasCodeLengths = true;
            break;
        default:
            PkgFail(PkgError::UnsupportedCompression,
                    "entropy array type " + std::to_string(info.type) +
                    " is unsupported here");
    }

    // Skip the remaining header bytes without interpreting their length
    // fields. The reader is byte-aligned at an array boundary, so whole-byte
    // skips keep the following code-length section byte-aligned as well.
    for (size_t i = 1; i < info.headerBytes; ++i) {
        uint32_t skipped = 0;
        if (!bits.Take(8, skipped)) {
            Corrupt("entropy array header truncated while skipping header");
        }
    }

    info.codeLengthStartBit = AbsoluteBitPos(bits);
    return info;
}

std::vector<uint8_t> ParseCodeLengthSection(ForwardBitReader& bits, size_t count,
                                            NewFormProbe* probe) {
    NewFormProbe local;
    if (probe == nullptr) {
        probe = &local;
    }

    probe->sectionStartBit = AbsoluteBitPos(bits);
    probe->form = CodeLengthForm::NewGolomb;
    probe->stopBit = probe->sectionStartBit;
    probe->stopReason = "";

    CodeLengthForm form = CodeLengthForm::NewGolomb;
    if (!ReadCodeLengthForm(bits, form)) {
        Corrupt("code-length form selector truncated");
    }
    probe->selectorRead = true;
    probe->form = form;
    probe->stopBit = AbsoluteBitPos(bits);

    if (form == CodeLengthForm::OldRunLength) {
        // Old run-length form is fully implemented in huffmanTables.cpp.
        // Reuse it verbatim: no duplicate table semantics here.
        std::vector<uint8_t> out;
        ParseCodeLengths(bits, form, count, out);
        return out;
    }

    // New form: the Rice parameter width/position, the fluff presence signal,
    // the fluff/range counts and the alphabet size are all open questions in
    // docs/pkg-kraken-format.md (§4.4, §8.9). Consume nothing beyond the
    // selector and report the exact stopping position instead of guessing a
    // single code length.
    //
    // Observed on the TABS target (comp=282, flags=0x2, evenComp=282, seed
    // 8B, control 0x80/count 0): array0 at byte 0x09 is 0x20 (Huffman2, long
    // 5-byte header 0x09..0x0d), so the code-length section starts at byte
    // 0x0e bit 0. Its selector bit (0x51 & 1) is 1 => NewGolomb; this code
    // stops at byte 0x0e (14), bit 1, absolute bit 113. Bytes 0x0e..0x119 are
    // all present in the vector, so the blocker is semantic, not truncation;
    // the bit7->3/5-byte header mapping is this project's own convention
    // (docs §8.8 leaves the Huffman bit placement open).
    probe->stopReason =
        "Rice parameter, fluff/range tables, alphabet size and signal bit "
        "are not recoverable from the legal sources; no bits guessed";
    PkgFail(PkgError::UnsupportedCompression, probe->Describe());
}

void ParseNewFormHeader(ForwardBitReader& bits) {
    NewFormProbe probe;
    probe.sectionStartBit = AbsoluteBitPos(bits);
    probe.stopBit = probe.sectionStartBit;

    // Ensure() may only refill the reader's internal window; it consumes no
    // bits from the logical stream.
    if (!bits.Ensure(8)) {
        Corrupt("new-form code-length header truncated");
    }

    // Do not Consume() or Peek() any bits: every field meaning is UNKNOWN.
    probe.stopReason =
        "new-form header bit layout unknown (Rice parameter, fluff/range "
        "counts, alphabet size, signal bit); no bits guessed";
    PkgFail(PkgError::UnsupportedCompression, probe.Describe());
}

void ParseNewFormHeader(ForwardBitReader& bits, NewFormParams& params) {
    params.headerBitOffset = AbsoluteBitPos(bits);
    // All other fields stay at their neutral placeholders: inventing values
    // for UNKNOWN fields would turn a diagnostic into a false format claim.
    ParseNewFormHeader(bits);
}

} // namespace Common::Pkg::Kraken
