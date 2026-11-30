#ifndef KYTY_COMMON_PKG_KRAKEN_CHUNK_DECODE_H_
#define KYTY_COMMON_PKG_KRAKEN_CHUNK_DECODE_H_

// Original work for KytyPS5 (independent Kraken research track, integration
// stage).
// SPDX-License-Identifier: GPL-2.0-only
// Designed from docs/pkg-kraken-format.md plus original design decisions.
// No code from ooz, SharpEmu, pkg-to-anyps5, PS5PCEM or LibProsperoPKG was
// read, copied, ported or adapted. No reference-decoder output bytes are
// embedded here; the verified TABS target geometry is used only to identify a
// PENDING case that this stage must refuse rather than guess at.
//
// Composition seam for one header-stripped inner-image Kraken block. All
// placement information comes from the caller (NAPS-derived sizes/flags),
// never from bytes inside the payload. This stage composes the read-only
// framing, stored-chunk and entropy-array stages: framing supplies geometry,
// storedChunk handles sparse / verbatim / bare-entropy decoding, and
// entropyArray is the transitive bare-array dispatcher. A chunk that actually
// needs newLZ is reported as UnsupportedCompression *with its geometry*; no
// bitstream bytes are interpreted and no match is attempted.

#include "common/pkg/packageError.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Common::Pkg::Kraken {

// Decodes one logical block into a freshly allocated buffer of exactly
// `uncompSize` bytes.
//
//   `payload`    - exactly the stored bytes for the block (the on-disk comp);
//                  an empty span denotes a sparse block.
//   `uncompSize` - logical output size from the NAPS record.
//   `flags`      - kde_predictor | (shuffle_idx << 4); low nibble is chunk 0,
//                  high nibble chunk 1, bit 0x40 the chunk-1 restart bit.
//   `evenComp`   - stored length of chunk 0 (the EvenComp split point).
//
// Verified paths, in order:
//   - sparse: empty payload, result is zero-filled;
//   - verbatim: a chunk's stored length equals its output length, copied
//     regardless of the newLZ bit;
//   - bare entropy array: dispatched through DecodeEntropyArray.
//
// For *any* chunk whose newLZ flag is set and whose stored length differs from
// its output length, this function throws PkgError::UnsupportedCompression.
// The message carries the full framing geometry (comp, uncomp, flags,
// evenComp, split, per-chunk comps/flags and restart) so the block is
// identifiable without decoding a single bitstream byte. PkgError::Corrupt is
// reserved for inconsistent geometry or array sizes.
std::vector<uint8_t> DecodeChunk(std::span<const uint8_t> payload,
                                 uint32_t uncompSize, uint32_t flags,
                                 uint32_t evenComp);

} // namespace Common::Pkg::Kraken

#endif /* KYTY_COMMON_PKG_KRAKEN_CHUNK_DECODE_H_ */
