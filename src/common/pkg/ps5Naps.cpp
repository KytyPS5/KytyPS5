#include "common/pkg/ps5Naps.h"

#include "common/pkg/packageError.h"

#include <algorithm>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

namespace Common::Pkg {

namespace {

constexpr int HeaderSize = 16;
constexpr int OuterStride = 8;
constexpr int ShuffleStride = 8;
constexpr int FileOffsetStride = 6;
constexpr int U2cStride = 10;
constexpr int CblockStride = 9;

uint64_t ReadU64LE(const uint8_t* data) {
	uint64_t value = 0;
	for (int i = 7; i >= 0; --i) {
		value = (value << 8) | data[i];
	}
	return value;
}

int64_t ClampToLong(uint64_t value) {
	return value > static_cast<uint64_t>(INT64_MAX) ? INT64_MAX : static_cast<int64_t>(value);
}

int64_t AlignUp(int64_t value, int64_t alignment) {
	return (value + alignment - 1) / alignment * alignment;
}

std::string Hex(int64_t value) {
	std::ostringstream out;
	out << "0x" << std::uppercase << std::hex << value;
	return out.str();
}

} // namespace

int64_t NapsCblock::RunOnDisk(const NapsCblock& first) const {
	return (static_cast<int64_t>(coffsetStart256K / 2) * Ps5Naps::UblockSize) + first.coffsetMod;
}

NapsCounts Ps5Naps::DecodeHeader(const std::vector<uint8_t>& blob) {
	if (blob.size() < HeaderSize) {
		PkgFail(PkgError::Corrupt, "The NAPS header is truncated.");
	}
	const uint64_t w0 = ReadU64LE(blob.data());
	const uint64_t w1 = ReadU64LE(blob.data() + 8);
	NapsCounts counts;
	counts.numFiles = static_cast<uint32_t>(w0 & 0xFF'FFFF) + 1;
	counts.compressionType = static_cast<uint8_t>((w0 >> 24) & 3);
	counts.numKeys = static_cast<uint32_t>((w0 >> 26) & 3) + 1;
	counts.numShuffle = static_cast<uint32_t>((w0 >> 28) & 0xF);
	counts.numUblocks = static_cast<uint32_t>((w0 >> 32) & 0xFF'FFFF);
	counts.numOuterBlocks = static_cast<uint32_t>(w1 & 0xFF'FFFF);
	counts.numCblockInfo = static_cast<uint32_t>((w1 >> 24) & 0xFF'FFFF) + 2;
	return counts;
}

NapsCblock Ps5Naps::DecodeCblock(const std::vector<uint8_t>& blob, size_t at) {
	if (at > blob.size() || blob.size() - at < static_cast<size_t>(CblockStride)) {
		PkgFail(PkgError::Corrupt, "A NAPS CblockInfo record is truncated.");
	}
	const uint8_t* raw = blob.data() + at;
	const uint64_t lo = ReadU64LE(raw);
	const uint64_t hi = raw[8];
	NapsCblock record;
	record.coffsetMod = static_cast<uint32_t>(lo & 0x3FFFF);
	if (((lo >> 18) & 1) == 0) {
		record.clenEvenMinus1 = static_cast<uint32_t>((lo >> 38) & 0x1FFFF);
		record.kdePredictor = static_cast<uint8_t>((lo >> 56) & 7);
		record.shuffleIdx = static_cast<uint8_t>((lo >> 59) & 0xF);
		return record;
	}
	record.isRunBase = true;
	record.coffsetStart256K = static_cast<uint32_t>(
	    ((lo >> 49) & 0x7FFF) | ((hi & 0x1FF) << 15));
	return record;
}

std::vector<NapsCblock> Ps5Naps::ReadCblocks(const std::vector<uint8_t>& blob, int64_t start,
                                            uint32_t count, int64_t imageSize) {
	const int64_t end = start + static_cast<int64_t>(count) * CblockStride;
	if (start < 0 || end > static_cast<int64_t>(blob.size())) {
		PkgFail(PkgError::Corrupt,
		        std::string("NAPS CblockInfo records end at ") + Hex(end) + ", past the " +
		            std::to_string(blob.size()) + "-byte layout.");
	}

	std::vector<NapsCblock> records;
	records.reserve(count);
	for (uint32_t i = 0; i < count; ++i) {
		records.push_back(DecodeCblock(blob, static_cast<size_t>(start) + i * CblockStride));
	}

	for (size_t i = 0; i < records.size(); ++i) {
		if (!records[i].isRunBase) {
			continue;
		}
		if (i + 1 >= records.size() || records[i + 1].isRunBase) {
			PkgFail(PkgError::Corrupt, "A NAPS run base is not followed by a data record.");
		}
		const int64_t at = records[i].RunOnDisk(records[i + 1]);
		if (at >= imageSize) {
			PkgFail(PkgError::Corrupt, "A NAPS run base points past the stored image.");
		}
	}
	return records;
}

Ps5Naps::Ps5Naps(NapsCounts counts, std::vector<NapsFileOffset> fileOffsets,
                 std::vector<NapsCandidate> candidates)
    : m_counts(std::move(counts)),
      m_fileOffsets(std::move(fileOffsets)),
      m_candidates(std::move(candidates)) {}

Ps5Naps Ps5Naps::Parse(const std::vector<uint8_t>& blob) {
	NapsCounts counts = DecodeHeader(blob);
	int64_t pos = HeaderSize + static_cast<int64_t>(counts.numOuterBlocks) * OuterStride +
	              static_cast<int64_t>(counts.numShuffle) * ShuffleStride;
	const int64_t fileCount = counts.numFiles;
	if (pos < 0 || fileCount < 0 || pos > static_cast<int64_t>(blob.size()) - fileCount * FileOffsetStride) {
		PkgFail(PkgError::Corrupt, "The NAPS file-offset table is truncated.");
	}

	std::vector<NapsFileOffset> fileOffsets;
	fileOffsets.reserve(static_cast<size_t>(fileCount));
	for (int64_t i = 0; i < fileCount; ++i) {
		const size_t at = static_cast<size_t>(pos) + static_cast<size_t>(i) * FileOffsetStride;
		uint64_t offset = 0;
		for (int b = 0; b < 5; ++b) {
			offset |= static_cast<uint64_t>(blob[at + static_cast<size_t>(b)]) << (8 * b);
		}
		fileOffsets.push_back({blob[at + 5], offset});
	}

	// The u2c table ends on an 8-byte boundary. Where it starts differs between
	// packages: some pad the file-offset table to 16 bytes, others start u2c
	// right after it. Both placements are tried; only one yields a valid table.
	const int64_t fileOffsetsEnd = pos + fileCount * FileOffsetStride;
	std::vector<int64_t> starts;
	for (int64_t u2c : {AlignUp(fileOffsetsEnd, 16), fileOffsetsEnd}) {
		const int64_t start = AlignUp(u2c + counts.NumU2c() * U2cStride, 8);
		if (starts.empty() || starts.back() != start) {
			starts.push_back(start);
		}
	}

	const int64_t imageSize = static_cast<int64_t>(counts.numOuterBlocks) * OuterBlockSize;
	std::vector<std::string> problems;
	std::vector<NapsCandidate> candidates;
	for (int64_t start : starts) {
		try {
			candidates.push_back({start, ReadCblocks(blob, start, counts.numCblockInfo, imageSize)});
		} catch (const PkgException& exception) {
			problems.push_back(std::string("at ") + Hex(start) + ": " + exception.what());
		}
	}
	if (candidates.empty()) {
		std::string message = "No valid NAPS CblockInfo table (";
		for (size_t i = 0; i < problems.size(); ++i) {
			if (i != 0) {
				message += "; ";
			}
			message += problems[i];
		}
		message += ").";
		PkgFail(PkgError::Corrupt, message);
	}

	// Stable, so entries sharing an offset keep their table order.
	std::stable_sort(fileOffsets.begin(), fileOffsets.end(),
	                 [](const NapsFileOffset& lhs, const NapsFileOffset& rhs) {
		                 return lhs.uncompressedOffset < rhs.uncompressedOffset;
	                 });
	return Ps5Naps(std::move(counts), std::move(fileOffsets), std::move(candidates));
}

int64_t Ps5Naps::MountSize() const {
	for (auto it = m_fileOffsets.rbegin(); it != m_fileOffsets.rend(); ++it) {
		if (it->kind == KindMount) {
			return ClampToLong(it->uncompressedOffset);
		}
	}
	return 0;
}

int64_t Ps5Naps::NextBoundary(int64_t current, int64_t mount) const {
	const uint64_t value = static_cast<uint64_t>(current);
	auto it = std::upper_bound(m_fileOffsets.begin(), m_fileOffsets.end(), value,
	                           [](uint64_t lhs, const NapsFileOffset& rhs) {
		                           return lhs < rhs.uncompressedOffset;
	                           });
	if (it == m_fileOffsets.end()) {
		return mount;
	}
	return std::min(ClampToLong(it->uncompressedOffset), mount);
}

std::optional<NapsFileOffset> Ps5Naps::FirstAtOrAfter(int64_t offset) const {
	const uint64_t value = static_cast<uint64_t>(offset);
	auto it = std::lower_bound(m_fileOffsets.begin(), m_fileOffsets.end(), value,
	                           [](const NapsFileOffset& lhs, uint64_t rhs) {
		                           return lhs.uncompressedOffset < rhs;
	                           });
	if (it == m_fileOffsets.end()) {
		return std::nullopt;
	}
	return *it;
}

} // namespace Common::Pkg
