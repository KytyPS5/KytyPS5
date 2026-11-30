#include "common/pkg/ps5Cnt.h"

#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"

#include <array>

namespace Common::Pkg {

namespace {

constexpr int EntrySize = 0x20;
constexpr uint32_t EntryNamesId = 0x0200;
constexpr uint32_t EncryptedFlag = 0x80000000;

bool IsBookkeeping(uint32_t id) {
	switch (id) {
		case 0x0001:
		case 0x0010:
		case 0x0020:
		case 0x0080:
		case 0x0100:
		case 0x0200: return true;
		default: return false;
	}
}

std::string EntryName(const std::vector<uint8_t>& names, uint32_t id, uint32_t nameOffset) {
	std::string raw;
	if (nameOffset != 0 && nameOffset < names.size()) {
		size_t end = nameOffset;
		while (end < names.size() && names[end] != 0) {
			++end;
		}
		if (end > nameOffset) {
			// Names are UTF-8; keep bytes as-is (validated later by ResolveSafe).
			raw.assign(reinterpret_cast<const char*>(names.data() + nameOffset), end - nameOffset);
		}
	}
	if (raw.empty()) {
		const char* wellKnown = Ps5Cnt::WellKnownName(id);
		if (wellKnown != nullptr) {
			raw = wellKnown;
		}
	}
	if (raw.empty()) {
		return {};
	}
	// Normalize: trim leading slashes, strip repeated sce_sys/ prefix.
	size_t start = 0;
	while (start < raw.size() && (raw[start] == '/' || raw[start] == '\\')) {
		++start;
	}
	std::string name = raw.substr(start);
	while (name.size() >= 8 && name.compare(0, 8, "sce_sys/") == 0) {
		name.erase(0, 8);
	}
	while (!name.empty() && (name.front() == '/' || name.front() == '\\')) {
		name.erase(name.begin());
	}
	return name;
}

} // namespace

const char* Ps5Cnt::WellKnownName(uint32_t id) {
	switch (id) {
		case 0x0400: return "license.dat";
		case 0x0401: return "license.info";
		case 0x0402: return "nptitle.dat";
		case 0x040a: return "imagedigs.dat";
		case 0x1001: return "playgo-chunk.dat";
		case 0x1200: return "icon0.png";
		case 0x1220: return "pic0.png";
		case 0x1240: return "snd0.at9";
		case 0x1280: return "icon0.dds";
		case 0x12a0: return "pic0.dds";
		case 0x2000: return "param.json";
		case 0x2010: return "playgo-hash-table.dat";
		case 0x2011: return "playgo-ficm.dat";
		default: return nullptr;
	}
}

Ps5Cnt Ps5Cnt::Read(const PackageSource& source, int64_t cntOffset) {
	std::vector<uint8_t> header = source.ReadBytes(cntOffset, 0x80);
	if (!(header[0] == 0x7F && header[1] == 0x43 && header[2] == 0x4E && header[3] == 0x54)) {
		PkgFail(PkgError::Corrupt, "No CNT container at the offset the PS5 header gives.");
	}
	auto u32be = [&](int at) {
		return (static_cast<uint32_t>(header[static_cast<size_t>(at)] << 24)) |
		        (static_cast<uint32_t>(header[static_cast<size_t>(at) + 1]) << 16) |
		        (static_cast<uint32_t>(header[static_cast<size_t>(at) + 2]) << 8) |
		        static_cast<uint32_t>(header[static_cast<size_t>(at) + 3]);
	};
	auto u64be = [&](int at) {
		uint64_t value = 0;
		for (int i = 0; i < 8; ++i) {
			value = (value << 8) | header[static_cast<size_t>(at) + static_cast<size_t>(i)];
		}
		return value;
	};
	uint32_t entryCount = u32be(0x10);
	uint32_t tableOffset = u32be(0x18);
	uint64_t bodyOffset = u64be(0x20);
	uint64_t bodySize = u64be(0x28);
	std::string contentId;
	{
		std::array<char, 0x24> raw {};
		for (size_t i = 0; i < raw.size(); ++i) {
			raw[i] = static_cast<char>(header[0x40 + i]);
		}
		size_t len = 0;
		while (len < raw.size() && raw[len] != '\0') {
			++len;
		}
		contentId.assign(raw.data(), len);
	}
	if (entryCount == 0 || entryCount > 4096) {
		PkgFail(PkgError::Corrupt, "PS5 package CNT entry count is implausible.");
	}
	int64_t cntSize;
	if (bodyOffset > static_cast<uint64_t>(INT64_MAX) || bodySize > static_cast<uint64_t>(INT64_MAX) ||
	    bodyOffset + bodySize > static_cast<uint64_t>(INT64_MAX)) {
		cntSize = INT64_MAX;
	} else {
		cntSize = static_cast<int64_t>(bodyOffset + bodySize);
	}
	// Overflow-safe table range check.
	uint64_t tableBytes = static_cast<uint64_t>(entryCount) * static_cast<uint64_t>(EntrySize);
	if (tableOffset > static_cast<uint64_t>(INT64_MAX) || tableBytes > static_cast<uint64_t>(INT64_MAX) ||
	    static_cast<int64_t>(tableOffset) > cntOffset ||
	    tableBytes > static_cast<uint64_t>(source.Length())) {
		PkgFail(PkgError::Corrupt, "PS5 package CNT table is out of range.");
	}
	std::vector<uint8_t> table = source.ReadBytes(cntOffset + static_cast<int64_t>(tableOffset), tableBytes);

	struct RawEntry {
		uint32_t id;
		uint32_t nameOffset;
		uint32_t flags1;
		uint32_t offset;
		uint32_t size;
		bool encrypted;
	};
	std::vector<RawEntry> entries;
	entries.reserve(entryCount);
	for (uint32_t i = 0; i < entryCount; ++i) {
		size_t base = static_cast<size_t>(i) * EntrySize;
		auto f32be = [&](size_t at) {
			return (static_cast<uint32_t>(table[base + at]) << 24) |
			       (static_cast<uint32_t>(table[base + at + 1]) << 16) |
			       (static_cast<uint32_t>(table[base + at + 2]) << 8) |
			       static_cast<uint32_t>(table[base + at + 3]);
		};
		RawEntry entry {f32be(0), f32be(4), f32be(8), f32be(16), f32be(20), false};
		entry.encrypted = (entry.flags1 & EncryptedFlag) != 0;
		entries.push_back(entry);
	}
	std::vector<uint8_t> names;
	for (const auto& entry: entries) {
		if (entry.id == EntryNamesId && !entry.encrypted) {
			if (static_cast<int64_t>(entry.offset) + entry.size > cntSize) {
				PkgFail(PkgError::Corrupt, "PS5 package CNT entry runs past the container.");
			}
			names = source.ReadBytes(cntOffset + static_cast<int64_t>(entry.offset), entry.size);
			break;
		}
	}
	Ps5Cnt cnt;
	cnt.contentId = contentId;
	for (const auto& entry: entries) {
		if (entry.size == 0) {
			continue;
		}
		std::string name = EntryName(names, entry.id, entry.nameOffset);
		if (entry.encrypted) {
			cnt.skippedEncrypted.push_back(name.empty() ? ("0x" + std::to_string(entry.id)) : name);
			continue;
		}
		if (IsBookkeeping(entry.id) || name.empty()) {
			continue;
		}
		if (static_cast<int64_t>(entry.offset) + entry.size > cntSize) {
			PkgFail(PkgError::Corrupt, "PS5 package CNT entry runs past the container.");
		}
		Ps5CntFile file;
		file.name = name;
		file.bytes = source.ReadBytes(cntOffset + static_cast<int64_t>(entry.offset), entry.size);
		cnt.filesSize += static_cast<int64_t>(file.bytes.size());
		cnt.files.push_back(std::move(file));
	}
	return cnt;
}

} // namespace Common::Pkg
