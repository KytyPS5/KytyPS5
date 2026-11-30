#include "common/pkg/ps5Fih.h"

#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"

namespace Common::Pkg {

namespace {

int64_t ReadOffsetClamped(uint64_t value) {
	return value > static_cast<uint64_t>(INT64_MAX) ? -1 : static_cast<int64_t>(value);
}

} // namespace

Ps5Fih Ps5Fih::Read(const PackageSource& source) {
	if (source.Length() < HeaderSize) {
		PkgFail(PkgError::Corrupt, "The PS5 package header is truncated.");
	}
	std::vector<uint8_t> header = source.ReadBytes(0, HeaderSize);
	if (!(header[0] == 0x7F && header[1] == 0x46 && header[2] == 0x49 && header[3] == 0x48)) {
		PkgFail(PkgError::BadMagic, "Not a PS5 package (bad magic).");
	}
	// 0x00 marks a debug or fake-signed image; 0x80 marks a retail image.
	if (header[5] != 0) {
		PkgFail(PkgError::Retail,
		         "This is a retail PS5 package: its files are encrypted with console keys. "
		         "Only fake/debug PS5 packages are supported.");
	}
	auto readU64LE = [&](int at) {
		uint64_t value = 0;
		for (int i = 7; i >= 0; --i) {
			value = (value << 8) | header[static_cast<size_t>(at) + static_cast<size_t>(i)];
		}
		return value;
	};
	uint16_t version =
	    static_cast<uint16_t>(header[6] | (static_cast<uint16_t>(header[7]) << 8));
	Ps5Fih fih;
	fih.formatVersion = version;
	fih.pfsOffset = ReadOffsetClamped(readU64LE(0x10));
	fih.pfsSize = ReadOffsetClamped(readU64LE(0x18));
	fih.superblockOffset = ReadOffsetClamped(readU64LE(0x20));
	fih.cntOffset = ReadOffsetClamped(readU64LE(0x58));
	if (fih.pfsOffset <= 0 || fih.pfsSize < 0 || fih.pfsOffset > source.Length() ||
	    fih.pfsSize > source.Length() - fih.pfsOffset) {
		PkgFail(PkgError::Corrupt,
		         "The PFS segment does not fit inside the PS5 package (incomplete download?).");
	}
	if (fih.cntOffset <= 0 || fih.cntOffset >= source.Length()) {
		PkgFail(PkgError::Corrupt, "The embedded CNT offset lies outside the PS5 package.");
	}
	return fih;
}

} // namespace Common::Pkg
