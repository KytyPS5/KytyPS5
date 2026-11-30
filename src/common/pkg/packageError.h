#ifndef KYTY_COMMON_PKG_PACKAGE_ERROR_H_
#define KYTY_COMMON_PKG_PACKAGE_ERROR_H_

#include <stdexcept>
#include <string>
#include <string_view>

namespace Common::Pkg {

// Stable package failure codes. PkgException carries both a code (for
// programmatic mapping to guest errors / diagnostics) and a message for logs.
enum class PkgError {
	Ok = 0,
	NotFound,
	Io,
	BadMagic,
	Ps4Rejected,
	Retail,
	Encrypted,
	BadType,
	DeltaUnsupported,
	Incompatible,
	Corrupt,
	UnsupportedCompression,
	MissingExe,
	NoSpace,
	Limit,
};

class PkgException : public std::runtime_error {
public:
	PkgException(PkgError code, std::string_view message)
	    : std::runtime_error(std::string(message)), m_code(code) {}

	[[nodiscard]] PkgError Code() const noexcept { return m_code; }

private:
	PkgError m_code;
};

[[noreturn]] inline void PkgFail(PkgError code, std::string_view message) {
	throw PkgException(code, message);
}

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PACKAGE_ERROR_H_ */
