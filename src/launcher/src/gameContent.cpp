#include "gameContent.h"

#include "common/archive.h"
#include "common/file.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/pkgDetect.h"
#include "common/pkg/pkgImageReader.h"
#include "common/pkg/ps5Cnt.h"
#include "common/pkg/ps5Fih.h"
#include "common/pkg/ps5Package.h"
#include "common/stringUtils.h"

#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QJsonValue>

#include <limits>
#include <memory>
#include <string>
#include <utility>

namespace GameContent {

std::filesystem::path ToPath(const QString& path) {
#if defined(_WIN32)
	return std::filesystem::path(path.toStdWString());
#else
	return std::filesystem::path(path.toStdString());
#endif
}

QString FromPath(const std::filesystem::path& path) {
#if defined(_WIN32)
	return QString::fromStdWString(path.wstring());
#else
	return QString::fromStdString(Common::PathToString(path));
#endif
}

bool IsArchive(const QString& base) {
	const QFileInfo info(base);
	return info.isFile() && Common::IsSupportedArchive(ToPath(base));
}

std::filesystem::path Resolve(const QString& base, const QString& relative) {
	const auto root = ToPath(base);
	return IsArchive(base) ? Common::MakeArchivePath(root, ToPath(relative))
	                       : root / ToPath(relative);
}

bool FileExists(const QString& base, const QString& relative) {
	return Common::File::IsFileExisting(Resolve(base, relative));
}

QByteArray ReadFile(const QString& base, const QString& relative, uint64_t max_size) {
	return ReadPath(Resolve(base, relative), max_size);
}

QByteArray ReadPath(const std::filesystem::path& path, uint64_t max_size) {
	Common::File file(path, Common::File::Mode::Read);
	if (file.IsInvalid()) {
		return {};
	}

	const auto size = file.Size();
	if (size > max_size || size > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
		return {};
	}

	QByteArray data(static_cast<int>(size), Qt::Uninitialized);
	uint32_t   bytes_read = 0;
	file.Read(data.data(), static_cast<uint32_t>(size), &bytes_read);
	return bytes_read == size ? data : QByteArray {};
}

QStringList ListFiles(const QString& base, const QString& relative) {
	const auto  directory = Resolve(base, relative);
	const bool  archive   = Common::IsArchivePath(directory);
	QStringList result;
	for (const auto& entry: Common::File::GetDirEntries(directory)) {
		if (entry.is_file) {
			const auto path = FromPath(directory / Common::PathFromUtf8(entry.name));
			if (archive || !QFileInfo(path).isSymLink()) {
				result.append(path);
			}
		}
	}
	return result;
}

namespace {

// FIH/CNT binary layout constants, kept in sync with common/pkg/ps5Fih.* and
// common/pkg/ps5Cnt.*. Only the fields needed to locate and decode the plain
// param.json entry are interpreted here.
constexpr int    FihHeaderSize   = Common::Pkg::Ps5Fih::HeaderSize; // 0x100
constexpr int    FihCntOffset    = 0x58;                             // LE u64
constexpr int    CntHeaderSize   = 0x80;
constexpr int    CntEntryCount   = 0x10;                             // BE u32
constexpr int    CntTableOffset  = 0x18;                             // BE u32
constexpr int    CntBodyOffset   = 0x20;                             // BE u64
constexpr int    CntBodySize     = 0x28;                             // BE u64
constexpr int    CntContentId    = 0x40;
constexpr int    CntContentIdLen = 0x24;
constexpr int    CntEntrySize    = 0x20;
constexpr uint32_t CntNamesId    = 0x0200;
constexpr uint32_t CntEncrypted  = 0x80000000u;

uint32_t ReadBe32(const QByteArray& data, int at) {
	return (static_cast<uint32_t>(static_cast<unsigned char>(data[at])) << 24) |
	       (static_cast<uint32_t>(static_cast<unsigned char>(data[at + 1])) << 16) |
	       (static_cast<uint32_t>(static_cast<unsigned char>(data[at + 2])) << 8) |
	       static_cast<uint32_t>(static_cast<unsigned char>(data[at + 3]));
}

uint64_t ReadBe64(const QByteArray& data, int at) {
	uint64_t value = 0;
	for (int i = 0; i < 8; ++i) {
		value = (value << 8) | static_cast<unsigned char>(data[at + i]);
	}
	return value;
}

uint64_t ReadLe64(const QByteArray& data, int at) {
	uint64_t value = 0;
	for (int i = 7; i >= 0; --i) {
		value = (value << 8) | static_cast<unsigned char>(data[at + i]);
	}
	return value;
}

// Positional, read-only QFile access. QFile never raises a C++ exception, so
// the CNT fallback needs no exception handling of its own.
QByteArray ReadFileAt(QFile& file, int64_t offset, int64_t size) {
	if (offset < 0 || size < 0 || size > std::numeric_limits<int>::max()) {
		return {};
	}
	QByteArray data(static_cast<int>(size), Qt::Uninitialized);
	if (!file.seek(offset) || file.read(data.data(), data.size()) != data.size()) {
		return {};
	}
	return data;
}

bool IsCntBookkeeping(uint32_t id) {
	switch (id) {
		case 0x0001:
		case 0x0010:
		case 0x0020:
		case 0x0080:
		case 0x0100:
		case CntNamesId: return true;
		default: return false;
	}
}

QString NormalizeCntName(QString name) {
	while (!name.isEmpty() &&
	       (name[0] == QLatin1Char('/') || name[0] == QLatin1Char('\\'))) {
		name.remove(0, 1);
	}
	while (name.startsWith(QStringLiteral("sce_sys/"), Qt::CaseInsensitive)) {
		name.remove(0, 8);
	}
	while (!name.isEmpty() &&
	       (name[0] == QLatin1Char('/') || name[0] == QLatin1Char('\\'))) {
		name.remove(0, 1);
	}
	return name;
}

// UP9000-PPSA01234_00-... -> PPSA01234, the same fallback the base-game
// metadata reader uses when param.json carries no usable titleId.
QString TitleIdFromContentId(const QString& content_id) {
	if (content_id.size() >= 16 && content_id[6] == QLatin1Char('-') &&
	    content_id[16] == QLatin1Char('_')) {
		return content_id.mid(7, 9);
	}
	return {};
}

bool ParseUpdateParam(const QByteArray& param, const QString& content_id, UpdateMetadata& out) {
	QJsonParseError error;
	const auto      doc = QJsonDocument::fromJson(param, &error);
	if (error.error != QJsonParseError::NoError || !doc.isObject()) {
		return false;
	}

	const auto root = doc.object();
	out.title_id    = root.value(QStringLiteral("titleId")).toString().trimmed();
	out.version     = root.value(QStringLiteral("appVersion")).toString().trimmed();
	if (out.version.isEmpty()) {
		out.version = root.value(QStringLiteral("contentVersion")).toString().trimmed();
	}
	if (out.title_id.isEmpty()) {
		out.title_id =
		    TitleIdFromContentId(root.value(QStringLiteral("contentId")).toString().trimmed());
	}
	if (out.title_id.isEmpty()) {
		out.title_id = TitleIdFromContentId(content_id);
	}
	return !out.title_id.isEmpty();
}

// Full path: open the package exactly as the runtime archive backend does
// (PackageSource -> Ps5Package -> PkgImageReader) and read the merged
// sce_sys/param.json from the mounted tree. The inner image copy shadows the CNT
// copy, so this is the metadata the running game will see. Compiled with
// exceptions so a failed open can fall back instead of terminating the launcher.
bool ReadUpdateMetadataFromPackage(const QString& package_path, UpdateMetadata& out) {
	using namespace Common::Pkg;

	try {
		auto source        = PackageSource::Open(ToPath(package_path), nullptr);
		auto shared_source = std::shared_ptr<PackageSource>(std::move(source));
		auto package       = Ps5Package::Open(std::move(shared_source));
		if (!package) {
			return false;
		}
		const auto content_id = QString::fromStdString(package->ContentId());

		std::string error;
		auto reader = PkgImageReader::Open(std::move(package), &error);
		if (!reader) {
			return false;
		}

		const auto entry = reader->Find("sce_sys/param.json");
		if (!entry || !entry->is_file || entry->size == 0 || entry->size > MaxMetadataSize ||
		    entry->size > std::numeric_limits<uint32_t>::max()) {
			return false;
		}
		QByteArray param(static_cast<int>(entry->size), Qt::Uninitialized);
		const auto read = reader->Read(entry->id, 0, static_cast<uint32_t>(entry->size),
		                               param.data());
		if (read != entry->size || reader->HasError()) {
			return false;
		}

		UpdateMetadata parsed;
		if (!ParseUpdateParam(param, content_id, parsed)) {
			return false;
		}
		out = parsed;
		return true;
	} catch (...) {
		return false;
	}
}

// Fallback: best-effort CNT probe. Only validates the FIH/CNT headers and reads
// the uncompressed param.json stored in the CNT container.
bool ReadUpdateMetadataFromCnt(const QString& package_path, UpdateMetadata& out) {
	QFile file(package_path);
	if (!file.open(QIODevice::ReadOnly)) {
		return false;
	}
	const auto file_size = file.size();
	if (file_size < FihHeaderSize) {
		return false;
	}

	const auto fih = ReadFileAt(file, 0, FihHeaderSize);
	if (fih.size() != FihHeaderSize || static_cast<unsigned char>(fih[0]) != 0x7F ||
	    fih[1] != 'F' || fih[2] != 'I' || fih[3] != 'H' || fih[5] != 0) {
		return false;
	}
	const int64_t cnt_offset = static_cast<int64_t>(ReadLe64(fih, FihCntOffset));
	if (cnt_offset <= 0 || cnt_offset >= file_size) {
		return false;
	}

	const auto header = ReadFileAt(file, cnt_offset, CntHeaderSize);
	if (header.size() != CntHeaderSize || static_cast<unsigned char>(header[0]) != 0x7F ||
	    header[1] != 'C' || header[2] != 'N' || header[3] != 'T') {
		return false;
	}
	const uint32_t entry_count  = ReadBe32(header, CntEntryCount);
	const uint32_t table_offset = ReadBe32(header, CntTableOffset);
	const uint64_t body_offset  = ReadBe64(header, CntBodyOffset);
	const uint64_t body_size    = ReadBe64(header, CntBodySize);
	if (entry_count == 0 || entry_count > 4096) {
		return false;
	}
	const uint64_t table_bytes = static_cast<uint64_t>(entry_count) * CntEntrySize;
	if (table_offset > static_cast<uint64_t>(cnt_offset) ||
	    table_bytes > static_cast<uint64_t>(file_size)) {
		return false;
	}
	const auto int64_max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
	if (body_offset > int64_max || body_size > int64_max - body_offset) {
		return false;
	}
	const uint64_t cnt_size = body_offset + body_size;

	QString content_id;
	{
		auto raw = header.mid(CntContentId, CntContentIdLen);
		const int terminator = raw.indexOf('\0');
		if (terminator >= 0) {
			raw.truncate(terminator);
		}
		content_id = QString::fromUtf8(raw);
	}

	const auto table =
	    ReadFileAt(file, cnt_offset + static_cast<int64_t>(table_offset),
	               static_cast<int64_t>(table_bytes));
	if (table.size() != static_cast<int>(table_bytes)) {
		return false;
	}

	QByteArray names;
	for (uint32_t i = 0; i < entry_count; ++i) {
		const int  base  = static_cast<int>(i) * CntEntrySize;
		const uint32_t id     = ReadBe32(table, base);
		const uint32_t flags  = ReadBe32(table, base + 8);
		const uint32_t offset = ReadBe32(table, base + 16);
		const uint32_t size   = ReadBe32(table, base + 20);
		if (id != CntNamesId || (flags & CntEncrypted) != 0 || size == 0 ||
	        static_cast<uint64_t>(offset) + size > cnt_size) {
			continue;
		}
		names = ReadFileAt(file, cnt_offset + static_cast<int64_t>(offset),
		                   static_cast<int64_t>(size));
		break;
	}

	for (uint32_t i = 0; i < entry_count; ++i) {
		const int  base        = static_cast<int>(i) * CntEntrySize;
		const uint32_t id      = ReadBe32(table, base);
		const uint32_t name_at = ReadBe32(table, base + 4);
		const uint32_t flags   = ReadBe32(table, base + 8);
		const uint32_t offset  = ReadBe32(table, base + 16);
		const uint32_t size    = ReadBe32(table, base + 20);
		if (size == 0 || (flags & CntEncrypted) != 0 || IsCntBookkeeping(id) ||
	        static_cast<uint64_t>(offset) + size > cnt_size) {
			continue;
		}

		QString name;
		if (name_at != 0 && name_at < static_cast<uint32_t>(names.size())) {
			const char* begin = names.constData() + name_at;
			int         limit = names.size() - static_cast<int>(name_at);
			int         length = 0;
			while (length < limit && begin[length] != '\0') {
				++length;
			}
			name = QString::fromUtf8(begin, length);
		}
		const char* well_known = Common::Pkg::Ps5Cnt::WellKnownName(id);
		const auto  well_known_name =
		    well_known != nullptr ? QString::fromLatin1(well_known) : QString();
		if (name.isEmpty() && !well_known_name.isEmpty()) {
			name = well_known_name;
		}
		name = NormalizeCntName(std::move(name));
		// Some packages carry a non-plain name table; the entry id is still
		// authoritative, so prefer the well-known name for param.json.
		if (name.compare(QStringLiteral("param.json"), Qt::CaseInsensitive) != 0 &&
		    well_known_name.compare(QStringLiteral("param.json"), Qt::CaseInsensitive) == 0) {
			name = well_known_name;
		}
		if (name.compare(QStringLiteral("param.json"), Qt::CaseInsensitive) != 0) {
			continue;
		}

		const auto param = ReadFileAt(file, cnt_offset + static_cast<int64_t>(offset),
		                              static_cast<int64_t>(size));
		if (param.isEmpty()) {
			return false;
		}
		return ParseUpdateParam(param, content_id, out);
	}

	return false;
}

} // namespace

bool ReadUpdateMetadata(const QString& package_path, UpdateMetadata& out) {
	out = {};
	if (package_path.isEmpty() ||
	    Common::Pkg::ProbePkgKind(ToPath(package_path)) != Common::Pkg::PkgKind::Ps5) {
		return false;
	}

	if (ReadUpdateMetadataFromPackage(package_path, out)) {
		return true;
	}

	out = {};
	return ReadUpdateMetadataFromCnt(package_path, out);
}

} // namespace GameContent
