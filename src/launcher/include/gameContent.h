#ifndef GAME_CONTENT_H
#define GAME_CONTENT_H

#include <QByteArray>
#include <QString>
#include <QStringList>

#include <cstdint>
#include <filesystem>

namespace GameContent {

inline constexpr uint64_t MaxMetadataSize      = uint64_t {1} << 20u;
inline constexpr uint64_t MaxImageSize         = uint64_t {32} << 20u;

[[nodiscard]] std::filesystem::path ToPath(const QString& path);
[[nodiscard]] QString               FromPath(const std::filesystem::path& path);
[[nodiscard]] bool                  IsArchive(const QString& base);
[[nodiscard]] std::filesystem::path Resolve(const QString& base, const QString& relative);
[[nodiscard]] bool                  FileExists(const QString& base, const QString& relative);
[[nodiscard]] QByteArray            ReadPath(const std::filesystem::path& path, uint64_t max_size);
[[nodiscard]] QByteArray  ReadFile(const QString& base, const QString& relative, uint64_t max_size);
[[nodiscard]] QStringList ListFiles(const QString& base, const QString& relative);

// Identity advertised by an update package's embedded CNT param.json. A missing
// version is reported as an empty string (the UI renders it as "unknown").
struct UpdateMetadata {
	QString title_id;
	QString version;
};

// Read-only probe of an update package's metadata. The primary path opens the
// package with PackageSource + Ps5Package + PkgImageReader and reads the merged
// sce_sys/param.json (inner image file wins over the CNT copy), i.e. the same
// tree the runtime mounts. When that open fails (unsupported compression,
// corrupt data, non-PS5 package) it falls back to the FIH/CNT-only probe, which
// reads the uncompressed CNT param.json without touching the outer PFS, inner
// image or Kraken.
//
// Returns false (leaving `out` empty) when neither path yields a title id.
// Never throws: the full open is wrapped and the CNT probe is exception-free.
[[nodiscard]] bool ReadUpdateMetadata(const QString& package_path, UpdateMetadata& out);

} // namespace GameContent

#endif // GAME_CONTENT_H
