// Kept out of archive.cpp so the statically linked emulator does not pull in the writer and the
// zstd compressor.
#include "common/archive.h"

#include "common/stringUtils.h"

#include <algorithm>
#include <zarchive/zarchivewriter.h>

namespace Common {

namespace {

using PackFeed   = std::function<bool(const void* data, uint32_t size)>;
using PackFilter = std::function<PackFileAction(const std::filesystem::path& path)>;
using PackProgress = std::function<bool(uint64_t done, uint64_t total)>;

bool PackArchiveImpl(const std::filesystem::path& directory, const PackFeed& feed,
                     const PackFilter& filter, const PackProgress& progress) {
	namespace fs = std::filesystem;
	struct Entry {
		fs::path path;
		uint64_t size;
		bool     is_file;
	};
	std::vector<Entry> entries;
	uint64_t           total = 0;
	std::error_code    error;
	// Follow directory links, as the emulator does when it runs the folder.
	fs::recursive_directory_iterator it(directory, fs::directory_options::follow_directory_symlink,
	                                    error);
	bool filter_failed = false;
	for (; !error && it != fs::end(it); it.increment(error)) {
		const bool is_file = !it->is_directory(error);
		const auto size    = is_file && !error ? it->file_size(error) : 0;
		if (error) {
			break;
		}
		if (is_file && filter) {
			const PackFileAction action = filter(it->path());
			if (action == PackFileAction::Error) {
				filter_failed = true;
				break;
			}
			if (action == PackFileAction::Skip) {
				continue;
			}
		}
		entries.push_back({it->path(), size, is_file});
		total += size;
	}
	bool ok = !error && !filter_failed;
	struct Sink {
		const PackFeed* feed;
		bool            ok;
	} sink {&feed, true};
	ZArchiveWriter writer(
	    [](int32_t, void*) {},
	    [](const void* data, size_t size, void* opaque) {
		    auto& s = *static_cast<Sink*>(opaque);
		    if (s.ok) {
			    s.ok = (*s.feed)(data, static_cast<uint32_t>(size));
		    }
	    },
	    &sink);
	std::vector<uint8_t> buffer(1u << 20u);
	uint64_t             done = 0;
	for (size_t index = 0; ok && sink.ok && index < entries.size(); index++) {
		const auto& entry = entries[index];
		const auto  name  = PathToGenericString(entry.path.lexically_relative(directory));
		// ZArchive treats backslashes as path separators. A backslash in a POSIX file name
		// would silently change the stored member path, so refuse such a tree.
		if (name.find('\\') != std::string::npos) {
			ok = false;
			break;
		}
		File input;
		if (entry.is_file) {
			if (!writer.StartNewFile(name.c_str()) || !input.Open(entry.path, File::Mode::Read)) {
				ok = false;
				break;
			}
			for (uint64_t left = entry.size; ok && sink.ok && left != 0;) {
				uint32_t read = 0;
				input.Read(buffer.data(),
				           static_cast<uint32_t>(std::min<uint64_t>(left, buffer.size())), &read);
				if (read == 0) {
					ok = false;
					break;
				}
				writer.AppendData(buffer.data(), read);
				done += read;
				left -= read;
				if (!progress(done, total)) {
					ok = false;
				}
			}
		} else {
			ok = writer.MakeDir(name.c_str());
		}
	}
	if (ok && sink.ok) {
		writer.Finalize();
	}
	return ok && sink.ok;
}

} // namespace

bool PackArchive(const std::filesystem::path& directory, const std::filesystem::path& archive,
                 const std::function<bool(uint64_t done, uint64_t total)>& progress) {
	namespace fs = std::filesystem;
	struct Output {
		File file;
	};
	Output output;
	// Create the archive before walking, so a re-run started while a cancelled pack is still
	// walking sees it exists instead of losing its archive to that pack's cleanup.
	if (!output.file.Create(archive)) {
		return false;
	}
	const PackFilter filter = [&archive](const fs::path& path) {
		std::error_code equivalent_error;
		const bool      same = fs::equivalent(path, archive, equivalent_error);
		if (equivalent_error) {
			return PackFileAction::Error;
		}
		return same ? PackFileAction::Skip : PackFileAction::Include;
	};
	bool ok = PackArchiveImpl(
	    directory,
	    [&output](const void* data, uint32_t size) {
		    uint32_t written = 0;
		    output.file.Write(data, size, &written);
		    return written == size;
	    },
	    filter, progress);
	ok = ok && output.file.Flush();
	output.file.Close();
	if (!ok) {
		File::DeleteFile(archive);
	}
	return ok;
}

bool PackArchive(const std::filesystem::path& directory,
                 const std::function<bool(const void* data, uint32_t size)>& feed,
                 const std::function<PackFileAction(const std::filesystem::path& path)>& filter,
                 const std::function<bool(uint64_t done, uint64_t total)>& progress) {
	return PackArchiveImpl(directory, feed, filter, progress);
}

} // namespace Common
