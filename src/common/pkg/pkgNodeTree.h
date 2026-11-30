#ifndef KYTY_COMMON_PKG_PKG_NODE_TREE_H_
#define KYTY_COMMON_PKG_PKG_NODE_TREE_H_

// Immutable tree of the file names a package exposes below /app0.
//
// Build order is the extraction order of the SharpEmu source: the CNT metadata
// files (below sce_sys) first, then the inner PFS files, which win on a name
// clash. LookUp is case-insensitive and rejects anything that would leave the
// tree. A zero-length file is a valid file.
//
// AddFile / LookUp semantics adapted from SharpEmu
// src/SharpEmu.HLE/FileSystem/Pkg/Ps5PackageSource.cs (Node.AddFile, LookUp)
// and PkgPackage.cs (ResolveSafe), GPL-2.0-only, Copyright (C) 2026
// SharpEmu Emulator Project. Attribution preserved; all C++ is original to
// KytyPS5.

#include "common/pkg/packageError.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Common::Pkg {

enum class NodeKind {
	Directory,
	CntFile, // payload is held in memory (sce_sys metadata)
	PfsFile, // payload is addressed by a logical offset in the inner PFS
};

// One file handed to PkgNodeTree::Build. Components are path components below
// the root; they must already have passed ResolveSafe (Build checks again).
struct PkgFileEntry {
	std::vector<std::string> components;
	NodeKind                 kind = NodeKind::PfsFile;
	uint64_t                 size = 0;
	uint64_t                 logical = 0;       // PfsFile: byte offset in the inner image
	std::vector<uint8_t>     bytes;             // CntFile: the complete file contents
};

// Refuses empty components, ".", ".." and the portable-invalid name characters
// used by SharpEmu: '"', '<', '>', '|', ':', '*', '?', '\\', '/' and 0x00-0x1F.
// On failure writes a diagnostic to error (when non-null) and returns false.
[[nodiscard]] bool ResolveSafe(std::string_view component, std::string* error);
[[nodiscard]] bool ResolveSafe(std::span<const std::string> components, std::string* error);

namespace detail {

// ASCII case folding, matching the practical effect of OrdinalIgnoreCase on
// package paths. is_transparent allows LookUp to search with a string_view.
struct CaseInsensitiveHash {
	using is_transparent = void;
	[[nodiscard]] size_t operator()(std::string_view value) const noexcept;
};

struct CaseInsensitiveEqual {
	using is_transparent = void;
	[[nodiscard]] bool operator()(std::string_view left, std::string_view right) const noexcept;
};

} // namespace detail

// A node tree is immutable once Build returns. All accessors take a node id
// returned by LookUp (or Root); InvalidNode is returned for a missing path.
class PkgNodeTree {
public:
	static constexpr uint64_t InvalidNode = ~uint64_t {0};
	static constexpr uint64_t Root = 0;

	struct Entry {
		std::string name;
		NodeKind    kind = NodeKind::Directory;
		uint64_t    size = 0;
	};

	PkgNodeTree() = default;

	// Builds the tree in order. A later file at the same path replaces the
	// earlier one; a file used as a directory (or vice versa) is corrupt and
	// throws PkgException. Unsafe path components are rejected the same way.
	[[nodiscard]] static PkgNodeTree Build(std::span<const PkgFileEntry> files);

	[[nodiscard]] static PkgNodeTree Build(std::initializer_list<PkgFileEntry> files) {
		return Build(std::span<const PkgFileEntry>(files.begin(), files.size()));
	}

	// Splits on '/' and '\\', ignoring empty components, and walks the tree
	// case-insensitively. Returns Root for an empty path.
	[[nodiscard]] uint64_t LookUp(std::string_view path) const;

	[[nodiscard]] bool                 IsValid(uint64_t node) const;
	[[nodiscard]] bool                 IsFile(uint64_t node) const;
	[[nodiscard]] bool                 IsDirectory(uint64_t node) const;
	[[nodiscard]] NodeKind             Kind(uint64_t node) const;
	[[nodiscard]] const std::string&   Name(uint64_t node) const;
	[[nodiscard]] uint64_t             Size(uint64_t node) const;
	[[nodiscard]] uint64_t             Logical(uint64_t node) const;
	[[nodiscard]] const std::vector<uint8_t>& Bytes(uint64_t node) const;
	[[nodiscard]] std::vector<Entry>   List(uint64_t node) const;
	[[nodiscard]] size_t               Count() const;

private:
	struct Node {
		std::string name;
		NodeKind    kind = NodeKind::Directory;
		uint64_t    size = 0;
		uint64_t    logical = 0;
		std::vector<uint8_t> bytes;
		std::vector<uint64_t> children;
		std::unordered_map<std::string, uint64_t, detail::CaseInsensitiveHash,
		                   detail::CaseInsensitiveEqual>
		    by_name;
	};

	// Build-time only; never called on a published tree.
	void AddFile(const PkgFileEntry& file);

	std::vector<Node> m_nodes {Node {}};
};

} // namespace Common::Pkg

#endif /* KYTY_COMMON_PKG_PKG_NODE_TREE_H_ */
