#include "common/pkg/pkgNodeTree.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace Common::Pkg {

namespace {

uint8_t Fold(uint8_t c) {
	return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + ('a' - 'A')) : c;
}

bool Reject(std::string_view component, std::string_view reason, std::string* error) {
	if (error != nullptr) {
		*error = "Unsafe path component '";
		error->append(component);
		error->append("' in package: ");
		error->append(reason);
	}
	return false;
}

} // namespace

namespace detail {

size_t CaseInsensitiveHash::operator()(std::string_view value) const noexcept {
	// FNV-1a over folded bytes; stable across platforms and independent of
	// locale, like the package's own name comparisons.
	uint64_t hash = 1469598103934665603ULL;
	for (const char c: value) {
		hash ^= Fold(static_cast<uint8_t>(c));
		hash *= 1099511628211ULL;
	}
	return static_cast<size_t>(hash);
}

bool CaseInsensitiveEqual::operator()(std::string_view left, std::string_view right) const noexcept {
	if (left.size() != right.size()) {
		return false;
	}
	for (size_t i = 0; i < left.size(); ++i) {
		if (Fold(static_cast<uint8_t>(left[i])) != Fold(static_cast<uint8_t>(right[i]))) {
			return false;
		}
	}
	return true;
}

} // namespace detail

bool ResolveSafe(std::string_view component, std::string* error) {
	if (component.empty()) {
		return Reject(component, "empty name", error);
	}
	if (component == "." || component == "..") {
		return Reject(component, "relative name", error);
	}
	for (const char raw: component) {
		const auto c = static_cast<unsigned char>(raw);
		switch (c) {
			case '"':
			case '<':
			case '>':
			case '|':
			case ':':
			case '*':
			case '?':
			case '\\':
			case '/':
				return Reject(component, "reserved character", error);
			default:
				if (c < 0x20) {
					return Reject(component, "control character", error);
				}
				break;
		}
	}
	return true;
}

bool ResolveSafe(std::span<const std::string> components, std::string* error) {
	for (const auto& component: components) {
		if (!ResolveSafe(component, error)) {
			return false;
		}
	}
	return true;
}

PkgNodeTree PkgNodeTree::Build(std::span<const PkgFileEntry> files) {
	PkgNodeTree tree;
	for (const auto& file: files) {
		tree.AddFile(file);
	}
	return tree;
}

void PkgNodeTree::AddFile(const PkgFileEntry& file) {
	std::string error;
	if (!ResolveSafe(file.components, &error)) {
		PkgFail(PkgError::Corrupt, error);
	}
	if (file.components.empty()) {
		PkgFail(PkgError::Corrupt, "A package file has no name.");
	}
	if (file.kind == NodeKind::Directory) {
		PkgFail(PkgError::Corrupt, "A package entry is not a file.");
	}
	if (file.kind == NodeKind::PfsFile &&
	    file.logical > std::numeric_limits<uint64_t>::max() - file.size) {
		PkgFail(PkgError::Corrupt, "A package file's logical range overflows.");
	}

	uint64_t current = Root;
	for (size_t i = 0; i < file.components.size(); ++i) {
		const std::string& name = file.components[i];
		const bool         last = i + 1 == file.components.size();
		auto&              directory = m_nodes[static_cast<size_t>(current)];
		const auto         it = directory.by_name.find(name);
		if (it != directory.by_name.end()) {
			const uint64_t existing = it->second;
			auto&          node = m_nodes[static_cast<size_t>(existing)];
			if (last) {
				if (node.kind == NodeKind::Directory) {
					PkgFail(PkgError::Corrupt, "A package path is both a file and a directory.");
				}
				// Later entries overwrite earlier ones at the same path.
				node.kind = file.kind;
				node.size = file.size;
				node.logical = file.logical;
				node.bytes = file.bytes;
				return;
			}
			if (node.kind != NodeKind::Directory) {
				PkgFail(PkgError::Corrupt, "A package path lies below a file.");
			}
			current = existing;
			continue;
		}

		Node child;
		child.name = name;
		child.kind = last ? file.kind : NodeKind::Directory;
		child.size = last ? file.size : 0;
		child.logical = last ? file.logical : 0;
		if (last && file.kind == NodeKind::CntFile) {
			child.bytes = file.bytes;
		}
		m_nodes.push_back(std::move(child));
		const uint64_t index = static_cast<uint64_t>(m_nodes.size() - 1);
		// push_back may have reallocated: never keep the parent reference across it.
		auto& parent = m_nodes[static_cast<size_t>(current)];
		parent.children.push_back(index);
		parent.by_name.emplace(name, index);
		current = index;
	}
}

uint64_t PkgNodeTree::LookUp(std::string_view path) const {
	uint64_t current = Root;
	size_t   start = 0;
	while (start < path.size()) {
		size_t end = path.find_first_of("/\\", start);
		if (end == std::string_view::npos) {
			end = path.size();
		}
		const auto part = path.substr(start, end - start);
		start = end + 1;
		if (part.empty()) {
			continue;
		}
		const auto& directory = m_nodes[static_cast<size_t>(current)];
		if (directory.kind != NodeKind::Directory) {
			return InvalidNode;
		}
		const auto it = directory.by_name.find(part);
		if (it == directory.by_name.end()) {
			return InvalidNode;
		}
		current = it->second;
	}
	return current;
}

bool PkgNodeTree::IsValid(uint64_t node) const {
	return node < m_nodes.size();
}

bool PkgNodeTree::IsFile(uint64_t node) const {
	return IsValid(node) && m_nodes[static_cast<size_t>(node)].kind != NodeKind::Directory;
}

bool PkgNodeTree::IsDirectory(uint64_t node) const {
	return IsValid(node) && m_nodes[static_cast<size_t>(node)].kind == NodeKind::Directory;
}

NodeKind PkgNodeTree::Kind(uint64_t node) const {
	return IsValid(node) ? m_nodes[static_cast<size_t>(node)].kind : NodeKind::Directory;
}

const std::string& PkgNodeTree::Name(uint64_t node) const {
	static const std::string empty;
	return IsValid(node) ? m_nodes[static_cast<size_t>(node)].name : empty;
}

uint64_t PkgNodeTree::Size(uint64_t node) const {
	return IsFile(node) ? m_nodes[static_cast<size_t>(node)].size : 0;
}

uint64_t PkgNodeTree::Logical(uint64_t node) const {
	return Kind(node) == NodeKind::PfsFile ? m_nodes[static_cast<size_t>(node)].logical : 0;
}

const std::vector<uint8_t>& PkgNodeTree::Bytes(uint64_t node) const {
	static const std::vector<uint8_t> empty;
	return Kind(node) == NodeKind::CntFile ? m_nodes[static_cast<size_t>(node)].bytes : empty;
}

std::vector<PkgNodeTree::Entry> PkgNodeTree::List(uint64_t node) const {
	std::vector<Entry> result;
	if (!IsDirectory(node)) {
		return result;
	}
	const auto& children = m_nodes[static_cast<size_t>(node)].children;
	result.reserve(std::min<size_t>(children.size(), size_t {1} << 20));
	for (const uint64_t index: children) {
		const auto& child = m_nodes[static_cast<size_t>(index)];
		result.push_back({child.name, child.kind, child.size});
	}
	return result;
}

size_t PkgNodeTree::Count() const {
	return m_nodes.size();
}

} // namespace Common::Pkg
