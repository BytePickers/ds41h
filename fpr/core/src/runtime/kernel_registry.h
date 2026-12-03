// kernel_registry.h: Pure-C++ dlopen() loader for all prebuilt FPR CUDA kernel libraries (R8 Track 1B).
//
// Zero Python, zero PyTorch, zero ninja: loads every prebuilt .so directly via dlopen(RTLD_NOW|RTLD_LOCAL)
// and resolves its C-ABI function table (*_cabi.h) in < 50 ms total.
#pragma once
#include <dlfcn.h>

#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace fpr::rt {

struct LoadedLib {
  std::string name;
  std::string path;
  void* handle = nullptr;
};

class KernelRegistry {
 public:
  KernelRegistry() = default;
  ~KernelRegistry() {
    for (auto& l : libs_) {
      if (l.handle) ::dlclose(l.handle);
    }
  }
  KernelRegistry(const KernelRegistry&) = delete;
  KernelRegistry& operator=(const KernelRegistry&) = delete;

  bool load(const std::string& name, const std::string& so_path, std::string* err = nullptr,
            bool global = false) {
    if (by_name_.count(name)) return true;
    int flags = RTLD_NOW | (global ? RTLD_GLOBAL : RTLD_LOCAL);
    void* h = ::dlopen(so_path.c_str(), flags);
    if (!h) {
      if (err) *err = "dlopen(" + so_path + "): " + std::string(::dlerror() ? ::dlerror() : "unknown");
      return false;
    }
    by_name_[name] = libs_.size();
    libs_.push_back(LoadedLib{name, so_path, h});
    return true;
  }

  template <typename FnPtr>
  bool resolve(const std::string& lib_name, const char* sym, FnPtr* out, std::string* err = nullptr) const {
    auto it = by_name_.find(lib_name);
    if (it == by_name_.end()) {
      if (err) *err = "kernel library not loaded: " + lib_name;
      return false;
    }
    ::dlerror();
    void* p = ::dlsym(libs_[it->second].handle, sym);
    const char* e = ::dlerror();
    if (!p || e) {
      if (err) *err = "dlsym(" + lib_name + ", " + std::string(sym) + "): " + std::string(e ? e : "null");
      return false;
    }
    *out = reinterpret_cast<FnPtr>(p);
    return true;
  }

  size_t count() const { return libs_.size(); }

 private:
  std::vector<LoadedLib> libs_;
  std::unordered_map<std::string, size_t> by_name_;
};

}  // namespace fpr::rt
