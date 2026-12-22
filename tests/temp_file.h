#pragma once

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

// A file with the given contents, deleted when it goes out of scope. The pid keeps names unique
// when ctest runs test cases in parallel processes.
class TempFile {
  public:
    explicit TempFile(const std::string& contents) {
        static int counter = 0;
        path_ = std::filesystem::temp_directory_path() /
                ("tinyinfer_" + std::to_string(::getpid()) + "_" + std::to_string(counter++));
        std::ofstream(path_, std::ios::binary) << contents;
    }
    ~TempFile() { std::filesystem::remove(path_); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    std::string path() const { return path_.string(); }

  private:
    std::filesystem::path path_;
};
