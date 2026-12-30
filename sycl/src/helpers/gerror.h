#pragma once

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace gnn
{
    class Error : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };

    [[noreturn]] inline void fail(const char* file, int line, const std::string& msg)
    {
        throw Error(std::string(file) + ":" + std::to_string(line) + ": " + msg);
    }

    #define GNN_CHECK(cond) \
        do { if (!(cond)) ::gnn::fail(__FILE__, __LINE__, "check failed: " #cond); } while (0)

    #ifndef GNN_ASSERT
    #define GNN_ASSERT assert
    #endif

    class File
    {
    public:
        File(const char* path, const char* mode) : f_(std::fopen(path, mode))
        {
            if (!f_) throw Error(std::string("gnn model file: could not open ") + path);
        }
        File(const File&) = delete;
        File& operator=(const File&) = delete;
        ~File() { if (f_) std::fclose(f_); }

        FILE* get() const { return f_; }

        void close()
        {
            FILE* f {f_};
            f_ = nullptr;
            if (f && std::fclose(f) != 0) throw Error("gnn model file: close failed");
        }

    private:
        FILE* f_;
    }; //class File
} //namespace gnn

