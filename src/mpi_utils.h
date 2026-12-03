#pragma once
#include <mpi.h>
#include <cstdio>
#include <cstdlib>

inline void mpi_check(int err, const char* file, int line) {
    if (err != MPI_SUCCESS) {
        char err_str[MPI_MAX_ERROR_STRING];
        int len;
        MPI_Error_string(err, err_str, &len);
        fprintf(stderr, "MPI Error %s:%d: %s\n", file, line, err_str);
        MPI_Abort(MPI_COMM_WORLD, err);
    }
}
#define MPI_CHECK(call) mpi_check(call, __FILE__, __LINE__)