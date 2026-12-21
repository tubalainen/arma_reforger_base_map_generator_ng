/*
 * File-backed NumPy data allocator (#739).
 *
 * A NumPy memory handler (NEP 49) that puts every array buffer of at least
 * `threshold` bytes in an unnamed file under a spill directory, mapped
 * MAP_SHARED, instead of anonymous memory. The pages are then page cache: under
 * the container's memory limit the kernel writes them back to the file and
 * drops them, where anonymous memory with no swap gets the process OOM-killed.
 * SciPy allocates its outputs through NumPy, so its full-size results are
 * covered as well.
 *
 * Every file is opened with O_TMPFILE (or created and unlinked at once), so it
 * has no name and its blocks go back to the file system as soon as the array
 * is freed, or when the process dies. posix_fallocate reserves the blocks when
 * the array is made: a full disk is a failed allocation (MemoryError) there,
 * and never a SIGBUS later when a dirty page cannot be written.
 *
 * Small buffers, and every buffer while no directory is set, go to malloc.
 * The handler only acts in a context where it was installed (NumPy keeps it in
 * a context variable), so the server installs it in the jobs that need it.
 *
 * Linux only. Built in the image's builder stage; without it the generator
 * runs as before, in memory.
 */
#define PY_SSIZE_T_CLEAN
#define _GNU_SOURCE
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_22_API_VERSION
#include <numpy/arrayobject.h>

#include <errno.h>
#include <fcntl.h>
#include <malloc.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_TMPFILE
#define O_TMPFILE (020000000 | O_DIRECTORY)
#endif

/* ---- configuration (one spill directory per process) ---- */

static pthread_mutex_t cfg_lock = PTHREAD_MUTEX_INITIALIZER;
static char spill_dir[4096] = "";
static int spill_dirfd = -1;
static size_t threshold = (size_t)64 << 20;

/* ---- counters, for the job log ---- */

static size_t live_bytes = 0;
static size_t peak_bytes = 0;
static size_t live_count = 0;
static size_t total_count = 0;
static size_t failed_count = 0;
static int last_errno = 0;

/* ---- registry of mapped buffers: address -> length ---- */

typedef struct { uintptr_t key; size_t len; } slot_t;
static slot_t *table = NULL;
static size_t table_cap = 0;   /* power of two */
static size_t table_used = 0;  /* live + tombstones */
static pthread_mutex_t reg_lock = PTHREAD_MUTEX_INITIALIZER;
#define TOMB ((uintptr_t)1)

static size_t hash_ptr(uintptr_t p, size_t cap) {
    uint64_t x = (uint64_t)p >> 12;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return (size_t)x & (cap - 1);
}

static int reg_grow(void) {
    size_t ncap = table_cap ? table_cap * 2 : 1024;
    slot_t *nt = calloc(ncap, sizeof(slot_t));
    if (!nt) return -1;
    for (size_t i = 0; i < table_cap; i++) {
        uintptr_t k = table[i].key;
        if (k > TOMB) {
            size_t j = hash_ptr(k, ncap);
            while (nt[j].key) j = (j + 1) & (ncap - 1);
            nt[j] = table[i];
        }
    }
    free(table);
    table = nt;
    table_cap = ncap;
    table_used = live_count;
    return 0;
}

static int reg_put(void *p, size_t len) {
    int rc = 0;
    pthread_mutex_lock(&reg_lock);
    if ((table_used + 1) * 2 > table_cap && reg_grow() != 0) {
        rc = -1;
    } else {
        size_t j = hash_ptr((uintptr_t)p, table_cap);
        while (table[j].key > TOMB) j = (j + 1) & (table_cap - 1);
        if (table[j].key == 0) table_used++;
        table[j].key = (uintptr_t)p;
        table[j].len = len;
        live_count++;
        total_count++;
        live_bytes += len;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
    }
    pthread_mutex_unlock(&reg_lock);
    return rc;
}

/* Remove p; return its length, or 0 when it is not a mapped buffer. */
static size_t reg_take(void *p) {
    size_t len = 0;
    pthread_mutex_lock(&reg_lock);
    if (table_cap) {
        size_t j = hash_ptr((uintptr_t)p, table_cap);
        while (table[j].key) {
            if (table[j].key == (uintptr_t)p) {
                len = table[j].len;
                table[j].key = TOMB;
                live_count--;
                live_bytes -= len;
                break;
            }
            j = (j + 1) & (table_cap - 1);
        }
    }
    pthread_mutex_unlock(&reg_lock);
    return len;
}

/* ---- the mapped buffers ---- */

static int open_unnamed(void) {
    int fd = -1;
    pthread_mutex_lock(&cfg_lock);
    if (spill_dirfd >= 0) {
        fd = openat(spill_dirfd, ".", O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0 && spill_dir[0]) {
            /* No O_TMPFILE on this file system: a named file, unlinked at once. */
            char path[4200];
            snprintf(path, sizeof path, "%s/bigalloc-XXXXXX", spill_dir);
            fd = mkostemp(path, O_CLOEXEC);
            if (fd >= 0) unlink(path);
        }
    }
    pthread_mutex_unlock(&cfg_lock);
    return fd;
}

static void *map_new(size_t size) {
    long page = sysconf(_SC_PAGESIZE);
    size_t len = (size + (size_t)page - 1) & ~((size_t)page - 1);
    int fd = open_unnamed();
    if (fd < 0) { last_errno = errno; failed_count++; return NULL; }
    int err = posix_fallocate(fd, 0, (off_t)len);
    if (err != 0) { last_errno = err; failed_count++; close(fd); return NULL; }
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    int saved = errno;
    close(fd);
    if (p == MAP_FAILED) { last_errno = saved; failed_count++; return NULL; }
    if (reg_put(p, len) != 0) { munmap(p, len); failed_count++; return NULL; }
    return p;
}

static int spill_on(size_t size) {
    return size >= threshold && spill_dirfd >= 0;
}

/* ---- the handler ---- */

static void *ba_malloc(void *ctx, size_t size) {
    (void)ctx;
    if (spill_on(size)) return map_new(size);
    return malloc(size ? size : 1);
}

static void *ba_calloc(void *ctx, size_t nelem, size_t elsize) {
    (void)ctx;
    if (elsize && nelem > SIZE_MAX / elsize) return NULL;
    size_t size = nelem * elsize;
    /* A fresh file reads as zeros. */
    if (spill_on(size)) return map_new(size);
    return calloc(nelem ? nelem : 1, elsize ? elsize : 1);
}

static void ba_free(void *ctx, void *ptr, size_t size) {
    (void)ctx; (void)size;
    if (!ptr) return;
    size_t len = reg_take(ptr);
    if (len) munmap(ptr, len);
    else free(ptr);
}

static void *ba_realloc(void *ctx, void *ptr, size_t new_size) {
    if (!ptr) return ba_malloc(ctx, new_size);
    size_t old_len = reg_take(ptr);
    if (old_len) {
        void *np_ = spill_on(new_size) ? map_new(new_size) : malloc(new_size ? new_size : 1);
        if (!np_) { reg_put(ptr, old_len); total_count--; return NULL; }
        memcpy(np_, ptr, old_len < new_size ? old_len : new_size);
        munmap(ptr, old_len);
        return np_;
    }
    if (spill_on(new_size)) {
        size_t old = malloc_usable_size(ptr);
        void *np_ = map_new(new_size);
        if (!np_) return NULL;
        memcpy(np_, ptr, old < new_size ? old : new_size);
        free(ptr);
        return np_;
    }
    return realloc(ptr, new_size ? new_size : 1);
}

static PyDataMem_Handler handler = {
    "bigalloc_file_backed",
    1,
    {NULL, ba_malloc, ba_calloc, ba_realloc, ba_free},
};

/* ---- Python API ---- */

static PyObject *py_configure(PyObject *self, PyObject *args) {
    const char *dir = NULL;
    Py_ssize_t thr = -1;
    if (!PyArg_ParseTuple(args, "z|n", &dir, &thr)) return NULL;
    int newfd = -1;
    if (dir && dir[0]) {
        newfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (newfd < 0) return PyErr_SetFromErrnoWithFilename(PyExc_OSError, dir);
    }
    pthread_mutex_lock(&cfg_lock);
    int oldfd = spill_dirfd;
    if (newfd >= 0) {
        snprintf(spill_dir, sizeof spill_dir, "%s", dir);
    } else {
        spill_dir[0] = '\0';
    }
    spill_dirfd = newfd;
    if (thr > 0) threshold = (size_t)thr;
    pthread_mutex_unlock(&cfg_lock);
    if (oldfd >= 0) close(oldfd);
    Py_RETURN_NONE;
}

static PyObject *py_install(PyObject *self, PyObject *noargs) {
    PyObject *capsule = PyCapsule_New(&handler, "mem_handler", NULL);
    if (!capsule) return NULL;
    PyObject *old = PyDataMem_SetHandler(capsule);
    Py_DECREF(capsule);
    return old;  /* the previous handler, to restore with restore() */
}

static PyObject *py_restore(PyObject *self, PyObject *capsule) {
    PyObject *old = PyDataMem_SetHandler(capsule == Py_None ? NULL : capsule);
    if (!old) return NULL;
    Py_DECREF(old);
    Py_RETURN_NONE;
}

static PyObject *py_stats(PyObject *self, PyObject *noargs) {
    pthread_mutex_lock(&reg_lock);
    PyObject *d = Py_BuildValue(
        "{s:n,s:n,s:n,s:n,s:n,s:i,s:n,s:s}",
        "live_bytes", (Py_ssize_t)live_bytes,
        "peak_bytes", (Py_ssize_t)peak_bytes,
        "live_count", (Py_ssize_t)live_count,
        "total_count", (Py_ssize_t)total_count,
        "failed_count", (Py_ssize_t)failed_count,
        "last_errno", last_errno,
        "threshold", (Py_ssize_t)threshold,
        "directory", spill_dir);
    pthread_mutex_unlock(&reg_lock);
    return d;
}

static PyObject *py_reset_peak(PyObject *self, PyObject *noargs) {
    pthread_mutex_lock(&reg_lock);
    peak_bytes = live_bytes;
    pthread_mutex_unlock(&reg_lock);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"configure", py_configure, METH_VARARGS,
     "configure(directory or None, threshold_bytes=-1): set or clear the spill directory."},
    {"install", py_install, METH_NOARGS,
     "Install the handler in the current context; returns the previous handler."},
    {"restore", py_restore, METH_O, "Put back a handler install() returned."},
    {"stats", py_stats, METH_NOARGS, "Counters of the mapped buffers."},
    {"reset_peak", py_reset_peak, METH_NOARGS, "Start the peak again from the live bytes."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_bigalloc", "File-backed NumPy data allocator (#739).", -1, methods,
};

PyMODINIT_FUNC PyInit__bigalloc(void) {
    import_array();
    return PyModule_Create(&module);
}
