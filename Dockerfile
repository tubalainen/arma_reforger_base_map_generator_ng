# Python 3.14 on Debian 12 (bookworm).
#
# The floor is set by wheel availability rather than by anything in the code:
# every requirement has to resolve to a manylinux wheel (see the builder stage
# below), and the oldest interpreter where they all do is 3.12. The ceiling is
# a choice, not a constraint - see below.
#
# Below it: scipy and pyproj have stopped publishing cp311 wheels - scipy
# 1.18.x and pyproj 3.8.x both declare Requires-Python >=3.12, which is what
# left Dependabot #228 and #237 unmergeable on 3.11.
#
# Above it: nothing the wheels impose. numpy 2.2.1 and rasterio 1.4.3 topped
# out at cp313 and published nothing for cp314 or cp315, which is why
# Dependabot #242 (3.15) was closed - a newer interpreter would have forced
# them to compile in a stage that deliberately carries no compilers. v1.20.6
# moved them to 2.5.5 and 1.5.2, and v1.21.0 took the step to 3.14 on its own.
#
# Checked against the whole resolved tree, not the direct pins: a pip dry-run
# resolution for cp314 manylinux x86_64 puts every package on a cp314, abi3 or
# pure-Python wheel - no sdist. Check uvloop by hand when you repeat this. It
# reaches the tree through uvicorn[standard] behind a `sys_platform != "win32"`
# marker, so a dry run on a Windows host silently leaves it out.
#
# Why 3.14 and not 3.15: it is the interpreter the dev host runs, so the host
# suite and the in-image suite now share an interpreter, and the image is no
# longer the only place a 3.14 behaviour change could hide. (They still differ
# in library versions - the host runs whatever is installed, the image runs
# the pins.) 3.15 is a separate change with its own wheel check.
#
# bookworm rather than trixie deliberately: one variable at a time. glibc
# 2.36 satisfies Pillow 13's manylinux_2_28 wheels. The Debian layer is not
# assumed clean - the base image lags security.debian.org by days, so the
# daily audit's Trivy scan of the published image is the only statement about
# it worth trusting. Read that, not this comment.

FROM python:3.14-slim-bookworm AS builder

# No build dependencies for the requirements (the one compiled module, #739,
# is below).
#
# Every line in requirements.txt resolves to a manylinux wheel for this image's
# platform, so nothing is compiled here: the GIS wheels (rasterio, pyproj,
# shapely) vendor their own GDAL, PROJ and GEOS, and the GDAL Python bindings
# that once needed libgdal-dev are gone. If a dependency is ever added that has
# no wheel, pip will fail loudly here rather than silently build something, and
# the headers it needs belong in this stage only.
#
# The build is verified: docker-publish.yml loads the image on every pull
# request and exercises a real reprojection, a real geometry op and the health
# endpoint, which is what proves the vendored libraries are self-contained.

WORKDIR /app

# Install Python dependencies
COPY webapp/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The one compiled piece (#739): a NumPy memory handler that keeps a large
# map's rasters in files, so a 32 km map fits the container's memory limit
# (webapp/native/_bigalloc.c, services/big_alloc.py). It is ~300 lines of C
# against the Python and NumPy headers the stage already has, so the
# compiler is installed here, in the builder only, and the runtime stage
# gets just the .so through the site-packages COPY below. The import check
# makes a broken build fail here, not at the first large map.
COPY webapp/native/_bigalloc.c /tmp/_bigalloc.c
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')" \
    && gcc -O2 -Wall -Werror -shared -fPIC \
        $(python3-config --includes) \
        -I"$(python -c 'import numpy; print(numpy.get_include())')" \
        /tmp/_bigalloc.c -o "$SITE_PACKAGES/_bigalloc$(python3-config --extension-suffix)" \
    && python -c "import _bigalloc; print('bigalloc', _bigalloc.stats())" \
    && rm -rf /var/lib/apt/lists/* /tmp/_bigalloc.c

# ============================================
# Production image
# ============================================
FROM python:3.14-slim-bookworm

# Install runtime dependencies only.
#
# No GIS libraries here. rasterio, pyproj and shapely each vendor their own
# copy of GDAL, PROJ and GEOS inside their wheels, so the Debian libgdal32 /
# libproj25 / libgeos-c1v5 packages were never loaded, and libspatialindex6 was
# for rtree, which this project does not use (shapely 2's STRtree is built in).
# gdal-bin went with them: nothing shells out to the GDAL CLI.
#
# curl is load-bearing: entrypoint.sh fetches the Leaflet icons with it and the
# HEALTHCHECK calls it.
#
# osmium-tool and lbzip2 are for the Overpass sidecar's init step, not the web
# app. The importer needs bzip2 XML and the mirrors publish PBF, so something
# has to convert; doing it in this image rather than in the Overpass one is
# what lets it use every core. The Overpass image has bzip2 but no parallel
# implementation, so converting there burns an hour on a single thread while
# the rest of the machine idles. lbzip2, not pbzip2: pbzip2 writes many
# concatenated streams, and the Overpass entrypoint's `osmium fileinfo` stops
# part way through those, which failed every import (v2.2.0).
#
# apt-get upgrade first, because the base image lags the Debian security
# archive. python:3.14-slim-bookworm is rebuilt on Docker's schedule, not
# Debian's, so a published advisory can sit unapplied in it for days: v1.20.5
# shipped zlib1g, libzstd1 and four libpam packages with fixable HIGHs
# (CVE-2026-85091, CVE-2026-124851, CVE-2025-6020) that bookworm-security had
# already fixed (DLA-4951-1, DLA-4946-1, DLA-4941-1). None of them is a package
# this layer installs, so installing curl & co. never touched them.
#
# APT_REFRESH is the cache key that makes the upgrade mean anything. The build
# uses the GitHub Actions layer cache, and without a changing key this layer
# would be cached on its first build and never run again until the base image
# digest moved - which is exactly the case it exists for. docker-publish.yml
# passes the UTC date, so the layer re-runs at most once a day, and the build
# and push steps share the value, so the pushed layer is still the tested one.
# A local build without the argument behaves like a plain cached build.
ARG APT_REFRESH=unset
RUN echo "apt refresh key: ${APT_REFRESH}" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends \
        curl \
        osmium-tool \
        lbzip2 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create non-root user
RUN groupadd -r appgroup && useradd -r -g appgroup -d /app -s /sbin/nologin appuser

WORKDIR /app

# Copy Python packages from builder
COPY --from=builder /usr/local/lib/python3.14/site-packages /usr/local/lib/python3.14/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Strip the Python packaging tooling out of the runtime image.
#
# pip, setuptools and setuptools' vendored copies of wheel and jaraco.context
# come from the base image, and the COPY above carries the builder's versions
# of them in as well. Nothing in this image needs any of it: every dependency
# is already installed, the entrypoint shells out only to curl, and no shipped
# package imports setuptools or pkg_resources at runtime (pytest's single
# reference is guarded by `if "pkg_resources" in sys.modules`).
#
# What the tooling does carry is every open security finding on this
# repository: CVE-2026-23949 and CVE-2026-24049 in setuptools/_vendor, which
# fail the daily audit, plus six more against pip 24.0 and setuptools 79.0.1
# in code scanning. Upgrading the tooling would only move the vendored
# versions along and leave the same surface for the next advisory to re-flag;
# removing a build-time dependency from a runtime image removes it for good.
#
# _distutils_hack and distutils-precedence.pth go too - they are setuptools'
# import hook, and a .pth left pointing at a deleted package prints a
# traceback on every interpreter start.
#
# The two checks are the guard. If a base image ever puts the tooling
# somewhere this does not look, or a future dependency needs setuptools at
# runtime, the build fails here instead of at the first request.
RUN SITE_PACKAGES="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && rm -rf \
        "$SITE_PACKAGES"/pip "$SITE_PACKAGES"/pip-*.dist-info \
        "$SITE_PACKAGES"/setuptools "$SITE_PACKAGES"/setuptools-*.dist-info \
        "$SITE_PACKAGES"/pkg_resources \
        "$SITE_PACKAGES"/wheel "$SITE_PACKAGES"/wheel-*.dist-info \
        "$SITE_PACKAGES"/_distutils_hack \
        "$SITE_PACKAGES"/distutils-precedence.pth \
    && rm -f /usr/local/bin/pip /usr/local/bin/pip3 /usr/local/bin/pip3.* \
             /usr/local/bin/wheel /usr/local/bin/wheel3 \
    && python -c "import importlib.util as u; left = [m for m in ('pip', 'setuptools', 'pkg_resources', 'wheel') if u.find_spec(m) is not None]; assert not left, 'packaging tooling still importable: %s' % left" \
    && python -c "import _bigalloc, PIL, edt, fastapi, numpy, pyproj, rasterio, scipy, shapely, starlette, uvicorn; print('runtime stack imports with no packaging tooling present')"

# Enable multi-threaded processing for CPU-bound operations:
# - GDAL_NUM_THREADS: rasterio.warp.reproject uses GDAL's internal thread pool.
#   ALL_CPUS is replaced at startup by the container's CPU limit
#   (services/utils/cpu_budget.py): the host's CPU count is the wrong number
#   under a `cpus:` limit.
# - OMP_NUM_THREADS: OpenBLAS linear algebra (numpy matrix ops)
# - OPENBLAS_NUM_THREADS: Same, OpenBLAS-specific override
# Note: scipy.ndimage operations (gaussian_filter, zoom, etc.) do NOT use
# BLAS threading — they are parallelized via chunked ThreadPoolExecutor in
# services/utils/parallel.py instead.
ENV GDAL_NUM_THREADS=ALL_CPUS
ENV OMP_NUM_THREADS=4
ENV OPENBLAS_NUM_THREADS=4
# #739: a thread starts with a copy of its creator's context, so the worker
# threads a pipeline step starts keep the job's NumPy handler, and a large
# map's rasters made in them go to files too (services/big_alloc.py).
ENV PYTHON_THREAD_INHERIT_CONTEXT=1

# Copy application code
COPY --chown=appuser:appgroup webapp/ .

# Create directories with correct permissions
RUN mkdir -p /app/output /app/static/images && chown -R appuser:appgroup /app/output /app/static/images

# Make entrypoint script executable
RUN chmod +x /app/entrypoint.sh

# Switch to non-root user
USER appuser

EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8080/api/health || exit 1

# Use entrypoint script to download icons before starting
ENTRYPOINT ["/app/entrypoint.sh"]

# Production command (no --reload, with proxy headers support)
# Using 1 worker because sessions are stored in-memory (not shared across workers)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*"]
