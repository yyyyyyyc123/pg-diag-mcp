# ---------------------------------------------------------------------------
# Reproducible Multi-Stage PostgreSQL 18.7 + Source-Built HypoPG Image
# - Base image pinned by exact minor tag + multi-arch OCI manifest digest
# - HypoPG compiled from upstream git tag 1.4.3 (supports PG 18 + Int8GetDatum fix)
# - Contrib extensions (pg_stat_statements, pgstattuple, pg_trgm, btree_*) shipped in base
# ---------------------------------------------------------------------------

ARG PG_BASE_IMAGE=postgres:18.7-bookworm@sha256:194e55feb2597b1465dbee81cc9fd8d204566cd2eb42c8d22fd6c931a38781b1

FROM ${PG_BASE_IMAGE} AS hypopg-builder

ARG HYPOPG_TAG=1.4.3
# Git tags are mutable: the build fails unless the checked-out commit matches exactly.
ARG HYPOPG_COMMIT=21d5461ad1868434cc47d9aa656d7afc2b24c464

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        postgresql-server-dev-18 \
    && rm -rf /var/lib/apt/lists/* \
    && echo "[build] postgresql-server-dev-18 version: $(dpkg-query -W -f='${Version}' postgresql-server-dev-18)" \
    && echo "[build] pg_config --version: $(/usr/lib/postgresql/18/bin/pg_config --version)"

WORKDIR /tmp/hypopg
RUN git clone --depth 1 --branch "${HYPOPG_TAG}" https://github.com/HypoPG/hypopg.git . \
    && ACTUAL_COMMIT="$(git rev-parse HEAD)" \
    && echo "[build] hypopg ${HYPOPG_TAG} -> ${ACTUAL_COMMIT}" \
    && if [ "${ACTUAL_COMMIT}" != "${HYPOPG_COMMIT}" ]; then \
         echo "[build] ERROR: hypopg tag ${HYPOPG_TAG} resolved to ${ACTUAL_COMMIT}, expected ${HYPOPG_COMMIT}" >&2; \
         exit 1; \
       fi \
    && make PG_CONFIG=/usr/lib/postgresql/18/bin/pg_config with_llvm=no \
    && make PG_CONFIG=/usr/lib/postgresql/18/bin/pg_config with_llvm=no DESTDIR=/tmp/hypopg-dist install

FROM ${PG_BASE_IMAGE}

COPY --from=hypopg-builder /tmp/hypopg-dist/ /
COPY postgresql.conf /etc/postgresql/postgresql.conf
COPY initdb/01_roles_and_extensions.sql /docker-entrypoint-initdb.d/01_roles_and_extensions.sql
