# The database image: the official postgres:18 (what the data was created with) plus pgvector, the
# knowledge base's vector search, from the same PGDG apt repository the image already uses.
# A prebuilt pgvector image would change the Postgres minor version and the OS under the data.
FROM postgres:18
RUN apt-get update \
 && apt-get install -y --no-install-recommends "postgresql-${PG_MAJOR}-pgvector" \
 && rm -rf /var/lib/apt/lists/*
