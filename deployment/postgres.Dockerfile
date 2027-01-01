FROM postgres:17.12-bookworm@sha256:b05ed042e6779f57c6a9b67eb475035c254a7ac8b6dfb1280491aa5bd83da3b8
RUN useradd --uid 10001 --system --no-create-home spamshield
COPY --chmod=0555 deployment/postgres.sh /usr/local/bin/spamshield-postgres
USER postgres
ENTRYPOINT ["/usr/local/bin/spamshield-postgres"]
