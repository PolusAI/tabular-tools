FROM python:3.13-slim

# environment variables defined in polusai/bfio
ENV EXEC_DIR="/opt/executables"
ENV POLUS_IMG_EXT=".ome.tif"
ENV POLUS_TAB_EXT=".csv"
ENV POLUS_LOG="INFO"

# Work directory defined in the base container
WORKDIR ${EXEC_DIR}

# TODO: Change the tool_dir to the tool directory
ENV TOOL_DIR="transforms/tabular-merger-tool"
# bfio/Bioformats needs a JVM (Debian Trixie has openjdk-21, not 17)
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-21-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# Build context = repo root. Copy only this tool.
COPY transforms/tabular-merger-tool /opt/executables/app

# Install the tool
RUN pip install --no-cache-dir /opt/executables/app

# Set the entrypoint
# TODO: Change the entrypoint to the tool entrypoint
ENTRYPOINT ["python3", "-m", "polus.tabular.transforms.tabular_merger"]
CMD ["--help"]
