# Development image for modo-sim: Python 3.12, headless MuJoCo rendering (EGL), and the package from
# this source tree with the dev, train and bench extras.
#
#   docker build -t modo-sim-dev .
#   docker run --rm modo-sim-dev                                       # runs the tests
#   docker run --rm -it -v "$PWD":/workspace modo-sim-dev bash         # work on your checkout
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libegl1 libgl1 libgles2 libglvnd0 git \
    && rm -rf /var/lib/apt/lists/*

ENV MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace
COPY . /workspace

RUN python -m pip install --upgrade pip \
    && python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -e ".[dev,train,bench]"

CMD ["python", "-m", "pytest", "-q", "-rs"]
