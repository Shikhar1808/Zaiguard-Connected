FROM nvcr.io/nvidia/pytorch:24.01-py3

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Remove any conflicting opencv packages and ensure opencv-python (with GUI support)
RUN pip uninstall -y opencv opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless \
    && rm -rf /usr/local/lib/python3.10/dist-packages/cv2* \
    && rm -rf /usr/local/lib/python3.10/dist-packages/opencv*

RUN pip install --no-cache-dir opencv-python==4.10.0.84

COPY . /app

CMD ["python", "detect_threat.py", "test.mp4"]
